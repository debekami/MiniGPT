from minigpt.autograd.xp import get_xp


from minigpt.autograd.utils import unbroadcast
from minigpt.autograd.grad_mode import is_grad_enabled
from minigpt.autograd.amp import is_autocast_enabled


_GELU_COEF = 0.7978845608028654
_GELU_CUBIC = 0.044715


def _gelu_forward(x):
    """Return (gelu(x), tanh part); the second value is reused in backward."""
    xp = get_xp()
    # x * x instead of x ** 2: a general power is much slower on a GPU.
    tanh_inner = xp.tanh(_GELU_COEF * x * (1.0 + _GELU_CUBIC * (x * x)))
    return 0.5 * x * (1.0 + tanh_inner), tanh_inner


def _gelu_backward(x, tanh_inner, gradient):
    derivative = 0.5 * (1.0 + tanh_inner) + (
        (0.5 * _GELU_COEF) * x
        * (1.0 - tanh_inner * tanh_inner)
        * (1.0 + (3.0 * _GELU_CUBIC) * (x * x))
    )
    return gradient * derivative


def _widen(x):
    """float16 -> float32 for precision-sensitive steps; other dtypes as they are."""
    xp = get_xp()
    return x.astype(xp.float32) if x.dtype == xp.float16 else x


def _split_heads(x, num_heads):
    batch, length, width = x.shape
    return get_xp().swapaxes(
        x.reshape(batch, length, num_heads, width // num_heads), 1, 2
    )


def _join_heads(x):
    batch, heads, length, width = x.shape
    return get_xp().swapaxes(x, 1, 2).reshape(batch, length, heads * width)


class Tensor:
    def __init__(
        self, 
        data, 
        parents=(), 
        op="", 
        exponent=None,
        axis=None,
        keepdims=False,
        indices=None,
        axes=None,
        epsilon=None,
        loss_mask=None,
        cache=None,
    ):
        if isinstance(data, get_xp().ndarray):
            self.data = data
        else:
            self.data = get_xp().array(data, dtype=get_xp().float32)
        grad_enabled = is_grad_enabled()
        # Results of operations get their gradient in backward(); only leaves
        # (parameters, inputs) need a buffer to accumulate into.
        self.grad = (
            get_xp().zeros(self.data.shape, dtype=get_xp().float32)
            if grad_enabled and not parents
            else None
        )
        if grad_enabled:
            self.parents = parents
            self.op = op
        else:
            self.parents = ()
            self.op = ""
        self.exponent = exponent
        self.axis = axis
        self.keepdims = keepdims
        self.indices = indices
        self.axes = axes
        self.epsilon = epsilon
        self.loss_mask = loss_mask
        # Forward results that backward would otherwise compute again.
        self.cache = cache if grad_enabled else None
        
    def __add__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
            
        return Tensor(
            self.data + other.data,
            parents=(self, other),
            op="+"
        )

    def __radd__(self, other):
        return self.__add__(other)

    def __mul__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
            
        return Tensor(
            self.data * other.data,
            parents=(self, other),
            op="*"
        )

    def __rmul__(self, other):
        return self.__mul__(other)
    
    def __pow__(self, exponent):
        return Tensor(
            self.data ** exponent,
            parents=(self,),
            op="**",
            exponent=exponent
        )
        
    def __neg__(self):
        return self * -1
    
    def __sub__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)
    
    def __truediv__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return other * (self ** -1)
    
    def __matmul__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
            
        if self.data.ndim < 2 or other.data.ndim < 2:
            raise ValueError(
                "MatMul requires tensors with at least 2 dimensions"
            )
        
        return Tensor(
            self.data @ other.data,
            parents=(self, other),
            op="@"
        )

    def linear(self, weights, bias):
        # One large matrix product instead of one per example in the batch.
        inputs = self.data
        flat = inputs.reshape(-1, inputs.shape[-1]) if inputs.ndim > 2 else inputs
        half_weights = None
        if is_autocast_enabled():
            # float16 product (tensor cores); the float32 weights stay the
            # master copy that the optimizer updates.
            half = get_xp().float16
            half_weights = weights.data.astype(half)
            output = flat.astype(half, copy=False) @ half_weights
            output += bias.data.astype(half)
        else:
            output = flat @ weights.data + bias.data
        return Tensor(
            output.reshape(*inputs.shape[:-1], output.shape[-1]),
            parents=(self, weights, bias),
            op="linear",
            cache=half_weights,
        )

    def rope(self, cos, sin, num_heads):
        """Rotary position embedding of every head (queries or keys).

        Each head vector is split into halves (x1, x2); pair i is rotated by
        the angle of its position times frequency i:
        (x1, x2) -> (x1 cos - x2 sin, x2 cos + x1 sin). cos and sin have shape
        (length, head_dim // 2) and the dtype of the data.
        """
        xp = get_xp()
        batch, length, width = self.data.shape
        x = self.data.reshape(batch, length, num_heads, width // num_heads)
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        cos = cos[:, None, :]
        sin = sin[:, None, :]
        output = xp.empty_like(x)
        output[..., :half] = x1 * cos - x2 * sin
        output[..., half:] = x2 * cos + x1 * sin
        return Tensor(
            output.reshape(batch, length, width),
            parents=(self,),
            op="rope",
            axes=num_heads,
            cache=(cos, sin),
        )

    def attention(self, key, value, num_heads, mask=None):
        """Multi-head scaled dot-product attention, with self as the query.

        Same maths as the separate reshape / matmul / softmax operations, but
        as one graph node, so no gradients are computed for constants.
        """
        xp = get_xp()
        queries = _split_heads(self.data, num_heads)
        keys = _split_heads(key.data, num_heads)
        values = _split_heads(value.data, num_heads)

        weights = queries @ xp.swapaxes(keys, -1, -2)
        # In mixed precision the products are float16, the softmax float32.
        weights = _widen(weights)
        weights *= queries.shape[-1] ** -0.5
        if mask is not None:
            weights += mask
        weights -= xp.max(weights, axis=-1, keepdims=True)
        xp.exp(weights, out=weights)
        weights /= xp.sum(weights, axis=-1, keepdims=True)

        return Tensor(
            _join_heads(weights.astype(values.dtype, copy=False) @ values),
            parents=(self, key, value),
            op="attention",
            cache=(queries, keys, values, weights),
        )

    def layer_norm(self, gamma, beta, eps=1e-5):
        # Always float32: a mean and a variance lose too much in float16.
        data = _widen(self.data)
        mean = get_xp().mean(data, axis=-1, keepdims=True)
        centered = data - mean
        variance = get_xp().mean(centered * centered, axis=-1, keepdims=True)
        inverse_std = 1.0 / get_xp().sqrt(variance + eps)
        normalized = centered * inverse_std
        return Tensor(
            normalized * gamma.data + beta.data,
            parents=(self, gamma, beta),
            op="layer_norm",
            epsilon=eps,
            cache=(normalized, inverse_std),
        )
    
    def rms_norm(self, gamma, eps=1e-5):
        """x / sqrt(mean(x^2) + eps) * gamma; like LayerNorm without the mean
        and without beta: one reduction less and one parameter vector less."""
        xp = get_xp()
        data = _widen(self.data)
        inverse_rms = 1.0 / xp.sqrt(
            xp.mean(data * data, axis=-1, keepdims=True) + eps
        )
        normalized = data * inverse_rms
        return Tensor(
            normalized * gamma.data,
            parents=(self, gamma),
            op="rms_norm",
            epsilon=eps,
            cache=(normalized, inverse_rms),
        )

    def swiglu(self):
        """Split the last axis into halves (a, b) and return silu(a) * b.

        The two input projections of SwiGLU are one Linear twice as wide, so
        the whole gate is one matrix product.
        """
        xp = get_xp()
        half = self.data.shape[-1] // 2
        a = _widen(self.data[..., :half])
        b = _widen(self.data[..., half:])
        sigmoid = 1.0 / (1.0 + xp.exp(-a))
        output = (a * sigmoid * b).astype(self.data.dtype, copy=False)
        return Tensor(output, parents=(self,), op="swiglu", cache=sigmoid)

    def compute_gradients(self):
        if self.op == "+":
            a, b = self.parents
            
            return (
                unbroadcast(self.grad, a.data.shape),
                unbroadcast(self.grad, b.data.shape)
            )
        
        elif self.op == "*":
            a, b = self.parents
            
            return (
                unbroadcast(self.grad * b.data, a.data.shape),
                unbroadcast(self.grad * a.data, b.data.shape)
            )
        
        elif self.op == "**":
            a = self.parents[0]
            n = self.exponent
            
            if n == 0:
                return (get_xp().zeros_like(a.data),)
            
            return (self.grad * n * a.data ** (n - 1),)
        
        elif self.op == "sum":
            a = self.parents[0]
            gradient = self.grad
            
            if self.axis is not None and not self.keepdims:
                gradient = get_xp().expand_dims(
                    gradient,
                    axis=self.axis
                )
            
            gradient = get_xp().broadcast_to(
                gradient,
                a.data.shape
            )
            
            return (gradient,)
        
        elif self.op == "@":
            a, b = self.parents
            
            a_transposed = get_xp().swapaxes(a.data, -1, -2)
            b_transposed = get_xp().swapaxes(b.data, -1, -2)
            grad_a = self.grad @ b_transposed
            grad_b = a_transposed @ self.grad
            
            grad_a = unbroadcast(
                grad_a,
                a.data.shape
            )
            grad_b = unbroadcast(
                grad_b,
                b.data.shape
            )
            
            return (grad_a, grad_b)

        elif self.op == "linear":
            inputs, weights, bias = self.parents
            flat_grad = self.grad.reshape(-1, self.grad.shape[-1])
            flat_inputs = inputs.data.reshape(-1, inputs.data.shape[-1])
            matrix = weights.data
            if self.cache is not None:
                # Mixed precision: the backward products are float16 too.
                half = get_xp().float16
                matrix = self.cache
                flat_grad = flat_grad.astype(half, copy=False)
                flat_inputs = flat_inputs.astype(half, copy=False)
            grad_inputs = (flat_grad @ matrix.T).reshape(inputs.data.shape)
            grad_weights = flat_inputs.T @ flat_grad
            grad_bias = get_xp().sum(flat_grad, axis=0, dtype=get_xp().float32)
            return (grad_inputs, grad_weights, grad_bias)

        elif self.op == "rope":
            # The transpose of a rotation is the rotation by minus the angle.
            xp = get_xp()
            cos, sin = self.cache
            batch, length, width = self.grad.shape
            num_heads = self.axes
            gradient = self.grad.astype(cos.dtype, copy=False).reshape(
                batch, length, num_heads, width // num_heads
            )
            half = gradient.shape[-1] // 2
            g1, g2 = gradient[..., :half], gradient[..., half:]
            result = xp.empty_like(gradient)
            result[..., :half] = g1 * cos + g2 * sin
            result[..., half:] = g2 * cos - g1 * sin
            return (result.reshape(batch, length, width),)

        elif self.op == "attention":
            xp = get_xp()
            queries, keys, values, weights = self.cache
            dtype = queries.dtype
            gradient = _split_heads(self.grad, queries.shape[1]).astype(
                dtype, copy=False
            )

            grad_values = xp.swapaxes(
                weights.astype(dtype, copy=False), -1, -2
            ) @ gradient
            # Gradient of the output w.r.t. the weights, then through softmax
            # (in float32, like the softmax itself).
            grad_scores = _widen(gradient @ xp.swapaxes(values, -1, -2))
            grad_scores -= xp.sum(grad_scores * weights, axis=-1, keepdims=True)
            grad_scores *= weights
            grad_scores *= queries.shape[-1] ** -0.5
            grad_scores = grad_scores.astype(dtype, copy=False)
            grad_queries = grad_scores @ keys
            grad_keys = xp.swapaxes(grad_scores, -1, -2) @ queries
            return (
                _join_heads(grad_queries),
                _join_heads(grad_keys),
                _join_heads(grad_values),
            )

        elif self.op == "dropout":
            return (self.grad * self.cache,)

        elif self.op == "layer_norm":
            inputs, gamma, beta = self.parents
            normalized, inverse_std = self.cache
            grad_normalized = self.grad * gamma.data
            grad_sum = get_xp().sum(grad_normalized, axis=-1, keepdims=True)
            grad_normalized_sum = get_xp().sum(
                grad_normalized * normalized,
                axis=-1,
                keepdims=True
            )
            width = inputs.data.shape[-1]
            grad_inputs = (inverse_std / width) * (
                width * grad_normalized
                - grad_sum
                - normalized * grad_normalized_sum
            )
            parameter_axes = tuple(range(self.grad.ndim - 1))
            if parameter_axes:
                grad_gamma = get_xp().sum(self.grad * normalized, axis=parameter_axes)
                grad_beta = get_xp().sum(self.grad, axis=parameter_axes)
            else:
                grad_gamma = self.grad * normalized
                grad_beta = self.grad
            return (grad_inputs, grad_gamma, grad_beta)

        elif self.op == "rms_norm":
            xp = get_xp()
            _inputs, gamma = self.parents
            normalized, inverse_rms = self.cache
            grad_normalized = self.grad * gamma.data
            mean_dot = xp.mean(grad_normalized * normalized, axis=-1, keepdims=True)
            grad_inputs = inverse_rms * (grad_normalized - normalized * mean_dot)
            parameter_axes = tuple(range(self.grad.ndim - 1))
            grad_gamma = (
                xp.sum(self.grad * normalized, axis=parameter_axes)
                if parameter_axes
                else self.grad * normalized
            )
            return (grad_inputs, grad_gamma)

        elif self.op == "swiglu":
            xp = get_xp()
            source = self.parents[0].data
            half = source.shape[-1] // 2
            a = _widen(source[..., :half])
            b = _widen(source[..., half:])
            sigmoid = self.cache
            gradient = _widen(self.grad)
            silu = a * sigmoid
            # d silu / da = sigmoid * (1 + a * (1 - sigmoid))
            grad_a = gradient * b * sigmoid * (1.0 + a * (1.0 - sigmoid))
            grad_b = gradient * silu
            return (xp.concatenate((grad_a, grad_b), axis=-1),)

        elif self.op == "gelu":
            return (_gelu_backward(self.parents[0].data, self.cache, self.grad),)

        elif self.op == "softmax":
            grad_sum = get_xp().sum(
                self.grad * self.data,
                axis=self.axis,
                keepdims=True
            )
            return (self.data * (self.grad - grad_sum),)

        elif self.op == "log_softmax":
            grad_sum = get_xp().sum(
                self.grad,
                axis=self.axis,
                keepdims=True
            )
            return (self.grad - get_xp().exp(self.data) * grad_sum,)

        elif self.op == "sparse_cross_entropy":
            # d(loss)/d(logits) = (probabilities - one_hot(target)) * scale
            if self.loss_mask is None:
                scale = self.grad / self.indices.size
            else:
                scale = self.loss_mask[..., None] * (
                    self.grad / get_xp().sum(self.loss_mask)
                )
            gradient = self.cache * scale
            indices = self.indices[..., None]
            selected = get_xp().take_along_axis(gradient, indices, axis=-1)
            get_xp().put_along_axis(gradient, indices, selected - scale, axis=-1)
            return (gradient,)

        elif self.op == "cross_entropy":
            logits, targets = self.parents
            maximum = get_xp().max(logits.data, axis=-1, keepdims=True)
            shifted = logits.data - maximum
            exps = get_xp().exp(shifted)
            probabilities = exps / get_xp().sum(exps, axis=-1, keepdims=True)
            row_count = logits.data.size // logits.data.shape[-1]
            scale = self.grad / row_count
            grad_logits = (probabilities - targets.data) * scale
            log_probs = shifted - get_xp().log(
                get_xp().sum(exps, axis=-1, keepdims=True)
            )
            grad_targets = -log_probs * scale
            return (grad_logits, grad_targets)
        
        elif self.op == "transpose":
            return (self.grad.T,)
        
        elif self.op == "reshape":
            a = self.parents[0]
            
            grad_new = self.grad.reshape(a.data.shape)
            
            return (grad_new,)
        
        elif self.op == "relu":
            a = self.parents[0]
            
            mask = a.data > 0
            
            gradient = self.grad * mask
            
            return (gradient,)
        
        elif self.op == "tanh":
            return ((1 - self.data ** 2) * self.grad,)
        
        elif self.op == "exp":
            return (self.grad * self.data,)
        
        elif self.op == "log":
            a = self.parents[0]
            
            return (self.grad / a.data,)
        
        elif self.op == "gather":
            a = self.parents[0]
            
            gradient = get_xp().zeros_like(a.data)
            
            get_xp().add.at(
                gradient,
                self.indices,
                self.grad
            )
            
            return (gradient,)
        
        elif self.op == "swapaxes":
            axis1, axis2 = self.axes
            
            gradient = get_xp().swapaxes(
                self.grad,
                axis1,
                axis2
            )
            
            return (gradient,)
        
        elif self.op == "permute":
            inverse_axes = get_xp().argsort(self.axes)
            
            gradient = get_xp().transpose(
                self.grad,
                inverse_axes
            )
            
            return (gradient,)
        
        elif self.op == "gather_last":
            a = self.parents[0]

            gradient = get_xp().zeros_like(a.data)

            get_xp().put_along_axis(
                gradient,
                self.indices[..., None],
                self.grad[..., None],
                axis=-1
            )

            return (gradient,)
        
        if not self.parents and self.op == "":
            return ()

        raise NotImplementedError(
            f"Backward not implemented for operation: {self.op}"
        )

    def zero_grad(self):
        if self.grad is None:
            self.grad = get_xp().zeros(self.data.shape, dtype=get_xp().float32)
        else:
            self.grad.fill(0)

    def backward(self, upstream=None):
        """Backpropagate from this tensor.

        ``upstream`` is the starting gradient (default 1). The trainer passes
        the loss scale and the micro-batch weight here.
        """
        visited = set()
        topo = []

        # Iterative on purpose: a recursive closure references itself, and that
        # cycle keeps the whole graph alive until Python's GC runs.
        stack = [(self, False)]
        while stack:
            node, parents_done = stack.pop()
            if parents_done:
                topo.append(node)
                continue
            if node in visited:
                continue
            visited.add(node)

            stack.append((node, True))
            for parent in reversed(node.parents):
                stack.append((parent, False))

        for node in topo:
            if node.parents:
                node.grad = None

        self.grad = get_xp().ones(self.data.shape, dtype=get_xp().float32)
        if upstream is not None:
            self.grad *= upstream

        for node in reversed(topo):
            gradients = node.compute_gradients()

            if len(gradients) != len(node.parents):
                raise RuntimeError(
                    f"Gradient count mismatch for operation: {node.op}"
                )

            for parent, gradient in zip(node.parents, gradients):
                if gradient.shape != parent.data.shape:
                    raise RuntimeError(
                        f"Gradient shape mismatch for operation: {node.op}. "
                        f"Expected {parent.data.shape}, got {gradient.shape}"
                    )

                if parent.parents:
                    # May alias another node's gradient, so it is never
                    # modified in place. Same dtype as the data: float16
                    # activations (mixed precision) get float16 gradients.
                    dtype = parent.data.dtype
                    if dtype.kind != "f":
                        dtype = get_xp().float32
                    if gradient.dtype != dtype:
                        gradient = gradient.astype(dtype)
                    parent.grad = (
                        gradient if parent.grad is None
                        else parent.grad + gradient
                    )
                    continue

                if parent.grad is None:
                    parent.grad = get_xp().zeros(parent.data.shape, dtype=get_xp().float32)
                parent.grad += gradient

            # Already passed on to the parents: give the memory back.
            if node.parents and node is not self:
                node.grad = None
                
    def sum(self, axis=None, keepdims=False):
        return Tensor(
            data=self.data.sum(axis=axis, keepdims=keepdims),
            parents=(self,),
            op="sum",
            axis=axis,
            keepdims=keepdims
        )
        
    def mean(self, axis=None, keepdims=False):
        if axis is None:
            count = self.data.size
        else:
            axes = axis if isinstance(axis, tuple) else (axis,)
            count = 1
            for reduction_axis in axes:
                count *= self.data.shape[reduction_axis]
            
        total = self.sum(axis=axis, keepdims=keepdims)
        
        return total / count
    
    def transpose(self):
        return Tensor(
            data=self.data.T,
            parents=(self,),
            op="transpose"
        )

    @property
    def T(self):
        return self.transpose()
        
    def reshape(self, *shape):
        return Tensor(
            data=self.data.reshape(*shape),
            parents=(self,),
            op="reshape"
        )
        
    def relu(self):
        return Tensor(
            data=get_xp().maximum(0, self.data),
            parents=(self,),
            op="relu"
        )

    def dropout(self, p: float, training: bool = True):
        if not 0.0 <= p < 1.0:
            raise ValueError("Dropout probability must be in [0, 1)")

        if not training or p == 0.0:
            return self
        
        mask = (get_xp().random.rand(*self.data.shape) > p).astype(self.data.dtype)
        mask *= 1.0 / (1.0 - p)

        return Tensor(
            self.data * mask,
            parents=(self,),
            op="dropout",
            cache=mask,
        )
        
    def tanh(self):
        return Tensor(
            data=get_xp().tanh(self.data),
            parents=(self,),
            op="tanh"
        )
        
    def gelu(self):
        data, tanh_inner = _gelu_forward(self.data)
        return Tensor(
            data,
            parents=(self,),
            op="gelu",
            cache=tanh_inner,
        )
        
    def exp(self):
        return Tensor(
            data=get_xp().exp(self.data),
            parents=(self,),
            op="exp"
        )
        
    def log(self):
        return Tensor(
            data=get_xp().log(self.data),
            parents=(self,),
            op="log"
        )
        
    def softmax(self, axis=-1):
        maximum = get_xp().max(self.data, axis=axis, keepdims=True)
        exps = get_xp().exp(self.data - maximum)
        data = exps / get_xp().sum(exps, axis=axis, keepdims=True)
        return Tensor(
            data,
            parents=(self,),
            op="softmax",
            axis=axis
        )
    
    def log_softmax(self, axis=-1):
        maximum = get_xp().max(self.data, axis=axis, keepdims=True)
        shifted = self.data - maximum
        data = shifted - get_xp().log(
            get_xp().sum(get_xp().exp(shifted), axis=axis, keepdims=True)
        )
        return Tensor(
            data,
            parents=(self,),
            op="log_softmax",
            axis=axis
        )
    
    def gather(self, indices):
        indices = get_xp().asarray(indices, dtype=get_xp().int64)
        
        return Tensor(
            data=self.data[indices],
            parents=(self,),
            op="gather",
            indices=indices
        )
        
    def swapaxes(self, axis1, axis2):
        return Tensor(
            data=get_xp().swapaxes(self.data, axis1, axis2),
            parents=(self,),
            op="swapaxes",
            axes=(axis1, axis2)
        )
        
    def permute(self, *axes):
        axes = tuple(axis % self.data.ndim for axis in axes)
        data = get_xp().transpose(self.data, axes)

        return Tensor(
            data=data,
            parents=(self,),
            op="permute",
            axes=axes
        )
        
    def gather_last(self, indices):
        indices = get_xp().array(indices, dtype=get_xp().int64)

        if indices.shape != self.data.shape[:-1]:
            raise ValueError("Invalid indices shape")

        data = get_xp().take_along_axis(
            self.data,
            indices[..., None],
            axis=-1
        ).squeeze(axis=-1)

        return Tensor(
            data=data,
            parents=(self,),
            op="gather_last",
            indices=indices
        )
