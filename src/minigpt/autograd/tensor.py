import numpy as np
from minigpt.autograd.xp import get_xp

xp = get_xp()

from minigpt.autograd.utils import unbroadcast
from minigpt.autograd.grad_mode import is_grad_enabled


_GELU_COEF = 0.7978845608028654
_GELU_CUBIC = 0.044715


def _gelu_forward_impl(x):
    return 0.5 * x * (
        1.0 + xp.tanh(_GELU_COEF * (x + _GELU_CUBIC * x ** 3))
    )


def _gelu_backward_impl(x, gradient):
    inner = _GELU_COEF * (x + _GELU_CUBIC * x ** 3)
    tanh_inner = xp.tanh(inner)
    derivative = (
        0.5 * (1.0 + tanh_inner)
        + 0.5 * x * (1.0 - tanh_inner ** 2)
        * _GELU_COEF * (1.0 + 3.0 * _GELU_CUBIC * x ** 2)
    )
    return gradient * derivative


if hasattr(xp, "fuse"):
    _gelu_forward = xp.fuse()(_gelu_forward_impl)
    _gelu_backward = xp.fuse()(_gelu_backward_impl)
else:
    _gelu_forward = _gelu_forward_impl
    _gelu_backward = _gelu_backward_impl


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
    ):
        if isinstance(data, xp.ndarray):
            self.data = data
        else:
            self.data = xp.array(data, dtype=xp.float32)
        grad_enabled = is_grad_enabled()
        self.grad = (
            xp.zeros(self.data.shape, dtype=xp.float32)
            if grad_enabled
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
        return Tensor(
            self.data @ weights.data + bias.data,
            parents=(self, weights, bias),
            op="linear"
        )

    def layer_norm(self, gamma, beta, eps=1e-5):
        mean = xp.mean(self.data, axis=-1, keepdims=True)
        centered = self.data - mean
        variance = xp.mean(centered ** 2, axis=-1, keepdims=True)
        normalized = centered / xp.sqrt(variance + eps)
        return Tensor(
            normalized * gamma.data + beta.data,
            parents=(self, gamma, beta),
            op="layer_norm",
            epsilon=eps
        )
    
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
                return (xp.zeros_like(a.data),)
            
            return (self.grad * n * a.data ** (n - 1),)
        
        elif self.op == "sum":
            a = self.parents[0]
            gradient = self.grad
            
            if self.axis is not None and not self.keepdims:
                gradient = xp.expand_dims(
                    gradient,
                    axis=self.axis
                )
            
            gradient = xp.broadcast_to(
                gradient,
                a.data.shape
            )
            
            return (gradient,)
        
        elif self.op == "@":
            a, b = self.parents
            
            a_transposed = xp.swapaxes(a.data, -1, -2)
            b_transposed = xp.swapaxes(b.data, -1, -2)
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
            grad_inputs = self.grad @ xp.swapaxes(weights.data, -1, -2)
            grad_weights = xp.swapaxes(inputs.data, -1, -2) @ self.grad
            weight_axes = tuple(range(grad_weights.ndim - 2))
            if weight_axes:
                grad_weights = xp.sum(grad_weights, axis=weight_axes)
            bias_axes = tuple(range(self.grad.ndim - 1))
            if bias_axes:
                grad_bias = xp.sum(self.grad, axis=bias_axes)
            else:
                grad_bias = self.grad
            return (grad_inputs, grad_weights, grad_bias)

        elif self.op == "layer_norm":
            inputs, gamma, beta = self.parents
            mean = xp.mean(inputs.data, axis=-1, keepdims=True)
            centered = inputs.data - mean
            variance = xp.mean(centered ** 2, axis=-1, keepdims=True)
            inverse_std = 1.0 / xp.sqrt(variance + self.epsilon)
            normalized = centered * inverse_std
            grad_normalized = self.grad * gamma.data
            grad_sum = xp.sum(grad_normalized, axis=-1, keepdims=True)
            grad_normalized_sum = xp.sum(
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
                grad_gamma = xp.sum(self.grad * normalized, axis=parameter_axes)
                grad_beta = xp.sum(self.grad, axis=parameter_axes)
            else:
                grad_gamma = self.grad * normalized
                grad_beta = self.grad
            return (grad_inputs, grad_gamma, grad_beta)

        elif self.op == "gelu":
            return (_gelu_backward(self.parents[0].data, self.grad),)

        elif self.op == "softmax":
            grad_sum = xp.sum(
                self.grad * self.data,
                axis=self.axis,
                keepdims=True
            )
            return (self.data * (self.grad - grad_sum),)

        elif self.op == "log_softmax":
            grad_sum = xp.sum(
                self.grad,
                axis=self.axis,
                keepdims=True
            )
            return (self.grad - xp.exp(self.data) * grad_sum,)

        elif self.op == "sparse_cross_entropy":
            logits = self.parents[0].data
            maximum = xp.max(logits, axis=-1, keepdims=True)
            exps = xp.exp(logits - maximum)
            probabilities = exps / xp.sum(exps, axis=-1, keepdims=True)
            indices = self.indices[..., None]
            selected = xp.take_along_axis(
                probabilities,
                indices,
                axis=-1
            )
            xp.put_along_axis(
                probabilities,
                indices,
                selected - 1.0,
                axis=-1
            )
            if self.loss_mask is None:
                denominator = self.indices.size
            else:
                probabilities *= self.loss_mask[..., None]
                denominator = xp.sum(self.loss_mask)
            return (probabilities * (self.grad / denominator),)
        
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
            
            gradient = xp.zeros_like(a.data)
            
            xp.add.at(
                gradient,
                self.indices,
                self.grad
            )
            
            return (gradient,)
        
        elif self.op == "swapaxes":
            axis1, axis2 = self.axes
            
            gradient = xp.swapaxes(
                self.grad,
                axis1,
                axis2
            )
            
            return (gradient,)
        
        elif self.op == "permute":
            inverse_axes = xp.argsort(self.axes)
            
            gradient = xp.transpose(
                self.grad,
                inverse_axes
            )
            
            return (gradient,)
        
        elif self.op == "gather_last":
            a = self.parents[0]

            gradient = xp.zeros_like(a.data)

            xp.put_along_axis(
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
            self.grad = xp.zeros(self.data.shape, dtype=xp.float32)
        else:
            self.grad.fill(0)

    def backward(self):
        visited = set()
        topo = []

        def build_topo(node):
            if node in visited:
                return
            visited.add(node)

            for parent in node.parents:
                build_topo(parent)

            topo.append(node)

        build_topo(self)

        self.grad = xp.ones(self.data.shape, dtype=xp.float32)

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

                if parent.grad is None:
                    parent.grad = xp.zeros(parent.data.shape, dtype=xp.float32)
                parent.grad += gradient
                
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
            count = self.data.shape[axis]
            
        total = self.sum(axis=axis, keepdims=keepdims)
        
        return total / count
    
    def transpose(self):
        return Tensor(
            data=self.data.T,
            parents=(self,),
            op="transpose"
        )
        
    def reshape(self, *shape):
        return Tensor(
            data=self.data.reshape(*shape),
            parents=(self,),
            op="reshape"
        )
        
    def relu(self):
        return Tensor(
            data=xp.maximum(0, self.data),
            parents=(self,),
            op="relu"
        )

    def dropout(self, p: float, training: bool = True):
        if not 0.0 <= p < 1.0:
            raise ValueError("Dropout probability must be in [0, 1)")

        if not training or p == 0.0:
            return self
        
        mask_data = xp.random.rand(*self.data.shape) > p
        mask_tensor = Tensor(mask_data.astype(xp.float32))
        scale = xp.array(1.0 / (1.0 - p), dtype=xp.float32)
        
        return self * mask_tensor * scale
        
    def tanh(self):
        return Tensor(
            data=xp.tanh(self.data),
            parents=(self,),
            op="tanh"
        )
        
    def gelu(self):
        return Tensor(
            _gelu_forward(self.data),
            parents=(self,),
            op="gelu"
        )
        
    def exp(self):
        return Tensor(
            data=xp.exp(self.data),
            parents=(self,),
            op="exp"
        )
        
    def log(self):
        return Tensor(
            data=xp.log(self.data),
            parents=(self,),
            op="log"
        )
        
    def softmax(self, axis=-1):
        maximum = xp.max(self.data, axis=axis, keepdims=True)
        exps = xp.exp(self.data - maximum)
        data = exps / xp.sum(exps, axis=axis, keepdims=True)
        return Tensor(
            data,
            parents=(self,),
            op="softmax",
            axis=axis
        )
    
    def log_softmax(self, axis=-1):
        maximum = xp.max(self.data, axis=axis, keepdims=True)
        shifted = self.data - maximum
        data = shifted - xp.log(
            xp.sum(xp.exp(shifted), axis=axis, keepdims=True)
        )
        return Tensor(
            data,
            parents=(self,),
            op="log_softmax",
            axis=axis
        )
    
    def gather(self, indices):
        indices = xp.asarray(indices, dtype=xp.int64)
        
        return Tensor(
            data=self.data[indices],
            parents=(self,),
            op="gather",
            indices=indices
        )
        
    def swapaxes(self, axis1, axis2):
        return Tensor(
            data=xp.swapaxes(self.data, axis1, axis2),
            parents=(self,),
            op="swapaxes",
            axes=(axis1, axis2)
        )
        
    def permute(self, *axes):
        axes = tuple(axis % self.data.ndim for axis in axes)
        data = xp.transpose(self.data, axes)

        return Tensor(
            data=data,
            parents=(self,),
            op="permute",
            axes=axes
        )
        
    def gather_last(self, indices):
        indices = xp.array(indices, dtype=np.int64)

        if indices.shape != self.data.shape[:-1]:
            raise ValueError("Invalid indices shape")

        data = xp.take_along_axis(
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
