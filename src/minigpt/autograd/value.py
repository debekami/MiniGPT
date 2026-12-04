class Value:
    def __init__(self, data: float, parents=(), op="", exponent=None):
        self.data = data
        self.grad = 0.0
        self.parents = parents
        self.op = op
        self.exponent = exponent
        
    def __add__(self, other):
        if not isinstance(other, Value):
            other = Value(other)
            
        return Value(
            self.data + other.data,
            parents=(self, other),
            op="+"
        )
        
    def __radd__(self, other):
        return self.__add__(other)
    
    def __mul__(self, other):
        if not isinstance(other, Value):
            other = Value(other)
                    
        return Value(
            self.data * other.data,
            parents=(self, other),
            op="*"
        )
        
    def __rmul__(self, other):
        return self.__mul__(other)
    
    def __neg__(self):
        return self * -1
    
    def __sub__(self, other):
        return self + (-other)
        
    def __rsub__(self, other):
        return other + (-self)
    
    def __pow__(self, exponent):
        return Value(
            self.data ** exponent,
            parents=(self,),
            op="**",
            exponent=exponent
        )
        
    def __truediv__(self, other):
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return other * (self ** -1)
        
    def local_gradients(self):
        if self.op == "+":
            return (1.0, 1.0)

        elif self.op == "*":
            a, b = self.parents
            return (b.data, a.data)
        
        elif self.op == "**":
            a = self.parents[0]
            n = self.exponent
            
            if n == 0:
                return (0.0,)
            
            return (n * a.data ** (n - 1),)

        elif self.op == "relu":
            a = self.parents[0]
            
            if a.data > 0:
                return (1.0,)
            return (0.0,)

        return ()
    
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
        
        for node in topo:
            node.zero_grad()
        
        self.grad = 1.0
        
        for node in reversed(topo):
            for parent, local_gradient in zip(node.parents, node.local_gradients()):
                parent.grad += node.grad * local_gradient
                
    def zero_grad(self):
        self.grad = 0.0
        
    def relu(self):
        return Value(
            data=max(0.0, self.data),
            parents=(self,),
            op="relu"
        )