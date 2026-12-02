import numpy as np
from .exceptions import ShapeBroadcastError, ShapeMismatchError

class Tensor:
    __array_priority__ = 1000

    def __init__(self, data, requires_grad=False, _children=(), _op=""):
        self.data = np.asarray(data, dtype=np.float32)
        self.requires_grad = requires_grad
        self.grad = None
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    @property
    def shape(self): return self.data.shape

    @property
    def strides(self): return self.data.strides

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        try:
            out_data = self.data + other.data
        except ValueError:
            raise ShapeBroadcastError(f"Cannot broadcast {self.shape} + {other.shape}")
        
        out = Tensor(out_data, self.requires_grad or other.requires_grad, (self, other), "+")
        
        def _backward():
            if self.requires_grad:
                g = self._unbroadcast(out.grad, self.shape)
                self.grad = g if self.grad is None else self.grad + g
            if other.requires_grad:
                g = self._unbroadcast(out.grad, other.shape)
                other.grad = g if other.grad is None else other.grad + g
        out._backward = _backward
        return out

    def __sub__(self, other):
        # Subtraction is just addition of a negative number
        other = other if isinstance(other, Tensor) else Tensor(other)
        return self + (other * -1.0)
    
    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, self.requires_grad or other.requires_grad, (self, other), "*")
        
        def _backward():
            if self.requires_grad:
                g = self._unbroadcast(out.grad * other.data, self.shape)
                self.grad = g if self.grad is None else self.grad + g
            if other.requires_grad:
                g = self._unbroadcast(out.grad * self.data, other.shape)
                other.grad = g if other.grad is None else other.grad + g
        out._backward = _backward
        return out

    def __matmul__(self, other):
        if self.shape[-1] != other.shape[-2]:
            raise ShapeMismatchError(f"matmul: {self.shape} @ {other.shape}")
        out = Tensor(self.data @ other.data, self.requires_grad or other.requires_grad, (self, other), "@")
        
        def _backward():
            if self.requires_grad:
                g = out.grad @ other.data.T
                self.grad = g if self.grad is None else self.grad + g
            if other.requires_grad:
                g = self.data.T @ out.grad
                other.grad = g if other.grad is None else other.grad + g
        out._backward = _backward
        return out

    def relu(self):
        out = Tensor(np.maximum(0, self.data), self.requires_grad, (self,), "relu")
        def _backward():
            if self.requires_grad:
                g = out.grad * (self.data > 0)
                self.grad = g if self.grad is None else self.grad + g
        out._backward = _backward
        return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), self.requires_grad, (self,), "sum")
        def _backward():
            if self.requires_grad:
                g = np.ones_like(self.data) * out.grad
                self.grad = g if self.grad is None else self.grad + g
        out._backward = _backward
        return out

    def mean(self):
        return self.sum() * (1.0 / self.data.size)

    def backward(self):
        topo, visited = [], set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for c in v._prev: build(c)
                topo.append(v)
        build(self)
        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            v._backward()

    @staticmethod
    def _unbroadcast(grad, target_shape):
        while grad.ndim > len(target_shape):
            grad = grad.sum(axis=0)
        for i, s in enumerate(target_shape):
            if s == 1 and grad.shape[i] != 1:
                grad = grad.sum(axis=i, keepdims=True)
        return grad