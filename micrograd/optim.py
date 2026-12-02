# micrograd/optim.py
import numpy as np
from numba import njit

class SGD:
    def __init__(self, params, lr=0.01):
        self.params = params
        self.lr = lr

    def step(self):
        for p in self.params:
            if p.grad is not None:
                # Using Numba to accelerate the weight update in-place
                _sgd_update(p.data, p.grad, self.lr)

    def zero_grad(self):
        for p in self.params:
            p.grad = None

@njit(cache=True)
def _sgd_update(param, grad, lr):
    """Accelerated in-place SGD update."""
    for i in range(param.size):
        param.flat[i] -= lr * grad.flat[i]

class Adam:
    def __init__(self, params, lr=0.001, b1=0.9, b2=0.999, eps=1e-8):
        self.params = params
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is not None:
                _adam_update(p.data, p.grad, self.m[i], self.v[i], 
                             self.t, self.lr, self.b1, self.b2, self.eps)

    def zero_grad(self):
        for p in self.params:
            p.grad = None

@njit(cache=True)
def _adam_update(param, grad, m, v, t, lr, b1, b2, eps):
    """Accelerated in-place Adam update."""
    for i in range(param.size):
        m.flat[i] = b1 * m.flat[i] + (1 - b1) * grad.flat[i]
        v.flat[i] = b2 * v.flat[i] + (1 - b2) * (grad.flat[i] ** 2)
        
        m_hat = m.flat[i] / (1 - b1 ** t)
        v_hat = v.flat[i] / (1 - b2 ** t)
        
        param.flat[i] -= lr * m_hat / (np.sqrt(v_hat) + eps)