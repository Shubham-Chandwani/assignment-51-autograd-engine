import numpy as np
from .tensor import Tensor

class Linear:
    def __init__(self, in_features, out_features, init="he"):
        std = np.sqrt(2.0 / in_features) if init == "he" else np.sqrt(1.0 / in_features)
        self.W = Tensor(np.random.randn(in_features, out_features) * std, requires_grad=True)
        self.b = Tensor(np.zeros(out_features), requires_grad=True)
        
    def __call__(self, x):
        return x @ self.W + self.b
        
    def parameters(self):
        return [self.W, self.b]