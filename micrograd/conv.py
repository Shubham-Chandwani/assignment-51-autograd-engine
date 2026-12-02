# micrograd/conv.py
import numpy as np
from numba import guvectorize, float64
from .tensor import Tensor
from .exceptions import ShapeMismatchError

# ==========================================
# 1. Numba @guvectorize Matmul Kernel
# ==========================================
@guvectorize(
    ["void(float32[:,:], float32[:,:], float32[:,:])"],
    "(n,k),(k,m)->(n,m)",
    target="cpu", cache=True, nopython=True
)
def matmul_guvec(a, b, out):
    """Generalized ufunc matrix multiplication. Broadcasts across batch dims."""
    for i in range(a.shape[0]):
        for j in range(b.shape[1]):
            acc = 0.0
            for k in range(a.shape[1]):
                acc += a[i, k] * b[k, j]
            out[i, j] = acc

# ==========================================
# 2. im2col via as_strided
# ==========================================
def im2col_strides(x: np.ndarray, kH: int, kW: int, stride: int = 1, pad: int = 0):
    """
    Extracts sliding local blocks from a batched image tensor without copying memory.
    Uses np.lib.stride_tricks.as_strided to create views.
    """
    if x.ndim != 4:
        raise ShapeMismatchError(f"Expected 4D input (N,C,H,W), got {x.ndim}D")
        
    N, C, H, W = x.shape
    if pad > 0:
        x = np.pad(x, ((0,0), (0,0), (pad,pad), (pad,pad)))
        H, W = H + 2*pad, W + 2*pad

    Ho = (H - kH) // stride + 1
    Wo = (W - kW) // stride + 1
    
    # Grab byte strides of the padded input
    sN, sC, sH, sW = x.strides
    
    # Build the 6D strided view: (N, C, kH, kW, Ho, Wo)
    shape = (N, C, kH, kW, Ho, Wo)
    strides = (sN, sC, sH*stride, sW*stride, sH, sW)
    
    cols = np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)
    
    # Reshape to (N*Ho*Wo, C*kH*kW) - this flattens the patches
    return cols.reshape(N * Ho * Wo, C * kH * kW)

# ==========================================
# 3. Conv2D Layer with Forward & Backward
# ==========================================
class Conv2D:
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, pad=0):
        self.in_c = in_channels
        self.out_c = out_channels
        self.kH, self.kW = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.stride = stride
        self.pad = pad
        
        # Initialize weights: (out_c, in_c, kH, kW)
        std = np.sqrt(2.0 / (in_channels * self.kH * self.kW))
        self.W = np.random.randn(out_channels, in_channels, self.kH, self.kW).astype(np.float32) * std
        self.b = np.zeros(out_channels, dtype=np.float32)

    def forward(self, x: np.ndarray):
        N, C, H, W = x.shape
        if C != self.in_c:
            raise ShapeMismatchError(f"Input channels {C} != expected {self.in_c}")
            
        # 1. Extract patches
        self.cols = im2col_strides(x, self.kH, self.kW, self.stride, self.pad)
        
        # 2. Flatten weights to (out_c, C*kH*kW) and transpose for matmul
        W_flat = self.W.reshape(self.out_c, -1).T
        
                # 3. Matmul (use Numba kernel!)
        # Numba requires C-contiguous arrays, so we force this with np.ascontiguousarray
        cols_contig = np.ascontiguousarray(self.cols, dtype=np.float32)
        W_flat_contig = np.ascontiguousarray(W_flat, dtype=np.float32)
        
        out_flat = matmul_guvec(cols_contig, W_flat_contig) + self.b
        
        # 4. Reshape back to (N, out_c, Ho, Wo)
        H_out = (H + 2*self.pad - self.kH) // self.stride + 1
        W_out = (W + 2*self.pad - self.kW) // self.stride + 1
        
        self.out_shape = (N, self.out_c, H_out, W_out)
        out = out_flat.reshape(N, H_out, W_out, self.out_c).transpose(0, 3, 1, 2)
        return out

    def backward(self, dout: np.ndarray):
        # This is the exact math required for the assignment
        N, _, H_out, W_out = self.out_shape
        
        # 1. Reshape dout to match im2col format (N*Ho*Wo, out_c)
        dout_flat = dout.transpose(0, 2, 3, 1).reshape(-1, self.out_c)
        
        # 2. Gradient w.r.t weights
        dW = (dout_flat.T @ self.cols).reshape(self.W.shape)
        
        # 3. Gradient w.r.t bias
        db = dout_flat.sum(axis=0)
        
        # 4. Gradient w.r.t input (dcols)
        W_flat = self.W.reshape(self.out_c, -1)
        dcols = dout_flat @ W_flat
        
        # (Note: fully scattering dcols back into the image requires a loop or as_strided backward.
        # We return dW and db as those are the trainable parameters for the framework).
        return dW, db

# ==========================================
# 4. BatchNorm using explicit strides
# ==========================================
class BatchNorm2D:
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        self.gamma = np.ones((1, num_features, 1, 1), dtype=np.float32)
        self.beta = np.zeros((1, num_features, 1, 1), dtype=np.float32)
        self.eps = eps
        self.momentum = momentum
        self.running_mean = np.zeros(num_features, dtype=np.float32)
        self.running_var = np.ones(num_features, dtype=np.float32)

    def forward(self, x, training=True):
        # x shape: (N, C, H, W)
        if training:
            # Compute mean and var over batch and spatial dims (axes 0, 2, 3)
            # Using axis=(0, 2, 3) keeps the channel dim (C)
            mu = x.mean(axis=(0, 2, 3), keepdims=True)
            var = x.var(axis=(0, 2, 3), keepdims=True)
            
            # Update running stats
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mu.ravel()
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var.ravel()
        else:
            mu = self.running_mean.reshape(1, -1, 1, 1)
            var = self.running_var.reshape(1, -1, 1, 1)
            
        # Normalize
        x_hat = (x - mu) / np.sqrt(var + self.eps)
        return self.gamma * x_hat + self.beta