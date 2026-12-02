# strides_and_conv_test.py
import numpy as np
from micrograd.conv import Conv2D, BatchNorm2D, matmul_guvec

print("--- 1. Testing Numba @guvectorize ---")
A = np.random.randn(2, 3).astype(np.float32)
B = np.random.randn(3, 4).astype(np.float32)
C = matmul_guvec(A, B)
assert np.allclose(C, np.matmul(A, B)), "Numba matmul failed!"
print("Numba matmul matches NumPy! Output shape:", C.shape)

print("\n--- 2. Testing Conv2D Forward via Strides ---")
# Fake batch of 2 images, 3 channels, 8x8 size
x = np.random.randn(2, 3, 8, 8).astype(np.float32)
conv = Conv2D(in_channels=3, out_channels=16, kernel_size=3, stride=1, pad=1)

out = conv.forward(x)
print("Input shape:", x.shape)
print("Output shape:", out.shape) # Should be (2, 16, 8, 8)

print("\n--- 3. Testing Conv2D Backward ---")
# Fake gradient coming from the next layer
dout = np.random.randn(*out.shape).astype(np.float32)
dW, db = conv.backward(dout)
print("Weight gradient shape:", dW.shape) # Should match conv.W
print("Bias gradient shape:", db.shape)   # Should match conv.b

print("\n--- 4. Testing BatchNorm2D ---")
bn = BatchNorm2D(num_features=3)
out_bn = bn.forward(x, training=True)
print("BatchNorm Input shape:", x.shape)
print("BatchNorm Output shape:", out_bn.shape)
print("Success! Unit 3 engine is working.")