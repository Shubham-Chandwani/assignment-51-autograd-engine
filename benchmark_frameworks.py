# benchmark_frameworks.py
import time
import numpy as np

# 1. Generate fake data
def make_data(n=512, d=20, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d)).astype("float32"), \
           rng.standard_normal((n, 1)).astype("float32")

X, y = make_data()

print("--- Benchmarking Custom Micrograd ---")
from micrograd.tensor import Tensor
from micrograd.layers import Linear
from micrograd.optim import SGD

# Simple 1-layer MLP
layer = Linear(20, 1)
opt = SGD([layer.W, layer.b], lr=1e-3)

t0 = time.perf_counter()
for _ in range(20):
    x_t = Tensor(X, requires_grad=False)
    y_t = Tensor(y, requires_grad=False)
    pred = layer(x_t)
    loss = ((pred - y_t) * (pred - y_t)).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
custom_time = time.perf_counter() - t0
print(f"Custom Engine Time: {custom_time:.4f} seconds")

print("\n--- Benchmarking PyTorch ---")
import torch
import torch.nn as nn

X_t = torch.from_numpy(X)
y_t = torch.from_numpy(y)
model = nn.Linear(20, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

t0 = time.perf_counter()
for _ in range(20):
    optimizer.zero_grad()
    loss = loss_fn(model(X_t), y_t)
    loss.backward()
    optimizer.step()
torch_time = time.perf_counter() - t0
print(f"PyTorch Time:       {torch_time:.4f} seconds")

print("\n--- Benchmarking TensorFlow/Keras ---")
import tensorflow as tf

tf_model = tf.keras.Sequential([tf.keras.layers.Dense(1, input_shape=(20,))])
tf_opt = tf.keras.optimizers.SGD(learning_rate=1e-3)
tf_loss = tf.keras.losses.MeanSquaredError()

@tf.function
def tf_step():
    with tf.GradientTape() as tape:
        pred = tf_model(X, training=True)
        loss = tf_loss(y, pred)
    grads = tape.gradient(loss, tf_model.trainable_variables)
    tf_opt.apply_gradients(zip(grads, tf_model.trainable_variables))

# Warmup for @tf.function
tf_step() 

t0 = time.perf_counter()
for _ in range(20):
    tf_step()
tf_time = time.perf_counter() - t0
print(f"TensorFlow Time:    {tf_time:.4f} seconds")

print("\n--- Summary ---")
print(f"Custom is {custom_time / torch_time:.1f}x slower than PyTorch (expected since PyTorch is C++ backed).")