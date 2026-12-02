from micrograd.tensor import Tensor
from micrograd.layers import Linear
from micrograd.logger import TrainingLogger
from micrograd.exceptions import ShapeBroadcastError

# 1. Test the Linear Layer + Autograd
print("--- Testing Autograd ---")
x = Tensor([[1.0, 2.0]], requires_grad=False)
layer = Linear(2, 1)
out = layer(x)
print("Output shape:", out.shape)

# Run backward pass
out.backward()
print("Gradient of weights:\n", layer.W.grad)

# 2. Test the Custom Exception
print("\n--- Testing Exceptions ---")
try:
    bad_tensor = Tensor([1, 2, 3])
    x + bad_tensor # This should fail shapes
except ShapeBroadcastError as e:
    print("Success! Caught error:", e)

# 3. Test the Pandas Logger
print("\n--- Testing Logger ---")
class FakeModel:
    def __init__(self):
        self.layers = [layer]

logger = TrainingLogger()
for epoch in range(5):
    logger.log_epoch(epoch, FakeModel(), loss_val=10.0 / (epoch + 1))
    
print(logger.report())