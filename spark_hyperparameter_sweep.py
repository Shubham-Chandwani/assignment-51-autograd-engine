# spark_hyperparameter_sweep.py
import itertools
import numpy as np
from pyspark import SparkContext, SparkConf

# 1. Setup Spark Context
conf = SparkConf().setAppName("MicrogradSweep").setMaster("local[*]")
sc = SparkContext(conf=conf)
# Suppress Spark log noise
sc.setLogLevel("ERROR")

def run_training(config):
    """
    This function runs on the Spark workers. It imports the micrograd
    package to train a model.
    """
    import numpy as np
    from micrograd.tensor import Tensor
    from micrograd.layers import Linear
    from micrograd.optim import SGD
    
    lr, batch_size, init = config
    
    # Fake data generation inside the worker
    rng = np.random.default_rng(42)
    X = rng.standard_normal((256, 10)).astype(np.float32)
    y = rng.standard_normal((256, 1)).astype(np.float32)
    
    # Initialize model
    layer = Linear(10, 1, init=init)
    opt = SGD([layer.W, layer.b], lr=lr)
    
    # Train for 10 epochs
    epochs = 10
    final_loss = 0.0
    for epoch in range(epochs):
        # Mini-batch SGD
        for i in range(0, len(X), batch_size):
            x_batch = X[i:i+batch_size]
            y_batch = y[i:i+batch_size]
            
            x_t = Tensor(x_batch, requires_grad=False)
            y_t = Tensor(y_batch, requires_grad=False)
            
            pred = layer(x_t)
            diff = pred - y_t
            loss = (diff * diff).mean()
            
            opt.zero_grad()
            loss.backward()
            opt.step()
            final_loss = float(loss.data)
            
    return (lr, batch_size, init, final_loss)

if __name__ == "__main__":
    print("Setting up Spark distributed hyperparameter sweep...")
    
    # Define the hyperparameter grid
    configs = list(itertools.product(
        [0.001, 0.01, 0.1],        # Learning Rates
        [16, 64, 256],             # Batch Sizes
        ["he", "xavier", "zero"]   # Initializations
    ))
    
    # Distribute across PySpark RDD
    rdd = sc.parallelize(configs, numSlices=4)
    
    # Map the training function and collect results
    print(f"Distributing {len(configs)} training runs across Spark workers...")
    results = rdd.map(run_training).collect()
    
    sc.stop()
    
    print("\n--- Sweep Results (Sorted by Best Loss) ---")
    # Sort by final loss (ascending)
    results.sort(key=lambda x: x[3])
    
    print(f"{'LR':<8} | {'Batch Size':<10} | {'Init':<10} | {'Final Loss':<10}")
    print("-" * 45)
    for res in results[:10]: # Show top 10
        print(f"{res[0]:<8} | {res[1]:<10} | {res[2]:<10} | {res[3]:.4f}")
        
    print("\nSuccess! Distributed Spark sweep complete.")