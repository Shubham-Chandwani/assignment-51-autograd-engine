# Assignment 51: Custom Neural Network & Autograd Engine from Scratch vs. PyTorch/TF/Keras
## Overview
A modular Python pipeline implementing a custom Deep Learning micro-framework and framework benchmarking workflow across Units I–V:

**Unit I:** Immutable Autograd `Tensor` class, `ShapeBroadcastError`, OOP `Linear`/`Layer` hierarchy, and Pandas method chains on layer-wise gradient norms and activation statistics.
**Unit II:** Formula-driven hyperparameter modeling (patsy), OLS regression (statsmodels), and cross-validated regularized scoring (scikit-learn Ridge).
**Unit III:** Advanced NumPy strided views (`as_strided` im2col), broadcasting, Numba `@guvectorize` matrix-multiply kernels, and BatchNorm.
**Unit IV:** Structured NumPy arrays, HDF5 persistence for checkpoints and gradient histograms, `@njit` accelerated optimizers, and Matplotlib/Seaborn loss landscape visualizations.
**Unit V:** Distributed hyperparameter sweeps via PySpark RDDs, `.whl` packaging, and benchmark comparisons against PyTorch, TensorFlow (`@tf.function`), and Keras 3.

## Repository Structure
- `micrograd/` — Core engine modules (tensor.py, conv.py, optim.py, logger.py)
- `artifacts/` — Generated HDF5 checkpoints and visualization plots
- `convergence_analysis.py` — Patsy, statsmodels, and scikit-learn analysis (Unit II)
- `strides_and_conv_test.py` — Conv2D and Numba verification (Unit III)
- `persistence_and_viz.py` — HDF5 persistence and plotting (Unit IV)
- `benchmark_frameworks.py` — Cross-framework benchmarking (Unit V)
- `spark_hyperparameter_sweep.py` — PySpark RDD distributed sweep (Unit V)
- `quick_test.py` — Core autograd unit test (Unit I)
- `pyproject.toml` — Packaging configuration for `.whl` build
- `requirements.txt` — Python dependencies
- `README.md` — Documentation and setup commands

## Quick Start & Reproduction

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate

# 2. Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Run Unit I (Autograd Engine Test)
python quick_test.py

# 4. Run Unit II (Statistical Analysis)
python convergence_analysis.py

# 5. Run Unit III (Strides & Numba)
python strides_and_conv_test.py

# 6. Run Unit IV (HDF5 & Visualizations)
python persistence_and_viz.py

# 7. Run Unit V (Framework Benchmarks)
python benchmark_frameworks.py

# 8. Run Unit V (Distributed Spark Sweep - Requires Java 17+)
# On Windows, set the PySpark environment variable first:
# $env:PYSPARK_PYTHON=".venv\Scripts\python.exe"
python spark_hyperparameter_sweep.py
