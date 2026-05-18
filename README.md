# Weight Initialization: Xavier vs He

Demonstrates why weight initialization strategy matters for deep network training. Implements Xavier (for Sigmoid/Tanh) and He (for ReLU) initialization from scratch, visualizes their weight distributions as histograms, and trains a simple network with each combination to compare convergence.

## Key finding
He + ReLU converges faster and reaches a lower loss than Xavier + Sigmoid, because He initialization preserves activation variance across ReLU layers.

## What's covered
- Xavier initialization: `W ~ N(0, 1/n_in)`
- He initialization: `W ~ N(0, 2/n_in)`
- Weight distribution histograms
- Training loss comparison across init + activation combinations

## Tech
Python, NumPy, Matplotlib

## Run
```bash
jupyter notebook weight_initialization_xavier_vs_he.ipynb
```
