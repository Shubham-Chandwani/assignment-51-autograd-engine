import pandas as pd
import numpy as np

class TrainingLogger:
    def __init__(self):
        self.rows = []
        
    def log_epoch(self, epoch, model, loss_val):
        grad_norms = {}
        if hasattr(model, 'layers'):
            for i, layer in enumerate(model.layers):
                if hasattr(layer, 'W') and layer.W.grad is not None:
                    grad_norms[f"layer_{i}_W_grad"] = np.linalg.norm(layer.W.grad)
                
        row = {"epoch": epoch, "loss": loss_val, **grad_norms}
        self.rows.append(row)
        
    def report(self):
        return (
            pd.DataFrame(self.rows)
            .assign(epoch=lambda d: d["epoch"].astype(int))
            .sort_values("epoch")
            .pipe(lambda d: d.assign(loss_smooth=d["loss"].ewm(span=5).mean()))
        )