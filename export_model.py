import torch
import joblib
import numpy as np
from main import MLP  # reuse your model class

# Load config
config = joblib.load("model_config.pkl")
input_dim = config["input_dim"]
num_classes = config["num_classes"]

# Load model
model = MLP(input_dim)
model.load_state_dict(torch.load("mlp_delay_model.pth"))
model.eval()

# Export all weights and buffers
with open("model_weights.txt", "w") as f:
    for name, tensor in model.state_dict().items():
        # SKIP num_batches_tracked (useless for C inference)
        if "num_batches_tracked" in name:
            continue
            
        # Write the layer/parameter name
        f.write(f"{name}\n")
        
        # Convert to numpy
        val = tensor.detach().cpu().numpy()
        
        # Safely handle dimensions for np.savetxt
        if val.ndim == 0:
            # Catch any other scalars and make them 1x1
            val = val.reshape(1, 1)
        elif val.ndim == 1:
            # Reshape 1D arrays to 1 row
            val = val.reshape(1, -1)
            
        # Save to file
        np.savetxt(f, val, fmt="%.6f")
        
print("Successfully exported model weights for ABC!")