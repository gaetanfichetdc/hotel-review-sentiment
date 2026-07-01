import json
import struct
import numpy as np
from tensorflow.keras.models import load_model
import os

model = load_model("model.keras")
os.makedirs("tfjs_model", exist_ok=True)

# Extract weights as binary
weights = model.get_weights()
weight_data = b""
weights_manifest = []

for i, w in enumerate(weights):
    w_flat = w.flatten().astype(np.float32)
    weight_data += w_flat.tobytes()
    weights_manifest.append({
        "name": model.weights[i].name,
        "shape": list(w.shape),
        "dtype": "float32",
    })

# Save binary weights
with open("tfjs_model/group1-shard1of1.bin", "wb") as f:
    f.write(weight_data)

# Build model.json
config = json.loads(model.to_json())
model_json = {
    "format": "layers-model",
    "generatedBy": "keras",
    "convertedBy": "custom",
    "modelTopology": config,
    "weightsManifest": [{
        "paths": ["group1-shard1of1.bin"],
        "weights": weights_manifest,
    }],
}

with open("tfjs_model/model.json", "w") as f:
    json.dump(model_json, f)

size_kb = len(weight_data) / 1024
print(f"Done! Saved to tfjs_model/")
print(f"  model.json + {size_kb:.0f}KB weights")
