"""
Convert pit_model.pkl to XGBoost native format for SageMaker built-in algorithm.
SageMaker's built-in XGBoost reads xgboost_model and scaler.pkl directly.
Run from pitwall-predictor folder: python training/convert_model.py
"""
import pickle
import os
import tarfile

print("Loading model...")
with open("training/pit_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("training/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

print(f"Model type: {type(model)}")
print(f"XGBoost version: {model.__module__}")

# Save in XGBoost native binary format
print("Saving in XGBoost native format...")
model.save_model("training/xgboost-model")

# Verify it saved
size = os.path.getsize("training/xgboost-model")
print(f"xgboost-model saved: {size} bytes")

# Also keep scaler - we'll handle scaling in Lambda instead
# by hardcoding the scaler parameters
import numpy as np
print("\nScaler parameters (copy these down):")
print(f"  mean_:  {scaler.mean_.tolist()}")
print(f"  scale_: {scaler.scale_.tolist()}")
print(f"  n_features: {len(scaler.mean_)}")

# Save scaler params as JSON
import json
scaler_params = {
    "mean_": scaler.mean_.tolist(),
    "scale_": scaler.scale_.tolist(),
    "var_": scaler.var_.tolist()
}
with open("training/scaler_params.json", "w") as f:
    json.dump(scaler_params, f, indent=2)
print("\nscaler_params.json saved")

# Package for SageMaker - just the xgboost-model file
print("\nPackaging model.tar.gz...")
with tarfile.open("training/model.tar.gz", "w:gz") as t:
    t.add("training/xgboost-model", arcname="xgboost-model")

print("Done. Contents:")
with tarfile.open("training/model.tar.gz", "r:gz") as t:
    for m in t.getmembers():
        print(f"  {m.name} ({m.size} bytes)")
