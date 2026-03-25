"""
PitWall - SageMaker Inference Script
Loaded by SageMaker Serverless Endpoint to serve predictions.
Expects JSON input: {"instances": [[f1, f2, ...]]}
Returns JSON: {"predictions": [{"predicted_label": 0, "probability": 0.23}]}
"""

import os
import json
import pickle
import numpy as np

model  = None
scaler = None

def model_fn(model_dir):
    """Load model from SageMaker model directory."""
    global model, scaler
    with open(os.path.join(model_dir, 'pit_model.pkl'),  'rb') as f:
        model  = pickle.load(f)
    with open(os.path.join(model_dir, 'scaler.pkl'),     'rb') as f:
        scaler = pickle.load(f)
    print('PitWall model loaded successfully')
    return {'model': model, 'scaler': scaler}

def input_fn(request_body, request_content_type):
    """Parse input JSON."""
    if request_content_type == 'application/json':
        data = json.loads(request_body)
        return np.array(data.get('instances', [data]))
    raise ValueError(f'Unsupported content type: {request_content_type}')

def predict_fn(input_data, model_artifacts):
    """Run inference."""
    m = model_artifacts['model']
    s = model_artifacts['scaler']
    X = s.transform(input_data.reshape(-1, input_data.shape[-1]) if input_data.ndim > 1 else input_data.reshape(1, -1))
    probs = m.predict_proba(X)[:, 1]
    preds = m.predict(X)
    return list(zip(preds.tolist(), probs.tolist()))

def output_fn(prediction, accept):
    """Format output JSON."""
    predictions = [
        {'predicted_label': int(pred), 'probability': round(float(prob), 4)}
        for pred, prob in prediction
    ]
    return json.dumps({'predictions': predictions}), 'application/json'
