import os
import json
import pickle
import numpy as np

def model_fn(model_dir):
    with open(os.path.join(model_dir, 'pit_model.pkl'), 'rb') as f:
        model = pickle.load(f)
    with open(os.path.join(model_dir, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

def input_fn(request_body, content_type='application/json'):
    data = json.loads(request_body)
    instances = data.get('instances', [])
    return np.array(instances, dtype=float)

def predict_fn(input_data, model_tuple):
    model, scaler = model_tuple
    X = scaler.transform(input_data)
    probs = model.predict_proba(X)[:, 1].tolist()
    preds = model.predict(X).tolist()
    return list(zip(preds, probs))

def output_fn(prediction, accept='application/json'):
    result = [
        {'predicted_label': int(p), 'probability': round(float(prob), 4)}
        for p, prob in prediction
    ]
    return json.dumps({'predictions': result})
