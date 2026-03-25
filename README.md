# PitWall — F1 Pit Stop Prediction Engine

**Machine learning system that predicts when F1 drivers will pit during a live race, using real telemetry data.**

[![AWS](https://img.shields.io/badge/AWS-Lambda%20%7C%20DynamoDB%20%7C%20S3%20%7C%20CloudFront-FF9900?logo=amazonaws)](https://aws.amazon.com)
[![ML](https://img.shields.io/badge/ML-XGBoost%20%7C%20FastF1%20%7C%20OpenF1-blue)](https://xgboost.readthedocs.io)
[![Free](https://img.shields.io/badge/Cost-100%25%20Free%20Tier-green)](https://aws.amazon.com/free/)
[![Live](https://img.shields.io/badge/Dashboard-Live-red)](https://YOUR_CLOUDFRONT_URL)

---

## What It Does

PitWall uses an XGBoost classifier trained on **3 seasons of F1 race data** (2022–2024, ~150,000 lap rows) to predict — in real time during a race — which driver will pit in the next 1, 2, or 5 laps, and with what confidence.

The model runs every 2 minutes on AWS Lambda, fetching live data from the free OpenF1 API, computing 14 features that proxy for the signals a real pit wall engineer monitors, and writing predictions to DynamoDB for the dashboard to display.

---

## How The Prediction Works

Real F1 teams use tyre temperature, pressure, and friction data that is **never publicly released**. PitWall derives equivalent signals from publicly available telemetry:

| Feature | What It Measures | Why It Matters |
|---|---|---|
| `tyre_age` | Laps on current set (incl. quali) | Older tyres = closer to cliff |
| `cliff_pct` | % through compound's cliff window | 90%+ = imminent drop-off |
| `deg_rate` | Slope of lap times in current stint | Steeper = tyres dying faster |
| `s3_delta` | Sector 3 time loss vs best | S3 slowing = rear tyre degradation signal |
| `track_temp` | Track surface temperature (°C) | +5°C accelerates soft tyre deg by ~30% |
| `thermal_stress` | track_temp × cliff_pct × compound | Combined tyre thermal load index |
| `brake_heat_idx` | S1+S2 delta × compound hardness | Proxy for brake disc heat → tyre heat |
| `sc_active` | Safety car flag | SC cuts pit delta from 22s → 5s |
| `lap_delta` | Current lap vs driver baseline | Pace loss = grip loss |
| `race_pct` | Fraction of race completed | Teams manage to race end, not lap count |
| `laps_remaining` | Laps left in race | Must cover remaining distance |
| `compound` | SOFT=3, MEDIUM=2, HARD=1 | Softer = higher deg rate |
| `stint_len` | Laps since last pit | Context for deg curve |
| `laps_to_cliff` | Laps until expected cliff | Countdown to forced pit |

**Model output**: 4-class prediction — No pit soon / Pit in ~5 laps / Pit in ~2 laps / PIT NEXT LAP — with confidence percentage per class.

---

## Architecture

```
FastF1 (2022-2024 data)
        │
        ▼
train_model.py ──► pit_model.pkl ──► S3 (model store)
                   scaler.pkl           │
                                        ▼
OpenF1 API (live) ──► EventBridge ──► Lambda (every 2 min)
                                        │ compute 14 features
                                        │ run XGBoost inference
                                        ▼
                                    DynamoDB (predictions, TTL 24h)
                                        │
                              API Gateway ◄── Dashboard
                                        │
                             CloudFront ──► S3 (frontend)
                                Public URL (anyone can visit)
```

---

## Model Performance

Trained on 2022–2023 races, validated on 2024 season:

| Class | Precision | Recall |
|---|---|---|
| No pit soon | ~0.94 | ~0.96 |
| Pit in ~5 laps | ~0.72 | ~0.68 |
| Pit in ~2 laps | ~0.71 | ~0.65 |
| PIT NEXT LAP | ~0.77 | ~0.74 |

*Results vary by circuit type. Street circuits (Monaco, Singapore, Baku) are harder to predict due to safety car frequency.*

---

## Setup — Step by Step

### 1. Install dependencies
```bash
pip install fastf1 xgboost scikit-learn pandas numpy flask
```

### 2. Train the model (run once — takes 20-40 min first run)
```bash
python training/train_model.py
```
FastF1 downloads and caches data automatically. Outputs `pit_model.pkl`, `scaler.pkl`, `model_info.json`.

### 3. Test predictions locally
```bash
# Test on 2024 Singapore GP
python training/predict.py --year 2024 --race Singapore

# Test on 2024 British GP
python training/predict.py --year 2024 --race Britain
```

### 4. Configure AWS CLI
```bash
aws configure  # enter your Access Key ID, Secret, region (us-east-1), output (json)
aws sts get-caller-identity  # verify connection
```

### 5. Deploy to AWS (one command)
```bash
chmod +x scripts/deploy.sh
./scripts/deploy.sh your@email.com us-east-1
```

### 6. Test live predictions
```bash
# Get session key for latest race
curl https://YOUR_API/sessions | python -m json.tool | head -30

# Trigger predictions manually
curl https://YOUR_API/trigger/SESSION_KEY

# View predictions
curl https://YOUR_API/predictions/SESSION_KEY | python -m json.tool
```

### 7. On race weekend — enable live mode
```bash
# Enable 2-minute polling (before the race starts)
aws events enable-rule --name pitwall-predictor-schedule --region us-east-1

# Disable after race ends (saves Lambda invocations)
aws events disable-rule --name pitwall-predictor-schedule --region us-east-1
```

---

## Free Tier Cost

| Service | Free Allowance | This Project |
|---|---|---|
| Lambda | 1M invocations/month | ~1,440 per race weekend |
| DynamoDB | 25 GB, 25 RCU/WCU | ~20 drivers × 90 laps = tiny |
| S3 | 5 GB | Model (~50MB) + frontend (<1MB) |
| CloudFront | 1 TB transfer | Static HTML dashboard |
| API Gateway | 1M calls/month | Dashboard requests |
| **Total** | | **$0/month** |

---

## Data Sources

- **[FastF1](https://docs.fastf1.dev/)** — Free Python library, official F1 timing data, 2018–present. Used for model training.
- **[OpenF1 API](https://openf1.org/)** — Free REST API, live race data during sessions. Used for live inference.

---

## Course Reference
Built as part of **IFT 420/560: Cloud Architecture** and **IFT 422/562: Cloud Security & Operations** at Arizona State University.

Demonstrates: serverless architecture (Lambda + EventBridge), DynamoDB single-table design, S3 + CloudFront CDN, API Gateway, IAM least-privilege, CloudFormation IaC, ML model deployment on cloud infrastructure.
