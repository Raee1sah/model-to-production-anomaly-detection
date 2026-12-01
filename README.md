# From Model to Production: Anomaly Detection as a Service

IU International University · DLBDSMTP01 Project: From Model to Production · Task 1 (stream processing)

A factory producing components for wind turbines measures **temperature, humidity and sound volume** for
every item it makes. This project puts a simple anomaly detection model into a production-style system:
sensor readings stream into a REST API, every reading gets an anomaly score in milliseconds, all
predictions are logged and monitored, and the model retrains itself when the data drifts.

![Architecture](docs/architecture.png)

## What's in the system

| Component | File | What it does |
|---|---|---|
| Sensor simulator | `simulator/stream.py` | Streams one reading per produced item to the API. Injects four fault types and optional sensor drift. |
| Model | `anomaly_service/model.py`, `train.py` | Scaler + Isolation Forest (unsupervised). Evaluated on a labelled hold-out set; runs tracked in MLflow. |
| Model registry | `anomaly_service/registry.py` | Versioned folders `models/v1, v2…` with the model, its metadata and a reference sample for drift checks. |
| Prediction API | `anomaly_service/api.py` | FastAPI service: `/predict`, `/predict/batch`, `/health`, `/model-info`, `/reload`. Validates inputs and logs every prediction. |
| Prediction store | `anomaly_service/store.py` | SQLite log of inputs, scores, model version and latency, plus an alerts table. |
| Monitoring | `anomaly_service/monitoring.py` | Alerts on anomaly rate, data drift (Kolmogorov–Smirnov test) and latency. Can trigger retraining. |
| Retraining | `anomaly_service/retrain.py` | Retrains on recent production data, applies a quality gate, registers a new version and hot-swaps it into the API. |
| Dashboard | `dashboard/app.py` | Streamlit dashboard for the factory managers. |

## Quick start with Docker (recommended)

```bash
git clone https://github.com/Raee1sah/model-to-production-anomaly-detection.git
cd model-to-production-anomaly-detection
docker compose up --build
```

- API docs (try requests in the browser): http://localhost:8000/docs
- Monitoring dashboard: http://localhost:8501

Compose trains model v1, starts the API, then starts the simulator, monitor and dashboard. The simulator
switches on sensor drift after 1500 items (about five minutes) so you can watch the monitor detect it,
retrain and reload the model. Change that with `SIM_DRIFT_AFTER=300 docker compose up`.

## Run without Docker

Python 3.11 or newer.

```bash
pip install -r requirements.txt

python -m anomaly_service.train                               # 1. train model v1
uvicorn anomaly_service.api:app --port 8000                   # 2. start the API      (terminal 1)
python simulator/stream.py --drift-after 300                  # 3. stream readings    (terminal 2)
python -m anomaly_service.monitoring --watch 30 --auto-retrain   # 4. monitor          (terminal 3)
streamlit run dashboard/app.py                                # 5. dashboard          (terminal 4)
```

Score a single reading by hand:

```bash
curl -X POST localhost:8000/predict -H "content-type: application/json" \
     -d '{"item_id": "ITEM-1", "temperature": 81.0, "humidity": 44.0, "sound": 77.0}'
# {"item_id":"ITEM-1","anomaly_score":0.5777,"is_anomaly":true,"model_version":1}
```

`anomaly_score` runs from 0 to 1. Anything above 0.5 is flagged.

## The data

No public dataset matches this factory, so the data is fictional, as the task allows. `anomaly_service/data.py`
generates it with a seeded random number generator. The operating values below are assumptions chosen to be
physically plausible for an indoor production line; they stand in for the domain knowledge the shop floor
employees would supply, and were not taken from a real factory:

| | Normal operation | Fault types injected (~3 % of items) |
|---|---|---|
| Temperature | 70 ± 1.5 °C | overheating, coolant leak |
| Humidity | 45 ± 3 % | coolant leak, dry-air vibration |
| Sound | 72 ± 2.5 dB, rises with temperature | bearing wear, dry-air vibration, overheating |

The simulator uses the same generator, so the live stream looks like the training data until drift is
switched on.

## Model results (v1, 2,500-item hold-out set)

| Precision | Recall | F1 | ROC AUC |
|---|---|---|---|
| 0.83 | 0.92 | 0.87 | 0.999 |

69 of 75 faulty items caught, 14 false alarms out of 2,425 healthy items. The model is deliberately
simple: the project focuses on running it reliably, not on squeezing out accuracy.

## Drift and retraining: tested end to end

| Step | Result |
|---|---|
| Stream 600 items, no drift | 21 flagged (3.5 %); all 18 injected faults caught |
| Temperature sensor drifts +5 °C | 41.5 % of items flagged → `anomaly_rate` and `data_drift` alerts |
| Monitor retrains automatically on the last 1000 readings | v2 passes the quality gate (3.0 % flag rate); API reloads with no downtime |
| Keep streaming drifted data | flag rate back to 2.5 %, no alerts; 9 of 13 injected faults caught |

The last row shows the trade-off of retraining without labels: v2 learned the drifted readings as the new
normal, but it also widened its idea of normal and caught fewer faults. In a real factory, shop floor staff
would confirm a sample of flagged items so later retraining could use labels.

## Tests and CI

```bash
python -m pytest -v
```

15 tests cover the data generator, model quality, registry, every API endpoint, input validation and
drift detection. GitHub Actions runs them on every push, then builds the Docker image and checks that
the containerised API flags a faulty reading.

## Project structure

```
anomaly_service/   config, data, model, train, registry, api, store, monitoring, retrain
simulator/         stream.py - the sensor stream
dashboard/         app.py - Streamlit dashboard
tests/             pytest suite
docs/              architecture diagram and dashboard screenshot
Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```
