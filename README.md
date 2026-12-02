# From Model to Production: Anomaly Detection as a Service

IU International University · DLBDSMTP01 Project: From Model to Production · Task 1 (stream processing)

A factory producing components for wind turbines measures **temperature, humidity and sound volume** for
every item it makes. This project puts a simple anomaly detection model into a production-style system:
sensor readings stream into a REST API, every reading gets an anomaly score in milliseconds, all
predictions are logged and monitored, and the model retrains itself when the data drifts for good.

![Architecture](docs/architecture.png)

## What's in the system

| Component | File | What it does |
|---|---|---|
| Sensor simulator | `simulator/stream.py` | Streams one reading per produced item to the API. Injects four fault types and optional sensor drift. |
| Model | `anomaly_service/model.py`, `train.py` | Scaler + Isolation Forest (unsupervised). Evaluated on a labelled hold-out set; runs tracked in MLflow. |
| Model registry | `anomaly_service/registry.py` | Versioned folders `models/v1, v2…` with the model, its metadata and a reference sample for drift checks. |
| Prediction API | `anomaly_service/api.py` | FastAPI service: `/predict`, `/predict/batch`, `/health`, `/model-info`, `/reload`. Validates inputs and logs every prediction. |
| Prediction store | `anomaly_service/store.py` | SQLite log of inputs, scores, model version and latency, plus an alerts table. |
| Monitoring | `anomaly_service/monitoring.py` | Alerts on anomaly rate, data drift (Kolmogorov–Smirnov test) and latency. Triggers retraining only when drift persists and has settled. |
| Retraining | `anomaly_service/retrain.py` | Retrains on recent production data, runs a training sanity check, registers a new version and hot-swaps it into the API. One job at a time (lock file). |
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
switches on sensor drift after 1500 items so you can watch the monitor detect it, wait for it to settle,
retrain and reload the model. Change the start point with `SIM_DRIFT_AFTER=300 docker compose up`.

What happens with the default settings, recorded from an actual run of `docker compose up --build`
on a GitHub Actions runner ([workflow](.github/workflows/compose-e2e.yml)):

| Time | What happens |
|---|---|
| 0 – 6½ min | Normal running, 1.5–5.5 % of items flagged, no alerts |
| ~7 min | Temperature starts drifting; first drift alert (retrain decision: *wait, 1 of 2 checks*) |
| 7½ – 8½ min | Drift confirmed but still climbing; 25–44 % flagged; decision: *wait, drift still moving* |
| ~9 min | Drift has settled at +5 °C → **retrain v2**, API reloads; flag rate back to 2.5 % within a minute |
| 9 – 12 min | 180 s cooldown, then one follow-up retrain (**v3**) on fully settled data |
| 12 min on | Quiet: 3.5–4.5 % flagged, no new alerts |

The simulator runs at about 4.5 items per second, so drift starts at roughly 5½ minutes.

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
| Retrain on the last 1000 readings | v2 registered (sanity check: 3.0 % flag rate); API reloads with no downtime |
| Keep streaming drifted data | flag rate back to 2.5 %, no alerts; 9 of 13 injected faults caught |

13 faults is too small a sample to judge v2, so both models were also scored on two freshly generated,
labelled test sets of 20,000 items each, which neither model ever saw:

| Model | Test data | Faults caught | Precision | F1 | False alarms on healthy items |
|---|---|---|---|---|---|
| v1 | no drift | 561 / 617 (91 %) | 0.92 | 0.92 | 0.2 % |
| v1 | drifted +5 °C | 594 / 601 (99 %) | 0.08 | 0.15 | **34.9 %** |
| v2 | drifted +5 °C | 365 / 601 (**61 %**) | 1.00 | 0.76 | 0.0 % |
| v2 | no drift | 292 / 617 (47 %) | 0.23 | 0.31 | 5.0 % |

Retraining swapped one failure for another. Under drift, v1 catches nearly every fault but flags a third
of healthy items; v2 raises no false alarms but misses about four in ten faults. A lower anomaly rate is
not the same as a better model. Retraining without labels can only teach the model what "normal" now looks
like, not which items are faulty, so in a real factory shop floor staff would confirm a sample of flagged
items and model promotion would be decided on that labelled data.

Reproduce every number in this section with one command (in-process, no Docker, about a minute):

```bash
python experiments/drift_experiment.py
```

### When does the monitor retrain?

Drift alone is not enough. The monitor retrains only when **all** of these hold:

1. drift has been flagged on **2 consecutive checks** (it persists),
2. the latest window looks like the previous one (the drift has **settled**, so the model is not trained
   on a moving target),
3. **180 s** have passed since the last retrain (cooldown),
4. every prediction in the window came from the live model.

A lock file in the retraining job stops two retrains from running at once. Without these rules, an early
version of the system retrained six times in six minutes while the drift was still building.

### About the training sanity check

After retraining, the new model must flag 1.5–6 % of its own training data or it is discarded. This only
catches a broken fit. An Isolation Forest flags about 3 % of its training data by construction (even when
trained on random noise), so this check says nothing about whether the model detects faults. That needs
independently labelled data, as in the table above.

## Latency

Measured on a 2-vCPU Intel Xeon (2.1 GHz), one client sending 1,000 sequential requests on the same
machine (`python experiments/benchmark_latency.py`, with the API running):

| Scope | p50 | p95 |
|---|---|---|
| Model scoring inside the API (`latency_ms`, used by the dashboard and the latency alert) | 12.4 ms | 18.2 ms |
| Full request round trip from the client (HTTP, validation, scoring, logging) | 18.5 ms | 25.7 ms |
| Batch of 100 readings, full round trip | 21.8 ms (0.22 ms per reading) | |

Real deployments add network time between the sensors and the API.

## Tests and CI

```bash
python -m pytest -v
```

22 tests cover the data generator, model quality, registry, every API endpoint, input validation, drift
detection and the retraining rules (persistence, settling, cooldown, lock). GitHub Actions runs them on
every push, then builds the Docker image and checks that the containerised API flags a faulty reading.
A second workflow, `compose-e2e.yml`, runs the full `docker compose up --build` stack for 14 minutes
and records the timeline shown above.

## Project structure

```
anomaly_service/   config, data, model, train, registry, api, store, monitoring, retrain
simulator/         stream.py - the sensor stream
dashboard/         app.py - Streamlit dashboard
experiments/       drift_experiment.py, benchmark_latency.py - reproduce the reported numbers
tests/             pytest suite
docs/              architecture diagram and dashboard screenshot
Dockerfile, docker-compose.yml, .github/workflows/ (ci.yml, compose-e2e.yml)
```
