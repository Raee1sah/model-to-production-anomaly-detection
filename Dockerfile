FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    DATA_DIR=/app/data \
    MODEL_DIR=/app/models \
    MLFLOW_TRACKING_URI=sqlite:////app/data/mlflow.db

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY anomaly_service/ anomaly_service/
COPY simulator/ simulator/
COPY dashboard/ dashboard/

EXPOSE 8000 8501
CMD ["uvicorn", "anomaly_service.api:app", "--host", "0.0.0.0", "--port", "8000"]
