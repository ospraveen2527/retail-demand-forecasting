FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN chmod +x scripts/docker_entrypoint.sh
EXPOSE 8000 8501
# On first start the entrypoint builds data -> features -> model bundle (synthetic demo data, ~1 min)
# unless /app/models/bundle.joblib already exists (mount your own data/models as volumes for real M5).
ENTRYPOINT ["scripts/docker_entrypoint.sh"]
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
