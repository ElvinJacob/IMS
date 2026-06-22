FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY db /app/db
COPY models /app/models
COPY frontend /app/frontend
COPY assets /app/assets
COPY data /app/data

EXPOSE 8501

ENV API_URL=http://backend:8000
ENV DUCKDB_PATH=/app/data/analytics.db
ENV MODEL_PATH=/app/assets/demand_model.pkl

CMD ["streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
