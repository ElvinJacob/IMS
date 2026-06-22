FROM python:3.11-slim

WORKDIR /app

# Install system dependencies (needed for compilation of certain python packages if any)
RUN apt-get update && apt-get install -y \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY db /app/db
COPY models /app/models
COPY backend /app/backend
COPY assets /app/assets
COPY data /app/data

EXPOSE 8000

ENV DB_ENGINE=postgres
ENV DB_HOST=db
ENV DB_PORT=5432
ENV DUCKDB_PATH=/app/data/analytics.db
ENV MODEL_PATH=/app/assets/demand_model.pkl

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
