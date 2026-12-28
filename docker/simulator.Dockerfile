FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY simulator/ ./simulator/
COPY parallel_des/ ./parallel_des/
COPY data/ ./data/
COPY tests/ ./tests/

CMD ["bash", "-c", "python -m simulator.run_experiments && python -m simulator.run_extended_audit && python -m simulator.run_improvements && python -m parallel_des.run_des_improvements"]
