FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN pip install --no-cache-dir "numpy>=1.26,<2.1" && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY multi_cpu_prototype/ ./multi_cpu_prototype/

CMD ["python", "-m", "multi_cpu_prototype.run_elastic_accum_eval"]
