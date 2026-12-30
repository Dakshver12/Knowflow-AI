FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install PyTorch CPU wheel separately so Docker builds don't pull CUDA libraries
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.3.1

COPY backend/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt

COPY backend/app ./app

# Ensure persistent runtime directories exist
RUN mkdir -p /app/data/uploads /app/data/index /app/eval/results

ENV DATA_DIR=/app/data \
    UPLOAD_DIR=/app/data/uploads \
    INDEX_DIR=/app/data/index \
    DB_URL=sqlite:////app/data/rag.db \
    EVAL_RESULTS_DIR=/app/eval/results

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
