FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    ENABLE_WEB_INTERFACE=false

COPY pyproject.toml uv.lock README.md ./
COPY app ./app
COPY server ./server
COPY api ./api
COPY data ./data

RUN pip install --no-cache-dir .

COPY inference.py openenv.yaml ./

EXPOSE 7860

# Hugging Face Spaces injects PORT; default to 7860 locally.
CMD ["sh", "-c", "python -m uvicorn server.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
