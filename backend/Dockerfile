# Build from the repository root:  docker build -f backend/Dockerfile .
FROM python:3.12-slim

# "true" installs PyTorch (CPU) + torchvision: required for the diffusion methods and object detection.
ARG WITH_ML=false

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv

COPY ml /srv/ml
COPY backend/requirements.txt /srv/backend/requirements.txt
RUN pip install -r /srv/backend/requirements.txt \
 && if [ "$WITH_ML" = "true" ]; then \
      pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
      && pip install "/srv/ml[torch]"; \
    else \
      pip install /srv/ml; \
    fi

COPY backend/app /srv/backend/app
WORKDIR /srv/backend

RUN useradd --create-home --uid 10001 app && mkdir -p /srv/data && chown -R app /srv/data
USER app
ENV NV_DATA_DIR=/srv/data NV_WEIGHTS_DIR=/srv/weights NV_BENCHMARK_PATH=/srv/results/benchmark.json

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4).status == 200 else 1)"
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
