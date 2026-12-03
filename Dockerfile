# One image for the API and the GPU workers (the API simply does not touch CUDA).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    UV_SYSTEM_PYTHON=1 UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/* \
 && pip install uv==0.12.3

WORKDIR /app
COPY requirements.lock.txt /app/
COPY mlops/tracking/requirements.lock.txt /app/requirements-tracking.lock.txt
# torch/torchvision CUDA 12.8 wheels (required for Blackwell sm_120), then the exact locked set.
RUN uv pip install --no-cache --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchvision==0.26.0 \
 && grep -v -E '^(torch|torchvision|nvidia-|triton)' requirements.lock.txt > /tmp/req.txt \
 && uv pip install --no-cache -r /tmp/req.txt
&& uv pip install --no-cache -r /tmp/req.txt \
&& uv pip install --no-cache -r /app/requirements-tracking.lock.txt

COPY models /app/models
COPY services /app/services
COPY configs /app/configs
COPY scripts /app/scripts
COPY tests /app/tests
COPY benchmarks /app/benchmarks

ARG PLATFORM_GIT_COMMIT=unknown
ENV PLATFORM_GIT_COMMIT=${PLATFORM_GIT_COMMIT} PYTHONPATH=/app \
    DATA_DIR=/data ARTIFACTS_DIR=/artifacts WEIGHTS_DIR=/weights \
    TOTALSEG_HOME_DIR=/weights/totalsegmentator
EXPOSE 8100
CMD ["uvicorn", "services.api.main:app", "--host", "0.0.0.0", "--port", "8100"]
