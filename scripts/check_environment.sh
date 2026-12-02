#!/usr/bin/env bash
# Inspect GPUs, drivers, CUDA, Docker, NVIDIA runtime, resources and ports. Read-only.
set -uo pipefail
cd "$(dirname "$0")/.."
hr() { printf '\n== %s ==\n' "$1"; }
hr "GPUs"
nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv || echo "nvidia-smi FAILED"
nvidia-smi | grep -o "CUDA Version: [0-9.]*" || true
hr "CPU / RAM / disk"
echo "cpus: $(nproc)"; free -h | head -2; df -h . | tail -1
hr "Docker"
docker --version; docker compose version
docker info 2>/dev/null | grep -E "Runtimes|Default Runtime|cdi:" | head -8
hr "GPU inside containers"
timeout 120 docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi -L \
  && echo "OK: runtime=nvidia" || echo "FAIL: runtime=nvidia"
timeout 120 docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi -L >/dev/null 2>&1 \
  && echo "OK: --gpus all" || echo "NOTE: --gpus all does not work here (expected in this LXC); compose uses runtime: nvidia"
hr "Python / PyTorch (project venv)"
if [[ -x .venv/bin/python ]]; then
  .venv/bin/python -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'available',torch.cuda.is_available(),'arch',torch.cuda.get_arch_list())"
else echo "no .venv (make venv)"; fi
hr "Ports used by this project"
set -a; [[ -f .env ]] && source .env; set +a
for p in ${ORTHANC_HTTP_PORT:-8042} ${ORTHANC_DICOM_PORT:-4242} ${OHIF_PORT:-3030} ${API_PORT:-8100} ${PROMETHEUS_PORT:-9091}; do
  if ss -ltnp | grep -q ":$p "; then echo "$p in use by: $(ss -ltnp | grep ":$p " | grep -o 'users:.*' | head -1)"; else echo "$p free"; fi
done
