#!/usr/bin/env bash
set -Eeuo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
runtime="$repo/.robustness"
mkdir -p "$runtime/tools" "$runtime/config"
printf '*\n' > "$runtime/.gitignore"
export YOLO_CONFIG_DIR="$runtime/config" YOLO_AUTOINSTALL=False MPLBACKEND=Agg PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export UV_PYTHON_INSTALL_DIR="$runtime/python" UV_CACHE_DIR="$runtime/uv-cache"
# Cache and environment share wheel files by inode on this filesystem.
export UV_LINK_MODE=hardlink
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}" UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-5}"
log() { printf '\033[36;1m[%s]\033[0m %s\n' "$1" "$2"; }
fail() { printf '\033[31;1m[FAILED]\033[0m %s\n' "$*" >&2; exit 1; }
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail 'Requires Linux x86_64 with an NVIDIA GPU.'
for command in curl tar sha256sum flock setsid git df du awk; do command -v "$command" >/dev/null || fail "Missing prerequisite: $command"; done
command -v nvidia-smi >/dev/null || fail 'NVIDIA driver/nvidia-smi missing. Ask the server administrator to install the GPU driver.'
nvidia-smi -L || fail 'NVIDIA driver cannot access a GPU.'
free_kb=$(df -Pk "$runtime" | awk 'NR==2 {print $4}')
# du counts cache/venv hardlinks once. The full-run estimate is a setup
# reserve, not a measured requirement for a run with its assets already cached.
used_kb=$(du -sk "$runtime" | awk '{print $1}')
estimated_kb=$((14648438 - used_kb))
[[ "$estimated_kb" -ge 0 ]] || estimated_kb=0
needed_kb=$estimated_kb
[[ "$needed_kb" -ge 1048576 ]] || needed_kb=1048576
prepared=true
for cached in assets.json C05-tensors-only.pt downloads/baseline_sparse_4-2.pt \
  downloads/VisDrone2019-DET-train.zip downloads/VisDrone2019-DET-val.zip dependencies.sha256; do
  [[ -s "$runtime/$cached" ]] || prepared=false
done
[[ -x "$runtime/venv/bin/python" ]] || prepared=false
if [[ "$prepared" == true ]]; then
  current_lock_hash=$(sha256sum "$repo/scripts/robustness/requirements.lock" | cut -d' ' -f1)
  [[ $(cat "$runtime/dependencies.sha256") == "$current_lock_hash" ]] || prepared=false
fi
# Keep the existing 1 GiB working floor for atomic checkpoint/report writes.
# Cached setup is verified again by the Python runner before training resumes.
[[ "$prepared" != true ]] || needed_kb=1048576
free_gb=$(awk -v k="$free_kb" 'BEGIN {printf "%.2f", k*1024/1000000000}')
used_gb=$(awk -v k="$used_kb" 'BEGIN {printf "%.2f", k*1024/1000000000}')
needed_gb=$(awk -v k="$needed_kb" 'BEGIN {printf "%.2f", k*1024/1000000000}')
estimated_gb=$(awk -v k="$estimated_kb" 'BEGIN {printf "%.2f", k*1024/1000000000}')
log DISK "Used $used_gb GB; free $free_gb GB; estimated remaining $estimated_gb GB (15 GB total estimate)."
log DISK 'Compact mode: shared wheels, ZIP-backed images, lossless attack archives.'
if [[ "$prepared" == true ]]; then
  log DISK "Prepared-run resume: require $needed_gb GB free working space; the full-run estimate is advisory."
  [[ "$free_kb" -ge "$needed_kb" ]] || fail "Need at least $needed_gb GB free working space to resume; found $free_gb GB."
  if [[ "$free_kb" -lt "$estimated_kb" ]]; then
    log WARN 'Free disk is below the full-run estimate. Resuming cached work; completion still depends on available disk.'
  fi
else
  [[ "$free_kb" -ge "$needed_kb" ]] || fail "Need $needed_gb GB more free space for the remaining setup/run estimate; found $free_gb GB."
fi
uv="$runtime/tools/uv"
if [[ ! -x "$uv" ]] || [[ $("$uv" --version) != 'uv 0.9.26'* ]]; then
  log SETUP 'Downloading pinned uv 0.9.26 (no sudo, no shell-profile edits)'
  archive="$runtime/tools/uv.tar.gz"
  curl --fail --location --retry 5 --connect-timeout 30 --max-time 600 \
    'https://github.com/astral-sh/uv/releases/download/0.9.26/uv-x86_64-unknown-linux-gnu.tar.gz' -o "$archive.pending"
  printf '%s  %s\n' '30ccbf0a66dc8727a02b0e245c583ee970bdafecf3a443c1686e1b30ec4939e8' "$archive.pending" | sha256sum --check --status || fail 'uv archive SHA256 mismatch'
  mv -- "$archive.pending" "$archive"
  tar -xzf "$archive" -C "$runtime/tools" --strip-components=1 uv-x86_64-unknown-linux-gnu/uv
fi
log SETUP 'Preparing managed Python 3.11.14'
"$uv" python install 3.11.14
venv="$runtime/venv"
if [[ ! -x "$venv/bin/python" ]]; then
  "$uv" venv --python 3.11.14 "$venv"
fi
"$venv/bin/python" -c 'import sys; assert sys.version_info[:3] == (3,11,14), sys.version'
lock="$repo/scripts/robustness/requirements.lock"
lock_hash=$(sha256sum "$lock" | cut -d' ' -f1)
marker="$runtime/dependencies.sha256"
# Sync repairs an incomplete environment and is fast when already satisfied.
  log SETUP 'Installing hash-pinned CUDA/PyTorch dependencies (first run can take several minutes)'
  installed=false
  for attempt in 1 2 3; do
    if "$uv" pip sync --python "$venv/bin/python" --torch-backend cu128 --require-hashes --only-binary :all: "$lock"; then
      installed=true
      break
    fi
    log RETRY "Dependency download/install attempt $attempt/3 failed; retaining verified cache."
    sleep 3
  done
  [[ "$installed" == true ]] || fail 'Dependency installation failed after three attempts; rerun to retry.'
  printf '%s\n' "$lock_hash" > "$marker.pending"
  mv -- "$marker.pending" "$marker"
cd -- "$repo"
"$uv" pip check --python "$venv/bin/python"
log PREFLIGHT 'Checking CUDA availability, OpenCV, torchvision and checkout import'
"$venv/bin/python" - <<'PY'
from pathlib import Path
import importlib.metadata as md
import cv2, numpy, torch, torchvision, ultralytics
assert md.version('opencv-python-headless') == '4.11.0.86'
assert str(torch.__version__) == '2.11.0+cu128'
assert str(torchvision.__version__) == '0.26.0+cu128'
assert numpy.__version__ == '1.26.4'
assert Path(ultralytics.__file__).resolve().is_relative_to(Path.cwd())
assert torch.cuda.is_available(), 'CUDA unavailable with the installed NVIDIA driver'
print('[PREFLIGHT] Runtime imports and CUDA availability PASS; free VRAM is checked before execution', flush=True)
PY
if [[ ${1:-} == --bootstrap-only ]]; then
  "$venv/bin/python" - <<'PY'
from pathlib import Path
from scripts.robustness.run import Observer, preflight, request_stop
import signal
signal.signal(signal.SIGTERM, request_stop)
signal.signal(signal.SIGINT, request_stop)
root = Path('.robustness').resolve()
preflight(root, Observer(root))
PY
  log DONE 'Bootstrap and CUDA operation verified; no training requested.'
else
  log START 'Handing over to resumable server experiment'
  exec "$venv/bin/python" -u -m scripts.robustness.run --root "$runtime"
fi
