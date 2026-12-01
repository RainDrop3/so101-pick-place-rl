#!/usr/bin/env bash
# One-click environment setup for SO-101 10Hz Pure RL + MuJoCo EGL + YOLO (Ubuntu / WSL2).
#
# Usage:
#   bash scripts/setup_env.sh
#   bash scripts/setup_env.sh --cuda cu126 --venv .venv --python 3.12
#   bash scripts/setup_env.sh --skip-apt

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv"
PYTHON_VER="3.12"
CUDA_MODE="auto"
SKIP_APT=0
SKIP_CHECK=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv)       VENV_DIR="$2"; shift 2 ;;
    --python)     PYTHON_VER="$2"; shift 2 ;;
    --cuda)       CUDA_MODE="$2"; shift 2 ;;
    --skip-apt)   SKIP_APT=1; shift ;;
    --skip-check) SKIP_CHECK=1; shift ;;
    -h|--help)
      sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

echo "=== [SO-101 Setup] Repo: ${REPO_ROOT} | Venv: ${VENV_DIR} | Python: ${PYTHON_VER} ==="

# 1) Check / install minimal OS libraries for MuJoCo EGL, OpenCV, and MP4 recording
if [[ "${SKIP_APT}" -eq 0 ]] && command -v apt-get >/dev/null 2>&1; then
  MISSING_PKGS=()
  ldconfig -p 2>/dev/null | grep -q 'libEGL\.so\.1' || MISSING_PKGS+=(libegl1)
  ldconfig -p 2>/dev/null | grep -q 'libGL\.so\.1'  || MISSING_PKGS+=(libgl1)
  ldconfig -p 2>/dev/null | grep -q 'libglib-2\.0'  || MISSING_PKGS+=(libglib2.0-0)
  command -v ffmpeg >/dev/null 2>&1                 || MISSING_PKGS+=(ffmpeg)
  command -v curl   >/dev/null 2>&1                 || MISSING_PKGS+=(curl)

  if [[ ${#MISSING_PKGS[@]} -gt 0 ]]; then
    echo "[1/5] Installing missing system packages: ${MISSING_PKGS[*]}"
    if command -v sudo >/dev/null 2>&1; then
      sudo apt-get update -qq && sudo apt-get install -y "${MISSING_PKGS[@]}"
    else
      apt-get update -qq && apt-get install -y "${MISSING_PKGS[@]}"
    fi
  else
    echo "[1/5] System libraries OK (libEGL, libGL, libglib, ffmpeg)."
  fi
else
  echo "[1/5] Skipping apt system package check."
fi

# 2) Ensure uv is installed (manages Python 3.12 cleanly without requiring conda)
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
if ! command -v uv >/dev/null 2>&1; then
  echo "[2/5] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
else
  echo "[2/5] Found uv: $(uv --version)"
fi

# 3) Detect CUDA wheel tag if --cuda auto
if [[ "${CUDA_MODE}" == "auto" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    CUDA_VER="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9]\+\.[0-9]\+\).*/\1/p' | head -n 1)"
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)"
    CUDA_MAJ="${CUDA_VER%%.*}"
    CUDA_MIN="${CUDA_VER#*.}"
    if [[ -n "${CUDA_MAJ}" && ( "${CUDA_MAJ}" -gt 12 || ( "${CUDA_MAJ}" -eq 12 && "${CUDA_MIN}" -ge 8 ) ) ]]; then
      CUDA_MODE="cu128"
    elif [[ -n "${CUDA_MAJ}" && "${CUDA_MAJ}" -eq 12 && "${CUDA_MIN}" -ge 6 ]]; then
      CUDA_MODE="cu126"
    elif [[ -n "${CUDA_MAJ}" && "${CUDA_MAJ}" -eq 12 && "${CUDA_MIN}" -ge 4 ]]; then
      CUDA_MODE="cu124"
    else
      CUDA_MODE="cu124"
    fi
    echo "[3/5] Detected GPU: ${GPU_NAME:-NVIDIA} (Driver CUDA ${CUDA_VER:-unknown}) -> PyTorch index: ${CUDA_MODE}"
  else
    CUDA_MODE="cpu"
    echo "[3/5] No NVIDIA GPU detected -> installing CPU PyTorch."
  fi
else
  echo "[3/5] Using requested PyTorch CUDA mode: ${CUDA_MODE}"
fi

# 4) Create Python 3.12 venv and install PyTorch + RL/MuJoCo/Vision/YOLO stack
echo "[4/5] Creating venv (${VENV_DIR}) and installing Python packages..."
uv venv "${VENV_DIR}" --python "${PYTHON_VER}" --allow-existing

VENV_PY="${VENV_DIR}/bin/python"
if [[ "${CUDA_MODE}" == "cpu" ]]; then
  uv pip install --python "${VENV_PY}" torch torchvision
else
  uv pip install --python "${VENV_PY}" torch torchvision \
    --index-url "https://download.pytorch.org/whl/${CUDA_MODE}"
fi

uv pip install --python "${VENV_PY}" \
  "mujoco==3.11.0" \
  "gymnasium==1.3.0" \
  "stable-baselines3==2.9.2" \
  "opencv-python>=4.11,<5" \
  "PyYAML==6.0.3" \
  "tensorboard>=2.20" \
  "imageio[ffmpeg]" \
  "ultralytics>=8.3"

# 5) Self-verification
if [[ "${SKIP_CHECK}" -eq 0 ]]; then
  echo "[5/5] Running environment self-check..."
  (
    cd "${REPO_ROOT}"
    MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "${VENV_PY}" -c "
import os, sys, torch, mujoco, cv2, gymnasium, stable_baselines3, ultralytics
from phase2.final_policy import load_policy_cpu, verify_actor_isolation

print('  Python   :', sys.version.split()[0])
print('  PyTorch  :', torch.__version__, '| CUDA:', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
print('  MuJoCo   :', mujoco.__version__, '| SB3:', stable_baselines3.__version__, '| OpenCV:', cv2.__version__)

m = mujoco.MjModel.from_xml_path('models/pick_place_scene.xml')
r = mujoco.Renderer(m, height=480, width=640)
r.close()
print('  EGL      : OK (640x480 offscreen render)')

pol = load_policy_cpu('models_rl/cand_c_phase2_best.zip')
iso = verify_actor_isolation(pol)
print('  Policy   : OK (critic_sens=', iso['max_critic_sensitivity'], ')')

yolo_pt = os.path.expanduser('~/week7/week07_vision_control/models/v0_synth_r1_20261130.pt')
if os.path.isfile(yolo_pt):
    y = ultralytics.YOLO(yolo_pt)
    print('  YOLO     : OK (classes=', y.names, ')')
else:
    print('  YOLO     : package OK (weights not extracted yet at', yolo_pt, ')')
"
  )
else
  echo "[5/5] Skipping self-check."
fi

echo ""
echo "=== Setup Complete! ==="
echo "Activate anytime with:"
echo "  source ${VENV_DIR}/bin/activate"
echo "Recommended env vars for training:"
echo "  export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
