#!/usr/bin/env bash
# 410호 실습실 PC (Ubuntu 22.04 WSL2 + ROS 2 Humble) 전용 Python 3.10 통합 환경 구축 스크립트.
# - ROS 2 Humble(rclpy, cv_bridge)는 시스템 /usr/bin/python3.10 및 NumPy 1.x(<2) ABI가 필수입니다.
# - Miniforge/Conda(Python 3.12/3.13)가 PATH에 먼저 잡히는 충돌을 방지합니다.
#
# 사용법:
#   bash real_deploy/scripts/setup_ros2_py310_env.sh [VENV_DIR]
#   (기본 VENV_DIR: ~/ros2_rl_venv)

set -euo pipefail

VENV_DIR="${1:-$HOME/ros2_rl_venv}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "=== [1/5] Checking ROS 2 Humble & /usr/bin/python3.10 ==="
if [ ! -f "/opt/ros/humble/setup.bash" ]; then
  echo "[ERROR] /opt/ros/humble/setup.bash 를 찾을 수 없습니다."
  echo "        ROS 2 Humble이 설치된 Ubuntu 22.04 (410호 실습실 PC 또는 WSL2)에서 실행하세요."
  exit 1
fi
if [ ! -x "/usr/bin/python3.10" ]; then
  echo "[ERROR] /usr/bin/python3.10 이 없습니다."
  exit 1
fi

# Strip conda/miniforge paths from subshell so system Python 3.10 & ROS 2 Humble take precedence
CLEAN_PATH="$(echo "$PATH" | tr ':' '\n' | grep -vE 'conda|miniforge|mamba|\.venv' | paste -sd ':' -)"
export PATH="$CLEAN_PATH"
unset CONDA_PREFIX CONDA_DEFAULT_ENV VIRTUAL_ENV PYTHONPATH || true

# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash

echo "=== [2/5] Creating Python 3.10 --system-site-packages venv at ${VENV_DIR} ==="
if [ ! -f "${VENV_DIR}/pyvenv.cfg" ]; then
  /usr/bin/python3.10 -m venv --system-site-packages "${VENV_DIR}"
fi
touch "${VENV_DIR}/COLCON_IGNORE"
# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1

echo "=== [3/5] Installing CPU RL stack pinned to NumPy < 2 (cv_bridge ABI safe) ==="
python3 -m pip install --upgrade pip
python3 -m pip install \
  "numpy==1.26.4" \
  "PyYAML>=6.0,<7" \
  "gymnasium==1.3.0" \
  "mujoco==3.11.0" \
  "opencv-python==4.11.0.86"
python3 -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.5.1+cpu" || \
  python3 -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python3 -m pip install "stable-baselines3==2.9.2" --no-deps
python3 -m pip install "cloudpickle>=3.0" "pandas" "matplotlib>=3.5,<4"

# Enforce NumPy < 2 in case any wheel tried to bump it
python3 -m pip install --force-reinstall --no-deps "numpy==1.26.4"

echo "=== [4/5] Verifying ROS 2 Humble + RL single-process imports ==="
cd "${REPO_ROOT}"
python3 real_deploy/scripts/preflight_ros2_check.py --skip-live

echo "=== [5/5] Done! Activate on each terminal with: ==="
echo "  conda deactivate 2>/dev/null || true"
echo "  source /opt/ros/humble/setup.bash"
echo "  source ${VENV_DIR}/bin/activate"
echo "  export ROS_DOMAIN_ID=<TEAM_ID> ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp OMP_NUM_THREADS=1"
