# 실행 명령어 빠른 참조표 (Quick Reference)

> **최종 정책 모델**: `models_rl/cand_c_phase2_best.zip` (`AsymmetricLayerNormSACPolicy`, 24D Actor 전용, 순수 CPU)
> **시뮬레이션 기본 환경**: `source ~/week12/.venv/bin/activate` (또는 Windows `run_on_cpu.py`)
> **410호 실물 ROS 2 환경**: `~/ros2_rl_venv` (Ubuntu 22.04 시스템 `/usr/bin/python3.10` + ROS 2 Humble + `numpy==1.26.4`)

---

## 0. 실행 순서 한눈에 보기

| 상황 | 실행할 순서 | 비고 |
|---|---|---|
| **410호 실습실 실물 실행** | **`1.1`** *(최초 1회)* → **`1.2`** → **`1.3`** → **`1.4`** (`① --dry-run` → `② arm_io` 또는 `③ arm_driver` 중 택 1) | 첫 방문 시 `1.2`~`1.3` 사이 [lab410_field_runbook.md](lab410_field_runbook.md) 2절로 서보 영점 1회 확인 권장 |
| **제출용 영상 / 3D Viewer** | **`2.1`** (영상 녹화) 또는 **`2.2`** (3D Viewer) | Viewer 실행 전 `unset MUJOCO_GL` 필수 |
| **최종 제출 직전** | **`3.3`** *(딱 1회)* | `models/` 무오염 확인 + 제출 ZIP 생성 |
| **코드 수정·디버깅 시 (선택)** | `3.1` (오프라인 루프백), `3.2` (자동 테스트), `3.4` (CPU 재학습) | 평소에는 건너뛰기 |

---

## 1. 410호 실습실 실물 실행 명령어

### 1.1 최초 1회: Python 3.10 + ROS 2 Humble 통합 가상환경 구축 (PC)
```bash
conda deactivate 2>/dev/null || true
bash real_deploy/scripts/setup_ros2_py310_env.sh ~/ros2_rl_venv
```

### 1.2 새 터미널마다: DDS 환경 설정 + 사전 자가진단 (PC)
`<TEAM_ID>`는 조 번호로 치환 (Jetson과 반드시 동일하게 설정).
```bash
conda deactivate 2>/dev/null || true
source /opt/ros/humble/setup.bash
source ~/ros2_rl_venv/bin/activate
export ROS_DOMAIN_ID=<TEAM_ID>
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export OMP_NUM_THREADS=1

# 환경·모델 24D 격리·라이브 토픽(/real/joint_states, /top_cam) 일괄 점검
python3 real_deploy/scripts/preflight_ros2_check.py --driver arm_io
```

### 1.3 당일 Top Camera 9점 호모그래피 캘리브레이션 (`< 2.0 mm` 검증)
```bash
python3 -m real_deploy.homography_calib \
  --ros-snapshot \
  --output real_deploy/config/homography.yaml
```
- 클릭 순서(60 mm 격자): `(270,+60) → (270,0)[빨간점] → (270,-60) → (330,+60) → (330,0) → (330,-60) → (390,+60) → (390,0)[목표] → (390,-60)` (우클릭 취소, `Enter` 저장).

### 1.4 실물 정책 실행 (`--dry-run` → 저속 `arm_io` → 고속 `arm_driver`)
```bash
# ① 안전 사전 검증 (토크 OFF · 명령 미발행, 인식 좌표·궤적 시간·모니터 여유만 확인)
python3 -m real_deploy.ros2_node --dry-run --driver arm_io

# ② 실제 로봇 실행 — Week 9 arm_io (저속 안전, 기본 권장)
python3 -m real_deploy.ros2_node --real --driver arm_io

# ③ 실제 로봇 실행 — Week 6 arm_driver (고속, max_vel 1.0~2.0 rad/s)
python3 -m real_deploy.ros2_node --real --driver arm_driver

# (선택) 조별 배정 큐브 색상 또는 비전 모드(hsv_only) 오버라이드
python3 -m real_deploy.ros2_node --real --driver arm_io --color blue --vision-mode hsv_only
```
- **긴급 정지**: `Ctrl+C` (자동 토크 OFF) 또는 물리 전원 차단. 상세 절차는 [lab410_field_runbook.md](lab410_field_runbook.md) 참고.

---

## 2. 공식 최종 평가 (`Seed 0~9`) 및 영상 녹화 · 3D Viewer

```bash
source ~/week12/.venv/bin/activate
```

### 2.1 공식 `Seed 0~9` 10회 평가 + 제출용 1.0× 무편집 듀얼뷰 영상 녹화
```bash
# 권장(WSL2/Linux, 환경변수 명시 — OOM 방지 + 순수 CPU 강제 + EGL 오프스크린)
CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python3 evaluate_final.py --official --record-video

# 간편 실행 (환경변수 자동 내장)
python3 evaluate_final.py --official --record-video

# 영상 없이 JSON/CSV 숫자 평가만 빠르게 실행
python3 evaluate_final.py --official
```
- **출력 위치 (`outputs/final_6dof/evaluation_official/`)**:
  - `official_seed0_9.mp4`: **제출용 1.0× 무편집 영상** (`1280×544 @ 20 FPS`, `FRONT VIEW | TOP VIEW` + HUD)
  - `evaluation_summary.json`, `evaluation_episodes.csv`

### 2.2 실시간 3D MuJoCo Viewer (`visualize_final.py`)
> 주의: GUI 창을 띄울 때는 **`MUJOCO_GL=egl`을 해제(`unset MUJOCO_GL`)**해야 합니다.
```bash
unset MUJOCO_GL

# 공식 Seed 0~9 실시간 1.0x 3D 재생
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 visualize_final.py --official

# 개발 시드 일부 실시간 재생 / 0.5x 슬로우 모션 정밀 관찰
python3 visualize_final.py --seeds 100 101 102
python3 visualize_final.py --seeds 100 --speed 0.5
```
- **조작 키**: `Space` 일시정지/재개, `Q`/`Esc` 종료, 마우스 드래그/휠 시점 회전·확대.

### 2.3 Windows PowerShell CPU 고정 실행 (`run_on_cpu.py`)
```powershell
& C:\lab\week12\.venv\Scripts\python.exe .\run_on_cpu.py --mode evaluate --official --record-video
& C:\lab\week12\.venv\Scripts\python.exe .\run_on_cpu.py --mode visualize --official
```

---

## 3. 기타 검증 · 루프백 · 패키징 · 재학습 명령어

### 3.1 PC 오프라인 실물 파이프라인 루프백 (ROS 2 없이 단독 실행)
```bash
# 스트레치 EGL 비전(조명 ±20%, 노이즈 σ=8) + 드라이버 속도제한 + 50 ms 지연 루프백
MUJOCO_GL=egl OMP_NUM_THREADS=1 python3 -m real_deploy.ros2_node \
  --sim-loopback --driver arm_io --seed 100 --perturb-vision

MUJOCO_GL=egl OMP_NUM_THREADS=1 python3 -m real_deploy.ros2_node \
  --sim-loopback --driver arm_driver --seed 100 --perturb-vision

# 시뮬 기본 호모그래피 재생성
python3 -m real_deploy.homography_calib --from-sim --output real_deploy/config/homography.yaml
```

### 3.2 자동 검증 테스트 스위트
```bash
# ① 실물 배포 4대 검증 (24D 일치 / 스트레치 호모그래피 / arm_driver·arm_io 30시드 / 빈 그립 자율 재파지)
MUJOCO_GL=egl OMP_NUM_THREADS=1 python3 tests/test_real_deploy.py

# ② ROS 2 어댑터 계약·워치독·dry-run 단위 테스트 (Mock ROS 2)
MUJOCO_GL=egl OMP_NUM_THREADS=1 python3 tests/test_ros2_adapter.py

# ③ 개발 검증셋 (Seed 100~129) 3단계 스트레스 벤치마크 (Clean / Standard / Hard)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 evaluate_final.py --mode all
```

### 3.3 최종 제출 압축파일 패키징 & `models/` 무오염 확인
```bash
# models/ 원본 무수정 확인 (출력 없음 = 정상)
git diff c7ac817 -- models/

# 제출용 소스코드·모델·설정 ZIP 생성
git archive --format=zip --prefix=so101_6dof_final/ -o ../so101_6dof_submission.zip HEAD
```

### 3.4 순수 CPU 재학습 (필요 시)
```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 -m phase2.train_phase2_final --device cpu --threads 1 --n-envs 4 --seeds 777
```
