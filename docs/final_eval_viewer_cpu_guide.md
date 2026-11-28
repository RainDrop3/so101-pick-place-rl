# 최종 평가 및 Viewer 통합 실행 가이드 — CPU 전용 (`release/6dof-cpu`)

본 문서는 **`release/6dof-cpu` 브랜치(`/home/yangys/emb_wt/release-6dof-cpu`)**에서 **CPU 전용 환경(`~/week12/.venv`, `torch==2.9.1+cpu`)**으로 공식 평가(`Seed 0~9`), 1.0× 무편집 영상 녹화, 실시간 3D Viewer, 제출 패키징을 실행하는 전체 방법을 **① 환경변수 생략(자동) 방식**과 **② 환경변수 명시(권장/안전) 방식** 모두 포함해 정리한 문서입니다.

---

## 1. 12주차 실습(`practice.md`) 명령어와의 대응표

| 목적 | 12주차 실습 (`week12_sac`, Push) | 텀프로젝트 CPU 전용 (`release/6dof-cpu`) |
|---|---|---|
| **가상환경** | `source ~/week12/.venv/bin/activate` | **동일 (`source ~/week12/.venv/bin/activate`)** |
| **작업 폴더** | `~/week12/sac_lab` | `/home/yangys/emb_wt/release-6dof-cpu` |
| **최종 정책 모델** | `outputs/baseline/policy_final.zip` | `models_rl/cand_c_phase2_best.zip` *(CPU 포터블)* |
| **공식 최종 평가** | `python3 -m week12_sac.evaluate --run baseline` | `python3 evaluate_final.py --official` |
| **평가 + 영상 녹화** | *(별도 없음)* | `python3 evaluate_final.py --official --record-video` |
| **실시간 3D Viewer** | `python3 -m week12_sac.visualize --run baseline` | `python3 visualize_final.py --official` |
| **Windows CPU 고정** | `run_on_cpu.py --mode evaluate` | `run_on_cpu.py --mode evaluate --official` |

---

## 2. 실행 시 사용하는 환경변수 정리

| 환경변수 | 권장값 | 역할 및 필요 이유 |
|---|---|---|
| **`CUDA_VISIBLE_DEVICES`** | `""` (빈 문자열) | GPU(CUDA)를 완전히 숨겨 **100% 순수 CPU 모드**로 강제 실행 (GPU가 있는 PC에서도 CPU 환경 재현 검증용) |
| **`MUJOCO_GL`** | `egl` *(Linux/WSL2)* | GUI 창 없는 WSL2 터미널에서 오프스크린 영상 녹화(`--record-video`) 시 사용하는 렌더러 지정 *(Windows 데스크톱은 미지정 시 `glfw` 자동 사용)* |
| **`OMP_NUM_THREADS`** | `1` | PyTorch·MuJoCo 내부 OpenMP CPU 스레드를 1개로 제한 → 스레드 경합·메모리 급증(OOM) 방지 |
| **`OPENBLAS_NUM_THREADS`** | `1` | NumPy 행렬 연산(OpenBLAS) 스레드를 1개로 제한 → WSL2(`7.6 GiB` RAM) 안정화 |
| **`PYTHONDONTWRITEBYTECODE`** | `1` | `__pycache__` 폴더 생성을 막아 작업 디렉터리를 깔끔하게 유지 (`practice.md` 동일) |

> **자동 vs 명시**: `evaluate_final.py`와 `visualize_final.py` 내부에 `torch.set_num_threads(1)`, `device="cpu"`, Linux `--record-video` 시 `MUJOCO_GL=egl`이 기본 내장되어 있어 **생략해도 동작**합니다. 다만 `OPENBLAS_NUM_THREADS=1`과 `CUDA_VISIBLE_DEVICES=""`는 프로세스 시작 전에 적용되어야 하므로, **안정성이 중요한 공식 평가·녹화 시에는 환경변수를 명시하는 방식을 권장**합니다.

---

## 3. 최종 평가 (`Seed 0~9`, 10회) + 제출용 1.0× 무편집 영상 녹화

### 방법 3-A. 환경변수 명시 실행 *(권장 — WSL2 / Linux)*

**① 가상환경을 켜고 실행하는 방법**
```bash
source ~/week12/.venv/bin/activate
cd /home/yangys/emb_wt/release-6dof-cpu

# 공식 Seed 0~9 10회 평가 + 제출용 1.0x 듀얼뷰 영상 녹화 (한 번에 완료)
CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python3 evaluate_final.py --official --record-video
```

**② 가상환경 활성화 없이 Python 절대경로로 바로 실행하는 방법**
```bash
cd /home/yangys/emb_wt/release-6dof-cpu

CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  /home/yangys/week12/.venv/bin/python evaluate_final.py --official --record-video
```

**③ 환경변수를 현재 터미널 세션에 한 번만 `export` 해두고 여러 번 실행하는 방법**
```bash
source ~/week12/.venv/bin/activate
export CUDA_VISIBLE_DEVICES=""
export MUJOCO_GL=egl
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

cd /home/yangys/emb_wt/release-6dof-cpu
python3 evaluate_final.py --official --record-video
```

### 방법 3-B. 환경변수 생략(간편) 실행
```bash
source ~/week12/.venv/bin/activate
cd /home/yangys/emb_wt/release-6dof-cpu

# 영상 녹화 포함
python3 evaluate_final.py --official --record-video

# 영상 없이 숫자 평가(JSON/CSV)만 빠르게 실행
python3 evaluate_final.py --official
```

### 방법 3-C. Windows PowerShell 실행 (환경변수 포함)
```powershell
$project = "C:\lab\release-6dof-cpu"          # 복사한 경로에 맞게 수정
$python  = "C:\lab\week12\.venv\Scripts\python.exe"
Set-Location -LiteralPath $project

$env:CUDA_VISIBLE_DEVICES = ""
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"

# 공식 Seed 0~9 평가 + 영상 녹화 (Windows는 MUJOCO_GL 미지정 = glfw 자동)
& $python .\run_on_cpu.py --mode evaluate --official --record-video
```

### 3.4 생성되는 출력 파일 (`outputs/final_6dof/evaluation_official/`)

| 파일명 | 내용 및 용도 |
|---|---|
| **`evaluation_summary.json`** | 전체 성공 횟수/성공률, 경계 마진 평균·최소(mm), `\|yaw_mod_90\|` 평균(°), 평균 완료 시간(s), 충돌 횟수, `monitor` 최소 여유(mm), 6단계 퍼널 집계, 24D Actor 격리 검증(`max_critic_sensitivity = 0.0`) |
| **`evaluation_episodes.csv`** | 10회(`Seed 0~9`) 각각의 회차·Seed·시작 배치 `(x, y, yaw)`·성공 여부·종료 원인·소요 시간·마진·퍼널 단계 *(보고서 10회 결과표에 바로 활용)* |
| **`official_seed0_9.mp4`** | **제출물 ③ (시뮬레이션 영상 1개)**: `1280×544 @ 20 FPS` (1.0× 무배속·무편집), `FRONT VIEW | TOP VIEW` 듀얼뷰 + 상단 HUD(회차·Seed·경과시간·단계·인양 높이·마진·2.0초 유지 타이머) + 마지막 10회 요약 카드 포함 |

### 3.5 개발 검증셋 (`Seed 100~129`) 스모크/벤치마크 실행 (참고)
```bash
# 1회 빠른 동작 확인 + 영상 테스트 (Seed 100, Clean)
CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 evaluate_final.py --mode clean --seeds 100 --record-video

# 30회 × 3단계 스트레스(Clean / Standard-Stress / Hard-Stress) 전체 벤치마크
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 evaluate_final.py --mode all
```

---

## 4. Viewer로 동작 확인하기

### 방법 4-A. 헤드리스 WSL2 — 생성된 듀얼뷰 MP4 재생 *(가장 안정적)*
WSL2 터미널에 GUI가 연결되지 않은 경우, 3절에서 생성된 `official_seed0_9.mp4`를 Windows 탐색기 또는 VS Code에서 직접 열어 확인합니다.
- **경로**: `\\wsl$\Ubuntu\home\yangys\emb_wt\release-6dof-cpu\outputs\final_6dof\evaluation_official\official_seed0_9.mp4`

### 방법 4-B. 실시간 3D MuJoCo Viewer (`visualize_final.py`) — WSLg / Windows Desktop
GUI 디스플레이(`DISPLAY` 또는 `WAYLAND_DISPLAY`)가 켜진 환경에서는 마우스로 시점을 회전하며 실시간 3D로 확인할 수 있습니다:

```bash
# WSLg GUI 터미널 (환경변수 명시)
source ~/week12/.venv/bin/activate
cd /home/yangys/emb_wt/release-6dof-cpu

# 개발 시드 100~104 실시간 재생 (1.0x)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 visualize_final.py --seeds 100 101 102 103 104

# 공식 시드 0~9 실시간 재생 (1.0x)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 visualize_final.py --official

# 0.5x 슬로우 모션으로 파지·소프트-드롭 정밀 관찰
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 visualize_final.py --seeds 100 --speed 0.5
```

```powershell
# Windows PowerShell
& $python .\run_on_cpu.py --mode visualize --official
```

- **조작 키**: `Space` = 일시정지/재개, `Q` 또는 `Esc` = 종료, 마우스 드래그/휠 = 시점 회전·확대.
- *(주의: 실시간 Viewer를 띄울 때는 **`MUJOCO_GL=egl`을 설정하지 마세요** — `egl`은 창 없는 오프스크린 전용이므로, `export MUJOCO_GL=egl`을 했었다면 `unset MUJOCO_GL` 후 `visualize_final.py`를 실행해야 GUI 창이 열립니다.)*

---

## 5. 최종 제출 압축파일 패키징 및 CPU 재실행 검증

```bash
cd /home/yangys/emb_wt/release-6dof-cpu

# 1) models/ 원본 무수정 최종 확인 (출력 없음 = 정상)
git diff test1 -- models/

# 2) 제출용 ZIP 생성 (소스코드 + models/ + cand_c_phase2_best.zip + 설정 + 문서)
git archive --format=zip --prefix=so101_6dof_cpu_final/ -o ../so101_6dof_cpu_submission.zip HEAD

# 3) 압축 해제 후 순수 CPU 독립 재실행 검증
mkdir -p /tmp/check_cpu_sub
unzip -q /home/yangys/emb_wt/so101_6dof_cpu_submission.zip -d /tmp/check_cpu_sub
cd /tmp/check_cpu_sub/so101_6dof_cpu_final
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/yangys/week12/.venv/bin/python evaluate_final.py --mode clean --seeds 100
rm -rf /tmp/check_cpu_sub
```

---

## 6. 제출물 3종 최종 체크리스트 (`TERM_PROJECT.pdf` p.6~7)

- [ ] **제출물 ① 소스코드 압축파일**: `so101_6dof_cpu_submission.zip` (소스코드 + `models_rl/cand_c_phase2_best.zip` + 설정 + `requirements.txt` + `README_SUBMISSION.md`)
- [ ] **제출물 ② 최종 보고서 PDF**: Task·구현 방법 + `Seed 0~9` 10회 결과표(`evaluation_episodes.csv`) + 비교실험(Phase 0~2) + 문제 해결·분석 + 팀원별 기여표
- [ ] **제출물 ③ 시뮬레이션 영상 1개**: `outputs/final_6dof/evaluation_official/official_seed0_9.mp4` (10회 전체, 회차 내부 1.0× 무편집, 회차·Seed·경과시간 HUD + 마지막 10회 성공 여부·성공률 요약)

---

## 7. 트러블슈팅

| 증상 | 원인 및 해결 |
|---|---|
| `visualize_final.py` 실행 시 창이 안 열림 / EGL 오류 | `export MUJOCO_GL=egl`이 남아 있으면 `unset MUJOCO_GL` 실행; GUI 없는 헤드리스 WSL2에서는 `evaluate_final.py --official --record-video`로 MP4를 생성해 Windows에서 재생 |
| `--record-video` 실행 시 `GLFWError: DISPLAY missing` | Linux/WSL2에서는 `MUJOCO_GL=egl`을 붙여 실행 (최신 `evaluate_final.py`에서는 자동 설정됨) |
| `ModuleNotFoundError: No module named 'phase1'` | `/home/yangys/emb_wt/release-6dof-cpu` 디렉터리로 이동한 뒤 실행 |
| `numpy._core` 모델 로딩 오류 | 반드시 `release/6dof-cpu` 브랜치의 포터블 `models_rl/cand_c_phase2_best.zip` 사용 (`load_policy_cpu()` 내장) |
