# 최종 평가 및 Viewer / 영상 녹화 실행 안내서 (`release/6dof-final`)

본 문서는 12주차 실습(`practice.md`의 `week12_sac.evaluate` / `week12_sac.visualize`)과 동일한 흐름으로, 텀프로젝트 Advanced(6-DOF Pick-and-Place) 최종 모델 **`models_rl/cand_c_phase2_best.zip`**의 **공식 평가(`Seed 0~9`)**, **실시간 Viewer**, **제출용 1.0× 무편집 영상 녹화**, **최종 제출 압축파일 패키징**을 직접 실행하는 방법을 정리한 가이드입니다.

---

## 1. 12주차 실습 명령어 vs 텀프로젝트 최종 명령어 대응표

| 목적 | 12주차 실습 (`week12_sac`, Push) | 텀프로젝트 최종 (`release/6dof-final`, 6-DOF Pick-and-Place) |
|---|---|---|
| **작업 폴더** | `~/week12/sac_lab` | `/home/yangys/emb_wt/release-6dof-final` |
| **Python 환경** | `~/week12/.venv/bin/python` | `/home/yangys/miniforge3/envs/lerobot/bin/python` |
| **최종 정책 파일** | `outputs/baseline/policy_final.zip` | `models_rl/cand_c_phase2_best.zip` |
| **공식 최종 평가** | `python3 -m week12_sac.evaluate --run baseline` | `python evaluate_final.py --official` |
| **제출용 영상 녹화** *(WSL2 헤드리스 추천)* | *(별도 없음)* | `MUJOCO_GL=egl python evaluate_final.py --official --record-video` |
| **실시간 GUI Viewer** *(WSLg / Windows)* | `python3 -m week12_sac.visualize --run baseline` | `python visualize_final.py --official` |
| **평가 결과 파일** | `evaluation_summary.json`, `evaluation_episodes.csv` | `outputs/final_6dof/evaluation_official/evaluation_summary.json`, `evaluation_episodes.csv` |

---

## 2. 실행 전 준비 (작업 폴더 이동 및 무결성 확인)

```bash
cd /home/yangys/emb_wt/release-6dof-final

# 1) 현재 브랜치가 release/6dof-final인지 확인
git status

# 2) models/ 원본 XML·STL이 무수정인지 확인 (출력 없음 = 정상)
git diff test1 -- models/

# 3) 최종 모델 파일 존재 확인 (3.3 MB)
ls -lh models_rl/cand_c_phase2_best.zip
```

---

## 3. 공식 최종 평가 (`Seed 0~9`, 10회) + 제출용 1.0× 영상 녹화

> **권장**: WSL2 환경에서는 아래 명령 **한 줄로** 공식 `Seed 0~9` 정량 평가(`JSON`/`CSV`)와 `TERM_PROJECT.pdf` 제출용 1.0× 무편집 듀얼뷰 MP4 녹화를 동시에 완료할 수 있습니다.

```bash
cd /home/yangys/emb_wt/release-6dof-final

MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/yangys/miniforge3/envs/lerobot/bin/python evaluate_final.py \
  --official --record-video
```

### 3.1 생성되는 출력 파일 (`outputs/final_6dof/evaluation_official/`)

| 파일명 | 내용 및 용도 |
|---|---|
| **`evaluation_summary.json`** | 전체 성공 횟수/성공률, 경계 마진 평균·최소(mm), `\|yaw_mod_90\|` 평균(°), 평균 완료 시간(s), 충돌 횟수, `monitor_collision` 최소 여유(mm), 퍼널 6단계 집계, 24D Actor 격리 검증 결과(`max_critic_sensitivity = 0.0`) |
| **`evaluation_episodes.csv`** | 10회(`Seed 0~9`) 각각의 `trial`, `seed`, 시작 배치(`spawn_x`, `spawn_y`, `spawn_yaw_deg`), `is_success`, `termination_reason`, `elapsed_time_s`, `margin_mm`, `final_abs_ym90_deg`, 충돌 여부, 퍼널 단계 — **보고서 10회 결과표에 그대로 활용** |
| **`official_seed0_9.mp4`** | **제출물 ③ (시뮬레이션 영상 1개)**: `1280×544 @ 20 FPS` (정확히 1.0× 무배속·무편집), 좌측 `FRONT VIEW` + 우측 `TOP VIEW` 듀얼뷰, 상단 HUD(회차·Seed·경과시간·단계·인양 높이·경계 마진·2.0초 유지 타이머) + 마지막 10회 전체 성공 여부·성공률 요약 카드 포함 |

### 3.2 영상 없이 숫자 평가만 빠르게 실행할 때
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/yangys/miniforge3/envs/lerobot/bin/python evaluate_final.py --official
```

### 3.3 개발 검증셋 (`Seed 100~129`, Clean / Standard-Stress / Hard-Stress) 재현 평가
```bash
# 빠른 1회 스모크 테스트 (Seed 100, Clean + 영상 테스트)
MUJOCO_GL=egl OMP_NUM_THREADS=1 \
  /home/yangys/miniforge3/envs/lerobot/bin/python evaluate_final.py \
  --mode clean --seeds 100 --record-video

# 30회 × 3단계 스트레스 전체 벤치마크
OMP_NUM_THREADS=1 \
  /home/yangys/miniforge3/envs/lerobot/bin/python evaluate_final.py --mode all
```

---

## 4. 실시간 Viewer로 동작 확인하기 (`visualize_final.py` / MP4 재생)

### 방법 A: WSL2 헤드리스 환경 (가장 안정적 — 생성된 MP4 재생)
WSL2 터미널에 GUI(`DISPLAY` / `WAYLAND_DISPLAY`)가 연결되지 않은 경우, 3절에서 생성된 MP4를 Windows 탐색기 또는 VS Code에서 직접 열어 확인합니다.
- **Windows 경로**: `\\wsl$\Ubuntu\home\yangys\emb_wt\release-6dof-final\outputs\final_6dof\evaluation_official\official_seed0_9.mp4`
- `FRONT VIEW`(파지·인양 높이·해제 확인)와 `TOP VIEW`(50×50 mm 목표 정사각형 4꼭짓점 안착 확인)가 동시에 보입니다.

### 방법 B: 실시간 MuJoCo 3D Viewer 창 띄우기 (`WSLg` 또는 Windows Desktop)
GUI 디스플레이(`DISPLAY` 또는 `WAYLAND_DISPLAY`)가 활성화된 환경에서는 마우스로 시점을 돌리며 실시간 3D로 관찰할 수 있습니다:

```bash
cd /home/yangys/emb_wt/release-6dof-final

# 개발 시드 100~104 실시간 재생 (1.0x)
OMP_NUM_THREADS=1 /home/yangys/miniforge3/envs/lerobot/bin/python visualize_final.py --seeds 100 101 102 103 104

# 공식 시드 0~9 실시간 재생 (1.0x)
OMP_NUM_THREADS=1 /home/yangys/miniforge3/envs/lerobot/bin/python visualize_final.py --official

# 0.5x 슬로우 모션으로 파지/소프트-드롭 정밀 관찰
OMP_NUM_THREADS=1 /home/yangys/miniforge3/envs/lerobot/bin/python visualize_final.py --seeds 100 --speed 0.5
```
- **조작 키**: `Space` = 일시정지/재개, `Q` 또는 `Esc` = 종료, 마우스 드래그/휠 = 자유 시점 회전·확대.

---

## 5. 최종 제출 압축파일 패키징 및 재실행 검증 (`TERM_PROJECT.pdf` 제출물 ①)

### 5.1 제출용 ZIP 생성
```bash
cd /home/yangys/emb_wt/release-6dof-final

# (선택) 공식 Seed 0~9 평가 결과(JSON/CSV)도 브랜치에 기록하려면:
# cp outputs/final_6dof/evaluation_official/evaluation_summary.json results/official_seed0_9_summary.json
# cp outputs/final_6dof/evaluation_official/evaluation_episodes.csv results/official_seed0_9_episodes.csv
# git add results/official_seed0_9_* && git commit -m "eval(official): add Seed 0..9 summary and episodes"

# 깔끔한 제출용 ZIP 생성 (__pycache__, 임시 outputs/ 제외, 모델 .zip 포함)
git archive --format=zip --prefix=so101_6dof_final/ -o ../so101_6dof_final_submission.zip HEAD

# 핵심 파일 포함 여부 확인
unzip -l ../so101_6dof_final_submission.zip | grep -E "cand_c_phase2_best|evaluate_final|visualize_final|README_SUBMISSION|phase1/|phase2/"
```

### 5.2 압축 해제 후 독립 재실행 테스트 (제출 전 필수)
```bash
mkdir -p /tmp/check_submission
unzip -q /home/yangys/emb_wt/so101_6dof_final_submission.zip -d /tmp/check_submission
cd /tmp/check_submission/so101_6dof_final

OMP_NUM_THREADS=1 /home/yangys/miniforge3/envs/lerobot/bin/python evaluate_final.py --mode clean --seeds 100
rm -rf /tmp/check_submission
```

---

## 6. 최종 제출물 3종 체크리스트 (`TERM_PROJECT.pdf` p.6~7)

- [ ] **제출물 ① 소스코드 압축파일**: `so101_6dof_final_submission.zip` (소스코드 + `models_rl/cand_c_phase2_best.zip` + 설정 + `requirements.txt` + `README_SUBMISSION.md`)
- [ ] **제출물 ② 최종 보고서 PDF**: Task·구현 방법(관측/Action/Reward/실물 대응) + `Seed 0~9` 10회 결과표(`evaluation_episodes.csv`) + 비교실험(Phase 0~2) + 문제 해결·분석 + 팀원별 기여표
- [ ] **제출물 ③ 시뮬레이션 영상 1개**: `outputs/final_6dof/evaluation_official/official_seed0_9.mp4` (10회 전체, 회차 내부 무편집·1.0× 무배속, 회차·Seed·경과시간 표시 + 마지막 10회 성공 여부·성공률 요약)

---

## 7. 문제 해결 (Troubleshooting)

| 증상 | 원인 및 해결 |
|---|---|
| `visualize_final.py` 실행 시 `GUI 디스플레이가 연결되어 있지 않습니다` | WSL2 터미널이 헤드리스 상태입니다. `MUJOCO_GL=egl ... evaluate_final.py --official --record-video`로 MP4를 생성해 Windows에서 재생하거나, WSLg GUI가 켜진 터미널에서 실행하세요. |
| `evaluate_final.py --record-video` 실행 시 OpenGL / GLFW 오류 | `MUJOCO_GL=egl` 환경변수를 붙여 실행하세요 (`osmesa` 미설치, `glfw` 헤드리스 불가). |
| `No module named phase1` 또는 `phase2` | 반드시 `/home/yangys/emb_wt/release-6dof-final` 디렉터리에서 실행하세요. |
| WSL2 메모리 부족(OOM) 우려 | `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`을 유지하고 단일 프로세스로 실행하세요 (`evaluate_final.py`는 단일 환경 재사용으로 메모리 사용량이 매우 적습니다). |
