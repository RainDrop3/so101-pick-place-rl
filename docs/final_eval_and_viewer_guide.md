# 최종 평가 및 Viewer 실행 안내서 — CPU 전용 버전 (`release/6dof-cpu`)

본 문서는 **GPU/CUDA 없이 원래 실습 환경(`~/week12/.venv`, `torch==2.9.1+cpu`) 또는 Windows CPU 환경**만으로 공식 평가(`Seed 0~9`), 1.0× 무편집 영상 녹화, 실시간 3D Viewer, 최종 제출 압축파일 패키징을 실행하는 안내서입니다.

---

## 1. 12주차 실습(`practice.md`) vs 텀프로젝트 CPU 전용(`release/6dof-cpu`) 대응표

| 목적 | 12주차 실습 (`week12_sac`) | 텀프로젝트 CPU 전용 (`release/6dof-cpu`) |
|---|---|---|
| **가상환경** | `source ~/week12/.venv/bin/activate` | **동일 (`source ~/week12/.venv/bin/activate`)** |
| **작업 폴더** | `~/week12/sac_lab` | `/home/yangys/emb_wt/release-6dof-cpu` |
| **최종 모델** | `outputs/baseline/policy_final.zip` | `models_rl/cand_c_phase2_best.zip` *(CPU 포터블)* |
| **공식 평가** | `python3 -m week12_sac.evaluate --run baseline` | `python3 evaluate_final.py --official` |
| **평가 + 영상 녹화** | *(별도 없음)* | `python3 evaluate_final.py --official --record-video` |
| **실시간 Viewer** | `python3 -m week12_sac.visualize --run baseline` | `python3 visualize_final.py --official` |
| **Windows CPU 고정** | `run_on_cpu.py --mode evaluate` | `run_on_cpu.py --mode evaluate --official` |

---

## 2. 실행 절차 (WSL2 `~/week12/.venv`, 환경변수 불필요)

```bash
# 1) 원래 12주차 CPU 가상환경 활성화 & 브랜치 폴더 이동
source ~/week12/.venv/bin/activate
cd /home/yangys/emb_wt/release-6dof-cpu

# 2) 공식 Seed 0~9 10회 단발 평가 + 제출용 1.0x 무편집 듀얼뷰 영상 녹화
python3 evaluate_final.py --official --record-video
```

- **자동 생성 결과 (`outputs/final_6dof/evaluation_official/`)**:
  - `evaluation_summary.json` — 전체 성공률, 경계 마진 평균/최소, `|yaw|`, 충돌 횟수, `monitor` 여유, 24D Actor 격리 검증
  - `evaluation_episodes.csv` — 10회 각각의 회차·Seed·시작 배치 `(x, y, yaw)`·성공 여부·종료 원인·소요 시간·마진
  - `official_seed0_9.mp4` — `1280×544 @ 20 FPS` (1.0× 무배속·무편집, `FRONT VIEW | TOP VIEW` 듀얼뷰 + 상단 HUD + 마지막 10회 요약 화면)

*(참고: 내부에서 `torch.set_num_threads(1)`, `device="cpu"`, Linux 오프스크린 `MUJOCO_GL=egl`을 자동 처리하므로 별도 환경변수를 붙이지 않아도 됩니다.)*

---

## 3. 실시간 3D Viewer 실행 (WSLg / Windows Desktop)

```bash
# WSLg GUI 세션
source ~/week12/.venv/bin/activate
cd /home/yangys/emb_wt/release-6dof-cpu
python3 visualize_final.py --official

# Windows PowerShell
& $python .\run_on_cpu.py --mode visualize --official
```
- **조작 키**: `Space` 일시정지/재개, `Q`/`Esc` 종료, 마우스 회전/확대.
- GUI가 없는 WSL2 터미널에서는 2절의 `official_seed0_9.mp4`를 Windows 탐색기나 VS Code에서 바로 재생하시면 됩니다.

---

## 4. 제출용 ZIP 패키징 및 재실행 확인

```bash
cd /home/yangys/emb_wt/release-6dof-cpu
git archive --format=zip --prefix=so101_6dof_cpu_final/ -o ../so101_6dof_cpu_submission.zip HEAD
```

압축 해제 후 CPU 환경에서 재실행 검증:
```bash
mkdir -p /tmp/check_cpu && unzip -q /home/yangys/emb_wt/so101_6dof_cpu_submission.zip -d /tmp/check_cpu
cd /tmp/check_cpu/so101_6dof_cpu_final
~/week12/.venv/bin/python evaluate_final.py --mode clean --seeds 100
rm -rf /tmp/check_cpu
```
