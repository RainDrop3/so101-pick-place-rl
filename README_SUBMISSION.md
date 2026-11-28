# SO-101 6-DOF Pick-and-Place CPU 전용 완성본 (`release/6dof-cpu`)

본 브랜치는 GPU/CUDA 없이 **원래 실습 환경(`~/week12/.venv`, `torch==2.9.1+cpu`, `numpy==1.26.4`) 및 Windows CPU 환경**에서 그대로 평가·시각화·영상 녹화·재학습까지 실행되도록 구성한 **100% CPU 전용 완성본**입니다.

---

## 1. 최종 모델 요약 (`CandC-Phase2-Final`, CPU 포터블)
- **정책 체크포인트**: `models_rl/cand_c_phase2_best.zip` (`AsymmetricLayerNormSACPolicy`, Seed 777, CPU `numpy 1.26.4` + `torch 2.9.1+cpu` 포맷으로 재저장 완료 — 기존 GPU 학습 가중치와 행동 오차 `0.0` 완전 일치)
- **호환성**: `phase2.final_policy.load_policy_cpu()`로 **Python 3.11/3.12/3.13 · NumPy 1.26/2.x · CPU PyTorch** 전 환경에서 추가 설정 없이 바로 로딩 가능
- **개발 검증 성능 (`Seed 100~129`, 30회 × 3단계 스트레스)**:
  - **Clean**: `100.0% (30/30)` | 마진 `+9.55 mm` (최소 `+6.86 mm`) | `|yaw| = 4.99°` | 충돌 `0.0%`
  - **Standard-Stress**: `100.0% (30/30)` | 마진 `+8.43 mm` (최소 `+5.51 mm`) | `|yaw| = 4.87°` | 충돌 `0.0%`
  - **Hard-Stress**: `100.0% (30/30)` | 마진 `+6.95 mm` (최소 `+1.82 mm`) | `|yaw| = 4.50°`

---

## 2. 실행 방법 (CPU 전용 `~/week12/.venv` 기준)

### ① 가상환경 준비 (기존 `~/week12/.venv` 그대로 사용 가능)
```bash
source ~/week12/.venv/bin/activate
cd /home/yangys/emb_wt/release-6dof-cpu
```
*(새 PC에 새로 설치하는 경우 — `practice.md`와 동일한 CPU 전용 설치)*
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -r requirements.txt
```

### ② 공식 최종 평가 (`Seed 0~9` 10회) + 제출용 1.0× 무편집 영상 녹화
```bash
python3 evaluate_final.py --official --record-video
```
*(영상 없이 숫자 평가만 실행: `python3 evaluate_final.py --official`)*
- 생성 파일 (`outputs/final_6dof/evaluation_official/`): `evaluation_summary.json`, `evaluation_episodes.csv`, `official_seed0_9.mp4`
- 내부적으로 `torch.set_num_threads(1)`과 CPU 로딩이 자동 적용되므로 별도 환경변수 없이 실행됩니다.

### ③ 실시간 3D Viewer (WSLg / Windows 데스크톱)
```bash
python3 visualize_final.py --official
```

### ④ Windows PowerShell CPU 고정 실행 (`run_on_cpu.py`)
```powershell
& $python .\run_on_cpu.py --mode evaluate --official --record-video
& $python .\run_on_cpu.py --mode visualize --official
```

### ⑤ CPU 재학습 (선택)
```bash
python3 -m phase2.train_phase2_final --device cpu --threads 1 --n-envs 4 --seeds 777
```

---

## 3. 최종 제출 압축파일 패키징
```bash
git archive --format=zip --prefix=so101_6dof_cpu_final/ -o ../so101_6dof_cpu_submission.zip HEAD
```
