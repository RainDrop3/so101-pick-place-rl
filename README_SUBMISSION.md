# SO-101 6-DOF Pick-and-Place 최종 완성본 (`release/6dof-final`)

본 브랜치는 임베디드 시스템 텀프로젝트 Advanced(단일 큐브 Pick-and-Place)의 **Phase 0(물리 프로브) → Phase 1(6D 4-Step 스킬 SAC) → Phase 2(4축 통제 최적화 & 3-Seed 재현성 검증)** 전체를 거쳐 최종 확정된 정책 모델과 실행 코드를 담고 있습니다.

---

## 1. 최종 모델 요약 (`CandC-Phase2-Final`)
- **정책 체크포인트**: `models_rl/cand_c_phase2_best.zip` (`AsymmetricLayerNormSACPolicy`, Seed 777)
- **핵심 아키텍처**:
  - **6-DOF 폐형식 해석적 IK** (`phase1/kinematics_6d.py`, FK 최대 오차 `5.76e-13 mm`) + **4-Step 최소-저크 스킬 MDP** (`phase1/skill_env.py`)
  - **RLPD LayerNorm 안정화** (Actor/Critic 은닉층 `Linear → LayerNorm → ReLU`)
  - **비대칭 Actor-Critic** (`phase2/final_policy.py`):
    - **Actor**: 실물 가용 센서 **24D 관측만** 사용 (추론 시 `predict_actor_only()`로 특권상태 완전 배제, `max_critic_sensitivity = 0.0` 검증)
    - **Critic**: 학습 시에만 `24D + 9D` 시뮬 특권상태 사용
- **개발 검증 성능 (`Seed 100~129`, 30회 × 3단계 스트레스, `SAC.load()` 재로딩)**:

| 평가 조건 | 3-Seed 평균 ± 표준편차 | 최종 모델 (`cand_c_phase2_best.zip`) | Phase 1 대비 개선폭 |
|---|---:|---:|---:|
| **Clean (명목)** | `100.0% ± 0.0%` / `+9.38 ± 0.12 mm` / `4.19°` | **`100.0%` (30/30)** / **`+9.55 mm`** (`min +6.86`) / `4.99°` | 마진 **`+3.12 mm`** |
| **Standard-Stress** | `100.0% ± 0.0%` / `+8.08 ± 0.25 mm` / `4.44°` | **`100.0%` (30/30)** / **`+8.43 mm`** (`min +5.51`) / `4.87°` | 성공 **`+13.3%p`**, 마진 **`+3.48 mm`** |
| **Hard-Stress** | `95.6% ± 3.1%` / `+6.51 ± 0.32 mm` / `4.73°` | **`100.0%` (30/30)** / **`+6.95 mm`** (`min +1.82`) / `4.50°` | 성공 **`+30.0%p`**, 마진 **`+2.12 mm`** |

---

## 2. 실행 방법

```bash
# 1) 빠른 스모크 체크 (Seed 100, Clean)
OMP_NUM_THREADS=1 /home/yangys/miniforge3/envs/lerobot/bin/python evaluate_final.py --mode clean --seeds 100

# 2) 개발 검증셋 전체 3단계 벤치마크 (Seed 100..129)
OMP_NUM_THREADS=1 /home/yangys/miniforge3/envs/lerobot/bin/python evaluate_final.py --mode all

# 3) 공식 최종 평가 (봉인된 Seed 0..9, Clean / DR OFF)
OMP_NUM_THREADS=1 /home/yangys/miniforge3/envs/lerobot/bin/python evaluate_final.py --official
```

---

## 3. 주요 파일 구성
- `models_rl/cand_c_phase2_best.zip` — 최종 우승 정책 모델 (`3.3 MB`)
- `evaluate_final.py` — 최종 재로딩·24D 격리 검증·평가 스크립트
- `phase1/kinematics_6d.py`, `phase1/reward.py`, `phase1/skill_env.py` — 6-DOF 해석적 IK, 보상 모듈 v1, 4-Step 스킬 환경
- `phase2/final_policy.py`, `phase2/train_phase2_final.py`, `phase2/eval_common.py` — `AsymmetricLayerNormSACPolicy` 및 3-Seed 재현 학습 코드
- `docs/phase0_probe_results.md`, `docs/phase1_cand_c_pilot.md`, `docs/phase2_optimization_results.md` — Phase 0~2 전체 실험 보고서
- `models/` — 원본 MuJoCo 로봇·환경 XML 및 STL 메쉬 (**무수정**)
