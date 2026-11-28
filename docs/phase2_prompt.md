`/home/yangys/emb`에서 임베디드 시스템 텀프로젝트 Advanced(단일 큐브 Pick-and-Place)의 **Phase 2: 6-DOF RL 학습 요인 4축 최적화 시뮬레이션 (`Seed 100~129`)**을 **git worktree별 독립 브랜치**로 분리하여 수행하라.

먼저 아래 문서를 읽어 현재까지의 Phase 0·1 결과와 절대 규정을 확인하라:
- `GEMINI.md`
- `/home/yangys/emb_wt/phase1-cand-c/docs/phase1_cand_c_pilot.md`
- `/home/yangys/emb_wt/phase1-cand-c/phase1/reward.py`, `skill_env.py`, `train_cand_c.py`

### Phase 2 목표 (명확한 개선 타깃)
현재 Phase 1 우승 모델(`exp/phase1-cand-c`, `cand_c_sac_best.zip`)은 `Seed 100~129`에서:
- Clean: **100.0% (30/30)**, 평균 마진 **`+6.43 mm`** (최소 `+1.35 mm`), `|yaw| = 5.59°`
- Stress (`±5 mm, ±10°, ±30% 마찰, 50 ms 지연`): **86.7% (26/30)**, 평균 마진 **`+4.95 mm`**, `|yaw| = 8.28°`

Phase 2에서는 **Clean `100.0%`를 유지하면서 Stress 성공률 `≥ 96.7% (29~30/30)`, Clean/Stress 평균 경계 마진 `≥ +8.5 / +6.5 mm`, 그리고 실물 대비 `Hard-Stress` 내성까지 극대화**하는 최적 학습 레시피를 4축 통제 실험으로 도출하라.

---

### 절대 준수 제약
1. **`models/` 원본 무수정**: `robot.xml`, `physicai_arm.xml`, `assets/`는 절대 수정하지 마라.
2. **`Seed 0~9` 절대 사용 금지**: Phase 2의 모든 학습 요인 비교·체크포인트 선정·최종 비교표는 **오직 개발 검증 시드 `Seed 100~129` (30개)**만 사용하라 (학습 시드는 `≥ 20000`).
3. **메인 디렉터리 무오염**: `/home/yangys/emb` (`test1`) 및 기존 `exp/phase1-cand-c` 브랜치는 수정하지 말고, 모든 실험은 `/home/yangys/emb_wt/` 하위 **새 worktree 브랜치**에서 수행하라.
4. **실물 센서 규율 유지**: 모든 실험에서 **Actor(정책)는 실물 가용 센서 24D 관측만** 사용하라 (Asymmetric Critic 실험에서도 특권 상태는 오직 Critic 입력에만 허용).

---

### 연산 자원 및 메모리 안전 수칙 (필수 준수)
- **Python 실행 환경**: `/home/yangys/miniforge3/envs/lerobot/bin/python` (`mujoco 3.11.0`, `stable-baselines3 2.9.2`, `torch 2.11.0+cu130`, GTX 1660 Ti `cuda:0`)
- **WSL2 RAM(`7.6 GiB`) OOM 방지**:
  - 모든 RL 학습은 **`SubprocVecEnv(4)` + 단일 평가 환경 재사용(`shared_eval_env`) + `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`**로 실행하라.
  - 여러 학습 작업을 동시에 병렬 실행하지 말고(4코어×2동시 실행 시 OOM 위험), **각 worktree 실험을 순차 실행**하되 `GPU cuda:0` 업데이트 + `UTD=1~2`로 고속 완료하라.

---

### 공통 평가 벤치마크 (`Seed 100~129`, 30개 배치 × 3단계 스트레스)
모든 실험의 `Best` 체크포인트를 `load()`로 재로딩한 뒤 아래 3가지 조건에서 동일하게 평가하라:
1. **Clean (명목)**: DR OFF (노이즈 0, 지연 0 ms)
2. **Standard-Stress**: `±5 mm` XY 바이어스 + `1 mm` 지터 + `±10°` yaw + `±30%` 마찰 + `±10%` 질량 + `50 ms` 제어 지연
3. **Hard-Stress (실물 극한 대비)**: **`±7 mm` XY 바이어스 + `1.5 mm` 지터 + `±15°` yaw + `±40%` 마찰 + `±15%` 질량 + `80 ms` 제어 지연 + 관절 영점 오차 `±1.0°`** (어깨·팔꿈치·손목 관절 명령/관측에 에피소드별 `±1.0°` 바이어스 주입)

- **공통 측정 지표**: 2초 유지 성공률(%), 경계 최소마진 평균/최소(mm), 최종 `|yaw_mod_90|`(°), 완료 시간(s), 비정상 충돌률(%), `monitor_collision` 최소 여유(mm).

---

### 작업 0: Git Worktree & 브랜치 생성 (`exp/phase1-cand-c` 기준 분기)
`/home/yangys/emb`에서 `exp/phase1-cand-c` (`6ae56dc`) 기준으로 아래 4개 실험 worktree를 생성하라:
- `git worktree add -b exp/phase2-algo /home/yangys/emb_wt/phase2-algo exp/phase1-cand-c`
- `git worktree add -b exp/phase2-asym /home/yangys/emb_wt/phase2-asym exp/phase1-cand-c`
- `git worktree add -b exp/phase2-sched /home/yangys/emb_wt/phase2-sched exp/phase1-cand-c`
- `git worktree add -b exp/phase2-barrier /home/yangys/emb_wt/phase2-barrier exp/phase1-cand-c`

---

### 작업 1: 4개 핵심 학습 요인 통제 비교 실험 (각 worktree별 코드·JSON 커밋)
*(기준 베이스라인은 Phase 1 `CandC-SAC-Best`: `SAC`, 일반 Critic, `batch=256 / 고정 LR / 2단계 DR`, `reward.py v1`)*

#### 1) Worktree `phase2-algo` (`exp/phase2-algo`) — 알고리즘 & Critic 안정화 비교
- 동일 환경·보상(`reward.py v1`)·커리큘럼(`5k Clean + 9k DR`)에서 아래 2가지를 구현·학습하고 Phase 1 기본 `SAC`와 비교하라:
  1. **`SAC + LayerNorm`** (`policy_kwargs`의 Actor/Critic MLP에 LayerNorm 적용 — RLPD 안정화 기법)
  2. **`TD3`** (`stable_baselines3.TD3`, 가우시안 탐색 노이즈 `σ=0.15` → 후반 `0.08`, 엔트로피 편향 0으로 정밀 마진 수렴 검증)
- 산출물: `phase2/train_algo_ablation.py`, `results/phase2_algo.json` 커밋.

#### 2) Worktree `phase2-asym` (`exp/phase2-asym`) — 비대칭 Critic (`Asymmetric AC`) 비교
- `PickPlaceSkill6DEnv`에 `Dict` 관측(`{"actor": 24D 실물 센서, "critic": 24D + 9D 시뮬 특권상태}`)를 추가하라:
  - Critic 특권 9D: `[gt_cube_xy_err(2), gt_cube_z(1), xy_bias(2), yaw_bias(1), friction_scale(1), mass_scale(1), delay_norm(1)]`
- 커스텀 SB3 `SACPolicy` (또는 `TD3Policy`)로 **Actor 네트워크는 오직 `obs["actor"]`만**, **Critic 네트워크는 `obs["critic"]` 전체를** 입력받도록 구현·학습하라 (추론 시 Actor만 실물 24D로 100% 동작함을 단위 검증!).
- 산출물: `phase2/asym_policy.py`, `phase2/train_asym.py`, `results/phase2_asym.json` 커밋.

#### 3) Worktree `phase2-sched` (`exp/phase2-sched`) — 배치 × LR 감쇠 × 3단계 점진 DR 비교
- 기존 `(batch=256, 고정 LR 3e-4→1.5e-4, 2단계 Clean 5k→DR 9k)` 대비 아래 개선 스케줄을 비교하라:
  - **`batch_size = 512`**, **`UTD = 2`** (`n_envs=4, gradient_steps=8`)
  - **Cosine LR 감쇠**: `3e-4 → 3e-5`
  - **3단계 점진 DR 커리큘럼**: Stage 1 Clean (`4,000` steps) → Stage 2 Half-DR (`50%` 강도, `5,000` steps) → Stage 3 Full-DR (`100%` 강도, `7,000` steps), 총 `16,000` steps.
- 산출물: `phase2/train_sched.py`, `results/phase2_sched.json` 커밋.

#### 4) Worktree `phase2-barrier` (`exp/phase2-barrier`) — 보상 안전장벽(`reward.py v2`) 비교
- `phase1/reward.py`를 확장한 `reward_v2`를 구현하라:
  - 기존 선형 마진 보상(`+0.35 * margin_mm`)에 더해 **`margin_mm < 5.0 mm` 구간에 비선형 안전장벽 패널티(`-0.25 * (5.0 - margin_mm)^1.5`, 클램프)** 및 **최소 여유 중심 집중 가중**을 추가하여, RL이 경계 아슬아슬한 안착을 피하고 정중앙(`+9~+10 mm`)으로 몰아넣도록 유도하라.
- 기존 `reward.py v1` 대비 Clean/Stress/Hard-Stress 평균 마진 및 **최소 마진(`margin_mm_min`)** 개선폭을 정량 비교하라.
- 산출물: `phase2/reward_v2.py`, `phase2/train_barrier.py`, `results/phase2_barrier.json` 커밋.

---

### 작업 2: 우승 요소 결합 & 다중 학습 시드(3-Seed) 재현성 최종 검증 (`exp/phase2-summary`)
1. 새 worktree를 생성하라:
   - `git worktree add -b exp/phase2-summary /home/yangys/emb_wt/phase2-summary exp/phase1-cand-c`
2. 작업 1의 4개 축에서 **`Seed 100~129` (Clean + Stress + Hard-Stress + 마진)** 기준으로 유의미한 개선이 입증된 우승 요소들만 결합한 **최종 통합 레시피(`CandC-Phase2-Final`)**를 구성하라.
3. 우연한 시드 운을 배제하기 위해 **학습 시드 3개 (`seed ∈ {42, 123, 777}`)**로 동일 레시피를 각각 학습하고, `Seed 100~129`의 **3-Seed 평균 ± 표준편차**와 최고 모델(`models_rl/cand_c_phase2_best.zip`)을 산출하라.
4. `docs/phase2_optimization_results.md`에 아래 내용을 작성·커밋하라:
   - Phase 1 기준선 vs Phase 2 4개 축 각각의 정량 비교표 (Clean / Standard-Stress / Hard-Stress)
   - 각 축의 채택/기각 근거 및 물리·RL 해석
   - 최종 통합 레시피의 **3-Seed 재현성 결과 (평균 ± 표준편차)**
   - Phase 1 우승 모델(`cand_c_sac_best.zip`) 대비 최종 개선폭 및 최종 제출 채택 권고안
   - `git worktree list` 및 제약 준수 확인 (`models/` 무수정, `Seed 0~9` 미사용, `test1` 무오염)
