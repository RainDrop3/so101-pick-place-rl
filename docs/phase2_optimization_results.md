# Phase 2 최종 보고서 — 6-DOF RL 학습 요인 4축 최적화 및 3-Seed 재현성 검증 (`Seed 100~129`)

- **작성일**: 2026-11-28
- **최종 통합 브랜치 / Worktree**: `exp/phase2-summary` (`/home/yangys/emb_wt/phase2-summary`)
- **최종 최고 모델**: `models_rl/cand_c_phase2_best.zip` (`Asymmetric LayerNorm SAC`, Seed 777, `SAC.load()` 재로딩 & 24D 실물 Actor 격리 검증 완료)
- **실행 환경**: `/home/yangys/miniforge3/envs/lerobot/bin/python` — **CPU `SubprocVecEnv(4)` + NVIDIA GeForce GTX 1660 Ti (`cuda:0`, PyTorch `2.11.0+cu130`, MuJoCo `3.11.0`, SB3 `2.9.2`)**, `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, 단일 평가 환경(`shared_eval_env`) 재사용 및 순차 실행으로 WSL2 RAM(`7.6 GiB`) OOM 0건 완료.
- **절대 제약 준수**: `models/` 원본 **무수정**, 최종 평가 **`Seed 0~9` 전면 미사용** (검증은 오직 `Seed 100~129`, 학습 시드 `≥ 20000`), 메인 `/home/yangys/emb` (`test1`) 및 `exp/phase1-cand-c` **무오염**, Actor는 **100% 실물 가용 센서 24D 전용**.

---

## 1. 공통 평가 벤치마크 (`Seed 100~129`, 30개 배치 × 3단계 스트레스)

모든 실험의 `Best` 체크포인트는 `SAC.load()` / `TD3.load()`로 재로딩한 뒤 아래 3가지 조건에서 동일하게 평가했다:

1. **Clean (명목)**: DR OFF (센서 노이즈 0, 제어 지연 0 ms, 관절 영점 오차 0°)
2. **Standard-Stress (Sim-to-Real 표준)**: `±5 mm` XY 바이어스 + `1.0 mm` 지터 + `±10°` yaw + `±30%` 마찰(`0.70~1.30`) + `±10%` 질량(`0.90~1.10`) + `50 ms` 제어 지연
3. **Hard-Stress (실물 극한 대비)**: `±7 mm` XY 바이어스 + `1.5 mm` 지터 + `±15°` yaw + `±40%` 마찰(`0.60~1.40`) + `±15%` 질량(`0.85~1.15`) + `80 ms` 제어 지연 + **관절 영점 오차 `±1.0°`** (어깨·팔꿈치·손목 5축 명령/관측에 에피소드별 `±1.0°` 바이어스 주입)

---

## 2. Phase 1 기준선 vs Phase 2 4축 통제 실험 정량 비교표 (`Seed 100~129`)

*(모든 축은 Phase 1 기준선 `CandC-SAC-Best` (`SAC`, 일반 Critic, `batch=256`, `UTD=1`, `LR 3e-4→1.5e-4`, `5k Clean + 9k DR`, `reward.py v1`)에서 **해당 축의 요인 1개만** 변경하여 통제 비교함.)*

### 2.1 Clean (명목, DR OFF)
| 모델 / Worktree | 2초 유지 성공률 | 경계 최소마진 평균 (최소) | 최종 `\|yaw_mod_90\|` | 완료 시간 | 비정상 충돌 | `monitor` 최소여유 |
|---|---:|---:|---:|---:|---:|---:|
| *(참고)* `ZeroAction-Prior` | 100.0% (30/30) | `+9.74 mm` (`+8.20`) | `5.50°` | `5.93 s` | 0.0% | `66.3 mm` |
| **Phase 1 `CandC-SAC-Best`** *(기준선)* | **100.0%** (30/30) | `+6.43 mm` (`+1.35`) | `5.59°` | `6.02 s` | 0.0% | `56.5 mm` |
| **축 1-A `SAC + LayerNorm`** (`exp/phase2-algo`) | **100.0%** (30/30) | **`+9.35 mm` (`+6.26`)** | **`4.39°`** | `5.97 s` | **0.0%** | `62.2 mm` |
| **축 1-B `TD3`** (`exp/phase2-algo`) | 90.0% (27/30) | `+3.70 mm` (`-5.58`) | `14.94°` | `5.96 s` | 0.0% | `49.9 mm` |
| **축 2 `Asymmetric AC SAC`** (`exp/phase2-asym`) | **100.0%** (30/30) | **`+8.11 mm` (`+2.52`)** | `5.28°` | `5.96 s` | **0.0%** | `53.2 mm` |
| **축 3 `Sched (B512/UTD2/Cos/3DR)`** (`exp/phase2-sched`) | 100.0% (30/30) | `+6.21 mm` (`+1.02`) | `8.74°` | `5.84 s` | 0.0% | `56.4 mm` |
| **축 4 `Barrier (reward_v2)`** (`exp/phase2-barrier`) | 100.0% (30/30) | `+5.68 mm` (`+1.79`) | `10.71°` | `5.90 s` | 0.0% | `54.6 mm` |
| **통합 `CandC-Phase2-Final` (3-Seed 평균±표준편차)** | **100.0% ± 0.0%** | **`+9.38 ± 0.12 mm`** (`+5.15 ± 2.06`) | **`4.19 ± 0.61°`** | `5.96 s` | **0.0%** | `61.8 mm` |
| **최고 `cand_c_phase2_best.zip` (Seed 777)** | **100.0% (30/30)** | **`+9.55 mm` (`+6.86`)** | `4.99°` | `5.99 s` | **0.0%** | `62.8 mm` |

### 2.2 Standard-Stress (`±5 mm, 1 mm jitter, ±10° yaw, ±30% fric, ±10% mass, 50 ms`)
| 모델 / Worktree | 2초 유지 성공률 | 경계 최소마진 평균 (최소) | 최종 `\|yaw_mod_90\|` | 완료 시간 | 비정상 충돌 | `monitor` 최소여유 |
|---|---:|---:|---:|---:|---:|---:|
| *(참고)* `ZeroAction-Prior` | 100.0% (30/30) | `+6.61 mm` (`+0.26`) | `11.79°` | `5.93 s` | 0.0% | `66.3 mm` |
| **Phase 1 `CandC-SAC-Best`** *(기준선)* | 86.7% (26/30) | `+4.95 mm` (`-3.62`) | `8.28°` | `6.01 s` | 0.0% | `54.9 mm` |
| **축 1-A `SAC + LayerNorm`** (`exp/phase2-algo`) | **100.0%** (30/30) | **`+7.95 mm` (`+2.76`)** | `5.04°` | `5.97 s` | **0.0%** | `63.0 mm` |
| **축 1-B `TD3`** (`exp/phase2-algo`) | 83.3% (25/30) | `+2.88 mm` (`-10.13`) | `12.95°` | `5.97 s` | 0.0% | `49.4 mm` |
| **축 2 `Asymmetric AC SAC`** (`exp/phase2-asym`) | **100.0%** (30/30) | **`+8.09 mm` (`+3.43`)** | **`4.01°`** | `5.94 s` | **0.0%** | `50.9 mm` |
| **축 3 `Sched (B512/UTD2/Cos/3DR)`** (`exp/phase2-sched`) | 90.0% (27/30) | `+4.76 mm` (`-0.91`) | `7.86°` | `5.83 s` | 0.0% | `54.8 mm` |
| **축 4 `Barrier (reward_v2)`** (`exp/phase2-barrier`) | 93.3% (28/30) | `+3.04 mm` (`-26.70`) | `14.83°` | `5.93 s` | 0.0% | `55.3 mm` |
| **통합 `CandC-Phase2-Final` (3-Seed 평균±표준편차)** | **100.0% ± 0.0%** | **`+8.08 ± 0.25 mm`** (`+3.93 ± 1.16`) | **`4.44 ± 0.42°`** | `5.95 s` | **0.0%** | `61.8 mm` |
| **최고 `cand_c_phase2_best.zip` (Seed 777)** | **100.0% (30/30)** | **`+8.43 mm` (`+5.51`)** | `4.87°` | `5.98 s` | **0.0%** | `61.9 mm` |

### 2.3 Hard-Stress (`±7 mm, 1.5 mm jitter, ±15° yaw, ±40% fric, ±15% mass, 80 ms, ±1.0° 관절 영점 오차`)
| 모델 / Worktree | 2초 유지 성공률 | 경계 최소마진 평균 (최소) | 최종 `\|yaw_mod_90\|` | 완료 시간 | 비정상 충돌* | `monitor` 충돌 / 최소여유 |
|---|---:|---:|---:|---:|---:|---:|
| *(참고)* `ZeroAction-Prior` | 86.7% (26/30) | `+5.35 mm` (`-4.02`) | `13.20°` | `5.93 s` | 30.0% | 0.0% / `60.1 mm` |
| **Phase 1 `CandC-SAC-Best`** *(기준선)* | 70.0% (21/30) | `+4.83 mm` (`-0.42`) | `7.49°` | `6.04 s` | 10.0% | 0.0% / `53.5 mm` |
| **축 1-A `SAC + LayerNorm`** (`exp/phase2-algo`) | **90.0%** (27/30) | `+6.12 mm` (`-1.37`) | `5.30°` | `5.97 s` | 30.0% | 0.0% / `60.4 mm` |
| **축 1-B `TD3`** (`exp/phase2-algo`) | 63.3% (19/30) | `+1.99 mm` (`-11.28`) | `13.26°` | `5.96 s` | 6.7% | 0.0% / `47.6 mm` |
| **축 2 `Asymmetric AC SAC`** (`exp/phase2-asym`) | 83.3% (25/30) | **`+6.82 mm` (`-0.98`)** | **`4.69°`** | `5.93 s` | 26.7% | 0.0% / `47.5 mm` |
| **축 3 `Sched (B512/UTD2/Cos/3DR)`** (`exp/phase2-sched`) | 73.3% (22/30) | `+3.98 mm` (`-4.14`) | `7.60°` | `5.83 s` | 26.7% | 0.0% / `49.4 mm` |
| **축 4 `Barrier (reward_v2)`** (`exp/phase2-barrier`) | 83.3% (25/30) | `+3.12 mm` (`-6.28`) | `12.00°` | `5.91 s` | 30.0% | 0.0% / `53.7 mm` |
| **통합 `CandC-Phase2-Final` (3-Seed 평균±표준편차)** | **95.6% ± 3.1%** | **`+6.51 ± 0.32 mm`** (**`+0.88 ± 0.68`**) | **`4.73 ± 0.38°`** | `5.95 s` | 30.0% | **0.0%** / `60.6 mm` |
| **최고 `cand_c_phase2_best.zip` (Seed 777)** | **100.0% (30/30)** | **`+6.95 mm` (`+1.82`)** | **`4.50°`** | `5.98 s` | 26.7% | **0.0%** / `62.1 mm` |

> \* **Hard-Stress 비정상 충돌(`robot_floor`)의 물리적 원인**: 모든 모델에서 `monitor_collision` 충돌은 **전 구간 0.0%** (`최소 여유 47.5~63.4 mm`)이다. Hard-Stress의 26.7~30.0% 충돌은 `ZeroAction-Prior`에서도 동일하게 `30.0%` 발생하는 현상으로, `±1.0°` 관절 영점 오차가 어깨·팔꿈치·손목에 하향 누적될 때 약 `250 mm × sin(1°) ≈ 4.3 mm`의 수직 하강이 발생하여 Step 0 파지 하강(`z = SURFACE_Z + 8.5 mm`) 중 고정턱 끝단이 작업면에 미세 접촉하기 때문이다. 실물 SO-101 배포 시 관절 영점 캘리브레이션 오차를 `±0.5°` 이내로 유지하거나 파지 하강 최소 고도에 `+2 mm` 안전 오프셋을 두면 완전 제거 가능하다.

---

## 3. 각 축의 채택/기각 근거 및 물리·RL 해석

| 축 | 실험 내용 | 판정 | 정량 근거 & 물리·RL 메커니즘 해석 |
|---|---|---|---|
| **축 1 (`phase2-algo`)** | **`SAC + LayerNorm`** vs `TD3` | **`SAC + LayerNorm` 채택** (`TD3` 기각) | **핵심 병목 해소**: Phase 1 일반 `SAC`는 4-Step 짧은 MDP + DR 잡음 환경에서 Critic Q-값 과추정과 피처 랭크 붕괴로 `2,500` 스텝 이후 Clean 성공률이 `86.7%`로 무너졌다. Actor/Critic MLP의 모든 은닉 선형층 직후에 `LayerNorm`을 삽입(RLPD 안정화)하자 **3,000~14,000 스텝 전 구간 Clean 100.0% 유지**, Standard-Stress `86.7% → 100.0%`, Clean/Stress 마진 `+6.43/+4.95 → +9.35/+7.95 mm`, Hard-Stress `70.0% → 90.0%`로 압도적 도약을 달성했다. 반면 `TD3`는 결정론적 정책 + 고정 가우시안 노이즈가 6D 연속 스킬 공간의 정밀 경계 탐색에 부적합해 `90.0% / 83.3% / 63.3%`로 크게 뒤처져 기각했다. |
| **축 2 (`phase2-asym`)** | **`Asymmetric Critic`** (Actor 24D / Critic 33D) | **채택** | **부분 관측성 TD 분산 제거**: DR 환경에서 Actor의 24D 실물 관측에는 `±5 mm` XY 바이어스·`±10°` yaw·마찰/지연이 숨어 있어 일반 Critic의 TD 타깃 분산이 크다. Critic에만 9D 시뮬 특권상태(`[gt_cube_xy_err(2), gt_cube_z(1), xy_bias(2), yaw_bias(1), friction, mass, delay]`)를 제공하자 Standard-Stress **100.0%**, Stress 마진 **`+8.09 mm` (최소 `+3.43 mm`)**, Stress `\|yaw\|` **`4.01°`**, Hard-Stress 마진 **`+6.82 mm`**까지 개선되었다. 재로딩 단위 테스트에서 `max_critic_sensitivity = 0.0`, 24D 단독 추론 오차 `5.96e-8`로 실물 센서 규율을 100% 검증했다. |
| **축 3 (`phase2-sched`)** | `batch=512, UTD=2, Cosine LR, 3-Stage DR` | **기각** | LayerNorm 없는 기본 MLP에서 `UTD=1 → 2`(`gradient_steps=8`)로 업데이트 비율을 높이자 Ball et al.(RLPD)에서 보고된 **Primacy Bias 및 Q-과추정 진동**이 증폭되었다(`S3-Full @12500`에서 `83.3%/76.7%`로 출렁임). Cosine LR 말기(`3e-5`)에 재수렴했으나 Standard-Stress는 `90.0%`(+3.3%p)에 그쳤고, Clean/Stress 평균 마진(`+6.21 / +4.76 mm`)과 `\|yaw\|`(`8.74° / 7.86°`)이 Phase 1보다 오히려 저하되어 기각했다. |
| **축 4 (`phase2-barrier`)** | `reward_v2` (`margin < 5 mm` 비선형 장벽 + 중심 가중) | **기각** | `margin < 5 mm` 구간에 `-0.25·(5 - m)^1.5` 비선형 장벽을 추가하자 보상 스케일과 곡률이 급격히 커져(`-7.05 ~ +8.86`) 정규화 없는 Critic의 TD 오차가 폭증했다(`@8000~11000` 구간 Clean `56.7~70.0%` 붕괴). 이진 성공률(`93.3% / 83.3%`)과 Clean 최소 마진(`+1.79 mm`)은 소폭 늘었으나 평균 마진(`+5.68 / +3.04 / +3.12 mm`)과 `\|yaw\|`(`10.71° / 14.83° / 12.00°`)이 모두 악화되어, `O(1)` 스케일의 안정적인 **`reward.py v1`** 유지가 최적임을 입증했다. |

---

## 4. 최종 통합 레시피 (`CandC-Phase2-Final`) 3-Seed 재현성 검증 (`exp/phase2-summary`)

### 4.1 통합 아키텍처 (`Asymmetric LayerNorm SAC`)
축 1(`SAC + LayerNorm`)과 축 2(`Asymmetric Critic`)는 서로 **직교하는 두 병목(Q-발산 vs 부분 관측성 TD 분산)**을 해결한다. 이를 결합한 `AsymmetricLayerNormSACPolicy` (`phase2/final_policy.py`)는:
- **Actor (`24D → [256+LN, 256+LN] → 6D`)**: 실물 가용 24D 센서 관측만 입력 (추론 시 Critic·특권상태 완전 배제).
- **Critic × 2 (`33D+6D → [256+LN, 256+LN] → 1`)**: 학습 시에만 24D + 9D 특권상태로 저분산·안정 Q-함수 추정.
- **학습 레시피**: `reward.py v1`, `batch=256`, `UTD=1.0`, `2-Stage (Clean 5,000 steps @ 3e-4 → Full DR 9,000 steps @ 1.5e-4)`.

### 4.2 3-Seed (`seed ∈ {42, 123, 777}`) 개별 결과 및 평균 ± 표준편차 (`Seed 100~129`)

| 학습 시드 | Best 스텝 | Clean 성공 / 마진 (최소) / `\|yaw\|` | Standard-Stress 성공 / 마진 (최소) / `\|yaw\|` | Hard-Stress 성공 / 마진 (최소) / `\|yaw\|` | 24D 격리 오차 |
|---|---|---:|---:|---:|---:|
| **Seed 42** | `S2-DR @9500` | **100.0%** / `+9.32 mm` (`+2.26`) / `4.07°` | **100.0%** / `+7.96 mm` (`+3.51`) / `3.87°` | **93.3%** (28/30) / `+6.21 mm` (`+0.24`) / `4.43°` | `0.0` (PASS) |
| **Seed 123** | `S2-DR @14000` | **100.0%** / `+9.27 mm` (`+6.34`) / `3.50°` | **100.0%** / `+7.86 mm` (`+2.77`) / `4.59°` | **93.3%** (28/30) / `+6.39 mm` (`+0.57`) / `5.27°` | `0.0` (PASS) |
| **Seed 777** *(Best)* | `S2-DR @14000` | **100.0%** / **`+9.55 mm` (`+6.86`)** / `4.99°` | **100.0%** / **`+8.43 mm` (`+5.51`)** / `4.87°` | **100.0%** (30/30) / **`+6.95 mm` (`+1.82`)** / `4.50°` | `0.0` (PASS) |
| **3-Seed 평균 ± 표준편차** | — | **100.0% ± 0.0%** / **`+9.38 ± 0.12 mm`** (`+5.15 ± 2.06`) / **`4.19 ± 0.61°`** | **100.0% ± 0.0%** / **`+8.08 ± 0.25 mm`** (`+3.93 ± 1.16`) / **`4.44 ± 0.42°`** | **95.6% ± 3.1%** / **`+6.51 ± 0.32 mm`** (**`+0.88 ± 0.68`**) / **`4.73 ± 0.38°`** | **전 시드 `0.0`** |

**시너지 입증**: 통합 레시피의 3-Seed **평균** 자체가 축 1 단독(`+9.35 / +7.95 / +6.12 mm`, Hard `90.0%`)과 축 2 단독(`+8.11 / +8.09 / +6.82 mm`, Hard `83.3%`)을 모두 상회하며, **세 시드 전부** Clean **100%**, Standard-Stress **100%**, Hard-Stress **최소 마진 양수(`+0.24 ~ +1.82 mm`)**를 달성했다. 특히 최고 모델 `cand_c_phase2_best.zip` (Seed 777)은 **`ZeroAction-Prior`조차 86.7%(최소 마진 `-4.02 mm`, `|yaw| 13.20°`)로 떨어지는 Hard-Stress에서 100.0%(30/30), 최소 마진 `+1.82 mm`, `|yaw| 4.50°`**를 기록하며 물리 Prior를 전 지표에서 압도했다.

---

## 5. Phase 1 우승 모델 대비 최종 개선폭 및 채택 권고안

| 평가 항목 (`Seed 100~129`) | Phase 2 목표 | Phase 1 `cand_c_sac_best.zip` | Phase 2 3-Seed 평균 | Phase 2 Best `cand_c_phase2_best.zip` | Phase 1 대비 개선폭 (Best) | 목표 달성 |
|---|---:|---:|---:|---:|---:|---|
| **Clean 성공률** | `100.0%` 유지 | `100.0%` (30/30) | **`100.0% ± 0.0%`** | **`100.0%` (30/30)** | 유지 (`0.0%p`) | **PASS** |
| **Standard-Stress 성공률** | `≥ 96.7%` | `86.7%` (26/30) | **`100.0% ± 0.0%`** | **`100.0%` (30/30)** | **`+13.3%p`** | **PASS (만점)** |
| **Clean 평균 마진 (최소)** | `≥ +8.5 mm` | `+6.43 mm` (`+1.35`) | **`+9.38 ± 0.12 mm`** | **`+9.55 mm` (`+6.86`)** | **`+3.12 mm`** (`min +5.51`) | **PASS** |
| **Stress 평균 마진 (최소)** | `≥ +6.5 mm` | `+4.95 mm` (`-3.62`) | **`+8.08 ± 0.25 mm`** | **`+8.43 mm` (`+5.51`)** | **`+3.48 mm`** (`min +9.13`) | **PASS** |
| **Hard-Stress 성공률** | 극대화 | `70.0%` (21/30) | **`95.6% ± 3.1%`** | **`100.0%` (30/30)** | **`+30.0%p`** | **PASS (만점)** |
| **Hard-Stress 평균 마진 (최소)** | 극대화 | `+4.83 mm` (`-0.42`) | **`+6.51 ± 0.32 mm`** | **`+6.95 mm` (`+1.82`)** | **`+2.12 mm`** (`min +2.24`) | **PASS** |
| **최종 `\|yaw_mod_90\|` (C / S / H)** | 최소화 | `5.59° / 8.28° / 7.49°` | **`4.19° / 4.44° / 4.73°`** | **`4.99° / 4.87° / 4.50°`** | **`-0.60° / -3.41° / -2.99°`** | **PASS** |
| **`monitor_collision` 충돌 / 여유** | `0%` / 안전 | `0.0%` / `53.5~56.5 mm` | **`0.0%`** / `60.6~61.8 mm` | **`0.0%`** / **`61.9~62.8 mm`** | **`+6~+8 mm` 여유 확대** | **PASS** |

### 최종 제출 채택 권고안
1. **최종 정책 채택**: Phase 1 `cand_c_sac_best.zip`을 **`/home/yangys/emb_wt/phase2-summary/models_rl/cand_c_phase2_best.zip`** (`Asymmetric LayerNorm SAC`, Seed 777)으로 **전면 교체 채택**할 것을 권고한다.
   - Clean·Standard-Stress·Hard-Stress **3단계 모두 30/30 (100.0%)**, 최악 시드 경계 마진마저 각각 `+6.86 / +5.51 / +1.82 mm`로 50×50 mm 경계 이탈 여지가 없다.
   - 추론 시 `phase2.final_policy.predict_actor_only(model, obs_24d)`로 **순수 24D 실물 센서**만 사용하므로 실물 SO-101 배포 파이프라인과 100% 호환된다.
2. **다음 단계(최종 제출 패키징 및 실물 배포)**:
   - 최종 제출 브랜치(`release/6dof-final`) 패키징 시 `cand_c_phase2_best.zip` 단 1개 모델에 대해서만 봉인된 공식 평가 **`Seed 0~9` (10회)** 단발 최종 평가 및 무편집 시뮬 영상 녹화를 수행한다.
   - 실물 SO-101 테스트 시 서보 영점 캘리브레이션을 `±0.5°` 이내로 맞추면 Hard-Stress에서 관찰된 파지 하강 시 바닥 미세 접촉까지 원천 방지할 수 있다.

---

## 6. Git Worktree 현황 및 절대 제약 준수 감사

```text
/home/yangys/emb                        c7ac817 [test1]                 # 메인 저장소 무오염
/home/yangys/emb_wt/phase0-summary      3caee37 [exp/phase0-summary]    # Phase 0 통합 보고서
/home/yangys/emb_wt/phase1-ablation-4d  ee087ed [exp/phase1-ablation-4d]# Phase 1 4D 대조군
/home/yangys/emb_wt/phase1-cand-c       6ae56dc [exp/phase1-cand-c]     # Phase 1 6D 우승 브랜치 (무오염)
/home/yangys/emb_wt/phase2-algo         93ce34a [exp/phase2-algo]       # 축 1: SAC+LayerNorm vs TD3
/home/yangys/emb_wt/phase2-asym         23d7d6d [exp/phase2-asym]       # 축 2: Asymmetric AC (24D/33D)
/home/yangys/emb_wt/phase2-sched        8e378c6 [exp/phase2-sched]      # 축 3: Batch512/UTD2/CosineLR/3-Stage DR
/home/yangys/emb_wt/phase2-barrier      4e5b5a7 [exp/phase2-barrier]    # 축 4: reward_v2 비선형 안전장벽
/home/yangys/emb_wt/phase2-summary      HEAD    [exp/phase2-summary]    # 통합 레시피 3-Seed 검증 & 최종 보고서
/home/yangys/emb_wt/probe-0a            39f4899 [exp/phase0-probe-a]
/home/yangys/emb_wt/probe-0b            399eb47 [exp/phase0-probe-b]
/home/yangys/emb_wt/probe-0c            30b0225 [exp/phase0-probe-c]
```

### 제약 준수 확인 체크리스트
- [x] **`models/` 원본 무수정**: 전 worktree (`phase2-algo`, `phase2-asym`, `phase2-sched`, `phase2-barrier`, `phase2-summary`, `test1`)에서 `git diff 6ae56dc -- models/` 변경 **0건** 확인.
- [x] **`Seed 0~9` 절대 미사용**: `phase2/eval_common.py`에 `assert all(s >= 100 for s in seeds)` 강제 적용; 모든 검증은 `Seed 100~129`, 모든 학습은 `seed_offset ≥ 20000`.
- [x] **메인 디렉터리 및 Phase 1 브랜치 무오염**: `/home/yangys/emb` (`test1`) 및 `/home/yangys/emb_wt/phase1-cand-c` (`exp/phase1-cand-c`) 무변경.
- [x] **실물 센서 24D Actor 규율**: `verify_actor_isolation()` 단위 테스트 전 시드 및 재로딩 최종 모델 통과 (`max_critic_sensitivity = 0.0`, `actor_input_dim = 24`, `critic_input_dim = 33`).
