# 100% 순수 연속 RL (10 Hz 6-DOF Pick-and-Place) 극한 성능 설계서

> **목표**: 추론 시 하드코딩된 4단계 상태머신·사전 물리 오프셋·스크립트 재파지를 **0%**로 완전히 제거하고, `week12_sac`와 동일하게 **매 제어 스텝(10 Hz) RL 정책이 직접 6-DOF 행동을 출력**하여 [TERM_PROJECT.pdf](TERM_PROJECT.pdf) Advanced 과제에서 **시뮬 98~100% · 실물 STS3215 무진동 안정 수행**을 달성하는 아키텍처 설계.

---

## 1. 설계 철학 및 기존 구조와의 차이

| 항목 | 기존 4-Step 스킬 RL (`phase1/skill_env.py`) | **신규 100% 순수 연속 RL (`pure_rl/`)** |
|---|---|---|
| **추론 시 RL 제어 비중** | 4회 잔차 보정 (Prior 80~90% + RL 10~20%) | **100% 매 스텝 직접 제어** (하드코딩 시퀀스·오프셋 0%) |
| **`ZeroAction (a = 0)` 성능** | Clean 100% (평가 시 스크립트 의심 리스크) | **0.0% (제자리 정지 — RL 필수성 100% 입증)** |
| **제어 주기 / 에피소드 길이** | 4 steps/ep (하위 min-jerk 일괄 실행) | **10 Hz (`dt = 0.10 s`), 최대 300 steps (= 30.0 s)** |
| **Action 공간** | 단계별 잔차 파라미터 6D | **6D 연속 Δ-Pose + 그리퍼 (`Δx, Δy, Δz, Δpitch, Δyaw_ee, Δgrip`)** |
| **빈 그립/미끄러짐 복구** | `real_deploy` 외부 `if` 재시도 루프 | **RL 신경망 자체가 관측 히스토리로 감지해 자율 재파지** |
| **탐색 절벽 돌파 전략** | 좁은 Prior 주변 탐색 | **1순위: RLPD (50:50 Demo-Replay) + Q-Filtered BC → 순수 온라인 DR RL**<br>**2순위(데모 0개): Mixed-Stage Reverse Reset 커리큘럼** |
| **제공 모델·규정 준수** | `models/` 무수정, `Seed 0~9` 봉인 | **`models/` 무수정 + 엄격 판정(개방각·밀기 리셋 보강) + `Seed 0~9` 봉인** |

---

## 2. 규정 준수 및 무결성 제약 (`TERM_PROJECT.pdf` 엄격 반영)

기존 감사에서 발견된 미세 허점까지 모두 봉쇄합니다.

1. **제공 모델 무수정**: `models/robot.xml`, `models/physicai_arm.xml`, `models/pick_place_scene.xml`, `models/assets/` 및 기본 물리 파라미터(`forcerange ±3.35 N·m`, 기본 solver/friction/mass) **절대 수정 금지** (학습 DR에서만 마찰·질량 임시 섭동, 평가 Clean은 100% 명목값).
2. **좌표·스폰·목표·시간 규정 고정**:
   - 큐브 `25 × 25 × 25 mm` (`CUBE_HALF = 0.0125 m`), `SURFACE_Z = -0.0048495945 m`
   - 스폰 `X ∈ [0.270, 0.330]`, `Y ∈ [-0.060, 0.060]`, `yaw ∈ [-π, π]`
   - 목표 `(0.390, 0.000)` 중심 `50 × 50 mm` (`TARGET_HALF = 0.025 m`)
   - 시작: 빈 그리퍼 비접촉 `ready` 자세(`(0.23, 0.0, 0.14)`, `pitch=55°`, `roll=0`, `grip=0.50 rad`), 리셋 후 `assert not contacts["robot_cube"]` 명시 검사, 0.1 s 안정화 후 `data.time = 0.0` 초기화.
   - 시간 상한: 물리 시간 `30.0 s` (`max_steps = 300`, `frame_skip = 50`, `dt_physics = 0.002 s`).
3. **무허점(Zero-Loophole) 성공 판정**:
   - **유효 인양(`_has_lifted`)**: 양턱(`fixed_jaw` + `moving_jaw`) 동시 접촉 상태에서 큐브 밑면 `>= 25 mm`가 **연속 2스텝(0.20 s)** 유지되면 `True`.
   - **밀기/끌기 우회 차단 리셋**: `_has_lifted == True`인 동안 **매 2 ms 서브스텝**마다 `cube_floor` 접촉 AND 밑면 높이 `<= 2 mm` AND `not bottom_xy_inside()`이면 즉시 `_has_lifted = False`로 리셋.
   - **밑면 전체 안착(`resting_inside`)**: 밑면 4꼭짓점 전체 `target_margin_mm >= 0.0`, 평탄(`max(bottom_z) - SURFACE_Z <= 2 mm`), `cube_floor` 접촉, 속도 `< 0.02 m/s`.
   - **완전 해제(`fully_released`)**: 해당 스텝의 **50개 전 서브스텝** `robot_cube` 비접촉 AND **`qpos[gripper] >= 0.25 rad`**(턱 끝 간격 ≥ 39.1 mm > 큐브 대각선 35.4 mm) AND `||TCP - cube|| >= 35 mm`.
   - **2.00초 연속 유지**: 위 조건이 **연속 21스텝**(`(21 - 1) × 0.10 s = 2.00 s`) 충족되고 `self.data.time <= 30.0 s`일 때만 `is_success = True`.
4. **시드 완전 분리**:
   - 학습: `seed >= 20000`
   - 개발 검증·모델 선정: `DEV_SEEDS = 100..129` (30회 × Clean / Standard-Stress / Hard-Stress)
   - 공식 최종 평가: **`Seed 0..9` (10회, Clean DR OFF)** — 선정 완료 후 단 1회만 개봉.

---

## 3. MDP 설계: `PureRLPickPlace10HzEnv`

### 3.1 제어 주기: 왜 20 Hz가 아닌 **10 Hz (`dt = 0.10 s`)**인가?
- **신용 할당(Credit Assignment) 2배 단축**: 성공까지 약 `50~80 steps`(5~8초), 최대 `300 steps`(30초)로 오프폴리시 SAC의 TD 역전파 분산이 크게 감소.
- **실물 STS3215 호환성**: `arm_io`(20~30 Hz)·`arm_driver`(50 Hz) 하위 루프에서 0.10 s 목표를 부드럽게 보간(50 substeps in sim / 3~5 ticks on real)하면 20 Hz bang-bang 진동 없이 부드러운 움직임 구현 가능.

### 3.2 Action 공간: 6D 연속 Δ-Pose + 그리퍼 (`Box(-1, 1, shape=(6,))`)

정책은 매 0.10 s마다 현재 명령 상태 `(tcp_cmd, pitch_cmd, ee_yaw_cmd, grip_cmd)`에 대한 **증분(Delta)**만 출력합니다.

| 인덱스 | 의미 | 스텝당 최대 변화량 (`dt = 0.10 s`) | 물리 안전 클램프 (하드코딩 과제 규칙 없음) |
|---|---|---|---|
| `a[0]` | `Δx` | `±0.015 m` (`±150 mm/s`) | `x ∈ [0.15, 0.44] m` |
| `a[1]` | `Δy` | `±0.015 m` (`±150 mm/s`) | `y ∈ [-0.14, 0.14] m` |
| `a[2]` | `Δz` | `±0.015 m` (`±150 mm/s`) | `z ∈ [SURFACE_Z + 0.008, SURFACE_Z + 0.20] m` |
| `a[3]` | `Δpitch` | `±8.0°` (`±80°/s`) | `pitch ∈ [30°, 82°]` |
| `a[4]` | `Δyaw_ee` (턱 닫힘축 수평각) | `±15.0°` (`±150°/s`) | `wrist_roll` 관절 한계 `[-2.74, +2.84] rad` 내 |
| `a[5]` | `Δgrip` (그리퍼 목표 각도 증분) | `±0.25 rad` (`±2.5 rad/s`) | `grip ∈ [0.00, 0.65] rad` |

- **IK 변환 (기존 자산 재사용)**: `SO101AnalyticalIK`([phase1/kinematics_6d.py](file:///home/yangys/emb/phase1/kinematics_6d.py))로 `(tcp_next, pitch_next, q4_next)` → 5관절 각도 `q_next[:5]` 폐형식 계산(오차 `~10⁻¹³ mm`).
- **안전 방패 (Safety Shield — 작업 로직이 아닌 장비 보호 전용)**:
  1. 목표점 `q_next`가 IK 불가이거나 `min_monitor_clearance_mm(q_next) < 18.0 mm`이면 보폭을 `0.5 → 0.25 → 0.0`으로 축소(충돌 방지).
  2. 목표 리드 제한: `||tcp_cmd - tcp_actual|| <= 0.030 m` (접촉 시 명령 폭주 방지).
  3. 관절 속도 제한: 각 축 `|q_next - q_cmd| <= max_vel_rad_s * dt` (`arm_driver` 또는 `arm_io` 프로파일에 맞춤).
- **서브스텝 보간**: 1 스텝(50 substeps = 0.10 s) 동안 `q_cmd_prev → q_cmd_next`를 선형/min-jerk 보간하여 `data.ctrl`에 인가.
- **ZeroAction 불변식**: `a = [0, 0, 0, 0, 0, 0]` 입력 시 `q_cmd_next == q_cmd_prev` → 로봇이 시작 `ready` 자세에 완전히 정지(**성공률 0%**).

---

### 3.3 비대칭 관측 공간 (Asymmetric Actor-Critic + 3-Step 히스토리)

#### ① Actor 관측 (`63D`, 100% 실물 센서 전용 — 특권 정보 0개)
**현재 프레임 (`37D`)**:
| 그룹 | 차원 | 내용 (모두 `[-1, 1]` 정규화) | 실물 출처 |
|---|---:|---|---|
| `q_meas` | 6 | 6축 관절 각도 | STS3215 엔코더 |
| `dq_meas` | 6 | 6축 관절 각속도 `(q_t - q_{t-1}) / dt` | 엔코더 차분 |
| `tcp_xyz` | 3 | FK `gripperframe` 위치 | FK(`q_meas`) |
| `ee_orient` | 3 | `[pitch_norm, cos(2·closing_yaw), sin(2·closing_yaw)]` | FK(`q_meas`) |
| `latched_cube_xy` | 2 | 탑뷰 2D 큐브 중심 (Probe 0-C `d_xy ≥ 90 mm` 래칭) | `/top_cam` + 호모그래피 |
| `latched_cube_yaw4` | 2 | `[cos(4·yaw), sin(4·yaw)]` (90° 정사각 대칭) | `minAreaRect` |
| `rel_cube_tcp_xy` | 2 | `(latched_cube_xy - tcp_xy) / 0.20` | 계산값 |
| `rel_tgt_cube_xy` | 2 | `(TARGET_XY - latched_cube_xy) / 0.20` | 계산값 |
| `rel_tgt_tcp_xy` | 2 | `(TARGET_XY - tcp_xy) / 0.20` | 계산값 |
| `grip_err` | 1 | `(q_meas[5] - q_cmd[5]) / 0.05` (파지/빈그립 핵심 신호) | 엔코더-명령 차 |
| `latch_flag` | 1 | `+1.0` (래칭 중) / `-1.0` (실시간 갱신 중) | 비전 상태 |
| `prev_action` | 6 | 직전 스텝 6D 행동 `a_{t-1}` | 내부 상태 |
| `elapsed_time` | 1 | `2 * (t / 30.0) - 1` | 타이머 |
| **소계** | **37** | | |

**단기 히스토리 (`t-1`, `t-2` 각 13D → `26D`)**:
- 각 과거 시점의 `[q_meas(6), grip_err(1), prev_action(6)]` = 13D × 2 = **26D**
- **총 Actor 입력 = `37 + 26 = 63D`**
- *설계 의도*: 최근 0.3초간의 그리퍼 정지(stall) 추이와 관절 응답을 Actor가 직접 보게 하여, **접촉 센서 없이도 파지 성공·미끄러짐·빈 그립을 신경망 스스로 구별하고 재파지**할 수 있게 함.

#### ② Critic 특권 관측 (`63D + 18D = 81D`, 학습 전용 — 추론 시 완전 격리)
| 특권 그룹 | 차원 | 내용 |
|---|---:|---|
| `gt_cube_xyz` | 3 | 시뮬레이터 참값 큐브 3D 중심 |
| `gt_cube_vel` | 3 | 시뮬레이터 참값 큐브 선속도 |
| `gt_cube_bottom_above` | 1 | 작업면 위 밑면 높이 `(m / 0.10)` |
| `gt_margin_norm` | 1 | 50×50 mm 4꼭짓점 경계 마진 `(mm / 25.0)` |
| `gt_cube_yaw4` | 2 | 참값 `[cos(4·yaw), sin(4·yaw)]` |
| `contacts_4` | 4 | `[fixed_jaw, moving_jaw, cube_floor, robot_obstacle]` |
| `judge_state` | 2 | `[has_lifted, hold_steps / 21.0]` |
| `dr_params` | 2 | `[friction_scale, mass_scale]` |
| **특권 소계** | **18** | **총 Critic 입력 = 81D** |

> 기존 `phase2/final_policy.py`의 `AsymmetricLayerNormSACPolicy` + `verify_actor_isolation()`을 그대로 확장해 `max_critic_sensitivity == 0.0`을 단위 테스트로 강제합니다.

---

### 3.4 보상 함수 설계 (`pure_rl/reward.py`)

20 Hz/10 Hz 연속 제어에서 가장 치명적인 **보상 파밍(lift-farming, 근처 맴돌기)**과 **행동 떨림(jitter)**을 동시에 차단하기 위해 **단조 잠재함수 차분(Potential-Based Shaping) + 마일스톤 + CAPS 평활화**를 결합합니다.

#### ① 연속 단조 진행도 점수 $\Phi(s) \in [0, 6]$
| 구간 | 조건 | 잠재함수 $\Phi(s)$ |
|---|---|---|
| **Stage 0** `[0, 1)` | 미파지 접근 | $0.55 \exp(-8 d_{\text{eef,cube}}) + 0.25 \cdot \frac{1+\cos(4(\psi_{\text{ee}} - \psi_{\text{cube}}))}{2} + 0.15 \cdot \mathbb{I}[g > 0.35]$ |
| **Stage 1** `[1, 2)` | 양턱 접촉 (`both_jaws`) | $1.0 + 0.90 \cdot \text{clip}(h_{\text{bottom}} / 0.030, 0, 1)$ |
| **Stage 2** `[2, 3)` | `has_lifted` (운반) | $2.0 + 0.65 \exp(-10 d_{\text{cube,tgt}}) + 0.25 \cdot \frac{1+\cos(4\psi_{\text{cube}})}{2}$ |
| **Stage 3** `[3, 4)` | `has_lifted` & `bottom_xy_inside` (하강) | $3.0 + 0.70 \exp(-30 \max(0, h_{\text{bottom}})) + 0.20 \cdot \text{clip}(\text{margin}/12.5, 0, 1)$ |
| **Stage 4** `[4, 5)` | `has_lifted` & `inside` & `resting` (해제·후퇴) | $4.0 + 0.45 \cdot \text{clip}((q_{\text{grip}} - 0.05)/0.30, 0, 1) + 0.45 \cdot \text{clip}(d_{\text{eef,cube}}/0.060, 0, 1)$ |
| **Stage 5** `[5, 6]` | `has_lifted` & `inside` & `resting` & `released` | $5.0 + \text{clip}(\text{hold\_steps} / 21.0, 0, 1)$ |

#### ② 스텝 보상 총합 (`O(1)` 스케일 유지)
$$r_t = r_{\text{prog}} + r_{\text{milestone}} + r_{\text{quality}} + r_{\text{safety}} + r_{\text{smooth}} + r_{\text{term}}$$

- **잠재함수 차분**: $r_{\text{prog}} = 4.0 \cdot (\gamma \Phi(s_{t+1}) - \Phi(s_t))$ — Ng et al. 정리로 무한 파밍 원천 차단.
- **마일스톤 & 유지**:
  - `has_lifted` 최초 달성 `+2.0`, 목표 밖 낙하로 리셋 시 `-3.0`
  - Stage 5 유지 중 매 스텝 `+0.15`
- **안착 품질 (Stage 4~5 및 성공 시)**:
  - 4꼭짓점 경계 마진 보너스: `+0.20 * clip(margin_mm, -15, 12.5)` (성공 스텝)
  - 정사각 정렬 보너스: `+0.80 * cos(4 * final_yaw)` (성공 스텝)
- **안전·물리 패널티**:
  - 바닥·모니터·장애물 충돌: `-1.5` / 스텝
  - 모니터 여유 `< 25 mm`: `-0.5 * (25 - clr) / 25`
  - 파지 전 큐브 밀림 (`not both_jaws`인데 큐브 이동): `-0.03 * push_mm`
  - 시간 페널티: `-0.015` / 스텝
- **CAPS 행동 평활화 (실물 STS3215 진동 억제 핵심)**:
  - 시간 평활화: `-0.06 * ||a_t - a_{t-1}||^2`
  - 행동 크기 정규화: `-0.01 * ||a_t||^2`
- **종료 보상**:
  - 2초 유지 성공: `+15.0`
  - 작업영역 이탈 실패: `-5.0`

---

## 4. 극한 성능 학습 엔진 설계

### 4.1 1순위 전략 (권장): **RLPD + Q-Filtered BC → 순수 온라인 Full-DR SAC**

> **핵심 원칙**: 데모는 **학습 초반 탐색 절벽 돌파용 오프라인 버퍼**로만 사용하며, **Stage 3에서는 데모 비율 0%의 순수 온라인 DR RL**로 전환합니다. 추론·평가·실물에는 오직 학습된 SAC `.zip`만 사용합니다.

#### ① 데모 수집 (`pure_rl/collect_demos.py`)
- 기존 6-DOF 해석적 궤적(Phase 0/1 물리 지식)을 **동일한 `PureRLPickPlace10HzEnv.step(a_t)` 인터페이스**를 통해 정규화 6D 행동 `a_t ∈ [-1, 1]^6`으로 변환해 실행하고, 실제 `env.step()`에서 `is_success == True`를 통과한 궤적만 저장합니다.
- **데모 구성 (총 250 에피소드 ≈ 17,000 전이, 수집 시간 ~2분)**:
  - 정상 성공 궤적 **200개** (스폰 전 영역 균등 커버 + `Seed >= 50000`, `Seed 0~9`·`100~129` 절대 배제)
  - **자율 재파지 복구 궤적 50개**: 접근 직전 큐브를 `10~18 mm` 무작위 이동시켜 빈 그립 발생 → 다시 열고 `ready` 복귀 → 재접근·재파지 → 성공하는 궤적 포함 (RL이 **스크립트 없이 스스로 복구하는 능력**을 배우도록 유도).

#### ② 알고리즘: `RLPDAsymmetricLayerNormSAC` (`pure_rl/rlpd_sac.py`)
- **네트워크**: Actor `[256, 256]` + Post-Linear `LayerNorm` (입력 63D → 출력 6D), Critic Ensemble `n_critics = 2` (선택적 `4`) × `[256, 256]` + Post-Linear `LayerNorm` (입력 81D + 6D → Q).
  - *LayerNorm 필수 이유*: RLPD 논문(ICML 2023)과 본 프로젝트 Phase 2에서 검증된 대로, 높은 UTD + 오프라인/온라인 혼합 배치에서 Q-발산을 원천 차단.
- **이중 버퍼 혼합 샘플링 (RLPD)**:
  - `DemoReplayBuffer` (고정, 20k 전이) + `OnlineReplayBuffer` (200k 전이)
  - 미니배치(`batch_size = 256`)를 `demo_ratio` 비율로 분할 샘플링:
    $$\mathcal{B} = \mathcal{B}_{\text{demo}}(\lfloor 256 \cdot \rho \rfloor) \cup \mathcal{B}_{\text{online}}(256 - \lfloor 256 \cdot \rho \rfloor)$$
- **Q-Filtered BC 보조 손실 (Stage 1 한정)**:
  $$\mathcal{L}_{\text{actor}} = \mathcal{L}_{\text{SAC}} + \lambda_{\text{bc}} \cdot \mathbb{E}_{(s, a_d) \sim \mathcal{B}_{\text{demo}}}\Big[\mathbb{I}\big(Q(s, a_d) > Q(s, \pi(s))\big) \cdot \|\pi(s) - a_d\|^2\Big]$$
  - RL 정책이 데모보다 더 높은 Q값을 찾으면 모방 손실이 **자동으로 0**이 되어 데모 성능을 뛰어넘을 수 있음.
- **CAPS 공간 평활화 정규화 (선택적 Actor 손실)**:
  $$\mathcal{L}_{\text{caps}} = \lambda_s \|\pi(s) - \pi(s + \epsilon)\|^2 \quad (\epsilon \sim \mathcal{N}(0, 0.01^2))$$
  - 비전 지터(`1~2 mm`)가 들어와도 정책 출력이 튀지 않도록 보장.

#### ③ 3단계 커리큘럼 스케줄 (GTX 1660 Ti 기준 총 ~60~90분)

| 단계 | 스텝 수 | DR 수준 | Demo 비율 $\rho$ | Q-Filtered BC $\lambda_{\text{bc}}$ | UTD (`grad_steps`) | 학습률 | 목적 |
|---|---:|---|---:|---:|---:|---:|---|
| **Stage 1** | 40,000 | Clean (DR OFF) | `0.50` | `1.0 → 0.0` (선형 감쇠) | 2 | `3e-4` | 10 Hz 6-DOF 전체 시퀀스·2초 유지 빠르게 정착 (Clean 95~100%) |
| **Stage 2** | 60,000 | Train DR (`±5 mm`, `±10°`, `±30%` 마찰, `0~50 ms` 지연) | `0.25 → 0.10` | `0.0` | 2 | `1.5e-4` | 비전 오차·지연·마찰 변화 대응 및 자율 재파지 습득 |
| **Stage 3** | 50,000 | Extended Stress DR (`±6 mm`, `±12°`, `±0.75°` 영점, 빈그립 섭동 15%) | **`0.00` (순수 온라인)** | `0.0` | 1 | `1e-4` | 데모 의존 완전 제거, 마진·정렬·평활도 극대화 |

- **체크포인트 선정**: 매 `10,000` 스텝마다 `DEV_SEEDS (100..129)` Clean + Standard-Stress 평가로 Best 모델 저장(`models_rl/pure_rl_10hz_best.zip`).
- **메모리 안전 수칙**: `SubprocVecEnv(4)` + 단일 평가 환경 재사용 + `OMP_NUM_THREADS=1` (WSL2 7.6 GiB OOM 방지).

---

### 4.2 2순위 대안 (데모 0개 완전 Tabula Rasa 순수 RL)

학습 중 데모조차 단 1개도 쓰지 않으려는 경우, 동일한 `PureRLPickPlace10HzEnv`와 `AsymmetricLayerNormSACPolicy`에 **Mixed-Stage Reset**만 활성화합니다.

- **학습 리셋 분포** (`eval`에서는 항상 100% 정상 `ready` 리셋):
  - 초기 `0~100k` 스텝: `ready 40%` / `pre-grasp 20%` / `grasped-lifted 20%` / `above-target 20%`
  - 중기 `100k~250k` 스텝: `ready` 비율을 `40% → 100%`로 선형 증가
  - 후기 `250k~500k` 스텝: `100% ready` + Full DR
- **예상 소요**: GTX 1660 Ti 기준 `400k~600k` 스텝(약 3~5시간). 1순위 RLPD 대비 시간은 4~5배 더 들지만, **데모 0개 순수 RL**을 증명하는 비교실험 대조군으로도 가치가 높습니다.

---

## 5. 실물 ROS 2 배포 연동 (`real_deploy/pure_rl_controller.py`)

기존 `real_deploy/` 파이프라인(`HomographyCalibrator`, `HybridCubeVision`, `ROS2RobotBackend`)을 그대로 재사용하되, 컨트롤러만 10 Hz 연속 RL 루프로 교체합니다.

```text
[Ready Pose] → 다중 프레임(5프레임) 중앙값 비전 초기 관측
     │
     ▼ (매 0.10 s = 10 Hz 루프, 최대 30.0 s)
  1. ROS 2 `/real/joint_states` (또는 `/joint_states`) 수신 + 워치독 검사
  2. 비전 갱신: d_xy >= 90 mm & area >= 200 px 일 때만 갱신, 근접 시 래칭
  3. 63D Actor 관측 구성 (현재 37D + 최근 2스텝 히스토리 26D)
  4. `predict_actor_only(policy, obs_63d)` → 6D 행동 `a_t ∈ [-1, 1]^6`
  5. 6-DOF 해석적 IK + 모니터 여유(>=18 mm)/속도 제한 클램프 → `q_next`
  6. 0.10 s 동안 하위 제어 주기(30~50 Hz)로 `q_curr → q_next` 부드럽게 보간 발행
  7. 종료 조건: 비전 타깃 안착 + 그리퍼 개방(>=0.25 rad) + 이격(>=35 mm) 2.0 s 유지 OR 30.0 s 도달
```

- **실물 특이사항**:
  - **하드코딩된 빈 그립 재시도 `if` 문 없음**: 만약 1차 파지에 실패해도 `grip_err` 히스토리와 비전 관측을 보고 **RL 정책 스스로 다시 열고 접근·재파지**합니다.
  - **`arm_io` 속도 대응**: `arm_io` 기본 속도(`0.35 rad/s`)는 10 Hz 제어에 느리므로, 실물에서는 Week 6 `arm_driver`(`1.0~2.0 rad/s`) 사용 또는 `arm_io` `max_vel_rad_s`를 `0.8~1.2 rad/s`로 상향 권장.
  - **배정 색상 반영**: `real_deploy.yaml`의 `color`와 `roi_adaptive_h_range`를 당일 조 배정 색상으로 일치시킬 것.

---

## 6. 제출용 시뮬레이션 영상 및 검증 게이트

### 6.1 제출 영상 개선 (`evaluate_pure_rl.py`)
기존 `evaluate_final.py` 감사에서 발견된 2가지 이슈를 설계 단계부터 해결합니다.
1. **외부 고정 3/4 시점 + 탑뷰 듀얼 렌더링**: 손목 카메라(`front_view`) 대신 외부 고정 `MjvCamera(lookat=[0.31, 0.0, 0.08], distance=0.72, azimuth=140, elevation=-28)` + `top_view` 조합으로 **준비 자세·인양 높이·완전 해제·밑면 안착**이 육안으로 명확히 확인되도록 녹화.
2. **정확한 2.00 s HUD 표기**: `hold_s = max(0, hold_steps - 1) * 0.10`으로 21번째 스텝(정확 2.00초)에 `2.00 / 2.00s` 표시.

### 6.2 필수 통과 검증 게이트 (Acceptance Criteria)

| 게이트 | 검증 항목 | 통과 기준 |
|---|---|---|
| **Gate 0 (RL 진정성)** | `ZeroAction (a=0)` 및 `RandomAction` (Seed 100~129) | **성공률 0.0% (0/30)** — 스크립트/Prior 의존 0% 증명 |
| **Gate 1 (격리·이식성)** | `load_policy_cpu()` + `verify_actor_isolation(n=64)` | `max_critic_sensitivity == 0.0`, CPU/GPU 행동 차 `< 1e-5` |
| **Gate 2 (개발 성능)** | `Seed 100~129` (30회 × 3단계 스트레스) | Clean **≥ 96.7%** / Std-Stress **≥ 93.3%** / Hard-Stress **≥ 83.3%**, 충돌 **0%**, 평균 마진 **≥ +6.0 mm** |
| **Gate 3 (자율 복구)** | 접근 중 큐브 `15 mm` 강제 이동 (스크립트 재시도 OFF) | **RL 단독 재접근·재파지 성공 ≥ 2/3**, 30초 이내 완료 |
| **Gate 4 (실물 루프백)** | 16:9→4:3 EGL 비전(조명 ±20%, σ=8) + 지연 50 ms + `arm_driver` | `Seed 100~129` **≥ 93.3%**, 충돌 **0%**, 행동 변동 `RMS(Δa) < 0.25` |
| **Gate 5 (공식 봉인 평가)** | **`Seed 0~9` (10회, Clean DR OFF)** + 1.0× 무편집 MP4 | **8~10/10 (목표 10/10)**, 전 회차 30초 이내·무충돌 |

---

## 7. 파일 구조 및 구현 로드맵

기존 `main` 브랜치와 `phase1/`·`phase2/`를 건드리지 않고 독립 worktree(`exp/pure-rl-10hz`)에서 구현합니다.

```text
pure_rl/
├── __init__.py
├── env_10hz.py            # PureRLPickPlace10HzEnv (6D Δ-Pose, 63D/81D, 무허점 성공판정)
├── reward.py              # S in [0, 6] 단조 잠재함수 차분 + CAPS 평활화 보상
├── collect_demos.py       # 동일 env.step() 인터페이스 기반 250개 성공+복구 데모 수집기
├── rlpd_sac.py            # RLPD 50:50 Demo/Online Replay + Q-Filtered BC + LayerNorm SAC
├── train_pure_rl.py       # 3단계 커리큘럼 학습기 (Stage 1~3) + BestDualEvalCallback
├── evaluate_pure_rl.py    # Gate 0~5 검증 + 외부 3/4 시점/탑뷰 1.0x 무편집 영상 녹화기
└── real_controller.py     # 10 Hz 순수 RL 실물 ROS 2 컨트롤러 (기존 real_deploy 백엔드 연동)
```

### 단계별 실행 일정 (총 약 1~2일)
1. **Step 1 (환경·판정 검증, ~1시간)**: `env_10hz.py` + `reward.py` 구현 및 `tests/test_success_judgment.py` 수준 단위 테스트(밀기 차단·그리퍼 미개방 차단·2.00초 경계·30초 초과·`ZeroAction=0%`) 100% 통과 확인.
2. **Step 2 (데모 수집·검증, ~30분)**: `collect_demos.py`로 정상 200 + 복구 50 궤적 생성, 전량 `env_10hz.step()` 통과(`100%`) 및 버퍼 저장(`data/pure_rl_demos_250.npz`).
3. **Step 3 (Stage 1~3 학습, ~1.5시간)**: `train_pure_rl.py` 실행 (`SubprocVecEnv(4)`, GTX 1660 Ti, 150k 스텝), `Seed 100~129`로 Best 모델 선정 및 CPU 포터블 재저장.
4. **Step 4 (Gate 0~4 검증 + 비교실험 기록, ~1시간)**: 기존 4-Step 스킬 RL vs 신규 10 Hz 100% 순수 RL의 정량 비교표 작성 (보고서 비교실험 10점용 강력한 자료 확보).
5. **Step 5 (공식 `Seed 0~9` 평가 & 410호 실물 검증)**: 봉인 시드 10회 영상 녹화 및 410호 현장 테스트 적용.
