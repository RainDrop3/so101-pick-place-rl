# 100% 순수 연속 RL (10 Hz 6-DOF Pick-and-Place) 극한 성능 설계서

> **목표**: 추론 시 하드코딩된 4단계 상태머신·사전 물리 오프셋·스크립트 재파지를 **0%**로 완전히 제거하고, `week12_sac`와 동일하게 **매 제어 스텝(10 Hz) RL 정책이 직접 6-DOF 행동을 출력**하여 [TERM_PROJECT.pdf](TERM_PROJECT.pdf) Advanced 과제에서 **시뮬 98~100% · 실물 STS3215 무진동 안정 수행**을 달성하는 아키텍처 설계.

---

## 1. 설계 철학 및 기존 구조와의 차이

| 항목 | 기존 4-Step 스킬 RL (`phase1/skill_env.py`) | **신규 100% 순수 연속 RL (`pure_rl/`)** |
|---|---|---|
| **추론 시 RL 제어 비중** | 4회 잔차 보정 (Prior 80~90% + RL 10~20%) | **100% 매 스텝 직접 제어** (하드코딩 시퀀스·오프셋 0%) |
| **`ZeroAction (a = 0)` 성능** | Clean 100% (평가 시 스크립트 의심 리스크) | **0.0% (제자리 정지 — RL 필수성 100% 입증)** |
| **제어 주기 / 에피소드 길이** | 4 steps/ep (하위 min-jerk 일괄 실행) | **10 Hz (`dt = 0.10 s`), 최대 300 steps (= 30.0 s)** |
| **Action 공간** | 단계별 잔차 파라미터 6D | **6D 연속 Δ-Pose + 그리퍼 (`Δx, Δy, Δz, Δpitch, Δq4, Δgrip`)** |
| **빈 그립/미끄러짐 복구** | `real_deploy` 외부 `if` 재시도 루프 | **RL 신경망 자체가 관측 히스토리로 감지해 자율 재파지** |
| **탐색 절벽 돌파 전략** | 좁은 Prior 주변 탐색 | **1순위: DemoMix-SAC (RLPD식 50:50 Demo-Replay + LayerNorm) + Q-Filtered BC → 온라인 DR RL (데모 비율 0.05까지 축소)**<br>**2순위(데모 0개): Mixed-Stage Reverse Reset 커리큘럼** |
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
   - **유효 인양(`_has_lifted`)**: 스텝 종료 시점 기준 양턱(`fixed_jaw` + `moving_jaw`) 동시 접촉 상태에서 큐브 밑면 `>= 25 mm`가 **연속 2스텝(0.20 s)** 유지되면 `True` (서브스텝 접촉 채터링 오탐 방지).
   - **밀기/끌기 우회 차단 리셋**: `_has_lifted == True`인 동안 **매 2 ms 서브스텝**마다 `cube_floor` 접촉 AND 밑면 높이 `<= 2 mm` AND `not bottom_xy_inside()`이면 즉시 `_has_lifted = False`로 리셋.
   - **밑면 전체 안착(`resting_inside`)**: 밑면 4꼭짓점 전체 `target_margin_mm >= 0.0`, 평탄(`max(bottom_z) - SURFACE_Z <= 2 mm`), `cube_floor` 접촉, 속도 `< 0.02 m/s`.
   - **완전 해제(`fully_released`)**: 해당 스텝의 **50개 전 서브스텝** `robot_cube` 비접촉 AND **`qpos[gripper] >= 0.25 rad`**(턱 끝 간격 ≥ 39.1 mm > 큐브 대각선 35.4 mm) AND `||TCP - cube|| >= 35 mm`.
   - **비가림 이격(`retreated`)**: `d_xy(TCP, cube) >= 90 mm` (Probe 0-C 탑뷰 비가림 조건). 실물 컨트롤러가 비전으로 안착을 확인하려면 이 조건이 필요하므로, 시뮬 판정에도 동일하게 포함해 **시뮬 성공 = 실물 종료 판정**이 되도록 일치시킴.
   - **2.00초 연속 유지**: `resting_inside` AND `fully_released` AND `retreated`가 **연속 21스텝**(`(21 - 1) × 0.10 s = 2.00 s`) 충족되고 `self.data.time <= 30.0 s`일 때만 `is_success = True` (학습 종료·모델 선정·Gate 기준).
   - **규정 판정 병기(`is_success_rule`)**: `retreated`를 뺀 `TERM_PROJECT.pdf` 원문 기준 판정도 `info`에 함께 기록. `is_success ⇒ is_success_rule`이므로 보고서·Gate 5에서는 두 값을 모두 제시.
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

정책은 매 0.10 s마다 현재 명령 상태 `(tcp_cmd, pitch_cmd, q4_cmd, grip_cmd)`에 대한 **증분(Delta)**만 출력합니다.

| 인덱스 | 의미 | 스텝당 최대 변화량 (`dt = 0.10 s`) | 물리 안전 클램프 (하드코딩 과제 규칙 없음) |
|---|---|---|---|
| `a[0]` | `Δx` | `±0.015 m` (`±150 mm/s`) | `x ∈ [0.15, 0.44] m` |
| `a[1]` | `Δy` | `±0.015 m` (`±150 mm/s`) | `y ∈ [-0.14, 0.14] m` |
| `a[2]` | `Δz` | `±0.015 m` (`±150 mm/s`) | `z ∈ [SURFACE_Z + 0.008, SURFACE_Z + 0.20] m` |
| `a[3]` | `Δpitch` | `±8.0°` (`±80°/s = ±1.40 rad/s`) | `pitch ∈ [30°, 82°]` |
| `a[4]` | `Δq4` (`Δwrist_roll` 직접 증분) | `±11.5°` (`±2.00 rad/s`, `arm_driver` 상한 일치) | `q4 ∈ [-1.80, +1.80] rad` (관절 한계 `[-2.74, +2.84]` 내 전면 턱 유지 — `±180°` 턱 뒤집힘 바닥충돌 및 분기점 점프 원천 차단) |
| `a[5]` | `Δgrip` (그리퍼 목표 각도 증분) | `±0.20 rad` (`±2.00 rad/s`, `arm_driver` 상한 일치) | `grip ∈ [0.00, 0.65] rad` |

- **IK 변환 (기존 자산 재사용 + 최근접 분기 선택)**: `SO101AnalyticalIK`([phase1/kinematics_6d.py](file:///home/yangys/emb_wt/pure-rl-10hz/phase1/kinematics_6d.py))의 폐형식 해를 쓰되, 기존 `solve()`는 elbow 분기 `+1`을 먼저 시도하고 실패 시 `-1`로 넘어가므로 경로 중 분기 점프가 생길 수 있음(무작위 직선 경로 500개 중 1개에서 `> 0.3 rad` 점프 실측). `pure_rl/`에 래퍼 `solve_nearest(tcp, pitch, q4, q_ref)`를 두어 **두 분기를 모두 계산한 뒤 `q_cmd`에 가장 가까운 해**를 선택(`phase1/` 무수정). FK 오차 `~10⁻¹³ mm`.
- **pitch–도달거리 결합 (실측)**: 같은 TCP 높이(`z = SURFACE_Z + 10 mm`, `y = 0`)에서도 pitch에 따라 IK 가능 `x` 상한이 크게 줄어듦. 행동 클램프 박스 전체의 **37.5%가 IK 불가**.

  | pitch | 50° | 60° | 70° | 75° | 82° |
  |---|---:|---:|---:|---:|---:|
  | IK 가능 `x` 상한 | 0.41 m | 0.39 m | 0.36 m | 0.34 m | 0.33 m |

  → 목표 `x = 0.39`에 가려면 pitch ≲ 58°가 필요. 행동 전체를 일괄 축소하는 방패는 "pitch 75°로 +x 전진" 상태에서 정책을 0으로 고착시키므로, 아래처럼 **투영(projection)** 방식으로 처리.
- **안전 방패 (Safety Shield — 작업 로직이 아닌 장비 보호 전용, 아래 순서로 적용)**:
  1. **범위 클램프**: `(tcp_next, pitch_next, q4_next, grip_next)`를 위 표의 박스 범위로 클램프.
  2. **목표 리드 제한**: `||tcp_next - tcp_actual|| > 0.030 m`이면 `tcp_actual` 기준 반경 30 mm 구면으로 투영 (접촉 시 명령 폭주 방지).
  3. **IK 가능성 투영 (pitch 우선)**: `solve_nearest(tcp_next, pitch_next, q4_next, q_cmd)`가 실패하면 **TCP 위치는 유지한 채 pitch만** `pitch_next`에서 가까운 순서(`±2°` 간격, `[30°, 82°]` 내)로 탐색해 첫 가능 해를 채택. 어떤 pitch로도 불가할 때만 **병진 성분**(`Δx, Δy, Δz`)을 `0.5 → 0.25 → 0.0`으로 축소(회전·그리퍼 성분은 유지).
  4. **관절 속도 제한 (방향 보존 균일 스케일)**: `Δq = q_next - q_cmd`, `s = min(1, min_i(max_vel_i · dt / |Δq_i|))`, `q_next = q_cmd + s · Δq`. 축별 개별 클리핑은 데카르트 이동 방향을 왜곡하므로 사용하지 않음. 방패는 항상 명목 `arm_driver` 프로파일 `[1.0, 1.0, 1.0, 1.5, 2.0, 2.0] rad/s`(1.0×)를 사용합니다. 실물 서보가 명령보다 느리게 따라오는 효과는 방패가 아니라 시뮬의 서브스텝 레이트 리미터(`vel_scale ∈ [0.7, 1.0]`, §4.1-③)로 모사합니다.
  5. **모니터 여유 검사**: 스크래치 `MjData`에 `q_next`를 넣고 `mj_kinematics` 후 `min_monitor_clearance_mm() < 18.0 mm`이면 `s`를 `0.5 → 0.25 → 0.0`으로 추가 축소 (기존 API는 `q`가 아니라 `MjData`를 받으므로 스크래치 데이터 필요, 호출당 ~0.13 ms 실측).
  6. **명령 적분기 재동기화 (필수)**: 방패 적용 후 최종 `q_cmd ← q_next`이고, 적분기 상태는 **반드시 `q_cmd`의 FK로 덮어씀**: `tcp_cmd ← FK_gripperframe(q_cmd)`, `pitch_cmd ← q_cmd[1] + q_cmd[2] + q_cmd[3]`, `q4_cmd ← q_cmd[4]`, `grip_cmd ← q_cmd[5]`. 이렇게 하지 않으면 클램프·스케일·투영이 일어날 때마다 `tcp_cmd`와 실제 관절 명령이 어긋나 누적 드리프트가 생기고, `cmd_track_err` 관측의 의미(마르코프성)가 깨짐.
  - **방패 개입 신호**: `shield_active`(3~5단계 중 하나라도 개입) 시 소폭 패널티(§3.4)를 주어 정책이 스스로 가능 영역 안에 머물도록 유도.
- **서브스텝 보간 (선형 고정)**: 1 스텝(50 substeps = 0.10 s) 동안 `q_ctrl(k) = q_cmd_prev + (k / 50) · (q_cmd_next - q_cmd_prev)` (`k = 1..50`)로 **선형 보간**하여 `data.ctrl`에 인가. **스텝 단위 min-jerk 보간은 사용 금지** — min-jerk는 구간 양 끝 속도가 0이므로 0.10 s마다 정지·재출발하는 10 Hz 맥동(진동)을 만듦. 선형 보간은 스텝 내 등속이고, 스텝 간 속도 변화는 CAPS 평활화(§3.4)로 억제. 실물(§5)도 동일한 선형 보간을 사용. `min_monitor_clearance_mm()`(메쉬 외곽점 계산)은 매 2 ms가 아닌 10~15 서브스텝(또는 10 Hz 스텝당 1회)만 호출해 학습 속도 확보.
- **ZeroAction 불변식**: `a = [0, 0, 0, 0, 0, 0]` 입력 시 직전 `q_cmd`는 이미 IK 가능·속도 제한을 만족하므로 방패가 개입하지 않고, 재동기화도 같은 값을 돌려줌(`q_cmd_next == q_cmd_prev`) → 로봇이 시작 `ready` 자세에 완전히 정지(**성공률 0%**). 단위 테스트로 300스텝 동안 `q_cmd` 변화 `< 1e-9`를 강제.

---

### 3.3 비대칭 관측 공간 (Asymmetric Actor-Critic + 3-Step 히스토리)

#### ① Actor 관측 (`69D`, 100% 실물 센서 전용 — 특권 정보 0개)
**현재 프레임 (`41D`)**:
| 그룹 | 차원 | 내용 (모두 `[-1, 1]` 정규화) | 실물 출처 |
|---|---:|---|---|
| `q_meas` | 6 | 6축 관절 각도 | STS3215 엔코더 |
| `dq_meas` | 6 | 6축 관절 각속도 `(q_t - q_{t-1}) / dt` | 엔코더 차분 |
| `tcp_xyz` | 3 | FK `gripperframe` 위치 | FK(`q_meas`) |
| `ee_orient` | 3 | `[pitch_norm, cos(closing_yaw), sin(closing_yaw)]` (1배각으로 180° 방향성 보존) | FK(`q_meas`) |
| `cmd_track_err` | 3 | `(tcp_cmd - tcp_meas) / 0.03` (내부 명령 적분기 추종 오차 — 마르코프성 보장) | 내부 명령 - FK |
| `grip_cmd` | 1 | `q_cmd[5]` 정규화 (`[0.00, 0.65] → [-1, 1]`) | 내부 명령 |
| `latched_cube_xy` | 2 | 탑뷰 2D 큐브 중심 (Probe 0-C `d_xy ≥ 90 mm` 래칭) | `/top_cam` + 호모그래피 |
| `latched_cube_yaw4` | 2 | `[cos(4·yaw), sin(4·yaw)]` (90° 정사각 대칭) | `minAreaRect` |
| `rel_cube_tcp_xy` | 2 | `(latched_cube_xy - tcp_xy) / 0.20` | 계산값 |
| `rel_tgt_cube_xy` | 2 | `(TARGET_XY - latched_cube_xy) / 0.20` | 계산값 |
| `rel_tgt_tcp_xy` | 2 | `(TARGET_XY - tcp_xy) / 0.20` | 계산값 |
| `grip_err` | 1 | `(q_meas[5] - q_cmd[5]) / 0.15` (넓은 분모로 지연 추종 오차와 실제 큐브 정지 구별) | 엔코더-명령 차 |
| `latch_flag` | 1 | `+1.0` (래칭 중) / `-1.0` (실시간 갱신 중) | 비전 상태 |
| `prev_action` | 6 | 직전 스텝 6D 행동 `a_{t-1}` | 내부 상태 |
| `elapsed_time` | 1 | `2 * (t / 30.0) - 1` | 타이머 |
| **소계** | **41** | | |

**단기 히스토리 (`t-1`, `t-2` 각 14D → `28D`)**:
- 각 과거 시점의 `[q_meas(6), grip_cmd(1), grip_err(1), prev_action(6)]` = 14D × 2 = **28D**
- **총 Actor 입력 = `41 + 28 = 69D`**
- *설계 의도*: 내부 명령 상태(`cmd_track_err`, `grip_cmd`)와 최근 0.3초간의 `grip_err` 추이(분모 `0.15 rad`)를 Actor가 직접 보게 하여, **최대 100 ms 제어 지연(학습 DR `0~100 ms`, 실물 예상 `50~80 ms`) 하에서도 일시적 닫힘 지연과 실제 큐브 정지(stall)·미끄러짐·빈 그립을 명확히 구별하고 자율 재파지**할 수 있게 함.

#### ② Critic 특권 관측 (`69D + 25D = 94D`, 학습 전용 — 추론 시 완전 격리)
| 특권 그룹 | 차원 | 내용 |
|---|---:|---|
| `gt_cube_xyz` | 3 | 시뮬레이터 참값 큐브 3D 중심 |
| `gt_cube_vel` | 3 | 시뮬레이터 참값 큐브 선속도 |
| `gt_cube_bottom_above` | 1 | 작업면 위 밑면 높이 `(m / 0.10)` |
| `gt_margin_norm` | 1 | 50×50 mm 4꼭짓점 경계 마진 `(mm / 25.0)` |
| `gt_cube_yaw4` | 2 | 참값 `[cos(4·yaw), sin(4·yaw)]` |
| `contacts_4` | 4 | `[fixed_jaw, moving_jaw, cube_floor, robot_obstacle]` |
| `judge_state` | 2 | `[has_lifted, hold_steps / 21.0]` |
| `dr_params` | 4 | `[friction_scale, mass_scale, delay_ms / 100, vel_scale]` (`vel_scale` = 서보 추종 속도 DR 배율, §3.2-4) |
| `joint_zero_bias` | 5 | 팔 5축 관절 영점 오차 정규화 (`bias_deg / 1.0°`) |
| **특권 소계** | **25** | **총 Critic 입력 = 94D** |

> **정책 클래스 일반화 (`pure_rl/policy.py`, `phase2/` 무수정)**: 기존 `phase2/final_policy.py`는 그대로 확장할 수 없습니다. `verify_actor_isolation()`에 `24`/`33` 차원과 `critic_lns == 4`(= `n_critics = 2` 전제)가 하드코딩되어 있기 때문입니다. `pure_rl/policy.py`에 다음과 같이 일반화한 사본을 둡니다.
> - `ActorOnlyExtractor` / `CriticFullExtractor` / `AsymmetricLayerNormSACPolicy`: 차원을 `observation_space["actor"/"critic"].shape`에서 읽음 (`"critic"` 키는 기존 규약대로 **전체 94D** = actor 69D + 특권 25D).
> - `verify_actor_isolation(model, n_checks)`: 무작위 입력 차원을 `model.observation_space`에서 읽고, LayerNorm 개수 검증을 `actor == 2`, `critic == critic_target == 2 × n_critics`로 일반화.
> - `predict_actor_only()` / `load_policy_cpu()`: actor 차원을 모델에서 읽고, `custom_objects`에 새 정책 클래스 경로를 등록.
> - 단위 테스트: `n_critics ∈ {2, 5}`, 임의 차원 조합에서 `max_critic_sensitivity == 0.0`을 강제.

---

### 3.4 보상 함수 설계 (`pure_rl/reward.py`)

20 Hz/10 Hz 연속 제어에서 가장 치명적인 **보상 파밍(lift-farming, hold-reset 반복, 근처 맴돌기)**과 **행동 떨림(jitter)**을 동시에 차단하기 위해 **단조 잠재함수 차분(Potential-Based Shaping) + 마일스톤 + CAPS 평활화**를 결합합니다.

#### ① 연속 단조 진행도 점수 $\Phi(s) \in [0, 6]$
| 구간 | 조건 | 잠재함수 $\Phi(s)$ |
|---|---|---|
| **Stage 0** `[0, 1)` | 미파지 접근 | $0.55 \exp(-8 d_{\text{eef,cube}}) + 0.25 \cdot \frac{1+\cos(4(\psi_{\text{ee}} - \psi_{\text{cube}}))}{2} + 0.15 \cdot \mathbb{I}[g > 0.35]$ |
| **Stage 1** `[1, 2)` | 양턱 접촉 (`both_jaws`) | $1.0 + 0.90 \cdot \text{clip}(h_{\text{bottom}} / 0.030, 0, 1)$ |
| **Stage 2** `[2, 3)` | `has_lifted` (운반) | $2.0 + 0.65 \exp(-10 d_{\text{cube,tgt}}) + 0.25 \cdot \frac{1+\cos(4\psi_{\text{cube}})}{2}$ |
| **Stage 3** `[3, 4)` | `has_lifted` & `bottom_xy_inside` (소프트-드롭 하강) | $3.0 + 0.70 \exp(-30 \max(0, h_{\text{bottom}} - 0.010)) + 0.20 \cdot \text{clip}(\text{margin}/12.5, 0, 1)$ |
| **Stage 4** `[4, 5)` | `has_lifted` & `inside` & `resting` & `not released` (개방) | $4.0 + 0.90 \cdot \text{clip}((q_{\text{grip}} - 0.05)/0.20, 0, 1)$ |
| **Stage 5** `[5, 6]` | `has_lifted` & `inside` & `resting` & `released` (비가림 후퇴 + 유지) | $5.0 + 0.40 \cdot \text{clip}\big((d_{xy,\text{eef,cube}} - 0.035)/0.055, 0, 1\big) + 0.60 \cdot \text{clip}(\text{hold\_steps} / 21.0, 0, 1)$ |

> **핵심 물리 보정 2건**:
> - **Stage 3 (`h_bottom - 0.010` 평탄화)**: Phase 0-B에서 확인된 `pitch 75°→50°` 운반 시 `25°` 기울기 때문에 바닥 밀착 해제(`56.7%`) 대신 **저고도 소프트-드롭 대역(`h_bottom ≤ 10 mm`, `100%`)**에서 최대 잠재값을 부여해 바닥 충돌을 방지.
> - **Stage 4/5 분리 (개방 → 후퇴 → 유지)**: Stage 4는 아직 접촉 중이라 `d_xy`가 사실상 ~35 mm를 넘을 수 없으므로 **개방(`q_grip → 0.25 rad`)만** 보상. 후퇴는 해제가 끝난 Stage 5에서 `d_xy: 35 → 90 mm` 구간으로 보상하고, `hold_steps`는 §2의 `retreated`(`d_xy ≥ 90 mm`)를 포함한 조건에서만 증가. 따라서 정책이 35 mm 근처에 머물면 Φ가 5.0에서 더 오르지 않고 성공도 판정되지 않음 → **시뮬 성공 = 실물 비전 확인 가능 상태**가 보장됨. 후퇴 완료 + 21스텝 유지 시 Φ = 6.0.

#### ② 스텝 보상 총합 (`O(1)` 스케일 유지)
$$r_t = r_{\text{prog}} + r_{\text{milestone}} + r_{\text{quality}} + r_{\text{safety}} + r_{\text{smooth}} + r_{\text{term}}$$

- **잠재함수 차분**: $r_{\text{prog}} = 4.0 \cdot (\gamma \Phi(s_{t+1}) - \Phi(s_t))$, **`γ = 0.99`** (SAC `gamma`와 반드시 동일 값; 유효 지평 ~100스텝 = 10 s). Ng et al. 정리로 왕복 파밍 원천 차단.
  - **정지 시 부호 (정정)**: 상태가 변하지 않으면 $r_{\text{prog}} = -4(1-\gamma)\Phi$ 로 **음수**입니다 (Φ = 5 → `-0.20`, Φ = 6 → `-0.24` / 스텝). 이는 진행도가 높을수록 커지는 암묵적 시간 압박으로 작용하며, 되돌아가면 즉시 `-4ΔΦ`를 받으므로 퇴행 유인은 없음.
  - **종료·절단 처리 (명시)**:
    - **성공 종료** (`terminated=True`): 실제 $\Phi(s_T) = 6.0$을 그대로 사용 (0으로 두면 성공 스텝에 `-24`가 발생해 함수 근사 학습을 해침).
    - **실패 종료** (`terminated=True`, 작업영역 이탈 등): $\Phi(s_T) := 0$ 으로 두어 누적 진행도를 회수 (`-4γ·0 + ...` → 최대 `-4Φ(s_{T-1})`). 이 때문에 아래 실패 종료 보상은 `-5.0 → -2.0`으로 축소.
    - **시간 절단** (300스텝 도달): `terminated=False`, `truncated=True`로 반환해 SB3가 부트스트랩하도록 함. $\Phi(s_T)$는 실제 값을 사용.
- **마일스톤 (비-잠재 파밍 차단)**:
  - `has_lifted` 최초 달성 `+2.0` (에피소드당 1회 한정), 목표 밖 낙하로 리셋 시 `-3.0`
  - *(주의)* Stage 5 스텝별 별도 유지 보너스는 두지 않음 (`hold_steps=19` 리셋 반복 파밍 원천 봉쇄; 필요 시 에피소드당 `max_hold_steps` 최초 갱신 시에만 지급)
- **안착 품질 (Stage 4~5 및 성공 시)**:
  - 4꼭짓점 경계 마진 보너스: `+0.20 * clip(margin_mm, -15, 12.5)` (성공 스텝)
  - 정사각 정렬 보너스: `+0.80 * cos(4 * final_yaw)` (성공 스텝)
- **안전·물리 패널티**:
  - 바닥·모니터·장애물 충돌: `-1.5` / 스텝
  - 모니터 여유 `< 25 mm`: `-0.5 * (25 - clr) / 25`
  - 파지 전 큐브 밀림: `-0.03 * Δpush_mm_t`, 여기서 `Δpush_mm_t = max(0, ||cube_xy(t+1) - cube_xy(t)|| · 1000 - 0.5)` (**스텝당 증분**, 0.5 mm 데드존). **`not has_lifted` AND `not both_jaws`인 스텝에만** 적용. 기존 `_pre_grasp_push_mm`처럼 초기 위치 기준 누적값을 매 스텝 부과하면, 목표에 놓고 손을 뗀 뒤(`not both_jaws`)에도 매 스텝 약 `-2.7`(≈ 90 mm × 0.03)이 들어가 성공 직전을 벌하게 되므로 금지.
  - 안전 방패 개입 (`shield_active`, §3.2): `-0.05` / 스텝
  - 시간 페널티: `-0.015` / 스텝
- **CAPS 행동 평활화 (실물 STS3215 진동 억제 핵심)**:
  - 시간 평활화: `-0.06 * ||a_t - a_{t-1}||^2`
  - 행동 크기 정규화: `-0.01 * ||a_t||^2`
- **종료 보상**:
  - 2초 유지 성공 (`retreated` 포함, §2): `+15.0`
  - 작업영역 이탈 실패: `-2.0` (+ 위 종료 처리에 따른 $\Phi(s_T) := 0$ 회수)

---

## 4. 극한 성능 학습 엔진 설계

### 4.1 1순위 전략 (권장): **DemoMix-SAC (RLPD식 대칭 샘플링 + LayerNorm) + Q-Filtered BC → 온라인 Full-DR SAC**

> **핵심 원칙**: 데모는 **학습 중 리플레이 버퍼의 일부**로만 쓰이며, 추론·평가·실물에는 오직 학습된 SAC `.zip`만 사용합니다. Stage 3에서도 데모 비율을 0으로 내리지 않고 `0.10 → 0.05`로 유지합니다. 추론에는 어차피 데모가 쓰이지 않으므로 0으로 내려도 배포 정책의 "순수성"은 높아지지 않고, 분포가 바뀌는 Stage 3에서 성공 궤적을 잊어버릴(catastrophic forgetting) 위험만 커지기 때문입니다.

#### ① 데모 수집 (`pure_rl/collect_demos.py`)
- 기존 6-DOF 해석적 궤적(Phase 0/1 물리 지식)을 **동일한 `PureRLPickPlace10HzEnv.step(a_t)` 인터페이스**를 통해 정규화 6D 행동 `a_t ∈ [-1, 1]^6`으로 변환해 실행하고, 실제 `env.step()`에서 `is_success == True`를 통과한 궤적만 저장합니다. 모든 데모는 해제 후 반드시 **`d_xy ≥ 100 mm`**(탑뷰 비가림 영역)까지 후퇴해 2.00 s 유지를 완료합니다.
- **데모 구성 (총 250 에피소드 ≈ 17,000 전이, 수집 시간 ~2분)**:
  - 정상 성공 궤적 **200개** (스폰 전 영역 균등 커버 + `Seed >= 50000`, `Seed 0~9`·`100~129` 절대 배제)
  - **자율 재파지 복구 궤적 50개**: **비전 래칭 직후(`d_xy < 90 mm`, 하강 중/닫기 직전)** 큐브를 `10~18 mm` 무작위 이동시켜 빈 그립 발생 → 다시 열고 `d_xy ≥ 100 mm`(`ready` 근방) 복귀해 탑뷰 재관측 → 재접근·재파지 → `d_xy ≥ 100 mm` 후퇴 후 성공하는 궤적 포함 (RL이 **스크립트 없이 스스로 복구하는 능력**을 배우도록 유도).

#### ② 알고리즘: `DemoMixAsymLayerNormSAC` (`pure_rl/demomix_sac.py`)
- **명칭 정정 (RLPD와의 차이 명시)**: RLPD(Ball et al., ICML 2023)의 핵심 3요소는 ① 50:50 대칭 샘플링 ② LayerNorm ③ **대형 Critic 앙상블(10개, 무작위 2개 부분집합) + 높은 UTD(~20)** 입니다. 본 설계는 GTX 1660 Ti 연산 예산 때문에 ①②만 채택하고 ③은 채택하지 않으므로, 보고서·코드에서 "RLPD"가 아니라 **"DemoMix-SAC (RLPD식 대칭 샘플링 + LayerNorm)"**으로 표기합니다. 따라서 RLPD 논문 수준의 샘플 효율을 전제하지 않습니다.
- **네트워크**: Actor `[256, 256]` + Post-Linear `LayerNorm` (입력 **69D** → 출력 6D), Critic `n_critics = 2` × `[256, 256]` + Post-Linear `LayerNorm` (입력 **94D** + 6D → Q), `gamma = 0.99`(§3.4와 동일), `tau = 0.005`.
  - *LayerNorm 필수 이유*: 본 프로젝트 Phase 2에서 검증된 대로, 오프라인/온라인 혼합 배치에서 Q-발산을 억제.
- **선택 비교실험 `RLPD-lite` (여유 시)**: `n_critics = 5`, 타깃 Q는 무작위 2개 부분집합의 min (REDQ 방식), UTD `4`. SB3 기본 `ContinuousCritic`는 전체 critic의 min을 쓰므로 부분집합 타깃은 `train()` 오버라이드에서 구현. 기본안 대비 샘플 효율·학습 시간을 비교표로 기록.
- **SB3 확장 범위 (구현량 명시)**: SB3 `SAC`에는 이중 버퍼·BC 손실·CAPS 손실이 없으므로 `SAC.train()`을 오버라이드합니다. ① 두 `DictReplayBuffer`(demo/online)에서 비율대로 샘플해 dict별로 이어붙이기(`observations`, `next_observations`, `actions`, `rewards`, `dones`, timeout 처리 포함) ② actor 손실에 BC·CAPS 항 추가 ③ `demo_ratio`·`λ_bc` 스케줄을 콜백에서 갱신. 데모 버퍼는 actor 69D와 critic 94D 관측을 모두 저장해야 하며, 데모 수집 env의 DR 파라미터(Clean = 명목값)를 특권 관측에 그대로 기록합니다.
- **이중 버퍼 혼합 샘플링 (RLPD식 대칭 샘플링)**:
  - `DemoReplayBuffer` (고정, 20k 전이) + `OnlineReplayBuffer` (200k 전이)
  - 미니배치(`batch_size = 256`)를 `demo_ratio` 비율로 분할 샘플링:
    $$\mathcal{B} = \mathcal{B}_{\text{demo}}(\lfloor 256 \cdot \rho \rfloor) \cup \mathcal{B}_{\text{online}}(256 - \lfloor 256 \cdot \rho \rfloor)$$
- **Q-Filtered BC 보조 손실 (Stage 1 한정, 약한 초기 가중치)**:
  $$\mathcal{L}_{\text{actor}} = \mathcal{L}_{\text{SAC}} + \lambda_{\text{bc}} \cdot \overline{|Q|} \cdot \mathbb{E}_{(s, a_d) \sim \mathcal{B}_{\text{demo}}}\Big[\mathbb{I}\big(Q(s, a_d) > Q(s, \mu_\pi(s))\big) \cdot \tfrac{1}{6}\|\mu_\pi(s) - a_d\|^2\Big], \quad \overline{|Q|} = \text{stopgrad}\big(\text{mean}_{\mathcal{B}} |Q(s, \mu_\pi(s))|\big)$$
  - **스케일 정규화**: SAC actor 손실의 크기는 Q값 크기(보상 스케일·학습 진행에 따라 수~수십)에 비례하므로, BC 항에 배치 평균 $\overline{|Q|}$(그래디언트 차단)를 곱해 **λ_bc가 "Q 대비 BC 비중"을 뜻하도록** 만듭니다 (TD3+BC의 정규화와 같은 취지). BC 오차는 행동 차원 수(6)로 나눠 `[0, 4]` 범위로 맞춥니다.
  - 결정적 평균 $\mu_\pi(s) = \tanh(\text{actor.mu}(s))$에 약한 초기 가중치(`λ_bc = 0.3 → 0.0`)를 적용하고 `ent_coef="auto_0.1"`, `target_entropy=-3.5`를 명시하여 Stage 1 엔트로피 조기 붕괴를 방지.
  - RL 정책이 데모보다 더 높은 Q값을 찾으면 모방 손실이 **자동으로 0**이 되어 데모 성능을 뛰어넘을 수 있음.
- **CAPS 공간 평활화 정규화 (선택적 Actor 손실)**:
  $$\mathcal{L}_{\text{caps}} = \lambda_s \|\mu_\pi(s) - \mu_\pi(s + \epsilon)\|^2 \quad (\epsilon \sim \mathcal{N}(0, 0.01^2))$$
  - 비전 지터(`1~2 mm`)가 들어와도 정책 출력이 튀지 않도록 보장.

#### ③ 3단계 커리큘럼 스케줄 (GTX 1660 Ti 기준 총 ~60~90분)

| 단계 | 스텝 수 | DR 수준 | Demo 비율 $\rho$ | Q-Filtered BC $\lambda_{\text{bc}}$ | UTD (SB3 `grad_steps`, `n_envs=4`) | 학습률 | 목적 |
|---|---:|---|---:|---:|---:|---:|---|
| **Stage 1** | 40,000 | Clean (DR OFF) | `0.50` | `0.3 → 0.0` (선형 감쇠) | `2.0` (`gradient_steps=8`) | `3e-4` | 10 Hz 6-DOF 전체 시퀀스·2초 유지 빠르게 정착 (Clean 95~100%) |
| **Stage 2** | 60,000 | Train DR (`±5 mm`, `±10°`, `±30%` 마찰, `0~80 ms` 지연, 속도 `0.7~1.0×`) | `0.25 → 0.10` | `0.0` | `2.0` (`gradient_steps=8`) | `1.5e-4` | 비전 오차·지연·마찰·속도 변화 대응 및 자율 재파지 습득 |
| **Stage 3** | 50,000 | Extended Stress DR (`±6 mm`, `±12°`, `±0.75°` 영점, `0~100 ms` 지연, 속도 `0.7~1.0×`, 래칭 후 빈그립 섭동 15%) | `0.10 → 0.05` | `0.0` | `1.0` (`gradient_steps=4`) | `1e-4` | 데모 비중 최소화(망각 방지용 소량 유지), 마진·정렬·평활도 극대화 |

- **지연 DR 구현 (§3.3 설계 의도와 정합)**: 실물 지연 추정치는 `50~80 ms`이므로, 기존 `skill_env.py`의 2 ms 서브스텝 명령 큐 방식으로 **Stage 2 `0~80 ms`, Stage 3 `0~100 ms`**를 에피소드마다 균등 샘플합니다 (실물 예상치가 DR 범위 가장자리에 놓이지 않도록 상한에 여유). 지연값은 Critic 특권 관측 `delay_ms / 100`으로 제공합니다.
- **서보 추종 속도 DR (`vel_scale`)**: 안전 방패(§3.2-4)는 항상 명목 `arm_driver` 프로파일(1.0×)로 명령을 제한하고, 시뮬에서는 별도로 **서브스텝마다 `data.ctrl` 변화율을 `vel_scale × arm_driver 프로파일`로 제한하는 레이트 리미터**(실물 드라이버 틱 단위 속도 제한 모사, `real_deploy/policy_controller.py`의 루프백 방식과 동일)를 둡니다. `vel_scale ~ U(0.7, 1.0)` (Stage 2~3), Clean = 1.0.
- **SB3 UTD 정합 주의**: `SubprocVecEnv(4)` + `train_freq=1` 구성에서는 1회 rollout마다 4개 환경 스텝이 수집되므로 **`gradient_steps = 4 × UTD`** (`UTD=2 → 8`, `UTD=1 → 4`)로 설정.
- **체크포인트 선정**: 매 `10,000` 스텝마다 `DEV_SEEDS (100..129)` Clean + Standard-Stress 평가로 Best 모델 저장(`models_rl/pure_rl_10hz_best.zip`).
- **메모리 안전 수칙**: `SubprocVecEnv(4)` + 단일 평가 환경 재사용 + `OMP_NUM_THREADS=1` (WSL2 7.6 GiB OOM 방지).

---

### 4.2 2순위 대안 (데모 0개 완전 Tabula Rasa 순수 RL — 여유 시 비교실험)

학습 중 데모조차 단 1개도 쓰지 않으려는 경우, 동일한 `PureRLPickPlace10HzEnv`와 `AsymmetricLayerNormSACPolicy`에 **Mixed-Stage Reset**만 활성화합니다. *(410호 현장 일정 우선 원칙상 1순위 DemoMix-SAC로 Gate 0~4 및 실물 검증을 먼저 완료한 뒤, 여유 시 보고서 비교실험 대조군으로 실행)*

- **학습 리셋 분포** (`eval`에서는 항상 100% 정상 `ready` 리셋):
  - 초기 `0~100k` 스텝: `ready 40%` / `pre-grasp 20%` / `grasped-lifted 20%` / `above-target 20%`
  - 중기 `100k~250k` 스텝: `ready` 비율을 `40% → 100%`로 선형 증가
  - 후기 `250k~500k` 스텝: `100% ready` + Full DR
- **예상 소요**: GTX 1660 Ti 기준 `400k~600k` 스텝(약 3~5시간). 1순위 DemoMix-SAC 대비 시간은 4~5배 더 들지만, **데모 0개 순수 RL**을 증명하는 비교실험 대조군으로도 가치가 높습니다.

---

## 5. 실물 ROS 2 배포 연동 (`real_deploy/pure_rl_controller.py`)

기존 `real_deploy/` 파이프라인(`HomographyCalibrator`, `HybridCubeVision`, `ROS2RobotBackend`)을 그대로 재사용하되, 컨트롤러만 10 Hz 연속 RL 루프로 교체합니다.

```text
[Ready Pose] → 다중 프레임(5프레임) 중앙값 비전 초기 관측
     │
     ▼ (매 0.10 s = 10 Hz 루프, 최대 30.0 s)
  1. ROS 2 `/real/joint_states` (또는 `/joint_states`) 수신 + 워치독 검사
  2. 비전 갱신: d_xy >= 90 mm & area >= 200 px 일 때만 갱신, 근접 시 래칭
  3. 69D Actor 관측 구성 (현재 41D + 최근 2스텝 히스토리 28D)
  4. `predict_actor_only(policy, obs_69d)` → 6D 행동 `a_t ∈ [-1, 1]^6`
  5. 시뮬과 동일한 안전 방패(§3.2 1~6단계: 범위 클램프 → 리드 제한 → pitch 우선 IK 투영 → 방향 보존 속도 스케일 → 모니터 여유 ≥ 18 mm → FK 재동기화) → `q_next` (시뮬·실물이 같은 `pure_rl/shield.py` 모듈을 import)
  6. 0.10 s 동안 하위 제어 주기(30~50 Hz)로 `q_cmd_prev → q_next` **선형 보간** 발행 (min-jerk 금지, §3.2)
  7. 종료 조건 (시뮬 `is_success`와 동일 정의, §2): 비가림 후퇴(`d_xy >= 90 mm`) 상태에서 비전 타깃 안착 + 그리퍼 개방(>=0.25 rad) + 이격(>=35 mm)이 2.0 s 유지 OR 30.0 s 도달
```

- **실물 특이사항**:
  - **하드코딩된 빈 그립 재시도 `if` 문 없음**: 만약 1차 파지에 실패해도 `grip_err` 히스토리와 비전 관측을 보고 **RL 정책 스스로 다시 열고 접근·재파지**합니다.
  - **실물 드라이버: `arm_driver` 확정**: 학습 DR의 서보 속도 범위는 `arm_driver` 프로파일의 `0.7~1.0×`, 즉 최소 `[0.70, 0.70, 0.70, 1.05, 1.40, 1.40] rad/s`입니다. `arm_io` 기본값 `[0.35, 0.35, 0.35, 0.45, 0.55, 0.60]`은 전 축이 이 범위 밖이고, 기존 권장값(전 축 `0.8~1.2 rad/s`)도 `wrist_roll`·`gripper`가 범위 밖이므로 **학습 분포를 벗어납니다**. 따라서 Week 6 `arm_driver`(`/joint_targets` 100 Hz, 300 ms 타임아웃)로 배포합니다.
  - **`arm_io` 대체 사용 조건 (비상 시)**: `arm_io`를 써야 한다면 `max_vel_rad_s`를 **`arm_driver` 프로파일과 같은 `[1.0, 1.0, 1.0, 1.5, 2.0, 2.0]`**으로 설정한 경우에만 허용합니다. 기본값(`0.35 rad/s`)으로 배포하는 것은 금지합니다. 설정할 수 없으면 해당 드라이버 프로파일로 DR 범위를 다시 잡아 Stage 3를 재학습해야 합니다.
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
| **Gate 3 (자율 복구)** | 비전 래칭 후(`d_xy < 90 mm`, 닫기 직전) 큐브 `15 mm` 강제 이동 (스크립트 재시도 OFF) | **RL 단독 후퇴(`d_xy ≥ 90 mm`)·재접근·재파지 성공 ≥ 2/3**, 30초 이내 완료 |
| **Gate 4 (실물 루프백)** | 16:9→4:3 EGL 비전(조명 ±20%, σ=8) + 지연 **50 ms / 80 ms** (2회 측정) + `arm_driver` (`vel_scale = 0.7`) | 두 지연 조건 모두 `Seed 100~129` **≥ 93.3%**, 충돌 **0%**, 행동 변동 `RMS(Δa) < 0.25` (참고 기록: 100 ms 성공률) |
| **Gate 5 (공식 봉인 평가)** | **`Seed 0~9` (10회, Clean DR OFF)** + 1.0× 무편집 MP4 | **8~10/10 (목표 10/10)**, 전 회차 30초 이내·무충돌 |

---

## 7. 파일 구조 및 구현 로드맵

기존 `main` 브랜치와 `phase1/`·`phase2/`를 건드리지 않고 독립 worktree(`exp/pure-rl-10hz`)에서 구현합니다.

```text
pure_rl/
├── __init__.py
├── env_10hz.py            # PureRLPickPlace10HzEnv (6D Δ-Pose/Δq4, 69D/94D, 무허점 성공판정)
├── reward.py              # S in [0, 6] 단조 잠재함수 차분 + CAPS 평활화 보상
├── shield.py              # 안전 방패 1~6단계 (solve_nearest·pitch 우선 투영·균일 속도 스케일·FK 재동기화) — 시뮬/실물 공용
├── collect_demos.py       # 동일 env.step() 인터페이스 기반 250개 성공+복구 데모 수집기
├── demomix_sac.py         # DemoMix-SAC: RLPD식 Demo/Online 대칭 샘플링 + Q-Filtered BC(|Q| 정규화) + CAPS + LayerNorm (SAC.train 오버라이드)
├── policy.py              # 차원 일반화 AsymmetricLayerNormSACPolicy + verify_actor_isolation (phase2/ 무수정)
├── train_pure_rl.py       # 3단계 커리큘럼 학습기 (Stage 1~3) + BestDualEvalCallback
├── evaluate_pure_rl.py    # Gate 0~5 검증 + 외부 3/4 시점/탑뷰 1.0x 무편집 영상 녹화기
└── real_controller.py     # 10 Hz 순수 RL 실물 ROS 2 컨트롤러 (기존 real_deploy 백엔드 연동)
```

### 단계별 실행 일정 (총 약 1~2일)
1. **Step 1 (환경·판정 검증, ~1시간)**: `env_10hz.py` + `reward.py` 구현 및 `tests/test_success_judgment.py` 수준 단위 테스트(밀기 차단·그리퍼 미개방 차단·비가림 후퇴 미달 차단·2.00초 경계·30초 초과·`ZeroAction=0%`·방패 후 `tcp_cmd == FK(q_cmd)`·성공 후 밀림 패널티 0·성공/실패/절단 종료 Φ 처리) 100% 통과 확인.
2. **Step 2 (데모 수집·검증, ~30분)**: `collect_demos.py`로 정상 200 + 복구 50 궤적 생성, 전량 `env_10hz.step()` 통과(`100%`) 및 버퍼 저장(`data/pure_rl_demos_250.npz`).
3. **Step 3 (Stage 1~3 학습, ~1.5시간)**: `train_pure_rl.py` 실행 (`SubprocVecEnv(4)`, GTX 1660 Ti, 150k 스텝), `Seed 100~129`로 Best 모델 선정 및 CPU 포터블 재저장.
4. **Step 4 (Gate 0~4 검증 + 비교실험 기록, ~1시간)**: 기존 4-Step 스킬 RL vs 신규 10 Hz 100% 순수 RL의 정량 비교표 작성 (보고서 비교실험 10점용 강력한 자료 확보).
5. **Step 5 (공식 `Seed 0~9` 평가 & 410호 실물 검증)**: 봉인 시드 10회 영상 녹화 및 410호 현장 테스트 적용.
