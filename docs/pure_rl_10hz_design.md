# 100% 순수 연속 RL (10 Hz 6-DOF Pick-and-Place) 극한 성능 설계서

> **목표**: 추론 시 하드코딩된 4단계 상태머신·사전 물리 오프셋·스크립트 재파지를 **0%**로 완전히 제거하고, `week12_sac`와 동일하게 **매 제어 스텝(10 Hz) RL 정책이 직접 6-DOF 행동을 출력**하여 [TERM_PROJECT.pdf](TERM_PROJECT.pdf) Advanced 과제에서 **시뮬 98~100% · 실물 STS3215 무진동 안정 수행**을 달성하는 아키텍처 및 구현 명세서.

---

## 1. 설계 철학 및 기존 구조와의 차이

| 항목 | 기존 4-Step 스킬 RL (`phase1/skill_env.py`) | **신규 100% 순수 연속 RL (`pure_rl/`)** |
|---|---|---|
| **추론 시 RL 제어 비중** | 4회 잔차 보정 (Prior 80~90% + RL 10~20%) | **100% 매 스텝 직접 제어** (하드코딩 시퀀스·오프셋 0%) |
| **`ZeroAction (a = 0)` 성능** | Clean 100% (평가 시 스크립트 의심 리스크) | **0.0% (제자리 정지 — RL 필수성 100% 입증)** |
| **제어 주기 / 에피소드 길이** | 4 steps/ep (하위 min-jerk 일괄 실행) | **10 Hz (`dt = 0.10 s`), 최대 300 steps (= 30.0 s)** |
| **Action 공간** | 단계별 잔차 파라미터 6D | **6D 연속 Δ-Pose + 그리퍼 (`Δx, Δy, Δz, Δpitch, Δq4, Δgrip`)** |
| **빈 그립/미끄러짐 복구** | `real_deploy` 외부 `if` 재시도 루프 | **RL 신경망 자체가 비전 언래칭·관측 히스토리로 감지해 자율 재파지** |
| **탐색 절벽 돌파 전략** | 좁은 Prior 주변 탐색 | **1순위: DemoMix-SAC (RLPD식 50:50 Demo-Replay + LayerNorm) + Q-Filtered BC → 온라인 DR RL (데모 비율 0.05까지 축소)**<br>**2순위(데모 0개): Mixed-Stage Reverse Reset 커리큘럼** |
| **제공 모델·규정 준수** | `models/` 무수정, `Seed 0~9` 봉인 | **`models/` 무수정 + 엄격 판정(개방각·밀기 리셋 보강) + `Seed 0~9` 봉인** |

---

## 2. 규정 준수 및 무결성 제약 (`TERM_PROJECT.pdf` 엄격 반영)

기존 감사에서 발견된 미세 허점까지 모두 봉쇄합니다.

1. **제공 모델 및 기존 코드 무수정**:
   - `models/robot.xml`, `models/physicai_arm.xml`, `models/pick_place_scene.xml`, `models/assets/` 및 기본 물리 파라미터(액추에이터 `forcerange ±3.35 N·m`, `kp=998.22`, `kv=2.731`, 기본 solver/friction/mass) **절대 수정 금지** (학습 DR에서만 메모리상 마찰·질량 임시 섭동, 평가 Clean은 100% 명목값).
   - 기존 `phase1/`, `phase2/`, `real_deploy/` 디렉터리도 수정하지 않고 독립 디렉터리 `pure_rl/`과 전용 테스트 `tests/test_pure_rl_10hz.py`에 구현합니다.
2. **좌표·스폰·목표·시간 규정 고정**:
   - 큐브 `25 × 25 × 25 mm` (`CUBE_HALF = 0.0125 m`), `SURFACE_Z = -0.0048495945 m`, 초기 중심 높이 `CUBE_CENTER_Z = SURFACE_Z + CUBE_HALF + 0.0005 m`
   - 스폰 `X ∈ [0.270, 0.330]`, `Y ∈ [-0.060, 0.060]`, `yaw ∈ [-π, π]` (독립 `self._rng = np.random.default_rng(seed)`로 DR RNG와 완전 분리)
   - 목표 `(0.390, 0.000)` 중심 `50 × 50 mm` (`TARGET_HALF = 0.025 m`)
   - 시작: 빈 그리퍼 비접촉 `ready` 자세(`(0.23, 0.0, 0.14)`, `pitch = 55°`, `q4 = 0.0 rad`, `grip = 0.50 rad`). 영점 오차 DR(`joint_zero_bias`)이 활성화된 경우 `qpos_init = clip(q_ready + joint_zero_bias, lo, hi)` 및 `ctrl_init = qpos_init`으로 초기화하여 시작 시 엔코더 `q_meas == q_ready`를 유지하고 1스텝 점프를 방지. 리셋 후 `assert not contacts["robot_cube"]` 명시 검사, 0.1 s(50 서브스텝) 안정화 후 `data.time = 0.0` 초기화.
   - 시간 상한: 물리 시간 `30.0 s` (`max_steps = 300`, `frame_skip = 50`, `dt_physics = 0.002 s`).
3. **무허점(Zero-Loophole) 성공 판정 및 서브스텝 검사 주기**:
   - **서브스텝 검사 주기 (50 substeps = `0.10 s`, `k = 1..50`)**:
     - **매 서브스텝 (`k = 1..50`)**: `mon.contacts(data)` 호출(50회 합계 ~1.2 ms 실측)로 `any_robot_cube_in_step |= c["robot_cube"]`, `any_robot_obstacle_in_step |= c["robot_obstacle"]`, `any_robot_floor_in_step |= c["robot_floor"]`, `any_monitor_hit_in_step |= c["monitor_hit"]` 누적.
     - **밀기/끌기 우회 차단 리셋 (매 서브스텝 `k = 1..50`)**: `self._has_lifted == True` AND `c["cube_floor"]`인 서브스텝에 한해 `mon.cube_bottom_above_surface(data) <= 0.002` AND `not bottom_xy_inside(data)`를 검사하고, 충족 시 즉시 `self._has_lifted = False`, `self._lift_streak = 0`, `self._lift_reset_count += 1`로 리셋 (여기서 `bottom_xy_inside(data)`는 `mon.target_margin_mm(data) >= 0.0`, 즉 밑면 4꼭짓점 전체가 `50 × 50 mm` 목표 정사각형 내부).
     - **모니터 여유 검사 (`k ∈ {25, 50}`)**: 스텝당 2회(50 ms 간격, 합계 ~0.25 ms) `mon.min_monitor_clearance_mm(data)`를 측정해 스텝 최솟값 `step_min_mon_clr_mm`와 에피소드 최솟값 `min_monitor_clear_mm` 갱신.
   - **유효 인양 (`_has_lifted`, 스텝 종료 시점 `k = 50`)**: 스텝 종료 접촉 `c_end["fixed"] and c_end["moving"]` AND `mon.cube_bottom_above_surface(data) >= 0.025`이면 `self._lift_streak += 1`, 아니면 `0`. `self._lift_streak >= 2` (연속 2스텝 = 0.20 s) 도달 시 `self._has_lifted = True` (서브스텝 접촉 채터링 오탐 방지).
   - **밑면 전체 안착 (`resting_inside`, `k = 50`)**: `mon.target_margin_mm(data) >= 0.0` AND `mon.resting_on_floor(data)` (`max(bottom_z) - SURFACE_Z <= 0.002 m` AND `c_end["cube_floor"]` AND `cube_speed < 0.02 m/s`).
   - **완전 해제 (`fully_released`, `k = 50`)**: `(not any_robot_cube_in_step)` (해당 스텝 50개 전 서브스텝 비접촉) AND `data.qpos[qadr_grip] >= 0.25` (턱 끝 간격 ≥ 39.1 mm > 큐브 대각선 35.4 mm) AND `||data.site_xpos[sid_tcp] - data.xpos[cube_bid]||_2 >= 0.035`.
   - **비가림 이격 (`retreated`, `k = 50`)**: `d_xy(data.site_xpos[sid_tcp][:2], data.xpos[cube_bid][:2]) >= 0.090` (Probe 0-C 탑뷰 비가림 조건). 실물 컨트롤러가 비전으로 안착을 확인하려면 이 조건이 필요하므로 시뮬 판정에도 포함해 **시뮬 성공 = 실물 종료 판정**으로 일치시킴.
   - **2.00초 연속 유지**: `_has_lifted and resting_inside and fully_released and retreated`가 충족되면 `hold_steps += 1`, 아니면 `0`. **`hold_steps >= 21`** (`(21 - 1) × 0.10 s = 2.00 s`) AND `self.data.time <= 30.0 + 1e-9`일 때 `is_success = True` (학습 종료·모델 선정·Gate 기준).
   - **규정 판정 병기 (`is_success_rule`)**: `retreated`를 제외한 `_has_lifted and resting_inside and fully_released` 연속 21스텝 기준(`hold_steps_rule >= 21`, `TERM_PROJECT.pdf` 원문 기준)도 `info`에 함께 기록. `is_success ⇒ is_success_rule`이므로 보고서·Gate 5에서는 두 값을 모두 제시.
4. **시드 완전 분리**:
   - 데모 수집: `seed >= 50000`
   - 온라인 학습: `seed >= 20000` (Stage 1: `20000+`, Stage 2: `120000+`, Stage 3: `220000+`)
   - 개발 검증·모델 선정: `DEV_SEEDS = 100..129` (30회 × Clean / Standard-Stress / Hard-Stress), Gate 3은 `DEV_SEEDS` 부분집합 9개
   - 공식 최종 평가: **`Seed 0..9` (10회, Clean DR OFF)** — 최종 선정 완료 후 단 1회만 개봉 (`assert all(s >= 100 for s in seeds)`로 개발 스크립트에서 원천 차단).

---

## 3. MDP 설계: `PureRLPickPlace10HzEnv`

### 3.1 제어 주기: 왜 20 Hz가 아닌 **10 Hz (`dt = 0.10 s`)**인가?
- **신용 할당(Credit Assignment) 2배 단축**: 성공까지 약 `55~85 steps` (`5.5~8.5 s`), 최대 `300 steps` (`30.0 s`)로 오프폴리시 SAC의 TD 역전파 분산이 크게 감소.
- **실물 STS3215 호환성**: `arm_driver` (ROS 발행 `50 Hz`, 0.10 s당 5틱) 하위 루프에서 0.10 s 목표를 선형 보간(시뮬 50 substeps / 실물 5 ticks)하면 20 Hz bang-bang 진동 없이 부드러운 움직임 구현 가능.

### 3.2 Action 공간: 6D 연속 Δ-Pose + 그리퍼 (`Box(-1, 1, shape=(6,))`)

정책은 매 0.10 s마다 현재 명령 상태 `(tcp_cmd, pitch_cmd, q4_cmd, grip_cmd)`에 대한 **증분(Delta)**만 출력합니다.

| 인덱스 | 의미 | 스텝당 최대 변화량 (`ACTION_SCALE`, `dt = 0.10 s`) | 물리 안전 클램프 (하드코딩 과제 규칙 없음) |
|---|---|---|---|
| `a[0]` | `Δx` | `±0.015 m` (`±150 mm/s`) | `x ∈ [0.15, 0.44] m` |
| `a[1]` | `Δy` | `±0.015 m` (`±150 mm/s`) | `y ∈ [-0.14, 0.14] m` |
| `a[2]` | `Δz` | `±0.015 m` (`±150 mm/s`) | `z ∈ [SURFACE_Z + 0.009, SURFACE_Z + 0.20] m` |
| `a[3]` | `Δpitch` | `±8.0°` (`±0.139626 rad`, `±1.40 rad/s`) | `pitch ∈ [30°, 82°]` (`[0.5236, 1.4312] rad`) |
| `a[4]` | `Δq4` (`Δwrist_roll` 직접 증분) | `±11.5°` (`±0.200 rad`, `±2.00 rad/s`, `arm_driver` 상한 일치) | `q4 ∈ [-1.80, +1.80] rad` (스폰 전 영역 필요 최대 `|q4| = 1.073 rad` 실측 — 여유 충분하며 `±180°` 턱 뒤집힘 바닥충돌 및 데드존 원천 차단) |
| `a[5]` | `Δgrip` (그리퍼 목표 각도 증분) | `±0.20 rad` (`±2.00 rad/s`, `arm_driver` 상한 일치) | `grip ∈ [0.00, 0.65] rad` |

> *`z_min = SURFACE_Z + 0.009 m` 설정 근거*: 기존 `+8.0 mm` 대비 `+1.0 mm` 상향해 Hard-Stress `±1.0°` 영점 오차 하향 누적(`~4.3 mm`) 시 바닥 접촉 위험을 낮추면서, 데모 스위트스팟(`+11.0 mm`) 아래로 `2.0 mm` 탐색 여유를 유지함.

- **IK 변환 (`pure_rl/shield.py`의 `solve_nearest`)**: `SO101AnalyticalIK`([phase1/kinematics_6d.py](file:///home/yangys/emb_wt/pure-rl-10hz/phase1/kinematics_6d.py))의 기하 상수·폐형식 해를 재사용하되, 기존 `solve()`는 elbow 분기 `+1`만 먼저 시도해 분기 점프가 발생할 수 있으므로 `pure_rl/shield.py`에 **`solve_nearest(tcp, pitch_rad, q4, q_ref)`**를 구현해 두 분기(`sgn ∈ {+1, -1}`)를 모두 계산하고 `||q_cand - q_ref[:5]||_2`가 최소인 가능 해를 선택 (`phase1/` 무수정, FK 오차 `~5.8 × 10⁻¹³ mm`).
- **pitch–도달거리 결합 (실측)**: `z = SURFACE_Z + 10 mm, y = 0`에서 pitch에 따른 IK 가능 `x` 상한은 `50° → 0.41 m`, `60° → 0.39 m`, `70° → 0.36 m`, `75° → 0.34 m`, `82° → 0.33 m`이며 행동 박스 전체의 37.5%가 IK 불가. 목표 `x = 0.39` 도달에는 pitch ≲ 58°가 필요하므로, 아래처럼 **pitch 우선 투영**으로 처리.
- **안전 방패 (`pure_rl/shield.py` — 작업 로직 0%, 장비 보호 전용, 시뮬·실물 공용 1~6단계)**:
  1. **범위 클램프**: `(tcp_next, pitch_next, q4_next, grip_next)`를 위 표의 박스 범위로 클램프.
  2. **목표 리드 제한**: `tcp_meas = FK_gripperframe(q_meas)` (특권 `data.site_xpos` 절대 금지 — 영점 오차 DR 및 실물 컨트롤러와 1:1 일치). `||tcp_next - tcp_meas||_2 > 0.030 m`이면 `tcp_next ← tcp_meas + 0.030 · (tcp_next - tcp_meas) / ||tcp_next - tcp_meas||_2`로 반경 30 mm 구면에 투영.
  3. **IK 가능성 투영 (pitch 우선, `None` 불가 보장)**:
     - 먼저 `solve_nearest(tcp_next, pitch_next, q4_next, q_cmd)` 시도.
     - 실패 시 `ik_projected = True`로 표시하고, `tcp_next`는 유지한 채 `[30°, 82°]` 내 `pitch_next`에서 `±2°` 간격(`-2°, +2°, -4°, +4°, ...`, 동일 거리 시 도달거리가 큰 **작은 pitch 우선**)으로 탐색해 첫 가능 해 채택.
     - 어떤 pitch로도 불가하면 병진 성분 `Δtcp = tcp_next - tcp_cmd`만 `α ∈ {0.5, 0.25, 0.0}` 순으로 축소하며 각 `α`마다 `pitch_next` → `±2°` pitch 탐색을 수행. `α = 0.0`에서도 불가하면 `q_ik = q_cmd[:5]` 유지(항상 가능). 최종 `q_cand = [q_ik, grip_next]`.
  4. **관절 속도 제한 (방향 보존 균일 스케일)**:
     - 명목 `arm_driver` 프로파일 `MAX_VEL_NOMINAL = [1.0, 1.0, 1.0, 1.5, 2.0, 2.0] rad/s` (1.0×) 적용.
     - `Δq = q_cand - q_cmd`, `s_vel = min(1.0, min_i(MAX_VEL_NOMINAL[i] * 0.10 / max(|Δq_i|, 1e-12)))`, `q_vel = q_cmd + s_vel * Δq`.
     - *(실측 참고)* 단일 축 `Δx = ±15 mm` 또는 `Δpitch = ±8°`는 코너 자세에서 `j2` 속도가 명목 한계의 `1.2×~5.2×`에 도달하나, 운반 복합 동작(`+x` & `-pitch`)은 서로 상쇄되어 `~1.0×`로 통과함. 따라서 `s_vel < 1.0`은 장비 보호용 정상 클램프로 보고 §3.4에서 이진 절벽 페널티 대신 연속 페널티 `-0.03 * (1 - s_vel)`을 적용함.
  5. **모니터 여유 검사**: 스크래치 `MjData`에 `q_vel`을 넣고 `mj_kinematics` 후 `min_monitor_clearance_mm() < 18.0 mm`이면 `monitor_clamped = True`로 표시하고 `m ∈ {0.5, 0.25, 0.0}` 순으로 `q_next = q_cmd + m * (q_vel - q_cmd)`를 축소해 `>= 18.0 mm`가 되는 첫 `q_next`를 채택 (`m = 0.0`이면 정지 안전 정지; 호출당 ~0.124 ms 실측).
  6. **명령 적분기 재동기화 (필수)**: 최종 `q_cmd ← q_next`로 갱신한 뒤 적분기 상태를 **반드시 `q_cmd`의 FK로 덮어씀**:
     - `tcp_cmd ← FK_gripperframe(q_cmd)`
     - `pitch_cmd ← q_cmd[1] + q_cmd[2] + q_cmd[3]` (rad, `SO101AnalyticalIK` 실측 일치 오차 `< 10⁻¹⁵ rad`)
     - `q4_cmd ← q_cmd[4]`, `grip_cmd ← q_cmd[5]`
  - **방패 개입 플래그 분리**: `shield_hard = bool(ik_projected or monitor_clamped)` (3·5단계 개입), `shield_vel_scale = float(s_vel)` (4단계 속도 스케일).
- **서브스텝 보간 & 제어 파이프라인 순서 (시뮬 ↔ 실물 `arm_driver` 정합)**:
  - 1 스텝(50 substeps = `0.10 s`, `k = 1..50`) 동안 **선형 보간** `q_interp(k) = q_cmd_prev + (k / 50) * (q_cmd_next - q_cmd_prev)` 생성 (**스텝 단위 min-jerk 보간 금지** — 0.10 s마다 정지·재출발하는 10 Hz 진동 유발).
  - 매 2 ms 서브스텝 적용 순서:
    ```text
    q_interp(k) → 지연 큐 (delay_steps = round(latency_ms / 2 ms))
                → vel_scale 서브스텝 레이트 리미터 (max_step = vel_scale * MAX_VEL_NOMINAL * 0.002)
                → (+ joint_zero_bias, 관절 범위 클립)
                → data.ctrl → mj_step()
    ```
  - *(실물 정합)* `reset()` 시 `_driver_cmd = q_ready.copy()`, `_cmd_queue = deque([q_ready.copy()] * max(1, _delay_steps))`. 실물 `arm_driver` 역시 통신 지연 → 드라이버 틱당 속도 리미터 → 서보 영점 오차 순으로 동작하며, 순수 지연과 시불변 레이트 리미터는 가환이므로 `MuJoCoLoopbackBackend`와 물리적으로 일치함.
- **ZeroAction 불변식**: `a = [0, 0, 0, 0, 0, 0]` 입력 시 `q_cmd_next == q_cmd_prev` (변화 `< 1e-9`를 단위 테스트로 강제, `joint_zero_bias` 유무와 무관하게 시작 `ready` 자세에 완전 정지 → **성공률 0.0%**).

---

### 3.3 비대칭 관측 공간 (Asymmetric Actor-Critic + 3-Step 히스토리)

공통 선형 정규화 함수:
$$\text{lin\_norm}(x, lo, hi) = \text{clip}\!\left(2 \cdot \frac{x - lo}{\max(hi - lo, 10^{-9})} - 1,\ -1,\ 1\right)$$
작업공간 바운딩 박스 (`phase1/skill_env.py`·`real_deploy/policy_controller.py`와 동일):
- `WS_LO = [0.15, -0.15, SURFACE_Z]`
- `WS_HI = [0.45, +0.15, SURFACE_Z + 0.22]`

#### ① Actor 관측 (`66D`, `float32`, `[-1, 1]`, 100% 실물 센서 전용 — 특권 정보 0개)

**현재 프레임 (`40D`, 인덱스 `0..39`)**:

| 인덱스 | 그룹 | 차원 | 정확한 정규화·클리핑 식 | 실물 출처 |
|---|---|---:|---|---|
| `0:6` | `q_meas` | 6 | `lin_norm(q_meas, ik.ranges[:, 0], ik.ranges[:, 1])`<br>(`ranges`: `j0 ±1.9199, j1 ±1.7453, j2 ±1.6900, j3 ±1.6581, j4 [-2.7438, +2.8412], j5 [-0.1745, +1.7453] rad`) | STS3215 엔코더 |
| `6:12` | `dq_meas` | 6 | `clip(((q_meas_t - q_meas_{t-1}) / 0.10) / MAX_VEL_NOMINAL, -1, 1)`<br>(`MAX_VEL_NOMINAL = [1.0, 1.0, 1.0, 1.5, 2.0, 2.0] rad/s`; `t = 0`일 때 `0`) | 엔코더 차분 |
| `12:15` | `tcp_xyz` | 3 | `tcp_meas = FK_gripperframe(q_meas)` → `lin_norm(tcp_meas, WS_LO, WS_HI)` | FK(`q_meas`) |
| `15:18` | `ee_orient` | 3 | `pitch_meas = q_meas[1]+q_meas[2]+q_meas[3]` → `lin_norm(pitch_meas, rad(30°), rad(82°))`,<br>`c = closing_axis_world(q_meas[0], pitch_meas, q_meas[4])`, `ψ_ee = atan2(c[1], c[0])` → `[cos(ψ_ee), sin(ψ_ee)]` | FK(`q_meas`) |
| `18:21` | `cmd_track_err` | 3 | `clip((tcp_cmd - tcp_meas) / 0.030, -1, 1)` (방패 2단계 30 mm 리드 한계와 동일 분모) | 내부 명령 - FK |
| `21:22` | `grip_cmd` | 1 | `lin_norm(q_cmd[5], 0.00, 0.65)` | 내부 명령 |
| `22:24` | `latched_cube_xy` | 2 | `lin_norm(latched_xy, WS_LO[:2], WS_HI[:2])` (`x∈[0.15,0.45], y∈[-0.15,0.15]`) | `/top_cam` + 호모그래피 |
| `24:26` | `latched_cube_yaw4` | 2 | `[cos(4 · latched_yaw), sin(4 · latched_yaw)]` (90° 정사각 대칭) | `minAreaRect` |
| `26:28` | `rel_cube_tcp_xy` | 2 | `clip((latched_xy - tcp_meas[:2]) / 0.20, -1, 1)` | 계산값 |
| `28:30` | `rel_tgt_cube_xy` | 2 | `clip((TARGET_XY - latched_xy) / 0.20, -1, 1)` | 계산값 |
| `30:32` | `rel_tgt_tcp_xy` | 2 | `clip((TARGET_XY - tcp_meas[:2]) / 0.20, -1, 1)` | 계산값 |
| `32:33` | `latch_flag` | 1 | `+1.0` (래칭 중) / `-1.0` (실시간 갱신 중) | 비전 상태 |
| `33:39` | `prev_action` | 6 | `clip(a_{t-1}, -1, 1)` (`t = 0`일 때 `zeros(6)`) | 내부 상태 |
| `39:40` | `elapsed_time` | 1 | `clip(2.0 * (elapsed_time_s / 30.0) - 1.0, -1, 1)` | 타이머 |
| **소계** | | **40** | | |

**단기 히스토리 (`26D`, 인덱스 `40..65`) 및 `reset()` 직후(`t = 0, 1`) 패딩 규칙**:
- 각 과거 시점 스냅샷 `snap(k)` (`13D`, 이미 `[-1, 1]` 정규화된 값 저장):
  `snap(k) = [q_meas_norm(k) (6D), grip_cmd_norm(k) (1D), a_{k-1} (6D)]` (단 `a_{-1} = zeros(6)`).
- Actor 입력 배치: `obs[40:53] = snap(t-1)`, `obs[53:66] = snap(t-2)` → **총 `40 + 26 = 66D`**.
- **초기화·패딩 규칙 (시뮬·실물 1:1 동일)**:
  - `reset()` (`t = 0`): `snap(0)`을 계산한 뒤 길이 2 버퍼를 **`[snap(0), snap(0)]`으로 복제 패딩**(replicate padding)하여 `obs_0` 생성 (0-패딩 금지 — `q = 0`이 `ready` 자세와 크게 달라 `t = 0, 1`에 가짜 속도 점프 유발).
  - 매 `step(a_t)` 진입 시 현재 프레임의 `snap(t)`를 버퍼 맨 앞에 push (`history = [snap(t), history[0]]`)하고 물리 스텝 수행 후 `obs_{t+1}` 생성:
    - `t = 0`: `[curr(0), snap(0), snap(0)]`
    - `t = 1`: `[curr(1), snap(0), snap(0)]` (단 `curr(1)`의 `prev_action = a_0`)
    - `t = 2`: `[curr(2), snap(1), snap(0)]` (`snap(1)`의 `prev_action = a_0`, `curr(2)`의 `prev_action = a_1`)
    - `t ≥ 2`: 완전한 3-step 윈도우 `(t, t-1, t-2)` 유지.

#### ② 비전 래칭·언래칭 정확 규칙 (시뮬 ↔ 실물 `real_deploy/hybrid_vision.py` 무수정 연동)

- **래칭/언래칭 조건**:
  - **시뮬 (`PureRLPickPlace10HzEnv`)**:
    - `reset()` 직후: `force = True`로 1회 강제 갱신 (`latched_xy = gt_xy + xy_bias + jitter`, `latched_yaw = gt_yaw + yaw_bias`, `is_latched = False`).
    - 매 10 Hz 스텝 종료 시: `tcp_meas = FK_gripperframe(q_meas)` (3D), 기준점 **`gt_xy = data.xpos[cube_bid][:2]`**, `d_xy = ||tcp_meas[:2] - gt_xy||_2`.
    - `can_update = (d_xy >= 0.090) OR (tcp_meas[0] <= 0.235 and tcp_meas[2] >= 0.120)`.
    - `can_update == True`이면 노이즈·바이어스를 더해 `latched_xy, latched_yaw` 갱신 및 `is_latched = False`; 아니면 직전 래칭값 유지 및 `is_latched = True`.
  - **실물 & Gate 4 EGL 루프백 (`pure_rl/real_controller.py`, `real_deploy/hybrid_vision.py` 무수정)**:
    - *(16:9→4:3 면적 실측 보정)* `MuJoCoStretchedTopCam` (1280×720 → 640×480 리사이즈 + `MORPH_OPEN` + `cv2.contourArea`) 실측 결과, 완전 비차폐 `ready` 자세(`Seed 100~129`)에서도 큐브 면적이 **`166.0~213.0 px` (중앙값 `184.8 px`)**로 나타나 고정 `200 px` 기준 시 **24/30 (80%)이 비차폐 상태에서 언래칭 실패**함을 확인함.
    - 따라서 `ready` 초기 5프레임 중앙값 관측(`init_det`, `force=True`) 직후 **적응형 면적 임계치**를 1회 교정:
      $$\text{effective\_min\_area\_px} = \text{clip}(0.70 \times \text{init\_det.contour\_area\_px},\ 110.0,\ 200.0)$$
      (네이티브 4:3 `286 px → 200 px`, 16:9→4:3 `185 px → 129.5 px`, 실물 카메라 높이 변화에도 Probe 0-C "비차폐 면적의 70%" 원칙을 자동 유지)하고 인스턴스 속성 `vision.latch.min_area_px = effective_min_area_px`에 설정.
    - 매 10 Hz 스텝: `det = vision.detect(frame, ...)`, 기준점은 **`det_xy = [det.x_m, det.y_m]`** (`det.detected == False` 시 직전 `latched_xy`), `d_xy = ||tcp_meas[:2] - ref_xy||_2`.
    - `in_ready_unlatch = (tcp_meas[0] <= 0.235) and (tcp_meas[2] >= 0.120)`
    - `area_ok = det.detected and (det.contour_area_px >= effective_min_area_px)`
    - 기존 `VisionLatchState.update()`를 건드리지 않고 **`vision.update_latch(det, tcp_meas[:2], force=(in_ready_unlatch and area_ok))`** 호출:
      - `det.detected == False` 또는 `area < effective_min_area_px`이면 `can_update == False` → 직전 `latched_xy, latched_yaw` 유지 & `is_latched = True`.
      - `area_ok == True`이고 (`d_xy >= 0.090` OR `in_ready_unlatch`)이면 갱신 & `is_latched = False`.
- **부분 관측 앨리어싱 검증 (`66D` 전 구간 트레이스)**:
  - 접근(`grip_cmd≈0.50`, `rel_tgt_cube_xy` 큼) → 파지(`grip_cmd: 0.50→0.05`) → 인양/운반(`grip_cmd≈0.05`, `latch_flag=+1`, `rel_tgt_tcp_xy→0`) → 소프트-드롭/개방(`rel_tgt_tcp_xy≈0`, `grip_cmd: 0.05→0.30+`) → 비가림 후퇴/2초 유지(`latch_flag=-1`, **`rel_tgt_cube_xy≈(0,0)`**) → 빈 그립 복구(`latch_flag=-1`, **`rel_tgt_cube_xy` 큼**): 모든 상태가 상호 구분됨.
  - 특히 스폰 원거리 `X ∈ (0.30, 0.33]`는 목표 `(0.39, 0.00)`까지 거리가 `60~90 mm < 90 mm`이므로 목표 위에서는 언래칭되지 않지만, 해제 후 `ready` 영역(`tcp_x ≤ 0.235, tcp_z ≥ 0.12`)으로 후퇴하면 `in_ready_unlatch`가 **스폰 전 영역(100%)에서 언래칭을 보장**해 빈 그립 시 큐브 잔류를 즉시 관측 가능함.
- **`grip_err` 제외 & 실물 강체 파지 `q_meas[5]` 편차(`~+0.08 rad`) 대응**:
  - 원본 XML(`kp = 998.22`) 시뮬에서는 큐브 파지(`cmd=0.05`) 시 `q_meas[5] - q_cmd[5] = +0.00069 rad`인 반면 실물 강체 큐브는 `+0.08 rad`(100배)이므로 `grip_err`는 Actor에서 제외 (`q_meas[5]` 정규화 편차는 `+0.08 / 1.92 × 2 = +0.083`).
  - 이에 더해 **Stage 3 학습 시 `both_jaws` 접촉 구간에서 50% 확률로 실물 강체 정지 관측 증강**(`q_obs[5] = max(q_meas[5], q_rigid_stop)`, `q_rigid_stop ~ U(0.05, 0.15) rad`, Clean 평가에서는 OFF)을 적용하고, **Gate 4 보조 체크**로 `q_rigid_stop = 0.13 rad`(`+0.08 rad` 강체 정지) 주입 시 성능 저하를 사전 검증함 (`models/` 무수정, `FK(q_meas)`에는 `q[5]` 미사용).

#### ③ Critic 특권 관측 (`66D + 25D = 91D`, `float32`, `[-1, 1]`, 학습 전용 — 추론 시 완전 격리)

`obs["critic"] = concat([obs["actor"] (66D), privileged (25D)])` (`shape = (91,)`):

| 인덱스 | 특권 그룹 | 차원 | 정확한 정규화·클리핑 식 |
|---|---|---:|---|
| `66:69` | `gt_cube_xyz` | 3 | `lin_norm(data.xpos[cube_bid], WS_LO, WS_HI)` |
| `69:72` | `gt_cube_vel` | 3 | `clip(data.qvel[cube_dadr:cube_dadr+3] / 0.50, -1, 1)` (`0.50 m/s` 기준) |
| `72:73` | `gt_cube_bottom_above` | 1 | `lin_norm(mon.cube_bottom_above_surface(data), 0.0, 0.10)` |
| `73:74` | `gt_margin_norm` | 1 | `clip(mon.target_margin_mm(data) / 25.0, -1, 1)` (`0.0` = 목표 경계) |
| `74:76` | `gt_cube_yaw4` | 2 | `[cos(4 · gt_cube_yaw), sin(4 · gt_cube_yaw)]` |
| `76:80` | `contacts_4` | 4 | `2.0 * float(flag) - 1.0` (`-1/+1`): `[fixed_jaw(k=50), moving_jaw(k=50), cube_floor(k=50), any_robot_obstacle_in_step]` |
| `80:82` | `judge_state` | 2 | `[1.0 if has_lifted else -1.0, lin_norm(hold_steps, 0.0, 21.0)]` |
| `82:86` | `dr_params` | 4 | `[clip((friction_scale-1.0)/0.40, -1, 1), clip((mass_scale-1.0)/0.20, -1, 1), lin_norm(latency_ms, 0.0, 100.0), lin_norm(vel_scale, 0.70, 1.00)]` |
| `86:91` | `joint_zero_bias` | 5 | `clip(degrees(joint_zero_bias[:5]) / 1.0, -1, 1)` (`±1.0°` 기준) |
| **소계** | **특권 합계** | **25** | **총 Critic 입력 = `66 + 25 = 91D`** |

> **정책 클래스 일반화 (`pure_rl/policy.py`, `phase2/` 무수정)**: 기존 `phase2/final_policy.py`에는 `24`/`33` 차원과 `critic_lns == 4`가 하드코딩되어 있으므로 `pure_rl/policy.py`에 일반화 버전을 둡니다.
> - `ActorOnlyExtractor` / `CriticFullExtractor` / `AsymmetricLayerNormSACPolicy`: 차원을 `observation_space["actor"/"critic"].shape`에서 동적 판독.
> - `verify_actor_isolation(model, n_checks=64)`: 입력 차원을 `model.observation_space`에서 읽고, LayerNorm 개수를 `actor == 2`, `critic == critic_target == 2 × n_critics`로 검증.
> - `predict_actor_only(model, obs)` / `load_policy_cpu(model_path, actor_dim=66, critic_dim=91)`: actor 차원을 `model.policy.actor.features_extractor.features_dim`에서 읽고 `custom_objects`에 `pure_rl.policy.AsymmetricLayerNormSACPolicy`를 등록.
> - 단위 테스트: `n_critics ∈ {2, 5}` 및 `(66, 91)` 차원에서 `max_critic_sensitivity == 0.0`, `max_actor_only_mismatch < 1e-6`을 강제.

---

### 3.4 보상 함수 설계 (`pure_rl/reward.py`, `REWARD_VERSION = "v1.0"`)

보상 파밍(lift-farming, hold-reset 반복, 근처 맴돌기)과 행동 떨림(jitter)을 동시에 차단하기 위해 **단조 잠재함수 차분(Potential-Based Shaping) + 1회 마일스톤 + CAPS 평활화**를 결합합니다.

#### ① 연속 단조 진행도 점수 $\Phi(s) \in [0, 6]$ (결정적 `if/elif` 평가 우선순위)

**반드시 위에서 아래 순서(Stage 5 → 4 → 3 → 2 → 1 → 0)로 상호배타적 `if/elif` 평가**합니다.

| 우선순위 | 구간 | 결정적 조건 (`if/elif`) | 잠재함수 $\Phi(s)$ | 상한 |
|---:|---|---|---|---:|
| 1 | **Stage 5** `[5, 6]` | `if has_lifted and resting_inside and fully_released` | $5.0 + 0.40 \cdot \text{clip}(d_{xy,\text{eef,cube}} / 0.090, 0, 1) + 0.60 \cdot \text{clip}(\text{hold\_steps} / 21.0, 0, 1)$ | `6.00` |
| 2 | **Stage 4** `[4, 5)` | `elif has_lifted and resting_inside` | $4.0 + 0.55 \cdot \text{clip}((q_{\text{grip}} - 0.05)/0.20, 0, 1) + 0.35 \cdot \mathbb{I}[q_{\text{grip}} \ge 0.20] \cdot \text{clip}((\|\text{TCP}-\text{cube}\|_3 - 0.015)/0.020, 0, 1)$ | `4.90` |
| 3 | **Stage 3** `[3, 4)` | `elif has_lifted and bottom_xy_inside` | $3.0 + 0.70 \exp(-30 \max(0, h_{\text{bottom}} - 0.010)) + 0.20 \cdot \text{clip}(\text{margin\_mm} / 12.5, 0, 1)$ | `3.90` |
| 4 | **Stage 2** `[2, 3)` | `elif has_lifted` | $2.0 + 0.65 \exp(-10\, d_{xy,\text{cube,tgt}}) + 0.25 \cdot \frac{1+\cos(4\psi_{\text{cube}})}{2}$ | `2.90` |
| 5 | **Stage 1** `[1, 2)` | `elif both_jaws` (`c_end["fixed"] and c_end["moving"]`) | $1.0 + 0.90 \cdot \text{clip}(h_{\text{bottom}} / 0.030, 0, 1)$ | `1.90` |
| 6 | **Stage 0** `[0, 1)` | `else` (미파지 접근) | $0.55 \exp(-8\, d_{3,\text{eef,cube}}) + 0.25 \cdot \frac{1+\cos(4(\psi_{\text{ee}} - \psi_{\text{cube}}))}{2} + 0.15 \cdot \mathbb{I}[q_{\text{grip}} > 0.35 \text{ or } d_{3,\text{eef,cube}} < 0.030]$ | `0.95` |

- **기호 정의**: $q_{\text{grip}} = \text{data.qpos[qadr\_grip]}$ (실제 그리퍼 각도), $d_{3,\text{eef,cube}} = \|\text{TCP}_{\text{gt}} - \text{cube}_{\text{gt}}\|_2$ (3D), $d_{xy,\text{eef,cube}} = \|\text{TCP}_{\text{gt},xy} - \text{cube}_{\text{gt},xy}\|_2$ (2D), $d_{xy,\text{cube,tgt}} = \|\text{cube}_{\text{gt},xy} - \text{TARGET\_XY}\|_2$ (2D), $\psi_{\text{ee}} = \text{atan2}(c_y, c_x)$ (`closing_axis_world`), $\psi_{\text{cube}} = \text{mon.cube\_yaw(data)}$, $h_{\text{bottom}} = \text{mon.cube\_bottom\_above\_surface(data)}$.
- **핵심 물리 보정 4건**:
  1. **Stage 0 근접 닫기 허용 (`d_3 < 0.030 m`)**: `q_grip > 0.35` 보너스를 `30 mm` 바깥 접근 구간에만 적용해, 큐브 바로 위에서 닫기 직전 `-0.60` 그래디언트 역전을 차단.
  2. **Stage 3 소프트-드롭 대역 (`h_bottom ≤ 10 mm`)**: `pitch 75°→50°` 운반 시 `25°` 기울기로 인한 바닥 충돌을 피하고 저고도 소프트-드롭 대역에서 최대 잠재값 부여.
  3. **Stage 4 개방 → 이격 분리**: `q_grip ≥ 0.25`만 만족하고 `< 35 mm`에 머무는 데드존을 차단.
  4. **Stage 5 `d_xy / 0.090` 무데드존 후퇴**: `+Z` 수직 이격 후 `d_xy < 35 mm`로 Stage 5에 진입해도 `0 → 90 mm` 전 구간에서 연속 수평 후퇴 그래디언트가 작동 (`5.00 > 4.90`으로 Stage 4→5 단조성 유지).

#### ② 스텝 보상 총합 (`O(1)` 스케일 유지)
$$r_t = r_{\text{prog}} + r_{\text{milestone}} + r_{\text{quality}} + r_{\text{safety}} + r_{\text{smooth}} + r_{\text{term}}$$

- **잠재함수 차분**: $r_{\text{prog}} = 4.0 \cdot (\gamma \Phi(s_{t+1}) - \Phi(s_t))$, **`γ = 0.99`** (SAC `gamma`와 반드시 동일).
  - 정지 시 $r_{\text{prog}} = -4(1-\gamma)\Phi < 0$ (암묵적 시간 압박). Stage 5 20스텝 유지 동안 $r_{\text{prog}} + r_{\text{time}}$ 합계는 약 `-2.6`이나 종료 보상(`+15.0` + 품질 `+2.5`, 할인 후 `+14.3`)이 압도적으로 크므로 유지 이탈 유인 0%.
  - **종료·절단 처리**:
    - **성공 종료 (`terminated=True`, `is_success == True`)**: 실제 $\Phi(s_T) = 6.0$ 유지.
    - **실패 종료 (`terminated=True`, 큐브 작업영역 이탈)**: `cube_x ∉ [0.15, 0.45]` OR `cube_y ∉ [-0.15, 0.15]` OR `cube_z < SURFACE_Z - 0.01` 시 즉시 종료하며 $\Phi(s_T) := 0.0$으로 두어 누적 진행도 회수.
    - **시간 절단 (`max_steps = 300` 도달)**: `terminated=False`, `truncated=True`, 실제 $\Phi(s_T)$ 사용 (SB3 부트스트랩).
- **마일스톤 (에지 트리거, 파밍 차단)**:
  - `has_lifted` 최초 달성: **`+2.0` (에피소드당 정확히 1회 한정**, `not self._lift_milestone_paid`일 때만 지급 후 `True` 고정).
  - `has_lifted` 리셋 (`prev_has_lifted == True and has_lifted == False` 에지): **`-3.0`** (목표 밖 낙하/밀기 리셋 발생 시마다 1회 부과; 재인양 시에는 `+2.0` 재지급 없음).
  - Stage 5 스텝별 별도 유지 보너스 없음 (`hold_steps = 19` 리셋 파밍 원천 봉쇄).
- **안착 품질 (성공 스텝 `is_success == True`에만 정확히 1회 지급)**:
  - 4꼭짓점 경계 마진 보너스: `+0.20 * clip(margin_mm, 0.0, 12.5)` (범위 `[0.0, +2.5]`)
  - 정사각 정렬 보너스: `+0.80 * cos(4 * final_yaw)` (범위 `[-0.8, +0.8]`)
- **안전·물리 패널티**:
  - 바닥·모니터·장애물 충돌 (`any_robot_obstacle_in_step`): `-1.5` / 스텝
  - 모니터 여유 `< 25 mm` (`step_min_mon_clr_mm`): `-0.5 * (25.0 - clr) / 25.0`
  - 파지 전 큐브 밀림: **`not has_lifted` AND `not both_jaws`인 스텝에만** `-0.03 * max(0.0, ||cube_xy(t+1) - cube_xy(t)||_2 * 1000.0 - 0.5)` (0.5 mm 데드존 스텝 증분; 성공 직전 해제 상태에서는 `has_lifted == True`이므로 0).
  - 안전 방패 개입 (§3.2): **`-0.05 * float(shield_hard) - 0.03 * (1.0 - shield_vel_scale)`** (IK 투영·모니터 여유 개입은 `-0.05`, 속도 스케일링은 부드러운 연속 페널티로 절벽 제거).
  - 시간 페널티: `-0.015` / 스텝
- **CAPS 행동 평활화**:
  - 시간 평활화: `-0.06 * ||a_t - a_{t-1}||_2^2` (`t = 0`에서는 `a_{-1} = 0`)
  - 행동 크기 정규화: `-0.01 * ||a_t||_2^2`
- **종료 보상**:
  - 2초 유지 성공 (`is_success == True`): `+15.0`
  - 작업영역 이탈 실패: `-2.0` (+ $\Phi(s_T) := 0$ 회수)

---

## 4. 극한 성능 학습 엔진 설계

### 4.1 1순위 전략 (권장): **DemoMix-SAC (RLPD식 대칭 샘플링 + LayerNorm) + Q-Filtered BC → 온라인 Full-DR SAC**

> **핵심 원칙**: 데모는 **학습 중 리플레이 버퍼의 일부**로만 쓰이며, 추론·평가·실물에는 오직 학습된 SAC `.zip`만 사용합니다. Stage 3에서도 데모 비율을 `0.10 → 0.05`로 유지해 Clean 분포 망각(catastrophic forgetting)을 방지합니다.

#### ① 데모 수집기 (`pure_rl/collect_demos.py`)

- **해석적 웨이포인트 → 10 Hz 행동 변환 규격**:
  - 동일 `PureRLPickPlace10HzEnv.step(a_t)` 인터페이스만 통해 실행.
  - **9단계 정상 웨이포인트 시퀀스**:
    1. `pre_grasp`: `grasp_tcp - 0.055 * a_pick` (`z >= SURFACE_Z + 0.065`), `p = p_pick (75°)`, `q4 = q4_pick`, `g = 0.50`
    2. `grasp_descend`: `grasp_tcp` (`obs_xyz - 0.020 * c_axis`, **`z_min = SURFACE_Z + 0.0110 m`** — Clean/Hard-Stress `±1.0°` 양쪽 `30/30, 충돌 0%` 스위트스팟), `p = p_pick`, `q4 = q4_pick`, `g = 0.50`
    3. `grasp_close`: 동일 자세, `g = 0.05` (3스텝 = 0.30 s, `hold_ticks = 1`)
    4. `lift`: `grasp_tcp + [0, 0, 0.062]`, `p = p_pick`, `q4 = q4_pick`, `g = 0.05` (`hold_ticks = 1` → 2스텝 `has_lifted` 확정)
    5. `transport_high`: `[0.384, 0.0, SURFACE_Z + CUBE_HALF + 0.055] - 0.013 * c_place`, `p = 50.5°`, `q4 = q4_place`, `g = 0.05`
    6. `soft_drop_lower`: `[0.384, 0.0, SURFACE_Z + half_vert + 0.009] - 0.013 * c_place`, `p = 50.5°`, `q4 = q4_place`, `g = 0.05`
    7. `micro_open`: 동일 자세, `g = 0.30` (`hold_ticks = 1`)
    8. `retreat_clear`: `place_tcp - 0.060 * a_place + [0, 0, 0.030]`, `p = 50.5°`, `q4 = q4_place`, `g = 0.35` (`-a` 역방향 안전 이격)
    9. `retreat_ready_hold`: **`ready` 자세 `(0.230, 0.000, 0.140)`, `p = 55°`, `q4 = 0.0`, `g = 0.50`** 도달 후 `a = 0` 유지 (`is_success == True`까지; `tcp_x = 0.30` 통과 시점부터 이미 `d_xy ≥ 90 mm`이므로 2.00 s 카운트가 후퇴와 병렬 진행되어 추가 시간 0 s).
  - **스텝 행동 계산 & 전환 규칙**:
    - 오차 `e = [tcp_wp - tcp_cmd, pitch_wp - pitch_cmd, q4_wp - q4_cmd, grip_wp - grip_cmd]`
    - `a_raw = clip(e / ACTION_SCALE, -0.85, +0.85)` (`tanh` 포화 방지)
    - `shield` 사전 시뮬레이션으로 `shield_hard == False` AND `max_i(|Δq_i| / (MAX_VEL_NOMINAL[i] * 0.10)) <= 0.95`를 만족할 때까지 `a_t = β · a_raw`를 이진 탐색(`β ∈ (0, 1]`, 8회) → 모든 데모 전이에서 **`shield_hard == False, s_vel == 1.0`** 보장.
    - 웨이포인트 전환: `||tcp_wp - tcp_cmd||_2 <= tol_xyz` (`0.003 m`, 경유 WP 1·5·8은 `0.005 m`), `|Δpitch| <= 1.5°`, `|Δq4| <= 0.03 rad`, `|Δgrip| <= 0.02 rad` 충족 (+ `hold_ticks` 완료) 시 다음 WP로 이동.
- **데모 구성 (총 250 에피소드 ≈ `18,000~22,000` 전이, 수집 시간 ~2~3분)**:
  - **정상 성공 궤적 200개**: `seed = 50000..50199` (실패 시 다음 시드로 보충, `Seed 0~9`·`100~129` 절대 배제), 스폰 전 영역 균등 커버.
  - **비전 언래칭 자율 재파지 복구 궤적 50개** (`seed >= 60000`, `X ∈ [0.27, 0.30]` 25개 + **`X ∈ (0.30, 0.33]` 25개 균등 배분**):
    - **빈 그립 섭동 발동**: `is_latched == True` AND `tcp_meas[2] <= SURFACE_Z + 0.055` AND `not contacts["robot_cube"]` AND `q_meas[5] >= 0.30` (하강 중 비접촉) 시 큐브 XY를 `r ~ U(0.012, 0.018) m` 이동 (이동 후 `[0.255, 0.345] × [-0.080, 0.080]` 클램프 + `||new_xy - tcp_xy|| >= 0.025 m`로 턱 메쉬 겹침 원천 차단).
    - **인과 일관성(Zero-Peeking) & 전 스폰 영역 언래칭 보장 경로**: 데모 수집기도 `latch_flag == +1.0`인 동안은 실패를 알 수 없으므로 **정상 시퀀스(WP 3 → 4 → 5 → 6 → 7 → 8 → 9)를 그대로 진행**하다가 **`latch_flag == -1.0` AND `||TARGET_XY - latched_cube_xy|| >= 0.035 m`**이 관측되는 즉시 재파지(개방 `g = 0.50` → 갱신된 `latched_cube_xy, latched_cube_yaw`로 WP 1~9 재계산)로 분기합니다:
      - `X ∈ [0.27, 0.30]`: WP 5(운반) 도중 `d_xy ≥ 90 mm` 도달로 즉시 언래칭 → 조기 복구.
      - `X ∈ (0.30, 0.33]`: WP 5~8 동안 래칭 유지 후 **WP 9(`ready (0.230, 0.000, 0.140)`) 진입 시 `tcp_x ≤ 0.235 & tcp_z ≥ 0.12` 조건으로 100% 언래칭** → 즉시 재접근·재파지 → `14~19 s` 내 완료 (`<= 26.0 s`, `abnormal_collision == False`만 저장).
- **저장 스키마 (`data/pure_rl_demos_250.npz`)**:

| 키 | Shape | Dtype | 비고 |
|---|---|---|---|
| `obs_actor` / `next_obs_actor` | `(N, 66)` | `float32` | `[-1, 1]` 정규화 66D Actor 관측 |
| `obs_critic` / `next_obs_critic` | `(N, 91)` | `float32` | `[-1, 1]` 정규화 91D Critic 관측 (Clean DR 명목값 포함) |
| `actions` | `(N, 6)` | `float32` | `[-0.85, 0.85]` 실제 `env.step()` 입력 행동 |
| `rewards` | `(N,)` | `float32` | `pure_rl/reward.py` 실측 보상 |
| `dones` | `(N,)` | `float32` | `1.0` iff `terminated` (`truncated`는 `0.0`) |
| `timeouts` | `(N,)` | `float32` | `1.0` iff `truncated and not terminated` |
| `episode_ids` | `(N,)` | `int32` | `0..249` 에피소드 인덱스 |
| `is_recovery` | `(N,)` | `uint8` | `0` = 정상(200개), `1` = 복구(50개) |
| `meta_json` | `()` | `str` | `{"reward_version", "obs_version", "gamma", "dt", "z_min_offset_m", "n_normal", "n_recovery", "seed_range"}` |

  - `train_pure_rl.py` 시작 시 `meta_json`의 `reward_version == REWARD_VERSION`, `obs_version == OBS_VERSION`, `gamma == 0.99`를 `assert`로 강제 검증해 보상 수정 후 구버전 데모 혼입을 원천 차단.

#### ② 알고리즘: `DemoMixAsymLayerNormSAC` (`pure_rl/demomix_sac.py`)

- **명칭 정정 (RLPD와의 차이 명시)**: RLPD(Ball et al., ICML 2023)의 3요소 중 ① 50:50 대칭 샘플링 ② LayerNorm만 채택하고 ③ 대형 Critic 앙상블(10개) + UTD ~20은 GTX 1660 Ti 예산상 채택하지 않으므로, 코드·보고서에서 **"DemoMix-SAC (RLPD식 대칭 샘플링 + LayerNorm)"**으로 표기.
- **네트워크**: Actor `[256, 256]` + Post-Linear `LayerNorm` (`66D → 6D`), Critic `n_critics = 2` × `[256, 256]` + Post-Linear `LayerNorm` (`91D + 6D → Q`), `gamma = 0.99`, `tau = 0.005`, `target_entropy = -5.0`, `ent_coef = "auto_0.1"`, `learning_starts = 1,000`.
- **선택 비교실험 `RLPD-lite` (여유 시 / Gate 2 보강 시)**: `n_critics = 5`, REDQ식 무작위 2개 부분집합 min 타깃 Q, `UTD = 4`.
- **이중 버퍼 & `SAC.train()` 오버라이드 규격**:
  - `DemoReplayBuffer` (고정 `DictReplayBuffer`, 용량 `25,000`, `demo_buf.add(..., infos=[{"TimeLimit.truncated": bool(timeout)}])`로 적재) + **`OnlineReplayBuffer` (`100,000` 전이, 총 학습 200k 스텝의 50%)**.
  - 미니배치(`batch_size = 256`): `n_demo = int(round(256 * demo_ratio))`, `n_online = 256 - n_demo`로 분할 샘플해 dict 키별(`actor`, `critic`)로 `torch.cat` (Stage 3 종료 시점 온라인 버퍼 구성 = `Stage 3 80% + Stage 2 20%`, Stage 1 완전 퇴출).
  - `self._update_learning_rate(optimizers)` 매 `train()` 호출 유지.
  - **Q-Filtered BC 보조 손실 (Stage 1 한정, $\mathcal{B}_{\text{demo}}$ 슬라이스 `[:n_demo]`에만 적용)**:
    $$\mu_\pi(s) = \tanh(\text{actor.mu}(\text{latent\_pi}(s))) \in [-1, 1]^6$$
    $$\mathcal{L}_{\text{bc}} = \lambda_{\text{bc}} \cdot \overline{|Q|} \cdot \mathbb{E}_{(s, a_d) \sim \mathcal{B}_{\text{demo}}}\Big[\mathbb{I}\big(Q_{\min}(s, a_d) > Q_{\min}(s, \mu_\pi(s))\big) \cdot \tfrac{1}{6}\|\mu_\pi(s) - a_d\|_2^2\Big]$$
    $$\overline{|Q|} = \max\!\Big(1.0,\ \text{stopgrad}\big(\text{mean}_{\mathcal{B}} |Q_{\min}(s, \mu_\pi(s))|\big)\Big)$$
    (필터 비교용 $Q_{\min} = \min(Q_1, Q_2)$는 `torch.no_grad()` 하에서 계산; `λ_bc = 0.3`을 `0~10k` 유지 후 `10k → 40k` 선형 감쇠 `0.3 → 0.0`).
  - **CAPS 공간 평활화 손실 (전체 혼합 배치 $\mathcal{B}$에 적용)**:
    $$\mathcal{L}_{\text{caps}} = \lambda_s \cdot \overline{|Q|} \cdot \tfrac{1}{6}\|\mu_\pi(s) - \mu_\pi(\text{clip}(s + \epsilon, -1, 1))\|_2^2 \quad (\lambda_s = 0.05,\ \epsilon \sim \mathcal{N}(0, 0.01^2))$$
  - 최종 Actor 손실: $\mathcal{L}_{\text{actor}} = \mathcal{L}_{\text{SAC}} + \mathcal{L}_{\text{bc}} + \mathcal{L}_{\text{caps}}$.

#### ③ 3단계 커리큘럼 스케줄 및 스테이지 전환 규격 (`pure_rl/train_pure_rl.py`)

| 단계 | 글로벌 스텝 구간 (스텝 수) | DR 수준 | Demo 비율 $\rho$ | Q-Filtered BC $\lambda_{\text{bc}}$ | UTD (`n_envs=4`, `grad_steps`) | 학습률 / 엔트로피 |
|---|---:|---|---:|---:|---:|---|
| **Stage 1** | `0 → 40,000` (40k) | Clean (DR OFF) | `0.50` 고정 | `0.3` (`0~10k`) → `0.0` (`10k~40k`) | `2.0` (`8`) | `3e-4` / `auto_0.1` |
| **Stage 2** | `40,000 → 120,000` (80k) | Train DR (`±5 mm` bias, `1.0 mm` jitter, `±10°` yaw, `±30%` fric, `±15%` mass, `0~80 ms` delay, `vel_scale ∈ [0.7, 1.0]`) | `0.25 → 0.10` 선형 | `0.0` | `2.0` (`8`) | `1.5e-4` / 진입 시 `α←0.05` |
| **Stage 3** | `120,000 → 200,000` (80k) | Extended Stress DR (`±6 mm` bias, `1.5 mm` jitter, `±12°` yaw, `±35%` fric, `±15%` mass, `±0.75°` zero bias, `0~100 ms` delay, `vel_scale ∈ [0.7, 1.0]`, **빈 그립 섭동 15%**, **강체 `q_meas[5]` 증강 50%**) | `0.10 → 0.05` 선형 | `0.0` | `1.0` (`4`) | `1e-4` / 진입 시 `α←0.05` |

- **스테이지 전환 절차 (Stage 1→2, 2→3 공통)**:
  1. 이전 `SubprocVecEnv(4)`를 `.close()` 후 새 DR 설정의 `SubprocVecEnv(4)` 생성(`seed_offset`: S1 `20000+`, S2 `120000+`, S3 `220000+`).
  2. `model.set_env(new_env)`, `model.lr_schedule = ConstantSchedule(new_lr)`, `model._update_learning_rate([actor_opt, critic_opt, ent_opt])`, `model.gradient_steps = new_grad_steps`.
  3. 엔트로피 계수 소폭 리셋: `with th.no_grad(): model.log_ent_coef.fill_(math.log(0.05))` 및 **`model.ent_coef_optimizer.state.clear()`** (이전 스테이지 Adam 모멘텀 잔류 방지).
  4. `demo_ratio`·`lambda_bc` 콜백은 **글로벌 `model.num_timesteps` (`0..200,000`) 기준**으로 선형 보간 (`reset_num_timesteps=False`).
- **체크포인트 선정 (`BestDualEvalCallback`)**:
  - 매 **`10,000` 글로벌 스텝**마다 단일 공유 평가 환경으로 `DEV_SEEDS (100..129)` Clean(30) + Standard-Stress(30) = 60에피소드 평가 (`~35~55 s/회`, 20회 합계 `~12~18 min`).
  - **선정 스코어 튜플 (사전식 최대화 — 충돌 패널티 우선 반영, 정지 정책 함정 방지)**:
    ```python
    score = (
        round(c_succ + s_succ - 2.0 * (c_col + s_col), 4),          # 1순위: 성공률 합 - 2 × 충돌률 합
        round(-(c_col + s_col), 4),                                  # 2순위: 0% 충돌 우선
        round(
            0.5 * (c_margin + s_margin)
            - 0.1 * (c_yaw + s_yaw)
            - 2.0 * (c_rms_da + s_rms_da),
            3,
        ),                                                           # 3순위: 마진↑ · 정렬↑ · 떨림↓
    )
    ```
  - 갱신 시 `models_rl/pure_rl_10hz_best.zip` 저장 (리플레이 버퍼 미포함 가중치 전용). 학습 완료 후 `load_policy_cpu()` + `verify_actor_isolation(n_checks=64)` 자동 검증.
- **하드웨어 소요 시간 및 메모리 실측 추산 (GTX 1660 Ti 6 GB / WSL2 RAM 7.6 GiB)**:
  - GPU 그래디언트 스텝 `320,000`회 (`40k×2 + 80k×2 + 80k×1`): 순수 PyTorch `5.37 ms/step` 실측 → SB3 샘플링·오버헤드 포함 **`~38~48분`**.
  - 4-워커 MuJoCo 롤아웃 `200,000` 스텝 (`~5.8 ms/step` ÷ 4 + IPC): **`~6~9분`**.
  - 주기적 듀얼 평가 20회: **`~12~18분`** → **총 예상 소요 `~55~75분`** (보수 상한 80분).
  - 메모리 사용량: `OnlineReplayBuffer(100k)` `~130 MB` + `DemoReplayBuffer(25k)` `~32 MB` + `SubprocVecEnv(4)` `~640 MB` + PyTorch/메인 `~1.0 GB` ≈ **`~1.8~2.2 GiB RAM`** (가용 6.2 GiB 대비 안전), VRAM **`< 0.8 GiB`** (6 GiB 대비 안전). `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` 필수.
- **성능 미달 시 단계적 보강 전략 (현실적 리스크 대응)**:
  - 200k 스텝 후 Hard-Stress(`±1.0°`) 또는 Gate 3(`≥ 6/9`)이 기준에 소폭 미달할 경우: ① Stage 3를 `+60k~100k` 스텝 연장(영점 DR `±0.75° → ±1.0°` 상향 포함), ② 복구 데모를 `50 → 80`개로 확대, ③ `RLPD-lite` (`n_critics = 5`, REDQ 무작위 2개 타깃) 활성화 순으로 대응.

---

### 4.2 2순위 대안 (데모 0개 완전 Tabula Rasa 순수 RL — 여유 시 비교실험)

학습 중 데모조차 단 1개도 쓰지 않으려는 경우, 동일한 `PureRLPickPlace10HzEnv`와 `AsymmetricLayerNormSACPolicy`에 **Mixed-Stage Reset**만 활성화합니다. *(410호 현장 일정 우선 원칙상 1순위 DemoMix-SAC로 Gate 0~4 및 실물 검증을 먼저 완료한 뒤, 여유 시 보고서 비교실험 대조군으로 실행)*

- **학습 리셋 분포** (`eval`에서는 항상 100% 정상 `ready` 리셋):
  - 초기 `0~100k` 스텝: `ready 40%` / `pre-grasp 20%` / `grasped-lifted 20%` / `above-target 20%`
  - 중기 `100k~250k` 스텝: `ready` 비율을 `40% → 100%`로 선형 증가
  - 후기 `250k~500k` 스텝: `100% ready` + Full DR
- **예상 소요**: GTX 1660 Ti 기준 `400k~600k` 스텝(약 3~5시간).

---

## 5. 실물 ROS 2 배포 연동 (`pure_rl/real_controller.py`)

기존 `real_deploy/` 파이프라인(`HomographyCalibrator`, `HybridCubeVision`, `ROS2RobotBackend`, `MuJoCoStretchedTopCam`)을 **수정 없이 그대로 import**하되, 컨트롤러만 10 Hz 연속 RL 루프(`PureRLRealController`)로 구성합니다.

```text
[Ready Pose] → 다중 프레임(5프레임) 중앙값 비전 초기 관측 + 적응형 면적 임계치 교정 (0.70 × init_area, [110, 200] px)
     │
     ▼ (매 0.10 s = 10 Hz 데드라인 고정 루프, 최대 30.0 s)
  1. ROS 2 `/joint_states` (`arm_driver`, 비상 시 `/real/joint_states`) 수신 + 워치독 검사 (0.5 s)
  2. 비전 갱신 (`real_deploy/hybrid_vision.py` 무수정):
     - `tcp_meas = FK_gripperframe(q_meas)`
     - `in_ready = (tcp_meas[0] <= 0.235 and tcp_meas[2] >= 0.120)`
     - `area_ok = det.detected and (det.contour_area_px >= effective_min_area_px)`
     - `vision.update_latch(det, tcp_meas[:2], force=(in_ready and area_ok))`
  3. 66D Actor 관측 구성 (현재 40D + 최근 2스텝 히스토리 26D, §3.3과 1:1 동일)
  4. `predict_actor_only(policy, obs_66d)` → 6D 행동 `a_t ∈ [-1, 1]^6`
  5. 공용 안전 방패 `pure_rl/shield.py` (1~6단계: 범위 클램프 → `FK(q_meas)` 30 mm 리드 제한 → pitch 우선 IK 투영 → 방향 보존 속도 스케일 → 모니터 여유 ≥ 18 mm → FK 재동기화) → `q_next`
  6. 0.10 s 동안 `arm_driver` 발행 주기(50 Hz = 5틱, 0.02 s 간격)로 `q_cmd_prev → q_next` **선형 보간** 발행 (min-jerk 금지, 데드라인 기준 sleep으로 10.0 Hz 누적 드리프트 방지)
  7. 종료 판정 (시뮬 `is_success`와 1:1 정합 + 1프레임 비전 지터 허용):
     - 매 10 Hz 스텝 검증: `retreated (d_xy >= 0.090)` AND `q_meas[5] >= 0.25` AND `vision.check_cube_in_target()` (`margin_mm >= 0.0`, `area >= effective_min_area_px`) AND 프레임 간 큐브 중심 이동 `< 3.0 mm`
     - 충족 시 `hold_steps += 1, miss_streak = 0`.
     - **1프레임 비전 드롭/지터 허용 규칙**: `hold_steps >= 1`이고 로봇이 해제·후퇴 상태(`q_meas[5] >= 0.25` AND `d_xy(tcp, latched_xy) >= 0.090`)일 때 1프레임(`miss_streak == 1`) 미검출/노이즈는 `hold_steps`를 **증가시키지 않고 일시 정지**(허위 가산 금지); **2프레임 연속 실패(`miss_streak >= 2`)** 또는 로봇 재접근 시 즉시 `hold_steps = 0` 리셋.
     - `hold_steps >= 21` (검증된 2.00 s 유지) OR `elapsed_time_s >= 30.0 s` 시 종료.
```

- **실물 특이사항**:
  - **하드코딩된 빈 그립 재시도 `if` 문 0개**: 1차 파지에 실패해도 운반·후퇴 중 비전 언래칭(`latch_flag = -1` + 큐브 스폰 잔류 확인)을 보고 **RL 정책 스스로 개방·재접근·재파지** 수행.
  - **실물 드라이버: `arm_driver` 기본 확정**: `real_deploy/config/real_deploy.yaml`의 기본값은 기존 4-Step용 `arm_io`이므로 `pure_rl/real_controller.py`는 기본 `--driver arm_driver` (`control_hz = 50 Hz`, `publish_hz = 50 Hz`, 타임아웃 `300 ms`, `max_vel_rad_s = [1.0, 1.0, 1.0, 1.5, 2.0, 2.0] rad/s`)로 실행. 학습 DR 속도 범위(`0.7~1.0×` = 최소 `[0.70, 0.70, 0.70, 1.05, 1.40, 1.40] rad/s`)와 정합.
  - **`arm_io` 대체 사용 조건 (비상 시)**: `arm_io`의 `max_vel_rad_s`를 `[1.0, 1.0, 1.0, 1.5, 2.0, 2.0]`으로 상향 설정한 경우에만 허용 (`arm_io` 기본값 `[0.35, 0.35, 0.35, 0.45, 0.55, 0.60]` 사용 시 기동 거부 `ValueError`).
  - **배정 색상 반영**: `real_deploy/config/real_deploy.yaml`의 `vision.color`와 `vision.hsv_presets`를 당일 조 배정 색상으로 일치시킬 것 (CLI `--color` 오버라이드 지원).

---

## 6. 제출용 시뮬레이션 영상 및 검증 게이트

### 6.1 제출 영상 개선 (`pure_rl/evaluate_pure_rl.py`)
[TERM_PROJECT.pdf](TERM_PROJECT.pdf) §1.4 제출 영상 규정과 기존 `evaluate_final.py` 감사 지적사항을 모두 반영합니다.
1. **외부 고정 3/4 시점 + 탑뷰 듀얼 렌더링**: 손목 카메라(`front_view`) 대신 외부 고정 `MjvCamera(lookat=[0.31, 0.0, 0.08], distance=0.72, azimuth=140, elevation=-28)` + `top_view` 조합으로 **준비 자세·인양 높이·완전 해제·밑면 안착**이 육안으로 명확히 확인되도록 녹화.
2. **규정 필수 HUD & 요약 화면**: 1.0× 무편집(배속·회차 내부 편집 금지), 매 프레임에 `Trial # / Seed / 경과 시간(s) / Hold 0.00~2.00s` (`hold_s = max(0, hold_steps - 1) * 0.10`, 21번째 스텝에서 정확히 `2.00 / 2.00s`) 표시, 영상 마지막에 10회 각각의 시작 배치·성공 여부(`is_success` 및 `is_success_rule`)·종료 원인·전체 성공률 요약 카드 삽입.

### 6.2 필수 통과 검증 게이트 (Acceptance Criteria)

행동 평활도 지표 정의 (차원당 RMS):
$$\text{RMS}(\Delta a) = \sqrt{\frac{1}{6(T-1)} \sum_{t=1}^{T-1} \|a_t - a_{t-1}\|_2^2}$$
(참고 지표로 L2-노름 RMS $\sqrt{\frac{1}{T-1}\sum \|a_t - a_{t-1}\|_2^2}$도 함께 로그 기록)

| 게이트 | 검증 항목 | 통과 기준 |
|---|---|---|
| **Gate 0 (RL 진정성)** | `ZeroAction (a = 0)` 및 `RandomAction` (`Seed 100~129`) | **성공률 0.0% (0/30)**, `ZeroAction` 300스텝 `max |Δq_cmd| < 1e-9` |
| **Gate 1 (격리·이식성)** | `load_policy_cpu()` + `verify_actor_isolation(n_checks=64)` | `max_critic_sensitivity == 0.0`, `max_actor_only_mismatch < 1e-6`, CPU/GPU 행동 차 `< 1e-5` |
| **Gate 2 (개발 성능)** | `Seed 100~129` (30회 × 3단계 스트레스) | Clean **≥ 96.7%** (29/30) / Std-Stress **≥ 93.3%** (28/30) / Hard-Stress **≥ 83.3%** (25/30), **Clean·Std 충돌 0% & 전 단계 모니터 충돌 0%** (Hard `robot_floor` 목표 0%), Clean·Std 평균 마진 **≥ +6.0 mm** |
| **Gate 3 (자율 복구)** | 고정 9시드 `GATE3_SEEDS = [100, 103, 106, 109, 112, 115, 118, 121, 124]` — 비전 래칭 후 하강(`z ≤ SURFACE_Z + 55 mm`, 비접촉) 시 큐브 `15 mm` 강제 이동 (스크립트 재시도 OFF) | **성공 ≥ 6/9 (≥ 66.7%, 원거리 `X > 0.30` 시드 ≥ 2회 성공 포함)**, 30초 이내 완료, 비정상 충돌 **0%** |
| **Gate 4 (실물 루프백 & 강체 민감도)** | ① `PureRLLoopbackBackend` (16:9→4:3 EGL 조명 ±20%, σ=8 + 적응형 면적 임계치 + 지연 **50 ms / 80 ms** 2회 + `arm_driver` `vel_scale = 0.7`, 무허점 판정 일치)<br>② **보조 체크(강체 파지 민감도)**: `both_jaws` 시 관측 `q_meas[5] = max(q_meas[5], 0.13)` (`+0.08 rad` 강체 정지 모사) | ① 50 ms·80 ms 모두 `Seed 100~129` **≥ 93.3%** (28/30), 충돌 **0%**, 차원당 **`RMS(Δa) < 0.25`** (참고 기록: 100 ms 성공률)<br>② 강체 정지 모사 시 `Seed 100~129` **≥ 90.0%** (명목 대비 저하 ≤ 3.3%p) |
| **Gate 5 (공식 봉인 평가)** | **`Seed 0~9` (10회, Clean DR OFF)** + 1.0× 무편집 MP4 | **8~10/10 (목표 10/10)** (`is_success` 및 `is_success_rule` 병기), 전 회차 30초 이내·무충돌 |

---

## 7. 파일 구조 및 구현 로드맵

기존 `main` 브랜치와 `phase1/`·`phase2/`·`real_deploy/`를 건드리지 않고 독립 worktree(`exp/pure-rl-10hz`)에서 구현합니다.

```text
pure_rl/
├── __init__.py
├── shield.py              # 안전 방패 1~6단계 (solve_nearest·pitch 우선 투영·균일 속도 스케일·모니터 여유·FK 재동기화) — 시뮬/실물 공용
├── reward.py              # Φ(s) ∈ [0, 6] 결정적 단조 잠재함수 차분 + 1회 마일스톤 + CAPS 평활화 (REWARD_VERSION="v1.0")
├── env_10hz.py            # PureRLPickPlace10HzEnv (6D Δ-Pose/Δq4, 66D/91D 완전 정규화, 2-step 히스토리, 무허점 판정, 강체 q5 증강)
├── policy.py              # 차원 일반화 AsymmetricLayerNormSACPolicy + verify_actor_isolation + load_policy_cpu (phase2/ 무수정)
├── collect_demos.py       # 동일 env.step() 기반 250개(정상 200 + 전 영역 언래칭 복구 50) 데모 수집기 → data/pure_rl_demos_250.npz
├── demomix_sac.py         # DemoMixAsymLayerNormSAC (100k Online + 25k Demo 대칭 샘플링 + Q-Filtered BC + CAPS + LayerNorm)
├── train_pure_rl.py       # 3단계 커리큘럼(Stage 1~3, 200k 스텝, 엔트로피 리셋) + BestDualEvalCallback
├── evaluate_pure_rl.py    # Gate 0~5 검증 (PureRLLoopbackBackend 포함) + 외부 3/4 시점/탑뷰 1.0x 무편집 영상 녹화기
└── real_controller.py     # PureRLRealController (10 Hz 순수 RL 실물 ROS 2 컨트롤러, 기존 real_deploy 무수정 연동)
tests/
└── test_pure_rl_10hz.py   # 환경·판정·방패·정규화·격리·ZeroAction 단위 테스트 스위트
```

### 단계별 실행 일정 (총 약 1~2일)
1. **Step 1 (환경·방패·판정·정책 검증, ~1시간)**: `shield.py` + `reward.py` + `env_10hz.py` + `policy.py` 구현 및 `tests/test_pure_rl_10hz.py` 단위 테스트(밀기 차단·그리퍼 미개방 차단·비가림 후퇴 미달 차단·2.00초 경계·30초 초과·`ZeroAction = 0%` 및 `|Δq_cmd| < 1e-9`·방패 후 `tcp_cmd == FK(q_cmd)`·`FK(q_meas)` 리드 제한·`ready` 언래칭 예외·큐브 이탈 종료·성공 후 밀림 페널티 0·성공/실패/절단 Φ 처리·`t=0,1` 히스토리 복제 패딩·`n_critics ∈ {2,5}` 격리 0.0) 100% 통과 확인.
2. **Step 2 (데모 수집·검증, ~30분)**: `collect_demos.py`로 정상 200 + 전 영역 언래칭 복구 50 궤적 생성(`z_min = SURFACE_Z + 11.0 mm`, `shield_hard == False, s_vel == 1.0`), 전량 `env_10hz.step()` 통과(`100%`) 및 스키마·버전 태그 포함 `data/pure_rl_demos_250.npz` 저장.
3. **Step 3 (Stage 1~3 학습, ~1~1.5시간)**: `train_pure_rl.py` 실행 (`SubprocVecEnv(4)`, GTX 1660 Ti, `200k` 스텝, `100k` 온라인 버퍼, `OMP_NUM_THREADS=1`), `Seed 100~129` `BestDualEvalCallback`으로 Best 모델(`models_rl/pure_rl_10hz_best.zip`) 선정 및 CPU 포터블 재로딩·격리 검증.
4. **Step 4 (Gate 0~4 검증 + 비교실험 기록, ~1시간)**: Gate 0~4(강체 `q_meas[5]` 민감도 보조 체크 포함) 전 항목 검증 및 기존 4-Step 스킬 RL vs 신규 10 Hz 100% 순수 RL 정량 비교표 작성.
5. **Step 5 (공식 `Seed 0~9` 평가 & 410호 실물 검증)**: 봉인 시드 10회 1.0× 무편집 MP4 녹화 및 410호 현장 `arm_driver` 테스트 적용.
