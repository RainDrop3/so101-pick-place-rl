# 410호 실습실 SO-101 실물 배포 및 모의시험 현장 매뉴얼

> **대상 시스템**: SO-101 6-DOF 팔 + Top Camera (Jetson) ↔ PC (WSL2, `cand_c_phase2_best.zip` 순수 CPU 24D Actor 추론)
> **목표**: 12/3~12/19 현장 캘리브레이션 및 12/21(월) 최종 검사(실물 4회 시험 중 상위 3회 합산, 30점) 만점 확보
> **사전 필수**: 실습실 방문 전 조 대표가 조교에게 PLATO 쪽지로 사전 보고 완료.

---

## 0. 핵심 안전 수칙 & Gate 5 검증 운용 한계

- **최우선 안전**: 토크 ON 전 작업판 위 장애물·케이블·손 치우기. 이상 동작 시 즉시 **`Ctrl+C`** (자동 토크 OFF) 또는 물리 전원 차단.
- **시리얼 포트 독점**: `/dev/ttyACM0`은 Jetson의 드라이버 노드(`arm_io` 또는 `arm_driver`) **단 1개만** 점유한다.
- **Gate 5(6,258회 검증) 안전 운용 한계** — 현장 캘리브레이션 목표치:
  - **팔 5축 영점 오차**: **`±0.5°` 이내** (한계 `±0.75°`, `±1.0°` 이상 시 바닥 접촉 위험)
  - **그리퍼 영점 오차**: **`±1.5°` 이내** (`±3.0°` 시 성공률 저하)
  - **호모그래피 재투영 오차**: **`< 2.0 mm`** (정책 XY 안전 한계 `±11 mm`, yaw 한계 `±40°`)
  - **작업면 높이(`surface_z_offset_m`)**: **`-2.0 ~ +1.0 mm`** 이내
  - **통신 지연**: **`≤ 200 ms`** (`comm_timeout_s = 0.5 s` 초과 시 자동 긴급 정지)

---

## 1. PC(WSL2) ↔ Jetson 분산 ROS 2 통신 및 Python 3.10 환경 설정 (Week 4 & 9)

### 1.1 WSL2 네트워크 확인 (PC Windows 측)
- `%USERPROFILE%\.wslconfig`에 `networkingMode=mirrored` 설정 확인.
- PC와 Jetson이 **동일 410호 유선/무선 서브넷**에 연결되어 있는지 `ping <JETSON_IP>`로 확인.

### 1.2 PC Python 3.10 + ROS 2 Humble 단일 프로세스 환경 구축 (최초 1회)
> **주의**: Ubuntu 22.04 ROS 2 Humble의 `rclpy`/`cv_bridge`는 **시스템 `/usr/bin/python3.10`**과 **NumPy 1.x (`numpy==1.26.4`)** ABI를 요구합니다. Conda/Miniforge(Python 3.12/3.13)가 활성화된 상태에서는 `rclpy`가 실패하므로 반드시 비활성화 후 아래 스크립트를 1회 실행하세요.
```bash
conda deactivate 2>/dev/null || true
bash real_deploy/scripts/setup_ros2_py310_env.sh ~/ros2_rl_venv
```

### 1.3 양쪽 터미널 공통 DDS 환경 변수 & 사전 자가진단 (매 실행 전)
`<TEAM_ID>`는 조 번호(1~99)로 치환한다.
```bash
conda deactivate 2>/dev/null || true
source /opt/ros/humble/setup.bash
source ~/ros2_rl_venv/bin/activate
export ROS_DOMAIN_ID=<TEAM_ID>
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export OMP_NUM_THREADS=1

# 사전 자가진단 (Python 3.10, NumPy<2, ROS 2+RL import, 정책 24D 격리, 라이브 토픽 일괄 확인)
python3 real_deploy/scripts/preflight_ros2_check.py --driver arm_io
```

### 1.4 토픽 연결 확인
```bash
# Jetson에서 arm_io + top_camera_publisher 실행 후 PC에서 확인:
ros2 topic list
# 필수 확인 토픽:
#   /real/joint_states   (또는 arm_driver 사용 시 /joint_states)
#   /joint_targets
#   /top_cam
#   (선택: /vision/cube1/{detected,bbox,confidence})
ros2 topic hz /real/joint_states
ros2 topic hz /top_cam
```

---

## 2. 서보 영점(`zero_offset_rad`) 및 지연 점검 (Week 9 `real_sim_comparator`)

1. **Jetson**: `week09_mujoco_ros`의 `arm_io` 실행 (시작 시 토크 OFF 상태 유지).
   ```bash
   ros2 run week09_mujoco_ros arm_io
   ```
2. **PC**: `mujoco_ros_bridge` 및 `real_sim_comparator` 실행.
   ```bash
   ros2 run week09_mujoco_ros mujoco_ros_bridge
   ros2 run week09_mujoco_ros real_sim_comparator
   ```
3. **영점(Zero Pose) 대조 및 `joints.yaml` 보정**:
   - 토크 OFF 상태에서 로봇을 물리적 기준 영점(또는 `ready` 기준 지그 자세)에 놓고 `/real/joint_states`와 MuJoCo 모델 자세를 비교한다.
   - 오차가 **팔 `0.5° (0.0087 rad)`**, **그리퍼 `1.5° (0.026 rad)`**를 초과하는 축은 Jetson의 `joints.yaml` 내 `zero_offset_rad`를 보정한 뒤 `arm_io`를 재시작한다.
4. **응답 지연·추종 오차 실측**:
   - `/robot/set_torque`를 `true`로 켠 뒤 소폭 목표(`±0.15 rad`)를 보내 `~/week9/results/trial_*_metrics.yaml`의 `real_minus_sim_response_delay_ms` 및 `real_vs_sim_rmse_rad`를 기록한다 (최종 보고서 실물 분석 자료로 보관).
   - **그리퍼 빈 그립 임계값 확인**: 큐브를 물었을 때와 빈 상태에서 `g_close = 0.08 rad` 명령 시 `q_meas[5] - g_close` 차이를 실측해 `real_deploy/config/real_deploy.yaml`의 `empty_grip.empty_grip_tol_rad`에 반영한다 (기본 `0.015 rad`).

---

## 3. Top Camera 호모그래피 및 배정 색상 HSV 캘리브레이션

> `top_camera_publisher`는 CSI `1920×1080` → `640×480`(16:9→4:3 스트레치)로 `/top_cam`을 발행하며, 장비별 카메라 장착 편차가 있으므로 **방문 당일 반드시 재캘리브레이션**한다.

### 3.1 체커 교차점 9점 호모그래피 계산
1. 작업판 위의 로봇 팔을 카메라 시야 밖(또는 `ready` 자세)으로 치워 9개 체커 교차점(한 칸 `60×60 mm`, 빨간 기준점 `(0.270, 0.000)` 포함)이 모두 보이게 한다.
2. PC에서 호모그래피 캘리브레이션 도구 실행:
   ```bash
   python3 -m real_deploy.homography_calib \
     --ros-snapshot \
     --output real_deploy/config/homography.yaml
   ```
3. 화면 안내 순서대로 9개 교차점을 클릭한다 (`R-click` 취소, 완료 후 `ENTER`):
   - `P0 (270, +60)`, **`P1 (270, 0) [RED DOT]`**, `P2 (270, -60)`
   - `P3 (330, +60)`, `P4 (330, 0)`, `P5 (330, -60)`
   - `P6 (390, +60)`, **`P7 (390, 0) [TARGET CENTER]`**, `P8 (390, -60)`
4. 터미널 출력 확인:
   - **`RMSE < 2.0 mm` & `Max < 2.0 mm` & `PASS(<2mm)=True`** 확인. 초과 시 재클릭.

### 3.2 조별 배정 큐브 색상 설정
- `real_deploy/config/real_deploy.yaml`의 `vision.color`를 배정 색상(`green | blue | red | yellow | orange`)으로 설정한다.
- 조명(형광등 반사 등)으로 검출이 불안정하면 큐브를 작업판에 올려두고 `/real_deploy/debug_image`로 컨투어 면적(`area ≥ 200 px`)과 회전 박스 정렬을 확인한 뒤 `hsv_presets.<color>`의 `S/V` 하한을 조정한다.
- Week 7 YOLO 노드(`yolo_object_detector`)가 함께 실행 중이면 `vision.mode: "hybrid"` 유지, YOLO 없이 단독 실행 시 `vision.mode: "hsv_only"` 사용.

---

## 4. 단계별 실행 검증 (`--dry-run` → 저속 1회 → 4회 모의시험)

### 4.1 1단계: `--dry-run` (토크 OFF · 명령 미발행 완전 검증)
```bash
python3 -m real_deploy.ros2_node \
  --dry-run \
  --driver arm_io \
  --config real_deploy/config/real_deploy.yaml \
  --homography real_deploy/config/homography.yaml
```
- 확인 항목:
  1. `verify_actor_isolation()` 통과 (`critic_sens=0.0e+00`, `actor_dim=24`, `actor_LN=2`).
  2. 큐브 `(x, y, yaw)` 검출 좌표가 실제 자로 잰 위치와 `±3 mm / ±3°` 이내 일치.
  3. 모든 계획 구간 `t_real` 합계 `< 30.0 s`, `min_mon ≥ 15.0 mm` (`monitor_collision` 안전).

### 4.2 2단계: 저속 안전 실물 1회 테스트 (`arm_io` 기본 속도)
- 큐브를 중앙 `(0.300, 0.000)`에 `0°`로 배치 후 실행:
  ```bash
  python3 -m real_deploy.ros2_node \
    --real \
    --driver arm_io \
    --config real_deploy/config/real_deploy.yaml \
    --homography real_deploy/config/homography.yaml
  ```
- 확인 항목:
  - 토크 ON 시 급격한 튐 없음 (`enable_torque_at_current_pose()`).
  - 하강 시 그리퍼 끝단이 작업면에 닿지 않음 (닿으면 `controller.surface_z_offset_m`을 `+0.001`씩 조정, 최대 `+0.001~+0.002 m`).
  - 해제 후 큐브 밑면 전체가 `50×50 mm` 목표 정사각형 내부에 안착하고 2.0초 유지 (`< 30.0 s`).
  - 완료 시간이 25초에 근접하면 `arm_io`의 `joints.yaml` `max_vel_rad_s`를 `[0.65, 0.65, 0.65, 0.85, 1.0, 1.0]`으로 상향하거나 `--driver arm_driver` 프로필을 사용한다.

### 4.3 3단계: 빈 그립 자율 재파지 검증 (`관측·제어 대응` 2/2점 대비)
- Step 0 하강 직후 또는 닫힘 직전에 큐브를 살짝 비켜두어 첫 파지를 실패시켜 본다.
- Step 1 인양 직후 `[Recovery] Empty grip detected` 로그 출력 → 그리퍼 개방 → `ready` 복귀 → 다중프레임 재관측 → SAC 재추론 → 30초 내 최종 안착까지 자동 수행되는지 확인한다.

### 4.4 4단계: 최종 검사 리허설 (4회 연속 모의시험)
- 12/21(월) 최종 검사 규정에 맞춰 스폰 범위(`X ∈ [0.270, 0.330], Y ∈ [-0.060, 0.060]`) 내 **대각선(45°)·원거리 코너·중앙** 등 4개 배치를 연속 시험한다.
- 회차별 기록: 시작 자세, 완료 시간(`s`), 재파지 발동 여부, 2.0초 유지 성공 여부, 목표 정사각형 여유(`mm`).

---

## 5. 트러블슈팅 체크리스트

| 증상 | 원인 | 조치 |
|---|---|---|
| `Joint state stale (>0.5s)` 즉시 중단 | DDS 도메인 불일치 또는 Jetson 드라이버 중단 | 양쪽 `ROS_DOMAIN_ID`/`RMW_IMPLEMENTATION` 재확인, `arm_io` 재기동 |
| 큐브가 목표보다 `+X`로 치우쳐 착지 | 작업면 높이 오차 또는 `surface_z_offset_m` 낮음 | 호모그래피 재확인, `cube_height_offset_m`(기본 `0.015 m`) 미세 조정 |
| Step 1 정상 파지인데 빈 그립 오탐 | 실물 `q_meas[5] - g_close`가 `empty_grip_tol_rad`보다 작음 | 파지 상태 `q5_diff_rad` 로그 확인 후 `empty_grip_tol_rad`를 실측치의 50%로 하향 |
| 형광등 반사로 HSV 마스크 깨짐 | `V` 상한/하한 또는 `S` 하한 부적절 | `hsv_presets.<color>`의 `S` 하한을 `70~90`으로 상향, `mode: hybrid` 활성화 |
| `arm_driver`가 이동 중 갑자기 멈춤 | `/joint_targets` 송신 간격 `> 300 ms` 타임아웃 | PC CPU 부하 확인, `control_hz: 50.0` 유지 |
