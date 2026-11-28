# 단계 1: 실물 SO-101 ROS 2 배포 파이프라인 구현 프롬프트

> **용도**: 새 세션에서 `release/6dof-cpu` 기반 독립 브랜치(`feat/real-ros2-deploy`)를 생성해 **실물 ROS 2 추론 브리지 + 16:9→4:3 스트레치 대응 호모그래피/하이브리드 비전 + 빈 그립 자율 재파지 루프**를 구현하고 PC 시뮬레이션 루프백으로 완전 검증하기 위한 실행 지시서.

---

`/home/yangys/emb/GEMINI.md`를 먼저 읽고, **단계 1: 실물 SO-101 ROS 2 배포 파이프라인(추론 브리지 + 16:9→4:3 스트레치 대응 호모그래피/하이브리드 비전 + 빈 그립 감지 자율 재파지 루프)**을 구현하고 PC 오프라인 시뮬레이션 루프백으로 완전 검증해줘.

## 0. 브랜치 및 제약 규칙 (절대 준수)
1. 메인 저장소(`/home/yangys/emb`, `test1`)는 절대 오염시키지 말고, `release/6dof-cpu`에서 새 독립 worktree 브랜치를 생성해 작업할 것:
   ```bash
   git worktree add -b feat/real-ros2-deploy /home/yangys/emb_wt/real-ros2-deploy release/6dof-cpu
   ```
2. `models/` 원본 XML·STL 파일은 절대 수정 금지.
3. 최종 평가 봉인 시드 `Seed 0~9`는 테스트/튜닝에 절대 사용 금지 (검증은 `Seed 100~129` 사용).
4. Python 실행 환경은 `~/week12/.venv/bin/python` (`torch 2.9.1+cpu`, `OMP_NUM_THREADS=1`) 기준이며, ROS 2(`rclpy`, `sensor_msgs`, `geometry_msgs`, `std_msgs`, `std_srvs`, `cv_bridge`)는 시스템 ROS 2 Humble과 호환되도록(PC에서 `rclpy` 미로딩 환경에서도 코어 비전·관측·제어·시뮬 루프백 테스트가 독립 실행되도록) ROS 어댑터와 코어 로직을 깔끔히 분리할 것.

## 1. 먼저 읽고 정합성 확인할 기준 코드
- **정책·기구학 기준**:
  - `/home/yangys/emb_wt/release-6dof-cpu/phase1/kinematics_6d.py`
  - `/home/yangys/emb_wt/release-6dof-cpu/phase1/skill_env.py`
  - `/home/yangys/emb_wt/release-6dof-cpu/phase2/final_policy.py`
  - 최종 모델: `/home/yangys/emb_wt/release-6dof-cpu/models_rl/cand_c_phase2_best.zip`
- **수업 실물 ROS 2 인터페이스 기준 (`docs/lecture`)**:
  - `/home/yangys/emb/docs/lecture/week9/source_code/{arm_io.py,joints.yaml,hardware_interface.py,mujoco_ros_bridge.py}`
  - `/home/yangys/emb/docs/lecture/week6/source_code/{arm_driver.py,joints.yaml}`
  - `/home/yangys/emb/docs/lecture/week7/source_code/week07_vision_control/week07_vision_control/{top_camera_publisher.py,yolo_object_detector.py,vision_common.py}`
  - `/home/yangys/emb/docs/lecture/week7/source_code/week07_vision_control/config/vision.yaml`

## 2. 구현할 모듈 (`real_deploy/` 패키지 구성)

### 2.1 `real_deploy/homography_calib.py` — 스트레치 대응 호모그래피 & 색상 캘리브레이션 도구
- 수업의 `top_camera_publisher`는 CSI `1920×1080` → **`640×480`(16:9→4:3 비등방 스트레치)**로 `/top_cam`을 발행하고, 기기마다 빨간 기준점 `(0.270, 0.000)` 픽셀 편차가 존재함.
- 기능:
  1. `/top_cam` 스냅샷(또는 이미지 파일)에서 작업판 흑백 체커 교차점(빨간 기준점 `(0.270, 0.000)` 포함, 체커 1칸 `60×60 mm`, 기본 9개 교차점)을 클릭/입력받아 `cv2.findHomography(..., cv2.RANSAC)` 계산.
  2. 재투영 오차(RMSE / Max mm) 출력 및 `< 2.0 mm` 검증 후 `real_deploy/config/homography.yaml` 저장.
  3. **핵심 좌표·각도 변환 API**:
     - `pixel_to_world_xy(u, v) -> (x, y)` (작업면 m 좌표, 선택적 큐브 윗면 높이 시차 보정 옵션 포함)
     - `box_points_to_world_xy_yaw(box4_uv) -> (x, y, yaw_mod_90_rad)`: `cv2.minAreaRect`의 4꼭짓점을 **먼저 호모그래피로 미터 좌표 `(X, Y)`로 변환한 뒤 에지 각도를 계산**해 16:9→4:3 스트레치 각도 왜곡을 수학적으로 완전 제거.
  4. 조별 배정 큐브 색상(초록/파랑/빨강/노랑/주황 프리셋 + 스포이드 샘플링) HSV 범위 캘리브레이션 지원.

### 2.2 `real_deploy/hybrid_vision.py` — 하이브리드 비전 (YOLO ROI + HSV/`MORPH_OPEN`/`minAreaRect`) + 다중프레임 중앙값 + 래칭
- Week 7 YOLO Pose(`/vision/<class>/bbox, detected, confidence`)는 AABB 중심만 주고 `yaw`를 주지 않으므로, 3가지 모드를 설정으로 전환 가능하게 구현:
  - `hybrid` (권장): YOLO bbox(패딩 적용)를 ROI로 사용 → ROI 내부에서 HSV 분할 + **`cv2.MORPH_OPEN(3×3 ellipse)`** + **최대 컨투어** + `cv2.minAreaRect` → 호모그래피 투영으로 `(x, y, yaw_mod_90)` 추출.
  - `hsv_only` (백업): 호모그래피로 정의된 작업판 ROI 마스크 내부에서 동일 HSV + `MORPH_OPEN(3×3)` + 최대 컨투어 + `minAreaRect` → 호모그래피 투영.
  - `sim_mock`: MuJoCo `top_view` EGL 렌더러(16:9→4:3 스트레치 시뮬레이션 포함)로 오프라인 검증.
- **다중 프레임 중앙값 필터**: `ready` 자세에서 `N=5~7`프레임을 연속 수집해 `x, y`는 median, `yaw`는 4중 대칭 원형 중앙값(`atan2(median(sin4θ), median(cos4θ))/4`)으로 지터 제거.
- **가림 래칭 규칙 (Probe 0-C)**: `ready` 시(`force=True`) 강제 갱신, 접근 중에는 `d_xy >= 0.090 m AND contour_area >= 200 px`일 때만 갱신, 그 외에는 직전 `(x, y, yaw)` 유지(`latch_flag = +1.0`).
- **상태 확인 헬퍼**: Step 1 인양 후 스폰 영역에 큐브가 남아 있는지(빈 그립 보조 판정), Step 3 해제 후 목표 `50×50 mm` 내부에 들어갔는지 시각 디버그 오버레이 생성.

### 2.3 `real_deploy/policy_controller.py` & `real_deploy/ros2_node.py` — 24D 추론 · 속도제한 준수 궤적 · 빈 그립 자율 재파지
- **24D 관측 빌더 (정확한 1:1 동치)**:
  - `PickPlaceSkill6DEnv._build_actor_obs()`와 100% 동일한 정규화·순서로 24D 벡터 생성 (`q_meas`, FK TCP, latched `cube_xy` & `(cos4θ, sin4θ)`, `rel_cube_tcp`, `rel_tgt_cube`, `grip_err`, `latch_flag`, `phase_oh`, `t_norm`).
  - `load_policy_cpu()` + `verify_actor_isolation()` 시작 시 자동 점검 + `predict_actor_only()` 추론.
- **드라이버 호환 어댑터 (`--driver arm_io | arm_driver`)**:
  - `arm_io` (Week 9): `/real/joint_states`(20 Hz) 구독, `/robot/set_torque`(`SetBool`) 안전 토크 ON/OFF, `/joint_targets`(30 Hz) 발행.
  - `arm_driver` (Week 6): `/joint_states`(50 Hz) 구독, `/safety/torque_enable`(`Bool`), 6관절 전체 `/joint_targets`(50~100 Hz, `300 ms` 타임아웃 준수) 발행.
- **속도 제한 준수 `min_jerk` 궤적 생성기**:
  - `min_jerk` 최대 속도는 `1.875 * |Δq| / T`이므로, 각 구간 시간을 `T_real = max(T_sim, max_i(1.875 * |Δq_i| / (0.85 * max_vel_i)))`로 자동 확장해 `arm_io`(`0.35 rad/s`)나 `arm_driver`(`1.0 rad/s`) 어디서든 서보 추종 지연/클리핑 없이 부드럽게 실행 (총 소요시간 `< 30.0 s` 예산 체크).
  - 관절 `limit_rad` 및 `monitor_collision` 여유 사전 검사, `Ctrl+C`/통신 두절(`> 0.5 s`) 시 안전 정지 및 토크 OFF 절차.
- **빈 그립(파지 실패) 감지 & 자율 재파지 루프 (`관측·제어 대응` 2/2점 확보)**:
  - Step 1 닫기·인양 직후 ① 그리퍼 엔코더(`q_meas[5] < g_close_cmd + empty_grip_tol_rad`, 즉 큐브 없이 너무 깊이 닫힘) 또는 ② 탑뷰 비전(스폰 영역에 큐브 잔존)으로 빈 그립 판정.
  - 빈 그립 감지 시(`elapsed < 20.0 s` 및 `retry < max_retries=2`): 그리퍼 개방 → `ready` 복귀 → 밀린 큐브 위치/방향 다중프레임 재관측 → Step 0부터 `predict_actor_only()` 재추론 실행.
- **실행 모드**: `--dry-run`(명령 미발행 검증), `--sim-loopback`(PC MuJoCo + 스트레치 비전 + 속도제한 + 지연 루프백), `--real`(실제 ROS 2 실행).

### 2.4 설정 및 현장 매뉴얼
- `real_deploy/config/real_deploy.yaml`: 조별 색상 HSV 프리셋, 드라이버 설정(`arm_io`/`arm_driver`), `max_vel_rad_s`, `surface_z_offset_m`, `empty_grip` 임계값, 재시도 횟수 등 통합 설정.
- `docs/lab410_field_runbook.md`: 410호 실습실 현장 절차 (PC↔Jetson DDS 설정 → Week 9 `real_sim_comparator` 영점·지연 점검 → `joints.yaml` `zero_offset_rad` 보정(`팔 ±0.5°`, `그리퍼 ±1.5°`) → 호모그래피 캘리브레이션 → `--dry-run` → 토크 ON 저속 테스트 → 4회 연속 모의시험).

## 3. 완료 및 검증 기준 (전 항목 자동 테스트 통과 필수)
1. **24D 관측 1:1 일치 단위 테스트**: `real_deploy` 관측 빌더 vs `PickPlaceSkill6DEnv._build_actor_obs()` 최대 오차 `< 1e-6`.
2. **16:9→4:3 스트레치 호모그래피 정확도 테스트**: MuJoCo `top_view`를 `16:9`로 렌더링 후 `640×480`으로 스트레치한 영상에서 체커 교차점 호모그래피 + `MORPH_OPEN` + `minAreaRect`로 복원한 `(x, y)` 평균 오차 `< 2.0 mm`, `|yaw|` 평균 오차 `< 2.0°` 확인.
3. **PC 전체 폐루프 시뮬레이션 루프백 (`Seed 100~129`, 30회)**:
   - 스트레치 `640×480` EGL 비전(조명 `±20%`+노이즈 `σ=8` 포함) + 호모그래피 + 다중프레임 중앙값 + 속도제한 준수 `min_jerk`(`arm_driver` 및 `arm_io` 속도 프로필 각각) + `predict_actor_only()` 실행 → 성공률 `≥ 96.7%`, 충돌 `0`, 총 시간 `< 30.0 s` 확인.
4. **빈 그립 자율 재파지 통합 테스트**: Step 1 직전 큐브를 인위적으로 `15 mm` 밀어 첫 파지를 실패시킨 시나리오에서 빈 그립 자동 감지 → `ready` 복귀 → 재관측 → SAC 재추론 → 30초 내 최종 2초 유지 성공을 코드 테스트로 증명.
5. 모든 테스트 통과 후 `feat/real-ros2-deploy` 브랜치에 깔끔히 커밋하고 결과를 요약 보고할 것.
