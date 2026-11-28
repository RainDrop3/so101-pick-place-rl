`/home/yangys/emb`에서 임베디드 시스템 텀프로젝트 Advanced(단일 큐브 Pick-and-Place)의 **Phase 0: MuJoCo·CUDA 하이브리드 환경 점검 및 6-DOF 순수 물리 프로브**를 **git worktree별 독립 브랜치**로 분리하여 수행하라.

먼저 아래 문서를 읽어 설계 배경과 절대 규정을 확인하라:
- `docs/6dof_design_space_exploration.md`
- `models/pick_place_scene.xml`, `models/physicai_arm.xml`, `models/robot.xml`

### 절대 준수 제약
1. `models/`의 원본 로봇·충돌 메쉬(`robot.xml`, `physicai_arm.xml`, `assets/`)는 절대 수정하지 마라.
2. 최종 평가 시드 **`Seed 0~9`는 절대 사용 금지**. 본 프로브는 개발 검증용 **`Seed 100~129` (30개)**만 사용하라 (스폰 범위 `X ∈ [0.270, 0.330], Y ∈ [-0.060, 0.060], yaw ∈ [-π, π]`).
3. RL 학습은 아직 수행하지 말고, **표준 MuJoCo CPU 물리 기반 순수 기구학·물리 프로브**로 6-DOF 가설을 빠르게(총 5분 내외) 정량 실측하는 데 집중하라 (MJX/Isaac 등 타 물리 엔진 포팅 금지).
4. 메인 작업 디렉터리(`/home/yangys/emb`)의 기존 브랜치는 직접 오염시키지 말고, **모든 실험 코드 작성·실행·커밋은 각 worktree의 전용 브랜치**에서 수행하라.

---

### 연산 자원 활용 전략 (CPU 20코어 + GTX 1660 Ti 6 GB 하이브리드)
- **MuJoCo 물리 시뮬레이션 (`Probe 0-A`, `0-B`)**: CPU 전용이므로 Python 멀티프로세싱(`ProcessPoolExecutor`, 시드/조건별 병렬 실행)으로 20코어를 활용해 고속 실행하라.
- **`top_view` 오프스크린 렌더링 (`Probe 0-C`)**: GPU 하드웨어 렌더링(`MUJOCO_GL=egl`)을 우선 사용하고, 불가 시 `osmesa`로 자동 fallback 되게 구현하라.
- **Phase 1 RL 학습 대비 GPU 점검**: `torch.cuda.is_available()` 및 GTX 1660 Ti 6 GB 동작 여부를 함께 확인하라 (향후 Phase 1은 CPU 8~16코어 `SubprocVecEnv` 롤아웃 + GPU `device="cuda"` 신경망 업데이트 하이브리드 및 CPU 자동 fallback 구조로 진행 예정).

---

### 작업 0: Git Worktree & 브랜치 구조 생성
1. `/home/yangys/emb`에서 현재 브랜치와 `git status`를 확인하라 (기존 파일 상태를 파악하되 메인 브랜치를 임의로 덮어쓰지 마라).
2. 현재 `HEAD` 기준으로 `/home/yangys/emb_wt/` 하위에 프로브별 독립 worktree와 브랜치를 각각 생성하라:
   - `git worktree add -b exp/phase0-probe-a /home/yangys/emb_wt/probe-0a`
   - `git worktree add -b exp/phase0-probe-b /home/yangys/emb_wt/probe-0b`
   - `git worktree add -b exp/phase0-probe-c /home/yangys/emb_wt/probe-0c`
   - *(공통 IK 유틸이 필요하면 `exp/phase0-common`에서 먼저 작성 후 분기하거나, 각 worktree에 독립 스크립트로 깔끔히 구성하라.)*

---

### 작업 1: MuJoCo · CUDA · EGL 환경 점검
1. 시스템의 conda/venv 환경(`miniforge3`, `lerobot` 등)과 Python 경로를 확인하고, `mujoco`, `torch`(+CUDA), `numpy`, `cv2`, `gymnasium` 사용 가능 여부를 점검하라.
2. `mujoco`가 현재 환경에 없다면 `requirements.txt` 등을 참고해 설치된 실행 환경을 찾거나 설치·활성화하고, 아래 3가지를 1회 검증하라:
   - `models/pick_place_scene.xml` 로딩 및 `mj_step` 정상 동작
   - `top_view (640×480)` 오프스크린 렌더링 (`MUJOCO_GL=egl` 우선, 실패 시 `osmesa`)
   - PyTorch CUDA 가용성 및 GPU 디바이스 정보(Phase 1 하이브리드 학습 가능 여부)

---

### 작업 2: 각 Worktree 브랜치별 Phase 0 물리 프로브 구현 및 실행 (`Seed 100~129`)
SO-101의 정확한 6-DOF 해석적 IK(어깨 팬 + 2D 평면 3링크 + `wrist_roll` + 연속 `gripper`)를 구현해 아래 3개 프로브를 **각자의 worktree에서 독립(가능하면 병렬) 실행**하고, 각 브랜치에 스크립트와 원시 결과(JSON/CSV)를 커밋하라.

#### 1) Worktree `probe-0a` (브랜치 `exp/phase0-probe-a`) — `pitch` & `wrist_roll` 파지·인양 물리 비교 (CPU 병렬)
- `Seed 100~129` (30개 배치)에서 아래 4가지 조건을 동일하게 실행:
  1. **4D 기준선**: `pitch = 45°` 고정, `roll = 0°` 고정
  2. **5D-like(동적 pitch만)**: `pitch = 75°` (원거리 코너는 도달 가능 최대치 내 자동 클램프), `roll = 0°` 고정
  3. **6D 정면 정렬**: `pitch = 75°` (동적), `roll = 큐브 yaw_mod_90 정렬`
  4. **6D Jaw-Flip 비교**: `pitch = 75°` (동적), `roll = 큐브 yaw_mod_90 + 180°` (특히 원거리 `X ≥ 0.31` 효과 비교)
- **측정 지표**: 파지 성공률, 인양 성공률(`밑면 바닥 이탈 ≥ 5 mm`), 바닥/링크 비정상 충돌률, 파지 직전 큐브 밀림 거리(mm), 대각선 큐브(`|yaw_mod_90| ∈ [30°, 45°]`) 별도 통과율.
- 산출물: `scripts/probe_0a_grasp.py`, `results/probe_0a.json` 커밋.

#### 2) Worktree `probe-0b` (브랜치 `exp/phase0-probe-b`) — 연속 그리퍼 파지력 & `X=0.390` 해제/소프트-드롭 물리 비교 (CPU 병렬)
1. **연속 닫힘 실험**: 그리퍼 닫힘 목표각(`0.00 / +0.05 / +0.10 rad`) × 닫힘 속도(즉시 step vs `0.3s` 선형 보간 vs `0.6s` 선형 보간) 조합에서 `11 g` 큐브의 튕김/이탈률 및 인양 유지율 측정.
2. **배치·해제 실험**: 인양된 큐브를 `(0.390, 0.000)`으로 운반(`pitch` `75° → 50°` 전환 + `wrist_roll` `-yaw_mod_90` 역회전 적용 vs 미적용)한 뒤:
   - **방식 1 (바닥 밀착 해제)**: 바닥 접촉 높이까지 하강 후 개방·후퇴
   - **방식 2 (저고도 소프트-드롭)**: 큐브 밑면 기준 `z_clear ∈ {5, 10, 15 mm}` 정지 후 미세 개방(`+0.25 / +0.35 rad`) + 즉시 상방 후퇴
- **측정 지표**: `50×50 mm` 목표 정사각형 내 2초 유지 성공률, 안착 후 큐브 4꼭짓점–경계 최소 여유 마진(mm), 최종 `|yaw_mod_90|`(°), 턱 끌림(drag-out) 발생률, `monitor_collision` (`X=0.4249 m`) 최소 여유 거리(mm).
- 산출물: `scripts/probe_0b_release.py`, `results/probe_0b.json` 커밋.

#### 3) Worktree `probe-0c` (브랜치 `exp/phase0-probe-c`) — `top_view (640×480)` 팔 가림(Occlusion) & `yaw` 추정 노이즈 실측 (GPU EGL 우선)
- `pitch ∈ {55°, 65°, 75°, 85°}`에서 큐브 위 높이 `z_ee ∈ {0.12, 0.08, 0.05, 0.03, 0.015 m}`로 접근할 때 `top_view` 이미지를 렌더링(`MUJOCO_GL=egl` 우선)하고 색상 마스크 + `cv2.minAreaRect`로 큐브를 검출하라.
- **측정 지표**: 높이·`pitch`별 큐브 검출 픽셀 면적, 검출 실패/심각 가림 발생 임계 높이(mm), 중심 `(x, y)` 추정 오차(mm) 및 `yaw_mod_90` 추정 오차(° 표준편차/최대치).
- 산출물: `scripts/probe_0c_vision.py`, `results/probe_0c.json` 커밋.

---

### 최종 통합 산출물
1. 3개 worktree의 결과를 종합하는 브랜치(`exp/phase0-summary`, worktree `/home/yangys/emb_wt/phase0-summary`)에 `docs/phase0_probe_results.md`를 작성·커밋하라.
2. 보고서에는 다음을 반드시 포함하라:
   - MuJoCo·EGL·CUDA 환경 점검 결과 및 Phase 1 하이브리드 학습(CPU 병렬 롤아웃 + GPU 업데이트) 준비 상태
   - 모든 프로브의 **정량 비교표, 단계별 퍼널, 핵심 물리 발견**
   - **Phase 1 RL 파일럿 설계에 바로 반영할 확정 파라미터**(최적 접근 `pitch`, `roll` 전략, 그리퍼 닫힘각/속도, 해제 방식, 관측 래칭 임계 높이)
   - 생성된 worktree/브랜치 목록 (`git worktree list`)
