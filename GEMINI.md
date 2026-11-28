# 임베디드 시스템 텀프로젝트 컨텍스트 (`emb/`)

> 이 문서는 다음 세션에서도 현재 프로젝트 진행 현황, 실측 결과, Worktree/브랜치 구조, `TERM_PROJECT.pdf` 규정을 즉시 파악하기 위한 프로젝트 컨텍스트(Rule)입니다.
> **최종 갱신일**: 2026-11-28
> **현재 상태 요약**: **Phase 0~2 학습·최적화**, **최종 제출 브랜치 패키징(`release/6dof-final`, `release/6dof-cpu`) 및 공식 `Seed 0~9` `10/10` 무편집 영상 녹화**, **6-Gate 6,258회 순수 CPU 정책 완벽성 검증(`S등급` 확정)**, 그리고 **실물 SO-101 ROS 2 배포 파이프라인(`real_deploy/`, Python 3.10 ROS 2 Humble 호환 하드닝, PC 오프라인 4대 검증 100% 통과, `COMMANDS_QUICKREF.md`) 구현 및 `main` 머지**까지 완료. 남은 핵심 과제는 **① 410호 실습실 SO-101 현장 캘리브레이션·4회 모의시험(30점, 12/3~12/19)** → **② 최종 보고서 PDF 작성(40점)** → **③ 최종 제출물 3종 패키징**입니다.

---

## 1. 현재까지 완료된 진행 현황 (Phase 0 ~ 6-Gate CPU 검증)

### 1.1 연산 및 실행 환경 (확정)
- **통합 하이브리드 Python 환경**: `/home/yangys/miniforge3/envs/lerobot/bin/python` (Python `3.12.13`)
  - `mujoco 3.11.0`, `stable-baselines3 2.9.2`, `torch 2.11.0+cu130` (**CUDA ON: NVIDIA GeForce GTX 1660 Ti 6 GB, CC 7.5**), `gymnasium 1.3.0`, `opencv-python 4.13.0`, `PyYAML 6.0.3`, `tensorboard`
- **오프스크린 렌더링**: `MUJOCO_GL=egl` 정상 동작 (`top_view 640×480`, 평균 `21.48 ms/frame`, ~46.6 FPS). (`osmesa` 미설치, `glfw` 헤드리스 불가)
- **메모리 안전 수칙 (중요)**: WSL2 전체 RAM `7.6 GiB` (Swap `2.0 GiB`). `robot.xml`의 297개 STL 메쉬 때문에 `SubprocVecEnv(8)` + 콜백 중복 로딩 시 OOM(exit 137) 발생 → **RL 학습 시 `SubprocVecEnv(4)` + 단일 평가 환경 재사용 + `OMP_NUM_THREADS=1` + 순차 실행** 필수.

### 1.2 Phase 0: 6-DOF 순수 물리 프로브 결과 (`Seed 100~129`, 30개 배치)
상세 보고서: `/home/yangys/emb_wt/phase0-summary/docs/phase0_probe_results.md` (브랜치 `exp/phase0-summary`)

1. **정확 6-DOF 해석적 IK (`SO101AnalyticalIK`)**: `gripperframe`의 `wrist_roll` 축 반경 오프셋(`7.90 mm`)·내장 각도 오프셋(`δ₀ = +2.789°`)까지 반영한 폐형식 IK. 무작위 281개 작업공간 자세 FK 대조 최대 오차 **`5.76 × 10⁻¹³ mm`**.
2. **Probe 0-A (`pitch` & `wrist_roll` 파지·인양, `exp/phase0-probe-a`)**:
   - `4d_p45_r0` (`pitch=45°, roll=0°`): 바닥 충돌 **100%**, 인양 **0.0%** (기각)
   - `4d_ref_p45_r93` (`pitch=45°, roll=+92.79°` 수평턱): 전체 `96.7%`, 대각선 `87.5%`
   - **`6d_front_p75` (동적 `pitch=75°, roll=yaw_mod_90`)**: 전 구간 클램프 없이 도달, 충돌 **0.0%**, 밀림 `0.00 mm`, 인양·대각선·원거리 모두 **100.0% (30/30)** → **채택**
   - `6d_jawflip_p75` (`+180°`): 가동턱 하강으로 바닥 충돌 **60.0%** + `±160°` 데드존 클램프 **56.7%** → **기각**
3. **Probe 0-B (연속 그리퍼 & `X=0.390` 소프트-드롭, `exp/phase0-probe-b`)**:
   - **연속 닫힘**: 원본 XML(`3.35 N·m`) 무수정 상태에서 `0.00 / +0.05 / +0.10 rad` × `step / 0.3s / 0.6s` 전 조합 **파지·인양 100%, 이탈 0%**. `0.3s` 선형 보간으로 충격 피크속도 `0.322 → 0.125 m/s` (`-61%`) → **`+0.05 rad, 0.3s` 보간** 확정.
   - **해제·역회전**: 역회전 미적용 시 2초 유지 `13.3~53.3%`로 붕괴하나, `pitch 75°→50°` + `wrist_roll` 역회전 + **저고도 소프트-드롭(`5~15 mm, +0.25~+0.35 rad`)** 전 조건 **100.0% (30/30)** 달성 (바닥 밀착 `56.7%` 대비 `+43.3%p`). `monitor_collision` 충돌 **0회** (`+0.25 rad`에서 최소 여유 `38.1 mm`).
   - **핵심 물리 발견**: `75°→50°` 전환 시 큐브가 `25°` 기울어 해제 직후 `+X`로 `+8.4 mm` 전도 이동 → **해제 전 `-6~-8 mm` X 오프셋 + `-a`(접근축 역방향) 후퇴** 결합 시 경계 마진이 `+2.8 mm → +9.74 mm`로 확대됨.
4. **Probe 0-C (`top_view` 가림 & `yaw` 오차, `exp/phase0-probe-c`)**:
   - 비차폐 기준선: 면적 `286.6 px`, 중심 오차 `1.11 mm`, `yaw` Std `0.86°` (최대 `2.55°`).
   - 직상방(`d_xy=0`)에서는 `z_ee=120 mm`에서도 이미 `50~73%` 심각 가림.
   - 수평 이격 스윕에서 **`ready` 자세 `(0.23, 0, 0.14)` 및 `d_xy ≥ 90 mm`**는 무가림(`XY 1.11 mm, yaw Std 0.86°`), `d_xy ≤ 60 mm`부터 오차 급등(`7.29~31.5 mm`) → **관측 래칭 규칙: `ready` 시 갱신 + 접근 중 `d_xy ≥ 90 mm AND mask_area ≥ 200 px`에서만 갱신, 진입 시 래칭**.

### 1.3 Phase 1: 6D 4-Step 스킬 RL (후보 C) vs 4D 대조군 (S05) 결과
- **최적 보상 모듈**: `/home/yangys/emb_wt/phase1-cand-c/phase1/reward.py` (5대 항: 4꼭짓점 경계 마진 + `cos(4·yaw)` + 닫힘 충격 완화 + 모니터 여유 + 충돌/밀림/L2, `O(1)` 스케일)
- **Actor 관측 (24D, 실물 센서 전용)**: 6축 엔코더 + FK TCP + 래칭 2D 큐브 `(x, y, cos4θ, sin4θ)` + 상대좌표 + 그리퍼 오차 + 래칭 플래그 + 단계 원핫 + 경과시간.
- **학습**: 2단계 커리큘럼 (`Stage 1 Clean 5k → Stage 2 DR 9k`, `UTD=1.0`, `BestDualEvalCallback`).

#### ① 개발 검증셋 (`Seed 100~129`, 30회 — Clean vs Sim-to-Real Stress)
*(Stress: `±5 mm` XY 바이어스 + `1 mm` 지터 + `±10°` yaw + `±30%` 마찰 + `±10%` 질량 + `50 ms` 제어 지연)*

| 모델 | 평가 | 2초 유지 성공률 | 경계 최소마진 평균 (최소) | 최종 `\|yaw_mod_90\|` | 완료 시간 | 충돌 | `monitor` 여유 |
|---|---|---:|---:|---:|---:|---:|---:|
| **6D ZeroAction Prior** | Clean / Stress | 100.0% / 100.0% | `+9.74` / `+6.61 mm` | `5.50°` / `11.79°` | `5.93 s` | 0.0% | `66.3 mm` |
| **CandC 6D SAC-Best** (`cand_c_sac_best.zip`) | **Clean** | **100.0% (30/30)** | **`+6.43 mm`** (`+1.35`) | **`5.59°`** | **`6.02 s`** | **0.0%** | `56.5 mm` |
| **CandC 6D SAC-Best** (`cand_c_sac_best.zip`) | **Stress** | **86.7% (26/30)** *(S2말기 93.3%)* | `+4.95 mm` (`-3.62`) | **`8.28°`** | **`6.01 s`** | **0.0%** | `54.9 mm` |
| **S05 4D ZeroAction** *(수평턱 고정)* | Clean / Stress | 96.7% / 70.0% | `+8.63` / `+4.06 mm` | `1.75°` / `4.53°` | `5.92 s` | 0.0% | `76.1 mm` |
| **S05 4D SAC-Best** (`s05_4d_sac_best.zip`) | **Clean / Stress** | 96.7% / **96.7%** | `+8.25` / `+7.42 mm` | `1.58°` / `1.71°` | `5.88 s` | 0.0% | `66.8 mm` |

#### ② 공식 최종 평가셋 (`Seed 0~9`, 10회, 명목 DR OFF, `SAC.load()` 재로딩)
| 모델 | 성공 횟수 | 시뮬 배점 | 경계 마진 평균 (최소) | 최종 `\|yaw\|` | 완료 시간 | 충돌 | 비고 |
|---|---:|---:|---:|---:|---:|---:|---|
| **S05 4D SAC-Best** | 7 / 10 (70%) | `7 / 10` | `+4.42 mm` (`-5.78`) | `2.63°` | `6.01 s` | 0/10 | **대각선 큐브 3개(`Seed 1, 6, 9`) 전부 실패** |
| **CandC 6D SAC-Best** | **10 / 10 (100%)** | **`10 / 10` (만점)** | **`+6.10 mm` (`+3.22`)** | **`5.42°`** | **`6.08 s`** | **0/10** | **10개 전량 통과, `monitor` 여유 `57.9 mm`** |

### 1.4 Phase 2: 6-DOF RL 학습 요인 4축 최적화 및 3-Seed 재현성 결과 (`Seed 100~129`)
상세 보고서: `/home/yangys/emb_wt/phase2-summary/docs/phase2_optimization_results.md` (브랜치 `exp/phase2-summary`, `6427fe8`)
- **최종 통합 레시피 (`CandC-Phase2-Final`)**: **`Asymmetric LayerNorm SAC`** — 축 1 우승 **`SAC + LayerNorm`**(Actor/Critic 은닉층 `LayerNorm`) + 축 2 우승 **`Asymmetric Critic`**(Actor 24D 실물 센서 전용 / Critic 24D+9D 특권상태) + `reward.py v1` + `batch=256, UTD=1, 2-Stage (Clean 5k @ 3e-4 → DR 9k @ 1.5e-4)`.
- **최종 최고 모델**: `/home/yangys/emb_wt/phase2-summary/models_rl/cand_c_phase2_best.zip` (Seed 777, `SAC.load()` 재로딩 및 24D Actor 격리 단위 테스트 `max_critic_sensitivity = 0.0` 통과).
- **채택/기각 요약**:
  - **채택**: 축 1 **`SAC + LayerNorm`**(Q-발산·랭크 붕괴 해소), 축 2 **`Asymmetric Critic`**(DR 부분 관측성 TD 분산 제거) — 두 직교 병목 해소로 강력한 시너지 입증.
  - **기각**: `TD3`(탐색 부족·수렴 불안정), 축 3 `UTD=2 / batch=512`(LayerNorm 미적용 시 Primacy Bias·마진/yaw 저하), 축 4 `reward_v2` 비선형 안전장벽(급격한 곡률로 Critic TD 분산 증폭).

#### 4축 통제 비교 및 3-Seed (`seed ∈ {42, 123, 777}`) 최종 결과 (`Seed 100~129`, 30회 × 3단계 스트레스)
*(Hard-Stress: `±7 mm` XY 바이어스 + `1.5 mm` 지터 + `±15°` yaw + `±40%` 마찰 + `±15%` 질량 + `80 ms` 지연 + `±1.0°` 관절 영점 오차)*

| 모델 / 브랜치 | Clean 성공 / 마진 (최소) / `\|yaw\|` | Standard-Stress 성공 / 마진 (최소) / `\|yaw\|` | Hard-Stress 성공 / 마진 (최소) / `\|yaw\|` | 판정 |
|---|---:|---:|---:|---|
| *(참고)* `ZeroAction-Prior` | 100.0% / `+9.74` (`+8.20`) / `5.50°` | 100.0% / `+6.61` (`+0.26`) / `11.79°` | 86.7% / `+5.35` (`-4.02`) / `13.20°` | 물리 Prior |
| **Phase 1 `CandC-SAC-Best`** *(기준선)* | 100.0% / `+6.43` (`+1.35`) / `5.59°` | 86.7% / `+4.95` (`-3.62`) / `8.28°` | 70.0% / `+4.83` (`-0.42`) / `7.49°` | 기준선 |
| **축 1-A `SAC + LayerNorm`** (`exp/phase2-algo`) | **100.0%** / **`+9.35`** (`+6.26`) / **`4.39°`** | **100.0%** / **`+7.95`** (`+2.76`) / `5.04°` | **90.0%** / `+6.12` (`-1.37`) / `5.30°` | **채택** |
| **축 1-B `TD3`** (`exp/phase2-algo`) | 90.0% / `+3.70` (`-5.58`) / `14.94°` | 83.3% / `+2.88` (`-10.13`) / `12.95°` | 63.3% / `+1.99` (`-11.28`) / `13.26°` | 기각 |
| **축 2 `Asymmetric AC SAC`** (`exp/phase2-asym`) | **100.0%** / `+8.11` (`+2.52`) / `5.28°` | **100.0%** / **`+8.09`** (`+3.43`) / **`4.01°`** | 83.3% / **`+6.82`** (`-0.98`) / **`4.69°`** | **채택** |
| **축 3 `Sched (B512/UTD2/Cos/3DR)`** (`exp/phase2-sched`) | 100.0% / `+6.21` (`+1.02`) / `8.74°` | 90.0% / `+4.76` (`-0.91`) / `7.86°` | 73.3% / `+3.98` (`-4.14`) / `7.60°` | 기각 |
| **축 4 `Barrier (reward_v2)`** (`exp/phase2-barrier`) | 100.0% / `+5.68` (`+1.79`) / `10.71°` | 93.3% / `+3.04` (`-26.70`) / `14.83°` | 83.3% / `+3.12` (`-6.28`) / `12.00°` | 기각 |
| **통합 `CandC-Phase2-Final` (3-Seed 평균±표준편차)** | **100.0% ± 0.0%** / **`+9.38 ± 0.12`** (`+5.15`) / **`4.19 ± 0.61°`** | **100.0% ± 0.0%** / **`+8.08 ± 0.25`** (`+3.93`) / **`4.44 ± 0.42°`** | **95.6% ± 3.1%** / **`+6.51 ± 0.32`** (**`+0.88`**) / **`4.73 ± 0.38°`** | **최종 레시피** |
| **최고 `cand_c_phase2_best.zip` (Seed 777)** | **100.0%** / **`+9.55`** (**`+6.86`**) / `4.99°` | **100.0%** / **`+8.43`** (**`+5.51`**) / `4.87°` | **100.0%** / **`+6.95`** (**`+1.82`**) / **`4.50°`** | **최종 채택** |

- **Phase 1 대비 개선폭 (`cand_c_phase2_best.zip`)**: Standard-Stress **`+13.3%p`** (`86.7% → 100.0%`), Hard-Stress **`+30.0%p`** (`70.0% → 100.0%`), Clean/Stress/Hard 평균 마진 **`+3.12 / +3.48 / +2.12 mm`**, Stress/Hard `|yaw|` **`-3.41° / -2.99°`**, `monitor_collision` 충돌 **`0.0%`** (최소 여유 **`61.9~62.8 mm`**).
- **실물 배포 주의점**: Hard-Stress의 `±1.0°` 관절 영점 오차 누적 시 Step 0 하강 중 고정턱 끝단의 작업면 미세 접촉(`26.7~30.0%`, Prior 동일)이 발생하므로 실물 SO-101 서보 영점은 `±0.5°` 이내로 캘리브레이션 권고.

### 1.5 최종 CPU 배포 브랜치(`release/6dof-cpu`) 및 6-Gate 6,258회 완벽성 검증 (`S등급`)
상세 리포트: `/home/yangys/emb_wt/release-6dof-cpu/outputs/cpu_perfection_verify/policy_perfection_report.md`
- **실행 환경**: `~/week12/.venv/bin/python` (`torch 2.9.1+cpu`, `numpy 1.26.4`, `mujoco 3.11.0`, CPU 4-워커, `OMP_NUM_THREADS=1`), 모델 `/home/yangys/emb_wt/release-6dof-cpu/models_rl/cand_c_phase2_best.zip`.
- **최종 판정**: **`S (정책 완벽)`** — S등급 필수 조건 10/10 전 항목 PASS, 전 구간 `monitor_hit = 0건`.
  - **Gate 1 (무결성·일치·안정성)**: 24D Actor 격리 `0.0` (`n=128`), CPU(`week12`) vs GPU(`lerobot`) 최대 행동 오차 **`6.26e-7`** (마진 차 `0.0039 mm`), 3회 반복 비트 일치(`0.0`), 포화율 `≤ 2.0%`, 연속 19D 야코비안 안정.
  - **Gate 2 (Clean MC 1,000회, `Seed 1000~1999`)**: **`1,000/1,000 (100.0%)`** (95% LCB **`99.63%`**), 마진 `+9.38 mm` (최악 **`+4.02 mm`**), 충돌 `0`.
  - **Gate 3 (3D 극단 격자 `7×7×18 = 882`)**: **`882/882 (100.0%)`**, 마진 `+9.36 mm` (최악 **`+3.32 mm`**), 충돌 `0`, IK 피치 클램프 `0/882`.
  - **Gate 4 (극단 코너 × Stress & RL vs Prior 페어 대조)**:
    - `Rand-Std (300)`: **RL `99.67%` (`+8.45 mm`, `|yaw| 4.65°`)** vs Prior `95.0%` (`+5.67 mm`, `12.76°`) → **`+4.67%p / +2.78 mm / -8.11°`**
    - `Rand-Hard (300)`: **RL `96.67%` (`+6.25 mm`, `|yaw| 4.70°`)** vs Prior `83.67%` (`+4.19 mm`, `13.03°`) → **`+13.00%p / +2.06 mm / -8.33°`**
    - `극단 12배치 × Std-Stress (180)`: **`100.0%`**, `극단 12배치 × 8방위 5mm (96)`: **`100.0%`**, `극단 12배치 × Hard-Stress (180)`: **`93.3%`** (Prior `86.1%`).
  - **Gate 5 (7축 1,560회 + 5종 OOD 630회 = 2,190회)**: 100% 보장 안전 운용 한계 — XY 바이어스 `±11 mm`, 지터 `σ=3 mm`, yaw `±40°`, 마찰 `0.3~1.8×`(턱 단독 `0.4×`), 질량 `0.5~3.0×`, 지연 `200 ms`, 크기 `24~26 mm`, 토크 `≥ 55%`, 게인 `0.8~1.2×`, 바닥 `-2~+1 mm` (충돌 0%), 팔 영점 `±0.75°` (권장 `±0.5°`), 그리퍼 영점 `±1.5°` (`±3.0°`에서 `86.7%`).
  - **Gate 6 (실제 `top_view` EGL 비전 60회 & 공식 `Seed 0~9`)**: 명목 비전 **`30/30 (100%)`**, 조명 `±20%`+노이즈 `σ=8` 비전 **`30/30 (100%)`** (`cv2.MORPH_OPEN(3×3)` + 최대 컨투어 필수 확인), 공식 `Seed 0~9` **`10/10`** (`+9.24 mm`, min `+7.88 mm`, **GPU 공식 결과와 `0.00 mm` 완전 일치**).

### 1.6 실물 ROS 2 배포 파이프라인 (`real_deploy/`, `feat/real-ros2-deploy` → `main` 머지 완료)
- **구현 모듈**: `real_deploy/{homography_calib.py, hybrid_vision.py, policy_controller.py, ros2_node.py}`, `real_deploy/config/{real_deploy.yaml, homography.yaml}`, `real_deploy/scripts/{setup_ros2_py310_env.sh, preflight_ros2_check.py}`, `docs/{lab410_field_runbook.md, COMMANDS_QUICKREF.md}`.
- **핵심 검증 결과 (`tests/test_real_deploy.py`, `tests/test_ros2_adapter.py`)**:
  - 24D 관측 1:1 동치 `max_obs_diff = 0.0`, `max_act_diff = 0.0`.
  - 16:9→4:3(`640×480`) 스트레치 호모그래피·컨투어 미터 선투영 `minAreaRect`: 평균 XY **`1.487 mm`**, 평균 `|yaw|` **`0.721°`**.
  - PC 폐루프(`Seed 100~129`, 조명 `±20%`+노이즈 `σ=8`+지연 `50 ms`): **`arm_driver` `30/30 (100%, 9.15 s, +8.45 mm)`**, **`arm_io` `30/30 (100%, 22.11 s, +6.83 mm)`**, 충돌 `0`.
  - 빈 그립 자율 재파지(Step 1 직전 큐브 `15 mm` 강제 이동): **3/3 통과** (`retries=1`, `13.9~16.1 s`, 2초 유지 성공).
  - ROS 2 Humble(Python 3.10 + `numpy==1.26.4`) 크로스-파이썬 `load_policy_cpu()` 하드닝 및 Mock ROS 2 계약/워치독/`--dry-run` 테스트 전 항목 PASS.

---

## 2. 다음 진행 단계 (현장 실물 연동 및 최종 제출)

1. **410호 실습실 SO-101 현장 캘리브레이션 및 모의시험 (배점 30점, 12/3~12/19)**:
   - `setup_ros2_py310_env.sh` + `preflight_ros2_check.py` → Week 9 `real_sim_comparator` 영점(`팔 ±0.5°`, `그리퍼 ±1.5°`) 보정 → 체커 9점 호모그래피(`< 2.0 mm`) → `--dry-run` → `--real --driver arm_io` 저속 1회 → 빈 그립 재파지 → 4회 연속 모의시험 (`docs/COMMANDS_QUICKREF.md`, `docs/lab410_field_runbook.md` 참조).
   - *(선택)* 실물 테스트 중 서보 영점/그리퍼 오차(`±3°`)·바닥 편차(`+2 mm`)가 크면 확장 DR 파인튜닝(Phase 3) 후 6-Gate 비교 교체.
2. **최종 보고서 PDF 작성 (배점 40점)**:
   - `Phase 0~2` + `6-Gate S등급 검증(Prior vs SAC 순이득 포함)` + `실물 연동/문제 해결 기록` + 팀 정보(분반·배정 색상·기여표) 반영.
3. **최종 제출물 3종 패키징 및 12/21(월) 검사 리허설**:
   - ① 소스코드·최종 모델·실행 설정 압축파일, ② 최종 보고서 PDF, ③ `Seed 0~9` 10회 무편집·무배속 시뮬레이션 영상 1개.

---

## 3. Git Worktree 및 브랜치 현황

```text
/home/yangys/emb                        HEAD [main]                     # 메인 통합 브랜치 (Phase 0~2 + CPU 6-Gate S등급 + real_deploy 통합 완료)
/home/yangys/emb_wt/probe-0a            39f4899 [exp/phase0-probe-a]    # Phase 0-A: pitch & wrist_roll 파지
/home/yangys/emb_wt/probe-0b            399eb47 [exp/phase0-probe-b]    # Phase 0-B: 연속 그리퍼 & 소프트-드롭
/home/yangys/emb_wt/probe-0c            30b0225 [exp/phase0-probe-c]    # Phase 0-C: top_view EGL 가림 & yaw 오차
/home/yangys/emb_wt/phase0-summary      3caee37 [exp/phase0-summary]    # Phase 0 통합 보고서
/home/yangys/emb_wt/phase1-cand-c       6ae56dc [exp/phase1-cand-c]     # Phase 1: 6D 후보 C + reward.py + cand_c_sac_best.zip (10/10)
/home/yangys/emb_wt/phase1-ablation-4d  ee087ed [exp/phase1-ablation-4d]# Phase 1: 4D 대조군 S05 (7/10) + Seed 0~9 공식 평가 기록
/home/yangys/emb_wt/phase2-algo         93ce34a [exp/phase2-algo]       # Phase 2 축 1: SAC+LayerNorm (채택) vs TD3 (기각)
/home/yangys/emb_wt/phase2-asym         23d7d6d [exp/phase2-asym]       # Phase 2 축 2: Asymmetric AC SAC 24D/33D (채택)
/home/yangys/emb_wt/phase2-sched        8e378c6 [exp/phase2-sched]      # Phase 2 축 3: Batch512/UTD2/CosineLR/3-Stage DR (기각)
/home/yangys/emb_wt/phase2-barrier      4e5b5a7 [exp/phase2-barrier]    # Phase 2 축 4: reward_v2 비선형 안전장벽 (기각)
/home/yangys/emb_wt/phase2-summary      6427fe8 [exp/phase2-summary]    # Phase 2 통합: Asymmetric LayerNorm SAC 3-Seed + cand_c_phase2_best.zip
/home/yangys/emb_wt/release-6dof-final  6ccc634 [release/6dof-final]    # 최종 제출 패키징 (GPU/공식 Seed 0~9 10/10 + 영상)
/home/yangys/emb_wt/release-6dof-cpu    3360d2e [release/6dof-cpu]      # 100% CPU 휴대용 최종 브랜치 (week12/.venv, 6-Gate S등급)
/home/yangys/emb_wt/real-ros2-deploy    262c6c0 [feat/real-ros2-deploy] # 실물 ROS 2 배포 파이프라인 + Python 3.10 호환 + QuickRef (main 머지 완료)
```

### 절대 준수 제약 (전 세션 공통)
1. `models/` 원본 로봇·충돌 메쉬(`robot.xml`, `physicai_arm.xml`, `assets/`) 절대 수정 금지.
2. 최종 평가 시드 **`Seed 0~9`는 탐색·튜닝·비교 선정에 절대 사용 금지** (개발 검증은 `Seed 100~129`, 학습은 `seed ≥ 10000` 사용).
3. 메인 작업 디렉터리(`/home/yangys/emb`, `test1`)는 직접 오염시키지 않고 모든 실험은 `/home/yangys/emb_wt/` 하위 독립 worktree 브랜치에서 수행.

---

## 4. 텀프로젝트 핵심 규정 (`TERM_PROJECT.pdf` 요약)

### 일정 및 성적 반영
- **반영 비율**: 전체 성적의 20% (2~3인 팀)
- **점수 공식**: `개인 원점수(팀 공통 최대 80 + 개인 최대 20) × Task 환산계수` (Advanced = **`×1.00`**)
- **최종 텀프로젝트 검사**: **`2026-12-21(월)`** (실물 4회 시험, 제출물 확인, 개인 질의응답)
- **410호 실습실 개방**: 12/3~12/19 (낮 12:00~), 분반별 목·금·토 순환 배정, 사용 전 조 대표가 조교에게 PLATO 쪽지 사전 보고 필수.

### Advanced 공통 시작·성공 조건 (변경 불가)
- **큐브**: `25 × 25 × 25 mm`, 질량 `11 g`, 작업면 `z = -0.004850 m`
- **스폰 범위**: `X ∈ [0.270, 0.330] m`, `Y ∈ [-0.060, 0.060] m`, `yaw ∈ [-π, π]` (`base_link` 기준, 체커 한 칸 `60×60 mm`, 빨간 인쇄 기준점 `(0.270, 0.000)`)
- **목표 영역**: `(0.390, 0.000) m` 중심 **`50 × 50 mm` 고정 정사각형** (`X ∈ [0.365, 0.415]`, `Y ∈ [-0.025, +0.025]`)
- **성공 조건**: 빈 그리퍼 비접촉 준비 자세 → 집기 → **밑면을 작업면에서 들어 올리기** → 운반 → 놓기 → **그리퍼 완전 해제** → **밑면 전체**가 목표 정사각형 안에서 **2.0초 이상 유지** (총 **물리 시간 `30.0초` 이내**, 밀기·잡은 채 맞춤 불인정)
- **RL 필수**: 정책 모델 로딩 → 추론 → 로봇 명령 연결이 코드·재실행·질의응답으로 확인 가능해야 함.

### 평가 배점 & 최종 제출물 (3종)
- **팀 공통 80점**: 시뮬레이션 **10점**(`Seed 0~9`, `8~10회 = 만점`) + 실물 수행 정성 **30점**(4회 중 상위 3회 합산; 완성도 5 + 안정성 3 + 관측/제어 대응 2) + 보고서 **40점**(설계 적절성 20 + 비교실험 10 + 문제 해결·분석 10).
- **개인 20점**: 구현·실험 산출물(8), 문제 해결·협업(6), 시스템 이해·질의응답(6).
- **제출물**: ① 소스코드·최종 정책 모델·실행 설정 압축파일, ② 최종 보고서 PDF, ③ 최종 정책 10회(`Seed 0~9`) 무편집·무배속 시뮬레이션 영상 1개.

---

## 5. 수업 자료(`docs/lecture` Week 1~12) 기반 실물 시스템 사양

### 5.1 분산 통신 (PC/WSL2 ↔ Jetson, Week 4 & 9)
- **역할 분리**: **Jetson**이 `/dev/ttyACM0`(1 Mbps)과 Top Camera(CSI)를 독점 제어, **PC(WSL2, `networkingMode=mirrored`)**가 DDS로 관측 수신·정책 추론·`/joint_targets` 발행.
- **필수 DDS 변수(양쪽 일치)**: `ROS_DOMAIN_ID=<조 번호>`, `ROS_LOCALHOST_ONLY=0`, `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`. (`/dev/ttyACM0`은 단일 드라이버 노드만 점유)

### 5.2 하드웨어 드라이버 & 관절 사양 (Week 5, 6, 9)
- **STS3215 (`joints.yaml`)**: ID `1..6`(`shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`), `4096 ticks/rev`, `center=2048`, `sign=+1`, `zero_offset_rad=0.0`(기기별 보정).
- **`limit_rad` 100% 일치**: `[-1.91986, 1.91986], [-1.74533, 1.74533], [-1.69, 1.69], [-1.65806, 1.65806], [-2.74385, 2.84121], [-0.174533, 1.74533]` (MuJoCo `robot.xml`·`SO101AnalyticalIK`와 완전 일치).
- **드라이버 비교**:
  - **Week 9 `arm_io`**: `/real/joint_states`(20 Hz), `/joint_targets`(30 Hz), `/robot/set_torque`(SetBool, `enable_torque_at_current_pose()` 안전 토크 ON), **`max_vel_rad_s = 0.35/0.35/0.35/0.45/0.55/0.60`** (느림 → `min_jerk` 구간 시간 확대(총 10~14초) 또는 `max_vel` `0.8~1.2 rad/s` 상향 필요).
  - **Week 6 `arm_driver`**: `/joint_states`(50 Hz), `/joint_targets`(100 Hz, 6축 전체 필수, `300 ms` 타임아웃), `/safety/torque_enable`(Bool), **`max_vel_rad_s = 1.0/1.0/1.0/1.5/2.0/2.0`**.

### 5.3 Top Camera & 비전 주의사항 (Week 7, Week 9 §3.4)
- **스트레치 왜곡 & 기기 편차**: `top_camera_publisher`가 CSI `1920×1080` → **`640×480`(16:9→4:3 비등방 스트레치)**로 `/top_cam`(20 Hz, `bgr8`, `qos_profile_sensor_data`) 발행 + 장비별 빨간점 픽셀 오차 존재 → **당일 작업판 체커 교차점(빨간점 `(0.270, 0.000)`) 기반 호모그래피 필수**. `yaw`도 `minAreaRect` 4꼭짓점을 **먼저 호모그래피로 미터 좌표 `(X, Y)` 투영 후** 에지 각도 계산해야 스트레치 왜곡 소거.
- **YOLO Pose + HSV 하이브리드**: Week 7 YOLO(`/vision/<class>/pixel, detected, bbox`)는 AABB 중심만 주고 **`yaw` 미제공** → **YOLO로 큐브 ROI(bbox) 검출 → ROI 내 HSV + `MORPH_OPEN(3×3)` + 최대 컨투어 `minAreaRect` → 호모그래피 투영**으로 `(x, y, yaw)` 추출 (백업: 작업판 마스크 + HSV).

### 5.4 410호 현장 점검 절차 (Week 9 `real_sim_comparator`)
1. `arm_io` + `mujoco_ros_bridge` + `real_sim_comparator`로 실제 서보 응답·지연 측정 및 `joints.yaml` `zero_offset_rad` 보정(**팔 `±0.5°`, 그리퍼 `±1.5°` 이내**).
2. 체커 교차점 호모그래피 저장 → 토크 ON 저속 검증 → RL 4-Step 폐루프 + 빈 그립 자율 재파지 검증.
