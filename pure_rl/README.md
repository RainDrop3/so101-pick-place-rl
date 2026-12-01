# pure_rl — 10 Hz 순수 SAC Pick-and-Place (Advanced)

0.10초마다 정책이 6차원 증분 명령 `(dx, dy, dz, dpitch, dq4, dgrip)`을 직접 출력하는 폐루프 강화학습 패키지입니다.
추론할 때 짜인 동작 순서(스크립트)는 전혀 쓰지 않습니다. 정책 출력이 0이면 로봇은 준비 자세에 그대로 멈추고 성공률은 0%입니다.
설계 근거는 `docs/pure_rl_10hz_design.md`에 있습니다. 레거시 디렉터리(`phase1/`, `phase2/`, `pick_place/`, `real_deploy/`)는 import하지 않습니다.

## 구조

| 파일 | 역할 |
|---|---|
| `config.yaml` | 모든 수치: 버전, 행동 스케일, 방패, 판정, 보상 계수, DR 프리셋, 커리큘럼, 학습 하이퍼파라미터 |
| `kinematics.py` | 과제 상수, 닫힌형 IK(`solve_nearest`)와 FK(`fk_tcp`, MuJoCo 대비 오차 2e-15 m) |
| `scene.py` | MuJoCo 접촉·큐브 형상·목표 마진·모니터 여유 계산 (`SceneMonitor`, `MonitorClearance`) |
| `judge.py` | 엄격 성공 판정: 인양 2연속, 밀기 리셋, 완전 해제, 비가림 후퇴 90 mm, 2.00초 유지, 30초 상한 |
| `shield.py` | 안전 방패: 범위 → 리드 제한 → pitch 우선 IK 투영 → 속도 제한 → 모니터 여유. 순수 numpy라 실물에서 재사용 가능 |
| `observation.py` | 66D Actor 관측(엔코더·FK·래칭 비전·명령·이전 행동·히스토리)과 비전 래칭. 순수 numpy라 실물에서 재사용 가능 |
| `reward.py` | 보상 v1.0: 잠재함수 Φ∈[0,6] 차분 + 마일스톤 + 품질 + 안전 + 평활화 + 종료 보상 |
| `env.py` | `PickPlace10HzEnv`: 50 서브스텝(보간 → 지연 → 속도 제한 → 영점 오차) + 판정 + 관측 + 보상 |
| `start_states.py` | 학습 전용 혼합 시작 상태(pre_grasp / grasped / above_target). 평가에는 쓰지 않음 |
| `policy.py` | 비대칭 LayerNorm SAC 정책. Actor는 66D만, Critic은 66D+특권 25D를 봄 |
| `train.py` | SAC 학습. DR 단계 커리큘럼, 시작 상태 혼합 감소, dev 시드 평가로 best 선정, 체크포인트·재개 |
| `evaluate.py`, `video.py` | dev(시드 100~129) / official(시드 0~9) 평가, 제출용 1.0배속 듀얼뷰 영상 |

## MDP 요약

- **제어 주기:** 10 Hz(스텝당 물리 50 × 2 ms), 최대 300스텝(30.0 s)
- **Action:** `Box(-1, 1, 6)`. 스텝당 최대 ±15 mm, ±8°(pitch), ±0.2 rad(wrist_roll, gripper)
- **Actor 관측 66D:** 실물에서 얻을 수 있는 값만 씀
  - 엔코더 6, 관절속도 6, FK(TCP) 3, pitch·접근 yaw 3, 명령 추종 오차 3, 그리퍼 명령 1
  - 래칭된 큐브 xy·yaw4 4, 상대좌표 6, 래칭 플래그 1, 이전 행동 6, 경과시간 1
  - 과거 2스텝 스냅샷 26
- **Critic 특권 관측 25D:** 큐브 실제 위치·속도·높이·마진·yaw, 접촉, 판정 상태, DR 파라미터, 영점 오차
- **보상 v1.0:** `4·(0.99·Φ' − Φ)` + 최초 인양 +2 / 인양 상실 −3 + 성공 +15와 안착 품질 − 충돌·모니터·밀림·방패·시간·행동 떨림 패널티

## 설치

```bash
# 학습 PC (Linux / WSL2, GPU): 기존 스크립트로 venv를 만든 뒤
pip install -r pure_rl/requirements.txt
```
```powershell
# Windows 노트북 (CPU, 테스트·스모크용)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r pure_rl\requirements.txt
```
`mujoco` 버전(3.11.0)은 두 PC에서 반드시 같아야 합니다. 버전이 다르면 접촉 결과가 달라질 수 있습니다.

## 실행

```bash
# 1) 테스트 (빠른 것만 / 전체)
python -m pytest tests/pure_rl -q -m "not slow"
python -m pytest tests/pure_rl -q

# 2) 학습: 개선안 A (시작 상태 커리큘럼 ON) → 비교군 B (OFF). 메모리 때문에 순차 실행
OMP_NUM_THREADS=1 python -m pure_rl.train --run-name A_mix --device cuda
OMP_NUM_THREADS=1 python -m pure_rl.train --run-name B_nomix --reset-mix off --device cuda
#    중단 후 이어서 학습
python -m pure_rl.train --resume outputs/pure_rl/A_mix
#    학습 곡선
tensorboard --logdir outputs/pure_rl

# 3) 개발 평가 (시드 100~129, Clean / Std-Stress / Hard-Stress) + 기준선
python -m pure_rl.evaluate dev --model outputs/pure_rl/A_mix/best_model.zip --modes clean,std_stress,hard_stress
python -m pure_rl.evaluate dev --model zero
python -m pure_rl.evaluate dev --model random

# 4) 공식 평가 (시드 0~9, 단 1회) + 제출 영상
MUJOCO_GL=egl python -m pure_rl.evaluate official --model outputs/pure_rl/A_mix/best_model.zip --video
```

산출물은 `outputs/pure_rl/<run>/`에 저장됩니다(`run_config.yaml`, `reward_used.py`, `tensorboard/`, `checkpoints/`, `evals/history.csv`, `best_model.zip`, `isolation_check.json`).

## 시드 규칙

- **학습:** `20000 + rank`
- **모델 선정·개발 평가:** 100~129
- **공식 평가:** 0~9. 개발 경로에서는 assert로 막아 두었고, 최종 선정이 끝난 뒤 한 번만 실행합니다.

## 설계서와 다른 점

1. **방패 리드 반경:** `max(30 mm, 현재 추종 오차)`로 바꿨습니다. 그래야 a=0일 때 명령이 절대 움직이지 않습니다.
2. **박스 클램프:** 현재 명령값을 포함하도록 넓혀서 적용합니다. 관절 보간 때문에 FK가 박스를 최대 약 2 mm 벗어날 수 있기 때문입니다.
3. **관측 저장 방식:** `Dict(actor=66, priv=25)`로 저장하고, critic 추출기에서 둘을 이어 붙여 91D로 만듭니다. 리플레이 메모리를 약 40% 절약합니다.
4. **이번 범위에서 제외한 것:** 데모 수집·혼합, BC 손실, 강체 그리퍼 관측 증강, 빈 그립 섭동. 학습은 순수 SAC + 시작 상태 커리큘럼입니다.
5. **실행 가능성 검증:** `tests/pure_rl/test_oracle_feasibility.py`에 웨이포인트 제어기가 있습니다. 테스트 전용이라 학습에 쓰지 않고 패키지에서 import하지도 않습니다. 10 Hz 행동 인터페이스만으로 과제를 풀 수 있고 판정·보상이 일관됨을 확인하는 용도이며, 시드 18개에서 모두 8.2~8.5초에 성공했습니다.
