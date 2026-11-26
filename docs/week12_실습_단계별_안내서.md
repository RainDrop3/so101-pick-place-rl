# \[12주차\] 무작위 배치와 조별 보상 설계 — 단계별 실습 안내서 (실습실 진행용)

> 이 문서는 **TODO 1\~6이 이미 완성된 코드**를 실습실 PC(WSL Ubuntu 기준, 오류 시 Windows PowerShell 대체 절차 포함)에서 순서대로 실행하고, **7절 결과 기록·캡처·조교 검사·종료 및 자리 정리**까지 한 번에 끝낼 수 있도록 정리한 단일 안내서입니다.

---

## 0\. 사전 준비: 완성된 파일 확인 및 실습실 PC로 옮기기

이미 다음 3개 파일의 **TODO 1\~6이 모두 완성**되어 있습니다.

| 파일 경로 (`source_code/` 기준) | 완성된 TODO |
| :---- | :---- |
| `week12_sac/reward.py` | **TODO 1**: 행동 전후 좌표 기반 6개 항목 보상 함수 (`week12_reward`) |
| `week12_sac/train.py` | **TODO 2\~4**: `SAC(...)` 생성, `model.learn(...)` 학습, `model.save(...)` 최종 정책 저장 |
| `week12_sac/evaluate.py` | **TODO 5\~6**: `SAC.load(..., device="cpu")` 로드, `model.predict(..., deterministic=True)` 행동 예측 |

### 실습실 PC 배치 방법

1. `12주차 제공파일/source_code/` 폴더 **안의 내용 전체**를 실습실 PC(WSL Ubuntu)의 `~/week12/sac_lab/` 아래로 복사합니다.  
   - 반드시 `models/` 폴더 전체(`push_scene.xml`, `physicai_arm.xml`, `robot.xml`, `assets/` 포함)와 완성된 `week12_sac/` 폴더, `config.yaml`, `requirements.txt`, `run_on_cpu.py`가 모두 들어가야 합니다.  
2. 최종 폴더 구조가 아래와 같은지 확인합니다.

```
~/week12/
├── .venv/                           # 12주차에 가상환경을 둔 경우 (11주차 환경 재사용도 가능)
└── sac_lab/
    ├── config.yaml
    ├── requirements.txt
    ├── run_on_cpu.py                # Windows CPU 고정 실행기 (오류 대응용)
    ├── models/
    │   ├── push_scene.xml
    │   ├── physicai_arm.xml
    │   ├── robot.xml
    │   └── assets/
    └── week12_sac/
        ├── env.py
        ├── observation.py
        ├── reward.py                # TODO 1 완료
        ├── train.py                 # TODO 2~4 완료
        ├── evaluate.py              # TODO 5~6 완료
        ├── inspect_environment.py
        ├── visualize.py
        └── visualization.py
```

---

## 1단계: 실습 폴더와 가상환경 준비 (WSL Ubuntu)

WSL Ubuntu 터미널을 열고 아래 **A(기존 환경 재사용)** 또는 **B(새 환경 생성)** 중 하나를 실행합니다.  
*(11주차와 12주차의 `requirements.txt`는 동일합니다.)*

### A. 기존 가상환경이 있는 경우 (권장)

```sh
mkdir -p ~/week12/sac_lab
# 12주차 환경 사용 시:
source ~/week12/.venv/bin/activate
# (11주차 환경을 재사용할 경우 위 줄 대신 아래 줄 사용)
# source ~/week11/.venv/bin/activate

export PYTHONDONTWRITEBYTECODE=1
cd ~/week12/sac_lab
python3 -m pip check
```

- `No broken requirements found.`가 나오면 **2단계**로 바로 넘어갑니다.

### B. 새 가상환경을 만들어야 하는 경우

```sh
mkdir -p ~/week12/sac_lab
cd ~/week12
python3 -m venv .venv
source .venv/bin/activatecd
export PYTHONDONTWRITEBYTECODE=1

cd ~/week12/sac_lab
python3 -m pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install --no-cache-dir -r requirements.txt
python3 -m pip check
```

ensurepip is not available 오류가 나면 sudo apt install python3-venv를 먼저 실행한 뒤 python3 \-m venv .venv부터 다시 실행합니다.

---

## 2단계: 초기 배치 확인

```sh
cd ~/week12/sac_lab
python3 -m week12_sac.inspect_environment --reset-only
python3 -m week12_sac.visualize
```

### 확인 포인트

1. 첫 번째 명령 출력에서 다음을 확인합니다.  
   - `Observation: Box(-1.0, 1.0, (38,), float32)` → 관측 형태 **`(38,)`**  
   - `Action: Box(-1.0, 1.0, (3,), float32)` → 행동 형태 **`(3,)`**  
   - `straight`, `diagonal_left`, `diagonal_right` 각각의 `green`, `blue` 좌표 출력  
2. 두 번째 명령 실행 시 **MuJoCo 자유 시점, Top camera, Front camera** 세 창이 열립니다.  
   - 키보드 \*\*`R`\*\*을 몇 번 눌러 두 큐브 위치·회전각이 매번 무작위로 바뀌는지 확인합니다.  
   - 확인 후 **`Q`** 또는 \*\*`Esc`\*\*로 창을 닫습니다.  
   - *(캡처 추천 1: 초기 배치 확인 터미널 출력 / Viewer 화면)*

---

## 3단계: 완성된 보상 설계 내용 숙지 (조교 설명용)

코드는 이미 완성되어 있으므로 수정할 필요는 없으며, **조교 검사 시 아래 내용을 그대로 설명**하면 됩니다.

### 3.1 유도할 행동 (한 문장)

> **로봇 손끝(`tip_xyz`)이 초록 큐브의 밀기 방향 뒤쪽 준비점(초록→파랑 방향의 반대쪽 2.0 cm 지점, 큐브 중심 높이)으로 먼저 접근한 뒤, 초록 큐브를 파랑 큐브 방향으로 직선으로 밀어 빠르게 접촉시키고 작업영역 이탈을 방지한다.**

### 3.2 보상 항목 및 계수 (`reward.py`)

| 항목 이름 (`terms` 키) | 수식 | 계수 | 설계 의도 |
| :---- | :---- | ----: | :---- |
| `approach_behind` | $15.0 \times (d_{\text{behind, before}} - d_{\text{behind, after}})$ | `15.0` | 손끝을 초록 큐브 뒤쪽 2.0 cm 준비점(큐브 높이)으로 유도 (1 cm 접근 시 \+0.15). 전후 차이(Potential difference)를 써서 제자리 진동/보상 해킹 방지 |
| `cube_progress` | $80.0 \times (d_{\text{cubes, before}} - d_{\text{cubes, after}})$ | `80.0` | 초록–파랑 큐브 중심 XY 거리를 줄이는 밀기 행동 강하게 보상 (1 cm 접근 시 \+0.80). 엉뚱한 옆 방향으로 밀면 감점 |
| `time_penalty` | $-0.02$ | `-0.02` | 매 Step 소량 감점으로 220 Step 시간 초과(지연/멈춤) 방지 |
| `action_penalty` | $-0.01\times \sum\limits_{}^{}{a}_{i}^{2}$ | `-0.01` | 과도한 급가속/불안정한 행동 억제 및 부드러운 궤적 유도 |
| `success_bonus` | `success == True` 시 $+25.0$ | `+25.0` | 두 큐브 물리 접촉 달성 시 명확한 최종 성공 보상 |
| `failure_penalty` | `failure == True` 시 $-10.0$ | `-10.0` | 큐브 작업영역·높이 이탈 실패 시 강한 패널티 |

(준비점 정의: \$\\mathbf{u} \= \\frac{\\mathbf{p}\_{\\text{blue}, xy} \- \\mathbf{p}\_{\\text{green}, xy}}{\\\|\\mathbf{p}\_{\\text{blue}, xy} \- \\mathbf{p}\_{\\text{green}, xy}\\\|}\$, \$\\mathbf{p}\_{\\text{behind}} \= \[\\mathbf{p}\_{\\text{green}, xy} \- 0.020\\,\\mathbf{u},\\; z\_{\\text{green}}\]\$)

### 3.3 한 Step 계산 예시 (조교 설명용)

#### 예시 A — 준비점으로 8 mm 접근하는 Step (큐브 정지 상태)

- 조건: `green = (0.300, 0.0, 0.008)`, `blue = (0.380, 0.0, 0.008)` → 뒤쪽 준비점 `behind = (0.280, 0.0, 0.008)`  
- 손끝이 `(0.230, 0.0, 0.008)` → `(0.238, 0.0, 0.008)`로 8 mm 이동 (`action = [1.0, 0.0, 0.0]`, `success=False`, `failure=False`)  
  - $d_{\text{behind}}$: `0.050 m` → `0.042 m` (8 mm 감소)  
  - $d_{\text{cubes}}$: `0.080 m` → `0.080 m` (변화 없음)  
- 항목별 점수:  
  - `approach_behind` \= `15.0 × (0.050 - 0.042)` \= **`+0.120`**  
  - `cube_progress` \= `80.0 × (0.080 - 0.080)` \= **`0.000`**  
  - `time_penalty` \= **`-0.020`**  
  - `action_penalty` \= `-0.01 × (1.0² + 0² + 0²)` \= **`-0.010`**  
  - `success_bonus` \= **`0.000`**, `failure_penalty` \= **`0.000`**  
- **총 보상 \= `+0.090`**

#### 예시 B — 뒤쪽에서 초록 큐브를 파랑 큐브 쪽으로 8 mm 미는 Step

- 조건: 손끝이 준비점에 붙은 채(`d_behind = 0.000 → 0.000`) 초록 큐브를 8 mm 밀어 두 큐브 거리가 `0.080 m → 0.072 m`로 감소 (`action = [1.0, 0.0, 0.0]`)  
- 항목별 점수:  
  - `approach_behind` \= **`0.000`**  
  - `cube_progress` \= `80.0 × (0.080 - 0.072)` \= **`+0.640`**  
  - `time_penalty` \= **`-0.020`**  
  - `action_penalty` \= **`-0.010`**  
  - `success_bonus` \= **`0.000`**, `failure_penalty` \= **`0.000`**  
- **총 보상 \= `+0.610`** *(이 Step에서 접촉에 성공하면 `+25.000`이 더해져 **`+25.610`**)*

---

## 4단계: 코드 문법·TODO 검사 및 보상·환경 API 확인

```sh
cd ~/week12/sac_lab

python3 - <<'PY'
from pathlib import Path
import ast

for path in Path("week12_sac").glob("*.py"):
    code = path.read_text(encoding="utf-8")
    ast.parse(code)
    assert "raise NotImplementedError" not in code, f"남은 TODO: {path}"
print("Source check OK")
PY

python3 -m week12_sac.inspect_environment
```

### 확인 포인트

- `Source check OK` 출력 확인  
- `Gymnasium API and reward sum OK` 출력 확인  
- `Reward terms:`에 `approach_behind`, `cube_progress`, `time_penalty`, `action_penalty`, `success_bonus`, `failure_penalty` 6개 항목과 합계(`Reward:`)가 정상 출력되는지 확인  
- **\[캡처 1\]** 위 두 명령이 모두 `OK`로 통과한 터미널 화면을 캡처해 둡니다.

---

## 5단계: 정책 학습

### 5.1 짧은 확인 학습 (5,200 Step Smoke Test)

처음 5,000 Step 동안 Replay Buffer를 채우고, 이후 200회 파라미터 갱신 및 저장/불러오기가 정상 동작하는지 확인합니다.

```sh
cd ~/week12/sac_lab

python3 -X faulthandler -u -m week12_sac.train --run-name smoke --steps 5200 --device cpu --threads 1

python3 - <<'PY'
import json
from pathlib import Path

run = Path("outputs/smoke")
metrics = json.loads((run / "metrics.json").read_text())
assert metrics["steps_completed"] == 5200
assert metrics["gradient_updates"] == 200
assert (run / "policy_final.zip").is_file()
print("Smoke OK: 5,200 Step, 200 updates, policy saved")
PY

python3 -m week12_sac.evaluate --run smoke --episodes-per-scenario 2
```

- `Smoke OK: 5,200 Step, 200 updates, policy saved`와 평가 요약이 정상 출력되면 통과입니다.  
- *(이미 `outputs/smoke` 폴더가 존재하면 `--run-name smoke_retry01`처럼 새 이름을 쓰고 위 검사/평가 명령에도 같은 이름을 넣습니다.)*  
- **\[캡처 2\]** `Smoke OK`와 2회 테스트 평가 출력 화면을 캡처해 둡니다.

---

### 5.2 조별 본 학습 (120,000 Step — 채점 대상)

> **중요**: 채점에는 \*\*120,000 Step을 완료한 실행의 `policy_final.zip`\*\*만 인정됩니다. (약 20\~30분 소요, CPU 기준)

```sh
cd ~/week12/sac_lab
python3 -X faulthandler -u -m week12_sac.train --run-name baseline --steps 120000 --device cpu --threads 1
```

### 진행 중 / 완료 후 확인 포인트

- 터미널에 5,000 Step마다 `Progress ... | elapsed ... | ETA ...`가 출력되고, 30,000 Step마다 `Validation step=...: success=...%`가 출력됩니다.  
- 학습이 끝나면 아래 파일이 `outputs/baseline/`에 생성되었는지 확인합니다.

| 결과 파일 | 내용 |
| :---- | :---- |
| `outputs/baseline/policy_final.zip` | **채점 대상** 최종 정책 (120,000 Step 완료) |
| `outputs/baseline/policy_best.zip` | 학습 중 30k마다 검증 최고 정책 |
| `outputs/baseline/metrics.json` | 완료 Step(`120000`), 갱신 횟수(`115000`), 실제 학습 시간 |
| `outputs/baseline/run_config.yaml` | 실행 설정(Seed, device, 하이퍼파라미터 등) |
| `outputs/baseline/reward_used.py` | 해당 실행에 사용된 보상 코드 사본 |
| `outputs/baseline/evaluations/history.csv` | 학습 중 30k/60k/90k/120k 검증 성공률 기록 |

- 학습 완료 직후 `metrics.json` 내용을 출력해 확인합니다.

```sh
cat outputs/baseline/metrics.json
```

- **\[캡처 3\]** 120,000 Step 학습 완료 로그 (`Saved: .../policy_final.zip`, `Training time: ...`) 및 `cat outputs/baseline/metrics.json` 출력 화면을 캡처합니다.

> **재시도 규칙**: 같은 이름(`baseline`)으로 다시 실행하면 기존 결과를 보호하기 위해 오류가 납니다. 재시도 시 `--run-name baseline_retry01`처럼 새 이름을 사용하고, 이후 6단계의 `--run`에도 같은 이름을 넣으세요.

---

## 6단계: 최종 100회 평가와 Viewer 확인

### 6.1 최종 100회 평가 (채점 기준)

```sh
cd ~/week12/sac_lab
python3 -m week12_sac.evaluate --run baseline
```

- 기본 설정(Seed `12000`, 결정론적 행동)으로 **직선(`straight`) 34회 \+ 왼쪽 대각선(`diagonal_left`) 33회 \+ 오른쪽 대각선(`diagonal_right`) 33회 \= 총 100회** 평가합니다.  
- **채점 점수**: 두 큐브가 접촉에 성공한 에피소드 **1회당 1점 (100점 만점)**.  
- 평가 결과 파일 확인:

```sh
cat outputs/baseline/evaluation_summary.json
```

- **\[캡처 4\]** `evaluate --run baseline` 터미널 출력 결과(배치별 성공률/성공 횟수/평균 Step/중심 거리) 및 `evaluation_summary.json` 내용을 캡처합니다.

### 6.2 Viewer로 학습된 정책 움직임 관찰

```sh
cd ~/week12/sac_lab
python3 -m week12_sac.visualize --run baseline
```

- 조작 키:  
  - **`R`**: 새 무작위 배치 시작  
  - **`Space`**: 일시정지 / 재개  
  - **`Q` 또는 `Esc`**: 종료  
- 특정 배치만 보고 싶을 때:

```sh
python3 -m week12_sac.visualize --run baseline --scenario straight
python3 -m week12_sac.visualize --run baseline --scenario diagonal_left
python3 -m week12_sac.visualize --run baseline --scenario diagonal_right
```

- **\[캡처 5\]** Viewer에서 로봇이 초록 큐브 뒤로 접근해 파랑 큐브 쪽으로 밀어 접촉시키는 장면(자유 시점 \+ Top/Front 카메라 창이 함께 보이도록)을 캡처합니다.

### 6.3 실패·시간 초과 배치 찾아서 재현하기 (관찰 기록용)

실패하거나 시간 초과가 발생한 에피소드가 있다면 아래 명령으로 CSV에서 바로 찾습니다.

```sh
python3 - <<'PY'
import csv
from pathlib import Path

rows = list(csv.DictReader(Path("outputs/baseline/evaluation_episodes.csv").open(encoding="utf-8")))
failed = [r for r in rows if r["success"] != "True"]
print(f"총 실패/시간초과: {len(failed)}건")
for r in failed[:10]:
    print(f"scenario={r['scenario']:15s} seed={r['seed']} failure={r['failure']} truncated={r['truncated']} reason={r['failure_reason']} steps={r['steps']} final_dist={float(r['final_distance_m']):.4f}m")
PY
```

- 출력된 `scenario`와 `seed`를 넣어 실패 장면을 그대로 재현하고 원인을 관찰합니다.

```sh
python3 -m week12_sac.visualize --run baseline --scenario <배치이름> --seed <시드번호>
# 예시: python3 -m week12_sac.visualize --run baseline --scenario diagonal_left --seed 13004
```

- **\[캡처 6\]** (실패 에피소드가 있는 경우) 실패 에피소드 목록 출력과 해당 배치 재현 Viewer 화면을 캡처해 관찰 내용과 연결합니다.

---

## 7단계: 결과 기록·캡처 체크리스트 & 종료·자리 정리

실습 안내서 **7절(결과 설명과 정리)** 및 **강의 슬라이드 16쪽(12주차 조교 검사)** 기준으로, 조교 검사 전 아래 항목을 빠짐없이 기록·캡처하고 정리합니다.

### 7.1 조교 검사 필수 확인 사항

- [ ] TODO 6곳 작성 완료 (`reward.py` 1개, `train.py` 3개, `evaluate.py` 2개)  
- [ ] 조별 보상 설계 의도, 항목·계수, 한 Step 계산 예시 설명 (3단계 내용 활용)  
- [ ] 120,000 Step 본 학습 완료 기록 확인 (`outputs/baseline/metrics.json`, `policy_final.zip`)  
- [ ] 100회 최종 평가 점수 확인 (`straight` 34 \+ `diagonal_left` 33 \+ `diagonal_right` 33, `policy_final.zip`, Seed 12000\)  
- [ ] Viewer에서 관찰한 행동(잘 되는 배치, 실패 배치와 원인) 설명

### 7.2 반드시 기록해야 하는 항목 (4가지 영역)

아래 표의 빈칸을 실습 결과에 맞춰 채워 기록합니다.

| 영역 | 기록 항목 | 확인할 파일 / 명령어 | 기록 내용 (예시 / 메모란) |
| :---- | :---- | :---- | :---- |
| **1\. 설계** | 장려할 행동 (1문장) | 본 문서 3.1절 | 손끝이 초록 큐브 뒤쪽 2.0 cm 준비점으로 접근 후 파랑 큐브 방향으로 밀어 빠르게 접촉 |
|  | 보상 항목·계수 | `outputs/baseline/reward_used.py` | `approach_behind(15.0)`, `cube_progress(80.0)`, `time_penalty(-0.02)`, `action_penalty(-0.01)`, `success_bonus(+25.0)`, `failure_penalty(-10.0)` |
|  | 한 Step 계산 예시 | 본 문서 3.3절 | 접근 Step `+0.090` / 밀기 Step `+0.610` / 성공 Step `+25.610` |
| **2\. 학습** | 실행 이름 (`run_name`) | `outputs/baseline/metrics.json` | 예: `baseline` |
|  | 학습 Seed | `outputs/baseline/run_config.yaml` | `12` |
|  | 완료 Step / 갱신 횟수 | `outputs/baseline/metrics.json` | `120000` Step / `115000` updates |
|  | 실제 학습 시간 | `outputs/baseline/metrics.json` (`training_seconds`) | `___분 ___초` |
| **3\. 평가** | `straight` 성공 횟수 | `outputs/baseline/evaluation_summary.json` | `___ / 34` |
|  | `diagonal_left` 성공 횟수 | `outputs/baseline/evaluation_summary.json` | `___ / 33` |
|  | `diagonal_right` 성공 횟수 | `outputs/baseline/evaluation_summary.json` | `___ / 33` |
|  | **총점 (overall 성공 횟수)** | `outputs/baseline/evaluation_summary.json` | **`___ / 100점`** |
|  | 성공 시 평균 Step | `evaluation_summary.json` (`mean_success_steps`) | 직선 `___` / 좌 `___` / 우 `___` / 전체 `___` |
|  | 이탈(`failures`) 및 시간 초과(`timeouts`) | `evaluation_summary.json` | 이탈 `___`회, 시간 초과 `___`회 |
| **4\. 관찰** | 잘 되는 배치 | Viewer 관찰 \+ 평가표 | 예: 직선 및 \_\_\_ 대각선 배치에서 뒤쪽 정렬 후 바로 접촉 |
|  | 실패한 배치와 눈에 띈 움직임 | 실패 CSV \+ Viewer 재현 | 예: `diagonal_left` Seed `_____`에서 손끝이 옆에서 멈춤 / 파랑 큐브 옆으로 지나감 등 |

> **한 번에 기록값 출력하는 편의 명령어** (복사해서 실행하면 2·3번 항목 숫자가 한꺼번에 출력됩니다):

```sh
python3 - <<'PY'
import json, yaml
from pathlib import Path

run = Path("outputs/baseline")
m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
cfg = yaml.safe_load((run / "run_config.yaml").read_text(encoding="utf-8"))
ev = json.loads((run / "evaluation_summary.json" if (run / "evaluation_summary.json").exists() else run / "evaluation_final" / "evaluation_summary.json").read_text(encoding="utf-8"))

sec = int(m["training_seconds"])
print(f"[학습] run={m['run_name']} | seed={cfg['effective']['seed']} | steps={m['steps_completed']} | updates={m['gradient_updates']} | time={sec//60}m {sec%60:02d}s")
print("[평가]")
for k in ("straight", "diagonal_left", "diagonal_right", "overall"):
    d = ev[k]
    ms = f"{d['mean_success_steps']:.1f}" if d["mean_success_steps"] is not None else "-"
    print(f"  {k:15s}: {d['successes']:2d}/{d['episodes']:3d} ({100*d['success_rate']:5.1f}%) | success_steps={ms} | fail={d['failures']} | timeout={d['timeouts']} | mean_dist={d['mean_final_distance_m']:.4f}m")
PY
```

### 7.3 반드시 캡처(스크린샷)해야 하는 항목 체크리스트

보고서/제출물/증빙을 위해 아래 6가지 화면을 순서대로 캡처해 저장하세요.

- [ ] **캡처 1 (4단계 — 코드 & 보상 API 검사)**: `Source check OK`와 `Gymnasium API and reward sum OK` 및 `Reward terms:`가 함께 보이는 터미널 화면  
- [ ] **캡처 2 (5.1단계 — Smoke 테스트 통과)**: `Smoke OK: 5,200 Step, 200 updates, policy saved` 출력 화면  
- [ ] **캡처 3 (5.2단계 — 본 학습 120,000 Step 완료)**: 최종 `Progress 120000/120000`, `Saved: .../policy_final.zip`, `Training time`, 그리고 `metrics.json` 출력 화면  
- [ ] **캡처 4 (6.1단계 — 최종 100회 평가 결과)**: `evaluate --run baseline` 출력(`straight`, `diagonal_left`, `diagonal_right`, `overall` 성공 횟수·평균 Step·거리) 및 위 요약 스크립트 출력 화면  
- [ ] **캡처 5 (6.2단계 — Viewer 성공 동작)**: MuJoCo 자유 시점 \+ Top camera \+ Front camera 3개 창이 보이면서 초록 큐브를 밀어 파랑 큐브와 접촉시키는 장면  
- [ ] **캡처 6 (6.3단계 — 실패/시간초과 배치 재현, 해당 시)**: 실패 에피소드 CSV 출력 \+ 해당 `--scenario`/`--seed`로 재현한 Viewer 화면 *(100/100 만점이면 대각선 성공 장면 1\~2장으로 대체)*

### 7.4 백업 및 종료·자리 정리

1. **결과물 백업 (USB / 클라우드 / Git 등)** — 다음 항목을 반드시 백업합니다.  
   - `~/week12/sac_lab/week12_sac/` (특히 `reward.py`, `train.py`, `evaluate.py`)  
   - `~/week12/sac_lab/outputs/baseline/` 전체 (`policy_final.zip`, `policy_best.zip`, `metrics.json`, `run_config.yaml`, `reward_used.py`, `evaluations/history.csv`, `evaluation_final/evaluation_summary.json`, `evaluation_final/evaluation_episodes.csv`)  
   - 캡처한 스크린샷 이미지 파일 전체  
2. **가상환경 종료**:

```sh
deactivate
```

3. **창 닫기 및 자리 정리**:  
   - 열려 있는 MuJoCo Viewer / OpenCV 카메라 창(`Q` 또는 `Esc`), 터미널, 에디터를 모두 종료합니다.  
   - 개인 계정(Git, 클라우드, 웹 브라우저 등) 로그아웃 및 USB 제거를 확인하고 자리를 정리합니다.

---

## 부록: 문제 발생 시 대응 (Segmentation fault / Windows CPU 고정 실행)

WSL에서 학습 도중 **`Segmentation fault`** 또는 \*\*`Windows fatal exception`\*\*으로 비정상 종료된 경우:

1. 터미널의 **마지막 `Progress`와 오류 호출 위치(faulthandler 로그)를 캡처/기록**하고, 기존 `outputs/` 폴더는 삭제하지 않고 그대로 보존합니다.  
2. **Windows PowerShell**을 열어 `source_code` 안의 내용(완성된 `reward.py`, `train.py`, `evaluate.py` 포함)을 `C:\lab\week12\sac_lab` 같은 영문 경로에 복사한 뒤 아래 순서대로 실행합니다.

```powershell
# 1. 작업 경로 및 Python 확인
$project = "C:\lab\week12\sac_lab"
$python  = "C:\lab\week12\.venv\Scripts\python.exe"
Set-Location -LiteralPath $project
Test-Path -LiteralPath .\run_on_cpu.py
Test-Path -LiteralPath .\config.yaml
Test-Path -LiteralPath $python

# (Windows .venv가 없을 때만 최초 1회 실행)
# py -3.11 -m venv "C:\lab\week12\.venv"
# & $python -m pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
# & $python -m pip install --no-cache-dir -r requirements.txt

# 2. CPU 코어 고정 및 새 실행 이름 지정
$env:PYTHONDONTWRITEBYTECODE = "1"
& $python -m pip check
$cpu = 23
$run = "baseline_retry01"

# 3. 코드·보상 검사
& $python -X faulthandler -u .\run_on_cpu.py --cpu-core $cpu --mode inspect

# 4. 5,200 Step 확인 학습 및 2회 평가
& $python -X faulthandler -u .\run_on_cpu.py --cpu-core $cpu --run-name "${run}_smoke" --steps 5200 --device cpu --threads 1
& $python -X faulthandler -u .\run_on_cpu.py --cpu-core $cpu --mode evaluate --run "${run}_smoke" --episodes-per-scenario 2

# 5. 120,000 Step 본 학습 → 100회 평가 → Viewer
& $python -X faulthandler -u .\run_on_cpu.py --cpu-core $cpu --run-name $run --steps 120000 --device cpu --threads 1
& $python -X faulthandler -u .\run_on_cpu.py --cpu-core $cpu --mode evaluate --run $run
& $python -X faulthandler -u .\run_on_cpu.py --cpu-core $cpu --mode visualize --run $run
```

&nbsp;

- 23번 코어가 허용되지 않는 PC라면 `--cpu-core $cpu` 옵션을 생략하면 사용 가능한 가장 큰 번호를 자동 선택합니다.  
- 문제가 반복되면 `$cpu`를 다른 허용 번호로, `$run`을 `baseline_retry02`처럼 새 이름으로 바꿔 다시 실행합니다.