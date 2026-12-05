# AGENTS.md

이 문서는 `friction-robust-throwing` 저장소에서 동작하는 AI 에이전트(**Antigravity**, **GitHub Copilot**)를 위한 작업 규칙입니다.  
모든 에이전트는 **공통 규칙**을 반드시 준수하며, 각 에이전트는 **자신에게 해당하는 전용 규칙**을 추가로 따릅니다.

---

## 1. 프로젝트 개요 및 구조

- **프로젝트 목적**: 마찰 변화에 강인한 로봇 투척(Sim2Real) 연구 및 제어 코드베이스
- **주요 의존성** (`requirements.txt`): `gymnasium`, `mujoco`, `stable-baselines3`, `numpy`, `pandas`, `scipy`, `matplotlib`, `python-can`, `rbpodo`
- **디렉터리 구조**:
  - `hardware/`: 실기 로봇팔(Rainbow Robotics, `rbpodo`) 및 엔드이펙터(AK60-6 V3 CAN 모터, `python-can`) 제어
    - `hardware/main_side_throw.py`: Tkinter GUI 진입점 (`ThrowSimulatorGUI`, `ThrowManager`)
    - `hardware/core/`: `throw_manager.py`, `state_manager.py`(`event_queue`, `shared_state`), `data_logger.py`
    - `hardware/config/`: `settings.py`(모터/로봇 기본 제원), `config_manager.py`, `user_settings.json`
    - `hardware/robot_arm/`, `hardware/end_effector/`, `hardware/ui/`
  - `sim/`: 투척 물리/궤적 시뮬레이션 및 강화학습
    - `sim/RL/`: `README.md`(연구 구조 안내), `multi_friction_env.py`(현실 제약 RB5-850E 환경), `ideal_throwing_env.py`(이상적 무제한 환경), `sota_algorithms.py`(`B-Spline CMA-ES`, `CVaR-Spline-RL`, `TQC`), `comprehensive_rl_study.py`, `full_benchmark_suite.py`, `visualize_policies_and_tcp.py`
    - `sim/RL/assets/`: MuJoCo 씬(`throw_scene_v2.xml`, `throw_scene_ideal.xml`) 및 로봇 URDF/메시
    - `sim/RL/models/`: 학습된 모델 체크포인트(`constrained_legacy_study/`, `full_benchmark/`)
    - `sim/RL/legacy_v1/`: 구버전 v1 RL 스크립트 참고 보관
    - `sim/results/`: 실험별 보고서, 그래프(`figures/`), 녹화 영상(`videos/`), 500 Hz TCP CSV(`tcp_trajectories/`), 정책(`policies/`), 원천 CSV(`raw_csv/`)
  - `data/`: 실기 실험 로그(`data/raw_logs/`) 및 플롯(`data/plots/`)
  - `documents/`: 액추에이터 매뉴얼 및 펌웨어(`AK-V3.ino` 등)
- **Git 브랜치**: `main`(컨트롤러 V1), `reinforcement-learning`(강화학습 개발), `robot-controller`(하드웨어 컨트롤러)

---

## 2. 공통 규칙 (Antigravity & GitHub Copilot 모두 적용)

### 2.1 언어 및 코드 일관성
- 사용자와의 모든 설명, 질문, 작업 요약은 **한국어**로 작성합니다.
- 기존 코드에 포함된 한국어 주석, docstring, UI 문구, 로그 메시지를 임의로 삭제하거나 영어로 덮어쓰지 않습니다.
- 기존 아키텍처와 패턴(예: `ThrowManager`와 `event_queue`/`shared_state` 기반 UI-제어기 분리, `MujocoThrowingEnv`의 Gymnasium API)을 존중하고, 요청 범위 내에서 스타일 일관성을 유지합니다.

### 2.2 수정 전 필수 확인 (Read-Before-Edit)
- 코드를 수정하기 전에 관련 소스 파일과 설정 파일(`requirements.txt`, `hardware/config/settings.py`, `hardware/config/config_manager.py`, 대상 시뮬레이션/환경 스크립트)을 먼저 읽어 실제 심볼명, 파라미터, 단위를 확인한 뒤 작업합니다.
- 읽지 않은 파일의 경로, 변수명, 설정값을 추측하여 작성하지 않습니다.

### 2.3 하드웨어 안전 규칙 (`hardware/`)
- `hardware/config/settings.py`의 모터 한계값(`P_MIN`/`P_MAX`, `V_MIN`/`V_MAX`, `T_MIN`/`T_MAX`, `Kp_MIN`/`Kp_MAX`, `Kd_MIN`/`Kd_MAX`, `MOTOR_ID`)과 기본 연결 정보(`DEFAULT_ROBOT_IP`, `DEFAULT_CAN_PORT`)를 사용자 요청 없이 변경하지 않습니다.
- `hardware/config/user_settings.json`의 실기 설정(`op_mode`, `robot_ip`, `can_port`, 속도/게인 등)을 임의로 수정하거나 커밋에 섞지 않습니다.
- 실기 장비 연결·구동이 포함된 스크립트(`hardware/main_side_throw.py`, `hardware/test_can_motor.py`, `hardware/YZ_Throwing.py`, `hardware/basic_throw.py`, `hardware/log_arm_velocity.py` 등)는 **사용자의 명시적 승인 없이 실행하지 않습니다.**
- 제어 로직 수정 시 `stop_all()`, `stop_immediately()`, `disconnect_all()`, GUI 종료 안전장치(`on_closing`) 및 예외 처리 경로가 깨지지 않도록 반드시 보존합니다.

### 2.4 시뮬레이션·RL 데이터 및 모델 보호 (`sim/`, `data/`)
- `sim/RL/models/`의 현재 연구 학습 모델(`.zip`)과 `sim/results/`, `data/raw_logs/`, `data/plots/`의 기존 실험 결과 파일을 사용자 확인 없이 삭제하거나 동일 파일명으로 덮어쓰지 않습니다.
- 새로운 학습/실험 산출물을 저장할 때는 실행명 또는 타임스탬프로 경로를 구분합니다.
- `sim/RL/assets/`의 XML/URDF 모델이나 관절 제한·물리 파라미터를 수정할 때는 단위(SI/라디안 등)와 좌표계 일관성을 유지합니다.

### 2.5 Git 및 브랜치 안전 규칙
- 작업 목적에 맞는 브랜치(`reinforcement-learning`, `robot-controller` 등)에서 작업하며, `main` 브랜치에 직접 커밋·푸시하지 않습니다.
- `git push --force`, `git reset --hard`, `git clean -fd`, 브랜치 삭제 등 되돌릴 수 없는 Git 작업은 **반드시 사전에 사용자에게 영향 범위를 설명하고 승인을 받은 후** 실행합니다.

---

## 3. Antigravity 전용 규칙

> 아래 규칙은 **Antigravity** 에이전트가 작업을 수행할 때만 적용됩니다.

- **주 담당 영역**:
  - 여러 파일에 걸친 구조 설계 및 기능 구현
  - `sim/` 및 `sim/RL/` 시뮬레이션·평가·분석 스크립트 실행 및 디버깅
  - 패키지 의존성 점검 및 Git 브랜치/동기화 관리
- **실행 기반 검증**:
  - 시뮬레이션/RL/유틸리티 코드 수정 후에는 가능한 범위에서 직접 스크립트 또는 검증 명령을 실행해 동작을 확인하고, 실제로 관찰한 출력·에러·수치만 보고합니다.
  - 단, 실기 하드웨어 스크립트 실행, 수 분 이상 걸리는 장시간 PPO 학습, `requirements.txt`/환경 패키지 변경 전에는 사용자에게 먼저 확인합니다.
- **변경 보고**:
  - 작업 완료 시 수정한 파일 목록, 검증 방법(실행 명령 및 결과), 남은 주의사항을 간결하게 보고합니다.

---

## 4. GitHub Copilot 전용 규칙

> 아래 규칙은 **GitHub Copilot**이 에디터에서 코드를 제안·수정할 때만 적용됩니다.

- **주 담당 영역**:
  - VS Code 등 에디터 내 빠른 코드 작성, 인라인 자동완성, 단일 파일 또는 소규모 함수 단위 수정 및 리팩터링
  - 기존 모듈 내부의 버그 수정, 타입 힌트/주석 보강, 소규모 보조 함수 작성
- **최소 범위 수정 (Minimal & Scoped Edits)**:
  - 사용자가 지정한 파일과 요청 범위 밖의 파일을 임의로 수정하지 않습니다.
  - 요청하지 않은 새 파일 생성, 대규모 디렉터리 개편, 과도한 추상화/리팩터링을 자의적으로 수행하지 않습니다.
  - 멀티파일 구조 변경이나 브랜치/Git 작업이 필요한 경우 직접 실행하려 하지 말고 작업 방향만 제안합니다.
- **추측 금지 및 질문 우선**:
  - 제어 게인/한계값(`settings.py`, `user_settings.json`), MuJoCo 좌표계, 보상 함수 의도 등 요구사항이 모호할 때는 임의로 가정해 코드를 채우지 말고 사용자에게 먼저 확인 질문을 합니다.
  - 직접 실행하지 않은 코드의 실행 결과를 단정해서 설명하지 않고, 확인이 필요한 부분을 명확히 구분해 안내합니다.
