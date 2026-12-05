# 마찰 강인 투척 강화학습 연구 가이드 (`sim/RL/`)

현재 진행 중인 시뮬레이션·강화학습 연구의 핵심 코드와 실험 결과 위치 안내입니다.

---

## 1. 보고서 및 결과 바로가기 (`sim/results/`)

| 번호 | 실험 / 보고서 | 바로가기 | 주요 내용 |
| :---: | :--- | :--- | :--- |
| **01** | **현실 제약 RL & 민감도 분석** | [variance_rl_study_report.md](../results/01_constrained_sensitivity/variance_rl_study_report.md) | RB5-850E 제약 하 `A2C/PPO/TD3/SAC` 비교, 마찰 샘플 개수($K$) 및 마찰 폭($\Delta\mu$) 민감도 |
| **02-A** | **18개 정책 종합 벤치마크 (11종 + SOTA 6종 + 퇴화 1종)** | [full_11_and_sota_comparison_report.md](../results/02_full_benchmark_18_policies/full_11_and_sota_comparison_report.md) | 전체 구간, 0.1 슬라이스, 샘플 밀도($N=2,10,100$), Ideal vs Realistic 격차 및 낙하 해킹 해부 |
| **02-B** | **MuJoCo 투척 영상 & TCP 궤적 분석** | [tcp_and_video_visualization_report.md](../results/02_full_benchmark_18_policies/tcp_and_video_visualization_report.md) | 18개 정책 다중 마찰 녹화 GIF, 500 Hz TCP·모터 궤적 그래프, 수직항력 제하 메커니즘 해석 |

### 핵심 영상·그래프 빠른 열기
- **현실 RB5-850E 6종 비교 영상**: [GRID_1_Constrained_Comparison_2x3.gif](../results/02_full_benchmark_18_policies/videos/GRID_1_Constrained_Comparison_2x3.gif)
- **현실 최우수 vs Ideal 유효 vs 낙하 해킹 비교 영상**: [GRID_2_Ideal_vs_Hacking_vs_Realistic_2x3.gif](../results/02_full_benchmark_18_policies/videos/GRID_2_Ideal_vs_Hacking_vs_Realistic_2x3.gif)
- **전체 18개 정책 그래프 모음**: [02_full_benchmark_18_policies/figures/](../results/02_full_benchmark_18_policies/figures/)
- **전체 18개 정책 개별 녹화 영상**: [02_full_benchmark_18_policies/videos/](../results/02_full_benchmark_18_policies/videos/)
- **전체 18개 정책 500 Hz TCP CSV**: [02_full_benchmark_18_policies/tcp_trajectories/](../results/02_full_benchmark_18_policies/tcp_trajectories/)

---

## 2. 핵심 코드 구조 (`sim/RL/`)

```text
sim/
├── RL/
│   ├── README.md                       ← 현재 문서 (전체 안내)
│   ├── multi_friction_env.py           ← 현실 제약(RB5-850E) 동기 다중마찰 MuJoCo 환경
│   ├── ideal_throwing_env.py           ← 이상적(무제한) 동기 다중마찰 MuJoCo 환경
│   ├── sota_algorithms.py              ← SOTA 3종 (B-Spline CMA-ES, CVaR-Spline-RL, TQC)
│   ├── comprehensive_rl_study.py       ← 실험 01: 현실 제약 RL 4종 및 K / Δμ 민감도
│   ├── full_benchmark_suite.py         ← 실험 02: 18개 정책 학습 및 통합 매트릭스 평가
│   ├── visualize_policies_and_tcp.py   ← 실험 02: 500 Hz TCP 그래프 & MuJoCo 녹화
│   ├── assets/                         ← MuJoCo 씬 XML 및 로봇 URDF/메시
│   ├── models/                         ← 학습된 모델 체크포인트 (constrained_legacy_study, full_benchmark)
│   └── legacy_v1/                      ← 구버전 v1 코드 참고 보관 (데이터·모델 삭제됨)
└── results/
    ├── 01_constrained_sensitivity/     ← 보고서, figures/, policies/, raw_csv/
    └── 02_full_benchmark_18_policies/  ← 보고서 2종, figures/, videos/, tcp_trajectories/, policies/, raw_csv/
```

---

## 3. 자주 쓰는 실행 명령어 (재학습 없이 평가·시각화 재실행)

```powershell
# 18개 정책 전체 구간 / 0.1 슬라이스 / 샘플 밀도(N=2,10,100) 재평가 및 그래프 재생성
python -u sim/RL/full_benchmark_suite.py --stage eval_matrix

# 18개 정책 500 Hz TCP 궤적 그래프 및 MuJoCo 투척 영상 재녹화
python -u sim/RL/visualize_policies_and_tcp.py

# 그래프만 빠르게 재생성 (영상 녹화 건너뛰기)
python -u sim/RL/visualize_policies_and_tcp.py --skip-videos
```
