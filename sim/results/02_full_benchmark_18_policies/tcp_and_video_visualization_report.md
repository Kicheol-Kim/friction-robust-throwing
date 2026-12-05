# MuJoCo 투척 시뮬레이션 녹화 및 TCP·모터 궤적 분석 보고서

전체 **18개 정책**(기준선 3종 + 현실 제약 레거시 RL 4종 + 이상적 레거시 RL 4종 + SOTA 6종 + 퇴화 진단 1종)에 대해 **5개 마찰계수($\mu = 0.10, 0.20, 0.30, 0.40, 0.50$) 동시 중첩 MuJoCo 슬로모션 영상**을 녹화하고, **500 Hz 실제 TCP 위치·속도 및 AK60 모터 각속도 궤적**을 추출·시각화했습니다.

---

## 1. MuJoCo 다중 마찰 투척 녹화 영상 요약

![MuJoCo Multi-Friction Throw Storyboard](figures/fig_video_storyboard_comparison.png)

> 각 영상에서는 동일한 오픈루프 로봇 궤적 위에 **5개 마찰계수 투사체**($\mu=0.1$ 시안 · $0.2$ 파랑 · $0.3$ 초록 · $0.4$ 주황 · $0.5$ 빨강)와 3D 포물선 궤적, 착지 원반, 그리고 **마젠타(분홍) TCP 이동 경로**를 동시에 렌더링했습니다.

### 1.1 핵심 2×3 동기 비교 영상 (발표·논문용)
- **현실 RB5-850E 6종 동시 비교**: [GRID_1_Constrained_Comparison_2x3.gif](videos/GRID_1_Constrained_Comparison_2x3.gif) (`Stationary`, `OptimBaseVel_Feasible_1mps`, `TD3`, `PPO`, `CVaR_SplineRL`, `CMAES_BSpline`)
- **현실 최우수 vs 이상적 유효 vs 낙하 해킹 6종 동시 비교**: [GRID_2_Ideal_vs_Hacking_vs_Realistic_2x3.gif](videos/GRID_2_Ideal_vs_Hacking_vs_Realistic_2x3.gif) (`PPO_Constrained`, `CVaR_SplineRL_Constrained`, `CMAES_BSpline_Ideal`, `PPO_Ideal`, `SAC_Ideal`, `TQC_Ideal`)

### 1.2 개별 정책 18종 전체 녹화 파일 (`videos/`)
- **기준선**: [Stationary.gif](videos/Stationary.gif), [OptimBaseVel_Feasible_1mps.gif](videos/OptimBaseVel_Feasible_1mps.gif), [OptimBaseVel_Ideal.gif](videos/OptimBaseVel_Ideal.gif)
- **현실 제약 RL/SOTA**: [PPO_Constrained.gif](videos/PPO_Constrained.gif), [CVaR_SplineRL_Constrained.gif](videos/CVaR_SplineRL_Constrained.gif), [CMAES_BSpline_Constrained.gif](videos/CMAES_BSpline_Constrained.gif), [A2C_Constrained.gif](videos/A2C_Constrained.gif), [TD3_Constrained.gif](videos/TD3_Constrained.gif), [SAC_Constrained.gif](videos/SAC_Constrained.gif), [TQC_Constrained.gif](videos/TQC_Constrained.gif)
- **이상적 RL/SOTA 및 퇴화 진단**: [CMAES_BSpline_Ideal.gif](videos/CMAES_BSpline_Ideal.gif), [CVaR_SplineRL_Ideal.gif](videos/CVaR_SplineRL_Ideal.gif), [PPO_Ideal.gif](videos/PPO_Ideal.gif), [A2C_Ideal.gif](videos/A2C_Ideal.gif), [TD3_Ideal.gif](videos/TD3_Ideal.gif), [SAC_Ideal.gif](videos/SAC_Ideal.gif), [TQC_Ideal.gif](videos/TQC_Ideal.gif), [PPO_Ideal_NoRange_Degenerate.gif](videos/PPO_Ideal_NoRange_Degenerate.gif)

---

## 2. TCP 궤적 분석에서 발견된 핵심 물리 메커니즘

### 2.1 현실 제약 RB5-850E TCP 및 모터 궤적 (9종)

![Constrained RB5-850E TCP and Motor Trajectories](figures/fig_tcp1_constrained_trajectories.png)

> [!IMPORTANT]
> **핵심 물리 발견 — RL/SOTA가 자발적으로 발견한 "수직 가속도 기반 수직항력 제하(Normal-Force Unloading)"**
> - 슈트(chute) 내부 쿨롱 마찰력은 $F_f = \mu N = \mu m (g + \ddot{z}_{\text{TCP}})$에 비례합니다.
> - 제자리 투척(`Stationary`, $\Delta Z = 0$)에서는 $\mu=0.1$이 `0.212 s`, $\mu=0.5$가 `0.392 s`에 이탈해 **이탈 시각 분산 폭이 `180 ms`**에 달합니다.
> - 반면 **`PPO_Constrained`와 `CVaR_SplineRL_Constrained`는 이탈 직전(`0.05–0.18 s`)에 TCP를 `-Z` 방향으로 `-150 mm`까지 급하강($v_z \approx -1.1\text{ m/s}$, $\ddot{z}_{\text{TCP}} < 0$)**시켜 슈트 바닥 수직항력 $N$을 순간적으로 크게 줄입니다.
> - 그 결과 $\mu=0.1 \to 0.5$ **이탈 시각 분산 폭이 `180 ms`에서 단 `32 ms`(`0.184–0.218 s`)로 5.6배 압축**되었으며, 남은 32 ms 미세 편차를 `(+X, +Y)` 곡선 스윕(`1.40–1.69 m/s`)과 이탈 순간 AK60 모터 감속(`7–8 rad/s`)으로 상쇄해 95.3~95.6% 분산 감소를 달성했습니다.

### 2.2 이상적(무제한) 환경 TCP 궤적 및 낙하 해킹 해부 (9종)

![Ideal Unconstrained TCP Trajectories and Hacking](figures/fig_tcp2_ideal_trajectories_and_hacking.png)

- **공통 `-Z` 급강하(Free-Fall Plunge)**: 이상적 정책 8종 모두가 초기 `0.12 s` 안에 바닥 하한(`z = 0.17 m`)까지 급강하하여 이탈 시각 폭을 **`2–22 ms`**까지 압축했습니다.
- **유효 투척 vs 낙하 해킹 분기**: `CMAES_BSpline_Ideal`, `PPO_Ideal`, `CVaR_SplineRL_Ideal`은 `+X` 전방으로 `2.7–5.1 m`를 `20–23 m/s`로 질주해 전방 `1.51–1.74 m` 투척을 수행하는 반면, `SAC_Ideal`, `TQC_Ideal`, `PPO_Ideal_NoRange`는 바닥 높이(`z = 0.17 m`)에서 `-X` 후방으로 급후퇴해 모든 물체를 발사기 시작점 바로 옆(`0.20–0.75 m`)에 수직 낙하시킵니다.

### 2.3 현실 서보 추종 성능 및 기구학적 격차 정량 비교

![Constrained vs Ideal Kinematic Gap and Servo Tracking](figures/fig_tcp3_constrained_vs_ideal_kinematic_gap.png)

- 전체 18개 정책의 500 Hz 원천 TCP CSV 및 요약표: [tcp_kinematics_summary.csv](tcp_trajectories/tcp_kinematics_summary.csv), 스크립트: [visualize_policies_and_tcp.py](../../RL/visualize_policies_and_tcp.py).
