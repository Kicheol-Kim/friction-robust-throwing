"""SOTA continuous-control & trajectory optimization algorithms (pure NumPy / PyTorch).

1. `run_bspline_cmaes`: Canonical CMA-ES (Hansen 2016) with full covariance matrix
   adaptation + evolution paths over C^2 cubic B-spline trajectory primitives.
2. `run_cvar_spline_rl`: Risk-sensitive Movement-Primitive Policy Gradient (NES /
   REINFORCE with optimal baseline) directly minimizing Spatial Variance + CVaR_0.25
   worst-case friction tail risk.
3. `train_tqc`: Truncated Quantile Critics (Kuznetsov et al., ICML 2020) — distributional
   off-policy SOTA successor to SAC/TD3 using an ensemble of quantile critics with
   top-k truncation, quantile Huber loss, and automatic entropy temperature tuning.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import time
from typing import Callable

import numpy as np
from scipy.interpolate import CubicSpline
import torch
import torch.nn as nn
import torch.nn.functional as F

from ideal_throwing_env import evaluate_ideal_trajectory
from multi_friction_env import evaluate_filtered_trajectory


def spline_from_theta(
    theta: np.ndarray, action_dim: int, n_knots: int, n_steps: int
) -> np.ndarray:
    knots = np.clip(theta, -1.0, 1.0).reshape(n_knots, action_dim)
    knot_t = np.linspace(0.0, 1.0, n_knots)
    step_t = np.linspace(0.0, 1.0, n_steps)
    cs = CubicSpline(knot_t, knots, axis=0, bc_type="natural")
    return np.clip(cs(step_t), -1.0, 1.0)


def _eval_spline_objective(args):
    (
        theta,
        env_kind,
        action_dim,
        n_knots,
        n_steps,
        frictions,
        range_band,
        enforce_range,
        cvar_alpha,
        cvar_weight,
    ) = args
    cmds = spline_from_theta(theta, action_dim, n_knots, n_steps)
    if env_kind == "ideal":
        df, _ = evaluate_ideal_trajectory(
            cmds, frictions, control_motor=(action_dim == 4), calibrate=False
        )
    else:
        df = evaluate_filtered_trajectory(
            cmds, frictions, control_motor=(action_dim == 4)
        )

    landed = df[df["landed"]]
    if len(landed) < len(frictions):
        return 10.0 + 5.0 * (1.0 - len(landed) / len(frictions)), 5.0, 5.0

    pts = landed[["x_land", "y_land"]].to_numpy(dtype=np.float64)
    centroid = pts.mean(axis=0)
    devs = np.linalg.norm(pts - centroid[None, :], axis=1)
    rms = float(np.sqrt(np.mean(devs**2)))
    max_r = float(np.max(devs))

    # Top-alpha worst friction tail (CVaR)
    k_tail = max(1, int(np.ceil(cvar_alpha * len(devs))))
    cvar = float(np.mean(np.sort(devs)[-k_tail:]))

    range_pen = 0.0
    if enforce_range:
        throw_dist = float(np.linalg.norm(centroid - np.array([0.0, -0.50])))
        r_min, r_max = range_band
        if throw_dist < r_min:
            range_pen += 5.0 * (r_min - throw_dist) + 10.0 * ((r_min - throw_dist) ** 2)
        elif throw_dist > r_max:
            range_pen += 5.0 * (throw_dist - r_max) + 10.0 * ((throw_dist - r_max) ** 2)
        if centroid[0] < 0.80:
            range_pen += 4.0 * (0.80 - centroid[0])

    smooth = float(np.mean(np.sum(np.diff(cmds, axis=0) ** 2, axis=1)))
    loss = rms + 0.25 * max_r + cvar_weight * cvar + range_pen + 0.015 * smooth
    return loss, rms, max_r


# =============================================================================
# 1. SOTA Derivative-Free Trajectory Optimization: Full CMA-ES over B-Splines
# =============================================================================
def run_bspline_cmaes(
    env_kind: str,
    mu_range: tuple[float, float] = (0.10, 0.50),
    n_mu: int = 9,
    n_knots: int = 5,
    n_steps: int = 18,
    action_dim: int = 4,
    n_generations: int = 55,
    pop_size: int = 24,
    n_workers: int = 8,
    range_band: tuple[float, float] = (1.40, 1.90),
    enforce_range: bool = True,
    seed: int = 42,
) -> tuple[np.ndarray, list[dict], float]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    dim = n_knots * action_dim
    lam = max(pop_size, 4 + int(3 * np.log(dim)))
    mu_eff_count = lam // 2

    raw_w = np.log(mu_eff_count + 0.5) - np.log(np.arange(1, mu_eff_count + 1))
    weights = raw_w / np.sum(raw_w)
    mu_eff = 1.0 / float(np.sum(weights**2))

    # Canonical Hansen (2016) CMA-ES adaptation parameters
    cc = (4.0 + mu_eff / dim) / (dim + 4.0 + 2.0 * mu_eff / dim)
    cs = (mu_eff + 2.0) / (dim + mu_eff + 5.0)
    c1 = 2.0 / ((dim + 1.3) ** 2 + mu_eff)
    cmu = min(
        1.0 - c1,
        2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((dim + 2.0) ** 2 + mu_eff),
    )
    damps = 1.0 + 2.0 * max(0.0, np.sqrt((mu_eff - 1.0) / (dim + 1.0)) - 1.0) + cs
    chi_n = np.sqrt(dim) * (1.0 - 1.0 / (4.0 * dim) + 1.0 / (21.0 * dim * dim))

    mean = np.zeros(dim, dtype=np.float64)
    sigma = 0.45
    pc = np.zeros(dim, dtype=np.float64)
    ps = np.zeros(dim, dtype=np.float64)
    B = np.eye(dim, dtype=np.float64)
    D = np.ones(dim, dtype=np.float64)
    C = np.eye(dim, dtype=np.float64)
    inv_sqrt_C = np.eye(dim, dtype=np.float64)

    train_frictions = np.linspace(mu_range[0], mu_range[1], n_mu)
    best_loss = float("inf")
    best_theta = mean.copy()
    history = []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for gen in range(1, n_generations + 1):
            z_samples = rng.standard_normal((lam, dim))
            y_samples = z_samples @ (B * D).T
            x_samples = mean[None, :] + sigma * y_samples
            x_clipped = np.clip(x_samples, -1.0, 1.0)

            tasks = [
                (
                    x_clipped[i],
                    env_kind,
                    action_dim,
                    n_knots,
                    n_steps,
                    train_frictions,
                    range_band,
                    enforce_range,
                    0.25,
                    0.20,
                )
                for i in range(lam)
            ]
            results = list(pool.map(_eval_spline_objective, tasks))
            losses = np.asarray([r[0] for r in results], dtype=np.float64)
            order = np.argsort(losses)

            if losses[order[0]] < best_loss:
                best_loss = float(losses[order[0]])
                best_theta = x_clipped[order[0]].copy()

            old_mean = mean.copy()
            elite_x = x_clipped[order[:mu_eff_count]]
            mean = np.sum(weights[:, None] * elite_x, axis=0)
            y_w = (mean - old_mean) / max(sigma, 1e-12)

            ps = (1.0 - cs) * ps + np.sqrt(cs * (2.0 - cs) * mu_eff) * (
                inv_sqrt_C @ y_w
            )
            hsig = float(
                np.linalg.norm(ps)
                / np.sqrt(max(1.0 - (1.0 - cs) ** (2 * gen), 1e-12))
                < (1.4 + 2.0 / (dim + 1.0)) * chi_n
            )
            pc = (1.0 - cc) * pc + hsig * np.sqrt(cc * (2.0 - cc) * mu_eff) * y_w

            artmp = (elite_x - old_mean[None, :]) / max(sigma, 1e-12)
            C = (
                (1.0 - c1 - cmu) * C
                + c1 * (np.outer(pc, pc) + (1.0 - hsig) * cc * (2.0 - cc) * C)
                + cmu * (artmp.T @ (weights[:, None] * artmp))
            )
            C = 0.5 * (C + C.T)
            sigma = float(
                np.clip(
                    sigma * np.exp((cs / damps) * (np.linalg.norm(ps) / chi_n - 1.0)),
                    0.01,
                    0.8,
                )
            )

            if gen % 2 == 0:
                eigvals, eigvecs = np.linalg.eigh(C)
                eigvals = np.maximum(eigvals, 1e-12)
                D = np.sqrt(eigvals)
                B = eigvecs
                inv_sqrt_C = B @ np.diag(1.0 / D) @ B.T

            gen_rms_mm = results[order[0]][1] * 1000.0
            gen_max_mm = results[order[0]][2] * 1000.0
            history.append(
                {
                    "gen": gen,
                    "evals": gen * lam,
                    "best_loss": best_loss,
                    "rms_mm": gen_rms_mm,
                    "max_mm": gen_max_mm,
                    "sigma": sigma,
                }
            )
            if gen % 10 == 0 or gen == 1 or gen == n_generations:
                print(
                    f"  [CMA-ES {env_kind}] gen={gen:02d}/{n_generations} "
                    f"loss={best_loss:.4f} rms={gen_rms_mm:.1f}mm max={gen_max_mm:.1f}mm sigma={sigma:.3f}",
                    flush=True,
                )

    best_cmds = spline_from_theta(best_theta, action_dim, n_knots, n_steps)
    return best_cmds, history, time.time() - t0


# =============================================================================
# 2. SOTA Risk-Sensitive Movement-Primitive Policy Gradient (CVaR-Spline-RL)
# =============================================================================
def run_cvar_spline_rl(
    env_kind: str,
    mu_range: tuple[float, float] = (0.10, 0.50),
    n_mu: int = 9,
    n_knots: int = 5,
    n_steps: int = 18,
    action_dim: int = 4,
    n_iters: int = 60,
    batch_size: int = 24,
    n_workers: int = 8,
    range_band: tuple[float, float] = (1.40, 1.90),
    enforce_range: bool = True,
    seed: int = 42,
) -> tuple[np.ndarray, list[dict], float]:
    """Episode-based Deep Movement-Primitive Policy Gradient (Antithetic NES + Adam)
    optimizing Spatial Variance + strong CVaR_0.25 worst-case tail risk.
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    dim = n_knots * action_dim
    half_b = max(4, batch_size // 2)

    mean_param = torch.zeros(dim, dtype=torch.float32, requires_grad=False)
    log_std_param = torch.full((dim,), -0.8, dtype=torch.float32, requires_grad=False)

    # Adam states for natural policy gradient over (mean, log_std)
    lr_mean, lr_std = 0.08, 0.03
    m_m = np.zeros(dim, dtype=np.float64)
    v_m = np.zeros(dim, dtype=np.float64)
    m_s = np.zeros(dim, dtype=np.float64)
    v_s = np.zeros(dim, dtype=np.float64)
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    mu_vec = mean_param.numpy().astype(np.float64)
    log_sig = log_std_param.numpy().astype(np.float64)
    train_frictions = np.linspace(mu_range[0], mu_range[1], n_mu)

    best_loss = float("inf")
    best_theta = mu_vec.copy()
    history = []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for it in range(1, n_iters + 1):
            sigma = np.exp(np.clip(log_sig, -3.5, -0.3))
            eps_half = rng.standard_normal((half_b, dim))
            eps_all = np.vstack([eps_half, -eps_half])  # Antithetic variates
            thetas = np.clip(mu_vec[None, :] + sigma[None, :] * eps_all, -1.0, 1.0)

            tasks = [
                (
                    thetas[i],
                    env_kind,
                    action_dim,
                    n_knots,
                    n_steps,
                    train_frictions,
                    range_band,
                    enforce_range,
                    0.25,
                    0.65,  # Strong CVaR tail-risk weight
                )
                for i in range(len(thetas))
            ]
            results = list(pool.map(_eval_spline_objective, tasks))
            losses = np.asarray([r[0] for r in results], dtype=np.float64)
            rewards = -losses

            best_i = int(np.argmin(losses))
            if losses[best_i] < best_loss:
                best_loss = float(losses[best_i])
                best_theta = thetas[best_i].copy()

            # Fitness shaping (rank-based utility) + standardized advantage for stable PG
            ranks = np.argsort(np.argsort(losses))
            n_pop = len(losses)
            shaped = np.maximum(0.0, np.log(n_pop / 2.0 + 1.0) - np.log(ranks + 1.0))
            shaped = shaped / max(np.sum(shaped), 1e-8) - 1.0 / n_pop
            adv_raw = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
            adv = 0.5 * adv_raw + 0.5 * (shaped / (shaped.std() + 1e-8))

            # Score-function policy gradient (Natural gradient scaled by sigma)
            grad_mu = np.mean(adv[:, None] * eps_all, axis=0) * sigma
            grad_log_sig = np.mean(adv[:, None] * (eps_all**2 - 1.0), axis=0)

            # Ascent via Adam
            m_m = beta1 * m_m + (1.0 - beta1) * grad_mu
            v_m = beta2 * v_m + (1.0 - beta2) * (grad_mu**2)
            m_hat = m_m / (1.0 - beta1**it)
            v_hat = v_m / (1.0 - beta2**it)
            mu_vec = np.clip(mu_vec + lr_mean * m_hat / (np.sqrt(v_hat) + eps_adam), -1.0, 1.0)

            m_s = beta1 * m_s + (1.0 - beta1) * grad_log_sig
            v_s = beta2 * v_s + (1.0 - beta2) * (grad_log_sig**2)
            ms_hat = m_s / (1.0 - beta1**it)
            vs_hat = v_s / (1.0 - beta2**it)
            log_sig = np.clip(
                log_sig + lr_std * ms_hat / (np.sqrt(vs_hat) + eps_adam) - 0.015,
                -3.2,
                -0.35,
            )

            history.append(
                {
                    "iter": it,
                    "evals": it * len(thetas),
                    "best_loss": best_loss,
                    "rms_mm": results[best_i][1] * 1000.0,
                    "max_mm": results[best_i][2] * 1000.0,
                }
            )
            if it % 10 == 0 or it == 1 or it == n_iters:
                print(
                    f"  [CVaR-Spline-RL {env_kind}] iter={it:02d}/{n_iters} "
                    f"loss={best_loss:.4f} rms={results[best_i][1]*1000:.1f}mm "
                    f"max={results[best_i][2]*1000:.1f}mm mean_sig={np.mean(sigma):.3f}",
                    flush=True,
                )

    best_cmds = spline_from_theta(best_theta, action_dim, n_knots, n_steps)
    return best_cmds, history, time.time() - t0


# =============================================================================
# 3. SOTA Distributional Off-Policy RL: TQC (Truncated Quantile Critics)
# =============================================================================
class _SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, obs: torch.Tensor):
        h = self.net(obs)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5.0, 2.0)
        std = torch.exp(log_std)
        normal = torch.distributions.Normal(mu, std)
        z = normal.rsample()
        act = torch.tanh(z)
        log_prob = normal.log_prob(z) - torch.log(1.0 - act.pow(2) + 1e-6)
        return act, log_prob.sum(dim=-1, keepdim=True), torch.tanh(mu)


class _QuantileCriticEnsemble(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        n_critics: int = 5,
        n_quantiles: int = 25,
        hidden: int = 256,
    ):
        super().__init__()
        self.n_critics = n_critics
        self.n_quantiles = n_quantiles
        self.nets = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(obs_dim + act_dim, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, n_quantiles),
                )
                for _ in range(n_critics)
            ]
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, act], dim=-1)
        # Shape: (batch, n_critics, n_quantiles)
        return torch.stack([net(x) for net in self.nets], dim=1)


def _quantile_huber_loss(
    quantiles: torch.Tensor, target: torch.Tensor, taus: torch.Tensor
) -> torch.Tensor:
    # quantiles: (B, n_critics, n_quantiles), target: (B, n_target_quantiles)
    pairwise_delta = target[:, None, None, :] - quantiles[:, :, :, None]
    abs_delta = torch.abs(pairwise_delta)
    huber = torch.where(abs_delta <= 1.0, 0.5 * pairwise_delta**2, abs_delta - 0.5)
    weight = torch.abs(taus[None, None, :, None] - (pairwise_delta.detach() < 0).float())
    return (weight * huber).mean()


def train_tqc(
    env_factory: Callable,
    eval_trajectory_fn: Callable[[np.ndarray], tuple[float, float, bool]],
    total_timesteps: int = 36_000,
    n_envs: int = 8,
    n_critics: int = 5,
    n_quantiles: int = 15,
    top_quantiles_to_drop_per_net: int = 2,
    batch_size: int = 128,
    learning_starts: int = 1_500,
    gamma: float = 0.999,
    tau_polyak: float = 0.01,
    eval_freq: int = 6_000,
    seed: int = 42,
    label: str = "TQC",
) -> tuple[np.ndarray, list[dict], float]:
    """Pure PyTorch TQC (Kuznetsov et al., ICML 2020) trained on vectorized envs."""
    from stable_baselines3.common.vec_env import SubprocVecEnv

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    vec_env = SubprocVecEnv([env_factory(seed + i) for i in range(n_envs)])
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    obs_dim = vec_env.observation_space.shape[0]
    act_dim = vec_env.action_space.shape[0]

    actor = _SquashedGaussianActor(obs_dim, act_dim, hidden=256)
    critic = _QuantileCriticEnsemble(obs_dim, act_dim, n_critics, n_quantiles, hidden=256)
    critic_target = _QuantileCriticEnsemble(
        obs_dim, act_dim, n_critics, n_quantiles, hidden=256
    )
    critic_target.load_state_dict(critic.state_dict())

    actor_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=3e-4)
    log_alpha = torch.tensor(np.log(0.1), dtype=torch.float32, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=3e-4)
    target_entropy = -float(act_dim)

    taus = (torch.arange(n_quantiles, dtype=torch.float32) + 0.5) / n_quantiles
    n_keep = n_critics * (n_quantiles - top_quantiles_to_drop_per_net)

    buf_cap = max(total_timesteps + 2000, 60_000)
    buf_obs = np.zeros((buf_cap, obs_dim), dtype=np.float32)
    buf_next = np.zeros((buf_cap, obs_dim), dtype=np.float32)
    buf_act = np.zeros((buf_cap, act_dim), dtype=np.float32)
    buf_rew = np.zeros((buf_cap, 1), dtype=np.float32)
    buf_done = np.zeros((buf_cap, 1), dtype=np.float32)
    buf_ptr = 0
    buf_size = 0

    obs = vec_env.reset()
    steps = 0
    next_eval = eval_freq
    best_score = float("inf")
    best_cmds = None
    history = []

    def _extract_deterministic_cmds() -> np.ndarray:
        e = env_factory(0)()
        o, _ = e.reset(seed=0)
        cmds = []
        with torch.no_grad():
            while True:
                _, _, det_a = actor(torch.as_tensor(o, dtype=torch.float32).unsqueeze(0))
                o, _, term, trunc, info = e.step(det_a.squeeze(0).numpy())
                cmds.append(info["filtered_cmd"].copy())
                if term or trunc:
                    break
        e.close()
        return np.asarray(cmds, dtype=np.float64)

    while steps < total_timesteps:
        if steps < learning_starts:
            actions = np.random.uniform(-1.0, 1.0, size=(n_envs, act_dim)).astype(
                np.float32
            )
        else:
            with torch.no_grad():
                a_t, _, _ = actor(torch.as_tensor(obs, dtype=torch.float32))
                actions = a_t.numpy()

        next_obs, rewards, dones, infos = vec_env.step(actions)
        for i in range(n_envs):
            real_next = infos[i].get("terminal_observation", next_obs[i])
            buf_obs[buf_ptr] = obs[i]
            buf_next[buf_ptr] = real_next
            buf_act[buf_ptr] = actions[i]
            buf_rew[buf_ptr, 0] = rewards[i]
            # True termination vs truncation
            is_trunc = bool(infos[i].get("TimeLimit.truncated", False))
            buf_done[buf_ptr, 0] = float(dones[i] and not is_trunc)
            buf_ptr = (buf_ptr + 1) % buf_cap
            buf_size = min(buf_size + 1, buf_cap)

        obs = next_obs
        steps += n_envs

        if steps >= learning_starts and buf_size >= batch_size:
            for _ in range(2):
                idx = np.random.randint(0, buf_size, size=batch_size)
                b_obs = torch.as_tensor(buf_obs[idx])
                b_next = torch.as_tensor(buf_next[idx])
                b_act = torch.as_tensor(buf_act[idx])
                b_rew = torch.as_tensor(buf_rew[idx])
                b_done = torch.as_tensor(buf_done[idx])
                alpha = torch.exp(log_alpha.detach())

                with torch.no_grad():
                    next_a, next_lp, _ = actor(b_next)
                    next_q = critic_target(b_next, next_a).reshape(batch_size, -1)
                    sorted_q, _ = torch.sort(next_q, dim=1)
                    trunc_q = sorted_q[:, :n_keep]
                    target_z = b_rew + gamma * (1.0 - b_done) * (trunc_q - alpha * next_lp)

                curr_z = critic(b_obs, b_act)
                c_loss = _quantile_huber_loss(curr_z, target_z, taus)
                critic_opt.zero_grad()
                c_loss.backward()
                critic_opt.step()

                pi_a, pi_lp, _ = actor(b_obs)
                q_pi = critic(b_obs, pi_a).mean(dim=(1, 2), keepdim=False).unsqueeze(-1)
                a_loss = (alpha * pi_lp - q_pi).mean()
                actor_opt.zero_grad()
                a_loss.backward()
                actor_opt.step()

                alpha_loss = -(log_alpha * (pi_lp.detach() + target_entropy)).mean()
                alpha_opt.zero_grad()
                alpha_loss.backward()
                alpha_opt.step()

                with torch.no_grad():
                    for p, tp in zip(critic.parameters(), critic_target.parameters()):
                        tp.data.mul_(1.0 - tau_polyak).add_(tau_polyak * p.data)

        if steps >= next_eval:
            next_eval += eval_freq
            cmds = _extract_deterministic_cmds()
            rms_mm, max_r_mm, valid = eval_trajectory_fn(cmds)
            score = rms_mm + 0.25 * max_r_mm + (0.0 if valid else 2000.0)
            if score < best_score:
                best_score = score
                best_cmds = cmds.copy()
            history.append(
                {
                    "timesteps": steps,
                    "rms_spread_mm": rms_mm,
                    "max_radius_mm": max_r_mm,
                }
            )
            print(
                f"  [{label}] step={steps:6d} rms={rms_mm:.1f}mm max_r={max_r_mm:.1f}mm valid={valid}",
                flush=True,
            )

    final_cmds = _extract_deterministic_cmds()
    rms_f, max_f, valid_f = eval_trajectory_fn(final_cmds)
    fin_score = rms_f + 0.25 * max_f + (0.0 if valid_f else 2000.0)
    chosen = best_cmds if (best_cmds is not None and best_score < fin_score) else final_cmds
    vec_env.close()
    torch.set_num_threads(prev_threads)
    return chosen, history, time.time() - t0
