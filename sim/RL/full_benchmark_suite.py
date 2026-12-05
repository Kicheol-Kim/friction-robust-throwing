"""Full unified benchmark suite:
- Reuses already-trained Constrained Legacy RL (A2C, PPO, TD3, SAC) without retraining.
- Trains Ideal (Unconstrained) Legacy RL (A2C, PPO, TD3, SAC) + Drop-Degeneracy diagnostic.
- Trains SOTA algorithms (B-Spline CMA-ES, CVaR-Spline-RL, TQC) on both Ideal & Constrained.
- Evaluates the complete 11-method (+ 6 SOTA) matrix across:
  (A) Full ranges [0.10, 0.50] and [0.00, 0.50]
  (B) 0.1-sliced sub-intervals: [0.0, 0.1], [0.1, 0.2], [0.2, 0.3], [0.3, 0.4], [0.4, 0.5]
  (C) Sample density stability: N = 2, 10, 100 over [0.0, 0.5] and [0.1, 0.5]
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import copy
import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
from stable_baselines3 import A2C, PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise, VectorizedActionNoise
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

torch.set_num_threads(1)

from ideal_throwing_env import IdealMultiFrictionThrowEnv, evaluate_ideal_trajectory
from multi_friction_env import MultiFrictionThrowEnv, evaluate_filtered_trajectory
from sota_algorithms import run_bspline_cmaes, run_cvar_spline_rl, train_tqc


TARGET_XY = np.array([1.65, 0.0], dtype=np.float64)
EXISTING_CONSTRAINED_DIR = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "01_constrained_sensitivity"
    / "policies"
)


def linear_schedule(initial_value: float, final_value: float):
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)

    return func


def make_ideal_env(
    mu_range=(0.10, 0.50),
    n_mu: int = 7,
    enforce_range_band: bool = True,
    seed: int = 0,
):
    def _init():
        env = IdealMultiFrictionThrowEnv(
            mu_range=mu_range,
            n_mu=n_mu,
            enforce_range_band=enforce_range_band,
        )
        env.reset(seed=seed)
        return env

    return _init


def make_constrained_env(mu_range=(0.10, 0.50), n_mu: int = 7, seed: int = 0):
    def _init():
        env = MultiFrictionThrowEnv(mu_range=mu_range, n_mu=n_mu, control_motor=True)
        env.reset(seed=seed)
        return env

    return _init


def extract_ideal_cmds(
    model, mu_range=(0.10, 0.50), n_mu: int = 7, obs_rms=None
) -> np.ndarray:
    env = IdealMultiFrictionThrowEnv(mu_range=mu_range, n_mu=n_mu)
    obs, _ = env.reset(seed=0)
    cmds = []
    while True:
        if obs_rms is not None:
            norm_obs = np.clip(
                (obs - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8), -5.0, 5.0
            ).astype(np.float32)
            act, _ = model.predict(norm_obs, deterministic=True)
        else:
            act, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(act)
        cmds.append(info["filtered_cmd"].copy())
        if term or trunc:
            break
    env.close()
    return np.asarray(cmds, dtype=np.float64)


class IdealEvalCallback(BaseCallback):
    def __init__(
        self,
        name: str,
        mu_range: tuple[float, float],
        n_mu: int,
        eval_frictions: np.ndarray,
        eval_freq: int,
        enforce_range: bool = True,
        vec_norm: VecNormalize | None = None,
    ):
        super().__init__(verbose=0)
        self.name = name
        self.mu_range = mu_range
        self.n_mu = n_mu
        self.eval_frictions = eval_frictions
        self.eval_freq = eval_freq
        self.enforce_range = enforce_range
        self.vec_norm = vec_norm
        self.next_eval = eval_freq
        self.best_score = float("inf")
        self.best_cmds: np.ndarray | None = None
        self.history: list[dict] = []

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.eval_freq
            obs_rms = (
                copy.deepcopy(self.vec_norm.obs_rms)
                if self.vec_norm is not None
                else None
            )
            cmds = extract_ideal_cmds(
                self.model, mu_range=self.mu_range, n_mu=self.n_mu, obs_rms=obs_rms
            )
            df, meta = evaluate_ideal_trajectory(
                cmds, self.eval_frictions, calibrate=False
            )
            landed = df[df["landed"]]
            if len(landed) == len(self.eval_frictions):
                pts = landed[["x_land", "y_land"]].to_numpy(dtype=np.float64)
                c = pts.mean(axis=0)
                devs = np.linalg.norm(pts - c[None, :], axis=1)
                rms_mm = float(np.sqrt(np.mean(devs**2)) * 1000.0)
                max_r_mm = float(np.max(devs) * 1000.0)
                r_dist = float(np.linalg.norm(c))
                valid = (not self.enforce_range) or (
                    (1.30 <= r_dist <= 2.00) and (c[0] > 0.25)
                )
                score = rms_mm + 0.25 * max_r_mm + (0.0 if valid else 2000.0)
                if score < self.best_score:
                    self.best_score = score
                    self.best_cmds = cmds.copy()
            else:
                rms_mm, max_r_mm = np.nan, np.nan
            self.history.append(
                {
                    "method": self.name,
                    "timesteps": int(self.num_timesteps),
                    "rms_spread_mm": rms_mm,
                    "max_radius_mm": max_r_mm,
                    "throw_dist_m": meta["throw_dist_m"],
                    "peak_speed_mps": meta["peak_tcp_speed_mps"],
                }
            )
            print(
                f"  [{self.name}] step={self.num_timesteps:7d} "
                f"rms={rms_mm:.1f}mm max_r={max_r_mm:.1f}mm "
                f"throw_d={meta['throw_dist_m']:.2f}m vmax={meta['peak_tcp_speed_mps']:.1f}m/s",
                flush=True,
            )
        return True


def train_ideal_legacy_stage(
    out_dir: Path, model_dir: Path, on_steps: int, off_steps: int, n_envs: int
):
    mu_range = (0.10, 0.50)
    eval_f = np.linspace(0.10, 0.50, 41)
    curves = []
    timings = {}

    specs = [
        ("A2C_Ideal", "A2C", on_steps, 18_000, True),
        ("PPO_Ideal", "PPO", on_steps, 18_000, True),
        ("TD3_Ideal", "TD3", off_steps, 9_000, True),
        ("SAC_Ideal", "SAC", off_steps, 9_000, True),
        ("PPO_Ideal_NoRangeConstraint", "PPO", 54_000, 9_000, False),
    ]

    for name, algo, steps, eval_f_steps, enforce_r in specs:
        print(f"\n=== Training {name} ({steps} steps, enforce_range={enforce_r}) ===", flush=True)
        t0 = time.time()
        if algo in ("PPO", "A2C"):
            vec_env = SubprocVecEnv(
                [make_ideal_env(mu_range, 7, enforce_r, 100 + i) for i in range(n_envs)]
            )
            vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=5.0)
            cb = IdealEvalCallback(
                name, mu_range, 7, eval_f, eval_f_steps, enforce_r, vec_env
            )
            if algo == "PPO":
                model = PPO(
                    "MlpPolicy",
                    vec_env,
                    learning_rate=linear_schedule(3e-4, 3e-5),
                    n_steps=256,
                    batch_size=256,
                    n_epochs=10,
                    gamma=0.999,
                    gae_lambda=0.98,
                    clip_range=0.2,
                    ent_coef=0.003,
                    policy_kwargs={"net_arch": [256, 256]},
                    seed=42,
                    verbose=0,
                )
            else:
                model = A2C(
                    "MlpPolicy",
                    vec_env,
                    learning_rate=linear_schedule(3e-4, 3e-5),
                    n_steps=32,
                    gamma=0.999,
                    gae_lambda=0.98,
                    ent_coef=0.003,
                    rms_prop_eps=1e-5,
                    policy_kwargs={"net_arch": [256, 256]},
                    seed=42,
                    verbose=0,
                )
            model.learn(total_timesteps=steps, callback=cb)
            final_cmds = extract_ideal_cmds(model, mu_range, 7, vec_env.obs_rms)
            model.save(str(model_dir / f"{name}.zip"))
            vec_env.save(str(model_dir / f"{name}_vecnorm.pkl"))
            vec_env.close()
        else:
            off_envs = min(n_envs, 8)
            vec_env = SubprocVecEnv(
                [make_ideal_env(mu_range, 7, enforce_r, 100 + i) for i in range(off_envs)]
            )
            cb = IdealEvalCallback(
                name, mu_range, 7, eval_f, eval_f_steps, enforce_r, None
            )
            if algo == "SAC":
                model = SAC(
                    "MlpPolicy",
                    vec_env,
                    learning_rate=linear_schedule(3e-4, 5e-5),
                    buffer_size=100_000,
                    learning_starts=2_000,
                    batch_size=256,
                    tau=0.01,
                    gamma=0.999,
                    train_freq=(2, "step"),
                    gradient_steps=3,
                    ent_coef="auto_0.1",
                    policy_kwargs={"net_arch": [256, 256]},
                    seed=42,
                    verbose=0,
                )
            else:
                noise = VectorizedActionNoise(
                    NormalActionNoise(np.zeros(4), 0.18 * np.ones(4)), off_envs
                )
                model = TD3(
                    "MlpPolicy",
                    vec_env,
                    learning_rate=linear_schedule(3e-4, 5e-5),
                    buffer_size=100_000,
                    learning_starts=2_000,
                    batch_size=256,
                    tau=0.01,
                    gamma=0.999,
                    train_freq=(2, "step"),
                    gradient_steps=3,
                    policy_delay=2,
                    action_noise=noise,
                    policy_kwargs={"net_arch": [256, 256]},
                    seed=42,
                    verbose=0,
                )
            model.learn(total_timesteps=steps, callback=cb)
            final_cmds = extract_ideal_cmds(model, mu_range, 7, None)
            model.save(str(model_dir / f"{name}.zip"))
            vec_env.close()

        chosen = cb.best_cmds if cb.best_cmds is not None else final_cmds
        pol_dir = out_dir / "policies"
        csv_dir = out_dir / "raw_csv"
        pol_dir.mkdir(parents=True, exist_ok=True)
        csv_dir.mkdir(parents=True, exist_ok=True)
        np.save(pol_dir / f"{name}_cmds.npy", chosen)
        timings[name] = round(time.time() - t0, 1)
        curves.extend(cb.history)
        print(f"  Saved {name}_cmds.npy in {timings[name]}s", flush=True)

    pd.DataFrame(curves).to_csv(out_dir / "raw_csv" / "ideal_legacy_curves.csv", index=False)
    with open(out_dir / "raw_csv" / "timings_ideal_legacy.json", "w", encoding="utf-8") as f:
        json.dump(timings, f, indent=2)


def train_sota_stage(
    out_dir: Path,
    n_workers: int,
    cma_gens: int,
    cvar_iters: int,
    tqc_steps: int,
    force: bool = False,
):
    mu_range = (0.10, 0.50)
    eval_f = np.linspace(0.10, 0.50, 41)
    pol_dir = out_dir / "policies"
    csv_dir = out_dir / "raw_csv"
    pol_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)
    timings_path = csv_dir / "timings_sota.json"
    timings = {}
    if timings_path.exists():
        with open(timings_path, "r", encoding="utf-8") as f:
            timings = json.load(f)

    for env_kind in ("constrained", "ideal"):
        suffix = "Constrained" if env_kind == "constrained" else "Ideal"
        print(f"\n=== [SOTA] Training on {suffix} environment ===", flush=True)

        # 1. Full B-Spline CMA-ES
        cma_path = pol_dir / f"CMAES_BSpline_{suffix}_cmds.npy"
        if force or not cma_path.exists():
            cmds_cma, hist_cma, t_cma = run_bspline_cmaes(
                env_kind=env_kind,
                mu_range=mu_range,
                n_mu=9,
                n_knots=5,
                n_steps=18,
                action_dim=4,
                n_generations=cma_gens,
                pop_size=24,
                n_workers=n_workers,
                range_band=(1.45, 2.05),
                seed=42,
            )
            np.save(cma_path, cmds_cma)
            pd.DataFrame(hist_cma).to_csv(
                csv_dir / f"CMAES_BSpline_{suffix}_curve.csv", index=False
            )
            timings[f"CMAES_BSpline_{suffix}"] = round(t_cma, 1)
        else:
            print(f"  [Skip] Existing {cma_path.name}", flush=True)

        # 2. Risk-Sensitive Movement-Primitive RL (CVaR-Spline-RL)
        cvar_path = pol_dir / f"CVaR_SplineRL_{suffix}_cmds.npy"
        if force or not cvar_path.exists():
            cmds_cvar, hist_cvar, t_cvar = run_cvar_spline_rl(
                env_kind=env_kind,
                mu_range=mu_range,
                n_mu=9,
                n_knots=5,
                n_steps=18,
                action_dim=4,
                n_iters=cvar_iters,
                batch_size=24,
                n_workers=n_workers,
                range_band=(1.45, 2.05),
                seed=42,
            )
            np.save(cvar_path, cmds_cvar)
            pd.DataFrame(hist_cvar).to_csv(
                csv_dir / f"CVaR_SplineRL_{suffix}_curve.csv", index=False
            )
            timings[f"CVaR_SplineRL_{suffix}"] = round(t_cvar, 1)
        else:
            print(f"  [Skip] Existing {cvar_path.name}", flush=True)

        # 3. Distributional Off-Policy TQC (PyTorch)
        tqc_path = pol_dir / f"TQC_{suffix}_cmds.npy"
        if force or not tqc_path.exists():
            def _eval_tqc(cmds: np.ndarray) -> tuple[float, float, bool]:
                if env_kind == "ideal":
                    df, _ = evaluate_ideal_trajectory(cmds, eval_f, calibrate=False)
                else:
                    df = evaluate_filtered_trajectory(cmds, eval_f, control_motor=True)
                landed = df[df["landed"]]
                if len(landed) < len(eval_f):
                    return 5000.0, 5000.0, False
                pts = landed[["x_land", "y_land"]].to_numpy(dtype=np.float64)
                c = pts.mean(axis=0)
                devs = np.linalg.norm(pts - c[None, :], axis=1)
                rms = float(np.sqrt(np.mean(devs**2)) * 1000.0)
                max_r = float(np.max(devs) * 1000.0)
                throw_d = float(np.linalg.norm(c - np.array([0.0, -0.50])))
                valid = (1.40 <= throw_d <= 2.10) and (c[0] > 0.60)
                return rms, max_r, valid

            factory = (
                (lambda s: make_ideal_env(mu_range, 7, True, s))
                if env_kind == "ideal"
                else (lambda s: make_constrained_env(mu_range, 7, s))
            )
            cmds_tqc, hist_tqc, t_tqc = train_tqc(
                env_factory=factory,
                eval_trajectory_fn=_eval_tqc,
                total_timesteps=tqc_steps,
                n_envs=min(n_workers, 8),
                eval_freq=max(tqc_steps // 6, 4_000),
                seed=42,
                label=f"TQC_{suffix}",
            )
            np.save(tqc_path, cmds_tqc)
            pd.DataFrame(hist_tqc).to_csv(csv_dir / f"TQC_{suffix}_curve.csv", index=False)
            timings[f"TQC_{suffix}"] = round(t_tqc, 1)
        else:
            print(f"  [Skip] Existing {tqc_path.name}", flush=True)

    with open(timings_path, "w", encoding="utf-8") as f:
        json.dump(timings, f, indent=2)
    print("SOTA training timings:", timings, flush=True)


def _calibrate_constrained_once(
    cmds: np.ndarray, ref_frictions: np.ndarray, max_tcp_vel: float = 1.5
) -> tuple[float, np.ndarray, dict]:
    df0 = evaluate_filtered_trajectory(
        cmds, ref_frictions, control_motor=True, max_tcp_vel=max_tcp_vel
    )
    pts0 = df0[df0["landed"]][["x_land", "y_land"]].to_numpy(dtype=np.float64)
    mean0 = pts0.mean(axis=0)
    yaw = float(
        np.clip(
            np.arctan2(TARGET_XY[1], TARGET_XY[0]) - np.arctan2(mean0[1], mean0[0]),
            -2.8,
            2.8,
        )
    )
    df1 = evaluate_filtered_trajectory(
        cmds,
        ref_frictions,
        control_motor=True,
        yaw_offset_rad=yaw,
        max_tcp_vel=max_tcp_vel,
    )
    mean1 = df1[df1["landed"]][["x_land", "y_land"]].to_numpy(dtype=np.float64).mean(axis=0)
    shift = TARGET_XY - mean1
    # Also estimate peak commanded speed for constrained comparison
    vel_cmds = cmds[:, :3] * max_tcp_vel
    peak_v = float(np.max(np.linalg.norm(vel_cmds, axis=1)))
    meta = {
        "uncal_centroid_x": float(mean0[0]),
        "uncal_centroid_y": float(mean0[1]),
        "throw_dist_m": float(np.linalg.norm(mean0 - np.array([0.0, -0.50]))),
        "peak_tcp_speed_mps": peak_v,
        "yaw_deg": float(np.degrees(yaw)),
        "shift_x_mm": float(shift[0] * 1000.0),
        "shift_y_mm": float(shift[1] * 1000.0),
    }
    return yaw, shift, meta


def _eval_method_on_frictions(
    method_entry: dict, frictions: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Returns (calibrated_pts_xy, raw_pts_xy, jerk) for any method on arbitrary `frictions`."""
    kind = method_entry["kind"]
    if kind == "ideal_analytical":
        # Evaluate Stationary first then apply ideal unbounded linear shift p0 + tau * v_b*
        zero_cmds = np.zeros((18, 4), dtype=np.float64)
        df0 = evaluate_filtered_trajectory(zero_cmds, frictions, control_motor=True)
        pts0 = df0[["x_land", "y_land"]].to_numpy(dtype=np.float64)
        taus = df0["impact_time_s"].to_numpy(dtype=np.float64)
        v_b = method_entry["v_b_opt"]
        raw = pts0 + np.outer(taus, v_b)
        cal = raw + method_entry["shift"][None, :]
        return cal, raw, 0.0
    elif kind == "constrained":
        cmds = method_entry["cmds"]
        max_v = method_entry.get("max_tcp_vel", 1.5)
        df = evaluate_filtered_trajectory(
            cmds,
            frictions,
            control_motor=True,
            yaw_offset_rad=method_entry["yaw"],
            max_tcp_vel=max_v,
        )
        raw = df[["x_land", "y_land"]].to_numpy(dtype=np.float64)
        cal = raw + method_entry["shift"][None, :]
        jerk = float(df["action_step_diff_sq"].mean())
        return cal, raw, jerk
    elif kind == "ideal_sim":
        cmds = method_entry["cmds"]
        df, _ = evaluate_ideal_trajectory(cmds, frictions, calibrate=False)
        raw = df[["x_land", "y_land"]].to_numpy(dtype=np.float64)
        cal = raw + method_entry["shift"][None, :]
        jerk = float(df["action_step_diff_sq"].mean())
        return cal, raw, jerk
    else:
        raise ValueError(f"Unknown kind: {kind}")


def _stats_from_pts(cal_pts: np.ndarray, ref_var_m2: float | None = None) -> dict:
    centroid = cal_pts.mean(axis=0)
    devs = np.linalg.norm(cal_pts - centroid[None, :], axis=1)
    var_m2 = float(np.mean(devs**2))
    rms_mm = float(np.sqrt(var_m2) * 1000.0)
    max_r_mm = float(np.max(devs) * 1000.0)
    errs = np.linalg.norm(cal_pts - TARGET_XY[None, :], axis=1)
    var_red = (
        (1.0 - var_m2 / ref_var_m2) * 100.0
        if (ref_var_m2 is not None and ref_var_m2 > 0)
        else 0.0
    )
    return {
        "var_cm2": round(var_m2 * 10000.0, 2),
        "var_red_pct": round(var_red, 1),
        "rms_spread_mm": round(rms_mm, 1),
        "max_radius_mm": round(max_r_mm, 1),
        "mean_target_err_mm": round(float(np.mean(errs) * 1000.0), 1),
        "max_target_err_mm": round(float(np.max(errs) * 1000.0), 1),
    }


def eval_matrix_and_plot_stage(out_dir: Path):
    ref_frictions = np.linspace(0.10, 0.50, 41)
    methods: list[dict] = []

    # --- 1. Stationary ---
    zero_cmds = np.zeros((18, 4), dtype=np.float64)
    yaw_s, shift_s, meta_s = _calibrate_constrained_once(zero_cmds, ref_frictions)
    methods.append(
        {
            "name": "Stationary",
            "group": "Baseline",
            "regime": "Stationary",
            "kind": "constrained",
            "cmds": zero_cmds,
            "yaw": yaw_s,
            "shift": shift_s,
            "meta": meta_s,
        }
    )

    # --- 2. OptimBaseVel_Ideal (unbounded analytical v_b* fitted on [0.10, 0.50]) ---
    df_stat0 = evaluate_filtered_trajectory(zero_cmds, ref_frictions, control_motor=True)
    pts0 = df_stat0[["x_land", "y_land"]].to_numpy(dtype=np.float64)
    taus0 = df_stat0["impact_time_s"].to_numpy(dtype=np.float64)
    var_t = float(np.var(taus0, ddof=0))
    cov_x = float(np.mean((pts0[:, 0] - pts0[:, 0].mean()) * (taus0 - taus0.mean())))
    cov_y = float(np.mean((pts0[:, 1] - pts0[:, 1].mean()) * (taus0 - taus0.mean())))
    v_b_opt = -np.array([cov_x, cov_y], dtype=np.float64) / max(var_t, 1e-9)
    p_ideal_ref = pts0 + np.outer(taus0, v_b_opt)
    shift_ideal_vb = TARGET_XY - p_ideal_ref.mean(axis=0)
    methods.append(
        {
            "name": "OptimBaseVel_Ideal",
            "group": "Baseline",
            "regime": "Ideal",
            "kind": "ideal_analytical",
            "v_b_opt": v_b_opt,
            "shift": shift_ideal_vb,
            "meta": {
                "throw_dist_m": float(np.linalg.norm(p_ideal_ref.mean(axis=0) - np.array([0.0, -0.50]))),
                "peak_tcp_speed_mps": float(np.linalg.norm(v_b_opt)),
                "yaw_deg": 0.0,
            },
        }
    )

    # --- 3. OptimBaseVel_Feasible_1mps (best constant velocity within 1.0 m/s robot limit) ---
    coarse_mu = np.linspace(0.10, 0.50, 11)

    def _const_loss_1mps(xy: np.ndarray) -> float:
        norm_xy = np.linalg.norm(xy)
        v_xy = xy * (1.0 / norm_xy) if norm_xy > 1.0 else xy
        c = np.zeros((18, 4), dtype=np.float64)
        c[:, 0] = v_xy[0] / 1.5
        c[:, 1] = v_xy[1] / 1.5
        d = evaluate_filtered_trajectory(c, coarse_mu, control_motor=True, max_tcp_vel=1.5)
        p = d[["x_land", "y_land"]].to_numpy(dtype=np.float64)
        return float(np.mean(np.sum((p - p.mean(axis=0)) ** 2, axis=1)))

    best_xy = np.array([0.8, -0.5])
    best_v = _const_loss_1mps(best_xy)
    for gx in np.linspace(-1.0, 1.0, 5):
        for gy in np.linspace(-1.0, 1.0, 5):
            if gx * gx + gy * gy <= 1.05:
                v = _const_loss_1mps(np.array([gx, gy]))
                if v < best_v:
                    best_v, best_xy = v, np.array([gx, gy])
    res_1 = minimize(_const_loss_1mps, best_xy, method="Nelder-Mead", options={"maxiter": 35})
    v1_xy = res_1.x
    if np.linalg.norm(v1_xy) > 1.0:
        v1_xy = v1_xy / np.linalg.norm(v1_xy)
    cmds_1mps = np.zeros((18, 4), dtype=np.float64)
    cmds_1mps[:, 0] = v1_xy[0] / 1.5
    cmds_1mps[:, 1] = v1_xy[1] / 1.5
    yaw_1, shift_1, meta_1 = _calibrate_constrained_once(cmds_1mps, ref_frictions)
    methods.append(
        {
            "name": "OptimBaseVel_Feasible_1mps",
            "group": "Baseline",
            "regime": "Constrained",
            "kind": "constrained",
            "cmds": cmds_1mps,
            "yaw": yaw_1,
            "shift": shift_1,
            "meta": meta_1,
        }
    )

    # --- 4..7. Reused Constrained Legacy RL (NO RETRAINING!) ---
    for algo in ("A2C", "PPO", "TD3", "SAC"):
        c_path = EXISTING_CONSTRAINED_DIR / f"exp1_{algo}_cmds.npy"
        if not c_path.exists():
            print(f"WARNING: missing {c_path}", flush=True)
            continue
        cmds = np.load(c_path)
        yaw, shift, meta = _calibrate_constrained_once(cmds, ref_frictions)
        methods.append(
            {
                "name": f"{algo}_Constrained",
                "group": "Legacy_RL",
                "regime": "Constrained",
                "kind": "constrained",
                "cmds": cmds,
                "yaw": yaw,
                "shift": shift,
                "meta": meta,
            }
        )

    # --- 8..11. Ideal (Unconstrained) Legacy RL ---
    pol_dir = out_dir / "policies"
    csv_dir = out_dir / "raw_csv"
    fig_dir = out_dir / "figures"
    pol_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    for algo in ("A2C", "PPO", "TD3", "SAC"):
        c_path = pol_dir / f"{algo}_Ideal_cmds.npy"
        if not c_path.exists():
            continue
        cmds = np.load(c_path)
        df_i, meta_i = evaluate_ideal_trajectory(cmds, ref_frictions, calibrate=False)
        pts_i = df_i[df_i["landed"]][["x_land", "y_land"]].to_numpy(dtype=np.float64)
        shift_i = TARGET_XY - pts_i.mean(axis=0)
        methods.append(
            {
                "name": f"{algo}_Ideal",
                "group": "Legacy_RL",
                "regime": "Ideal",
                "kind": "ideal_sim",
                "cmds": cmds,
                "shift": shift_i,
                "meta": meta_i,
            }
        )

    # --- SOTA Methods (Constrained & Ideal) ---
    for sota_prefix in ("CMAES_BSpline", "CVaR_SplineRL", "TQC"):
        for regime, kind in (("Constrained", "constrained"), ("Ideal", "ideal_sim")):
            c_path = pol_dir / f"{sota_prefix}_{regime}_cmds.npy"
            if not c_path.exists():
                continue
            cmds = np.load(c_path)
            if kind == "constrained":
                yaw, shift, meta = _calibrate_constrained_once(cmds, ref_frictions)
                entry = {
                    "name": f"{sota_prefix}_{regime}",
                    "group": "SOTA",
                    "regime": regime,
                    "kind": kind,
                    "cmds": cmds,
                    "yaw": yaw,
                    "shift": shift,
                    "meta": meta,
                }
            else:
                df_i, meta_i = evaluate_ideal_trajectory(cmds, ref_frictions, calibrate=False)
                pts_i = df_i[df_i["landed"]][["x_land", "y_land"]].to_numpy(dtype=np.float64)
                shift_i = TARGET_XY - pts_i.mean(axis=0)
                entry = {
                    "name": f"{sota_prefix}_{regime}",
                    "group": "SOTA",
                    "regime": regime,
                    "kind": kind,
                    "cmds": cmds,
                    "shift": shift_i,
                    "meta": meta_i,
                }
            methods.append(entry)

    # --- Failure-mode diagnostic (No Range Constraint) ---
    deg_path = pol_dir / "PPO_Ideal_NoRangeConstraint_cmds.npy"
    if deg_path.exists():
        cmds_d = np.load(deg_path)
        df_d, meta_d = evaluate_ideal_trajectory(cmds_d, ref_frictions, calibrate=False)
        pts_d = df_d[df_d["landed"]][["x_land", "y_land"]].to_numpy(dtype=np.float64)
        methods.append(
            {
                "name": "PPO_Ideal_NoRange(Degenerate)",
                "group": "FailureMode",
                "regime": "Ideal_NoRange",
                "kind": "ideal_sim",
                "cmds": cmds_d,
                "shift": TARGET_XY - pts_d.mean(axis=0),
                "meta": meta_d,
            }
        )

    print(f"Loaded {len(methods)} methods for full matrix evaluation.", flush=True)

    # =========================================================================
    # Evaluation A: Full ranges [0.10, 0.50] (41 pts) & [0.00, 0.50] (51 pts)
    # =========================================================================
    full_rows = []
    ref_vars = {}
    for range_name, frics in (
        ("0.10_0.50", np.linspace(0.10, 0.50, 41)),
        ("0.00_0.50", np.linspace(0.00, 0.50, 51)),
    ):
        stat_cal, _, _ = _eval_method_on_frictions(methods[0], frics)
        ref_v = float(np.mean(np.sum((stat_cal - stat_cal.mean(axis=0)) ** 2, axis=1)))
        ref_vars[range_name] = ref_v

        for m in methods:
            cal_pts, _, jerk = _eval_method_on_frictions(m, frics)
            st = _stats_from_pts(cal_pts, ref_var_m2=ref_v)
            full_rows.append(
                {
                    "eval_range": range_name,
                    "method": m["name"],
                    "group": m["group"],
                    "regime": m["regime"],
                    **st,
                    "throw_dist_m": round(m["meta"].get("throw_dist_m", np.nan), 2),
                    "peak_speed_mps": round(m["meta"].get("peak_tcp_speed_mps", np.nan), 2),
                    "jerk": round(jerk, 4),
                }
            )
    full_df = pd.DataFrame(full_rows)
    full_df.to_csv(csv_dir / "matrix_full_ranges.csv", index=False)

    # =========================================================================
    # Evaluation B: 0.1-Sliced Sub-Intervals [0.0,0.1] ... [0.4,0.5] (NO RETRAINING!)
    # =========================================================================
    slices = [
        ("[0.0,0.1]", np.linspace(0.00, 0.10, 21)),
        ("[0.1,0.2]", np.linspace(0.10, 0.20, 21)),
        ("[0.2,0.3]", np.linspace(0.20, 0.30, 21)),
        ("[0.3,0.4]", np.linspace(0.30, 0.40, 21)),
        ("[0.4,0.5]", np.linspace(0.40, 0.50, 21)),
    ]
    slice_rows = []
    for s_label, s_frics in slices:
        stat_s, _, _ = _eval_method_on_frictions(methods[0], s_frics)
        ref_sv = float(np.mean(np.sum((stat_s - stat_s.mean(axis=0)) ** 2, axis=1)))
        for m in methods:
            cal_pts, _, _ = _eval_method_on_frictions(m, s_frics)
            st = _stats_from_pts(cal_pts, ref_var_m2=ref_sv)
            slice_rows.append(
                {
                    "slice": s_label,
                    "method": m["name"],
                    "group": m["group"],
                    "regime": m["regime"],
                    **st,
                }
            )
    slice_df = pd.DataFrame(slice_rows)
    slice_df.to_csv(csv_dir / "matrix_0p1_slices.csv", index=False)

    # =========================================================================
    # Evaluation C: Sample Density Stability N = 2, 10, 100 (NO RETRAINING!)
    # =========================================================================
    density_rows = []
    for r_label, lo, hi in (("0.00_0.50", 0.00, 0.50), ("0.10_0.50", 0.10, 0.50)):
        for n_pts in (2, 10, 100):
            d_frics = np.linspace(lo, hi, n_pts)
            stat_d, _, _ = _eval_method_on_frictions(methods[0], d_frics)
            ref_dv = float(np.mean(np.sum((stat_d - stat_d.mean(axis=0)) ** 2, axis=1)))
            for m in methods:
                cal_pts, _, _ = _eval_method_on_frictions(m, d_frics)
                st = _stats_from_pts(cal_pts, ref_var_m2=ref_dv)
                density_rows.append(
                    {
                        "eval_range": r_label,
                        "n_samples": n_pts,
                        "method": m["name"],
                        "group": m["group"],
                        "regime": m["regime"],
                        **st,
                    }
                )
    density_df = pd.DataFrame(density_rows)
    density_df.to_csv(csv_dir / "matrix_sample_density.csv", index=False)

    print("\n=== FULL MATRIX [0.10, 0.50] ===", flush=True)
    print(
        full_df[full_df["eval_range"] == "0.10_0.50"][
            [
                "method",
                "regime",
                "var_cm2",
                "var_red_pct",
                "rms_spread_mm",
                "max_target_err_mm",
                "throw_dist_m",
                "peak_speed_mps",
                "jerk",
            ]
        ].to_string(index=False),
        flush=True,
    )

    _build_unified_figures(fig_dir, full_df, slice_df, density_df, methods)
    print(f"\nAll tables and figures saved to: {out_dir}", flush=True)


def _build_unified_figures(
    out_dir: Path,
    full_df: pd.DataFrame,
    slice_df: pd.DataFrame,
    density_df: pd.DataFrame,
    methods: list[dict],
):
    from matplotlib.patches import Circle, Patch

    # Figure 1: Complete Method Overview (Constrained vs Ideal, Legacy vs SOTA) on [0.10, 0.50]
    sub = full_df[
        (full_df["eval_range"] == "0.10_0.50") & (full_df["group"] != "FailureMode")
    ].copy().reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18.2, 8.6), gridspec_kw={"width_ratios": [1.18, 1.0]})

    colors = {
        "Stationary": "#4c72b0",
        "Constrained": "#dd8452",
        "Ideal": "#55a868",
    }
    y_pos = np.arange(len(sub))
    max_rms = float(sub["rms_spread_mm"].max())
    for idx, row in sub.iterrows():
        is_short = (row["regime"] == "Ideal") and (row["throw_dist_m"] < 1.25)
        col = "#95c78f" if is_short else colors.get(row["regime"], "#8172b3")
        ax1.barh(
            idx,
            row["rms_spread_mm"],
            color=col,
            alpha=0.90,
            edgecolor="#c44e52" if is_short else "none",
            linewidth=1.4 if is_short else 0.0,
            hatch="///" if is_short else "",
        )
        tag = f" [short {row['throw_dist_m']:.2f}m*]" if is_short else ""
        ax1.text(
            row["rms_spread_mm"] + 7,
            idx,
            f"{row['rms_spread_mm']:.1f} mm ({row['var_red_pct']:.1f}%){tag}",
            va="center",
            fontsize=7.6,
            color="#a3262a" if is_short else "#111111",
            fontweight="bold" if is_short else "normal",
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(sub["method"], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max_rms * 1.40)
    ax1.set_xlabel("Cluster RMS Spread [mm] on mu in [0.10, 0.50] (lower is better)")
    ax1.set_title("All 17 Methods: Spatial Dispersion (Baseline + Legacy RL + SOTA)")
    ax1.grid(True, axis="x", linestyle="--", alpha=0.5)
    legend_handles = [
        Patch(facecolor="#4c72b0", label="Stationary Baseline"),
        Patch(facecolor="#dd8452", label="Realistic Constrained (RB5-850E)"),
        Patch(facecolor="#55a868", label="Ideal Unconstrained (Valid Throw >=1.25m)"),
        Patch(
            facecolor="#95c78f",
            edgecolor="#c44e52",
            hatch="///",
            label="*Ideal Short-Throw / Drop-Hacking (<1.25m)",
        ),
    ]
    ax1.legend(handles=legend_handles, fontsize=7.8, loc="lower right")

    # Ideal vs Realistic gap grouped comparison per algorithm family
    families = [
        "OptimBaseVel",
        "A2C",
        "PPO",
        "TD3",
        "SAC",
        "CMAES_BSpline",
        "CVaR_SplineRL",
        "TQC",
    ]
    c_vals, i_vals, i_short_flags = [], [], []
    valid_fams = []
    for fam in families:
        if fam == "OptimBaseVel":
            c_row = sub[sub["method"] == "OptimBaseVel_Feasible_1mps"]
            i_row = sub[sub["method"] == "OptimBaseVel_Ideal"]
        else:
            c_row = sub[sub["method"] == f"{fam}_Constrained"]
            i_row = sub[sub["method"] == f"{fam}_Ideal"]
        if not c_row.empty and not i_row.empty:
            valid_fams.append(fam)
            c_vals.append(float(c_row["rms_spread_mm"].iloc[0]))
            i_vals.append(float(i_row["rms_spread_mm"].iloc[0]))
            i_short_flags.append(float(i_row["throw_dist_m"].iloc[0]) < 1.25)

    x = np.arange(len(valid_fams))
    w = 0.37
    for idx in range(len(valid_fams)):
        is_sh = i_short_flags[idx]
        ax2.bar(
            x[idx] - w / 2,
            i_vals[idx],
            w,
            color="#95c78f" if is_sh else "#55a868",
            edgecolor="#c44e52" if is_sh else "none",
            linewidth=1.4 if is_sh else 0.0,
            hatch="///" if is_sh else "",
            alpha=0.92,
        )
        ax2.bar(
            x[idx] + w / 2,
            c_vals[idx],
            w,
            color="#dd8452",
            alpha=0.92,
        )
        lbl_i = f"{i_vals[idx]:.0f}*" if is_sh else f"{i_vals[idx]:.0f}"
        ax2.text(
            idx - w / 2,
            i_vals[idx] + 6,
            lbl_i,
            ha="center",
            fontsize=7.8,
            color="#a3262a" if is_sh else "#111111",
            fontweight="bold" if is_sh else "normal",
        )
        ax2.text(idx + w / 2, c_vals[idx] + 6, f"{c_vals[idx]:.0f}", ha="center", fontsize=7.8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(valid_fams, rotation=26, ha="right", fontsize=8.8)
    ax2.set_ylim(0, max(c_vals + i_vals) * 1.15)
    ax2.set_ylabel("Cluster RMS Spread [mm]")
    ax2.set_title("Ideal vs Realistic Robot Constraints Gap (* = Short-Throw Hacking)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax2.legend(
        handles=[
            Patch(facecolor="#55a868", label="Ideal Valid Throw"),
            Patch(facecolor="#95c78f", edgecolor="#c44e52", hatch="///", label="Ideal Short-Throw (<1.25m)*"),
            Patch(facecolor="#dd8452", label="Realistic (RB5-850E Limits)"),
        ],
        fontsize=8.2,
        loc="upper right",
    )

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_all_methods_ideal_vs_realistic.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: 0.1-Sliced Friction Heatmap + Sample Density Stability (N=2, 10, 100)
    fig, (ax_hm, ax_den) = plt.subplots(
        1, 2, figsize=(18.2, 8.6), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    sl_sub = slice_df[slice_df["group"] != "FailureMode"]
    piv = sl_sub.pivot(index="method", columns="slice", values="rms_spread_mm")
    order = [m for m in sub["method"] if m in piv.index]
    piv = piv.loc[order, ["[0.0,0.1]", "[0.1,0.2]", "[0.2,0.3]", "[0.3,0.4]", "[0.4,0.5]"]]
    im = ax_hm.imshow(piv.to_numpy(), aspect="auto", cmap="YlOrRd", vmin=0, vmax=220)
    ax_hm.set_xticks(range(len(piv.columns)))
    ax_hm.set_xticklabels(piv.columns, fontsize=9)
    ax_hm.set_yticks(range(len(piv.index)))
    ax_hm.set_yticklabels(piv.index, fontsize=8.2)
    ax_hm.set_title("0.1-Sliced Friction Interval RMS Spread [mm] (No Retraining)")
    for r_i in range(len(piv.index)):
        for c_i in range(len(piv.columns)):
            v = piv.iloc[r_i, c_i]
            txt_c = "white" if v > 135 else "black"
            ax_hm.text(c_i, r_i, f"{v:.0f}", ha="center", va="center", color=txt_c, fontsize=7.8)
    fig.colorbar(im, ax=ax_hm, label="Slice RMS Spread [mm]")

    # Density plot on [0.00, 0.50] for key methods
    den_sub = density_df[
        (density_df["eval_range"] == "0.00_0.50")
        & (density_df["group"] != "FailureMode")
    ]
    key_methods = [
        ("Stationary", "#4c72b0", "--", "o"),
        ("OptimBaseVel_Feasible_1mps", "#dd8452", "--", "s"),
        ("OptimBaseVel_Ideal", "#2ca02c", "--", "^"),
        ("PPO_Constrained", "#d62728", "-", "o"),
        ("CVaR_SplineRL_Constrained", "#9467bd", "-", "D"),
        ("CMAES_BSpline_Constrained", "#8c564b", "-", "v"),
        ("TQC_Constrained", "#e377c2", "-.", "P"),
        ("CMAES_BSpline_Ideal", "#17becf", "-", "*"),
        ("CVaR_SplineRL_Ideal", "#1f77b4", "-.", "X"),
    ]
    for km, col, ls, mk in key_methods:
        kd = den_sub[den_sub["method"] == km].sort_values("n_samples")
        if kd.empty:
            continue
        ax_den.plot(
            [0, 1, 2],
            kd["rms_spread_mm"].to_numpy(),
            marker=mk,
            linestyle=ls,
            color=col,
            linewidth=2.0,
            markersize=6.5,
            label=km,
        )
    ax_den.set_xticks([0, 1, 2])
    ax_den.set_xticklabels(["N = 2\n(endpoints)", "N = 10\n(coarse)", "N = 100\n(dense)"])
    ax_den.set_ylabel("Estimated Cluster RMS Spread [mm] on [0.0, 0.5]")
    ax_den.set_title("Sample Density Consistency (N = 2 vs 10 vs 100)")
    ax_den.grid(True, linestyle="--", alpha=0.5)
    ax_den.legend(fontsize=7.8, loc="upper right", ncol=1)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_slices_and_density_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Failure Modes / Reward-Hacking Pareto Map + Calibrated Landing Clouds
    fig, (ax_p, ax_c) = plt.subplots(1, 2, figsize=(17.6, 7.2))
    all_18 = full_df[full_df["eval_range"] == "0.10_0.50"].copy().reset_index(drop=True)

    ax_p.axvspan(0.05, 1.25, color="#f8d7da", alpha=0.55, label="Drop / Short-Throw Degeneracy Zone (<1.25m)")
    ax_p.axvspan(1.35, 2.25, color="#d4edda", alpha=0.45, label="Valid Full-Throw Operating Zone (1.35-2.25m)")

    cat_styles = {
        ("Baseline", "Stationary"): ("#4c72b0", "s", 95),
        ("Baseline", "Constrained"): ("#dd8452", "s", 95),
        ("Legacy_RL", "Constrained"): ("#e67e22", "o", 85),
        ("SOTA", "Constrained"): ("#c0392b", "D", 95),
        ("Legacy_RL", "Ideal"): ("#27ae60", "^", 90),
        ("SOTA", "Ideal"): ("#16a085", "*", 150),
        ("FailureMode", "Ideal_NoRange"): ("#7f0000", "X", 130),
    }
    label_offsets = {
        "Stationary": (0.04, -5),
        "OptimBaseVel_Feasible_1mps": (0.04, -5),
        "TQC_Ideal": (0.03, 14),
        "PPO_Ideal_NoRange(Degenerate)": (-0.30, -34),
        "SAC_Ideal": (0.04, 14),
        "TD3_Ideal": (-0.06, 18),
        "A2C_Ideal": (0.04, -6),
        "TD3_Constrained": (-0.24, 16),
        "CMAES_BSpline_Constrained": (-0.02, -26),
        "CVaR_SplineRL_Constrained": (-0.02, -26),
        "SAC_Constrained": (-0.12, 16),
        "TQC_Constrained": (0.04, 8),
        "A2C_Constrained": (0.04, 6),
        "PPO_Ideal": (0.05, 16),
        "PPO_Constrained": (0.05, -2),
        "CVaR_SplineRL_Ideal": (0.05, -22),
        "CMAES_BSpline_Ideal": (0.05, -6),
    }
    for _, row in all_18.iterrows():
        if row["method"] == "OptimBaseVel_Ideal":
            ax_p.annotate(
                f"OptimBaseVel_Ideal\n(throw=9.0m, 12.5m/s, RMS={row['rms_spread_mm']:.0f}mm) ->",
                xy=(2.30, row["rms_spread_mm"]),
                xytext=(1.55, row["rms_spread_mm"] + 42),
                fontsize=7.6,
                color="#1e7e34",
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#1e7e34", lw=1.4),
            )
            continue
        col, mk, sz = cat_styles.get((row["group"], row["regime"]), ("#555555", "o", 70))
        is_sh = (row["regime"] in ("Ideal", "Ideal_NoRange")) and (row["throw_dist_m"] < 1.25)
        ax_p.scatter(
            row["throw_dist_m"],
            row["rms_spread_mm"],
            c=col,
            marker=mk,
            s=sz,
            edgecolors="#111111" if not is_sh else "#a30000",
            linewidths=1.2,
            zorder=5,
        )
        short_lbl = (
            "PPO_NoRange (Degenerate)"
            if "NoRange" in row["method"]
            else row["method"].replace("_Constrained", " (C)").replace("_Ideal", " (I)")
        )
        dx, dy = label_offsets.get(row["method"], (0.03, 8))
        ax_p.annotate(
            short_lbl,
            (row["throw_dist_m"], row["rms_spread_mm"]),
            xytext=(row["throw_dist_m"] + dx, row["rms_spread_mm"] + dy),
            fontsize=7.3,
            color="#7f0000" if is_sh else "#111111",
            fontweight="bold" if is_sh else "normal",
        )

    ax_p.set_xlim(0.05, 2.38)
    ax_p.set_ylim(0, 620)
    ax_p.set_xlabel("Actual Uncalibrated Throw Distance from Launcher [m]")
    ax_p.set_ylabel("Cluster RMS Spread [mm] on [0.10, 0.50]")
    ax_p.set_title("Physical Validity vs Dispersion: Detecting Drop-at-Origin Reward Hacking")
    ax_p.grid(True, linestyle="--", alpha=0.5)
    ax_p.legend(fontsize=8.0, loc="upper left")

    # Right panel: Calibrated 2D landing clouds on [0.00, 0.50]
    cloud_frics = np.linspace(0.00, 0.50, 51)
    ood_mask = cloud_frics < 0.10
    id_mask = ~ood_mask
    method_map = {m["name"]: m for m in methods}
    cloud_specs = [
        ("Stationary", "#4c72b0", 0.35, "o"),
        ("OptimBaseVel_Feasible_1mps", "#dd8452", 0.45, "s"),
        ("PPO_Constrained", "#d62728", 0.85, "o"),
        ("CVaR_SplineRL_Constrained", "#9467bd", 0.88, "D"),
        ("CMAES_BSpline_Constrained", "#8c564b", 0.78, "v"),
        ("CMAES_BSpline_Ideal", "#16a085", 0.90, "*"),
    ]
    for name, col, alp, mk in cloud_specs:
        if name not in method_map:
            continue
        pts, _, _ = _eval_method_on_frictions(method_map[name], cloud_frics)
        ax_c.scatter(
            pts[id_mask, 0],
            pts[id_mask, 1],
            c=col,
            alpha=alp,
            s=36 if mk != "*" else 65,
            marker=mk,
            label=f"{name} [0.1-0.5]",
        )
        ax_c.scatter(
            pts[ood_mask, 0],
            pts[ood_mask, 1],
            facecolors="none",
            edgecolors=col,
            alpha=0.85,
            s=46,
            marker=mk,
            linewidths=1.2,
        )

    ax_c.scatter([TARGET_XY[0]], [TARGET_XY[1]], c="black", marker="+", s=160, linewidths=2.2, zorder=10, label="Target (1.65, 0.00)")
    for rad, ls in ((0.15, ":"), (0.25, "--")):
        ax_c.add_patch(Circle((TARGET_XY[0], TARGET_XY[1]), rad, fill=False, edgecolor="#444444", linestyle=ls, linewidth=1.1))
    ax_c.set_aspect("equal", adjustable="box")
    ax_c.set_xlim(0.75, 2.75)
    ax_c.set_ylim(-1.05, 0.95)
    ax_c.set_xlabel("Calibrated Landing X [m]")
    ax_c.set_ylabel("Calibrated Landing Y [m]")
    ax_c.set_title("Calibrated Landing Clouds on [0.00, 0.50] (Hollow = OOD [0.0, 0.1])")
    ax_c.grid(True, linestyle="--", alpha=0.5)
    ax_c.legend(fontsize=7.6, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_failure_modes_and_pareto.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["train_ideal_legacy", "train_sota", "eval_matrix"],
        required=True,
    )
    parser.add_argument("--run-tag", type=str, default="02_full_benchmark_18_policies")
    parser.add_argument("--on-steps", type=int, default=126_000)
    parser.add_argument("--off-steps", type=int, default=64_000)
    parser.add_argument("--cma-gens", type=int, default=55)
    parser.add_argument("--cvar-iters", type=int, default=55)
    parser.add_argument("--tqc-steps", type=int, default=36_000)
    parser.add_argument("--n-envs", type=int, default=10)
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    model_sub = "full_benchmark" if args.run_tag == "02_full_benchmark_18_policies" else args.run_tag
    model_dir = base_dir / "models" / model_sub
    out_dir = base_dir.parent / "results" / args.run_tag
    model_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "train_ideal_legacy":
        train_ideal_legacy_stage(
            out_dir, model_dir, args.on_steps, args.off_steps, args.n_envs
        )
    elif args.stage == "train_sota":
        train_sota_stage(
            out_dir, args.n_envs, args.cma_gens, args.cvar_iters, args.tqc_steps
        )
    elif args.stage == "eval_matrix":
        eval_matrix_and_plot_stage(out_dir)


if __name__ == "__main__":
    main()
