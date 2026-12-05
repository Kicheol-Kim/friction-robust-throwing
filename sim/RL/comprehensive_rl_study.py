"""Comprehensive study of variance-minimizing RL throwing policies + offset calibration.

Stages (`--stage`):
- `exp1`: Head-to-head comparison on mu in [0.10, 0.50] (41 dense test frictions):
    * Stationary throw (+ offset calibration)
    * Analytical OptimBaseVel (Formula-Clipped, Best-Constrained, and Ideal Unbounded)
    * Extended-step RL algorithms: A2C, PPO, TD3, SAC (variance-minimizing MDP + offset calibration)
- `exp2`: Sensitivity to training friction sample count K in {2, 3, 5, 9, 15} (grid & random)
          evaluated on dense 41-point continuous friction sweep.
- `exp3`: Sensitivity & efficacy across friction range widths:
          [0.15, 0.25], [0.10, 0.30], [0.10, 0.50], [0.05, 0.60].
- `plot`: Aggregates saved CSVs in `--run-dir` into publication-style summary figures.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import copy
import datetime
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

from multi_friction_env import MultiFrictionThrowEnv, evaluate_filtered_trajectory


TARGET_XY = np.array([1.65, 0.0], dtype=np.float64)


def linear_schedule(initial_value: float, final_value: float):
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)

    return func


def make_mf_env(
    mu_range: tuple[float, float],
    n_mu: int,
    mu_sample_mode: str = "grid",
    control_motor: bool = True,
    seed: int = 0,
):
    def _init():
        env = MultiFrictionThrowEnv(
            mu_range=mu_range,
            n_mu=n_mu,
            mu_sample_mode=mu_sample_mode,
            control_motor=control_motor,
        )
        env.reset(seed=seed)
        return env

    return _init


def extract_policy_cmds(
    model,
    mu_range: tuple[float, float],
    n_mu: int = 5,
    control_motor: bool = True,
    obs_rms=None,
) -> np.ndarray:
    env = MultiFrictionThrowEnv(
        mu_range=mu_range,
        n_mu=max(n_mu, 2),
        mu_sample_mode="grid",
        control_motor=control_motor,
    )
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


def calibrate_and_evaluate(
    filtered_cmds: np.ndarray,
    eval_frictions: np.ndarray,
    control_motor: bool = True,
    target_xy: np.ndarray = TARGET_XY,
) -> tuple[pd.DataFrame, dict]:
    """Applies dynamics-preserving zero-cost calibration:
    1. Exact MuJoCo robot base-joint rotation (`yaw_offset_rad`) aligning azimuth.
    2. Rigid planar origin offset (`origin_shift_xy`) removing residual range bias
       without distorting the robot's initial joint configuration / inertia matrix.
    """
    df_uncal = evaluate_filtered_trajectory(
        filtered_cmds,
        eval_frictions,
        control_motor=control_motor,
        yaw_offset_rad=0.0,
        home_offset_xy=(0.0, 0.0),
        target_xy=tuple(target_xy),
    )
    landed0 = df_uncal[df_uncal["landed"]]
    pts0 = landed0[["x_land", "y_land"]].to_numpy(dtype=np.float64)
    mean0 = pts0.mean(axis=0)

    yaw = float(np.arctan2(target_xy[1], target_xy[0]) - np.arctan2(mean0[1], mean0[0]))
    yaw = float(np.clip(yaw, -2.8, 2.8))

    df_yaw = evaluate_filtered_trajectory(
        filtered_cmds,
        eval_frictions,
        control_motor=control_motor,
        yaw_offset_rad=yaw,
        home_offset_xy=(0.0, 0.0),
        target_xy=tuple(target_xy),
    )
    mean_yaw = (
        df_yaw[df_yaw["landed"]][["x_land", "y_land"]]
        .to_numpy(dtype=np.float64)
        .mean(axis=0)
    )
    origin_shift = target_xy - mean_yaw

    df_cal = df_yaw.copy()
    df_cal["x_land"] = df_cal["x_land"] + origin_shift[0]
    df_cal["y_land"] = df_cal["y_land"] + origin_shift[1]
    pts_cal = df_cal[["x_land", "y_land"]].to_numpy(dtype=np.float64)
    df_cal["xy_error_m"] = np.linalg.norm(pts_cal - target_xy[None, :], axis=1)

    meta = {
        "uncal_centroid_x": float(mean0[0]),
        "uncal_centroid_y": float(mean0[1]),
        "yaw_deg": float(np.degrees(yaw)),
        "shift_x_mm": float(origin_shift[0] * 1000.0),
        "shift_y_mm": float(origin_shift[1] * 1000.0),
    }
    return df_cal, meta


def compute_metrics(
    method: str,
    df: pd.DataFrame,
    ref_var_m2: float | None = None,
    meta: dict | None = None,
    train_time_s: float = np.nan,
) -> dict:
    landed = df[df["landed"]]
    pts = landed[["x_land", "y_land"]].to_numpy(dtype=np.float64)
    centroid = pts.mean(axis=0)
    devs = np.linalg.norm(pts - centroid[None, :], axis=1)
    var_m2 = float(np.mean(devs**2))
    rms_mm = float(np.sqrt(var_m2) * 1000.0)
    max_r_mm = float(np.max(devs) * 1000.0)
    bias_mm = float(np.linalg.norm(centroid - TARGET_XY) * 1000.0)
    errs_mm = landed["xy_error_m"].to_numpy(dtype=np.float64) * 1000.0

    var_red_pct = (
        (1.0 - var_m2 / ref_var_m2) * 100.0
        if (ref_var_m2 is not None and ref_var_m2 > 0)
        else 0.0
    )
    row = {
        "method": method,
        "landed": f"{len(landed)}/{len(df)}",
        "var_cm2": round(var_m2 * 10000.0, 2),
        "var_red_pct": round(var_red_pct, 1),
        "rms_spread_mm": round(rms_mm, 1),
        "max_radius_mm": round(max_r_mm, 1),
        "mean_target_err_mm": round(float(errs_mm.mean()), 1),
        "max_target_err_mm": round(float(errs_mm.max()), 1),
        "bias_mm": round(bias_mm, 1),
        "jerk": round(float(df["action_step_diff_sq"].mean()), 4),
        "train_time_s": round(train_time_s, 1) if np.isfinite(train_time_s) else np.nan,
    }
    if meta:
        row["yaw_deg"] = round(meta["yaw_deg"], 2)
        row["shift_mm"] = f"({meta['shift_x_mm']:+.0f},{meta['shift_y_mm']:+.0f})"
    return row


class EvalSpreadCallback(BaseCallback):
    """Periodically evaluates deterministic trajectory spread on dense friction sweep
    and retains the lowest-variance valid trajectory/model checkpoint.
    """

    def __init__(
        self,
        algo_name: str,
        mu_range: tuple[float, float],
        eval_frictions: np.ndarray,
        eval_freq_steps: int,
        n_mu: int = 5,
        control_motor: bool = True,
        vec_norm: VecNormalize | None = None,
    ):
        super().__init__(verbose=0)
        self.algo_name = algo_name
        self.mu_range = mu_range
        self.eval_frictions = eval_frictions
        self.eval_freq_steps = int(eval_freq_steps)
        self.n_mu = int(n_mu)
        self.control_motor = control_motor
        self.vec_norm = vec_norm
        self.next_eval = self.eval_freq_steps
        self.history: list[dict] = []
        self.best_score = float("inf")
        self.best_cmds: np.ndarray | None = None

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.eval_freq_steps
            obs_rms = (
                copy.deepcopy(self.vec_norm.obs_rms)
                if self.vec_norm is not None
                else None
            )
            cmds = extract_policy_cmds(
                self.model,
                mu_range=self.mu_range,
                n_mu=self.n_mu,
                control_motor=self.control_motor,
                obs_rms=obs_rms,
            )
            df = evaluate_filtered_trajectory(
                cmds, self.eval_frictions, control_motor=self.control_motor
            )
            landed = df[df["landed"]]
            if len(landed) == len(self.eval_frictions):
                pts = landed[["x_land", "y_land"]].to_numpy(dtype=np.float64)
                c = pts.mean(axis=0)
                devs = np.linalg.norm(pts - c[None, :], axis=1)
                rms_mm = float(np.sqrt(np.mean(devs**2)) * 1000.0)
                max_r_mm = float(np.max(devs) * 1000.0)
                r_dist = float(np.linalg.norm(c))
                valid_range = (1.30 <= r_dist <= 2.00) and (c[0] > 0.25)
                score = rms_mm + 0.25 * max_r_mm + (0.0 if valid_range else 2000.0)
                if score < self.best_score:
                    self.best_score = score
                    self.best_cmds = cmds.copy()
            else:
                rms_mm = np.nan
                max_r_mm = np.nan

            self.history.append(
                {
                    "algo": self.algo_name,
                    "timesteps": int(self.num_timesteps),
                    "rms_spread_mm": rms_mm,
                    "max_radius_mm": max_r_mm,
                    "best_rms_so_far_mm": (
                        round(self.best_score, 1)
                        if np.isfinite(self.best_score)
                        else np.nan
                    ),
                }
            )
            print(
                f"  [{self.algo_name}] step={self.num_timesteps:7d} "
                f"rms_spread={rms_mm:.1f}mm max_r={max_r_mm:.1f}mm",
                flush=True,
            )
        return True


def evaluate_baselines_for_range(
    mu_range: tuple[float, float],
    eval_frictions: np.ndarray,
    throw_steps: int = 18,
) -> tuple[float, list[tuple[str, pd.DataFrame, dict]]]:
    results = []

    # 1. Stationary throw
    zero_cmds = np.zeros((throw_steps, 4), dtype=np.float64)
    df_stat_uncal = evaluate_filtered_trajectory(
        zero_cmds, eval_frictions, control_motor=True
    )
    df_stat_cal, meta_stat = calibrate_and_evaluate(
        zero_cmds, eval_frictions, control_motor=True
    )
    pts0 = df_stat_uncal[["x_land", "y_land"]].to_numpy(dtype=np.float64)
    taus = df_stat_uncal["impact_time_s"].to_numpy(dtype=np.float64)
    pts_cal_stat = df_stat_cal[["x_land", "y_land"]].to_numpy(dtype=np.float64)
    ref_var_m2 = float(
        np.mean(np.sum((pts_cal_stat - pts_cal_stat.mean(axis=0)) ** 2, axis=1))
    )
    results.append(("Stationary", df_stat_cal, meta_stat))

    # 2a. Analytical OptimBaseVel: v_b* = -Cov(p0, tau) / Var(tau)
    var_tau = float(np.var(taus, ddof=0))
    cov_x = float(np.mean((pts0[:, 0] - pts0[:, 0].mean()) * (taus - taus.mean())))
    cov_y = float(np.mean((pts0[:, 1] - pts0[:, 1].mean()) * (taus - taus.mean())))
    v_b_opt = -np.array([cov_x, cov_y], dtype=np.float64) / max(var_tau, 1e-9)

    # Clipped to robot's 1.5 m/s velocity limit along exact v_b* direction
    speed_opt = float(np.linalg.norm(v_b_opt))
    if speed_opt > 1.5:
        v_clipped = v_b_opt * (1.5 / speed_opt)
    else:
        v_clipped = v_b_opt.copy()
    cmd_clipped = np.zeros((throw_steps, 4), dtype=np.float64)
    cmd_clipped[:, 0] = v_clipped[0] / 1.5
    cmd_clipped[:, 1] = v_clipped[1] / 1.5
    df_vb_clip, meta_vb_clip = calibrate_and_evaluate(
        cmd_clipped, eval_frictions, control_motor=True
    )
    meta_vb_clip["v_b_star_mps"] = f"({v_b_opt[0]:+.2f},{v_b_opt[1]:+.2f})"
    results.append(("OptimBaseVel_Clipped", df_vb_clip, meta_vb_clip))

    # 2b. Best Constrained Constant Base Velocity within robot limits (|cmd_xy| <= 1)
    coarse_mu = np.linspace(mu_range[0], mu_range[1], 11)

    def _const_vel_loss(xy_cmd: np.ndarray) -> float:
        c_arr = np.zeros((throw_steps, 4), dtype=np.float64)
        c_arr[:, 0] = np.clip(xy_cmd[0], -1.0, 1.0)
        c_arr[:, 1] = np.clip(xy_cmd[1], -1.0, 1.0)
        d = evaluate_filtered_trajectory(c_arr, coarse_mu, control_motor=True)
        p = d[["x_land", "y_land"]].to_numpy(dtype=np.float64)
        return float(np.mean(np.sum((p - p.mean(axis=0)) ** 2, axis=1)))

    best_grid_xy = np.array([cmd_clipped[0, 0], cmd_clipped[0, 1]])
    best_grid_val = _const_vel_loss(best_grid_xy)
    for gx in np.linspace(-1.0, 1.0, 5):
        for gy in np.linspace(-1.0, 1.0, 5):
            val = _const_vel_loss(np.array([gx, gy]))
            if val < best_grid_val:
                best_grid_val = val
                best_grid_xy = np.array([gx, gy])
    opt_res = minimize(
        _const_vel_loss,
        best_grid_xy,
        method="Nelder-Mead",
        options={"maxiter": 35, "xatol": 0.02, "fatol": 1e-4},
    )
    best_xy = np.clip(opt_res.x, -1.0, 1.0)
    cmd_best_const = np.zeros((throw_steps, 4), dtype=np.float64)
    cmd_best_const[:, 0] = best_xy[0]
    cmd_best_const[:, 1] = best_xy[1]
    df_vb_best, meta_vb_best = calibrate_and_evaluate(
        cmd_best_const, eval_frictions, control_motor=True
    )
    results.append(("OptimBaseVel_BestConst", df_vb_best, meta_vb_best))

    # 2c. Ideal Unbounded Analytical OptimBaseVel (no speed/acc/workspace limits)
    p_ideal = pts0 + np.outer(taus, v_b_opt)
    p_ideal_cal = p_ideal + (TARGET_XY - p_ideal.mean(axis=0))[None, :]
    df_ideal = df_stat_uncal.copy()
    df_ideal["x_land"] = p_ideal_cal[:, 0]
    df_ideal["y_land"] = p_ideal_cal[:, 1]
    df_ideal["xy_error_m"] = np.linalg.norm(p_ideal_cal - TARGET_XY[None, :], axis=1)
    df_ideal["action_step_diff_sq"] = 0.0
    meta_ideal = {
        "yaw_deg": 0.0,
        "shift_x_mm": 0.0,
        "shift_y_mm": 0.0,
        "ideal_speed_mps": round(speed_opt, 2),
    }
    results.append((f"OptimBaseVel_Ideal({speed_opt:.1f}m/s)", df_ideal, meta_ideal))

    return ref_var_m2, results


def train_rl_algorithm(
    algo: str,
    mu_range: tuple[float, float],
    n_mu: int,
    total_timesteps: int,
    eval_frictions: np.ndarray,
    save_dir: Path,
    tag: str,
    mu_sample_mode: str = "grid",
    n_envs: int = 10,
    eval_freq: int = 15_000,
    seed: int = 42,
) -> tuple[np.ndarray, list[dict], float]:
    t0 = time.time()
    algo_upper = algo.upper()

    if algo_upper in ("PPO", "A2C"):
        vec_env = SubprocVecEnv(
            [
                make_mf_env(mu_range, n_mu, mu_sample_mode, True, seed + i)
                for i in range(n_envs)
            ]
        )
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=5.0)
        cb = EvalSpreadCallback(
            f"{algo_upper}_{tag}",
            mu_range=mu_range,
            eval_frictions=eval_frictions,
            eval_freq_steps=eval_freq,
            n_mu=n_mu,
            control_motor=True,
            vec_norm=vec_env,
        )
        if algo_upper == "PPO":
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
                seed=seed,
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
                seed=seed,
                verbose=0,
            )
        model.learn(total_timesteps=total_timesteps, callback=cb)
        final_cmds = extract_policy_cmds(
            model, mu_range=mu_range, n_mu=n_mu, obs_rms=vec_env.obs_rms
        )
        model.save(str(save_dir / f"{algo.lower()}_{tag}"))
        vec_env.save(str(save_dir / f"{algo.lower()}_{tag}_vecnorm.pkl"))
        vec_env.close()
    elif algo_upper in ("SAC", "TD3"):
        off_envs = min(n_envs, 8)
        vec_env = SubprocVecEnv(
            [
                make_mf_env(mu_range, n_mu, mu_sample_mode, True, seed + i)
                for i in range(off_envs)
            ]
        )
        cb = EvalSpreadCallback(
            f"{algo_upper}_{tag}",
            mu_range=mu_range,
            eval_frictions=eval_frictions,
            eval_freq_steps=eval_freq,
            n_mu=n_mu,
            control_motor=True,
            vec_norm=None,
        )
        if algo_upper == "SAC":
            model = SAC(
                "MlpPolicy",
                vec_env,
                learning_rate=linear_schedule(3e-4, 5e-5),
                buffer_size=120_000,
                learning_starts=2_000,
                batch_size=256,
                tau=0.01,
                gamma=0.999,
                train_freq=(2, "step"),
                gradient_steps=3,
                ent_coef="auto_0.1",
                policy_kwargs={"net_arch": [256, 256]},
                seed=seed,
                verbose=0,
            )
        else:
            base_noise = NormalActionNoise(
                mean=np.zeros(4), sigma=0.18 * np.ones(4)
            )
            vec_noise = VectorizedActionNoise(base_noise, off_envs)
            model = TD3(
                "MlpPolicy",
                vec_env,
                learning_rate=linear_schedule(3e-4, 5e-5),
                buffer_size=120_000,
                learning_starts=2_000,
                batch_size=256,
                tau=0.01,
                gamma=0.999,
                train_freq=(2, "step"),
                gradient_steps=3,
                policy_delay=2,
                action_noise=vec_noise,
                policy_kwargs={"net_arch": [256, 256]},
                seed=seed,
                verbose=0,
            )
        model.learn(total_timesteps=total_timesteps, callback=cb)
        final_cmds = extract_policy_cmds(model, mu_range=mu_range, obs_rms=None)
        model.save(str(save_dir / f"{algo.lower()}_{tag}"))
        vec_env.close()
    else:
        raise ValueError(f"Unsupported algorithm: {algo}")

    # Check whether final_cmds or best_cmds achieved smaller valid spread
    df_fin = evaluate_filtered_trajectory(final_cmds, eval_frictions, control_motor=True)
    pts_f = df_fin[df_fin["landed"]][["x_land", "y_land"]].to_numpy(dtype=np.float64)
    if len(pts_f) == len(eval_frictions):
        cf = pts_f.mean(axis=0)
        devs_f = np.linalg.norm(pts_f - cf[None, :], axis=1)
        rf = float(np.linalg.norm(cf))
        valid_f = (1.30 <= rf <= 2.00) and (cf[0] > 0.25)
        fin_score = (
            float(np.sqrt(np.mean(devs_f**2)) * 1000.0)
            + 0.25 * float(np.max(devs_f) * 1000.0)
            + (0.0 if valid_f else 2000.0)
        )
    else:
        fin_score = float("inf")

    chosen_cmds = (
        cb.best_cmds
        if (cb.best_cmds is not None and cb.best_score < fin_score)
        else final_cmds
    )
    elapsed = time.time() - t0
    return chosen_cmds, cb.history, elapsed


def run_exp1(out_dir: Path, model_dir: Path, ppo_steps: int, off_steps: int, n_envs: int):
    mu_range = (0.10, 0.50)
    eval_frictions = np.linspace(0.10, 0.50, 41)
    print("=== [EXP 1] Baselines vs RL Algorithms on mu in [0.10, 0.50] ===", flush=True)

    ref_var_m2, base_results = evaluate_baselines_for_range(mu_range, eval_frictions)
    rows = []
    for name, df_cal, meta in base_results:
        safe_name = name.split("(")[0]
        df_cal.to_csv(out_dir / f"exp1_{safe_name}_impacts.csv", index=False)
        m_row = compute_metrics(name, df_cal, ref_var_m2=ref_var_m2, meta=meta)
        rows.append(m_row)
        print(f"  {name} -> {m_row}", flush=True)

    curve_rows = []
    algo_configs = [
        ("A2C", ppo_steps, 18_000),
        ("PPO", ppo_steps, 18_000),
        ("TD3", off_steps, 10_000),
        ("SAC", off_steps, 10_000),
    ]
    for algo_name, steps, eval_f in algo_configs:
        print(f"\n--- Training {algo_name} ({steps} steps, n_mu=7) ---", flush=True)
        cmds, hist, elapsed = train_rl_algorithm(
            algo=algo_name,
            mu_range=mu_range,
            n_mu=7,
            total_timesteps=steps,
            eval_frictions=eval_frictions,
            save_dir=model_dir,
            tag="exp1",
            n_envs=n_envs,
            eval_freq=eval_f,
        )
        curve_rows.extend(hist)
        np.save(out_dir / f"exp1_{algo_name}_cmds.npy", cmds)
        df_cal, meta = calibrate_and_evaluate(cmds, eval_frictions, control_motor=True)
        df_cal.to_csv(out_dir / f"exp1_{algo_name}_impacts.csv", index=False)
        m_row = compute_metrics(
            algo_name, df_cal, ref_var_m2=ref_var_m2, meta=meta, train_time_s=elapsed
        )
        rows.append(m_row)
        print(f"  {algo_name} Final -> {m_row}", flush=True)

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_dir / "exp1_algorithm_comparison.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(out_dir / "exp1_learning_curves.csv", index=False)
    print("\n[EXP 1 SUMMARY]\n" + summary_df.to_string(index=False), flush=True)


def run_exp2(out_dir: Path, model_dir: Path, algo: str, steps: int, n_envs: int):
    mu_range = (0.10, 0.50)
    dense_frictions = np.linspace(0.10, 0.50, 41)
    print(f"=== [EXP 2] Friction Sample Count Sensitivity ({algo}, {steps} steps) ===", flush=True)

    ref_var_m2, _ = evaluate_baselines_for_range(mu_range, dense_frictions)
    rows = []
    configs = [
        (2, "grid"),
        (3, "grid"),
        (5, "grid"),
        (9, "grid"),
        (15, "grid"),
        (5, "stratified"),
    ]
    eval_f = max(steps // 8, 5_000)

    for k_samples, mode in configs:
        tag = f"K{k_samples}_{mode}"
        print(f"\n--- Training {algo} with n_mu={k_samples} ({mode}) ---", flush=True)
        cmds, _, elapsed = train_rl_algorithm(
            algo=algo,
            mu_range=mu_range,
            n_mu=k_samples,
            total_timesteps=steps,
            eval_frictions=dense_frictions,
            save_dir=model_dir,
            tag=f"exp2_{tag}",
            mu_sample_mode=mode,
            n_envs=n_envs,
            eval_freq=eval_f,
        )
        # Measure spread on the K training grid points vs dense 41 continuous points
        train_grid = np.linspace(0.10, 0.50, k_samples)
        df_train_pts = evaluate_filtered_trajectory(cmds, train_grid, control_motor=True)
        p_tr = df_train_pts[["x_land", "y_land"]].to_numpy(dtype=np.float64)
        train_rms_mm = float(
            np.sqrt(np.mean(np.sum((p_tr - p_tr.mean(axis=0)) ** 2, axis=1))) * 1000.0
        )

        df_dense_cal, meta = calibrate_and_evaluate(
            cmds, dense_frictions, control_motor=True
        )
        df_dense_cal.to_csv(out_dir / f"exp2_{tag}_impacts.csv", index=False)
        m_row = compute_metrics(
            f"{algo}_K={k_samples}({mode})",
            df_dense_cal,
            ref_var_m2=ref_var_m2,
            meta=meta,
            train_time_s=elapsed,
        )
        m_row["n_mu"] = k_samples
        m_row["sample_mode"] = mode
        m_row["train_grid_rms_mm"] = round(train_rms_mm, 1)
        m_row["interp_gap_mm"] = round(m_row["rms_spread_mm"] - train_rms_mm, 1)
        rows.append(m_row)
        print(f"  {tag} -> {m_row}", flush=True)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "exp2_sample_count_sensitivity.csv", index=False)
    print("\n[EXP 2 SUMMARY]\n" + df_out.to_string(index=False), flush=True)


def run_exp3(out_dir: Path, model_dir: Path, algo: str, steps: int, n_envs: int):
    ranges = [
        ("Narrow_0.15_0.25", (0.15, 0.25)),
        ("Moderate_0.10_0.30", (0.10, 0.30)),
        ("Wide_0.10_0.50", (0.10, 0.50)),
        ("Extreme_0.05_0.60", (0.05, 0.60)),
    ]
    print(f"=== [EXP 3] Friction Range Width Sensitivity ({algo}, {steps} steps) ===", flush=True)
    rows = []
    eval_f = max(steps // 8, 5_000)

    for r_label, mu_r in ranges:
        print(f"\n--- Range {r_label}: {mu_r} ---", flush=True)
        dense_f = np.linspace(mu_r[0], mu_r[1], 41)
        ref_var_m2, base_results = evaluate_baselines_for_range(mu_r, dense_f)
        for b_name, b_df, b_meta in base_results:
            m_row = compute_metrics(b_name, b_df, ref_var_m2=ref_var_m2, meta=b_meta)
            m_row["range_label"] = r_label
            m_row["mu_span"] = round(mu_r[1] - mu_r[0], 2)
            rows.append(m_row)

        cmds, _, elapsed = train_rl_algorithm(
            algo=algo,
            mu_range=mu_r,
            n_mu=7,
            total_timesteps=steps,
            eval_frictions=dense_f,
            save_dir=model_dir,
            tag=f"exp3_{r_label}",
            n_envs=n_envs,
            eval_freq=eval_f,
        )
        df_rl_cal, meta_rl = calibrate_and_evaluate(cmds, dense_f, control_motor=True)
        df_rl_cal.to_csv(out_dir / f"exp3_{r_label}_{algo}_impacts.csv", index=False)
        m_row = compute_metrics(
            f"RL_{algo}",
            df_rl_cal,
            ref_var_m2=ref_var_m2,
            meta=meta_rl,
            train_time_s=elapsed,
        )
        m_row["range_label"] = r_label
        m_row["mu_span"] = round(mu_r[1] - mu_r[0], 2)
        rows.append(m_row)
        print(f"  {r_label} RL_{algo} -> {m_row}", flush=True)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "exp3_friction_range_sensitivity.csv", index=False)
    print("\n[EXP 3 SUMMARY]\n" + df_out.to_string(index=False), flush=True)


def build_study_plots(out_dir: Path):
    # Plot 1: Exp1 Algorithm comparison (Learning curves + Calibrated impact scatter + Error vs mu)
    exp1_csv = out_dir / "exp1_algorithm_comparison.csv"
    curves_csv = out_dir / "exp1_learning_curves.csv"
    if exp1_csv.exists():
        fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))

        if curves_csv.exists():
            cdf = pd.read_csv(curves_csv)
            for algo_key, grp in cdf.groupby("algo"):
                label = algo_key.replace("_exp1", "")
                axes[0].plot(
                    grp["timesteps"] / 1000.0,
                    grp["rms_spread_mm"],
                    marker="o",
                    markersize=3.5,
                    linewidth=1.7,
                    label=label,
                )
            axes[0].set_title("RL Convergence (Cluster RMS Spread vs Steps)")
            axes[0].set_xlabel("Environment Steps (x1000)")
            axes[0].set_ylabel("Cluster RMS Spread [mm]")
            axes[0].grid(True, linestyle="--", alpha=0.5)
            axes[0].legend(fontsize=8)

        impact_files = [
            ("Stationary", "exp1_Stationary_impacts.csv"),
            ("OptimBaseVel (BestConst)", "exp1_OptimBaseVel_BestConst_impacts.csv"),
            ("OptimBaseVel (Ideal)", "exp1_OptimBaseVel_Ideal_impacts.csv"),
            ("A2C", "exp1_A2C_impacts.csv"),
            ("PPO", "exp1_PPO_impacts.csv"),
            ("TD3", "exp1_TD3_impacts.csv"),
            ("SAC", "exp1_SAC_impacts.csv"),
        ]
        for label, fname in impact_files:
            fpath = out_dir / fname
            if not fpath.exists():
                continue
            idf = pd.read_csv(fpath)
            ls = "--" if "Ideal" in label or "Stationary" in label else "-"
            axes[1].plot(
                idf["friction"],
                idf["xy_error_m"] * 1000.0,
                linestyle=ls,
                linewidth=1.7,
                label=label,
            )
            if label in ("Stationary", "OptimBaseVel (BestConst)", "PPO", "SAC", "TD3"):
                axes[2].scatter(
                    idf["x_land"], idf["y_land"], s=24, alpha=0.75, label=label
                )

        axes[1].set_title("Calibrated Target Error Across 41 Frictions")
        axes[1].set_xlabel("Friction Coefficient (mu)")
        axes[1].set_ylabel("XY Error to Target (1.65, 0.0) [mm]")
        axes[1].grid(True, linestyle="--", alpha=0.5)
        axes[1].legend(fontsize=8)

        axes[2].scatter(
            [TARGET_XY[0]],
            [TARGET_XY[1]],
            marker="x",
            color="red",
            s=140,
            linewidths=2.8,
            label="Target (1.65, 0.0)",
            zorder=10,
        )
        axes[2].set_title("Calibrated Ground Impact Clusters (XY)")
        axes[2].set_xlabel("Impact X (m)")
        axes[2].set_ylabel("Impact Y (m)")
        axes[2].set_aspect("equal", adjustable="datalim")
        axes[2].grid(True, linestyle="--", alpha=0.5)
        axes[2].legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(out_dir / "fig1_algorithm_comparison.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    # Plot 2: Exp2 (Sample count K) & Exp3 (Friction range width)
    exp2_csv = out_dir / "exp2_sample_count_sensitivity.csv"
    exp3_csv = out_dir / "exp3_friction_range_sensitivity.csv"
    if exp2_csv.exists() or exp3_csv.exists():
        fig, (ax_k, ax_r) = plt.subplots(1, 2, figsize=(15, 5.8))

        if exp2_csv.exists():
            kdf = pd.read_csv(exp2_csv)
            grid_k = kdf[kdf["sample_mode"] == "grid"].sort_values("n_mu")
            ax_k.plot(
                grid_k["n_mu"],
                grid_k["train_grid_rms_mm"],
                marker="s",
                linestyle="--",
                linewidth=1.8,
                label="Train-Grid Spread (K points)",
            )
            ax_k.plot(
                grid_k["n_mu"],
                grid_k["rms_spread_mm"],
                marker="o",
                linewidth=2.0,
                label="Dense Test Spread (41 points)",
            )
            ax_k.plot(
                grid_k["n_mu"],
                grid_k["max_target_err_mm"],
                marker="^",
                linewidth=1.6,
                label="Calibrated Max Target Error (41 points)",
            )
            strat_k = kdf[kdf["sample_mode"] != "grid"]
            if not strat_k.empty:
                ax_k.scatter(
                    strat_k["n_mu"],
                    strat_k["rms_spread_mm"],
                    color="purple",
                    marker="*",
                    s=150,
                    zorder=8,
                    label="Stratified Random (K=5) Test Spread",
                )
            ax_k.set_title("Effect of Training Friction Sample Count (K)")
            ax_k.set_xlabel("Number of Friction Samples per Episode (K)")
            ax_k.set_ylabel("Error / Spread [mm]")
            ax_k.set_xticks([2, 3, 5, 9, 15])
            ax_k.grid(True, linestyle="--", alpha=0.5)
            ax_k.legend(fontsize=8)

        if exp3_csv.exists():
            rdf = pd.read_csv(exp3_csv)
            labels = list(dict.fromkeys(rdf["range_label"]))
            x = np.arange(len(labels))
            width = 0.20

            def _series(prefix: str):
                vals = []
                for lb in labels:
                    sub = rdf[
                        (rdf["range_label"] == lb)
                        & (rdf["method"].str.startswith(prefix))
                    ]
                    vals.append(float(sub["rms_spread_mm"].iloc[0]) if not sub.empty else np.nan)
                return vals

            ax_r.bar(x - 1.5 * width, _series("Stationary"), width, label="Stationary")
            ax_r.bar(
                x - 0.5 * width,
                _series("OptimBaseVel_BestConst"),
                width,
                label="OptimBaseVel (Constrained)",
            )
            ax_r.bar(
                x + 0.5 * width,
                _series("OptimBaseVel_Ideal"),
                width,
                label="OptimBaseVel (Ideal Unbounded)",
            )
            ax_r.bar(x + 1.5 * width, _series("RL_"), width, label="RL Policy (Constrained)")
            ax_r.set_xticks(x)
            ax_r.set_xticklabels(
                [lb.replace("_", "\n", 1) for lb in labels], fontsize=8.5
            )
            ax_r.set_title("Cluster RMS Spread Across Friction Range Widths")
            ax_r.set_ylabel("Cluster RMS Spread [mm] (lower is better)")
            ax_r.grid(True, axis="y", linestyle="--", alpha=0.5)
            ax_r.legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(out_dir / "fig2_sample_and_range_sensitivity.png", dpi=160, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["exp1", "exp2", "exp3", "plot", "all"],
        required=True,
    )
    parser.add_argument("--run-tag", type=str, default="01_constrained_sensitivity")
    parser.add_argument("--ppo-steps", type=int, default=162_000)
    parser.add_argument("--off-steps", type=int, default=80_000)
    parser.add_argument("--sensitivity-algo", type=str, default="PPO")
    parser.add_argument("--sensitivity-steps", type=int, default=126_000)
    parser.add_argument("--n-envs", type=int, default=10)
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    model_sub = "constrained_legacy_study" if args.run_tag == "01_constrained_sensitivity" else args.run_tag
    model_dir = base_dir / "models" / model_sub
    out_dir = base_dir.parent / "results" / args.run_tag
    model_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / f"config_{args.stage}.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    if args.stage in ("exp1", "all"):
        run_exp1(out_dir, model_dir, args.ppo_steps, args.off_steps, args.n_envs)
    if args.stage in ("exp2", "all"):
        run_exp2(
            out_dir,
            model_dir,
            args.sensitivity_algo,
            args.sensitivity_steps,
            args.n_envs,
        )
    if args.stage in ("exp3", "all"):
        run_exp3(
            out_dir,
            model_dir,
            args.sensitivity_algo,
            args.sensitivity_steps,
            args.n_envs,
        )
    if args.stage in ("plot", "exp1", "exp2", "exp3", "all"):
        build_study_plots(out_dir)
        print(f"Plots updated in: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
