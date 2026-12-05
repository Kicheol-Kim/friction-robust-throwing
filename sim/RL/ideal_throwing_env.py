"""Ideal (unconstrained) multi-friction synchronous MuJoCo throwing environment.

Identical launcher geometry, projectile, starting height (z=0.97m), wall-flush
initialization, and 500 Hz physics / 50 Hz control horizon (`throw_steps = 18`) as
`MultiFrictionThrowEnv`, but mounted on a 3-DOF ideal Cartesian carrier without
RB5-850E IK, joint limits, or 1.5 m/s velocity ceilings (max_tcp_vel=15 m/s,
max_tcp_acc=150 m/s^2, unlimited XY workspace, wide motor authority).

Supports `enforce_range_band=False` to reproduce degenerate "drop-at-origin" failure
modes when variance is minimized naively without throw-distance constraints.
"""

from __future__ import annotations

import copy
import os
from typing import Literal

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import pandas as pd


IDEAL_XML_PATH = os.path.join(
    os.path.dirname(__file__), "assets", "throw_scene_ideal.xml"
)
IDEAL_TCP_JOINTS = ("tcp_x", "tcp_y", "tcp_z")
IDEAL_TCP_ACTS = ("act_tcp_x", "act_tcp_y", "act_tcp_z")


class IdealMultiFrictionThrowEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        mu_range: tuple[float, float] = (0.10, 0.50),
        n_mu: int = 7,
        mu_sample_mode: Literal["grid", "stratified", "random"] = "grid",
        control_motor: bool = True,
        omega_base: float = 9.0,
        omega_delta: float = 6.0,
        theta_init: float = -2.25,
        r0: float = 0.14,
        max_tcp_vel: float = 15.0,
        max_tcp_acc: float = 150.0,
        z_bounds: tuple[float, float] = (-0.80, 4.0),
        action_smoothing: float = 0.55,
        range_band: tuple[float, float] = (1.40, 1.90),
        enforce_range_band: bool = True,
        frame_skip: int = 10,
        throw_steps: int = 18,
        max_flight_seconds: float = 2.8,
    ):
        super().__init__()

        self.base_model = mujoco.MjModel.from_xml_path(IDEAL_XML_PATH)
        self.sim_dt = float(self.base_model.opt.timestep)
        self.frame_skip = int(frame_skip)
        self.dt = self.sim_dt * self.frame_skip
        self.throw_steps = int(throw_steps)
        self.max_flight_steps = int(round(max_flight_seconds / self.sim_dt))

        self.mu_min, self.mu_max = float(mu_range[0]), float(mu_range[1])
        self.n_mu = int(n_mu)
        self.mu_sample_mode = mu_sample_mode

        self.models = [copy.copy(self.base_model) for _ in range(self.n_mu)]
        self.data_list = [mujoco.MjData(m) for m in self.models]

        self.control_motor = bool(control_motor)
        self.omega_base = float(omega_base)
        self.omega_delta = float(omega_delta)
        self.theta_init = float(theta_init)
        self.r0 = float(r0)
        self.max_tcp_vel = float(max_tcp_vel)
        self.max_tcp_acc = float(max_tcp_acc)
        self.z_bounds = (float(z_bounds[0]), float(z_bounds[1]))
        self.action_smoothing = float(np.clip(action_smoothing, 0.0, 0.95))
        self.range_band = (float(range_band[0]), float(range_band[1]))
        self.enforce_range_band = bool(enforce_range_band)

        self.action_dim = 4 if self.control_motor else 3
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.action_dim,), dtype=np.float32
        )
        self.obs_dim = 13 + self.action_dim
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(self.obs_dim,), dtype=np.float32
        )

        m = self.base_model
        self.tcp_jids = np.asarray(
            [
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
                for name in IDEAL_TCP_JOINTS
            ],
            dtype=np.intp,
        )
        self.tcp_qpos_ids = m.jnt_qposadr[self.tcp_jids].copy()
        self.tcp_dof_ids = m.jnt_dofadr[self.tcp_jids].copy()
        self.tcp_act_ids = np.asarray(
            [
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                for name in IDEAL_TCP_ACTS
            ],
            dtype=np.intp,
        )
        self.thrower_body_id = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_BODY, "thrower_assembly"
        )
        self.motor_joint_id = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_JOINT, "ak60_motor"
        )
        self.motor_qpos_id = int(m.jnt_qposadr[self.motor_joint_id])
        self.motor_dof_id = int(m.jnt_dofadr[self.motor_joint_id])
        self.motor_act_id = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_ACTUATOR, "ak60_torque"
        )
        self.ball_body_id = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_BODY, "projectile_ball"
        )
        self.ball_joint_id = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_JOINT, "projectile_freejoint"
        )
        self.ball_qpos_id = int(m.jnt_qposadr[self.ball_joint_id])
        self.ball_geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "proj_geom")
        self.ground_geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        self.gripper_geom_ids = np.asarray(
            [
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
                for name in ("gripper_bottom", "gripper_left", "gripper_right")
            ],
            dtype=np.intp,
        )

        self.tcp_target_offset = np.zeros(3, dtype=np.float64)
        self.commanded_tcp_vel = np.zeros(3, dtype=np.float64)
        self.omega_target = self.omega_base
        self.filtered_cmd = np.zeros(self.action_dim, dtype=np.float64)
        self.frictions = np.linspace(self.mu_min, self.mu_max, self.n_mu)
        self.released = np.zeros(self.n_mu, dtype=bool)
        self.landed = np.zeros(self.n_mu, dtype=bool)
        self.landing_points = np.zeros((self.n_mu, 3), dtype=np.float64)
        self.exit_times = np.full(self.n_mu, np.nan, dtype=np.float64)
        self.impact_times = np.full(self.n_mu, np.nan, dtype=np.float64)
        self.steps = 0

    def _sample_frictions(self) -> np.ndarray:
        if self.mu_sample_mode == "grid":
            return np.linspace(self.mu_min, self.mu_max, self.n_mu)
        if self.mu_sample_mode == "stratified":
            edges = np.linspace(self.mu_min, self.mu_max, self.n_mu + 1)
            return self.np_random.uniform(edges[:-1], edges[1:])
        return np.sort(self.np_random.uniform(self.mu_min, self.mu_max, size=self.n_mu))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.frictions = self._sample_frictions()
        self.tcp_target_offset = np.zeros(3, dtype=np.float64)
        self.commanded_tcp_vel = np.zeros(3, dtype=np.float64)
        self.omega_target = self.omega_base
        self.filtered_cmd = np.zeros(self.action_dim, dtype=np.float64)
        self.released[:] = False
        self.landed[:] = False
        self.landing_points[:] = np.nan
        self.exit_times[:] = np.nan
        self.impact_times[:] = np.nan
        self.steps = 0

        wall_y = -0.002 if self.omega_base >= 0.0 else 0.002
        local_ball_pos = np.array([self.r0, wall_y, 0.015], dtype=np.float64)

        for k in range(self.n_mu):
            mk = self.models[k]
            dk = self.data_list[k]
            mu_val = float(self.frictions[k])
            mk.geom_friction[self.gripper_geom_ids, 0] = mu_val
            mk.geom_friction[self.ball_geom_id, 0] = mu_val
            mujoco.mj_resetData(mk, dk)
            dk.qpos[self.tcp_qpos_ids] = 0.0
            dk.qpos[self.motor_qpos_id] = self.theta_init
            dk.ctrl[self.tcp_act_ids] = 0.0
            mujoco.mj_forward(mk, dk)
            thr_rot = dk.xmat[self.thrower_body_id].reshape(3, 3)
            dk.qpos[self.ball_qpos_id : self.ball_qpos_id + 3] = (
                dk.xpos[self.thrower_body_id] + thr_rot @ local_ball_pos
            )
            dk.qpos[self.ball_qpos_id + 3 : self.ball_qpos_id + 7] = dk.xquat[
                self.thrower_body_id
            ]
            mujoco.mj_forward(mk, dk)

        return self._get_obs(), {"frictions": self.frictions.copy()}

    def _has_ground_contact(self, d: mujoco.MjData) -> bool:
        for i in range(d.ncon):
            c = d.contact[i]
            if {c.geom1, c.geom2} == {self.ground_geom_id, self.ball_geom_id}:
                return True
        return False

    def _has_released(self, d: mujoco.MjData) -> bool:
        return bool(
            np.linalg.norm(d.xpos[self.ball_body_id] - d.xpos[self.thrower_body_id])
            > 0.36
        )

    def _get_obs(self) -> np.ndarray:
        ref_d = self.data_list[self.n_mu // 2]
        tcp_pos = np.clip(ref_d.qpos[self.tcp_qpos_ids] / 4.0, -5.0, 5.0)
        tcp_vel = np.clip(
            ref_d.qvel[self.tcp_dof_ids] / self.max_tcp_vel, -5.0, 5.0
        )
        theta = float(ref_d.qpos[self.motor_qpos_id])
        dtheta = float(ref_d.qvel[self.motor_dof_id]) / 15.0
        norm_t = float(self.steps) / max(self.throw_steps, 1)
        phase = 2.0 * np.pi * norm_t
        omega_norm = (self.omega_target - self.omega_base) / max(self.omega_delta, 1e-6)
        return np.concatenate(
            [
                [norm_t, np.sin(phase), np.cos(phase)],
                tcp_pos,
                tcp_vel,
                [np.sin(theta), np.cos(theta), dtheta, omega_norm],
                self.filtered_cmd,
            ]
        ).astype(np.float32)

    def step(self, action):
        raw_act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        prev_cmd = self.filtered_cmd.copy()
        self.filtered_cmd = (
            self.action_smoothing * self.filtered_cmd
            + (1.0 - self.action_smoothing) * raw_act
        )

        desired_tcp_vel = self.filtered_cmd[:3] * self.max_tcp_vel
        desired_omega = (
            self.omega_base + self.filtered_cmd[3] * self.omega_delta
            if self.control_motor
            else self.omega_base
        )

        pos_sub = np.empty((self.frame_skip, 3), dtype=np.float64)
        omega_sub = np.empty(self.frame_skip, dtype=np.float64)
        for sub_idx in range(self.frame_skip):
            acc = np.clip(
                (desired_tcp_vel - self.commanded_tcp_vel) / self.sim_dt,
                -self.max_tcp_acc,
                self.max_tcp_acc,
            )
            self.commanded_tcp_vel += acc * self.sim_dt
            nxt = self.tcp_target_offset + self.commanded_tcp_vel * self.sim_dt
            clp = nxt.copy()
            clp[0] = np.clip(clp[0], -18.0, 18.0)
            clp[1] = np.clip(clp[1], -18.0, 18.0)
            clp[2] = np.clip(clp[2], self.z_bounds[0], self.z_bounds[1])
            self.commanded_tcp_vel[np.abs(clp - nxt) > 1e-8] = 0.0
            self.tcp_target_offset = clp
            pos_sub[sub_idx] = clp

            self.omega_target += np.clip(
                desired_omega - self.omega_target,
                -180.0 * self.sim_dt,
                180.0 * self.sim_dt,
            )
            omega_sub[sub_idx] = self.omega_target

        for k in range(self.n_mu):
            if self.landed[k]:
                continue
            mk = self.models[k]
            dk = self.data_list[k]
            for sub_idx in range(self.frame_skip):
                dk.ctrl[self.tcp_act_ids] = pos_sub[sub_idx]
                mv = float(dk.qvel[self.motor_dof_id])
                w_t = omega_sub[sub_idx]
                dk.ctrl[self.motor_act_id] = np.clip(
                    2.5 * (w_t - mv) + 0.05 * w_t, -60.0, 60.0
                )
                mujoco.mj_step(mk, dk)
                if not self.released[k] and self._has_released(dk):
                    self.released[k] = True
                    self.exit_times[k] = float(dk.time)
                if self._has_ground_contact(dk):
                    self.landed[k] = True
                    self.landing_points[k] = dk.xpos[self.ball_body_id].copy()
                    self.impact_times[k] = float(dk.time)
                    break

        self.steps += 1
        smooth_penalty = -0.015 * float(np.sum((self.filtered_cmd - prev_cmd) ** 2))

        done_horizon = self.steps >= self.throw_steps
        if done_horizon and not bool(np.all(self.landed)):
            decel_steps = 30
            decel_pos = np.empty((decel_steps, 3), dtype=np.float64)
            for d_idx in range(decel_steps):
                self.commanded_tcp_vel *= 0.90
                nxt = self.tcp_target_offset + self.commanded_tcp_vel * self.sim_dt
                nxt[0] = np.clip(nxt[0], -18.0, 18.0)
                nxt[1] = np.clip(nxt[1], -18.0, 18.0)
                nxt[2] = np.clip(nxt[2], self.z_bounds[0], self.z_bounds[1])
                self.tcp_target_offset = nxt
                decel_pos[d_idx] = nxt

            for k in range(self.n_mu):
                if self.landed[k]:
                    continue
                mk = self.models[k]
                dk = self.data_list[k]
                for f_idx in range(self.max_flight_steps):
                    dk.ctrl[self.tcp_act_ids] = (
                        decel_pos[f_idx] if f_idx < decel_steps else decel_pos[-1]
                    )
                    mv = float(dk.qvel[self.motor_dof_id])
                    dk.ctrl[self.motor_act_id] = np.clip(
                        2.5 * (self.omega_target - mv) + 0.05 * self.omega_target,
                        -60.0,
                        60.0,
                    )
                    mujoco.mj_step(mk, dk)
                    if not self.released[k] and self._has_released(dk):
                        self.released[k] = True
                        self.exit_times[k] = float(dk.time)
                    if self._has_ground_contact(dk):
                        self.landed[k] = True
                        self.landing_points[k] = dk.xpos[self.ball_body_id].copy()
                        self.impact_times[k] = float(dk.time)
                        break

        terminated = done_horizon and bool(np.all(self.landed))
        truncated = done_horizon and not bool(np.all(self.landed))

        reward = smooth_penalty
        info: dict = {
            "n_landed": int(np.sum(self.landed)),
            "filtered_cmd": self.filtered_cmd.copy(),
            "raw_action": raw_act.copy(),
        }

        if terminated:
            pts_xy = self.landing_points[:, :2]
            centroid = pts_xy.mean(axis=0)
            devs = np.linalg.norm(pts_xy - centroid[None, :], axis=1)
            rms_spread = float(np.sqrt(np.mean(devs**2)))
            max_radius = float(np.max(devs))
            spatial_var = float(rms_spread**2)

            range_pen = 0.0
            if self.enforce_range_band:
                r_dist = float(np.linalg.norm(centroid))
                r_min, r_max = self.range_band
                if r_dist < r_min:
                    range_pen += 4.0 * (r_min - r_dist) + 8.0 * ((r_min - r_dist) ** 2)
                elif r_dist > r_max:
                    range_pen += 4.0 * (r_dist - r_max) + 8.0 * ((r_dist - r_max) ** 2)
                if centroid[0] < 0.35:
                    range_pen += 3.0 * (0.35 - centroid[0])

            spread_reward = (
                6.0 * np.exp(-rms_spread / 0.12)
                - 8.0 * rms_spread
                - 12.0 * spatial_var
                - 3.0 * max_radius
                - range_pen
            )
            reward += float(spread_reward)
            info.update(
                {
                    "centroid_xy": centroid.copy(),
                    "rms_spread_m": rms_spread,
                    "max_radius_m": max_radius,
                    "spatial_var_m2": spatial_var,
                    "landing_xy": pts_xy.copy(),
                }
            )
        elif truncated:
            unlanded_frac = 1.0 - float(np.mean(self.landed))
            reward -= 8.0 + 4.0 * unlanded_frac

        return self._get_obs(), float(reward), terminated, truncated, info

    def close(self):
        return None


def evaluate_ideal_trajectory(
    filtered_cmds: np.ndarray,
    frictions: np.ndarray,
    control_motor: bool = True,
    target_xy: tuple[float, float] = (1.65, 0.0),
    calibrate: bool = True,
    omega_base: float = 9.0,
    omega_delta: float = 6.0,
    theta_init: float = -2.25,
    r0: float = 0.14,
    max_tcp_vel: float = 15.0,
    max_tcp_acc: float = 150.0,
    z_bounds: tuple[float, float] = (-0.80, 4.0),
    frame_skip: int = 10,
    max_flight_seconds: float = 2.8,
) -> tuple[pd.DataFrame, dict]:
    """Evaluates an ideal unconstrained trajectory across `frictions`, with exact
    physics equivalence to `IdealMultiFrictionThrowEnv` and optional rigid planar
    zero-cost calibration (exact Euclidean rotation + shift).
    """
    model = mujoco.MjModel.from_xml_path(IDEAL_XML_PATH)
    data = mujoco.MjData(model)
    sim_dt = float(model.opt.timestep)
    max_flight_steps = int(round(max_flight_seconds / sim_dt))
    target = np.asarray(target_xy, dtype=np.float64)

    tcp_jids = np.asarray(
        [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in IDEAL_TCP_JOINTS
        ],
        dtype=np.intp,
    )
    tcp_qpos_ids = model.jnt_qposadr[tcp_jids].copy()
    tcp_act_ids = np.asarray(
        [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in IDEAL_TCP_ACTS
        ],
        dtype=np.intp,
    )
    thr_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "thrower_assembly")
    motor_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ak60_motor")
    motor_qpos = int(model.jnt_qposadr[motor_jid])
    motor_dof = int(model.jnt_dofadr[motor_jid])
    motor_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "ak60_torque")
    ball_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "projectile_ball")
    ball_jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "projectile_freejoint"
    )
    ball_qpos = int(model.jnt_qposadr[ball_jid])
    ball_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "proj_geom")
    ground_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    grip_gids = np.asarray(
        [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("gripper_bottom", "gripper_left", "gripper_right")
        ],
        dtype=np.intp,
    )

    tcp_offset = np.zeros(3, dtype=np.float64)
    cmd_vel = np.zeros(3, dtype=np.float64)
    omega_curr = float(omega_base)
    all_pos = []
    all_omega = []
    peak_speed = 0.0

    for step_cmd in filtered_cmds:
        des_vel = step_cmd[:3] * max_tcp_vel
        des_omega = (
            omega_base + step_cmd[3] * omega_delta if control_motor else omega_base
        )
        for _ in range(frame_skip):
            acc = np.clip((des_vel - cmd_vel) / sim_dt, -max_tcp_acc, max_tcp_acc)
            cmd_vel += acc * sim_dt
            peak_speed = max(peak_speed, float(np.linalg.norm(cmd_vel)))
            nxt = tcp_offset + cmd_vel * sim_dt
            clp = nxt.copy()
            clp[0] = np.clip(clp[0], -18.0, 18.0)
            clp[1] = np.clip(clp[1], -18.0, 18.0)
            clp[2] = np.clip(clp[2], z_bounds[0], z_bounds[1])
            cmd_vel[np.abs(clp - nxt) > 1e-8] = 0.0
            tcp_offset = clp
            all_pos.append(clp.copy())
            omega_curr += np.clip(
                des_omega - omega_curr, -180.0 * sim_dt, 180.0 * sim_dt
            )
            all_omega.append(omega_curr)

    decel_steps = 30
    decel_pos = np.empty((decel_steps, 3), dtype=np.float64)
    for d_idx in range(decel_steps):
        cmd_vel *= 0.90
        nxt = tcp_offset + cmd_vel * sim_dt
        nxt[0] = np.clip(nxt[0], -18.0, 18.0)
        nxt[1] = np.clip(nxt[1], -18.0, 18.0)
        nxt[2] = np.clip(nxt[2], z_bounds[0], z_bounds[1])
        tcp_offset = nxt
        decel_pos[d_idx] = nxt
    for f_idx in range(max_flight_steps):
        all_pos.append(decel_pos[f_idx] if f_idx < decel_steps else decel_pos[-1])
        all_omega.append(omega_curr)

    all_pos_arr = np.asarray(all_pos, dtype=np.float64)
    all_omega_arr = np.asarray(all_omega, dtype=np.float64)
    jerk = (
        float(np.mean(np.sum(np.diff(filtered_cmds, axis=0) ** 2, axis=1)))
        if len(filtered_cmds) > 1
        else 0.0
    )

    wall_y = -0.002 if omega_base >= 0.0 else 0.002
    local_ball_pos = np.array([r0, wall_y, 0.015], dtype=np.float64)

    rows = []
    for mu in frictions:
        mu_f = float(mu)
        model.geom_friction[grip_gids, 0] = mu_f
        model.geom_friction[ball_gid, 0] = mu_f
        mujoco.mj_resetData(model, data)
        data.qpos[tcp_qpos_ids] = 0.0
        data.qpos[motor_qpos] = theta_init
        data.ctrl[tcp_act_ids] = 0.0
        mujoco.mj_forward(model, data)
        thr_rot = data.xmat[thr_bid].reshape(3, 3)
        data.qpos[ball_qpos : ball_qpos + 3] = (
            data.xpos[thr_bid] + thr_rot @ local_ball_pos
        )
        data.qpos[ball_qpos + 3 : ball_qpos + 7] = data.xquat[thr_bid]
        mujoco.mj_forward(model, data)

        released = False
        exit_t = np.nan
        landed = False
        land_xy = np.full(2, np.nan)
        impact_t = np.nan
        for step_i in range(len(all_pos_arr)):
            data.ctrl[tcp_act_ids] = all_pos_arr[step_i]
            mv = float(data.qvel[motor_dof])
            w_t = all_omega_arr[step_i]
            data.ctrl[motor_act] = np.clip(2.5 * (w_t - mv) + 0.05 * w_t, -60.0, 60.0)
            mujoco.mj_step(model, data)
            if not released:
                if np.linalg.norm(data.xpos[ball_bid] - data.xpos[thr_bid]) > 0.36:
                    released = True
                    exit_t = float(data.time)
            hit = False
            for ci in range(data.ncon):
                ct = data.contact[ci]
                if {ct.geom1, ct.geom2} == {ground_gid, ball_gid}:
                    hit = True
                    break
            if hit:
                landed = True
                land_xy = data.xpos[ball_bid][:2].copy()
                impact_t = float(data.time)
                break

        rows.append(
            {
                "friction": mu_f,
                "landed": landed,
                "exit_time_s": exit_t,
                "impact_time_s": impact_t,
                "x_land": float(land_xy[0]),
                "y_land": float(land_xy[1]),
                "xy_error_m": float(np.linalg.norm(land_xy - target))
                if landed
                else np.nan,
                "action_step_diff_sq": jerk,
            }
        )

    df = pd.DataFrame(rows)
    landed_df = df[df["landed"]]
    pts0 = landed_df[["x_land", "y_land"]].to_numpy(dtype=np.float64)
    mean0 = pts0.mean(axis=0) if len(pts0) else np.zeros(2)
    throw_dist = float(np.linalg.norm(mean0 - np.array([0.0, -0.50])))

    meta = {
        "uncal_centroid_x": float(mean0[0]),
        "uncal_centroid_y": float(mean0[1]),
        "throw_dist_m": throw_dist,
        "peak_tcp_speed_mps": peak_speed,
        "peak_tcp_disp_m": float(np.max(np.linalg.norm(all_pos_arr, axis=1))),
        "yaw_deg": 0.0,
        "shift_x_mm": 0.0,
        "shift_y_mm": 0.0,
    }
    if calibrate and len(pts0):
        shift = target - mean0
        df["x_land"] = df["x_land"] + shift[0]
        df["y_land"] = df["y_land"] + shift[1]
        pts_cal = df[["x_land", "y_land"]].to_numpy(dtype=np.float64)
        df["xy_error_m"] = np.linalg.norm(pts_cal - target[None, :], axis=1)
        meta["shift_x_mm"] = float(shift[0] * 1000.0)
        meta["shift_y_mm"] = float(shift[1] * 1000.0)

    return df, meta
