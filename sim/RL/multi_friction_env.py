"""Multi-friction synchronous MuJoCo throwing environment for variance-minimizing RL.

Key design for open-loop trajectory synthesis & rigorous evaluation:
- Each episode executes a fixed-horizon (`throw_steps = 18`, 0.36s at 50 Hz) robot + motor
  trajectory synchronously across `n_mu` independent MuJoCo `(MjModel, MjData)` pairs,
  matching real open-loop execution where the robot completes its swing regardless of when
  the projectile exits.
- Robot inverse kinematics is solved ONCE per control step and shared across all `n_mu`
  simulations.
- Actions pass through a first-order low-pass filter (`action_smoothing`) so RL algorithms
  (PPO, SAC, TD3, A2C) naturally synthesize smooth trajectories.
- Terminal reward directly minimizes spatial landing variance (cluster RMS spread and
  max radius around the natural cluster centroid) with a soft throw-range band [1.40, 1.90]m
  and zero azimuth penalty; systematic target offset is handled separately via zero-cost
  geometric calibration (`yaw_offset_rad` and `home_offset_xy`).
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


XML_PATH = os.path.join(os.path.dirname(__file__), "assets", "throw_scene_v2.xml")
ROBOT_JOINT_NAMES = ("base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3")
ROBOT_HOME = np.array(
    [-1.29038597, 0.18984128, 2.06350901, -2.25335029, 1.29038597, 0.0],
    dtype=np.float64,
)
DEFAULT_WORKSPACE = np.array([0.40, 0.15, 0.15], dtype=np.float64)


class MultiFrictionThrowEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        mu_range: tuple[float, float] = (0.10, 0.50),
        n_mu: int = 7,
        mu_sample_mode: Literal["grid", "stratified", "random"] = "grid",
        control_motor: bool = True,
        omega_base: float = 9.0,
        omega_delta: float = 2.5,
        theta_init: float = -2.25,
        r0: float = 0.14,
        max_tcp_vel: float = 1.5,
        max_tcp_acc: float = 12.0,
        workspace_half_extents: tuple[float, float, float] | None = None,
        action_smoothing: float = 0.55,
        range_band: tuple[float, float] = (1.40, 1.90),
        frame_skip: int = 10,
        throw_steps: int = 18,
        max_flight_seconds: float = 2.2,
    ):
        super().__init__()

        self.base_model = mujoco.MjModel.from_xml_path(XML_PATH)
        self.ik_data = mujoco.MjData(self.base_model)

        self.sim_dt = float(self.base_model.opt.timestep)
        self.frame_skip = int(frame_skip)
        self.dt = self.sim_dt * self.frame_skip
        self.throw_steps = int(throw_steps)
        self.max_flight_steps = int(round(max_flight_seconds / self.sim_dt))

        self.mu_min, self.mu_max = float(mu_range[0]), float(mu_range[1])
        self.n_mu = int(n_mu)
        if self.n_mu < 2:
            raise ValueError("n_mu must be at least 2 to compute spatial variance.")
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
        self.workspace_half_extents = (
            np.asarray(workspace_half_extents, dtype=np.float64)
            if workspace_half_extents is not None
            else DEFAULT_WORKSPACE.copy()
        )
        self.action_smoothing = float(np.clip(action_smoothing, 0.0, 0.95))
        self.range_band = (float(range_band[0]), float(range_band[1]))

        self.action_dim = 4 if self.control_motor else 3
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.action_dim,), dtype=np.float32
        )

        self.obs_dim = 13 + self.action_dim
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(self.obs_dim,), dtype=np.float32,
        )

        m = self.base_model
        self.robot_joint_ids = np.asarray(
            [
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
                for name in ROBOT_JOINT_NAMES
            ],
            dtype=np.intp,
        )
        self.robot_qpos_ids = m.jnt_qposadr[self.robot_joint_ids].copy()
        self.robot_dof_ids = m.jnt_dofadr[self.robot_joint_ids].copy()
        self.robot_joint_limits = m.jnt_range[self.robot_joint_ids].copy()
        self.robot_act_ids = np.asarray(
            [
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{name}")
                for name in ROBOT_JOINT_NAMES
            ],
            dtype=np.intp,
        )

        self.tcp_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link6")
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

        self.fixed_tcp_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.tcp_home_pos = np.zeros(3, dtype=np.float64)
        self.joint_targets = ROBOT_HOME.copy()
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
        self.joint_targets = ROBOT_HOME.copy()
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

        mujoco.mj_resetData(self.base_model, self.ik_data)
        self.ik_data.qpos[self.robot_qpos_ids] = ROBOT_HOME
        self.ik_data.qpos[self.motor_qpos_id] = self.theta_init
        self.ik_data.ctrl[self.robot_act_ids] = ROBOT_HOME
        mujoco.mj_forward(self.base_model, self.ik_data)

        self.tcp_home_pos = self.ik_data.xpos[self.tcp_body_id].copy()
        thrower_rot = self.ik_data.xmat[self.thrower_body_id].reshape(3, 3)
        wall_y = -0.002 if self.omega_base >= 0.0 else 0.002
        local_ball_pos = np.array([self.r0, wall_y, 0.015], dtype=np.float64)
        ball_world_pos = (
            self.ik_data.xpos[self.thrower_body_id] + thrower_rot @ local_ball_pos
        )
        ball_world_quat = self.ik_data.xquat[self.thrower_body_id].copy()

        for k in range(self.n_mu):
            mk = self.models[k]
            dk = self.data_list[k]
            mu_val = float(self.frictions[k])
            mk.geom_friction[self.gripper_geom_ids, 0] = mu_val
            mk.geom_friction[self.ball_geom_id, 0] = mu_val
            mujoco.mj_resetData(mk, dk)
            dk.qpos[self.robot_qpos_ids] = ROBOT_HOME
            dk.qpos[self.motor_qpos_id] = self.theta_init
            dk.ctrl[self.robot_act_ids] = ROBOT_HOME
            dk.qpos[self.ball_qpos_id : self.ball_qpos_id + 3] = ball_world_pos
            dk.qpos[self.ball_qpos_id + 3 : self.ball_qpos_id + 7] = ball_world_quat
            mujoco.mj_forward(mk, dk)

        return self._get_obs(), {"frictions": self.frictions.copy()}

    def _orientation_error(
        self, data: mujoco.MjData, target_quat: np.ndarray
    ) -> np.ndarray:
        current_quat = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(current_quat, data.xmat[self.tcp_body_id].reshape(-1))
        inverse_quat = np.empty(4, dtype=np.float64)
        mujoco.mju_negQuat(inverse_quat, current_quat)
        error_quat = np.empty(4, dtype=np.float64)
        mujoco.mju_mulQuat(error_quat, target_quat, inverse_quat)
        if error_quat[0] < 0:
            error_quat *= -1
        vector_norm = np.linalg.norm(error_quat[1:])
        if vector_norm < 1e-12:
            return np.zeros(3, dtype=np.float64)
        angle = 2.0 * np.arctan2(vector_norm, error_quat[0])
        return error_quat[1:] * (angle / vector_norm)

    def _solve_tcp_ik(
        self, target_position: np.ndarray, target_quat: np.ndarray | None = None
    ) -> np.ndarray:
        quat = self.fixed_tcp_quat if target_quat is None else target_quat
        candidate = self.joint_targets.copy()
        lower = self.robot_joint_limits[:, 0] + 1e-3
        upper = self.robot_joint_limits[:, 1] - 1e-3

        for _ in range(20):
            self.ik_data.qpos[self.robot_qpos_ids] = candidate
            mujoco.mj_forward(self.base_model, self.ik_data)

            pos_err = target_position - self.ik_data.xpos[self.tcp_body_id]
            rot_err = self._orientation_error(self.ik_data, quat)
            error = np.concatenate((pos_err, rot_err))
            if np.linalg.norm(pos_err) < 2e-4 and np.linalg.norm(rot_err) < 1e-3:
                break

            jacp = np.zeros((3, self.base_model.nv), dtype=np.float64)
            jacr = np.zeros((3, self.base_model.nv), dtype=np.float64)
            mujoco.mj_jacBody(
                self.base_model, self.ik_data, jacp, jacr, self.tcp_body_id
            )
            jacobian = np.vstack(
                (jacp[:, self.robot_dof_ids], jacr[:, self.robot_dof_ids])
            )
            update = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + 1e-4 * np.eye(6), error
            )
            update_norm = np.linalg.norm(update)
            if update_norm > 0.2:
                update *= 0.2 / update_norm
            candidate = np.clip(candidate + update, lower, upper)

        self.joint_targets = candidate
        return candidate.copy()

    def _has_ground_contact(self, d: mujoco.MjData) -> bool:
        for i in range(d.ncon):
            c = d.contact[i]
            if {c.geom1, c.geom2} == {self.ground_geom_id, self.ball_geom_id}:
                return True
        return False

    def _has_released(self, d: mujoco.MjData) -> bool:
        rel_dist = np.linalg.norm(
            d.xpos[self.ball_body_id] - d.xpos[self.thrower_body_id]
        )
        return bool(rel_dist > 0.36)

    def _get_obs(self) -> np.ndarray:
        ref_d = self.data_list[self.n_mu // 2]
        tcp_pos = (
            ref_d.xpos[self.tcp_body_id] - self.tcp_home_pos
        ) / self.workspace_half_extents
        jacp = np.zeros((3, self.base_model.nv), dtype=np.float64)
        mujoco.mj_jacBody(self.base_model, ref_d, jacp, None, self.tcp_body_id)
        tcp_vel = (jacp @ ref_d.qvel) / self.max_tcp_vel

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

        q_start = self.joint_targets.copy()
        omega_sub = np.empty(self.frame_skip, dtype=np.float64)
        for sub_idx in range(self.frame_skip):
            acc = np.clip(
                (desired_tcp_vel - self.commanded_tcp_vel) / self.sim_dt,
                -self.max_tcp_acc,
                self.max_tcp_acc,
            )
            self.commanded_tcp_vel += acc * self.sim_dt
            next_offset = self.tcp_target_offset + self.commanded_tcp_vel * self.sim_dt
            clipped_offset = np.clip(
                next_offset,
                -self.workspace_half_extents,
                self.workspace_half_extents,
            )
            hit_wall = np.abs(clipped_offset - next_offset) > 1e-8
            self.commanded_tcp_vel[hit_wall] = 0.0
            self.tcp_target_offset = clipped_offset

            omega_step = np.clip(
                desired_omega - self.omega_target,
                -60.0 * self.sim_dt,
                60.0 * self.sim_dt,
            )
            self.omega_target += omega_step
            omega_sub[sub_idx] = self.omega_target

        q_end = self._solve_tcp_ik(self.tcp_home_pos + self.tcp_target_offset)
        alphas = np.linspace(1.0 / self.frame_skip, 1.0, self.frame_skip)
        q_interp = (1.0 - alphas[:, None]) * q_start[None, :] + alphas[:, None] * q_end[
            None, :
        ]

        for k in range(self.n_mu):
            if self.landed[k]:
                continue
            mk = self.models[k]
            dk = self.data_list[k]
            for sub_idx in range(self.frame_skip):
                dk.ctrl[self.robot_act_ids] = q_interp[sub_idx]
                mv = float(dk.qvel[self.motor_dof_id])
                w_t = omega_sub[sub_idx]
                dk.ctrl[self.motor_act_id] = np.clip(
                    1.5 * (w_t - mv) + 0.05 * w_t, -12.0, 12.0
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
            q_rel_start = self.joint_targets.copy()
            for _ in range(decel_steps):
                self.commanded_tcp_vel *= 0.90
                self.tcp_target_offset = np.clip(
                    self.tcp_target_offset + self.commanded_tcp_vel * self.sim_dt,
                    -self.workspace_half_extents,
                    self.workspace_half_extents,
                )
            q_rel_end = self._solve_tcp_ik(self.tcp_home_pos + self.tcp_target_offset)

            for k in range(self.n_mu):
                if self.landed[k]:
                    continue
                mk = self.models[k]
                dk = self.data_list[k]
                for f_idx in range(self.max_flight_steps):
                    if f_idx < decel_steps:
                        beta = float(f_idx + 1) / float(decel_steps)
                        dk.ctrl[self.robot_act_ids] = (
                            1.0 - beta
                        ) * q_rel_start + beta * q_rel_end
                    else:
                        dk.ctrl[self.robot_act_ids] = q_rel_end
                    mv = float(dk.qvel[self.motor_dof_id])
                    dk.ctrl[self.motor_act_id] = np.clip(
                        1.5 * (self.omega_target - mv) + 0.05 * self.omega_target,
                        -12.0,
                        12.0,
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

            r_dist = float(np.linalg.norm(centroid))
            r_min, r_max = self.range_band
            range_pen = 0.0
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


def evaluate_filtered_trajectory(
    filtered_cmds: np.ndarray,
    frictions: np.ndarray,
    control_motor: bool = True,
    yaw_offset_rad: float = 0.0,
    home_offset_xy: tuple[float, float] = (0.0, 0.0),
    target_xy: tuple[float, float] = (1.65, 0.0),
    omega_base: float = 9.0,
    omega_delta: float = 2.5,
    theta_init: float = -2.25,
    r0: float = 0.14,
    max_tcp_vel: float = 1.5,
    max_tcp_acc: float = 12.0,
    workspace_half_extents: tuple[float, float, float] | None = None,
    frame_skip: int = 10,
    max_flight_seconds: float = 2.2,
) -> pd.DataFrame:
    """Evaluates an extracted open-loop `filtered_cmds` sequence across `frictions` with
    exact physics equivalence to `MultiFrictionThrowEnv`, plus optional yaw/shift calibration.
    """
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    ik_data = mujoco.MjData(model)
    sim_dt = float(model.opt.timestep)
    max_flight_steps = int(round(max_flight_seconds / sim_dt))
    ws = (
        np.asarray(workspace_half_extents, dtype=np.float64)
        if workspace_half_extents is not None
        else DEFAULT_WORKSPACE.copy()
    )
    target = np.asarray(target_xy, dtype=np.float64)

    robot_joint_ids = np.asarray(
        [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in ROBOT_JOINT_NAMES
        ],
        dtype=np.intp,
    )
    qpos_ids = model.jnt_qposadr[robot_joint_ids].copy()
    dof_ids = model.jnt_dofadr[robot_joint_ids].copy()
    limits = model.jnt_range[robot_joint_ids].copy()
    act_ids = np.asarray(
        [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{name}")
            for name in ROBOT_JOINT_NAMES
        ],
        dtype=np.intp,
    )
    tcp_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link6")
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

    c, s = np.cos(yaw_offset_rad), np.sin(yaw_offset_rad)
    yaw_rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    half = 0.5 * yaw_offset_rad
    target_quat = np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)

    def solve_ik(cand_start: np.ndarray, pos_goal: np.ndarray) -> np.ndarray:
        cand = cand_start.copy()
        lo, hi = limits[:, 0] + 1e-3, limits[:, 1] - 1e-3
        for _ in range(20):
            ik_data.qpos[qpos_ids] = cand
            mujoco.mj_forward(model, ik_data)
            pe = pos_goal - ik_data.xpos[tcp_bid]
            cq = np.empty(4)
            mujoco.mju_mat2Quat(cq, ik_data.xmat[tcp_bid].reshape(-1))
            iq = np.empty(4)
            mujoco.mju_negQuat(iq, cq)
            eq = np.empty(4)
            mujoco.mju_mulQuat(eq, target_quat, iq)
            if eq[0] < 0:
                eq *= -1
            vn = np.linalg.norm(eq[1:])
            re = np.zeros(3) if vn < 1e-12 else eq[1:] * (2 * np.arctan2(vn, eq[0]) / vn)
            err = np.concatenate((pe, re))
            if np.linalg.norm(pe) < 2e-4 and np.linalg.norm(re) < 1e-3:
                break
            jp = np.zeros((3, model.nv))
            jr = np.zeros((3, model.nv))
            mujoco.mj_jacBody(model, ik_data, jp, jr, tcp_bid)
            jac = np.vstack((jp[:, dof_ids], jr[:, dof_ids]))
            upd = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err)
            un = np.linalg.norm(upd)
            if un > 0.2:
                upd *= 0.2 / un
            cand = np.clip(cand + upd, lo, hi)
        return cand

    q_yaw = ROBOT_HOME.copy()
    q_yaw[0] = np.clip(q_yaw[0] + yaw_offset_rad, limits[0, 0] + 1e-3, limits[0, 1] - 1e-3)
    mujoco.mj_resetData(model, ik_data)
    ik_data.qpos[qpos_ids] = q_yaw
    ik_data.qpos[motor_qpos] = theta_init
    mujoco.mj_forward(model, ik_data)
    tcp_home = ik_data.xpos[tcp_bid].copy() + np.array(
        [home_offset_xy[0], home_offset_xy[1], 0.0], dtype=np.float64
    )
    q_init = (
        solve_ik(q_yaw, tcp_home)
        if np.linalg.norm(home_offset_xy) > 1e-9
        else q_yaw.copy()
    )

    q_curr = q_init.copy()
    tcp_offset = np.zeros(3, dtype=np.float64)
    cmd_vel = np.zeros(3, dtype=np.float64)
    omega_curr = float(omega_base)

    all_q_ctrl = []
    all_omega = []
    alphas = np.linspace(1.0 / frame_skip, 1.0, frame_skip)

    for step_cmd in filtered_cmds:
        des_vel = step_cmd[:3] * max_tcp_vel
        des_omega = (
            omega_base + step_cmd[3] * omega_delta if control_motor else omega_base
        )
        q_start = q_curr.copy()
        for _ in range(frame_skip):
            acc = np.clip((des_vel - cmd_vel) / sim_dt, -max_tcp_acc, max_tcp_acc)
            cmd_vel += acc * sim_dt
            nxt = tcp_offset + cmd_vel * sim_dt
            clp = np.clip(nxt, -ws, ws)
            cmd_vel[np.abs(clp - nxt) > 1e-8] = 0.0
            tcp_offset = clp
            omega_curr += np.clip(des_omega - omega_curr, -60.0 * sim_dt, 60.0 * sim_dt)
            all_omega.append(omega_curr)
        q_end = solve_ik(q_curr, tcp_home + yaw_rot @ tcp_offset)
        q_curr = q_end.copy()
        for a in alphas:
            all_q_ctrl.append((1.0 - a) * q_start + a * q_end)

    decel_steps = 30
    q_rel_start = q_curr.copy()
    for _ in range(decel_steps):
        cmd_vel *= 0.90
        tcp_offset = np.clip(tcp_offset + cmd_vel * sim_dt, -ws, ws)
    q_rel_end = solve_ik(q_curr, tcp_home + yaw_rot @ tcp_offset)
    for f_idx in range(max_flight_steps):
        if f_idx < decel_steps:
            b = float(f_idx + 1) / float(decel_steps)
            all_q_ctrl.append((1.0 - b) * q_rel_start + b * q_rel_end)
        else:
            all_q_ctrl.append(q_rel_end)
        all_omega.append(omega_curr)

    all_q_ctrl_arr = np.asarray(all_q_ctrl, dtype=np.float64)
    all_omega_arr = np.asarray(all_omega, dtype=np.float64)

    mujoco.mj_resetData(model, ik_data)
    ik_data.qpos[qpos_ids] = q_init
    ik_data.qpos[motor_qpos] = theta_init
    mujoco.mj_forward(model, ik_data)
    thr_rot = ik_data.xmat[thr_bid].reshape(3, 3)
    wall_y = -0.002 if omega_base >= 0.0 else 0.002
    ball_pos0 = ik_data.xpos[thr_bid] + thr_rot @ np.array([r0, wall_y, 0.015])
    ball_quat0 = ik_data.xquat[thr_bid].copy()

    jerk = (
        float(np.mean(np.sum(np.diff(filtered_cmds, axis=0) ** 2, axis=1)))
        if len(filtered_cmds) > 1
        else 0.0
    )

    sim_data = mujoco.MjData(model)
    rows = []
    for mu in frictions:
        mu_f = float(mu)
        model.geom_friction[grip_gids, 0] = mu_f
        model.geom_friction[ball_gid, 0] = mu_f
        mujoco.mj_resetData(model, sim_data)
        sim_data.qpos[qpos_ids] = q_init
        sim_data.qpos[motor_qpos] = theta_init
        sim_data.ctrl[act_ids] = q_init
        sim_data.qpos[ball_qpos : ball_qpos + 3] = ball_pos0
        sim_data.qpos[ball_qpos + 3 : ball_qpos + 7] = ball_quat0
        mujoco.mj_forward(model, sim_data)

        released = False
        exit_t = np.nan
        landed = False
        land_xy = np.full(2, np.nan)
        impact_t = np.nan

        for step_i in range(len(all_q_ctrl_arr)):
            sim_data.ctrl[act_ids] = all_q_ctrl_arr[step_i]
            mv = float(sim_data.qvel[motor_dof])
            w_t = all_omega_arr[step_i]
            sim_data.ctrl[motor_act] = np.clip(
                1.5 * (w_t - mv) + 0.05 * w_t, -12.0, 12.0
            )
            mujoco.mj_step(model, sim_data)

            if not released:
                if (
                    np.linalg.norm(sim_data.xpos[ball_bid] - sim_data.xpos[thr_bid])
                    > 0.36
                ):
                    released = True
                    exit_t = float(sim_data.time)

            hit_ground = False
            for ci in range(sim_data.ncon):
                ct = sim_data.contact[ci]
                if {ct.geom1, ct.geom2} == {ground_gid, ball_gid}:
                    hit_ground = True
                    break
            if hit_ground:
                landed = True
                land_xy = sim_data.xpos[ball_bid][:2].copy()
                impact_t = float(sim_data.time)
                break

        xy_err = float(np.linalg.norm(land_xy - target)) if landed else np.nan
        rows.append(
            {
                "friction": mu_f,
                "landed": landed,
                "exit_time_s": exit_t,
                "impact_time_s": impact_t,
                "x_land": float(land_xy[0]),
                "y_land": float(land_xy[1]),
                "xy_error_m": xy_err,
                "action_step_diff_sq": jerk,
            }
        )

    return pd.DataFrame(rows)
