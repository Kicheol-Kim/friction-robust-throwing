"""Record MuJoCo multi-friction throwing videos and visualize TCP trajectories
for all 18 benchmark policies (Constrained RB5-850E + Ideal Unconstrained + SOTA + Failure Mode).

Outputs under `sim/data/rl_trajectories_v2/<run_tag>/`:
- `tcp_trajectories/<method>_tcp.csv`            : 500 Hz actual & commanded TCP + motor trajectories
- `tcp_trajectories/tcp_kinematics_summary.csv`  : summary kinematics & release window metrics
- `tcp_trajectories/fig_tcp1_constrained_trajectories.png`
- `tcp_trajectories/fig_tcp2_ideal_trajectories_and_hacking.png`
- `tcp_trajectories/fig_tcp3_constrained_vs_ideal_kinematic_gap.png`
- `videos/<method>.gif`                          : 18 individual slow-motion multi-friction MuJoCo videos
- `videos/GRID_1_Constrained_Comparison_2x3.gif` : synced 2x3 comparison of realistic robot policies
- `videos/GRID_2_Ideal_vs_Hacking_vs_Realistic_2x3.gif` : synced 2x3 realistic vs ideal vs drop-hacking
- `videos/fig_video_storyboard_comparison.png`   : high-res MuJoCo keyframe storyboard for reports/papers
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import mujoco
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from ideal_throwing_env import (
    IDEAL_TCP_ACTS,
    IDEAL_TCP_JOINTS,
    IDEAL_XML_PATH,
    evaluate_ideal_trajectory,
)
from multi_friction_env import (
    DEFAULT_WORKSPACE,
    ROBOT_HOME,
    ROBOT_JOINT_NAMES,
    XML_PATH,
    evaluate_filtered_trajectory,
)


EXISTING_CONSTRAINED_DIR = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "01_constrained_sensitivity"
    / "policies"
)

# 5 representative friction levels rendered simultaneously in each MuJoCo video
DEMO_FRICTIONS = np.array([0.10, 0.20, 0.30, 0.40, 0.50], dtype=np.float64)
FRICTION_RGBA = [
    np.array([0.05, 0.78, 0.92, 0.96], dtype=np.float32),  # 0.10 Cyan
    np.array([0.18, 0.45, 0.96, 0.96], dtype=np.float32),  # 0.20 Blue
    np.array([0.16, 0.78, 0.32, 0.96], dtype=np.float32),  # 0.30 Green
    np.array([0.98, 0.58, 0.08, 0.96], dtype=np.float32),  # 0.40 Orange
    np.array([0.92, 0.16, 0.20, 0.96], dtype=np.float32),  # 0.50 Red
]
FRICTION_RGB_255 = [
    (15, 200, 235),
    (50, 120, 245),
    (45, 200, 85),
    (250, 150, 25),
    (235, 45, 55),
]


def _load_font(size: int):
    for candidate in (
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _load_bold_font(size: int):
    for candidate in (
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/consolab.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return _load_font(size)


def _brighten_model_for_render(model: mujoco.MjModel) -> None:
    """In-memory studio lighting tweak (does not modify any XML on disk)."""
    model.vis.headlight.ambient[:] = [0.52, 0.52, 0.55]
    model.vis.headlight.diffuse[:] = [0.88, 0.88, 0.88]
    model.vis.headlight.specular[:] = [0.35, 0.35, 0.35]
    model.vis.rgba.haze[:] = [0.92, 0.94, 0.97, 1.0]
    model.vis.map.zfar = 60.0
    # Hide red mocap box in constrained scene if present so it doesn't clutter visuals
    mocap_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_tcp_mocap")
    if mocap_gid >= 0:
        for gi in range(model.ngeom):
            if model.geom_bodyid[gi] == mocap_gid:
                model.geom_rgba[gi, 3] = 0.0


def _rollout_constrained_detailed(
    cmds: np.ndarray,
    frictions: np.ndarray = DEMO_FRICTIONS,
    yaw_offset_rad: float = 0.0,
    max_tcp_vel: float = 1.5,
    max_tcp_acc: float = 12.0,
    omega_base: float = 9.0,
    omega_delta: float = 2.5,
    theta_init: float = -2.25,
    r0: float = 0.14,
    frame_skip: int = 10,
    max_flight_seconds: float = 1.35,
) -> dict:
    """Exact 500 Hz physics rollout matching `evaluate_filtered_trajectory`,
    recording full joint states, actual/commanded TCP trajectories, motor speed,
    and all 5 friction projectile 3D paths for video overlay.
    """
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    ik_data = mujoco.MjData(model)
    sim_dt = float(model.opt.timestep)
    max_flight_steps = int(round(max_flight_seconds / sim_dt))
    ws = DEFAULT_WORKSPACE.copy()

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

    q_init = ROBOT_HOME.copy()
    q_init[0] = np.clip(q_init[0] + yaw_offset_rad, limits[0, 0] + 1e-3, limits[0, 1] - 1e-3)
    mujoco.mj_resetData(model, ik_data)
    ik_data.qpos[qpos_ids] = q_init
    ik_data.qpos[motor_qpos] = theta_init
    mujoco.mj_forward(model, ik_data)
    tcp_home = ik_data.xpos[tcp_bid].copy()

    q_curr = q_init.copy()
    tcp_offset = np.zeros(3, dtype=np.float64)
    cmd_vel = np.zeros(3, dtype=np.float64)
    omega_curr = float(omega_base)

    all_q_ctrl = []
    all_omega = []
    cmd_offsets = []
    cmd_vels = []
    alphas = np.linspace(1.0 / frame_skip, 1.0, frame_skip)

    for step_cmd in cmds:
        des_vel = step_cmd[:3] * max_tcp_vel
        des_omega = omega_base + step_cmd[3] * omega_delta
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
            cmd_offsets.append(tcp_offset.copy())
            cmd_vels.append(cmd_vel.copy())
        q_end = solve_ik(q_curr, tcp_home + yaw_rot @ tcp_offset)
        q_curr = q_end.copy()
        for a in alphas:
            all_q_ctrl.append((1.0 - a) * q_start + a * q_end)

    decel_steps = 30
    q_rel_start = q_curr.copy()
    decel_offsets = []
    decel_vels = []
    for _ in range(decel_steps):
        cmd_vel *= 0.90
        tcp_offset = np.clip(tcp_offset + cmd_vel * sim_dt, -ws, ws)
        decel_offsets.append(tcp_offset.copy())
        decel_vels.append(cmd_vel.copy())
    q_rel_end = solve_ik(q_curr, tcp_home + yaw_rot @ tcp_offset)
    for f_idx in range(max_flight_steps):
        if f_idx < decel_steps:
            b = float(f_idx + 1) / float(decel_steps)
            all_q_ctrl.append((1.0 - b) * q_rel_start + b * q_rel_end)
            cmd_offsets.append(decel_offsets[f_idx])
            cmd_vels.append(decel_vels[f_idx])
        else:
            all_q_ctrl.append(q_rel_end)
            cmd_offsets.append(decel_offsets[-1])
            cmd_vels.append(np.zeros(3))
        all_omega.append(omega_curr)

    all_q_ctrl_arr = np.asarray(all_q_ctrl, dtype=np.float64)
    all_omega_arr = np.asarray(all_omega, dtype=np.float64)
    cmd_offsets_arr = np.asarray(cmd_offsets, dtype=np.float64)
    cmd_vels_arr = np.asarray(cmd_vels, dtype=np.float64)
    n_total = len(all_q_ctrl_arr)

    mujoco.mj_resetData(model, ik_data)
    ik_data.qpos[qpos_ids] = q_init
    ik_data.qpos[motor_qpos] = theta_init
    mujoco.mj_forward(model, ik_data)
    thr_rot = ik_data.xmat[thr_bid].reshape(3, 3)
    wall_y = -0.002 if omega_base >= 0.0 else 0.002
    ball_pos0 = ik_data.xpos[thr_bid] + thr_rot @ np.array([r0, wall_y, 0.015])
    ball_quat0 = ik_data.xquat[thr_bid].copy()

    sim_data = mujoco.MjData(model)
    jacp = np.zeros((3, model.nv), dtype=np.float64)

    ball_paths = np.zeros((len(frictions), n_total, 3), dtype=np.float64)
    landed_step = np.full(len(frictions), n_total - 1, dtype=np.int32)
    exit_times = np.full(len(frictions), np.nan, dtype=np.float64)
    impact_times = np.full(len(frictions), np.nan, dtype=np.float64)
    landing_xy = np.full((len(frictions), 2), np.nan, dtype=np.float64)

    # Record full robot qpos & TCP kinematics on the middle friction (mu = 0.30)
    mid_k = len(frictions) // 2
    ref_qpos = np.zeros((n_total, model.nq), dtype=np.float64)
    tcp_pos = np.zeros((n_total, 3), dtype=np.float64)
    tcp_vel = np.zeros((n_total, 3), dtype=np.float64)
    omega_actual = np.zeros(n_total, dtype=np.float64)

    for k, mu in enumerate(frictions):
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
        landed = False
        frozen_ball = ball_pos0.copy()

        for step_i in range(n_total):
            sim_data.ctrl[act_ids] = all_q_ctrl_arr[step_i]
            mv = float(sim_data.qvel[motor_dof])
            w_t = all_omega_arr[step_i]
            sim_data.ctrl[motor_act] = np.clip(
                1.5 * (w_t - mv) + 0.05 * w_t, -12.0, 12.0
            )
            mujoco.mj_step(model, sim_data)

            if k == mid_k:
                ref_qpos[step_i] = sim_data.qpos.copy()
                tcp_pos[step_i] = sim_data.xpos[tcp_bid].copy()
                mujoco.mj_jacBody(model, sim_data, jacp, None, tcp_bid)
                tcp_vel[step_i] = jacp @ sim_data.qvel
                omega_actual[step_i] = float(sim_data.qvel[motor_dof])

            if not landed:
                cur_b = sim_data.xpos[ball_bid].copy()
                ball_paths[k, step_i] = cur_b
                if not released:
                    if np.linalg.norm(cur_b - sim_data.xpos[thr_bid]) > 0.36:
                        released = True
                        exit_times[k] = float(sim_data.time)
                hit = False
                for ci in range(sim_data.ncon):
                    ct = sim_data.contact[ci]
                    if {ct.geom1, ct.geom2} == {ground_gid, ball_gid}:
                        hit = True
                        break
                if hit:
                    landed = True
                    landed_step[k] = step_i
                    impact_times[k] = float(sim_data.time)
                    landing_xy[k] = cur_b[:2].copy()
                    frozen_ball = cur_b.copy()
                    frozen_ball[2] = 0.015
            else:
                ball_paths[k, step_i] = frozen_ball

    last_step = min(int(np.max(landed_step)) + 25, n_total - 1)
    t_arr = (np.arange(n_total) + 1) * sim_dt
    return {
        "env_kind": "constrained",
        "xml_path": XML_PATH,
        "sim_dt": sim_dt,
        "t_s": t_arr,
        "tcp_home": tcp_home,
        "tcp_pos": tcp_pos,
        "tcp_offset": tcp_pos - tcp_home[None, :],
        "tcp_vel": tcp_vel,
        "cmd_offset": cmd_offsets_arr,
        "cmd_vel": cmd_vels_arr,
        "omega_cmd": all_omega_arr,
        "omega_actual": omega_actual,
        "ref_qpos": ref_qpos,
        "ball_paths": ball_paths,
        "landed_step": landed_step,
        "exit_times": exit_times,
        "impact_times": impact_times,
        "landing_xy": landing_xy,
        "last_step": last_step,
    }


def _rollout_ideal_detailed(
    cmds: np.ndarray,
    frictions: np.ndarray = DEMO_FRICTIONS,
    max_tcp_vel: float = 15.0,
    max_tcp_acc: float = 150.0,
    omega_base: float = 9.0,
    omega_delta: float = 6.0,
    theta_init: float = -2.25,
    r0: float = 0.14,
    z_bounds: tuple[float, float] = (-0.80, 4.0),
    frame_skip: int = 10,
    max_flight_seconds: float = 1.60,
    constant_vel_vec: np.ndarray | None = None,
) -> dict:
    """Exact 500 Hz physics rollout matching `evaluate_ideal_trajectory`.
    If `constant_vel_vec` is given (for `OptimBaseVel_Ideal`), drives the ideal
    carrier at exact constant velocity `constant_vel_vec` throughout the throw.
    """
    model = mujoco.MjModel.from_xml_path(IDEAL_XML_PATH)
    sim_data = mujoco.MjData(model)
    sim_dt = float(model.opt.timestep)
    max_flight_steps = int(round(max_flight_seconds / sim_dt))

    tcp_jids = np.asarray(
        [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in IDEAL_TCP_JOINTS
        ],
        dtype=np.intp,
    )
    tcp_qpos_ids = model.jnt_qposadr[tcp_jids].copy()
    tcp_dof_ids = model.jnt_dofadr[tcp_jids].copy()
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

    tcp_home = np.array([0.0, -0.50, 0.97], dtype=np.float64)
    tcp_offset = np.zeros(3, dtype=np.float64)
    cmd_vel = np.zeros(3, dtype=np.float64)
    omega_curr = float(omega_base)
    all_pos = []
    all_omega = []
    cmd_vels = []

    if constant_vel_vec is not None:
        # Pure Galilean constant-velocity cruise across the full release window (0.55s)
        cmd_vel = np.array([constant_vel_vec[0], constant_vel_vec[1], 0.0], dtype=np.float64)
        cruise_steps = 280
        for _ in range(cruise_steps):
            tcp_offset = np.clip(tcp_offset + cmd_vel * sim_dt, -18.0, 18.0)
            all_pos.append(tcp_offset.copy())
            cmd_vels.append(cmd_vel.copy())
            all_omega.append(omega_base)
    else:
        for step_cmd in cmds:
            des_vel = step_cmd[:3] * max_tcp_vel
            des_omega = omega_base + step_cmd[3] * omega_delta
            for _ in range(frame_skip):
                acc = np.clip((des_vel - cmd_vel) / sim_dt, -max_tcp_acc, max_tcp_acc)
                cmd_vel += acc * sim_dt
                nxt = tcp_offset + cmd_vel * sim_dt
                clp = nxt.copy()
                clp[0] = np.clip(clp[0], -18.0, 18.0)
                clp[1] = np.clip(clp[1], -18.0, 18.0)
                clp[2] = np.clip(clp[2], z_bounds[0], z_bounds[1])
                cmd_vel[np.abs(clp - nxt) > 1e-8] = 0.0
                tcp_offset = clp
                all_pos.append(clp.copy())
                cmd_vels.append(cmd_vel.copy())
                omega_curr += np.clip(des_omega - omega_curr, -180.0 * sim_dt, 180.0 * sim_dt)
                all_omega.append(omega_curr)

    decel_steps = 30
    decel_pos = np.empty((decel_steps, 3), dtype=np.float64)
    decel_vel = np.empty((decel_steps, 3), dtype=np.float64)
    for d_idx in range(decel_steps):
        cmd_vel *= 0.90
        nxt = tcp_offset + cmd_vel * sim_dt
        nxt[0] = np.clip(nxt[0], -18.0, 18.0)
        nxt[1] = np.clip(nxt[1], -18.0, 18.0)
        nxt[2] = np.clip(nxt[2], z_bounds[0], z_bounds[1])
        tcp_offset = nxt
        decel_pos[d_idx] = nxt
        decel_vel[d_idx] = cmd_vel.copy()
    for f_idx in range(max_flight_steps):
        if f_idx < decel_steps:
            all_pos.append(decel_pos[f_idx])
            cmd_vels.append(decel_vel[f_idx])
        else:
            all_pos.append(decel_pos[-1])
            cmd_vels.append(np.zeros(3))
        all_omega.append(omega_curr)

    all_pos_arr = np.asarray(all_pos, dtype=np.float64)
    all_omega_arr = np.asarray(all_omega, dtype=np.float64)
    cmd_vels_arr = np.asarray(cmd_vels, dtype=np.float64)
    n_total = len(all_pos_arr)

    wall_y = -0.002 if omega_base >= 0.0 else 0.002
    local_ball_pos = np.array([r0, wall_y, 0.015], dtype=np.float64)

    ball_paths = np.zeros((len(frictions), n_total, 3), dtype=np.float64)
    landed_step = np.full(len(frictions), n_total - 1, dtype=np.int32)
    exit_times = np.full(len(frictions), np.nan, dtype=np.float64)
    impact_times = np.full(len(frictions), np.nan, dtype=np.float64)
    landing_xy = np.full((len(frictions), 2), np.nan, dtype=np.float64)

    mid_k = len(frictions) // 2
    ref_qpos = np.zeros((n_total, model.nq), dtype=np.float64)
    tcp_pos = np.zeros((n_total, 3), dtype=np.float64)
    tcp_vel = np.zeros((n_total, 3), dtype=np.float64)
    omega_actual = np.zeros(n_total, dtype=np.float64)

    for k, mu in enumerate(frictions):
        mu_f = float(mu)
        model.geom_friction[grip_gids, 0] = mu_f
        model.geom_friction[ball_gid, 0] = mu_f
        mujoco.mj_resetData(model, sim_data)
        sim_data.qpos[tcp_qpos_ids] = 0.0
        sim_data.qpos[motor_qpos] = theta_init
        sim_data.ctrl[tcp_act_ids] = 0.0
        if constant_vel_vec is not None:
            sim_data.qvel[tcp_dof_ids[:2]] = constant_vel_vec
        mujoco.mj_forward(model, sim_data)
        thr_rot = sim_data.xmat[thr_bid].reshape(3, 3)
        sim_data.qpos[ball_qpos : ball_qpos + 3] = (
            sim_data.xpos[thr_bid] + thr_rot @ local_ball_pos
        )
        sim_data.qpos[ball_qpos + 3 : ball_qpos + 7] = sim_data.xquat[thr_bid]
        if constant_vel_vec is not None:
            ball_dof = int(model.jnt_dofadr[ball_jid])
            sim_data.qvel[ball_dof : ball_dof + 2] = constant_vel_vec
        mujoco.mj_forward(model, sim_data)

        released = False
        landed = False
        frozen_ball = sim_data.xpos[ball_bid].copy()

        for step_i in range(n_total):
            sim_data.ctrl[tcp_act_ids] = all_pos_arr[step_i]
            mv = float(sim_data.qvel[motor_dof])
            w_t = all_omega_arr[step_i]
            sim_data.ctrl[motor_act] = np.clip(2.5 * (w_t - mv) + 0.05 * w_t, -60.0, 60.0)
            mujoco.mj_step(model, sim_data)

            if k == mid_k:
                ref_qpos[step_i] = sim_data.qpos.copy()
                tcp_pos[step_i] = sim_data.xpos[thr_bid].copy()
                tcp_vel[step_i] = sim_data.qvel[tcp_dof_ids].copy()
                omega_actual[step_i] = float(sim_data.qvel[motor_dof])

            if not landed:
                cur_b = sim_data.xpos[ball_bid].copy()
                ball_paths[k, step_i] = cur_b
                if not released:
                    if np.linalg.norm(cur_b - sim_data.xpos[thr_bid]) > 0.36:
                        released = True
                        exit_times[k] = float(sim_data.time)
                hit = False
                for ci in range(sim_data.ncon):
                    ct = sim_data.contact[ci]
                    if {ct.geom1, ct.geom2} == {ground_gid, ball_gid}:
                        hit = True
                        break
                if hit:
                    landed = True
                    landed_step[k] = step_i
                    impact_times[k] = float(sim_data.time)
                    landing_xy[k] = cur_b[:2].copy()
                    frozen_ball = cur_b.copy()
                    frozen_ball[2] = 0.015
            else:
                ball_paths[k, step_i] = frozen_ball

    last_step = min(int(np.max(landed_step)) + 25, n_total - 1)
    t_arr = (np.arange(n_total) + 1) * sim_dt
    return {
        "env_kind": "ideal",
        "xml_path": IDEAL_XML_PATH,
        "sim_dt": sim_dt,
        "t_s": t_arr,
        "tcp_home": tcp_home,
        "tcp_pos": tcp_pos,
        "tcp_offset": tcp_pos - tcp_home[None, :],
        "tcp_vel": tcp_vel,
        "cmd_offset": all_pos_arr,
        "cmd_vel": cmd_vels_arr,
        "omega_cmd": all_omega_arr,
        "omega_actual": omega_actual,
        "ref_qpos": ref_qpos,
        "ball_paths": ball_paths,
        "landed_step": landed_step,
        "exit_times": exit_times,
        "impact_times": impact_times,
        "landing_xy": landing_xy,
        "last_step": last_step,
    }


def _add_sphere(scene, pos, radius, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).flatten(),
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def _add_disc(scene, pos_xy, radius, height, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        np.array([radius, height, 0.0], dtype=np.float64),
        np.array([pos_xy[0], pos_xy[1], height + 0.002], dtype=np.float64),
        np.eye(3, dtype=np.float64).flatten(),
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def _add_connector(scene, p1, p2, width, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    if np.linalg.norm(p2 - p1) < 1e-5:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).flatten(),
        np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(
        g,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        float(width),
        np.asarray(p1, dtype=np.float64),
        np.asarray(p2, dtype=np.float64),
    )
    scene.ngeom += 1


def _make_camera_for_rollout(rollout: dict) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    if rollout["env_kind"] == "constrained":
        cam.lookat[:] = [0.78, -0.32, 0.48]
        cam.distance = 3.25
        cam.azimuth = -102.0
        cam.elevation = -27.0
    else:
        # Auto-frame ideal scene to fit both carrier travel and all 5 landing points
        end_i = rollout["last_step"]
        pts_all = np.vstack(
            [
                rollout["tcp_pos"][: end_i + 1 : 5],
                rollout["ball_paths"][:, : end_i + 1 : 5, :].reshape(-1, 3),
                np.array([[0.0, -0.50, 0.97], [0.0, -0.50, 0.0]]),
            ]
        )
        p_min = np.percentile(pts_all, 1, axis=0)
        p_max = np.percentile(pts_all, 99, axis=0)
        center = 0.5 * (p_min + p_max)
        center[2] = np.clip(center[2], 0.35, 1.30)
        span = float(np.linalg.norm(p_max - p_min))
        cam.lookat[:] = center
        cam.distance = float(np.clip(span * 1.18, 2.8, 13.5))
        cam.azimuth = -105.0
        cam.elevation = -28.0
    return cam


def _render_policy_frames(
    name: str,
    rollout: dict,
    metrics_row: dict,
    renderer: mujoco.Renderer,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    width: int = 560,
    height: int = 380,
    sample_stride: int = 10,
    hold_end_frames: int = 10,
    fixed_total_steps: int | None = None,
) -> tuple[list[Image.Image], Image.Image]:
    """Renders RGB frames with 5 simultaneous color-coded friction pucks, 3D trails,
    TCP motion ribbon, floor landing discs, and a crisp HUD banner.
    Returns `(frames, mid_flight_keyframe)`.
    """
    cam = _make_camera_for_rollout(rollout)
    n_sim = rollout["last_step"] if fixed_total_steps is None else min(fixed_total_steps, len(rollout["t_s"]) - 1)
    step_indices = list(range(0, n_sim + 1, sample_stride))
    if step_indices[-1] != n_sim:
        step_indices.append(n_sim)
    step_indices.extend([n_sim] * hold_end_frames)

    ball_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "projectile_freejoint")
    ball_qpos = int(model.jnt_qposadr[ball_jid])

    font_title = _load_bold_font(15)
    font_sub = _load_font(12)
    font_tiny = _load_font(11)

    regime = metrics_row.get("regime", rollout["env_kind"])
    throw_d = float(metrics_row.get("throw_dist_m", np.nan))
    rms_mm = float(metrics_row.get("rms_spread_mm", np.nan))
    var_red = float(metrics_row.get("var_red_pct", np.nan))
    is_hack = (regime in ("Ideal", "Ideal_NoRange")) and (throw_d < 1.25)

    if is_hack:
        badge_bg = (185, 35, 42)
        badge_txt = "DROP-HACKING"
    elif regime == "Ideal":
        badge_bg = (28, 138, 92)
        badge_txt = "IDEAL VALID"
    elif regime == "Stationary":
        badge_bg = (70, 110, 175)
        badge_txt = "STATIONARY"
    else:
        badge_bg = (210, 112, 42)
        badge_txt = "RB5-850E"

    header_h = 44
    footer_h = 26
    frames: list[Image.Image] = []
    # Pick a nice mid-flight keyframe (~45% between mean exit and mean impact)
    mean_exit_step = int(np.nanmean(rollout["exit_times"]) / rollout["sim_dt"]) if np.any(np.isfinite(rollout["exit_times"])) else 130
    mean_imp_step = int(np.nanmean(rollout["impact_times"]) / rollout["sim_dt"]) if np.any(np.isfinite(rollout["impact_times"])) else 350
    keyframe_target_step = int(0.55 * mean_exit_step + 0.45 * mean_imp_step)
    best_kf_dist = 10**9
    keyframe_img = None

    ball_r = 0.026 if rollout["env_kind"] == "constrained" else max(0.032, cam.distance * 0.009)
    trail_w = 0.006 if rollout["env_kind"] == "constrained" else max(0.008, cam.distance * 0.0022)
    disc_r = 0.045 if rollout["env_kind"] == "constrained" else max(0.055, cam.distance * 0.015)

    for s_idx in step_indices:
        data.qpos[:] = rollout["ref_qpos"][s_idx]
        # Move the original single puck underground so our 5 color-coded friction pucks render cleanly
        data.qpos[ball_qpos : ball_qpos + 3] = [0.0, 0.0, -5.0]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        sc = renderer.scene

        # Launcher start anchor disc on ground
        _add_disc(sc, [0.0, -0.50], disc_r * 1.15, 0.003, [0.25, 0.25, 0.25, 0.45])

        # Draw TCP 3D trajectory ribbon up to current step (during active motion <= 210)
        tcp_end = min(s_idx, 210)
        tcp_pts = rollout["tcp_pos"][: tcp_end + 1 : 4]
        for ti in range(1, len(tcp_pts)):
            _add_connector(sc, tcp_pts[ti - 1], tcp_pts[ti], trail_w * 1.15, [0.95, 0.20, 0.85, 0.90])

        # Draw all 5 friction pucks + parabolic trails + landing spots
        for k in range(len(DEMO_FRICTIONS)):
            col = FRICTION_RGBA[k]
            trail_col = col.copy()
            trail_col[3] = 0.52
            k_end = min(s_idx, int(rollout["landed_step"][k]))
            pts_k = rollout["ball_paths"][k, : k_end + 1 : 5]
            for pi in range(1, len(pts_k)):
                _add_connector(sc, pts_k[pi - 1], pts_k[pi], trail_w, trail_col)

            cur_p = rollout["ball_paths"][k, s_idx]
            _add_sphere(sc, cur_p, ball_r, col)

            if s_idx >= int(rollout["landed_step"][k]):
                disc_col = col.copy()
                disc_col[3] = 0.78
                _add_disc(sc, cur_p[:2], disc_r, 0.005, disc_col)

        # If all 5 landed, draw translucent cluster centroid ring
        if s_idx >= int(np.max(rollout["landed_step"])):
            valid_xy = rollout["landing_xy"][np.all(np.isfinite(rollout["landing_xy"]), axis=1)]
            if len(valid_xy):
                c_xy = valid_xy.mean(axis=0)
                _add_disc(sc, c_xy, disc_r * 1.8, 0.002, [1.0, 0.92, 0.15, 0.55])

        rgb = renderer.render()

        # Compose HUD header + MuJoCo frame + footer
        canvas = Image.new("RGB", (width, height + header_h + footer_h), (18, 22, 28))
        canvas.paste(Image.fromarray(rgb), (0, header_h))
        draw = ImageDraw.Draw(canvas)

        # Header text
        draw.text((10, 6), name, fill=(245, 248, 252), font=font_title)
        # Badge pill
        bx1 = width - 116
        draw.rounded_rectangle([bx1, 6, width - 8, 24], radius=5, fill=badge_bg)
        draw.text((bx1 + 8, 8), badge_txt, fill=(255, 255, 255), font=font_tiny)

        t_now = float(rollout["t_s"][s_idx])
        v_now = float(np.linalg.norm(rollout["tcp_vel"][s_idx]))
        w_now = float(rollout["omega_actual"][s_idx])
        sub_txt = (
            f"t={t_now:.3f}s | v_TCP={v_now:5.2f} m/s | w={w_now:4.1f} rad/s | "
            f"RMS={rms_mm:.1f}mm ({var_red:.1f}%) | d={throw_d:.2f}m"
        )
        draw.text((10, 26), sub_txt, fill=(195, 210, 225), font=font_sub)

        # Footer friction legend
        fy = height + header_h + 6
        draw.text((10, fy), "Friction mu:", fill=(180, 192, 205), font=font_tiny)
        fx = 86
        for k, mu_v in enumerate(DEMO_FRICTIONS):
            draw.ellipse([fx, fy + 2, fx + 10, fy + 12], fill=FRICTION_RGB_255[k])
            draw.text((fx + 14, fy), f"{mu_v:.1f}", fill=(225, 232, 240), font=font_tiny)
            fx += 48
        draw.rectangle([fx + 8, fy + 5, fx + 22, fy + 9], fill=(242, 50, 215))
        draw.text((fx + 26, fy), "TCP path", fill=(235, 180, 230), font=font_tiny)

        frames.append(canvas)
        if abs(s_idx - keyframe_target_step) < best_kf_dist:
            best_kf_dist = abs(s_idx - keyframe_target_step)
            keyframe_img = canvas.copy()

    return frames, (keyframe_img if keyframe_img is not None else frames[-1])


def _save_gif(frames: list[Image.Image], path: Path, fps: int = 20) -> None:
    duration_ms = int(round(1000.0 / fps))
    # Quantize consistently to clean 256-color palette for crisp, compact GIFs
    pal_frames = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=256) for f in frames]
    pal_frames[0].save(
        path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )


def _build_grid_gif(
    grid_names: list[str],
    frames_map: dict[str, list[Image.Image]],
    out_path: Path,
    title: str,
    cols: int = 3,
    rows: int = 2,
    fps: int = 18,
) -> None:
    sample_img = frames_map[grid_names[0]][0]
    tile_w, tile_h = sample_img.size
    # Resize tiles slightly for crisp, manageable grid GIF size
    scale = 0.72
    tw, th = int(tile_w * scale), int(tile_h * scale)
    banner_h = 34
    max_len = max(len(frames_map[n]) for n in grid_names)
    font_b = _load_bold_font(16)

    grid_frames: list[Image.Image] = []
    for fi in range(max_len):
        canvas = Image.new("RGB", (tw * cols, th * rows + banner_h), (12, 15, 20))
        draw = ImageDraw.Draw(canvas)
        draw.text((14, 7), title, fill=(245, 248, 255), font=font_b)
        for idx, name in enumerate(grid_names):
            r_i, c_i = divmod(idx, cols)
            seq = frames_map[name]
            tile = seq[min(fi, len(seq) - 1)].resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(tile, (c_i * tw, banner_h + r_i * th))
        grid_frames.append(canvas)

    _save_gif(grid_frames, out_path, fps=fps)


def _plot_tcp_figures(
    rollouts: dict[str, dict],
    metrics_map: dict[str, dict],
    tcp_dir: Path,
) -> None:
    # Active throwing + deceleration window: 0 .. 0.42s (210 steps)
    active_n = 210

    # =========================================================================
    # Figure TCP-1: Constrained RB5-850E TCP Trajectories (all 9 constrained)
    # =========================================================================
    constrained_order = [
        ("Stationary", "#4c72b0", "--", 1.8),
        ("OptimBaseVel_Feasible_1mps", "#dd8452", "--", 2.0),
        ("A2C_Constrained", "#95a5a6", ":", 1.5),
        ("TD3_Constrained", "#f39c12", "-.", 1.6),
        ("SAC_Constrained", "#16a085", "-.", 1.6),
        ("TQC_Constrained", "#e84393", ":", 1.6),
        ("CMAES_BSpline_Constrained", "#8c564b", "-", 2.1),
        ("CVaR_SplineRL_Constrained", "#8e44ad", "-", 2.4),
        ("PPO_Constrained", "#d62728", "-", 2.5),
    ]
    constrained_order = [x for x in constrained_order if x[0] in rollouts]

    fig = plt.figure(figsize=(19.0, 11.0))
    ax3d = fig.add_subplot(2, 3, 1, projection="3d")
    ax_xy = fig.add_subplot(2, 3, 2)
    ax_xz = fig.add_subplot(2, 3, 3)
    ax_spd = fig.add_subplot(2, 3, 4)
    ax_xyz = fig.add_subplot(2, 3, 5)
    ax_omg = fig.add_subplot(2, 3, 6)

    # Workspace wireframe on 3D & 2D
    wx, wy, wz = DEFAULT_WORKSPACE * 1000.0  # mm (±400 x ±150 x ±150 mm)
    ax_xy.add_patch(
        Rectangle(
            (-wx, -wy),
            2 * wx,
            2 * wy,
            fill=False,
            edgecolor="#c0392b",
            linestyle="--",
            linewidth=1.4,
            label=f"Workspace limit (±{wx:.0f}×±{wy:.0f} mm)",
        )
    )
    ax_xz.add_patch(
        Rectangle(
            (-wx, -wz),
            2 * wx,
            2 * wz,
            fill=False,
            edgecolor="#c0392b",
            linestyle="--",
            linewidth=1.4,
            label=f"Workspace limit (±{wx:.0f}×±{wz:.0f} mm)",
        )
    )

    # Typical release window from PPO_Constrained
    ref_r = rollouts["PPO_Constrained"]
    rel_lo = float(np.nanmin(ref_r["exit_times"]))
    rel_hi = float(np.nanmax(ref_r["exit_times"]))

    for name, col, ls, lw in constrained_order:
        r = rollouts[name]
        t = r["t_s"][:active_n]
        off_mm = r["tcp_offset"][:active_n] * 1000.0
        spd = np.linalg.norm(r["tcp_vel"][:active_n], axis=1)
        omg = r["omega_actual"][:active_n]
        short_n = name.replace("_Constrained", "")

        ax3d.plot(off_mm[:, 0], off_mm[:, 1], off_mm[:, 2], color=col, linestyle=ls, linewidth=lw, label=short_n)
        ax3d.scatter([off_mm[-1, 0]], [off_mm[-1, 1]], [off_mm[-1, 2]], color=col, s=22)

        ax_xy.plot(off_mm[:, 0], off_mm[:, 1], color=col, linestyle=ls, linewidth=lw, label=short_n)
        ax_xy.scatter([off_mm[-1, 0]], [off_mm[-1, 1]], color=col, s=26, zorder=5)

        ax_xz.plot(off_mm[:, 0], off_mm[:, 2], color=col, linestyle=ls, linewidth=lw, label=short_n)
        ax_xz.scatter([off_mm[-1, 0]], [off_mm[-1, 2]], color=col, s=26, zorder=5)

        ax_spd.plot(t, spd, color=col, linestyle=ls, linewidth=lw, label=short_n)
        ax_omg.plot(t, omg, color=col, linestyle=ls, linewidth=lw, label=short_n)

    ax3d.scatter([0], [0], [0], color="black", marker="o", s=45, label="Start (0,0,0)")
    ax3d.set_xlabel("ΔX [mm]")
    ax3d.set_ylabel("ΔY [mm]")
    ax3d.set_zlabel("ΔZ [mm]")
    ax3d.set_title("Constrained RB5-850E: 3D TCP Displacement Path")
    ax3d.view_init(elev=24, azim=-55)

    ax_xy.scatter([0], [0], color="black", marker="o", s=50, zorder=6)
    ax_xy.set_xlabel("TCP ΔX [mm]")
    ax_xy.set_ylabel("TCP ΔY [mm]")
    ax_xy.set_title("Top-Down XY TCP Path (Workspace Saturation Visible)")
    ax_xy.set_aspect("equal", adjustable="box")
    ax_xy.set_xlim(-120, wx + 35)
    ax_xy.set_ylim(-wy - 30, wy + 30)
    ax_xy.grid(True, linestyle="--", alpha=0.45)
    ax_xy.legend(fontsize=7.3, loc="lower left", ncol=2)

    ax_xz.scatter([0], [0], color="black", marker="o", s=50, zorder=6)
    ax_xz.set_xlabel("TCP ΔX [mm]")
    ax_xz.set_ylabel("TCP ΔZ [mm]")
    ax_xz.set_title("Side-View XZ TCP Path (Vertical Free-Fall Unloading)")
    ax_xz.set_xlim(-120, wx + 35)
    ax_xz.set_ylim(-wz - 25, 45)
    ax_xz.grid(True, linestyle="--", alpha=0.45)
    ax_xz.legend(fontsize=7.2, loc="lower left", ncol=2)

    ax_spd.axvspan(rel_lo, rel_hi, color="#ffeaa7", alpha=0.45, label=f"Release window ({rel_lo:.2f}-{rel_hi:.2f}s)")
    ax_spd.axvline(0.36, color="#636e72", linestyle=":", linewidth=1.2, label="Horizon end (0.36s)")
    ax_spd.set_xlabel("Time [s]")
    ax_spd.set_ylabel("Actual TCP Speed ||v_TCP|| [m/s]")
    ax_spd.set_title("Actual RB5-850E TCP Speed Profile (500 Hz MuJoCo)")
    ax_spd.grid(True, linestyle="--", alpha=0.45)
    ax_spd.legend(fontsize=7.2, loc="upper right", ncol=2)

    # Panel 5: ΔX, ΔY, ΔZ components for top 3 constrained policies
    top3 = [
        ("PPO_Constrained", "#d62728"),
        ("CVaR_SplineRL_Constrained", "#8e44ad"),
        ("CMAES_BSpline_Constrained", "#8c564b"),
    ]
    for name, col in top3:
        r = rollouts[name]
        t = r["t_s"][:active_n]
        off_mm = r["tcp_offset"][:active_n] * 1000.0
        sn = name.replace("_Constrained", "")
        ax_xyz.plot(t, off_mm[:, 0], color=col, linestyle="-", linewidth=2.1, label=f"{sn} ΔX")
        ax_xyz.plot(t, off_mm[:, 1], color=col, linestyle="--", linewidth=1.7, label=f"{sn} ΔY")
        ax_xyz.plot(t, off_mm[:, 2], color=col, linestyle=":", linewidth=1.6, label=f"{sn} ΔZ")
    ax_xyz.axvspan(rel_lo, rel_hi, color="#ffeaa7", alpha=0.38)
    ax_xyz.axhline(0, color="black", linewidth=0.7, alpha=0.5)
    ax_xyz.set_xlabel("Time [s]")
    ax_xyz.set_ylabel("TCP Displacement [mm]")
    ax_xyz.set_title("Top-3 Constrained Policies: ΔX / ΔY / ΔZ Profiles")
    ax_xyz.grid(True, linestyle="--", alpha=0.45)
    ax_xyz.legend(fontsize=7.2, loc="lower left", ncol=3)

    ax_omg.axvspan(rel_lo, rel_hi, color="#ffeaa7", alpha=0.45, label="Release window")
    ax_omg.axhline(9.0, color="#4c72b0", linestyle="--", linewidth=1.1, alpha=0.7, label="Nominal ω₀=9 rad/s")
    ax_omg.set_xlabel("Time [s]")
    ax_omg.set_ylabel("Actual AK60 Motor ω(t) [rad/s]")
    ax_omg.set_title("End-Effector Motor Angular Velocity Coordination")
    ax_omg.grid(True, linestyle="--", alpha=0.45)
    ax_omg.legend(fontsize=7.2, loc="lower right", ncol=2)

    fig.suptitle(
        "Constrained RB5-850E Robot TCP & Motor Trajectories (All 9 Realistic Policies)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(tcp_dir / "fig_tcp1_constrained_trajectories.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Figure TCP-2: Ideal (Unconstrained) TCP Trajectories & Drop-Hacking
    # =========================================================================
    ideal_order = [
        ("OptimBaseVel_Ideal", "#2c3e50", ":", 1.8, False),
        ("PPO_Ideal", "#27ae60", "-", 2.3, False),
        ("CMAES_BSpline_Ideal", "#00a896", "-", 2.6, False),
        ("CVaR_SplineRL_Ideal", "#1f77b4", "-", 2.2, False),
        ("A2C_Ideal", "#f39c12", "--", 1.8, True),
        ("TD3_Ideal", "#e67e22", "--", 1.8, True),
        ("SAC_Ideal", "#e74c3c", "--", 2.2, True),
        ("TQC_Ideal", "#8e0000", "-.", 2.3, True),
        ("PPO_Ideal_NoRange(Degenerate)", "#6c3483", ":", 2.1, True),
    ]
    ideal_order = [x for x in ideal_order if x[0] in rollouts]

    fig = plt.figure(figsize=(19.0, 11.0))
    ax3d = fig.add_subplot(2, 3, 1, projection="3d")
    ax_xy = fig.add_subplot(2, 3, 2)
    ax_xz = fig.add_subplot(2, 3, 3)
    ax_spd = fig.add_subplot(2, 3, 4)
    ax_z = fig.add_subplot(2, 3, 5)
    ax_omg = fig.add_subplot(2, 3, 6)

    for name, col, ls, lw, is_hack in ideal_order:
        r = rollouts[name]
        t = r["t_s"][:active_n]
        pos = r["tcp_pos"][:active_n]
        spd = np.linalg.norm(r["tcp_vel"][:active_n], axis=1)
        omg = r["omega_actual"][:active_n]
        lbl = (
            "PPO_NoRange*"
            if "NoRange" in name
            else name.replace("_Ideal", "") + ("*" if is_hack else "")
        )
        ax3d.plot(pos[:, 0], pos[:, 1], pos[:, 2], color=col, linestyle=ls, linewidth=lw, label=lbl)
        ax_xy.plot(pos[:, 0], pos[:, 1], color=col, linestyle=ls, linewidth=lw, label=lbl)
        ax_xy.scatter([pos[-1, 0]], [pos[-1, 1]], color=col, s=28, zorder=5)
        ax_xz.plot(pos[:, 0], pos[:, 2], color=col, linestyle=ls, linewidth=lw, label=lbl)
        ax_xz.scatter([pos[-1, 0]], [pos[-1, 2]], color=col, s=28, zorder=5)
        ax_spd.plot(t, spd, color=col, linestyle=ls, linewidth=lw, label=lbl)
        ax_z.plot(t, pos[:, 2], color=col, linestyle=ls, linewidth=lw, label=lbl)
        ax_omg.plot(t, omg, color=col, linestyle=ls, linewidth=lw, label=lbl)

    ax3d.scatter([0.0], [-0.50], [0.97], color="black", s=50)
    ax3d.set_xlabel("World X [m]")
    ax3d.set_ylabel("World Y [m]")
    ax3d.set_zlabel("World Z [m]")
    ax3d.set_title("Ideal Unconstrained: 3D Carrier Path (* = Drop-Hack)")
    ax3d.view_init(elev=24, azim=-58)

    # Show RB5-850E tiny workspace box to scale (±0.40 x ±0.15 m)!
    ax_xy.add_patch(
        Rectangle((-0.40, -0.50 - 0.15), 0.80, 0.30, facecolor="#dd8452", alpha=0.35, edgecolor="#c0392b", linewidth=1.4, label="RB5-850E workspace (scale)")
    )
    ax_xy.scatter([0.0], [-0.50], color="black", s=50, zorder=6)
    ax_xy.set_xlabel("World TCP X [m]")
    ax_xy.set_ylabel("World TCP Y [m]")
    ax_xy.set_title("Top-Down XY Carrier Path vs Real Robot Workspace Scale")
    ax_xy.grid(True, linestyle="--", alpha=0.45)
    ax_xy.legend(fontsize=7.3, loc="lower left", ncol=2)

    ax_xz.axhline(0.0, color="#2c3e50", linewidth=2.0, label="Ground (z=0 m)")
    ax_xz.axhline(0.97, color="#7f8c8d", linestyle=":", linewidth=1.1, label="Start height (0.97 m)")
    ax_xz.scatter([0.0], [0.97], color="black", s=50, zorder=6)
    ax_xz.set_xlabel("World TCP X [m]")
    ax_xz.set_ylabel("World TCP Height Z [m]")
    ax_xz.set_title("Side-View XZ Path: Exposing -X Pull & Floor-Dive Hacking")
    ax_xz.grid(True, linestyle="--", alpha=0.45)
    ax_xz.legend(fontsize=7.2, loc="upper left", ncol=2)

    ax_spd.axhline(1.5, color="#c0392b", linestyle="--", linewidth=1.4, label="Real robot axis limit (1.5 m/s)")
    ax_spd.set_xlabel("Time [s]")
    ax_spd.set_ylabel("Actual Carrier Speed ||v_TCP|| [m/s]")
    ax_spd.set_title("Ideal Carrier Speed (10-16x Beyond Real Robot Limit)")
    ax_spd.grid(True, linestyle="--", alpha=0.45)
    ax_spd.legend(fontsize=7.2, loc="upper left", ncol=2)

    ax_z.axhline(0.97, color="#7f8c8d", linestyle=":", linewidth=1.2)
    ax_z.axhspan(0.0, 0.35, color="#f8d7da", alpha=0.5, label="Floor-drop zone (z < 0.35 m)")
    ax_z.set_xlabel("Time [s]")
    ax_z.set_ylabel("Carrier Height Z(t) [m]")
    ax_z.set_title("Vertical Release Height: Off-Policy RL Dives Toward Floor")
    ax_z.grid(True, linestyle="--", alpha=0.45)
    ax_z.legend(fontsize=7.4, loc="upper left")

    ax_omg.axhline(9.0, color="#7f8c8d", linestyle=":", linewidth=1.1)
    ax_omg.set_xlabel("Time [s]")
    ax_omg.set_ylabel("Actual Motor ω(t) [rad/s]")
    ax_omg.set_title("Ideal Motor Angular Velocity Profiles")
    ax_omg.grid(True, linestyle="--", alpha=0.45)
    ax_omg.legend(fontsize=7.2, loc="lower left", ncol=2)

    fig.suptitle(
        "Ideal Unconstrained TCP Trajectories: Valid High-Speed Throws vs Drop-at-Origin Reward Hacking (*)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(tcp_dir / "fig_tcp2_ideal_trajectories_and_hacking.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Figure TCP-3: Constrained vs Ideal Direct Kinematic Gap & Tracking
    # =========================================================================
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(17.6, 10.2))

    # Panel 1: Commanded vs Actual RB5-850E Servo Tracking (PPO & CVaR-SplineRL)
    for name, col in (("PPO_Constrained", "#d62728"), ("CVaR_SplineRL_Constrained", "#8e44ad")):
        r = rollouts[name]
        t = r["t_s"][:active_n]
        v_cmd = np.linalg.norm(r["cmd_vel"][:active_n], axis=1)
        v_act = np.linalg.norm(r["tcp_vel"][:active_n], axis=1)
        sn = name.replace("_Constrained", "")
        ax1.plot(t, v_cmd, color=col, linestyle="--", linewidth=1.7, alpha=0.8, label=f"{sn} Commanded")
        ax1.plot(t, v_act, color=col, linestyle="-", linewidth=2.3, label=f"{sn} Actual (MuJoCo 6-DOF)")
    ax1.axvspan(rel_lo, rel_hi, color="#ffeaa7", alpha=0.4, label="Friction release window")
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("TCP Speed ||v|| [m/s]")
    ax1.set_title("Realistic RB5-850E Servo Tracking: Commanded vs Actual TCP Speed")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8.3, loc="upper right")

    # Panel 2: Peak Actual Speed & Total TCP Path Length across key policies
    bar_policies = [
        "Stationary",
        "OptimBaseVel_Feasible_1mps",
        "PPO_Constrained",
        "CVaR_SplineRL_Constrained",
        "CMAES_BSpline_Constrained",
        "OptimBaseVel_Ideal",
        "PPO_Ideal",
        "CMAES_BSpline_Ideal",
        "SAC_Ideal",
        "TQC_Ideal",
    ]
    bar_policies = [p for p in bar_policies if p in rollouts]
    pk_spds = [float(np.max(np.linalg.norm(rollouts[p]["tcp_vel"][:active_n], axis=1))) for p in bar_policies]
    path_lens = [
        float(np.sum(np.linalg.norm(np.diff(rollouts[p]["tcp_pos"][:active_n], axis=0), axis=1)))
        for p in bar_policies
    ]
    x = np.arange(len(bar_policies))
    w = 0.38
    ax2_r = ax2.twinx()
    b1 = ax2.bar(x - w / 2, pk_spds, w, color="#2980b9", alpha=0.88, label="Peak Actual TCP Speed [m/s]")
    b2 = ax2_r.bar(x + w / 2, path_lens, w, color="#e67e22", alpha=0.88, label="Total TCP Path Length [m]")
    ax2.set_xticks(x)
    ax2.set_xticklabels([p.replace("_Constrained", " (C)").replace("_Ideal", " (I)") for p in bar_policies], rotation=28, ha="right", fontsize=8.2)
    ax2.set_ylabel("Peak Actual TCP Speed [m/s]", color="#2980b9")
    ax2_r.set_ylabel("Total TCP Travel Distance [m]", color="#d35400")
    ax2.set_title("Physical Effort Gap: Realistic RB5-850E vs Ideal Unconstrained")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax2.legend([b1, b2], ["Peak Actual Speed [m/s]", "Total TCP Travel [m]"], fontsize=8.3, loc="upper left")

    # Panel 3: Hero Policies XYZ Velocity Components (PPO_C vs CVaR_C vs CMAES_I scaled)
    hero_specs = [
        ("PPO_Constrained", "#d62728", "PPO (C)"),
        ("CVaR_SplineRL_Constrained", "#8e44ad", "CVaR-SplineRL (C)"),
    ]
    for name, col, lbl in hero_specs:
        r = rollouts[name]
        t = r["t_s"][:active_n]
        ax3.plot(t, r["tcp_vel"][:active_n, 0], color=col, linestyle="-", linewidth=2.2, label=f"{lbl} vx")
        ax3.plot(t, r["tcp_vel"][:active_n, 1], color=col, linestyle="--", linewidth=1.9, label=f"{lbl} vy")
        ax3.plot(t, r["tcp_vel"][:active_n, 2], color=col, linestyle=":", linewidth=1.8, label=f"{lbl} vz")
    for k, mu_v in enumerate(DEMO_FRICTIONS):
        et = float(rollouts["PPO_Constrained"]["exit_times"][k])
        if np.isfinite(et):
            ax3.axvline(et, color=FRICTION_RGBA[k][:3], linestyle="-.", linewidth=1.1, alpha=0.75)
            y_lbl = 1.32 - (k % 2) * 0.18
            ax3.text(et + 0.002, y_lbl, f"μ={mu_v:.1f}", va="top", ha="left", fontsize=7.2, color=FRICTION_RGBA[k][:3], fontweight="bold")
    ax3.set_ylim(-1.30, 1.42)
    ax3.axhline(0, color="black", linewidth=0.7, alpha=0.5)
    ax3.set_xlabel("Time [s]")
    ax3.set_ylabel("Actual TCP Velocity Component [m/s]")
    ax3.set_title("How Top Realistic Policies Compensate Across Friction Exit Times")
    ax3.grid(True, linestyle="--", alpha=0.45)
    ax3.legend(fontsize=7.8, loc="lower left", ncol=2)

    # Panel 4: Hero Policies Motor Angular Velocity + Release Instants
    for name, col, ls in (
        ("Stationary", "#4c72b0", "--"),
        ("PPO_Constrained", "#d62728", "-"),
        ("CVaR_SplineRL_Constrained", "#8e44ad", "-"),
        ("CMAES_BSpline_Constrained", "#8c564b", "-."),
        ("CMAES_BSpline_Ideal", "#00a896", "-"),
        ("SAC_Ideal", "#e74c3c", ":"),
    ):
        r = rollouts[name]
        t = r["t_s"][:active_n]
        ax4.plot(t, r["omega_actual"][:active_n], color=col, linestyle=ls, linewidth=2.1, label=name)
        for k in (0, 4):  # mark mu=0.10 (circle) and mu=0.50 (square) release instants
            et = float(r["exit_times"][k])
            if np.isfinite(et):
                idx_e = min(int(round(et / r["sim_dt"])), active_n - 1)
                ax4.scatter([et], [r["omega_actual"][idx_e]], color=col, marker="o" if k == 0 else "s", s=45, zorder=6)
    ax4.set_xlabel("Time [s]")
    ax4.set_ylabel("Actual Motor Angular Velocity ω(t) [rad/s]")
    ax4.set_title("Motor Speed Modulation at Release (Circle=μ0.1, Square=μ0.5)")
    ax4.grid(True, linestyle="--", alpha=0.45)
    ax4.legend(fontsize=8.0, loc="best")

    fig.tight_layout()
    fig.savefig(tcp_dir / "fig_tcp3_constrained_vs_ideal_kinematic_gap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-tag", type=str, default="02_full_benchmark_18_policies")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--skip-videos", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir.parent / "results" / args.run_tag
    pol_dir = out_dir / "policies"
    csv_dir = out_dir / "raw_csv"
    fig_dir = out_dir / "figures"
    tcp_dir = out_dir / "tcp_trajectories"
    vid_dir = out_dir / "videos"
    for d in (pol_dir, csv_dir, fig_dir, tcp_dir, vid_dir):
        d.mkdir(parents=True, exist_ok=True)

    full_df = pd.read_csv(csv_dir / "matrix_full_ranges.csv")
    metrics_01_05 = (
        full_df[full_df["eval_range"] == "0.10_0.50"]
        .set_index("method")
        .to_dict(orient="index")
    )

    # Compute exact OptimBaseVel_Ideal vector v_b* from Stationary on [0.10, 0.50]
    ref_frics = np.linspace(0.10, 0.50, 41)
    zero_cmds = np.zeros((18, 4), dtype=np.float64)
    df_stat0 = evaluate_filtered_trajectory(zero_cmds, ref_frics, control_motor=True)
    pts0 = df_stat0[["x_land", "y_land"]].to_numpy(dtype=np.float64)
    taus0 = df_stat0["impact_time_s"].to_numpy(dtype=np.float64)
    var_t = float(np.var(taus0, ddof=0))
    v_b_opt = -np.array(
        [
            float(np.mean((pts0[:, 0] - pts0[:, 0].mean()) * (taus0 - taus0.mean()))),
            float(np.mean((pts0[:, 1] - pts0[:, 1].mean()) * (taus0 - taus0.mean()))),
        ],
        dtype=np.float64,
    ) / max(var_t, 1e-9)

    # Build catalog of all 18 policies
    policy_specs: list[tuple[str, str, np.ndarray, np.ndarray | None]] = [
        ("Stationary", "constrained", zero_cmds, None),
        ("OptimBaseVel_Ideal", "ideal", zero_cmds, v_b_opt),
    ]
    feas_path = pol_dir / "OptimBaseVel_Feasible_1mps_cmds.npy"
    if feas_path.exists():
        policy_specs.append(("OptimBaseVel_Feasible_1mps", "constrained", np.load(feas_path), None))
    else:
        c1 = np.zeros((18, 4), dtype=np.float64)
        c1[:, 1] = 0.5 / 1.5
        policy_specs.append(("OptimBaseVel_Feasible_1mps", "constrained", c1, None))

    for algo in ("A2C", "PPO", "TD3", "SAC"):
        p = EXISTING_CONSTRAINED_DIR / f"exp1_{algo}_cmds.npy"
        if p.exists():
            policy_specs.append((f"{algo}_Constrained", "constrained", np.load(p), None))
    for algo in ("A2C", "PPO", "TD3", "SAC"):
        p = pol_dir / f"{algo}_Ideal_cmds.npy"
        if p.exists():
            policy_specs.append((f"{algo}_Ideal", "ideal", np.load(p), None))
    for sota in ("CMAES_BSpline", "CVaR_SplineRL", "TQC"):
        for regime, ek in (("Constrained", "constrained"), ("Ideal", "ideal")):
            p = pol_dir / f"{sota}_{regime}_cmds.npy"
            if p.exists():
                policy_specs.append((f"{sota}_{regime}", ek, np.load(p), None))
    deg_p = pol_dir / "PPO_Ideal_NoRangeConstraint_cmds.npy"
    if deg_p.exists():
        policy_specs.append(("PPO_Ideal_NoRange(Degenerate)", "ideal", np.load(deg_p), None))

    print(f"Rolling out 500 Hz TCP & multi-friction trajectories for {len(policy_specs)} policies...", flush=True)
    rollouts: dict[str, dict] = {}
    summary_rows = []
    active_n = 210

    for name, ek, cmds, const_v in policy_specs:
        if ek == "constrained":
            r = _rollout_constrained_detailed(cmds, DEMO_FRICTIONS)
        else:
            r = _rollout_ideal_detailed(cmds, DEMO_FRICTIONS, constant_vel_vec=const_v)
        rollouts[name] = r

        # Save per-policy 500 Hz TCP CSV (0..0.42s active motion + flight up to last_step)
        n_save = min(r["last_step"] + 1, len(r["t_s"]))
        tcp_df = pd.DataFrame(
            {
                "t_s": np.round(r["t_s"][:n_save], 4),
                "tcp_x_m": np.round(r["tcp_pos"][:n_save, 0], 5),
                "tcp_y_m": np.round(r["tcp_pos"][:n_save, 1], 5),
                "tcp_z_m": np.round(r["tcp_pos"][:n_save, 2], 5),
                "tcp_dx_m": np.round(r["tcp_offset"][:n_save, 0], 5),
                "tcp_dy_m": np.round(r["tcp_offset"][:n_save, 1], 5),
                "tcp_dz_m": np.round(r["tcp_offset"][:n_save, 2], 5),
                "tcp_vx_mps": np.round(r["tcp_vel"][:n_save, 0], 4),
                "tcp_vy_mps": np.round(r["tcp_vel"][:n_save, 1], 4),
                "tcp_vz_mps": np.round(r["tcp_vel"][:n_save, 2], 4),
                "tcp_speed_mps": np.round(np.linalg.norm(r["tcp_vel"][:n_save], axis=1), 4),
                "cmd_speed_mps": np.round(np.linalg.norm(r["cmd_vel"][:n_save], axis=1), 4),
                "omega_cmd_rads": np.round(r["omega_cmd"][:n_save], 4),
                "omega_actual_rads": np.round(r["omega_actual"][:n_save], 4),
            }
        )
        safe_fn = name.replace("(", "_").replace(")", "")
        tcp_df.to_csv(tcp_dir / f"{safe_fn}_tcp.csv", index=False)

        act_v = np.linalg.norm(r["tcp_vel"][:active_n], axis=1)
        cmd_v = np.linalg.norm(r["cmd_vel"][:active_n], axis=1)
        path_len = float(np.sum(np.linalg.norm(np.diff(r["tcp_pos"][:active_n], axis=0), axis=1)))
        max_disp = float(np.max(np.linalg.norm(r["tcp_offset"][:active_n], axis=1)))
        min_z = float(np.min(r["tcp_pos"][:active_n, 2]))
        max_z = float(np.max(r["tcp_pos"][:active_n, 2]))
        summary_rows.append(
            {
                "method": name,
                "env_kind": ek,
                "peak_actual_speed_mps": round(float(np.max(act_v)), 2),
                "peak_cmd_speed_mps": round(float(np.max(cmd_v)), 2),
                "tcp_path_length_m": round(path_len, 3),
                "max_tcp_disp_m": round(max_disp, 3),
                "min_tcp_z_m": round(min_z, 3),
                "max_tcp_z_m": round(max_z, 3),
                "omega_min_rads": round(float(np.min(r["omega_actual"][:active_n])), 2),
                "omega_max_rads": round(float(np.max(r["omega_actual"][:active_n])), 2),
                "exit_t_mu01_s": round(float(r["exit_times"][0]), 3) if np.isfinite(r["exit_times"][0]) else np.nan,
                "exit_t_mu05_s": round(float(r["exit_times"][-1]), 3) if np.isfinite(r["exit_times"][-1]) else np.nan,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(tcp_dir / "tcp_kinematics_summary.csv", index=False)
    print("\n=== TCP KINEMATICS SUMMARY ===", flush=True)
    print(summary_df.to_string(index=False), flush=True)

    print("\nGenerating TCP trajectory figures...", flush=True)
    _plot_tcp_figures(rollouts, metrics_01_05, fig_dir)

    if not args.skip_videos:
        print("\nRendering MuJoCo multi-friction videos (all 18 policies)...", flush=True)
        m_con = mujoco.MjModel.from_xml_path(XML_PATH)
        _brighten_model_for_render(m_con)
        d_con = mujoco.MjData(m_con)
        r_con = mujoco.Renderer(m_con, height=380, width=560)

        m_ide = mujoco.MjModel.from_xml_path(IDEAL_XML_PATH)
        _brighten_model_for_render(m_ide)
        d_ide = mujoco.MjData(m_ide)
        r_ide = mujoco.Renderer(m_ide, height=380, width=560)

        frames_map: dict[str, list[Image.Image]] = {}
        keyframes_map: dict[str, Image.Image] = {}
        for name, ek, _, _ in policy_specs:
            t0 = time.time()
            r = rollouts[name]
            m_row = metrics_01_05.get(name, {})
            if ek == "constrained":
                frames, kf = _render_policy_frames(name, r, m_row, r_con, m_con, d_con)
            else:
                frames, kf = _render_policy_frames(name, r, m_row, r_ide, m_ide, d_ide)
            frames_map[name] = frames
            keyframes_map[name] = kf
            safe_fn = name.replace("(", "_").replace(")", "")
            gif_path = vid_dir / f"{safe_fn}.gif"
            _save_gif(frames, gif_path, fps=args.fps)
            print(f"  Saved {gif_path.name:38s} ({len(frames):2d} frames, {time.time()-t0:.2f}s)", flush=True)

        r_con.close()
        r_ide.close()

        # Build 2 synced 2x3 comparison grid GIFs
        grid1_names = [
            "Stationary",
            "OptimBaseVel_Feasible_1mps",
            "TD3_Constrained",
            "PPO_Constrained",
            "CVaR_SplineRL_Constrained",
            "CMAES_BSpline_Constrained",
        ]
        _build_grid_gif(
            grid1_names,
            frames_map,
            vid_dir / "GRID_1_Constrained_Comparison_2x3.gif",
            title="Realistic RB5-850E Policies (Synced Multi-Friction Throws: mu = 0.10 to 0.50)",
            fps=18,
        )
        print("  Saved GRID_1_Constrained_Comparison_2x3.gif", flush=True)

        grid2_names = [
            "PPO_Constrained",
            "CVaR_SplineRL_Constrained",
            "CMAES_BSpline_Ideal",
            "PPO_Ideal",
            "SAC_Ideal",
            "TQC_Ideal",
        ]
        _build_grid_gif(
            grid2_names,
            frames_map,
            vid_dir / "GRID_2_Ideal_vs_Hacking_vs_Realistic_2x3.gif",
            title="Realistic Best vs Ideal Valid (CMA-ES, PPO) vs Off-Policy Drop-Hacking (SAC, TQC)",
            fps=18,
        )
        print("  Saved GRID_2_Ideal_vs_Hacking_vs_Realistic_2x3.gif", flush=True)

        # Build static high-res storyboard (2x4 = 8 iconic landing/flight frames)
        sb_names = [
            "Stationary",
            "OptimBaseVel_Feasible_1mps",
            "PPO_Constrained",
            "CVaR_SplineRL_Constrained",
            "CMAES_BSpline_Ideal",
            "PPO_Ideal",
            "SAC_Ideal",
            "TQC_Ideal",
        ]
        fig, axes = plt.subplots(2, 4, figsize=(20.0, 9.2))
        for idx, nm in enumerate(sb_names):
            ax = axes[idx // 4, idx % 4]
            # Show final landing frame so the 5 colored landing discs & trails are unmistakable
            ax.imshow(np.asarray(frames_map[nm][-1]))
            ax.axis("off")
        fig.suptitle(
            "MuJoCo Multi-Friction Throw Recordings (mu = 0.10 Cyan to 0.50 Red, Magenta = TCP Path)",
            fontsize=14,
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_video_storyboard_comparison.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("  Saved fig_video_storyboard_comparison.png", flush=True)

    print(f"\nAll TCP plots and MuJoCo recordings finished in {time.time()-t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
