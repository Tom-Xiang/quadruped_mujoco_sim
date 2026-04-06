#!/usr/bin/env python3
"""MuJoCo viewer launcher for the bundled Go2 scene."""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import glfw
import mujoco
import numpy as np

try:
    from simple_walk import SimpleTrotController
except ImportError:
    from mujoco_env.simple_walk import SimpleTrotController


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = BASE_DIR / "models" / "scene.xml"
DEFAULT_KEYFRAME = "home"
JOINT_ORDER = (
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
)

# 全局速度指令。Space 在 lie -> stand -> walk 之间循环切换。
cmd = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0, "state": "lie"}

STATE_CYCLE = ("lie", "stand", "walk")
MOVE_KEY_CODES = (
    glfw.KEY_W,
    glfw.KEY_S,
    glfw.KEY_A,
    glfw.KEY_D,
    glfw.KEY_J,
    glfw.KEY_L,
)

# 这些是给 simple_walk.py 的目标指令量级，控制器内部会再做归一化。
VX_STEP = 0.35
VY_STEP = 0.20
VYAW_STEP = 0.80

# passive viewer 主要暴露按键回调；如果某些平台拿不到 release 事件，
# 就用这个超时把速度归零，避免松手后机器人还一直收到旧指令。
KEY_REPEAT_TIMEOUT = 0.35
SPACE_DEBOUNCE = 0.20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the MuJoCo viewer.")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Path to the MuJoCo XML model file.",
    )
    parser.add_argument(
        "--keyframe",
        default=DEFAULT_KEYFRAME,
        help="Named keyframe to apply before launching the viewer. Use an empty string to skip.",
    )
    return parser.parse_args()


def apply_keyframe(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    keyframe_name: str,
) -> None:
    if not keyframe_name:
        mujoco.mj_forward(model, data)
        return

    keyframe_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, keyframe_name)
    if keyframe_id == -1:
        print(f'Keyframe "{keyframe_name}" not found, starting from the default state.')
        mujoco.mj_forward(model, data)
        return

    mujoco.mj_resetDataKeyframe(model, data, keyframe_id)
    mujoco.mj_forward(model, data)


def get_joint_state_indices(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    qpos_ids = []
    qvel_ids = []

    for joint_name in JOINT_ORDER:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id == -1:
            raise ValueError(f"Joint not found in model: {joint_name}")
        qpos_ids.append(model.jnt_qposadr[joint_id])
        qvel_ids.append(model.jnt_dofadr[joint_id])

    return np.array(qpos_ids, dtype=int), np.array(qvel_ids, dtype=int)


def make_key_callback(
    command: dict[str, float | str],
    key_state: dict[int, dict[str, float | bool]],
    command_lock: threading.Lock,
):
    space_last_toggle = {"time": -1.0}

    def key_callback(keycode: int) -> None:
        now = time.monotonic()
        keycode = int(keycode)

        # Space 用于切换 FSM 状态，并在切换时清空速度指令，避免切状态时残留旧命令。
        if keycode == glfw.KEY_SPACE:
            if now - space_last_toggle["time"] < SPACE_DEBOUNCE:
                return

            with command_lock:
                state_index = STATE_CYCLE.index(str(command["state"]))
                command["state"] = STATE_CYCLE[(state_index + 1) % len(STATE_CYCLE)]
                command["vx"] = 0.0
                command["vy"] = 0.0
                command["vyaw"] = 0.0
                for info in key_state.values():
                    info["active"] = False
                    info["last_seen"] = 0.0

            space_last_toggle["time"] = now
            print(
                f"[Keyboard] state -> {command['state']}, "
                "motion command reset to zero."
            )
            return

        if keycode not in key_state:
            return

        pressed = True

        # MuJoCo viewer 的 Python 包只把键码传给回调。
        # 这里利用当前 GLFW 上下文读取按键状态：
        # 1. 如果本平台能收到 release 事件，就能立即把 active 置 False。
        # 2. 如果拿不到 release，就靠主循环里的超时兜底清零。
        window = glfw.get_current_context()
        if window is not None:
            try:
                glfw_state = glfw.get_key(window, keycode)
            except glfw.GLFWError:
                glfw_state = glfw.PRESS
            pressed = glfw_state in (glfw.PRESS, glfw.REPEAT)

        with command_lock:
            key_state[keycode]["active"] = pressed
            key_state[keycode]["last_seen"] = now if pressed else 0.0

    return key_callback


def refresh_velocity_command(
    command: dict[str, float | str],
    key_state: dict[int, dict[str, float | bool]],
    command_lock: threading.Lock,
) -> dict[str, float | str]:
    now = time.monotonic()

    with command_lock:
        for info in key_state.values():
            if info["active"] and now - float(info["last_seen"]) > KEY_REPEAT_TIMEOUT:
                info["active"] = False
                info["last_seen"] = 0.0

        w_active = bool(key_state[glfw.KEY_W]["active"])
        s_active = bool(key_state[glfw.KEY_S]["active"])
        a_active = bool(key_state[glfw.KEY_A]["active"])
        d_active = bool(key_state[glfw.KEY_D]["active"])
        j_active = bool(key_state[glfw.KEY_J]["active"])
        l_active = bool(key_state[glfw.KEY_L]["active"])

        # 约定：
        # W/S: 前进/后退
        # A/D: 向左/向右平移
        # J/L: 左转/右转（逆时针/顺时针）
        command["vx"] = VX_STEP * (float(w_active) - float(s_active))
        command["vy"] = VY_STEP * (float(a_active) - float(d_active))
        command["vyaw"] = VYAW_STEP * (float(j_active) - float(l_active))

        return dict(command)


def run_viewer(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    controller: SimpleTrotController,
) -> None:
    try:
        import mujoco.viewer
    except ImportError as exc:
        raise RuntimeError("MuJoCo viewer is unavailable in the current Python environment.") from exc

    qpos_ids, qvel_ids = get_joint_state_indices(model)
    ctrl_min = model.actuator_ctrlrange[:, 0]
    ctrl_max = model.actuator_ctrlrange[:, 1]

    # 极简关节 PD：simple_walk 只负责给目标角，这里转成力矩。
    kp = np.array([25.0, 45.0, 35.0] * 4)
    kd = np.array([0.8, 1.5, 1.0] * 4)

    command_lock = threading.Lock()
    key_state = {
        keycode: {"active": False, "last_seen": 0.0}
        for keycode in MOVE_KEY_CODES
    }
    key_callback = make_key_callback(cmd, key_state, command_lock)

    controller.initialize(data.qpos[qpos_ids], initial_state=str(cmd["state"]), sim_time=data.time)

    print("Keyboard controls:")
    print("  Space: lie -> stand -> walk")
    print("  W/S: forward/backward")
    print("  A/D: strafe left/right")
    print("  J/L: yaw left/right")

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        while viewer.is_running():
            cmd_snapshot = refresh_velocity_command(cmd, key_state, command_lock)

            q_target = controller.get_target_positions(data.time, cmd_snapshot)
            q = data.qpos[qpos_ids]
            qd = data.qvel[qvel_ids]
            tau = kp * (q_target - q) - kd * qd
            data.ctrl[:] = np.clip(tau, ctrl_min, ctrl_max)

            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)

    print("Viewer closed.")


def main() -> None:
    args = parse_args()
    model_path = args.model.expanduser().resolve()

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    apply_keyframe(model, data, args.keyframe)
    controller = SimpleTrotController()
    run_viewer(model, data, controller)


if __name__ == "__main__":
    main()
