#!/usr/bin/env python3
"""带 FSM 和速度指令输入的极简 Go2 开环 trot 控制器。"""

from __future__ import annotations

import math

import numpy as np


class SimpleTrotController:
    """根据 FSM 状态和速度指令生成 12 个关节目标角。"""

    # 顺序必须和 go2.xml 里的 actuator 顺序一致
    MOTOR_ORDER = (
        "FR_hip",
        "FR_thigh",
        "FR_calf",
        "FL_hip",
        "FL_thigh",
        "FL_calf",
        "RR_hip",
        "RR_thigh",
        "RR_calf",
        "RL_hip",
        "RL_thigh",
        "RL_calf",
    )

    LEG_ORDER = ("FR", "FL", "RR", "RL")

    def __init__(
        self,
        stand_pose: np.ndarray | None = None,
        lie_pose: np.ndarray | None = None,
        freq: float = 1.8,
        stand_transition_time: float = 1.5,
        lie_transition_time: float = 0.8,
        walk_blend_time: float = 0.5,
        command_filter_time: float = 0.12,
    ) -> None:
        # 默认站立姿态：髋外展 0，大腿 0.8，小腿 -1.5。
        self.stand_pose = np.array(
            stand_pose
            if stand_pose is not None
            else [0.0, 0.8, -1.5] * 4,
            dtype=float,
        )

        # lie 使用更收拢的姿态，比全零更容易把机身压低，减少落地时的弹跳。
        self.lie_pose = np.array(
            lie_pose
            if lie_pose is not None
            else [0.0, 1.25, -2.35] * 4,
            dtype=float,
        )

        self.freq = freq
        self.stand_transition_time = stand_transition_time
        self.lie_transition_time = lie_transition_time
        self.walk_blend_time = walk_blend_time
        self.command_filter_time = command_filter_time

        # 这些上限要和 sim_env.py 的按键步进量级匹配，用于把速度指令归一化到 [-1, 1]。
        self.max_vx = 0.35
        self.max_vy = 0.20
        self.max_vyaw = 0.80

        # 开环步态幅值。这里保持较保守，先优先稳定，再追求大步幅。
        self.hip_trot_amp = 0.03
        self.hip_lateral_bias_amp = 0.10
        self.hip_lateral_swing_amp = 0.06
        self.thigh_forward_amp = 0.30
        self.thigh_turn_amp = 0.18
        self.calf_lift_amp = 0.40

        # 对角腿同相：FL + RR / FR + RL。
        self.phase_offset = {
            "FL": 0.0,
            "RR": 0.0,
            "FR": math.pi,
            "RL": math.pi,
        }

        # 左侧腿为 +1，右侧腿为 -1，用于实现侧移和转向的左右不对称。
        self.side_sign = {
            "FL": 1.0,
            "RL": 1.0,
            "FR": -1.0,
            "RR": -1.0,
        }

        self.current_state = "lie"
        self.transition_start_time = 0.0
        self.transition_start_pose = self.lie_pose.copy()
        self.transition_target_pose = self.lie_pose.copy()
        self.walk_entry_time = 0.0
        self.walk_entry_pose = self.lie_pose.copy()
        self.last_output = self.lie_pose.copy()
        self.last_time: float | None = None
        self.filtered_cmd = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}

    def initialize(
        self,
        initial_pose: np.ndarray,
        initial_state: str = "lie",
        sim_time: float = 0.0,
    ) -> None:
        """用当前关节角初始化控制器，避免仿真刚启动就瞬间跳变。"""
        initial_pose = np.array(initial_pose, dtype=float)

        self.current_state = initial_state
        self.transition_start_time = sim_time
        self.transition_start_pose = initial_pose.copy()
        self.transition_target_pose = self._pose_for_state(initial_state)
        self.walk_entry_time = sim_time
        self.walk_entry_pose = initial_pose.copy()
        self.last_output = initial_pose.copy()
        self.last_time = sim_time
        self.filtered_cmd = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}

    def get_target_positions(
        self,
        sim_time: float,
        cmd: dict[str, float | str] | None = None,
    ) -> np.ndarray:
        """返回 12 维目标关节角，顺序和 MOTOR_ORDER 一致。"""
        cmd = cmd or {"vx": 0.0, "vy": 0.0, "vyaw": 0.0, "state": "lie"}
        desired_state = str(cmd.get("state", "lie"))
        if desired_state not in {"lie", "stand", "walk"}:
            desired_state = "lie"

        if desired_state != self.current_state:
            self._begin_state_transition(desired_state, sim_time)

        filtered_cmd = self._filter_command(sim_time, cmd)

        if self.current_state == "lie":
            targets = self._get_pose_target(sim_time, self.lie_transition_time)
        elif self.current_state == "stand":
            targets = self._get_pose_target(sim_time, self.stand_transition_time)
        else:
            targets = self._get_walk_target(sim_time, filtered_cmd)

        self.last_output = targets.copy()
        return targets

    def _begin_state_transition(self, next_state: str, sim_time: float) -> None:
        self.current_state = next_state
        self.transition_start_time = sim_time
        self.transition_start_pose = self.last_output.copy()
        self.transition_target_pose = self._pose_for_state(next_state)

        if next_state == "walk":
            self.walk_entry_time = sim_time
            self.walk_entry_pose = self.last_output.copy()

    def _pose_for_state(self, state: str) -> np.ndarray:
        if state == "lie":
            return self.lie_pose.copy()
        return self.stand_pose.copy()

    def _get_pose_target(self, sim_time: float, duration: float) -> np.ndarray:
        # 这里用线性插值做状态切换：
        # from_pose -> target_pose 在约 1~2 秒内渐进过渡，
        # 避免 lie/stand 切换时目标角突然跳变把机身弹飞。
        if duration <= 0.0:
            return self.transition_target_pose.copy()

        alpha = np.clip((sim_time - self.transition_start_time) / duration, 0.0, 1.0)
        return (1.0 - alpha) * self.transition_start_pose + alpha * self.transition_target_pose

    def _filter_command(
        self,
        sim_time: float,
        cmd: dict[str, float | str],
    ) -> dict[str, float]:
        if self.last_time is None:
            dt = 0.0
        else:
            dt = max(0.0, sim_time - self.last_time)
        self.last_time = sim_time

        if dt <= 0.0:
            alpha = 1.0
        else:
            alpha = 1.0 - math.exp(-dt / self.command_filter_time)

        for key in ("vx", "vy", "vyaw"):
            target = float(cmd.get(key, 0.0))
            self.filtered_cmd[key] += alpha * (target - self.filtered_cmd[key])

        return dict(self.filtered_cmd)

    def _get_walk_target(self, sim_time: float, filtered_cmd: dict[str, float]) -> np.ndarray:
        targets = self.stand_pose.copy()

        vx = np.clip(filtered_cmd["vx"] / self.max_vx, -1.0, 1.0)
        vy = np.clip(filtered_cmd["vy"] / self.max_vy, -1.0, 1.0)
        vyaw = np.clip(filtered_cmd["vyaw"] / self.max_vyaw, -1.0, 1.0)
        motion_level = max(abs(vx), abs(vy), abs(vyaw))

        # 没有移动指令时，walk 状态就退回稳定的站立姿态。
        if motion_level < 1e-3:
            walk_blend = np.clip(
                (sim_time - self.walk_entry_time) / self.walk_blend_time,
                0.0,
                1.0,
            )
            return (1.0 - walk_blend) * self.walk_entry_pose + walk_blend * targets

        omega = 2.0 * math.pi * self.freq
        walk_blend = np.clip(
            (sim_time - self.walk_entry_time) / self.walk_blend_time,
            0.0,
            1.0,
        )

        for leg_idx, leg in enumerate(self.LEG_ORDER):
            phase = omega * (sim_time - self.walk_entry_time) + self.phase_offset[leg]
            swing = math.sin(phase)
            lift = max(0.0, swing)
            side = self.side_sign[leg]
            base = leg_idx * 3

            # vy 主要调节 hip 的左右偏置和摆动幅值，实现简单的侧移。
            hip_bias = side * self.hip_lateral_bias_amp * vy
            hip_swing = side * self.hip_lateral_swing_amp * vy * swing
            hip_trot = side * self.hip_trot_amp * swing * motion_level
            targets[base + 0] += hip_bias + hip_swing + hip_trot

            # vx 决定前后迈步幅值；vyaw 通过左右两侧前后摆幅不对称实现开环转向。
            fore_aft = self.thigh_forward_amp * vx + self.thigh_turn_amp * (-side) * vyaw
            targets[base + 1] += fore_aft * swing

            # 摆动相抬腿，motion_level 越大抬腿越明显。
            lift_gain = 0.35 + 0.65 * motion_level
            targets[base + 2] += self.calf_lift_amp * lift_gain * lift

        return (1.0 - walk_blend) * self.walk_entry_pose + walk_blend * targets
