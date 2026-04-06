#!/usr/bin/env python3
"""带 FSM 和速度输入的极简 Go2 开环 trot 控制器。

这个文件不直接做动力学仿真，而是专门负责根据状态机和速度命令，
生成 12 维关节目标角，供 `sim_env.py` 里的关节 PD 控制器使用。
"""

from __future__ import annotations

import math

import numpy as np


class SimpleTrotController:
    """根据 FSM 状态和速度指令生成 12 个关节目标角。

    支持三种状态：
    - `lie`：趴下/收腿姿态；
    - `stand`：稳定站立姿态；
    - `walk`：基于开环相位的简化 trot 步态。

    这个类的核心职责是“产生目标角”，不负责把目标角变成力矩。
    """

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
        """初始化控制器参数和内部状态。

        参数主要控制：
        - 不同状态下的参考姿态；
        - lie/stand/walk 切换时的过渡时间；
        - 步态频率、抬腿幅值、侧移/转向幅值；
        - 速度命令的一阶低通滤波时间常数。
        """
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
        """返回 12 维目标关节角，顺序和 `MOTOR_ORDER` 一致。

        这是控制器的主接口，外部每个仿真步都会调用它。
        它会先处理状态切换，再过滤输入命令，最后根据当前状态输出目标角。
        """
        cmd = cmd or {"vx": 0.0, "vy": 0.0, "vyaw": 0.0, "state": "lie"}
        desired_state = str(cmd.get("state", "lie"))
        if desired_state not in {"lie", "stand", "walk"}:
            desired_state = "lie"

        # 一旦外部期望状态变化，就记录“从哪里切过去”和“要切到哪里”。
        if desired_state != self.current_state:
            self._begin_state_transition(desired_state, sim_time)

        # 对速度命令做平滑，避免键盘输入导致目标角突变。
        filtered_cmd = self._filter_command(sim_time, cmd)

        # lie/stand 走固定姿态插值，walk 则进入开环步态生成器。
        if self.current_state == "lie":
            targets = self._get_pose_target(sim_time, self.lie_transition_time)
        elif self.current_state == "stand":
            targets = self._get_pose_target(sim_time, self.stand_transition_time)
        else:
            targets = self._get_walk_target(sim_time, filtered_cmd)

        self.last_output = targets.copy()
        return targets

    def _begin_state_transition(self, next_state: str, sim_time: float) -> None:
        """记录一次 FSM 状态切换的起点和目标。

        这个辅助函数的作用是给后续插值提供上下文，
        这样状态切换时不会从“固定模板姿态”硬跳，而是从当前输出平滑过渡。
        """
        self.current_state = next_state
        self.transition_start_time = sim_time
        self.transition_start_pose = self.last_output.copy()
        self.transition_target_pose = self._pose_for_state(next_state)

        if next_state == "walk":
            # 进入 walk 时记住切换瞬间的姿态，后面用它和步态输出做 blend。
            self.walk_entry_time = sim_time
            self.walk_entry_pose = self.last_output.copy()

    def _pose_for_state(self, state: str) -> np.ndarray:
        """返回某个状态对应的静态参考姿态。"""
        if state == "lie":
            return self.lie_pose.copy()
        return self.stand_pose.copy()

    def _get_pose_target(self, sim_time: float, duration: float) -> np.ndarray:
        """在两个固定姿态之间做线性插值。

        这个函数服务于 `lie <-> stand` 以及 `stand -> walk` 的静态部分过渡，
        目标是让姿态变化可控、连续。
        """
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
        """对速度输入做一阶低通滤波。

        键盘输入是离散、突变的，如果直接拿来驱动步态幅值，
        关节目标角会有明显尖跳；这里用指数平滑把变化放缓。
        """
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
        """生成 walk 状态下的开环 trot 目标角。

        主要思想：
        - 从站立姿态出发；
        - 用相位差控制对角腿同步；
        - 用 `vx/vy/vyaw` 分别调节前后迈步、横向摆动和转向不对称；
        - 用 `walk_blend` 让进入步态时更平滑。
        """
        targets = self.stand_pose.copy()

        # 把真实速度量纲归一化到 [-1, 1]，后面的幅值调制统一用无量纲量来做。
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
            # `phase_offset` 让对角腿同相，形成最基本的 trot 节奏。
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

        # 刚进入 walk 时，把“切换瞬间姿态”和“当前步态输出”做一段时间混合，
        # 防止从 stand 突然切到某个相位的腿部摆动而出现跳变。
        return (1.0 - walk_blend) * self.walk_entry_pose + walk_blend * targets
