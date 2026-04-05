#!/usr/bin/env python3
"""MuJoCo viewer launcher for the bundled Go2 scene."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = BASE_DIR / "models" / "scene.xml"
DEFAULT_KEYFRAME = "home"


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


def run_viewer(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    try:
        import mujoco.viewer
    except ImportError as exc:
        raise RuntimeError("MuJoCo viewer is unavailable in the current Python environment.") from exc

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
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
    run_viewer(model, data)


if __name__ == "__main__":
    main()
