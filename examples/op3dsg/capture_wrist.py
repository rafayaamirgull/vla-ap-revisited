"""Render a stationary MuJoCo scene from several attainable wrist poses."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "action_primitives"))
from primitives import ActionError, ArmIK
from run import build_scene, initialize, scene_module


def contact_pairs(data: mujoco.MjData) -> set[tuple[int, int]]:
    return {tuple(sorted((int(contact.geom1), int(contact.geom2))))
            for contact in data.contact[:data.ncon]}


def scan_poses(arm: ArmIK):
    center, orientation = arm.pose()
    yield arm.data.qpos[arm.qpos_ids].copy()
    # Translate and tilt the wrist around the workspace with the table in view.
    # These are camera viewpoints, independent of any object's identity or pose.
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            if x == y == 0:
                continue
            position = center + [0.18 * x, 0.11 * y, 0.025]
            tilt = Rotation.from_euler("xy", [12 * y, -12 * x],
                                       degrees=True).as_matrix()
            yield arm.solve(position, tilt @ orientation)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--hb-count", type=int, choices=(2, 3))
    parser.add_argument("--hb-root", type=Path)
    parser.add_argument("--cube-only", action="store_true")
    parser.add_argument("--with-drawer", action="store_true")
    parser.add_argument("--rest-pose", choices=scene_module.REST_POSES,
                        default=scene_module.DEFAULT_REST_POSE,
                        help="starting wrist view (default: oblique)")
    args = parser.parse_args()
    if args.cube_only and (args.hb_count is not None or args.hb_root is not None):
        parser.error("--cube-only cannot be combined with HomebrewedDB options")
    if args.output_dir.exists():
        parser.error("choose a new --output-dir for each sweep")
    try:
        if not args.cube_only and scene_module.resolve_hb_root(args.hb_root) is None:
            raise ValueError("mount HomebrewedDB or pass --cube-only")
        scene = build_scene(hb_root=args.hb_root, seed=args.seed, hb_count=args.hb_count,
                            with_drawer=args.with_drawer, cube_only=args.cube_only)
        model = scene.model
        settled = initialize(scene)
        arm = ArmIK(model, settled)
        poses = list(scan_poses(arm))
        # Retain the established sweep geometry and replace just its first view.
        if args.rest_pose != "top-down":
            observation = initialize(scene, rest_pose=args.rest_pose)
            poses[0] = observation.qpos[arm.qpos_ids].copy()
        snapshot = mujoco.MjData(model)
        snapshot.time = settled.time
        snapshot.qpos[:] = settled.qpos
        snapshot.ctrl[:] = settled.ctrl
        if model.na:
            snapshot.act[:] = settled.act
        initial_contacts = contact_pairs(settled)
        for joints in poses:
            snapshot.qpos[arm.qpos_ids] = joints
            mujoco.mj_forward(model, snapshot)
            if contact_pairs(snapshot) - initial_contacts:
                raise ValueError("a wrist viewpoint introduces a collision; try another scene")

        with mujoco.Renderer(model, width=scene_module.WIDTH,
                            height=scene_module.HEIGHT) as renderer:
            args.output_dir.mkdir(parents=True, exist_ok=False)
            for frame, joints in enumerate(poses):
                snapshot.qpos[arm.qpos_ids] = joints
                mujoco.mj_forward(model, snapshot)
                rgb, depth = scene_module.capture(renderer, snapshot)
                metadata = scene_module.capture_metadata(
                    model, snapshot, frame, scene, rgb, depth)
                scene_module.save_capture(args.output_dir, f"frame_{frame:04d}",
                                          rgb, depth, metadata)
    except (OSError, ValueError, ActionError) as exc:
        parser.error(str(exc))
    print(f"Saved {len(poses)} posed wrist RGB-D views to {args.output_dir}")


if __name__ == "__main__":
    main()
