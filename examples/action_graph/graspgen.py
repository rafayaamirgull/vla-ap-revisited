"""GraspGen-X proposals in the wrist graph's world frame and MuJoCo verification."""

import copy
import json
import logging
from pathlib import Path
import subprocess

import numpy as np

log = logging.getLogger(__name__)


def generate(graph, graph_path, nodes, output):
    keys = [n["target"] for n in nodes if n["action"] == "grasp"]
    if not keys:
        return
    if len(set(keys)) != len(keys) or any(n["action"] == "push" and n["target"] in keys for n in nodes):
        raise ValueError("GraspGen needs fresh points after moving a target")
    name = graph.get("pointcloud_file", "")
    if not name or Path(name).name != name:
        raise ValueError("Expected the scene graph's companion pointcloud_file")
    path = graph_path.parent / name
    with np.load(path, allow_pickle=False) as clouds:
        for key in keys:
            if key + "_world_xyz_m" not in clouds:
                raise ValueError(f"{path} lacks world XYZ points for {key}")
            points = clouds[key + "_world_xyz_m"]
            item = next(n for n in graph["nodes"] if n["id"] == key)
            if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 32 or
                    not np.isfinite(points).all() or
                    not np.allclose(np.median(points, axis=0), item["centroid_world_m"], atol=.005)):
                raise ValueError(f"{key}: insufficient or mismatched world XYZ points")
            log.info("GraspGen-X %s: %d world points", key, len(points))
    destination = output / "grasps.npz"
    cmd = ["/opt/ggx/bin/python", "-u", str(Path(__file__).with_name("graspgen_worker.py")),
           str(path), str(destination), *sorted(keys)]
    if not Path(cmd[0]).is_file():
        raise ValueError("Run bash /workspace/examples/action_graph/setup_graspgen.sh inside Docker first")
    log.info("Generating GraspGen-X proposals. Worker log: %s", output / "graspgen.log")
    with (output / "graspgen.log").open("w") as stream:
        result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError(f"GraspGen-X inference failed. See {output / 'graspgen.log'}")
    for node in nodes:
        if node["action"] == "grasp":
            node["grasp_candidates"] = str(destination.resolve())


def pinch_pose(base, current):
    """Map X closing / Z approach to the Menagerie Y closing / Z approach site."""
    if (base.shape != (4, 4) or not np.allclose(base[3], [0, 0, 0, 1]) or not np.isfinite(base).all() or
            not np.allclose(base[:3,:3].T @ base[:3,:3], np.eye(3), atol=.002)
            or np.linalg.det(base[:3,:3]) < .99):
        raise ValueError("Malformed gripper pose")
    pose = np.eye(4)
    pose[:3, 3] = base[:3, 3] + .136 * base[:3, 2]
    pose[:3, :3] = base[:3,:3] @ np.array([[0,1,0],[-1,0,0],[0,0,1]])
    if np.sum(current[:, :2] * pose[:3, :2]) < 0:
        pose[:3, :2] *= -1
    return pose


def grasp(controller, node, body, *, box_geom=None):
    """Pick the highest-scored pose that passes a simulated approach and lift."""
    from primitives import ActionError, ArmIK

    key = node["target"]
    if "grasp_candidates" not in node:
        return controller.grasp(key, box_geom=box_geom)
    path = Path(node["grasp_candidates"])
    if "pinch_pose" not in node:
        with np.load(path, allow_pickle=False) as library:
            poses = library[key]
            scores = library[key + "_scores"]
        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            raise ValueError("Invalid GraspGen-X pose array")
        if scores.shape != (len(poses),) or not np.isfinite(scores).all():
            raise ValueError("Invalid GraspGen-X scores")
        trials = []
        record = path.parent / f"{node['id']}_selection.json"
        for index in np.argsort(-scores):
            if str(index) in node.get("failed_transfers", {}):
                continue
            pose = pinch_pose(poses[index], controller.arm.tool_rotation)
            # Tabletop transfer and vertical release need a near-downward approach.
            if pose[2, 2] > -.94 or pose[2, 3] <= controller.table_top + .01:
                continue
            trial = copy.copy(controller)
            trial.data = copy.copy(controller.data)
            trial.arm = ArmIK(controller.model, trial.data)
            attempt = dict(index=int(index), score=float(scores[index]), pinch_pose=pose.tolist())
            trials.append(attempt)
            try:
                trial.grasp(key, pinch_pose=pose)
                if trial.held_body_id != body:
                    raise ActionError("Wrong target")
                if any(np.linalg.norm(trial.data.xpos[b] - controller.data.xpos[b]) > .01
                       for b in controller.object_body_ids if b != body):
                    raise ActionError("Neighbor displaced")
            except (ActionError, ValueError) as exc:
                attempt["error"] = str(exc)
                log.info("GraspGen-X %s candidate %d rejected: %s", key, index, exc)
                continue
            node.update(attempt)
            log.info("GraspGen-X %s selected candidate %d score %.4f", key, index, scores[index])
            break
        record.write_text(json.dumps(dict(target=key, total=len(poses), selected=node.get("index"),
                                          failed_transfers=node.get("failed_transfers", {}), trials=trials), indent=2))
        if "pinch_pose" not in node:
            raise ActionError(f"No verified GraspGen-X grasp for {key}. See {record}")
    return controller.grasp(key, pinch_pose=np.asarray(node["pinch_pose"]))
