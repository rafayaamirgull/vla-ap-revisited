"""Bounded evaluation of learned joint targets in a fresh MuJoCo replay."""

import json
from pathlib import Path
import tempfile

import numpy as np

from demos import PERIOD, instruction, observation
from planning import compact_scene, compile_commands
from relative import relation_holds
from replay import (ActionError, ActionPrimitives, ActionVisualizer, destination_region,
                    replay_graph, scene_module)


def check_plan(plan, graph):
    if (plan["status"] != "proposed" or plan["scene"]["source"] != "wrist"
            or graph["provenance"]["rgb_sha256"] != plan["image"]["rgb_sha256"]):
        raise ValueError("A matching proposed wrist graph is required")
    if not plan["nodes"] or any(n["action"] not in ("grasp", "place", "push") for n in plan["nodes"]):
        raise ValueError("SmolVLA evaluation supports grasp, place and push only")
    verified = compile_commands(plan["commands"], compact_scene(graph))
    if verified["nodes"] != plan["nodes"] or verified["edges"] != plan["edges"]:
        raise ValueError("Plan differs from the verified graph")
    return verified["nodes"]


def target(snapshot, key):
    for obj in snapshot["nodes"]:
        if obj["id"] == key and obj["type"] == "object":
            return obj
    raise ActionError(f"No simulator body for {key}")


def achieved(node, before, snapshot, region, contacted):
    key = node["target"]
    obj = target(snapshot, key)
    if obj["floor_contact"]:
        raise ActionError(f"{key} fell to the floor")
    if node["action"] == "grasp":
        rise = obj["centroid_world_m"][2] - before["centroid_world_m"][2]
        return rise >= 0.06 and not obj["table_contact"] and set(obj["gripper_pad_contacts"]) == {"left", "right"}
    if not obj["table_contact"] or obj["gripper_pad_contacts"]:
        return False
    if node["action"] == "push":
        delta = np.subtract(obj["centroid_world_m"], before["centroid_world_m"])
        if not contacted or np.linalg.norm(delta[:2]) < 0.04:
            return False
    box = obj["world_aabb_m"]
    if any(abs(box[side][i] - region.center_xy_m[i]) > region.half_size_xy_m[i]
           for i in (0, 1) for side in ("min", "max")):
        return False
    return "relation" not in node or relation_holds(snapshot, {
        "target": key, "relation": node["relation"], "reference": node["relative_to"]})


def run_node(predict, controller, viewer, plan, node, max_chunks, trace):
    data, arm = controller.data, controller.arm
    key, action = node["target"], node["action"]
    viewer.graph.focus_id = key
    viewer.set_phase(f"SmolVLA {node['id']}  {action}  {key}")
    state = viewer.graph.snapshot(data)
    obj = target(state, key)
    body = controller.model.body(obj["simulator_body"]).id
    controller.nodes[key]["world_aabb_m"] = obj["world_aabb_m"]
    region = None if action == "grasp" else destination_region(controller, node, state)
    task = instruction(plan, node, region.center_xy_m if region else None)
    if action == "place" and set(obj["gripper_pad_contacts"]) != {"left", "right"}:
        raise ActionError(f"Lost grip on {key} before placement")
    contacted = False

    def track(frame):
        nonlocal contacted
        contacted |= controller._tool_touching_body(body)
        viewer.on_step(frame)

    arm.on_step = track
    for i in range(max_chunks):
        # Reobserve twice per predicted second. No IK, teacher actions or graph
        # poses enter the network as joint targets.
        rgb, joints = observation(controller, viewer)
        chunk = predict(rgb, joints, task)
        trace.append({"id": node["id"], "time_s": float(data.time), "state": joints.tolist(),
                      "task": task.strip(), "prediction": chunk.tolist(), "applied": 0})
        for command in chunk[:5]:
            peak = np.max(np.abs(command[:6]))
            if peak > 0.20:
                raise ActionError(f"Predicted arm offset {peak:.3f} rad exceeds 0.20 rad per step")
            q = data.qpos[arm.qpos_ids] + command[:6]
            if np.any(q < arm.lower) or np.any(q > arm.upper):
                raise ActionError("Policy exceeded UR5e joint limits")
            data.ctrl[controller.gripper_id] = 255 * np.clip(command[6], 0, 1)
            arm._servo(q, PERIOD)
            trace[-1]["applied"] += 1
        if achieved(node, obj, viewer.graph.snapshot(data), region, contacted):
            arm.step_for(0.3)
            if achieved(node, obj, viewer.graph.snapshot(data), region, contacted):
                return {"id": node["id"], "task": task.strip(), "chunks": i + 1}
    raise ActionError(f"{node['id']} {action} did not meet its postconditions in {max_chunks} chunks")


def rollout(predict, args):
    plan = json.loads(args.plan.read_text())
    scene, data, graph = replay_graph(Path(plan["scene_graph"]))
    nodes = check_plan(plan, graph)
    out = Path(tempfile.mkdtemp(prefix="rollout_", dir=args.plan.parent))
    out.chmod(0o755)
    print(f"SmolVLA simulation: {out}", flush=True)
    controller = ActionPrimitives(scene.model, data, graph, scene.objects)
    report = {"checkpoint": str(args.checkpoint.resolve()), "seed": args.seed,
              "max_chunks": args.max_chunks, "verified": []}
    trace = []
    with ActionVisualizer(scene.model, data, scene, graph, out, scene_module,
                          native_viewer=args.visualize, focus_id=nodes[0]["target"]) as viewer:
        viewer.checkpoint("before_action")
        try:
            for node in nodes:
                result = run_node(predict, controller, viewer, plan, node, args.max_chunks, trace)
                report["verified"].append(result)
                viewer.checkpoint(f"after_{node['action']}")
            report["status"] = "succeeded"
        except (ValueError, ActionError) as exc:
            viewer.checkpoint("failed")
            report.update(status="failed", error=str(exc))
    (out / "policy_trace.json").write_text(json.dumps(trace, allow_nan=False) + "\n")
    (out / "action_result.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["status"] == "failed":
        raise SystemExit(f"SmolVLA stopped: {report['error']}")
    print("Verified all learned subgoals in MuJoCo.")
