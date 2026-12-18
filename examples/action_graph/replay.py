"""Execute a validated proposal in one continuous MuJoCo replay."""

from __future__ import annotations

import graspgen
import copy
import json
import math
from pathlib import Path
import sys

from relative import relation_holds, spatial_destination
from demos import Demonstration, instruction

EXAMPLES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLES))
sys.path.insert(0, str(EXAMPLES / "action_primitives"))
from action_primitives.run import (ActionError, ActionPrimitives, checked_region,
                                   replay_graph, scene_module)
from primitives import ActionResult
from live_graph import LiveSceneGraph
from visualizer import ActionVisualizer


def destination_region(controller, node, state):
    key = node["target"]
    xy = node["target_xy_m"]
    half = node.get("region_half_size_m")
    if "region" in node:
        # A wrist mask may underestimate the footprint of an obstacle. A table
        # area permits choosing a nearby clear point, unlike an exact XY goal.
        current = {"source": "wrist", "nodes": {
            n["id"]: {"type": n["type"], "aabb_m": [n["world_aabb_m"]["min"], n["world_aabb_m"]["max"]]}
            for n in state["nodes"] if "world_aabb_m" in n}}
        xy, half = spatial_destination(current, key, [node["region"]], node["action"] == "push")
        if xy != node["target_xy_m"]:
            print(f"Using clear point {xy} in {node['region']} based on simulator bounds", flush=True)
    return checked_region(controller, key, xy, half, state)


def stack(controller, live, node):
    """Use the replay's collision bounds and confirm support after retreat."""
    key, ref = node["target"], node["relative_to"]
    data, arm = controller.data, controller.arm
    objects = {o["id"]: o for o in live.snapshot(data)["nodes"] if o["type"] == "object"}
    obj, base = objects[key], objects[ref]
    if (controller.held_node_id != key or controller.held_body_id !=
            controller.model.body(obj["simulator_body"]).id or not base["table_contact"]):
        raise ActionError("Stack requires the requested grasp and a table-supported reference")
    box = obj["world_aabb_m"]
    x, y = base["centroid_world_m"][:2]
    top = base["world_aabb_m"]["max"][2]
    height = box["max"][2] - box["min"][2]
    release = top + height / 2 + 0.005
    clearance = max(arm.pose()[0][2], top + height + 0.04)
    arm.move_linear([*arm.pose()[0][:2], clearance])
    arm.move_linear([x, y, clearance])
    arm.move_linear([x, y, release])
    if controller._pad_contacts(controller.held_body_id) != {"left", "right"}:
        raise ActionError("Lost grip before stack release")
    controller._gripper(0, 0.8)
    controller.held_node_id, controller.held_body_id = None, None
    arm.move_linear([x, y, clearance])
    request = {"target": key, "relation": "on", "reference": ref}
    previous = None
    for _ in range(10):
        arm.step_for(0.1)
        snapshot = live.snapshot(data)
        if not relation_holds(snapshot, request):
            raise ActionError(f"{key} did not remain supported by {ref}")
        positions = {o["id"]: o["centroid_world_m"] for o in snapshot["nodes"] if o["type"] == "object"}
        if any(math.dist(pos, objects[k]["centroid_world_m"]) > 0.01
               for k, pos in positions.items() if k != key):
            raise ActionError("Stack disturbed the support or another object")
        previous = previous or positions[key]
        if math.dist(previous, positions[key]) > 0.003:
            raise ActionError("Object slid after release")
    return ActionResult("stack", key, True, float(data.time), {
        "simulator_contact_body": obj["simulator_body"], "support": ref,
        "support_body": base["simulator_body"], "stable_duration_s": 1.0,
        "final_center_m": positions[key]})


def execute(plan, output_dir, *, show=True, collect=False):
    """Stop at the first mismatch. Never restart physics between actions."""
    nodes = plan["nodes"]
    if plan["status"] != "proposed" or not nodes or plan["scene"]["source"] != "wrist":
        raise ValueError("Simulation requires a validated frame-0 wrist proposal")
    if collect and any(n["action"] not in ("grasp", "place", "push") for n in nodes):
        raise ValueError("Demonstrations support grasp, place and push only")
    if any(n["action"] not in ("grasp", "hold", "place", "stack", "push", "push_off_table", "release_off_table")
           for n in nodes):
        raise ValueError("A drawer proposal requires a verified handle mapping to the simulation")

    scene, data, graph = replay_graph(Path(plan["scene_graph"]))
    if graph["provenance"]["rgb_sha256"] != plan["image"]["rgb_sha256"]:
        raise ValueError("The scene changed since planning")
    controller = ActionPrimitives(scene.model, data, graph, scene.objects)
    azimuth = 150.0
    edge = None
    if nodes[-1]["action"] == "stack":
        trial_data = copy.copy(data)
        trial = ActionPrimitives(scene.model, trial_data, graph, scene.objects)
        live = LiveSceneGraph(scene.model, trial_data, scene.objects, graph)
        ids = {n["id"] for n in live.snapshot(trial_data)["nodes"] if n["type"] == "object"}
        key, ref = nodes[-1]["target"], nodes[-1]["relative_to"]
        if not {key, ref} <= ids:
            raise ActionError("Cannot map both stack objects to simulator bodies")
        target = next(n for n in live.snapshot(trial_data)["nodes"] if n["id"] == key)
        graspgen.grasp(trial, nodes[0], scene.model.body(target["simulator_body"]).id)
        stack(trial, live, nodes[-1])
        print(f"Verified stack in preview: {key} on {ref}", flush=True)
    if nodes[0]["action"] == "push_off_table":
        key = nodes[0]["target"]
        initial = LiveSceneGraph(scene.model, data, scene.objects, graph).snapshot(data)
        obj = next((n for n in initial["nodes"] if n["id"] == key and n["type"] == "object"), None)
        if obj is None:
            raise ActionError(f"No unambiguous simulator body for {key}")
        edge = controller.plan_edge_push(key, obj["simulator_body"])
        azimuth = {(0, -1): 45, (0, 1): 135, (1, -1): 75, (1, 1): -75}[edge]
        print(f"Verified push path for {key} toward world {'+' if edge[1] > 0 else '-'}{'XY'[edge[0]]}",
              flush=True)
    if nodes[-1]["action"] == "release_off_table":
        lo, hi = controller._node_bounds(nodes[-1]["target"])
        azimuth = 60.0 if lo[0] + hi[0] < 0 else 120.0
        print("Removal uses a controlled drop beyond the near edge.", flush=True)
    results = []
    error = None
    with ActionVisualizer(scene.model, data, scene, graph, output_dir, scene_module,
                          show=show, record=True, overview_azimuth=azimuth,
                          focus_id=nodes[0]["target"]) as viewer:
        if plan.get("attempts"):
            viewer.graph.requested_names = {key: name for name, key in
                                            plan["attempts"][-1]["grounding"].items()}
        if edge is not None:
            viewer.overview.lookat[:] = [0, 0.42, 0.27]
            viewer.overview.lookat[edge[0]] += 0.22 * edge[1]
            viewer.overview.distance = 1.96
            viewer.overview.elevation = -27
        demo = Demonstration(controller, viewer) if collect else None

        def on_step(data):
            viewer.on_step(data)
            if demo:
                demo.sample(data)

        controller.arm.on_step = on_step
        viewer.checkpoint("before_action")
        try:
            for i, node in enumerate(nodes):
                action, key = node["action"], node["target"]
                viewer.graph.focus_id = key
                viewer.set_phase(f"{node['id']}  {action}  {key}", duration_s=node.get("duration_s"))
                state = viewer.graph.snapshot(data)
                observed = {n["id"]: n for n in state["nodes"]}
                if key not in observed or node.get("relative_to", key) not in observed:
                    raise ActionError("Cannot associate the target or reference with a simulator body")
                # Check the landing area before lifting, then again before placement.
                destination = nodes[i + 1] if action == "grasp" and i + 1 < len(nodes) else node
                if destination["action"] in ("place", "push"):
                    region = destination_region(controller, destination, state)
                if demo:
                    xy = region.center_xy_m if action in ("place", "push") else None
                    demo.begin(node, instruction(plan, node, xy))
                if action == "grasp":
                    outcome = graspgen.grasp(controller, node, scene.model.body(observed[key]["simulator_body"]).id)
                elif action == "hold":
                    print(f"Holding {key} for {node['duration_s']:g} simulation seconds", flush=True)
                    outcome = controller.hold(key, node["duration_s"])
                elif action == "stack":
                    outcome = stack(controller, viewer.graph, node)
                elif action == "place":
                    # Lift above intervening objects before crossing a crowded table.
                    start = controller.arm.pose()[0]
                    end = region.center_xy_m
                    clearance = start[2]
                    for other in observed.values():
                        if other["type"] != "object" or other["id"] == key:
                            continue
                        box = other["world_aabb_m"]
                        if all(box["min"][j] - 0.06 < max(start[j], end[j]) and
                               box["max"][j] + 0.06 > min(start[j], end[j]) for j in range(2)):
                            clearance = max(clearance, box["max"][2] + 0.10)
                    if clearance > start[2] + 0.01:
                        controller.arm.move_linear([*start[:2], clearance])
                        controller.arm.move_linear([*end, clearance])
                    outcome = controller.place(key, region)
                elif action == "push":
                    outcome = controller.push(key, region)
                elif action == "push_off_table":
                    outcome = controller.push_off_table(key, observed[key]["simulator_body"], *edge)
                else:
                    outcome = controller.release_off_table(key)
                if demo:
                    demo.finish()
                results.append(outcome.as_dict())
                viewer.checkpoint(f"after_{action}")
                after = viewer.graph.snapshot(data)
                obj = next(n for n in after["nodes"] if n["id"] == key)
                if outcome.evidence.get("simulator_contact_body", obj["simulator_body"]) != obj["simulator_body"]:
                    raise ActionError("Contacted body does not match the grounded object")
                if action == "hold" and (obj["table_contact"] or obj["floor_contact"] or
                                         set(obj["gripper_pad_contacts"]) != {"left", "right"}):
                    raise ActionError("Final snapshot did not confirm the object was held clear of the table and floor")
                if "relation" in node:
                    request = {"target": key, "relation": node["relation"],
                               "reference": node["relative_to"]}
                    if not relation_holds(after, request):
                        raise ActionError(f"Final snapshot did not confirm {request}")
                if action in ("place", "push"):
                    # Reuse the stable ID but refresh its bound for a subsequent interaction.
                    controller.nodes[key]["world_aabb_m"] = obj["world_aabb_m"]
                    controller.nodes[key]["geometry_source"] = "simulator_replay"
                print(f"Verified in MuJoCo: {action}({key})", flush=True)
        except (ActionError, ValueError) as exc:
            error = str(exc)
            viewer.checkpoint("failed")
        if show:
            viewer.hold_end()
    report = {"status": "failed" if error else "succeeded", "results": results,
              "error": error, "visualization": viewer.summary()}
    (output_dir / "action_result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Recording: {viewer.video_path}", flush=True)
    if error:
        raise ActionError(error)
    if demo:
        demo.save(output_dir / "demo.npz")
    return report
