"""Language-directed sorting with calibrated, open-top simulator baskets."""

import graspgen
import copy
import json
import logging

import numpy as np

from PIL import Image

log = logging.getLogger(__name__)

BASKETS = ("red_basket", "yellow_basket", "green_basket")


def prompt_for(scene, goal):
    items = {key: obj.get("clip_alternative", obj["label"]) for key, obj in scene["nodes"].items()
             if obj["type"] == "object"}
    return f"""Select objects to sort from the wrist image and inventory. Output only one line per selected item in the format object_id|basket_id.
Movable objects (ID to likely name): {json.dumps(items)}
Available basket IDs: {', '.join(BASKETS)}. Basket, bucket and bin mean the same thing.
Select ALL matching objects for group requests. Classify animal figures by the animal they represent, as living. Household items are nonliving. Use the destination color requested by the user. For missing, negated, unclear or unrelated tasks reply skip.
Request: {goal}
Lines:"""


def fixture():
    from replay import LiveSceneGraph, scene_module
    from action_primitives.run import initialize
    import mujoco

    scene = scene_module.build_scene(sorting=True)
    data = initialize(scene)
    graph = LiveSceneGraph(scene.model, data, scene.objects).snapshot(data)
    graph["nodes"] = [n for n in graph["nodes"] if n["type"] in ("support_surface", "object")]
    labels = {"red_cube": "red cube", "tissue_box": "blue tissue box", "hb_000008": "green rabbit"}
    for node in graph["nodes"]:
        if node["type"] == "object":
            node["label"] = labels[node["id"]]
    with mujoco.Renderer(scene.model, width=640, height=480) as renderer:
        rgb, _ = scene_module.capture(renderer, data)
    return scene, data, graph, Image.fromarray(rgb)


def box_candidates(setup):
    from replay import LiveSceneGraph
    import mujoco
    sim, data, graph = setup
    m = sim.model
    result = {}
    for n in LiveSceneGraph(m, data, sim.objects, graph).snapshot(data)["nodes"]:
        if n["type"] != "object":
            continue
        body = m.body(n["simulator_body"]).id
        ids = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
        if len(ids) == 1 and m.geom_type[ids[0]] == mujoco.mjtGeom.mjGEOM_BOX:
            i = int(ids[0])
            result[n["id"]] = (m.geom(i).name, min(m.geom_size[i,:2])*2)
    return result


def compile_sort(answer, scene, boxes=None):
    from planning import exceeds_gripper

    steps, edges, targets, counts = [], [], set(), {}
    pairs = []
    if answer.strip().lower() == "skip":
        raise ValueError("No matching sorting request")
    for line in answer.strip().splitlines():
        fields = [v.strip() for v in line.split("|")]
        if len(fields) != 2 or fields[1] not in BASKETS:
            raise ValueError("Expected a visible object and a calibrated basket ID")
        key, basket = fields
        item = scene["nodes"].get(key, {})
        if item.get("type") != "object" or key in targets:
            raise ValueError(f"Unknown or repeated object {key}")
        geom = None
        if exceeds_gripper(item):
            geom, width = (boxes or {}).get(key, (None, float("inf")))
            log.info("%s rotated footprint exceeds opening, simulator short side %.2f cm", key, width*100)
            if not geom or width > .085:
                raise ValueError(f"{key} cannot fit the 8.5 cm top-down gripper opening")
        pairs.append((key, basket, geom))
        targets.add(key)
        counts[basket] = counts.get(basket, 0) + 1
        if counts[basket] > 2:
            raise ValueError(f"No more clear slots in {basket}")
    # Load long boxes first, then fill the remaining side slot.
    used = {}
    for key, basket, geom in sorted(pairs, key=lambda p: p[2] is None):
        slot = used.get(basket, 0)
        used[basket] = slot + 1
        for action, pre, post in [("grasp", ["empty", "reachable", "fits_gripper"], ["held"]),
                                  ("deposit", ["held", "slot_clear"], ["empty", "inside"])]:
            node = dict(id=f"a{len(steps)+1}", action=action, target=key,
                        preconditions=pre, postconditions=post)
            if geom:
                node["box_geom"] = geom
            if action == "deposit":
                node.update(relative_to=basket, relation="inside", slot=slot)
            if steps:
                edges.append(dict(source=steps[-1]["id"], target=node["id"], relation="before"))
            steps.append(node)
    if not steps:
        raise ValueError("No matching sorting request")
    return dict(status="proposed", nodes=steps, edges=edges)


def sequence(scene, data, graph, nodes, viewer=None, progress=None):
    from replay import ActionPrimitives, ActionError, LiveSceneGraph

    live = viewer.graph if viewer else LiveSceneGraph(scene.model, data, scene.objects, graph)
    c = ActionPrimitives(scene.model, data, graph, scene.objects)
    if viewer:
        c.arm.on_step = viewer.on_step
    rest = c.arm.tool_rotation.copy()
    initial = data.xpos.copy()
    moved = set()
    required = set()
    for node in nodes:
        key, action = node["target"], node["action"]
        if progress is not None:
            progress.append(key)
        live.focus_id = key
        if viewer:
            viewer.set_phase(f"{action} {key} {node.get('relative_to', '')}")
        observed = {n["id"]: n for n in live.snapshot(data)["nodes"]}
        if key not in observed:
            raise ActionError(f"No simulator body matched {key}")
        body = scene.model.body(observed[key]["simulator_body"]).id
        log.info("[%s t=%.2f] %s %s %s body=%s box=%s", "live" if viewer else "preview",
                 data.time, node["id"], action, key, observed[key]["simulator_body"], node.get("box_geom"))
        if action == "grasp":
            moved.add(body)
            result = graspgen.grasp(c, node, body, box_geom=node.get("box_geom"))
            log.info("Lift verified %s: %.3f m", key, result.evidence["measured_lift_m"])
            if c.held_body_id != body:
                raise ActionError("Grasped the wrong object")
        else:
            basket = node["relative_to"]
            x, y, z = observed[basket]["centroid_world_m"]
            count = sum(n.get("relative_to") == basket for n in nodes)
            long = any(n.get("box_geom") and n.get("relative_to") == basket for n in nodes)
            if count > 1 and long:
                x += .034 if node["slot"] else -.031
            elif count > 1:
                y += .046 if node["slot"] else -.046
            if node.get("box_geom"):
                y += .015
                c.arm.move_linear([observed[key]["centroid_world_m"][0], .34, z+.24])
                c.arm.move_linear([observed[basket]["centroid_world_m"][0], .24, z+.24])
                c.arm.tool_rotation = np.array([[0.,1.,0.], [1.,0.,0.], [0.,0.,-1.]])
            else:
                c.arm.move_linear([x, .22, z + .165])
            log.info("Deposit %s into %s slot=%d xy=(%.3f, %.3f)", key,basket,node["slot"],x,y)
            c.arm.move_linear([x, y, z + .16])
            c.arm.move_linear([x, y, z + (.11 if node.get("box_geom") else .10)])
            if c._pad_contacts(body) != {"left", "right"}:
                raise ActionError(f"Lost {key} before release")
            c._gripper(0, .7)
            c.held_node_id, c.held_body_id = None, None
            c.arm.move_linear([x, y, z + .16])
            c.arm.tool_rotation = rest.copy()
            c.arm.move_linear([x, .22, z + .165])
            required.add((key, basket))
            for _ in range(5):
                c.arm.step_for(.1)
                inside = {(e["source"], e["target"]) for e in live.snapshot(data)["edges"]
                          if e["relation"] == "inside"}
                if not required <= inside:
                    raise ActionError(f"Unsettled basket placement: {required - inside}")
        for other in c.object_body_ids - moved:
            drift = np.linalg.norm(data.xpos[other] - initial[other])
            if drift > .01:
                raise ActionError(f"{scene.model.body(other).name} displaced {drift:.3f} m during {action}")
        log.info("Verified %s %s, inside=%s", action, key, sorted(required))
        if viewer:
            viewer.checkpoint(f"{node['id']}_{action}")

    return sorted(required)


def preview_sort(scene, data, graph, nodes):
    """Retry failed transfers from the initial state, never during live motion."""
    from replay import ActionError

    for attempt in range(8):
        progress = []
        try:
            return sequence(scene, copy.copy(data), graph, nodes, progress=progress)
        except (ActionError, ValueError) as exc:
            pick = next((n for n in nodes if progress and n["target"] == progress[-1]
                         and "grasp_candidates" in n and "pinch_pose" in n), None)
            if pick is None or attempt == 7:
                raise
            index = pick.pop("index")
            pick.setdefault("failed_transfers", {})[str(index)] = str(exc)
            del pick["pinch_pose"], pick["score"]
            log.info("Retrying %s after candidate %d failed transfer: %s", progress[-1], index, exc)


def execute_sort(plan, output, setup, show):
    from replay import ActionVisualizer, scene_module

    scene, data, graph = setup
    output.mkdir()
    report = {"status": "failed"}
    try:
        preview_sort(scene, data, graph, plan["nodes"])
        log.info("Sorting preview verified")
        with ActionVisualizer(scene.model, data, scene, graph, output, scene_module,
                              show=show, record=True, focus_id=plan["nodes"][0]["target"]) as viewer:
            viewer.overview.lookat[:] = [-.10,.32,.28]
            viewer.overview.azimuth = 65
            viewer.overview.elevation = -42
            viewer.overview.distance = 1.85
            viewer.checkpoint("before_sort")
            report["inside"] = sequence(scene, data, graph, plan["nodes"], viewer)
            if show:
                viewer.hold_end()
            report["status"] = "succeeded"
            log.info("Recording: %s", viewer.video_path)
    except Exception as exc:
        log.exception("Sorting failed")
        report["error"] = str(exc)
        raise
    finally:
        (output / "action_result.json").write_text(json.dumps(report, indent=2) + "\n")
