"""Compact scene evidence and validate a single-arm action sequence."""

from __future__ import annotations

import copy
import json
import math
import re

from relative import DIRECTIONS, RELATIONS, midpoint, spatial_destination


# Predicates refer to the step's target and, when present, its destination.
CONTRACTS = {
    "grasp": (["empty", "reachable", "fits_gripper"], ["held"]),
    "hold": (["held"], ["held", "duration_elapsed"]),
    "stack": (["held", "support_clear"], ["empty", "on", "stable"]),
    "place": (["held", "destination_clear"], ["empty", "at_destination", "supported"]),
    "release_off_table": (["held", "drop_zone_clear"], ["empty", "off_table"]),
    "push_off_table": (["empty", "supported", "path_clear"], ["empty", "off_table"]),
    "push": (["empty", "supported", "path_clear"], ["empty", "at_destination", "supported"]),
    "pull": (["empty", "handle_verified", "closed"], ["empty", "open"]),
    "push_drawer": (["empty", "handle_verified", "open"], ["empty", "closed"]),
}
MAX_STEPS = 12


# Quantities come from the user's text. Qwen still chooses the action and object.
_DURATION = re.compile(
    r"(?<![\w.])(?:for\s+)?(?:(?:the\s+)?next\s+)?"
    r"(?P<amount>[+-]?(?:\d+(?:\.\d+)?|\.\d+)|one\b|a\b)\s*"
    r"(?P<unit>seconds?|secs?|s|minutes?|mins?)\b", re.I)


def split_duration(goal: str) -> tuple[str, float | None]:
    """Keep a single trailing time constraint separate from the semantic request."""
    matches = list(_DURATION.finditer(goal))
    if not matches:
        return goal, None
    match = matches[0]
    if len(matches) != 1 or goal[match.end():].strip(" \t\r\n.!?"):
        raise ValueError("Specify a single hold duration at the end of the request")
    amount = match["amount"].lower()
    seconds = 1.0 if amount in ("one", "a") else float(amount)
    if match["unit"].lower().startswith("m"):
        seconds *= 60
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Hold duration must be positive and finite")
    task = goal[:match.start()].rstrip(" ,")
    if not task:
        raise ValueError("Specify what to hold")
    return task + goal[match.end():], seconds


def exceeds_gripper(target):
    if "aabb_m" not in target:
        return False
    low, high = target["aabb_m"]
    return all(high[i] - low[i] > 0.085 for i in range(2))


def vector(values, size):
    if (not isinstance(values, list) or len(values) != size or
            not all(type(v) in (float, int) and math.isfinite(v) for v in values)):
        raise ValueError(f"Expected {size} finite coordinates")
    return [round(v, 4) for v in values]


def compact_scene(graph: dict) -> dict:
    """Keep symbolic and metric evidence, excluding embeddings, file paths and simulator IDs."""
    fused = graph.get("backend") == "OP3DSG"
    frame = "input capture world frame" if fused else "MuJoCo world, meters"
    if graph.get("coordinate_frame") != frame:
        raise ValueError("Expected a world-frame scene graph or OP3DSG manipulation_graph.json")
    nodes = {}
    relations = []
    for node in graph["nodes"]:
        key, kind = node["id"], node["type"]
        if not isinstance(key, str) or not re.fullmatch(r"[\w.-]+", key) or key in nodes:
            raise ValueError("Expected unique scene node IDs")
        if kind not in ("support_surface", "object", "part"):
            raise ValueError(f"Unsupported node type {kind}")
        if not isinstance(node["label"], str):
            raise ValueError(f"Invalid label for {key}")
        item = {"type": kind, "label": node["label"]}
        if fused:
            center = node.get("center_m")
            if node.get("obb_extent_m") is not None:
                item["local_extent_m"] = vector(node["obb_extent_m"], 3)
            for part in node.get("connected_parts", []):
                relations.append([key, "has_part", part])
            if node.get("affordance_hypotheses"):
                item["possible_actions"] = node["affordance_hypotheses"]
        else:
            center = node["centroid_world_m"]
            bounds = node["world_aabb_m"]
            low, high = (vector(bounds[k], 3) for k in ("min", "max"))
            if any(a > b for a, b in zip(low, high)):
                raise ValueError(f"Invalid bounds for {key}")
            item["aabb_m"] = [low, high]
            alternative = node.get("clip", {}).get("top_prompt")
            if isinstance(alternative, str) and alternative and alternative != node["label"]:
                item["clip_alternative"] = alternative
            if node.get("semantic_status"):
                item["semantic_status"] = node["semantic_status"]
        if center is not None:
            item["center_m"] = vector(center, 3)
        nodes[key] = item

    if fused:
        for edge in graph["relations"]:
            source, target = edge["pair"]
            relations.append([source, edge["label"], target])
    else:
        for edge in graph["edges"]:
            relations.append([edge["source"], edge["relation"], edge["target"]])
        for edge in graph.get("ternary_relations", []):
            first, second = edge["references"]
            relations.append([edge["subject"], edge["relation"], first, second])
    for source, _, *targets in relations:
        if source not in nodes or any(t not in nodes for t in targets):
            raise ValueError("Relation references a missing scene node")
    return {"source": "OP3DSG" if fused else "wrist", "nodes": nodes, "relations": relations}


def intent_prompt(goal):
    return f"""Translate instructions into robot commands. Use the same command format as these examples. Copy object descriptions from the user. Separate fields with |.
Hold the apple -> grasp|apple
Keep the smallest bottle in your hand -> grasp|smallest bottle
Put the key beside the lamp -> move|key|next_to|lamp
The glass belongs on the left of the jug -> move|glass|left_of|jug
I want the apple in the middle of the table -> move|apple|center
Slide the ball 20 cm forward -> push|ball|forward|0.20
Push the apple to world XY [0.2,0.5] -> push|apple|0.2|0.5
Pick up the apple and place at [0.15, 0.35] -> move|apple|0.15|0.35
Take the blue block off the table -> remove|blue block
Throw away the book -> remove|book
Open the drawer -> pull|drawer handle
Close the drawer -> push_drawer|drawer handle
Do not touch the object -> skip
Make the dog bark -> skip
Use left_of, right_of, in_front_of, behind or next_to for relative placement.
Use center, left, right, near or far for a table area. Convert cm to meters.
For multiple actions give one command per line. Use skip if no action, unsupported or unclear.
User: {goal}
Allowed actions: move, push, grasp, remove, pull, push_drawer, skip. Command only:"""


def edge_push_prompt(goal):
    return f"""Identify an explicit request to slide an object off a tabletop. Both a pushing motion AND leaving the table are required.
Translate to push_off_table|object description or skip. Ignore introductory requests to find the object.
Examples:
Find the apple and push it out of the table -> push_off_table|apple
Slide the ball off the desk -> push_off_table|ball
Throw away the book -> skip
Take the block off the table -> skip
Do not push the apple off the table -> skip
Push the apple forward -> skip
User: {goal}
Command only:"""


def motion_prompt(goal):
    return f"""Which motion does the request require?
SLIDE = push on surface, no lifting
CARRY = pick up and place
EITHER = no method specified
Request: {goal}
Reply SLIDE, CARRY or EITHER only."""


def check_prompt(goal, commands):
    return f"""Does this robot plan satisfy the user instruction? Answer only YES or NO.
move means pick up and place, push slides without lifting, grasp holds,
remove means intentionally discard off the table, pull opens, push_drawer closes.
Check the object descriptions, destination, quantities in meters and negation.
If the user did not request any action or the plan violates the user request answer NO.
User: {goal}
Plan: {commands}
Correct?"""


def removal_prompt(goal, target):
    return f"""Does this user want the {target} to be off the table, out of the table or thrown away? Answer YES only for a clear request for removal. Otherwise answer NO.
User: {goal}
Answer YES or NO only."""


def make_prompt(scene: dict, goal: str) -> str:
    context = json.dumps(scene, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    inventory = []
    objects = {k: n for k, n in scene["nodes"].items() if n["type"] == "object" and "aabb_m" in n}

    def volume(key):
        lo, hi = objects[key]["aabb_m"]
        return math.prod(b - a for a, b in zip(lo, hi))

    for key, node in scene["nodes"].items():
        if node["type"] == "support_surface":
            continue
        description = node["label"]
        if "clip_alternative" in node:
            description += " / " + node["clip_alternative"]
        if key in objects and len(objects) > 1:
            if all(volume(key) < volume(k) for k in objects if k != key):
                description += " (smallest object)"
            if all(volume(key) > volume(k) for k in objects if k != key):
                description += " (largest object)"
        inventory.append(f"{key} = {description}")
    names = "\n".join(inventory)
    return f"""Identify the user's objects in the wrist image and scene graph. Use appearance, labels and relations.
Scene (+X right, +Y forward, +Z up): {context}
User request: {goal}
Available IDs with alternative labels:
{names}
Select one ID for the description below. Return ONLY the ID.
If a requested object is missing or ambiguous, return NONE. Never substitute another object.
Description: """


def check_destination(target: dict, action: str, xy: list, table: dict | None,
                      previous_xy: list | None) -> None:
    vector(xy, 2)
    if table is not None:
        lower, upper = table["aabb_m"]
        if any(not lower[i] <= xy[i] <= upper[i] for i in range(2)):
            raise ValueError("Destination is outside the table")
    if action == "push":
        center = previous_xy or target["center_m"]
        if previous_xy is None and "aabb_m" in target:
            lower, upper = target["aabb_m"]
            center = [(lo + hi) / 2 for lo, hi in zip(lower, upper)]
        travel = [round(abs(xy[i] - center[i]), 8) for i in range(2)]
        if max(travel) < 0.08 or min(travel) > 0.03:
            raise ValueError("Push must move >= 0.08 m along one axis and <= 0.03 m across it")


def action_graph(answer: str, scene: dict, *, allow_removal: bool = False) -> dict:
    """Build a directed chain only from well-formed, grounded model steps."""
    text = answer.strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()
    # Qwen sometimes ends an otherwise complete JSON object with a full stop.
    plan = json.loads(text.removesuffix("."))
    if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list):
        raise ValueError("Expected a JSON object with a steps list")
    extra = set(plan) - {"steps", "reason"}
    if extra:
        raise ValueError(f"Unexpected plan fields: {sorted(extra)}")
    if "reason" in plan and not isinstance(plan["reason"], str):
        raise ValueError("Plan reason must be text")
    steps = plan["steps"]
    if not steps:
        reason = plan.get("reason", "")
        if not reason.strip():
            raise ValueError("An empty plan requires a reason")
        return {"status": "abstained", "reason": reason, "nodes": [], "edges": []}
    if len(steps) > MAX_STEPS:
        raise ValueError(f"Plan exceeds the limit of {MAX_STEPS} steps")
    objects = scene["nodes"]
    parents = {}
    for source, predicate, target, *_ in scene["relations"]:
        if predicate == "has_part":
            parents.setdefault(target, set()).add(source)
    held = None
    drawer_states = {}
    destinations = {}
    nodes, edges = [], []
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError("Every step must be a JSON object")
        action, key = step.get("action"), step.get("target")
        if not isinstance(action, str) or action not in CONTRACTS:
            raise ValueError(f"Unknown action at step {index + 1}")
        if not isinstance(key, str) or key not in objects or "center_m" not in objects[key]:
            raise ValueError(f"Missing or unlocalized target at step {index + 1}")
        fields = {"action", "target"}
        if action == "stack":
            fields.add("support")
        if action == "hold":
            fields.add("duration_s")
        if action in ("place", "push"):
            fields.add("xy")
        if set(step) - {"pre", "post"} != fields:
            raise ValueError(f"{action} requires exactly {sorted(fields)}")
        pre, post = CONTRACTS[action]
        if step.get("pre", pre) != pre or step.get("post", post) != post:
            raise ValueError(f"{action} requires pre={pre} and post={post}")
        target = objects[key]
        if action not in ("hold", "place", "stack", "release_off_table") and held is not None:
            raise ValueError("A push is a single action with an empty gripper. Omit grasp before push."
                             if action == "push" else f"Place {held} before another action")
        if action in ("pull", "push_drawer"):
            links = parents.get(key, set())
            if target["type"] != "part" or len(links) != 1:
                raise ValueError("Drawer actions require a handle part with one parent")
            parent = next(iter(links))
            if objects[parent]["type"] != "object":
                raise ValueError("Handle parent must be an object")
            if drawer_states.get(parent) == post[-1]:
                raise ValueError(f"Drawer already {post[-1]}")
            drawer_states[parent] = post[-1]
        elif target["type"] != "object":
            raise ValueError("Tabletop actions require an object")
        elif action == "hold":
            if held != key:
                raise ValueError("Hold requires grasping the same object first")
            duration = step["duration_s"]
            if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
                raise ValueError("Hold duration must be positive and finite")
        elif action == "stack":
            ref = step["support"]
            if (held != key or len(steps) != 2 or scene["source"] != "wrist" or
                    not isinstance(ref, str) or ref == key or
                    objects.get(ref, {}).get("type") != "object" or
                    "aabb_m" not in objects[ref] or "aabb_m" not in target):
                raise ValueError("Stack requires a held object and a distinct localized wrist support")
            held = None
        elif action == "push_off_table":
            if not allow_removal or len(steps) != 1 or scene["source"] != "wrist" or "table" not in objects:
                raise ValueError("An edge push requires a dedicated wrist-scene removal plan")
        elif action == "release_off_table":
            if not allow_removal or held != key or index != len(steps) - 1:
                raise ValueError("Off-table release requires a removal goal and the held object")
            held = None
        elif action == "grasp":
            if exceeds_gripper(target) and scene.get("grasp_backend") != "graspgenx":
                raise ValueError("Both observed XY spans exceed the top-down gripper opening")
            held = key
        else:
            if action == "place" and held != key:
                raise ValueError("Place requires grasping the same object first")
            if not isinstance(step["xy"], list):
                raise ValueError("Expected an XY coordinate pair")
            xy = [float(v) if isinstance(v, str) else v for v in step["xy"]]
            check_destination(target, action, xy, objects.get("table"), destinations.get(key))
            held = None
            destinations[key] = xy
        node = {"id": f"a{index + 1}", "action": action, "target": key,
                "preconditions": pre, "postconditions": post}
        if action == "stack":
            node.update(relation="on", relative_to=step["support"])
        if "xy" in step:
            node["target_xy_m"] = xy
        if action == "hold":
            node["duration_s"] = step["duration_s"]
        if nodes:
            edges.append({"source": nodes[-1]["id"], "target": node["id"], "relation": "before"})
        nodes.append(node)
    return {"status": "proposed", "nodes": nodes, "edges": edges}


def parse_intent(answer: str) -> list[list[str]]:
    """Parse only the model's output. No user wording selects a control path."""
    if answer.strip().casefold() == "skip":
        return []
    lines = [[field.strip() for field in line.split("|")]
             for line in answer.splitlines() if line.strip()]
    if not lines or len(lines) > MAX_STEPS:
        raise ValueError("Expected a short list of commands")
    for fields in lines:
        if len(fields) < 2 or not all(fields):
            raise ValueError("Expected action|object and optional destination fields")
        action = fields[0]
        if action in ("move", "push") and len(fields) == 4 and fields[2] == "near":
            fields[2] = "next_to"
        if (action == "pull" and fields[2:] == ["open"]) or (action == "push_drawer" and fields[2:] == ["close"]):
            fields.pop()
        if action in ("grasp", "remove", "push_off_table", "pull", "push_drawer"):
            if len(fields) != 2:
                if action == "grasp":
                    raise ValueError("A grasp takes only one object. For pick-and-place use a single "
                                     "move command with the destination.")
                raise ValueError(f"{action} takes only one object")
        elif action not in ("move", "push", "carry") or len(fields) not in (3, 4):
            raise ValueError("Expected move or push followed by object and destination")
    return lines


def compile_commands(lines: list[list[str]], scene: dict, *, hold_duration_s=None) -> dict:
    """Compile grounded commands into checked primitive nodes."""
    if not lines:
        raise ValueError("Expected at least one command")
    predicted = copy.deepcopy(scene)
    steps, annotations = [], {}
    for words in lines:
        if len(words) < 2:
            raise ValueError("Each command needs an action and an object ID")
        action, key, *dest = words
        item = predicted["nodes"].get(key)
        if item is None or "center_m" not in item:
            raise ValueError(f"Unknown or unlocalized scene ID: {key}")
        if action in ("grasp", "pull", "push_drawer") and not dest:
            steps.append({"action": action, "target": key})
            continue
        if item["type"] != "object":
            raise ValueError("Choose a movable object ID")
        if action in ("move", "remove"):
            if not steps or steps[-1] != {"action": "grasp", "target": key}:
                steps.append({"action": "grasp", "target": key})
        if action in ("remove", "push_off_table") and not dest:
            if scene["source"] != "wrist" or "table" not in scene["nodes"]:
                raise ValueError("Removal requires a wrist graph with a table")
            annotations[len(steps)] = {"relation": "off_table", "relative_to": "table"}
            primitive = "push_off_table" if action == "push_off_table" else "release_off_table"
            steps.append({"action": primitive, "target": key})
            continue
        if action not in ("move", "push") or not dest:
            raise ValueError("Expected move or push followed by ID and destination")
        if action == "move" and len(dest) == 2 and dest[0] == "on":
            steps.append({"action": "stack", "target": key, "support": dest[1]})
            continue
        meta = {}
        if len(dest) == 2 and dest[0] not in RELATIONS and dest[0] not in DIRECTIONS:
            xy = vector([float(v) for v in dest], 2)
        else:
            if dest[0] in DIRECTIONS and len(dest) == 2:
                dest[1] = float(dest[1])
            xy, half = spatial_destination(predicted, key, dest, action == "push")
            meta["region_half_size_m"] = half
            if dest[0] in RELATIONS:
                meta.update(relation=dest[0], relative_to=dest[1])
            elif len(dest) == 1:
                meta["region"] = dest[0]
            else:
                meta.update(direction=dest[0], distance_m=dest[1])
        annotations[len(steps)] = meta
        steps.append({"action": "place" if action == "move" else "push", "target": key, "xy": xy})
        # Later destinations use the predicted layout, never mutate the original observation.
        if "aabb_m" in item:
            center = midpoint(item["aabb_m"])
            for bound in item["aabb_m"]:
                for i in range(2):
                    bound[i] += xy[i] - center[i]
        item["center_m"][:2] = xy

    if hold_duration_s is not None:
        if len(steps) != 1 or steps[0]["action"] != "grasp":
            raise ValueError("A timed request requires a single grasp and hold")
        steps.append({"action": "hold", "target": steps[0]["target"], "duration_s": hold_duration_s})
    result = action_graph(json.dumps({"steps": steps}), scene, allow_removal=True)
    for index, fields in annotations.items():
        node = result["nodes"][index]
        node.update(fields)
        if "relation" in fields and fields["relation"] != "off_table":
            node["postconditions"] = [*node["postconditions"], fields["relation"]]
    result["commands"] = lines
    last = result["nodes"][-1]
    if "relative_to" in last:
        result["relative_goal"] = {"target": last["target"], "reference": last["relative_to"],
                                   "relation": last["relation"]}
    return result
