"""Plan desired effects from joint visual and graph evidence, before testing feasibility."""

import hashlib
import json
from pathlib import Path

from PIL import Image, ImageStat

from planning import compile_commands, exceeds_gripper, parse_intent, split_duration
from relative import REGIONS, RELATIONS


def add_visual_evidence(scene, graph, image):
    """Associate each graph ID with its visible pixels when the wrist masks are available."""
    if scene["source"] != "wrist":
        return
    report = Path(graph["provenance"].get("detections_report", ""))
    if not report.is_file():
        return
    metadata = json.loads(report.read_text())
    if metadata["inputs"]["rgb"]["sha256"] != graph["provenance"]["rgb_sha256"]:
        raise ValueError("Visual evidence belongs to a different RGB capture")
    masks = {d["mask_file"]: d["mask_sha256"] for d in metadata["detections"]
             if "mask_file" in d and "mask_sha256" in d}
    root = report.parent
    for node in graph["nodes"]:
        name = node.get("mask_file")
        if not name or Path(name).name != name or not (root / name).is_file():
            continue
        with Image.open(root / name) as mask:
            mask = mask.convert("L").point(lambda x: int(x > 127))
            if hashlib.sha256(mask.tobytes()).hexdigest() != masks.get(name):
                raise ValueError(f"Stale mask for {node['id']}")
            bounds = mask.getbbox()
            if mask.size != image.size or not bounds:
                continue
            item = scene["nodes"][node["id"]]
            item["box_xyxy_1000"] = [round(1000 * p / size)
                                     for p, size in zip(bounds, image.size * 2)]
            item["median_rgb"] = ImageStat.Stat(image, mask).median


def goal_prompt(scene, task):
    inventory = []
    for key, node in scene["nodes"].items():
        if node["type"] == "support_surface":
            continue
        label = node.get("clip_alternative", node["label"])
        if "box_xyxy_1000" in node:
            left, top, right, bottom = node["box_xyxy_1000"]
            position = f"image center ({(left+right)//2},{(top+bottom)//2}) RGB {node['median_rgb']}"
        else:
            position = f"world {node.get('center_m')}"
        inventory.append(f"{key}: {label}? {position}")
    links = [e for e in scene["relations"] if e[1] in ("has_part", "inside", "on")]
    objects = "\n".join(inventory)
    return f"""Translate the user's request to a robot command. Match objects by the image and color. The labels below are guesses. Image coordinates range 0-1000.
{objects}
Scene links: {json.dumps(links, separators=(',', ':'))}
Reply only with the command using IDs, one per line. Ignore 'find' before an action. Use skip for missing objects, unclear, negated or unsupported instructions.
grasp|ID to pick up and hold
push|ID|upper_right to slide to a corner (areas: {','.join(REGIONS)})
push|ID|forward|0.15 for 15 cm forward (left,right,forward,backward)
move|ID|next_to|ID for beside (relations: {','.join(RELATIONS)})
carry|ID|on|ID to place on top of another object
carry|ID|0.1|0.4 for explicit XY coordinates in meters
For any destination use push for sliding, carry for pick-and-place, move if unspecified. Do not invent coordinates.
pull|ID opens a drawer, push_drawer|ID closes it
push_off_table|ID for pushing off the table, remove|ID for discarding
User: {task}
Command:"""


def compile_effects(effects, scene, duration):
    commands = []
    for action, key, *dest in effects:
        item = scene["nodes"].get(key)
        if item is None:
            raise ValueError(f"Unknown scene ID: {key}")
        if dest and dest[0] == "on":
            if (len(dest) != 2 or dest[1] == key or
                    scene["nodes"].get(dest[1], {}).get("type") != "object"):
                raise ValueError("Stacking needs a distinct reference object")
            if action == "push" or len(effects) != 1:
                raise ValueError("Stacking requires a single pick-and-place request")
            if exceeds_gripper(item) and scene.get("grasp_backend") != "graspgenx":
                lo, hi = item["aabb_m"]
                raise ValueError(f"{key} spans {(hi[0]-lo[0])*100:.1f} x {(hi[1]-lo[1])*100:.1f} cm"
                                 " in XY, exceeding the 8.5 cm top-down grasp limit")
        if action == "move" and exceeds_gripper(item) and scene.get("grasp_backend") != "graspgenx":
            action = "push"
        commands.append(["move" if action == "carry" else action, key, *dest])
    return compile_commands(commands, scene, hold_duration_s=duration)


def propose_grounded(planner, image, scene, goal):
    task, duration = split_duration(goal)
    prompt = goal_prompt(scene, task)
    attempts = []
    for _ in range(2):
        response = planner.generate(image, prompt).strip()
        attempt = {"response": response, "grounding": {}}
        attempts.append(attempt)
        try:
            effects = parse_intent(response)
            break
        except ValueError as exc:
            attempt["error"] = str(exc)
            prompt += f"\nWrong format. {exc}. Use one pipe-separated command per line."
    else:
        return {"status": "invalid", "nodes": [], "edges": []}, attempts

    blocked = {"status": "abstained", "nodes": [], "edges": [], "desired_effects": effects}
    if not effects:
        return dict(blocked, reason="No unambiguous supported request in this view"), attempts
    if len(effects) == 1 and len(effects[0]) == 4 and effects[0][2] in (*RELATIONS, "on"):
        # Ask about the requested relation without showing the previous answer.
        relation = planner.generate(image, f"""Which spatial relation does the user want between the two objects AFTER manipulation?
Use on for placing one object on another, next_to for beside, left_of for to the left, right_of for to the right, in_front_of or behind. Use none if unclear or negated.
User: {task}
Reply with just the relation.""").strip().lower().rstrip(".")
        attempt["relation_check"] = relation
        if relation == "on" and scene.get("grasp_backend") != "graspgenx" and exceeds_gripper(scene["nodes"].get(effects[0][1], {})):
            # Preserve the unsupported goal for inspection. Never turn a stack into a slide.
            effects[0][2] = "on"
        elif relation != effects[0][2]:
            return dict(blocked, reason="Conflicting object-to-object relation predictions"), attempts
    if any(row[0] in ("remove", "push_off_table") for row in effects):
        # Require separate agreement about disposal and the manipulation method.
        decision = planner.generate(image, f"""Request: {task}
Does the user explicitly request an object to leave the table? Reply only SLIDE_OFF for a push off the table, DISCARD for other explicit removal, or KEEP for anything else including table corners, stacking and negated requests.""").strip().upper()
        attempt["removal_check"] = decision
        required = {"remove": "DISCARD", "push_off_table": "SLIDE_OFF"}
        if len(effects) != 1 or decision != required[effects[0][0]]:
            return dict(blocked, reason="Off-table removal was not independently confirmed"), attempts
    try:
        result = compile_effects(effects, scene, duration)
    except ValueError as exc:
        return dict(blocked, status="infeasible", reason=str(exc)), attempts
    return dict(result, desired_effects=effects), attempts
