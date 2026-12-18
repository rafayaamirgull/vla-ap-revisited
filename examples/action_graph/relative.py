"""Resolve model-selected spatial goals from world-frame observations."""

import math


RELATIONS = {"left_of": (0, -1), "right_of": (0, 1), "in_front_of": (1, 1),
             "behind": (1, -1), "next_to": None}
DIRECTIONS = {"left": (-1, 0), "right": (1, 0), "forward": (0, 1), "backward": (0, -1)}
CORNERS = {"upper_left": (0.125, 0.875), "upper_right": (0.875, 0.875),
           "lower_left": (0.125, 0.125), "lower_right": (0.875, 0.125)}
REGIONS = {"center": (0.5, 0.5), "left": (0.25, 0.5), "right": (0.75, 0.5),
           "near": (0.5, 0.25), "far": (0.5, 0.75), **CORNERS}


def midpoint(box):
    return [(lo + hi) / 2 for lo, hi in zip(*box)]


def spatial_destination(scene, target, destination, push):
    """Sample clear placements, using one-axis candidates for pushes."""
    nodes = scene["nodes"]
    if scene["source"] != "wrist" or "table" not in nodes:
        raise ValueError("Spatial destinations require a calibrated wrist graph")
    low, high = nodes[target]["aabb_m"]
    start = midpoint([low, high])[:2]
    half = [round((high[i] - low[i]) / 2 + (0.035 if push else 0.01), 5) for i in range(2)]
    table_min, table_max = nodes["table"]["aabb_m"]
    obstacles = [n["aabb_m"] for key, n in nodes.items()
                 if key != target and n["type"] == "object"]

    def clear(xy):
        if any(xy[i] - half[i] < table_min[i] or xy[i] + half[i] > table_max[i]
               for i in range(2)):
            return False
        # A broad table area leaves room for the open fingers during descent.
        extent = [max(h + 0.015, 0.085) for h in half] if len(destination) == 1 and not push else [
            h + 0.015 for h in half]
        return all(any(xy[i] + extent[i] <= lo[i] or
                       xy[i] - extent[i] >= hi[i] for i in range(2))
                   for lo, hi in obstacles)

    candidates = []

    def add(xy, cost):
        if push:
            travel = [abs(a - b) for a, b in zip(xy, start)]
            if max(travel) < 0.08 - 1e-8 or min(travel) > 0.001:
                return
        if clear(xy):
            candidates.append((cost, xy))

    kind = destination[0]
    if len(destination) == 1 and kind in REGIONS:
        center = [table_min[i] + v * (table_max[i] - table_min[i])
                  for i, v in enumerate(REGIONS[kind])]
        for dx in range(-7, 8):
            for dy in range(-7, 8):
                xy = [center[0] + dx * 0.01, center[1] + dy * 0.01]
                if push and kind in CORNERS:
                    # Preserve both corner constraints. Only snap an axis already in range.
                    for axis in (0, 1):
                        if abs(start[axis] - center[axis]) <= 0.07:
                            xy[axis] = start[axis]
                elif push and kind != "center":
                    axis = 1 if kind in ("left", "right") else 0
                    xy[axis] = start[axis]
                add(xy, math.dist(xy, center))
    elif len(destination) == 2 and kind in DIRECTIONS:
        distance = destination[1]
        if type(distance) not in (int, float) or not math.isfinite(distance) or distance <= 0:
            raise ValueError("Direction requires a positive distance in meters")
        add([v + d * distance for v, d in zip(start, DIRECTIONS[kind])], 0)
    elif len(destination) == 2 and kind in RELATIONS:
        reference = destination[1]
        if (not isinstance(reference, str) or reference == target or
                nodes.get(reference, {}).get("type") != "object"):
            raise ValueError("Select a distinct reference object by ID")
        lower, upper = nodes[reference]["aabb_m"]
        center = midpoint([lower, upper])[:2]
        sides = [(0, -1), (0, 1)] if kind == "next_to" else [RELATIONS[kind]]
        if push and kind == "next_to":
            sides += [(1, -1), (1, 1)]
        for axis, sign in sides:
            other = 1 - axis
            edge = lower[axis] if sign < 0 else upper[axis]
            for offset in (0, -0.04, 0.04):
                for gap in (0.05, 0.025):
                    xy = center.copy()
                    xy[axis] = edge + sign * (half[axis] + gap)
                    xy[other] = start[other] if push else center[other] + offset
                    if kind == "next_to" and not adjacent(xy, low, high, lower, upper):
                        continue
                    add(xy, math.hypot(*xy))
            if kind in ("left_of", "right_of") and not push:
                for gap in (0.05, 0.10, 0.15):
                    xy = [center[0] + sign * 0.07, lower[1] - half[1] - gap]
                    add(xy, math.hypot(*xy) + 0.14)
    else:
        raise ValueError("Expected a table area, direction and distance, or relation and reference ID")
    if not candidates:
        if push and kind in CORNERS:
            blockers = [key for key, n in nodes.items() if n["type"] == "object" and key != target
                        and all(n["aabb_m"][0][i] - half[i] <= center[i] <= n["aabb_m"][1][i] + half[i]
                                for i in (0, 1))]
            reason = f"No clear single-axis push to {kind} for {target}"
            if all(abs(a - b) > 0.07 for a, b in zip(start, center)):
                reason += ". Reaching this corner requires motion along both X and Y"
            if blockers:
                reason += f". Corner center overlaps {', '.join(blockers)}"
            raise ValueError(reason)
        raise ValueError(f"No clear {kind} destination for {target}")
    return [round(v, 5) for v in min(candidates)[1]], half


def adjacent(xy, low, high, lower, upper):
    gaps = [max(lower[i] - xy[i], xy[i] - upper[i]) - (high[i] - low[i]) / 2
            for i in range(2)]
    return math.hypot(*(max(0, gap) for gap in gaps)) <= 0.08


def relation_holds(snapshot, request):
    """Evaluate the requested relation using final MuJoCo body bounds."""
    nodes = {n["id"]: n for n in snapshot["nodes"]}
    target = nodes.get(request["target"])
    reference = nodes.get(request["reference"])
    if request["relation"] == "on":
        return bool(target and reference and reference["table_contact"] and
                    not target["table_contact"] and not target["floor_contact"] and
                    not target["gripper_pad_contacts"] and
                    any(e["source"] == target["id"] and e["target"] == reference["id"]
                        and e["relation"] == "on" for e in snapshot["edges"]))
    if request["relation"] == "off_table":
        if (not target or not reference or not target["floor_contact"] or
                target["table_contact"] or target["gripper_pad_contacts"]):
            return False
        box, table = target["world_aabb_m"], reference["world_aabb_m"]
        return any(box["max"][i] < table["min"][i] or box["min"][i] > table["max"][i]
                   for i in range(2))
    if not target or not reference or not target["table_contact"]:
        return False
    a, b = target["centroid_world_m"], reference["centroid_world_m"]
    if request["relation"] != "next_to":
        axis, sign = RELATIONS[request["relation"]]
        return sign * (a[axis] - b[axis]) > 0.04
    first, second = target["world_aabb_m"], reference["world_aabb_m"]
    gaps = [max(first["min"][i] - second["max"][i],
                second["min"][i] - first["max"][i]) for i in range(2)]
    return (abs(a[2] - b[2]) <= 0.15 and max(gaps) >= 0 and
            math.hypot(*(max(0, gap) for gap in gaps)) <= 0.08)
