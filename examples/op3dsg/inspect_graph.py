"""Make upstream OP3DSG output inspectable by a tabletop manipulation planner."""

from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path


def _mapping(value: object, name: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _list(value: object, name: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON array")
    return value


def _text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _metric_vector(value: object, name: str) -> list[float] | None:
    if value is None:
        return None
    vector = _list(value, name)
    if len(vector) != 3 or any(
        type(item) not in (int, float) or not math.isfinite(item) for item in vector
    ):
        raise ValueError(f"{name} must contain three finite numbers")
    return [float(item) for item in vector]


def _nodes(graph: dict) -> dict[str, dict]:
    nodes = {}
    for kind, prefix in (("object", "obj_"), ("part", "part_")):
        for node_id, value in _mapping(graph.get(kind), kind).items():
            suffix = node_id.removeprefix(prefix)
            if not node_id.startswith(prefix) or not suffix.isascii() or not suffix.isdecimal():
                raise ValueError(f"Invalid OP3DSG {kind} ID: {node_id!r}")
            node = _mapping(value, node_id)
            extent = _metric_vector(node.get("extent"), f"{node_id}.extent")
            if extent is not None and any(size < 0 for size in extent):
                raise ValueError(f"{node_id}.extent cannot be negative")
            nodes[node_id] = {
                "id": node_id,
                "type": kind,
                "label": _text(node.get("label"), f"{node_id}.label"),
                "center_m": _metric_vector(node.get("center"), f"{node_id}.center"),
                "obb_extent_m": extent,
                "connected_parts": [
                    _text(part, f"{node_id}.connected_parts entry")
                    for part in _list(node.get("connected_parts", []), f"{node_id}.connected_parts")
                ],
                "affordance_hypotheses": [
                    _text(label, f"{node_id}.affordance entry")
                    for label in _list(node.get("affordance", []), f"{node_id}.affordance")
                ],
            }
    return nodes


def _relations(graph: dict, key: str, evidence: str) -> list[dict]:
    raw = graph.get(key, [])
    if key == "spatial_relation" and isinstance(raw, dict):
        # Stage 1 encodes subject index -> [[object index, predicate], ...].
        entries = []
        for subject, edges in raw.items():
            for edge in _list(edges, f"spatial_relation[{subject}]"):
                if not isinstance(edge, list) or len(edge) != 2:
                    raise ValueError(f"Bad prior spatial relation: {edge!r}")
                target, label = edge
                entries.append({"pair": [f"obj_{subject}", f"obj_{target}"], "label": label})
    else:
        entries = _list(raw, key)

    relations = []
    for value in entries:
        edge = _mapping(value, key)
        pair = _list(edge.get("pair"), f"{key}.pair")
        if len(pair) != 2 or not all(isinstance(node_id, str) for node_id in pair):
            raise ValueError(f"{key}.pair must contain two node IDs")
        relation = {
            # In the unified output, the upstream membership pair puts the
            # object first even when the predicate reads "part of".
            "pair": pair,
            "label": _text(edge.get("label"), f"{key}.label"),
            "kind": key.removesuffix("_relation"),
            "evidence": evidence,
        }
        if "reason" in edge:
            relation["reason"] = _text(edge["reason"], f"{key}.reason")
        if "score" in edge:
            score = edge["score"]
            if type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError(f"{key}.score must be finite")
            relation["score"] = score
        relations.append(relation)
    return relations


def _check_same_fusion(prior: dict[str, dict], unified: dict[str, dict]) -> None:
    if prior.keys() != unified.keys():
        raise ValueError("Prior and unified graphs have different node IDs. Use outputs from the same OP3DSG run.")
    for node_id, node in prior.items():
        for field in ("center_m", "obb_extent_m"):
            initial, refined = node[field], unified[node_id][field]
            # Stage 1 rounds to millimetres, while Stage 2 writes full precision.
            if initial is not None and refined is not None:
                if all(math.isclose(a, b, rel_tol=0, abs_tol=0.00051)
                       for a, b in zip(initial, refined)):
                    continue
            elif initial is refined:
                continue
            raise ValueError(f"Prior and unified geometry differs for {node_id}. Use outputs from the same OP3DSG run.")


def build_graph(prior: dict, unified: dict | None = None) -> dict:
    prior_nodes = _nodes(prior)
    relations = _relations(prior, "spatial_relation", "geometry_prior_hypothesis")
    nodes = prior_nodes
    if unified is not None:
        nodes = _nodes(unified)
        _check_same_fusion(prior_nodes, nodes)
        relations.extend(_relations(unified, "spatial_relation", "model_hypothesis"))
        relations.extend(_relations(unified, "functional_relation", "model_hypothesis"))

    rejected = []
    for node_id, node in nodes.items():
        node["prior_label"] = prior_nodes[node_id]["label"]
        node["label_evidence"] = "op3dsg_unified" if unified is not None else "op3dsg_fusion"
        node["affordance_hypotheses"] = [
            label for label in node["affordance_hypotheses"]
            if label.strip() and label.strip().lower() != "none"
        ]
        node["connected_parts"] = _valid_parts(nodes, node_id, node["connected_parts"], rejected)
        if unified is not None:
            node["prior_connected_parts"] = _valid_parts(
                nodes, node_id, prior_nodes[node_id]["connected_parts"], rejected)

    accepted = []
    for relation in relations:
        if all(node_id in nodes for node_id in relation["pair"]):
            accepted.append(relation)
        else:
            rejected.append({**relation, "rejection": "unknown_node"})

    metrics = []
    with_geometry = (node for node in nodes.values() if node["center_m"] is not None)
    for source, target in combinations(with_geometry, 2):
        a, b = source["center_m"], target["center_m"]
        metrics.append({
            "source": source["id"],
            "target": target["id"],
            "target_minus_source_m": [end - start for start, end in zip(a, b)],
            "center_distance_m": math.dist(a, b),
        })

    return {
        "backend": "OP3DSG",
        "coordinate_frame": "input capture world frame",
        "nodes": list(nodes.values()),
        "relations": accepted,
        "rejected_claims": rejected,
        "pairwise_geometry": metrics,
        "manipulation_status": "requires_validation",
        "limitations": [
            "Bounding box extents are measured along local box axes. The upstream JSON "
            "does not include box orientation or world AABB.",
            "Pairwise distances are between fused box centers, not surface clearances.",
            "Affordances and relations are hypotheses. Check geometry, articulation, "
            "reachability and expected contact before executing a primitive.",
        ],
    }


def _valid_parts(nodes: dict, node_id: str, parts: list[str], rejected: list) -> list[str]:
    supported = []
    for part in dict.fromkeys(parts):
        if part in nodes and nodes[part]["type"] == "part":
            supported.append(part)
        else:
            rejected.append({"pair": [node_id, part], "label": "connected part", "rejection": "unknown_part"})
    return supported


def _read(path: Path) -> dict:
    return _mapping(json.loads(path.read_text(encoding="utf-8")), str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True, help="initial_3d_scene_graph.json")
    parser.add_argument("--unified", type=Path, help="unified_3d_scene_graph.json from the same run")
    parser.add_argument("--output", type=Path, required=True, help="where to write the planner input JSON")
    args = parser.parse_args()
    try:
        sources = [args.prior.resolve()]
        if args.unified is not None:
            sources.append(args.unified.resolve())
        if args.output.resolve() in sources:
            raise ValueError("--output must differ from the upstream input files")
        graph = build_graph(_read(args.prior), _read(args.unified) if args.unified else None)
        graph["input_files"] = [str(path) for path in sources]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(graph, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    print(f"{len(graph['nodes'])} nodes, {len(graph['relations'])} relations, "
          f"{len(graph['rejected_claims'])} rejected claims -> {args.output}")


if __name__ == "__main__":
    main()
