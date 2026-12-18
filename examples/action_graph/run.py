"""Propose a directed action graph from a wrist image, scene graph and task."""

from __future__ import annotations

import argparse
import hashlib
import logging
import time
import sorting
import graspgen
import json
from pathlib import Path
import tempfile

from PIL import Image

from grounded import add_visual_evidence, goal_prompt, propose_grounded
from planning import (check_prompt, compact_scene, compile_commands, edge_push_prompt,
                      exceeds_gripper, intent_prompt, make_prompt, motion_prompt,
                      parse_intent, removal_prompt, split_duration)
from relative import DIRECTIONS, REGIONS, RELATIONS


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/action_graph"
MODELS = {"qwen3": "Qwen/Qwen3-VL-4B-Instruct", "qwen2.5": "Qwen/Qwen2.5-VL-3B-Instruct"}


def wrist_image(graph: dict, path: Path | None):
    fused = graph.get("backend") == "OP3DSG"
    provenance = graph.get("provenance", {})
    if path is None:
        if fused:
            raise ValueError("Supply --image from the OP3DSG input scan")
        report_path = Path(provenance["detections_report"])
        report = json.loads(report_path.read_text(encoding="utf-8"))
        path = report_path.parent / report["inputs"]["rgb"]["path"]
    with Image.open(path) as source:
        image = source.convert("RGB")
    fingerprint = hashlib.sha256(image.tobytes()).hexdigest()
    if not fused and fingerprint != provenance.get("rgb_sha256"):
        raise ValueError("Wrist image does not match the scene graph RGB fingerprint")
    return image, {"path": str(path.resolve()), "rgb_sha256": fingerprint,
                   "pairing": "user_supplied_scan_view" if fused else "verified_rgb"}


def weights_ready(directory: Path) -> bool:
    index = directory / "model.safetensors.index.json"
    if not index.is_file():
        return False
    files = set(json.loads(index.read_text())["weight_map"].values())
    files.update({"config.json", "tokenizer.json", "tokenizer_config.json",
                  "chat_template.json", "preprocessor_config.json"})
    return all((directory / name).is_file() for name in files)


class Planner:
    def __init__(self, model_name: str):
        model_dir = OUTPUT / "models" / model_name.split("/")[-1]
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, AutoModelForImageTextToText

        if not torch.cuda.is_available():
            raise SystemExit("Qwen planning requires CUDA. Start Docker with --gpus all.")
        if not weights_ready(model_dir):
            from huggingface_hub import snapshot_download
            snapshot_download(model_name, local_dir=model_dir,
                              allow_patterns=["*.json", "*.txt", "*.safetensors"], ignore_patterns=["*/*"])
        self.processor = AutoProcessor.from_pretrained(model_dir)
        dtype = (torch.bfloat16 if model_name == MODELS["qwen3"] and torch.cuda.is_bf16_supported()
                 else torch.float16)
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                         bnb_4bit_compute_dtype=dtype)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=dtype, device_map={"": "cuda:0"},
            quantization_config=quantization, use_safetensors=True).eval()

    def generate(self, image: Image.Image | None, prompt: str) -> str:
        import torch

        content = [{"type": "text", "text": prompt}]
        if image is not None:
            content.insert(0, {"type": "image", "image": image})
        messages = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=True).to("cuda:0")
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=192, do_sample=False)
        return self.processor.decode(output[0, inputs.input_ids.shape[-1]:],
                                     skip_special_tokens=True)


def abstain(reason):
    return {"status": "abstained", "reason": reason, "nodes": [], "edges": []}


def interpret(planner, task, answer, attempt):
    """Resolve an omitted or unrecognized destination without guessing an edge from XY."""
    try:
        commands = parse_intent(answer)
    except ValueError:
        if "|" not in answer:
            raise
        commands = None
    if commands:
        first = commands[0]
        if len(commands) != 1 or first[0] not in ("move", "push"):
            return commands
        if first[2] in REGIONS or first[2] in RELATIONS or first[2] in DIRECTIONS:
            return commands
        try:
            float(first[2])
            return commands
        except ValueError:
            pass
    # The small model may decline a combined locate-and-push instruction.
    # Only a single, well-formed push proposal may pass this second check.
    candidate = planner.generate(None, edge_push_prompt(task)).strip()
    attempt["edge_push_candidate"] = candidate
    if candidate.startswith("push_off_table|") and len(candidate.splitlines()) == 1:
        return parse_intent(candidate)
    if commands is None:
        raise ValueError("Unrecognized action sequence")
    return commands


def propose(planner, image, scene, goal):
    attempts = []
    try:
        task, duration_s = split_duration(goal)
    except ValueError as exc:
        return abstain(str(exc)), attempts
    feedback = ""
    for _ in range(2):
        answer = planner.generate(None, intent_prompt(task) + feedback)
        attempt = {"response": answer, "grounding": {}, "feedback": feedback}
        attempts.append(attempt)
        try:
            commands = (interpret(planner, task, answer, attempt) if duration_s is None
                        else parse_intent(answer))
            if not commands:
                return abstain("Qwen found no clear supported action for this request"), attempts
            if duration_s is not None:
                attempt["requested_duration_s"] = duration_s
                if len(commands) != 1 or commands[0][0] != "grasp":
                    return abstain("Duration is supported only for holding a grasped object"), attempts
            if len(commands) == 1 and commands[0][0] in ("move", "push"):
                mode = planner.generate(None, motion_prompt(goal)).strip().upper().rstrip(".")
                attempt["motion"] = mode
                if mode not in ("SLIDE", "CARRY", "EITHER"):
                    return abstain("Unclear whether the object may be lifted"), attempts
                if mode != "EITHER":
                    commands[0][0] = "push" if mode == "SLIDE" else "move"
                answer = "|".join(commands[0])
            removal = len(commands) == 1 and commands[0][0] in ("remove", "push_off_table")
            if removal:
                check = removal_prompt(goal, commands[0][1])
            else:
                check = check_prompt(task, answer)
            verdict = planner.generate(None, check).strip()
            attempt["verification"] = verdict
            if verdict.rstrip(".").upper() != "YES":
                return abstain("Qwen could not confirm the requested outcome"), attempts
            if removal:
                mode = planner.generate(None, motion_prompt(goal)).strip().upper().rstrip(".")
                attempt["motion"] = mode
                if mode == "SLIDE":
                    commands[0][0] = "push_off_table"
                elif commands[0][0] == "push_off_table" or mode not in ("CARRY", "EITHER"):
                    return abstain("Qwen could not confirm an off-table push"), attempts

            prompt = make_prompt(scene, goal)
            matches = attempt["grounding"]
            for command in commands:
                slots = [1, 3] if len(command) == 4 and command[2] in RELATIONS else [1]
                for index in slots:
                    description = command[index]
                    if description not in matches:
                        matches[description] = planner.generate(image, prompt + description).strip()
                    key = matches[description]
                    if key.upper() == "NONE":
                        return abstain(f"Missing or ambiguous object: {description}"), attempts
                    if key not in scene["nodes"] or (description in scene["nodes"] and description != key):
                        raise ValueError(f"Unresolved scene ID for {description}")
                    command[index] = key
            # Preserve the target and destination when grasping is infeasible.
            if (attempt.get("motion") == "EITHER" and commands[0][0] == "move" and
                    exceeds_gripper(scene["nodes"][commands[0][1]])):
                commands[0][0] = "push"
                attempt["method_selection"] = "Observed object exceeds gripper opening"
            try:
                return compile_commands(commands, scene, hold_duration_s=duration_s), attempts
            except ValueError as exc:
                # A physically blocked request must never be retried as a different task.
                return abstain(str(exc)), attempts
        except ValueError as exc:
            attempt["error"] = str(exc)
            feedback = f"\nInvalid command. {exc}"
    return {"status": "invalid", "nodes": [], "edges": []}, attempts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner", choices=MODELS, default="qwen3")
    parser.add_argument("--scene-graph", type=Path)
    parser.add_argument("--graspgen", action="store_true", help="use GraspGen-X on wrist graph point clouds")
    parser.add_argument("--baskets", action="store_true", help="sort into three baskets on the side table")
    parser.add_argument("--record", action="store_true", help="run simulation and save video without a window")
    parser.add_argument("--image", type=Path, help="required for OP3DSG, inferred for wrist graphs")
    parser.add_argument("--goal", required=True, help="task in natural language")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--prompt-only", action="store_true", help="inspect the inputs without inference")
    parser.add_argument("--visualize", action="store_true",
                        help="execute the validated wrist-frame action graph in MuJoCo")
    parser.add_argument("--collect-demo", action="store_true",
                        help="replay IK and save a verified SmolVLA training trajectory")
    args = parser.parse_args()
    if args.graspgen and not args.scene_graph:
        parser.error("--graspgen requires --scene-graph with saved world point clouds")
    if not args.baskets and not args.scene_graph:
        parser.error("Provide --scene-graph or use --baskets for the sorting fixture")
    if args.baskets and (args.planner != "qwen3" or args.collect_demo or
                         (args.image and not args.scene_graph)):
        parser.error("Sorting uses Qwen3 and IK. Supply --image only with a wrist graph.")
    if not args.goal.strip():
        parser.error("Provide a nonempty goal")
    try:
        if args.scene_graph:
            graph = json.loads(args.scene_graph.read_text(encoding="utf-8"))
            image, info = wrist_image(graph, args.image)
        else:
            sim, data, graph, image = sorting.fixture()
            setup = sim, data, graph
            info = {"pairing": "sorting_fixture", "rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest()}
        scene = compact_scene(graph)
        if args.graspgen:
            scene["grasp_backend"] = "graspgenx"
        task, duration_s = split_duration(args.goal)
        if args.baskets:
            from replay import LiveSceneGraph, replay_graph
            if scene["source"] != "wrist" or duration_s is not None:
                raise ValueError("Basket sorting requires an untimed wrist-scene goal")
            if args.scene_graph:
                setup = replay_graph(args.scene_graph, baskets=True)
                sim, data, _ = setup
            snapshot = LiveSceneGraph(sim.model, data, sim.objects, graph).snapshot(data)
            scene["baskets"] = [n for n in snapshot["nodes"] if n["type"] == "basket"]
            prompt = sorting.prompt_for(scene, args.goal)
        elif args.planner == "qwen3":
            add_visual_evidence(scene, graph, image)
            prompt = goal_prompt(scene, task)
        else:
            prompt = intent_prompt(task) + "\n\n" + make_prompt(scene, args.goal) + "<object description>"
            if duration_s is None:
                prompt += "\n\nOptional edge push check:\n" + edge_push_prompt(task)
        if duration_s is not None:
            prompt += f"\nController constraint: hold for {duration_s:g} simulation seconds after grasp"
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        parser.error(f"Cannot prepare planner input: {exc}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="plan_", dir=args.output_dir))
    run_dir.chmod(0o755)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "run.log")])
    logging.info("Planner inputs and outputs: %s", run_dir)
    logging.info("Goal=%r graph=%s planner=%s", args.goal, args.scene_graph, MODELS[args.planner])
    for key, obj in scene["nodes"].items():
        if obj["type"] == "object":
            lo, hi = obj.get("aabb_m", ([0]*3, [0]*3))
            logging.info("%s label=%r alternative=%r center_m=%s bounds_cm=%s", key, obj["label"],
                         obj.get("clip_alternative"), obj.get("center_m"),
                         [round((b-a)*100, 2) for a,b in zip(lo,hi)])
    (run_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    if args.baskets:
        image.save(run_dir / "wrist.png")
    if args.prompt_only:
        print(prompt)
        return
    start = time.monotonic()
    planner = Planner(MODELS[args.planner])
    logging.info("Model loaded in %.2fs", time.monotonic()-start)
    propose_plan = propose_grounded if args.planner == "qwen3" else propose
    if args.baskets:
        answer = planner.generate(image, prompt)
        attempts = [{"response": answer, "grounding": {}}]
        try:
            logging.info("Qwen selection: %r", answer)
            result = sorting.compile_sort(answer, scene, sorting.box_candidates(setup))
        except ValueError as exc:
            result = abstain(str(exc))
    else:
        result, attempts = propose_plan(planner, image, scene, args.goal)
    logging.info("Plan status=%s reason=%s attempts=%s actions=%s", result["status"],
                 result.get("reason"), attempts, result["nodes"])
    result.update({"goal": args.goal, "model": MODELS[args.planner], "quantization": "nf4",
                   "scene_graph": str(args.scene_graph.resolve()) if args.scene_graph else None, "image": info,
                   "scene": scene, "attempts": attempts})
    (run_dir / "action_graph.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if result["status"] == "invalid":
        raise SystemExit(f"Rejected model output: {attempts[-1]['error']}")
    for effect in result.get("desired_effects", []):
        print("Requested:", " ".join(effect))
    if result["status"] in ("abstained", "infeasible"):
        print(f"{result['status'].capitalize()}: {result['reason']}")
        return
    for description, key in attempts[-1]["grounding"].items():
        print(f"{description} -> {key}")
    if "method_selection" in attempts[-1]:
        print(attempts[-1]["method_selection"])
    for node in result["nodes"]:
        parameter = (f"for {node['duration_s']:g} s" if node["action"] == "hold"
                     else node.get("target_xy_m", ""))
        print(f"{node['id']}  {node['action']}({node['target']})",
              parameter, node["preconditions"], "->", node["postconditions"], flush=True)
        if "relative_to" in node and node["relation"] != "off_table":
            print(f"  {node['relation']} {node['relative_to']}")
    if args.graspgen or args.visualize or args.collect_demo or args.record:
        if scene["source"] != "wrist":
            raise SystemExit("OP3DSG proposals require a verified mapping to a replayable MuJoCo scene")
        del planner
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
        from replay import ActionError, execute
        try:
            if args.graspgen:
                graspgen.generate(graph, args.scene_graph, result["nodes"], run_dir)
                if not (args.visualize or args.record or args.collect_demo):
                    print("Candidates saved. Use --record or --visualize for physics verification.")
                    return
            if args.baskets:
                sorting.execute_sort(result, run_dir / "simulation", setup, args.visualize)
            else:
                execute(result, run_dir / "simulation", show=args.visualize, collect=args.collect_demo)
        except (OSError, ActionError, ValueError) as exc:
            logging.exception("Simulation stopped")
            raise SystemExit(f"Simulation stopped: {exc}") from exc
        finally:
            if args.graspgen:
                (run_dir / "action_graph.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
