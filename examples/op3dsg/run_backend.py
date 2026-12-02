"""Run the official OP3DSG stages in a separate Python environment."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prior", "unified"))
    parser.add_argument("--op3dsg-root", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable,
                        help="Python executable from the upstream OP3DSG environment")
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="exported capture with depth arrays in metres")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-name", default="tabletop")
    parser.add_argument("--min-detections", type=int,
                        help="override upstream object detection count for short sequences")
    parser.add_argument("--sam-vit-b", type=Path, metavar="CHECKPOINT",
                        help="use SAM ViT-B for the prior stage to reduce GPU memory")
    parser.add_argument("--device", choices=("cuda", "cpu"),
                        help="run the prior stage on CPU or CUDA (upstream default)")
    parser.add_argument("--sam-amp", action="store_true",
                        help="use CUDA mixed precision for SAM segmentation")
    parser.add_argument("--ram-checkpoint", type=Path,
                        help="use a local RAM checkpoint such as an inference-only copy")
    vocabulary = parser.add_mutually_exclusive_group()
    vocabulary.add_argument("--expand-part-vocabulary", action="store_true",
                            help="include parts for object candidates added by OP3DSG's knowledge file")
    vocabulary.add_argument("--part-vocabulary-from", type=Path, metavar="PRIOR_GRAPH",
                            help="select part candidates from object labels in a previous prior graph")
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_name):
        parser.error("--run-name must contain only letters, digits, underscores or hyphens")
    if args.min_detections is not None and (
            args.stage != "prior" or args.min_detections < 1):
        parser.error("--min-detections must be positive and is only valid for prior")
    if args.sam_vit_b is not None:
        if args.stage != "prior":
            parser.error("--sam-vit-b is only valid for prior")
        if not args.sam_vit_b.is_file():
            parser.error(f"SAM ViT-B checkpoint is missing: {args.sam_vit_b}")
    if args.device is not None and args.stage != "prior":
        parser.error("--device is only valid for prior")
    if args.sam_amp and (args.stage != "prior" or args.device == "cpu"):
        parser.error("--sam-amp requires the CUDA prior stage")
    if (args.expand_part_vocabulary or args.part_vocabulary_from) and args.stage != "prior":
        parser.error("part vocabulary options are only valid for prior")
    if args.part_vocabulary_from is not None and not args.part_vocabulary_from.is_file():
        parser.error(f"prior graph is missing: {args.part_vocabulary_from}")
    if args.ram_checkpoint is not None:
        if args.stage != "prior":
            parser.error("--ram-checkpoint is only valid for prior")
        if not args.ram_checkpoint.is_file():
            parser.error(f"RAM checkpoint is missing: {args.ram_checkpoint}")
    if not (input_dir / "intrinsics.txt").is_file() or not all(
            (input_dir / name).is_dir() for name in ("rgb", "depth", "poses")):
        parser.error("--input-dir must be an exported OP3DSG capture")

    upstream = args.op3dsg_root.resolve()
    output_root = args.output_root.resolve()
    graph_dir = output_root / input_dir.name / args.run_name / "scene_graph"
    prior_path = graph_dir / "initial_3d_scene_graph.json"
    overrides = {
        "project_root": str(upstream),
        "output_root": str(output_root),
        "save_folder_name": args.run_name,
    }
    if args.stage == "prior":
        script = upstream / "scripts" / "prior_graph_inference.py"
        expected = prior_path
        overrides.update(input_dir=str(input_dir), depth_scale=1.0)
        if args.min_detections is not None:
            overrides["obj_min_detections"] = args.min_detections
        if args.sam_vit_b is not None:
            overrides.update(sam_enc_version="vit_b", sam_ckpt=str(args.sam_vit_b.resolve()))
        if args.device is not None:
            overrides["device"] = args.device
        if args.ram_checkpoint is not None:
            overrides["ram_ckpt"] = str(args.ram_checkpoint.resolve())
    else:
        script = upstream / "scripts" / "uni_graph.py"
        expected = graph_dir / "unified_3d_scene_graph.json"
        if not prior_path.is_file():
            parser.error(f"run the prior stage first ({prior_path} is missing)")
        if not os.environ.get("OPENAI_API_KEY"):
            parser.error("the unified stage requires OPENAI_API_KEY")
        # Upstream Stage 2 uses the FunGraph3D profile to select unified mode.
        # It loads Stage 1 artifacts by scene ID, so no benchmark data is needed.
        overrides.update(dataset="FunGraph3D", scene_id=input_dir.name)
    if not script.is_file():
        parser.error(f"upstream entry point is missing: {script}")
    if expected.exists():
        parser.error(f"output already exists: {expected}")

    # Hydra parses these arguments itself. Quoting strings keeps commas and
    # spaces in filesystem paths from turning into sweeps or separate tokens.
    hydra_args = [f"{name}={json.dumps(value, ensure_ascii=False)}"
                  for name, value in overrides.items()]
    executable = str(Path(args.python).absolute()) if "/" in args.python else args.python
    prior_options = []
    if args.sam_amp:
        prior_options.append("--sam-amp")
    if args.expand_part_vocabulary:
        prior_options.append("--expand-part-vocabulary")
    if args.part_vocabulary_from is not None:
        prior_options.extend(["--part-vocabulary-from", str(args.part_vocabulary_from.resolve())])
    command = [executable]
    if args.stage == "prior":
        command.extend([str(Path(__file__).with_name("prior_options.py").resolve()), *prior_options])
    command.extend([str(script), *hydra_args])
    try:
        subprocess.run(command, cwd=upstream, check=True)
    except subprocess.CalledProcessError as exc:
        parser.exit(exc.returncode if exc.returncode > 0 else 1,
                    f"OP3DSG {args.stage} exited with status {exc.returncode}\n")
    except OSError as exc:
        parser.error(str(exc))
    if not expected.is_file():
        parser.error(f"upstream finished without producing {expected}")
    print(expected)


if __name__ == "__main__":
    main()
