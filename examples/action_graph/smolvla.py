"""Adapt SmolVLA to UR5e demonstrations and test it in MuJoCo only."""

import argparse
from functools import partial
import json
from pathlib import Path
import tempfile

import numpy as np
from safetensors.torch import load_file, load_model, save_file
import torch

from demos import DIM, PERIOD, SIZE, action_chunk, load_demo, prediction_errors

OUTPUT = Path(__file__).resolve().parents[2] / "outputs/action_graph"
CHUNK = 10
BASE = "lerobot/smolvla_base"
BACKBONE = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
SCHEMA = "ur5e-2f85-wrist-delta-v1"


def assets(repo, revision, files):
    root = OUTPUT / "models" / repo.split("/")[-1]
    if not all((root / name).is_file() for name in files):
        from huggingface_hub import snapshot_download
        snapshot_download(repo, revision=revision, local_dir=root, allow_patterns=files)
    return root


def load_policy():
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAConfig, SmolVLAPolicy

    base = assets(BASE, REVISION, ["model.safetensors", "config.json"])
    backbone = assets(BACKBONE, "4cde9d208e19519c36917aa170fffc7e381aa0ad", [
        "config.json", "processor_config.json", "tokenizer_config.json", "tokenizer.json",
        "preprocessor_config.json", "special_tokens_map.json", "chat_template.json",
        "added_tokens.json", "merges.txt", "vocab.json", "generation_config.json"])
    # The base weights already include the VLM. LeRobot pads the seven real
    # channels to the pretrained 32-wide projections inside the network.
    config = SmolVLAConfig(
        input_features={"observation.state": PolicyFeature(FeatureType.STATE, (DIM,)),
                        "observation.images.camera1": PolicyFeature(FeatureType.VISUAL, (3, *SIZE[::-1]))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (DIM,))},
        device="cuda", push_to_hub=False, vlm_model_name=str(backbone), load_vlm_weights=False,
        chunk_size=CHUNK, n_action_steps=CHUNK, train_expert_only=True)
    policy = SmolVLAPolicy(config)
    load_model(policy, str(base / "model.safetensors"), strict=True)
    # Keep optimizer updates in float32 even when pretrained layers use BF16.
    return policy.float().cuda()


def stats_for(episodes):
    stats = {}
    for key in ("state", "action"):
        values = np.concatenate([ep[key] for ep in episodes])
        stats[key] = [values.mean(axis=0).tolist(), values.std(axis=0).clip(min=1e-4).tolist()]
    return stats


def batch(policy, stats, rgb, state, task):
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    tokens = tokenizer(str(task), return_tensors="pt")
    if tokens.input_ids.shape[1] > policy.config.tokenizer_max_length:
        raise ValueError("Subgoal exceeds the SmolVLA token budget")
    mean, std = np.asarray(stats["state"], dtype=np.float32)
    return {
        "observation.state": torch.tensor((state - mean) / std, device="cuda")[None],
        "observation.images.camera1": torch.tensor(rgb, device="cuda").permute(2, 0, 1)[None] / 255,
        "observation.language.tokens": tokens.input_ids.cuda(),
        "observation.language.attention_mask": tokens.attention_mask.bool().cuda(),
    }


@torch.inference_mode()
def predict(policy, stats, rgb, state, task):
    inputs = batch(policy, stats, rgb, state, task)
    output = policy.predict_action_chunk(inputs)[0].float().cpu().numpy()
    mean, std = np.asarray(stats["action"], dtype=np.float32)
    actions = output * std + mean
    if actions.shape != (CHUNK, DIM) or not np.isfinite(actions).all():
        raise ValueError("Invalid policy output")
    return actions


def train(policy, args):
    episodes = [load_demo(path) for path in args.demos]
    stats = stats_for(episodes)
    rng = np.random.default_rng(args.seed)
    params = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(params.values(), lr=args.lr, foreach=False)
    policy.train()
    mean, std = np.asarray(stats["action"], dtype=np.float32)
    for step in range(1, args.steps + 1):
        ep = episodes[rng.integers(len(episodes))]
        start = rng.integers(len(ep["state"]))
        inputs = batch(policy, stats, ep["rgb"][start], ep["state"][start], ep["task"][start])
        actions, padding = action_chunk(ep, start, CHUNK)
        inputs["action"] = torch.tensor((actions - mean) / std, device="cuda")[None]
        inputs["action_is_pad"] = torch.tensor(padding, device="cuda")[None]
        optimizer.zero_grad(set_to_none=True)
        loss, _ = policy(inputs)
        # LeRobot masks padding, then averages over the full chunk.
        loss = loss * CHUNK / (~padding).sum().item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f"Step {step}/{args.steps}  loss {loss.item():.5f}", flush=True)

    out = Path(tempfile.mkdtemp(prefix="smolvla_", dir=OUTPUT))
    out.chmod(0o755)
    save_file({name: p.detach().cpu().contiguous() for name, p in params.items()},
              out / "expert.safetensors")
    (out / "expert.safetensors").chmod(0o644)
    info = {"schema": SCHEMA, "base_revision": REVISION, "stats": stats,
            "chunk": CHUNK, "period_s": PERIOD, "steps": args.steps, "seed": args.seed,
            "lr": args.lr, "demos": [str(p.resolve()) for p in args.demos]}
    (out / "training.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"Checkpoint: {out}", flush=True)
    ep = episodes[0]
    chunk = predict(policy, stats, ep["rgb"][0], ep["state"][0], ep["task"][0])
    np.save(out / "training_sample.npy", chunk)
    print(f"Training sample prediction: {chunk.shape}, finite")


def restore(policy, directory):
    info = json.loads((directory / "training.json").read_text())
    if (info["schema"], info["base_revision"], info["chunk"], info["period_s"]) != (
            SCHEMA, REVISION, CHUNK, PERIOD):
        raise ValueError("Incompatible SmolVLA checkpoint")
    weights = load_file(directory / "expert.safetensors")
    if weights.keys() != {k for k, p in policy.named_parameters() if p.requires_grad}:
        raise ValueError("Incomplete or unexpected expert parameters")
    policy.load_state_dict(weights, strict=False)
    return info["stats"]


def evaluate(policy, args):
    """Compare checkpoints on recorded observations, with identical flow noise."""
    episodes = {path.resolve(): load_demo(path) for path in args.demos}
    out = Path(tempfile.mkdtemp(prefix="evaluation_", dir=OUTPUT))
    out.chmod(0o755)
    results = []
    for checkpoint in args.checkpoints:
        info = json.loads((checkpoint / "training.json").read_text())
        if any(Path(p).resolve() in episodes for p in info["demos"]):
            raise ValueError("Choose evaluation demos outside the training set")
        stats = restore(policy, checkpoint)
        torch.manual_seed(args.seed)
        for path, demo in episodes.items():
            errors = prediction_errors(demo, partial(predict, policy, stats), CHUNK // 2)
            result = {"checkpoint": str(checkpoint.resolve()), "demo": str(path),
                      "seed": args.seed, "steps": info["steps"], "samples": len(errors),
                      "joint_mae_rad": float(errors[:, :6].mean()),
                      "gripper_mae": float(errors[:, 6].mean()),
                      "zero_delta_joint_mae_rad": float(np.abs(demo["action"][:, :6]).mean())}
            print(json.dumps(result), flush=True)
            results.append(result)
    (out / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"Offline evaluation: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    modes = parser.add_subparsers(dest="mode", required=True)
    teacher = modes.add_parser("train")
    teacher.add_argument("--demos", nargs="+", required=True, type=Path)
    teacher.add_argument("--steps", type=int, required=True)
    teacher.add_argument("--lr", type=float, default=1e-4)
    offline = modes.add_parser("evaluate")
    offline.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    offline.add_argument("--demos", type=Path, nargs="+", required=True)
    sim = modes.add_parser("rollout")
    sim.add_argument("--plan", type=Path, required=True)
    sim.add_argument("--checkpoint", type=Path, required=True)
    sim.add_argument("--max-chunks", type=int, default=30)
    sim.add_argument("--visualize", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Use a CUDA-enabled container")
    if args.mode == "train" and (args.steps < 1 or not 0 < args.lr <= 1):
        parser.error("Use positive steps and a learning rate in (0,1]")
    if args.mode == "rollout" and args.max_chunks < 1:
        parser.error("Specify a positive chunk budget")
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    policy = load_policy()
    if args.mode == "train":
        train(policy, args)
    elif args.mode == "evaluate":
        evaluate(policy, args)
    else:
        from rollout import rollout
        rollout(partial(predict, policy, restore(policy, args.checkpoint)), args)
    print("Peak CUDA allocation (MiB):", torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    main()
