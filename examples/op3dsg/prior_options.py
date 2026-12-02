"""Apply optional settings to the upstream prior stage in its child process."""

import argparse
import json
import runpy
import sys
from pathlib import Path


def expand_part_vocabulary(curate_tags, parent_labels=None):
    def curate(raw_tags, knowledge, cfg):
        objects, parts = curate_tags(raw_tags, knowledge, cfg)
        if not cfg.use_part_knowledge:
            return objects, parts
        object_names = ({name.strip().casefold() for name in objects}
                        if parent_labels is None else parent_labels)
        additional = [
            f"{parent.strip().lower()}:{part.strip()}" if parent_labels is None else part.strip()
            for parent, candidates in knowledge["ram_add_part"].items()
            if parent.strip().casefold() in object_names
            for part in candidates
            if part.strip()
        ]
        if parent_labels is not None:
            # Keep standalone small objects. Use the parent graph to select
            # part words and let multiview geometry resolve their attachment.
            parts = [part for part in parts if ":" not in part]
        return objects, list(dict.fromkeys([*parts, *additional]))

    return curate


def read_parent_labels(path):
    with path.open(encoding="utf-8") as source:
        objects = json.load(source)["object"]
    return {entry["label"].strip().casefold() for entry in objects.values()
            if entry["label"].strip()}


def chunk_global_attention(forward, add_relative_position, *, min_tokens=1024, heads_per_chunk=2):
    import torch

    def attend(layer, image_tokens):
        batch, height, width, _ = image_tokens.shape
        token_count = height * width
        if token_count <= min_tokens:
            return forward(layer, image_tokens)

        # SAM's image encoder attends independently within each head. Keep
        # only a few full attention matrices in memory at a time.
        qkv = layer.qkv(image_tokens).reshape(
            batch, token_count, 3, layer.num_heads, -1
        ).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.reshape(3, batch * layer.num_heads, token_count, -1).unbind(0)
        size = (height, width)
        chunks = []
        for q, k, v in zip(query.split(heads_per_chunk), key.split(heads_per_chunk),
                           value.split(heads_per_chunk)):
            scores = (q * layer.scale) @ k.transpose(-2, -1)
            if layer.use_rel_pos:
                scores = add_relative_position(scores, q, layer.rel_pos_h, layer.rel_pos_w,
                                               size, size)
            chunks.append(scores.softmax(dim=-1) @ v)
            del scores

        features = torch.cat(chunks).reshape(batch, layer.num_heads, height, width, -1)
        features = features.permute(0, 2, 3, 1, 4).reshape(batch, height, width, -1)
        return layer.proj(features)

    return attend


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam-amp", action="store_true")
    vocabulary = parser.add_mutually_exclusive_group()
    vocabulary.add_argument("--expand-part-vocabulary", action="store_true")
    vocabulary.add_argument("--part-vocabulary-from", type=Path)
    parser.add_argument("script", type=Path)
    parser.add_argument("overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    parent_labels = None
    if args.part_vocabulary_from:
        try:
            parent_labels = read_parent_labels(args.part_vocabulary_from)
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
            parser.error(f"Cannot read object labels from prior graph: {exc}")
        if not parent_labels:
            parser.error("The prior graph contains no object labels to guide part detection")
    script = args.script.resolve()
    sys.argv[:] = [str(script), *args.overrides]
    sys.path.insert(0, str(script.parent))
    import prior_graph
    from omegaconf import DictConfig, OmegaConf

    compute_color_sim = prior_graph.compute_color_sim

    def color_similarity(detections, objects, weights=None, **options):
        # Upstream color_distance handles a dict or a positional sequence.
        # Hydra's DictConfig is neither and raises when indexed by position.
        if isinstance(weights, DictConfig):
            weights = OmegaConf.to_container(weights, resolve=True)
        return compute_color_sim(detections, objects, weights=weights, **options)

    prior_graph.compute_color_sim = color_similarity

    if args.sam_amp:
        import torch
        from segment_anything.modeling.image_encoder import Attention, add_decomposed_rel_pos

        if not torch.cuda.is_available():
            raise SystemExit("SAM mixed precision requires CUDA")

        segment = prior_graph.get_sam_segmentation_from_xyxy
        Attention.forward = chunk_global_attention(Attention.forward, add_decomposed_rel_pos)
        prior_graph.get_sam_segmentation_from_xyxy = torch.autocast(
            device_type="cuda", dtype=torch.float16, cache_enabled=False
        )(segment)
        print("SAM segmentation uses CUDA mixed precision and chunked global attention", flush=True)

    if parent_labels is not None:
        prior_graph.curate_tags = expand_part_vocabulary(prior_graph.curate_tags, parent_labels)
        print("OP3DSG uses the prior graph's object labels to select part candidates", flush=True)
    elif args.expand_part_vocabulary:
        prior_graph.curate_tags = expand_part_vocabulary(prior_graph.curate_tags)
        print("OP3DSG expands part candidates from its effective object vocabulary", flush=True)

    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
