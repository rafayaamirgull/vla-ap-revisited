"""Save the model weights used by OP3DSG from a RAM training checkpoint."""

import argparse
import os
import tempfile
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    # The official checkpoint includes optimizer tensors. Mapping it keeps
    # those unused tensors from being copied into system memory.
    checkpoint = torch.load(args.source, map_location="cpu", mmap=True, weights_only=True)
    state = checkpoint.get("model")
    if not isinstance(state, dict) or not state:
        parser.error("expected a RAM checkpoint with a nonempty model state")
    with tempfile.NamedTemporaryFile(dir=args.output.parent) as temporary:
        torch.save({"model": state}, temporary)
        temporary.flush()
        os.link(temporary.name, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
