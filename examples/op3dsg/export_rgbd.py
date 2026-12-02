"""Export a MuJoCo wrist capture for OP3DSG's self-captured RGB-D loader."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scene_graph"))
from geometry import world_from_optical


def export_capture(capture_dir: Path, output_dir: Path) -> int:
    """Export matched RGB, metric depth, and optical camera-to-world poses."""
    indexed_frames = []
    for path in capture_dir.glob("frame_*_rgb.png"):
        match = re.fullmatch(r"(frame_(\d+))_rgb\.png", path.name)
        if match:
            indexed_frames.append((int(match[2]), match[1], path))
    frames = sorted(indexed_frames)
    if not frames:
        raise ValueError(f"No frame_*_rgb.png images found in {capture_dir}")
    if len({index for index, _, _ in frames}) != len(frames):
        raise ValueError("Capture contains duplicate frame indices")
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".op3dsg-export-", dir=output_dir.parent) as tmp:
        export_dir = Path(tmp) / "capture"
        for name in ("rgb", "depth", "poses"):
            (export_dir / name).mkdir(parents=True)
        first_calibration = None
        for export_index, (frame, stem, rgb_path) in enumerate(frames):
            meta_path = capture_dir / f"{stem}_camera.json"
            depth_path = capture_dir / f"{stem}_depth.npy"
            try:
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                if metadata["frame"] != frame:
                    raise ValueError("Camera metadata frame does not match the filename")
                if metadata["depth_encoding"] != "float32_le_meters":
                    raise ValueError("Expected float32 depth measured in meters")
                with Image.open(rgb_path) as image:
                    rgb = np.asarray(image.convert("RGB"))
                depth = np.load(depth_path, allow_pickle=False)
                shape = (metadata["height"], metadata["width"])
                if rgb.shape != (*shape, 3) or depth.shape != shape or depth.dtype != np.dtype("<f4"):
                    raise ValueError("RGB and depth do not match the recorded image shape or encoding")

                hashes = metadata.get("capture_fingerprints")
                if hashes is not None and (
                    hashlib.sha256(rgb.tobytes()).hexdigest() != hashes.get("rgb_sha256")
                    or hashlib.sha256(depth.tobytes()).hexdigest() != hashes.get("depth_sha256")
                ):
                    raise ValueError("RGB or depth differs from the camera metadata fingerprints")

                pose, _ = world_from_optical(metadata)
                params = metadata["intrinsics_opencv"]
                fx, fy, cx, cy = (float(params[key]) for key in ("fx", "fy", "cx", "cy"))
                if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
                    raise ValueError("Invalid camera intrinsics")
                # The capture measures pixel centers at index + 0.5. OP3DSG
                # unprojects integer indices, so shift the principal point.
                matrix = np.array([[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]])
                if first_calibration is None:
                    first_calibration = (shape, matrix)
                    np.savetxt(export_dir / "intrinsics.txt", matrix, fmt="%.12g")
                elif shape != first_calibration[0] or not np.allclose(matrix, first_calibration[1]):
                    raise ValueError("OP3DSG expects one shared image size and calibration")
            except (KeyError, OSError, TypeError, ValueError) as exc:
                raise ValueError(f"{stem}: {exc}") from exc

            export_stem = f"{export_index:06d}"
            shutil.copyfile(rgb_path, export_dir / "rgb" / f"{export_stem}.png")
            # OP3DSG treats zero as invalid depth. Sanitize invalid observations
            # without changing valid metric values.
            depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.float32(0))
            np.save(export_dir / "depth" / f"{export_stem}.npy", depth)
            np.savetxt(export_dir / "poses" / f"{export_stem}.txt", pose, fmt="%.12g")
        export_dir.rename(output_dir)
    return len(frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        count = export_capture(args.capture_dir, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Exported {count} posed RGB-D frames to {args.output_dir}. Use depth_scale=1.0.")


if __name__ == "__main__":
    main()
