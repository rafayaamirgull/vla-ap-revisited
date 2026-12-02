"""Watch object and part overlays as OP3DSG processes a saved wrist scan."""

import argparse
import json
import tkinter as tk
from pathlib import Path
from tkinter import ttk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    frames = sorted((args.scan_dir / "rgb").glob("*.png"))
    if not frames:
        parser.error(f"no exported PNG frames in {args.scan_dir / 'rgb'}")

    root = tk.Tk()
    root.title("OP3DSG · wrist scan")
    root.columnconfigure((0, 1), weight=1)
    panels = []
    for column, kind in enumerate(("object", "part")):
        ttk.Label(root, text=f"{kind.title()} detections").grid(row=0, column=column, pady=5)
        panel = ttk.Label(root)
        panel.grid(row=1, column=column, padx=4)
        panels.append(panel)
    status = ttk.Label(root)
    status.grid(row=2, column=0, columnspan=2, padx=8, pady=8)
    selected = None
    latest = 0
    shown = [None, None]
    graph_path = args.run_dir / "scene_graph" / "initial_3d_scene_graph.json"

    def select(delta):
        nonlocal selected
        index = latest if selected is None else selected
        selected = max(0, min(len(frames) - 1, index + delta))

    def follow():
        nonlocal selected
        selected = None

    def refresh():
        nonlocal latest
        found = [i for i, frame in enumerate(frames)
                 if all((args.run_dir / kind / "gsa_vis_ram" / frame.name).is_file()
                        for kind in ("object", "part"))]
        latest = found[-1] if found else 0
        index = latest if selected is None else selected
        frame = frames[index]
        for column, kind in enumerate(("object", "part")):
            overlay = args.run_dir / kind / "gsa_vis_ram" / frame.name
            path = overlay if index in found else frame
            if shown[column] == path:
                continue
            try:
                photo = tk.PhotoImage(file=str(path))
            except tk.TclError:
                # The producer may still be writing this frame.
                continue
            if 2 * photo.width() + 40 > root.winfo_screenwidth():
                photo = photo.subsample(2)
            panels[column].configure(image=photo)
            panels[column].photo = photo
            shown[column] = path

        message = f"View {index + 1}/{len(frames)} · {len(found)} overlays ready"
        if index not in found:
            message += " · showing wrist RGB while waiting"
        try:
            graph = json.loads(graph_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        else:
            objects = graph["object"]
            parts = graph["part"]
            links = [f"{obj['label']} → {parts[part_id]['label']}"
                     for obj in objects.values()
                     for part_id in obj.get("connected_parts", []) if part_id in parts]
            object_count = "1 object" if len(objects) == 1 else f"{len(objects)} objects"
            part_count = "1 part" if len(parts) == 1 else f"{len(parts)} parts"
            message += f" · fused {object_count}, {part_count}"
            if links:
                message += " · " + ", ".join(links)
        status.configure(text=message)
        root.after(350, refresh)

    controls = ttk.Frame(root)
    controls.grid(row=3, column=0, columnspan=2, pady=(0, 8))
    for label, command in (("Previous", lambda: select(-1)), ("Follow latest", follow),
                           ("Next", lambda: select(1))):
        ttk.Button(controls, text=label, command=command).pack(side=tk.LEFT, padx=4)
    root.bind("<Left>", lambda _: select(-1))
    root.bind("<Right>", lambda _: select(1))
    refresh()
    root.mainloop()


if __name__ == "__main__":
    main()
