"""One wrist view, six UR5e joints and one Robotiq driver at 10 Hz."""

import numpy as np
from PIL import Image

PERIOD = 0.1
SIZE = (256, 192)
DIM = 7


def instruction(plan, node, xy=None):
    """Use the same grounded subgoal during teaching and learned control."""
    item = plan["scene"]["nodes"][node["target"]]
    text = f"{node['action']} {item['label']} ({node['target']})"
    if xy is not None:
        text += f" to world xy {xy[0]:.3f} {xy[1]:.3f} m"
    if "relation" in node:
        text += f" {node['relation']} {node['relative_to']}"
    return text + "\n"


def observation(controller, viewer):
    import mujoco

    model, data = controller.model, controller.data
    mujoco.mj_forward(model, data)
    renderer = viewer.renderer
    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera=viewer.scene_module.CAMERA_NAME)
    rgb = np.asarray(Image.fromarray(renderer.render()).resize(SIZE, Image.Resampling.BILINEAR))
    opening = data.joint("gripper/left_driver_joint").qpos[0]
    state = np.append(data.qpos[controller.arm.qpos_ids], opening).astype(np.float32)
    return rgb, state


def control(controller):
    data = controller.data
    return np.append(data.ctrl[controller.arm.actuator_ids],
                     data.ctrl[controller.gripper_id] / 255).astype(np.float32)


class Demonstration:
    """Pair a frame with the next servo setpoint, never crossing a subgoal boundary."""

    def __init__(self, controller, viewer):
        self.controller = controller
        self.viewer = viewer
        self.samples = []
        self.pending = None

    def begin(self, node, task):
        self.phase, self.task = node["id"], task
        self.next_time = self.controller.data.time
        self.sample(self.controller.data)

    def sample(self, data):
        if data.time + 1e-9 < self.next_time:
            return
        self.finish()
        self.pending = (*observation(self.controller, self.viewer), data.time)
        self.next_time += PERIOD

    def finish(self):
        if self.pending is not None:
            rgb, state, time = self.pending
            if self.controller.data.time > time:
                self.samples.append((rgb, state, control(self.controller), time, self.phase, self.task))
            self.pending = None

    def save(self, path):
        keys = ("rgb", "state", "action", "time_s", "phase", "task")
        np.savez_compressed(path, **dict(zip(keys, zip(*self.samples), strict=True)))
        print(f"Verified demonstration: {len(self.samples)} samples -> {path}", flush=True)


def load_demo(path):
    with np.load(path, allow_pickle=False) as data:
        demo = dict(data)
    n = len(demo["state"])
    if (not n or demo["state"].shape != (n, DIM) or demo["action"].shape != (n, DIM)
            or demo["rgb"].shape != (n, SIZE[1], SIZE[0], 3) or demo["rgb"].dtype != np.uint8
            or any(demo[k].shape != (n,) for k in ("time_s", "phase", "task"))
            or not all(np.isfinite(demo[k]).all() for k in ("state", "action", "time_s"))
            or np.any(np.diff(demo["time_s"]) <= 0)):
        raise ValueError(f"Invalid UR5e demonstration: {path}")
    # Recompute each arm command relative to the measured joints for that frame.
    # The Robotiq command remains an absolute fraction of full closure.
    demo["action"][:, :6] -= demo["state"][:, :6]
    return demo


def action_chunk(demo, start, length):
    end = start + 1
    while (end < min(len(demo["state"]), start + length)
           and demo["phase"][end] == demo["phase"][start]):
        end += 1
    indices = np.arange(start, start + length)
    return demo["action"][np.minimum(indices, end - 1)], indices >= end


def prediction_errors(demo, predict, horizon):
    """Score each recorded target once, reobserving at each control horizon."""
    start = 0
    errors = []
    while start < len(demo["state"]):
        labels, pad = action_chunk(demo, start, horizon)
        count = int((~pad).sum())
        predicted = predict(demo["rgb"][start], demo["state"][start], demo["task"][start])
        errors.append(np.abs(predicted[:count] - labels[:count]))
        start += count
    return np.concatenate(errors)
