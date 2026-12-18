"""Isolated CUDA worker for NVIDIA GraspGen-X. Input and output in world meters."""
import os
from pathlib import Path
import sys
import numpy as np
import torch

root = Path(__file__).resolve().parents[2] / "outputs/graspgen"
sys.path.insert(0, str(root / "src"))
weights = root / "graspgenx_checkpoints"
assets = root / "gripper_descriptions"
os.environ["GRASPGENX_CHECKPOINT_DIR"] = str(weights)
os.environ["GRASPGENX_GRIPPER_CFG_DIR"] = str(assets)
from graspgenx.grasp_server import GraspGenXSampler
from graspgenx.utils.checkpoint_io import load_model_cfg

torch.manual_seed(0)
np.random.seed(0)
cfg = load_model_cfg(weights / "release/gen", weights / "release/dis")
sampler = GraspGenXSampler(cfg, "robotiq_2f_85", assets_dir=str(assets / "gripper_descriptions/assets"))
outputs = {}
with np.load(sys.argv[1], allow_pickle=False) as clouds, torch.inference_mode():
    for key in sys.argv[3:]:
        pc = clouds[key + "_world_xyz_m"]
        poses, scores = sampler.run_inference(pc, sampler, num_grasps=128, max_tries=1,
                                                topk_num_grasps=128, remove_outliers=False)
        outputs[key] = poses.cpu().numpy()
        outputs[key + "_scores"] = scores.cpu().numpy()
        print(key, len(poses), "grasps, peak MiB", torch.cuda.max_memory_allocated() // 2**20)
np.savez(sys.argv[2], **outputs)
