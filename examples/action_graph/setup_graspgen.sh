#!/usr/bin/env bash
# Run inside the project GPU container. Keep downloads on the workspace mount.
set -euo pipefail
mkdir -p /workspace/outputs/graspgen/src
cd /workspace/outputs/graspgen
revision=16349a5c5d5cea1da6c3b0541d60c8312f0b0db6
if ! git -C source.git cat-file -e "$revision^{commit}" 2>/dev/null; then
    git init --bare -q source.git
    git -C source.git fetch --depth 1 https://github.com/NVlabs/GraspGenX.git "$revision"
fi
git -C source.git archive "$revision" graspgenx | tar -xC src
/root/miniconda3/envs/maniskill/bin/python -m venv --system-site-packages /opt/ggx
/opt/ggx/bin/pip install omegaconf numpy==1.26.4 trimesh==4.5.3 diffusers==0.38.0 addict huggingface_hub scipy pyyaml tqdm
HF_HUB_DISABLE_XET=1 /root/miniconda3/bin/python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("adithyamurali/gripper_descriptions",repo_type="dataset",revision="19a03c00d19aeaf052d0f6801f0041982d676e8a",local_dir="gripper_descriptions",allow_patterns=["*robotiq_2f_85/*","*.py","*.yaml"])
snapshot_download("adithyamurali/GraspGenXModel",revision="7c834043c11a11417e31d6d5ea9355801e40a2c1",local_dir="graspgenx_checkpoints")
PY
