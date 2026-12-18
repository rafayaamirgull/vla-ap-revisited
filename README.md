# UR5e tabletop RGB-D sandbox

This project runs a UR5e with a Robotiq 2F-85 gripper and a side-mounted RealSense D435i in MuJoCo. The camera looks along the gripper approach axis. A red cube and two or three HomebrewedDB objects appear on the table with their original colors.

[OP3DSG GPU commands and results](#run-op3dsg-on-a-wrist-scan)

## Preview

<p align="center">
  <img src="docs/images/tabletop_seed1_overview.png" width="760" alt="Seed 1 MuJoCo scene with UR5e, gripper, RealSense, cube, and three HomebrewedDB objects">
</p>
<p align="center"><sub>Seed 1 tabletop scene · cube plus three HomebrewedDB objects</sub></p>

<p align="center">
  <a href="docs/images/tabletop_seed1_alternate.png"><img src="docs/images/tabletop_seed1_alternate.png" width="250" alt="Second view of the same seed 1 tabletop scene"></a>
  <a href="docs/images/eye_in_hand_seed1_rgb.png"><img src="docs/images/eye_in_hand_seed1_rgb.png" width="250" alt="Seed 1 RGB frame from the wrist-mounted RealSense D435i"></a>
  <a href="docs/images/ur5e_camera_mount_seed1.png"><img src="docs/images/ur5e_camera_mount_seed1.png" width="250" alt="Seed 1 close-up of the RealSense mount beside the gripper"></a>
</p>
<p align="center"><sub>Second angle · wrist RGB · RealSense and gripper mount, all from seed 1</sub></p>

Object choice and placement are repeatable with a seed. The RealSense image is 640×480; the capture script also saves metric depth for every pixel.

## Layout

- `examples/ur5e_eye_in_hand/` — scene builder, interactive viewer, RGB-D capture, and optional ZMQ subscriber.
- `examples/open_vocab_pipeline/` — automatic VLM discovery or prompted YOLO-World detection, followed by SAM2 Tiny masks.
- `examples/scene_graph/` — metric back-projection, wrist-to-world transforms, CLIP embeddings, and instance relations.
- `examples/op3dsg/` — posed wrist scans, official OP3DSG integration, and a graph export for manipulation planning.
- `examples/action_primitives/` — Jacobian IK grasp, place, tabletop push, and drawer actions with simulated contact checks.
- `examples/action_graph/` — Qwen3-VL planning, verified IK demonstrations and experimental SmolVLA control.
- `examples/maniskill3/` — a separate ManiSkill PickCube experiment.
- `thirdparty/mujoco_menagerie/` — only the UR5e, 2F-85, and D435i model assets used here.
- `thirdparty/maniskill3/` — ManiSkill 3.0.1 package source and bundled assets.
- `docs/images/` — tabletop scenes, camera views, perception results, and fused graphs.
- `videos/ms3_benchmark/` — existing ManiSkill benchmark recordings.

The Docker image has separate Python environments: `/root/miniconda3/bin/python` for MuJoCo and `/root/miniconda3/envs/maniskill/bin/python` for ManiSkill 3.0.1. The ManiSkill example can load the source copy under `thirdparty/maniskill3` through `PYTHONPATH`.

## Run the UR5e scene

Start from this directory. The HomebrewedDB mount is read-only:

```bash
HB_ROOT='/media/rafay/Windows-SSD1/other/data/open_source/HB_HomebrewedDB_TUM'
XAUTH_FILE="${XAUTHORITY:-$HOME/.Xauthority}"
docker run -it --rm --name vla_scenegraph_env --gpus all --ipc=host --network=host \
  -e DISPLAY="$DISPLAY" -e XAUTHORITY=/tmp/.Xauthority \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display \
  -v /tmp/.X11-unix:/tmp/.X11-unix -v "$XAUTH_FILE":/tmp/.Xauthority:ro \
  -v "$PWD":/workspace -v "$HB_ROOT":/datasets/homebrewed:ro \
  -w /workspace -d vla_scenegraph_env:v01
```

The Xauthority mount lets the container authenticate to the host X server for MuJoCo rendering. Drive mount names can change; update `HB_ROOT` and verify that `hb_models/models/models_info.json` exists beneath it. An empty directory produces the cube-only scene.

With the container running, open the scene or the live camera view:

```bash
docker exec -it vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/ur5e_eye_in_hand/view.py --camera overview
docker exec -it vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/ur5e_eye_in_hand/view.py --camera wrist --seed 1 --hb-count 3 --with-drawer
```

Capture one 640×480 RGB-D frame:

```bash
docker exec vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/ur5e_eye_in_hand/run.py --frames 1 --seed 1 --hb-count 3
```

The viewer and capture start with the wrist tilted about 22° from vertical
to show the sides of tabletop objects. Add `--rest-pose top-down` to compare
the overhead framing or reproduce the perception example below.

<p align="center">
  <a href="docs/images/wrist_drawer_top_down.png"><img src="docs/images/wrist_drawer_top_down.png" width="310" alt="Overhead wrist view with the hippo outside the image and the box clipped at the right edge"></a>
  <a href="docs/images/wrist_drawer_oblique.png"><img src="docs/images/wrist_drawer_oblique.png" width="310" alt="Angled wrist view showing the cube, frog, hippo, box, and drawer handle"></a>
</p>
<p align="center"><sub>Seed 1 drawer scene from the overhead pose (left) and the new oblique rest pose (right).</sub></p>

Generated frames and converted object meshes go under `outputs/`; this directory is disposable and can be regenerated from the read-only dataset. See [the example guide](examples/ur5e_eye_in_hand/README.md) for gripper controls, camera close-ups, and ZMQ streaming.

## Detect and segment objects in wrist frames

Omit `--prompts` to let a local VLM name and locate visible objects. The [discovery guide](examples/open_vocab_pipeline/README.md) covers setup and output scores. The examples below use explicit YOLO-World prompts for the reproducible baseline.

### Example output

These results use the same seed 1 wrist frame and the prompts `red cube`, `green rabbit`, `green frog`, `toy cow`, `toy hippopotamus`, and `cardboard box`. CLIP ViT-B/32 encodes prompt text for YOLO-World. The boxes show four retained proposals and their raw detector scores; a gripper proposal was filtered. The animal names are prompt-conditioned candidates, not verified object identities.

**YOLO-World: prompted detections**

<p align="center"><a href="docs/images/open_vocab_yolo_world_seed1.png"><img src="docs/images/open_vocab_yolo_world_seed1.png" width="640" alt="Seed 1 wrist RGB frame with four retained YOLO-World boxes, candidate labels, and precise scores"></a></p>

**SAM2 Tiny: masks from the detected boxes**

<p align="center"><a href="docs/images/open_vocab_sam2_seed1.png"><img src="docs/images/open_vocab_sam2_seed1.png" width="640" alt="The same seed 1 wrist frame with four SAM2 Tiny instance masks"></a></p>

**CLIP: a separate crop-to-text comparison**

<p align="center"><a href="docs/images/open_vocab_clip_seed1.png"><img src="docs/images/open_vocab_clip_seed1.png" width="960" alt="Four masked instance crops and their CLIP ViT-B/32 cosine similarities to six seed 1 prompts"></a></p>

The heatmap compares depth-consistent SAM2 instance crops with the same six prompts. It is a separate diagnostic, not YOLO-World confidence or a calibrated probability. For example, the `green frog` candidate scores almost equally against `green rabbit` and `green frog` in CLIP.

### Run it yourself

After capturing a frame, install the perception dependencies and run YOLO-World with text prompts followed by SAM2 Tiny box-prompted segmentation:

```bash
docker exec vla_scenegraph_env /root/miniconda3/bin/pip install \
  -r /workspace/examples/open_vocab_pipeline/requirements.txt
docker exec -it vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/open_vocab_pipeline/run.py \
  --prompts "red cube, green rabbit, green frog, toy cow, toy hippopotamus, cardboard box" \
  --confidence 0.003 --output-dir /workspace/outputs/seed1_perception
```

See [the open-vocabulary example guide](examples/open_vocab_pipeline/README.md) for saved-frame, directory, and live ZMQ modes, plus the mask and JSON outputs.

## Run OP3DSG on a wrist scan

OP3DSG tags and segments objects and parts in nine posed wrist RGB-D views of a stationary scene. It fuses those observations into world-frame point clouds and links detected parts to their parent objects. The graph export includes each node's center, pairwise distances, and the evidence behind each relation.

### Latest GPU result

<p align="center"><a href="docs/images/op3dsg_wrist_overlays_seed1.png"><img src="docs/images/op3dsg_wrist_overlays_seed1.png" width="1000" alt="The same wrist view with OP3DSG's cube detection on the left and drawer handle detection on the right"></a></p>
<p align="center"><sub>Seed 1 · object and part overlays from wrist view 5 of 9.</sub></p>

<p align="center"><a href="docs/images/op3dsg_fused_graph_seed1.png"><img src="docs/images/op3dsg_fused_graph_seed1.png" width="1000" alt="Fused world-frame points and the OP3DSG graph, with box and cabinet connected by with and near relations and the cabinet linked to the handle"></a></p>
<p align="center"><sub>The fused cabinet has a handle part. OP3DSG proposes <code>with</code> and <code>near</code> in both directions between the two objects.</sub></p>

On the RTX 3060, the part pass fused two object nodes and one part node. OP3DSG labeled the drawer fixture `cabinet` and the red cube `box` in the fused graph. The three HomebrewedDB objects were absent from the graph.

### Capture and export nine views

Start the [MuJoCo container](#run-the-ur5e-scene) from the repository root. Set up the [OP3DSG checkout and Conda environment](examples/op3dsg/README.md#run-the-official-backend) and prepare the [6 GB GPU checkpoints](examples/op3dsg/README.md#gpu-memory-on-the-6-gb-rtx-3060) once. Run the following blocks in the same Bash shell. The capture starts at the angled wrist pose. For a cube and drawer scene without HomebrewedDB, replace `--hb-count 3` with `--cube-only`.

```bash
BASE=outputs/op3dsg
STAMP=$(date +%Y%m%d_%H%M%S)
CAP="$BASE/wrist_$STAMP"
SCAN="$BASE/tabletop_$STAMP"
OUT="$BASE/upstream"
OP="/workspace/$BASE/OP3DSG"

docker exec -e MUJOCO_GL=glfw vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/op3dsg/capture_wrist.py --seed 1 --hb-count 3 --with-drawer \
  --output-dir "/workspace/$CAP"
docker exec vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/op3dsg/export_rgbd.py \
  --capture-dir "/workspace/$CAP" --output-dir "/workspace/$SCAN"
```

### Run the GPU backend and watch detections

The first pass identifies objects automatically. The second uses those object labels to select candidate part names and fuses the parts it finds. Both passes run locally without text prompts or an API key.

```bash
run_op3dsg() {
  docker exec -e OMP_NUM_THREADS=6 -e MKL_NUM_THREADS=6 -e PYTHONHASHSEED=0 \
    vla_scenegraph_env /root/miniconda3/envs/op3dsg/bin/python \
    /workspace/examples/op3dsg/run_backend.py prior \
    --op3dsg-root "$OP" --input-dir "/workspace/$SCAN" --output-root "/workspace/$OUT" \
    --min-detections 2 --device cuda --sam-amp \
    --sam-vit-b "$OP/checkpoints/sam_vit_b_01ec64.pth" \
    --ram-checkpoint "$OP/checkpoints/ram_swin_large_14m_inference.pth" "$@"
}

RESULT="$OUT/${SCAN##*/}"
run_op3dsg --run-name tabletop_gpu
```

Once the first pass finishes, start the part pass and open the desktop viewer. It needs Tkinter on the host. The viewer follows the latest processed view, lets you step through earlier ones, and shows the fused object-to-part links when the graph is ready.

```bash
PART_RUN="$RESULT/tabletop_gpu_parts"
run_op3dsg --run-name tabletop_gpu_parts \
  --part-vocabulary-from "/workspace/$RESULT/tabletop_gpu/scene_graph/initial_3d_scene_graph.json" &
backend_pid=$!
python3 examples/op3dsg/watch_run.py --scan-dir "$SCAN" --run-dir "$PART_RUN"
wait "$backend_pid"
```

For a headless run, execute just the `run_op3dsg` invocation with the trailing `&` removed.

### Inspect the fused graph

```bash
GRAPH="$PART_RUN/scene_graph"
docker exec vla_scenegraph_env /root/miniconda3/envs/op3dsg/bin/python \
  /workspace/examples/op3dsg/inspect_graph.py \
  --prior "/workspace/$GRAPH/initial_3d_scene_graph.json" \
  --output "/workspace/$GRAPH/manipulation_graph.json"
```

The part run saves per-view mask and box overlays under `object/gsa_vis_ram/` and `part/gsa_vis_ram/`, fused clouds under each branch's `pcd_saves/`, and graph JSON under `scene_graph/`. The current IK runner still uses the single-frame graph below. OP3DSG part centers can guide target selection, with contact, articulation, and reachability checked separately.

## Build a single-frame 3D scene graph

After a **fresh** RGB-D capture and detection run, build a world-frame graph from the saved masks and depth:

```bash
docker exec vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/scene_graph/run.py \
  --detections /workspace/outputs/seed1_perception/frame_0000_detections.json \
  --output-dir /workspace/outputs/seed1_graph
```

<p align="center"><a href="docs/images/scene_graph_seed1.png"><img src="docs/images/scene_graph_seed1.png" width="1000" alt="Seed 1 scene graph showing observed 3D surfaces, four on-table edges, directed pair relations with distances, and a between relation"></a></p>
<p align="center"><sub>Seed 1 · observed 3D surfaces, support edges, source-to-target directional relations and distances, and the planar <code>between</code> relation</sub></p>

The output includes per-instance 3D point clouds, observed bounds, a 512-value CLIP image embedding, prompt similarities, pairwise metric geometry, and spatial relations such as support, world-frame directions, and `between`. The graph checks RGB, depth, mask, and camera metadata fingerprints before projecting points. For `inside`, provide a calibrated container interior; the single wrist view cannot infer an unseen cavity reliably. Contact, attachment, occlusion, and action effects need additional evidence and are not asserted from this frame. See the [scene-graph guide](examples/scene_graph/README.md) for relation definitions, equations, output files, and limits, plus how the [EmbodimentSemantic benchmark](https://huggingface.co/datasets/SemVLA/EmbodimentSemantic) could be used for comparison.

## Run Phase 2 action primitives

<p align="center"><a href="docs/images/ur5e_frog_push.gif"><img src="docs/images/ur5e_frog_push.gif" width="1000" alt="UR5e pushes a green toy frog across the table, with the wrist camera and live scene graph alongside the MuJoCo overview"></a></p>
<p align="center"><sub>Seed 1 · The UR5e pushes the frog about 20 cm. The live graph updates its position and spatial relations.</sub></p>

The UR5e now has contact-checked Jacobian IK actions for grasping, placing, or pushing a graph node, plus pulling and closing an optional sliding drawer. Start with the repeatable cube and drawer fixtures:

```bash
docker exec vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/action_primitives/run.py --action grasp-place
docker exec vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/action_primitives/run.py --action pull-push \
  --output-dir /workspace/outputs/action_primitives/drawer_demo
```

The first demo labels its cube bounds as simulator fixture data. The [action-primitives guide](examples/action_primitives/README.md) shows the complete route from a fresh wrist RGB-D capture through YOLO-World, SAM2, and the 3D scene graph to `grasp(node_id)`. It also explains world-frame target regions, outcome files, and current limits.

Larger seed-1 objects exceed the current top-down 2F-85 grasp width. The guide includes tested `--action push` commands and a separate absolute world target for each seed-1 object. Capture a random HomebrewedDB scene once and keep its RGB-D, detection report, and graph paired: action replay reads the saved seed and object-count mode automatically. Repeated action runs receive a new numbered output directory so earlier videos remain available.

To **watch** the pick and the changing graph, add `--visualize`. The window shows a MuJoCo overview, the wrist camera, and live object relations; it also saves an MP4. `--native-viewer` opens a second, mouse-controlled 3D MuJoCo window. Add `--perception-checkpoints` to run discovery, SAM2, and the observed scene-graph pipeline on frames saved before and after the action. This repeatable cube example uses explicit prompts:

```bash
docker exec -it vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/action_primitives/run.py --action grasp-place \
  --visualize --perception-checkpoints \
  --prompts 'red cube, robot gripper, table' \
  --output-dir /workspace/outputs/action_primitives/live_pick
```

The live graph reads simulator poses and contacts and is labeled **simulator state**. The checkpoint graphs come from wrist RGB-D perception. The held cube can be outside the wrist camera's usable view even while the live graph shows it in the gripper; the guide explains this distinction and the saved files.

## Generate an action graph with Qwen3-VL

After building the [single-frame graph](#build-a-single-frame-3d-scene-graph), give the planner a goal. It loads the matching wrist image from the detection report, verifies the RGB fingerprint, and sends the image and a compact graph to [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) on CUDA with 4-bit NF4 weights. Use `--planner qwen2.5` to compare with the original 3B planner.

```bash
docker exec vla_scenegraph_env /root/miniconda3/bin/python -m pip install \
  -r /workspace/examples/open_vocab_pipeline/requirements-discovery.txt
docker exec vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/action_graph/run.py \
  --scene-graph /workspace/outputs/seed1_graph/frame_0000_scene_graph.json \
  --goal "Pick up the red cube and place it at world XY [0.30, 0.40] meters."
```

The planner prints each step and writes a directed sequence with preconditions and postconditions to `outputs/action_graph/plan_*/action_graph.json`. These are proposals for inspection. Physical execution and contact checks belong to the action primitives. The [action graph guide](examples/action_graph/README.md) includes the OP3DSG drawer example, prompt preview, and validation rules.

### Describe an outcome and watch the robot

You can describe the desired result without naming a primitive, supplying coordinates or finding a scene ID. Qwen interprets the request, checks its proposed actions and matches object descriptions against the wrist image and scene graph. The geometry solver computes destinations and the UR5e controller executes the validated sequence in one MuJoCo simulation.

```bash
docker exec -it vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/action_graph/run.py \
  --scene-graph /workspace/outputs/seed1_graph/frame_0000_scene_graph.json \
  --goal "The little red block belongs beside the hippo." \
  --visualize
```

Try changing just `--goal` on this seed-1 scene.

| Request | Expected behavior |
| --- | --- |
| "Can you keep the smallest object in your hand?" | Identify the smallest observed object and hold it |
| "Pick up the red cube and hold it for 10 seconds." | Lift the cube, then maintain grip for 10 simulated seconds with a live countdown |
| "I want the red thing in the middle of the table." | Find a clear place near the center |
| "Slide the red block 12 cm forward without lifting it." | Push along world +Y |
| "Do not move the red cube." | Abstain and leave the scene alone |

Omit `--visualize` to inspect the proposed actions first. The model can misunderstand a request. Unrecognized plans and failed checks stop execution. [Planner and simulation details](examples/action_graph/README.md#how-the-planner-works)

Add `--graspgen` to a wrist-scene command to have [GraspGen-X propose Robotiq 2F-85 grasps](examples/action_graph/README.md#graspgen-x) from masked depth. Run `docker exec vla_scenegraph_env bash /workspace/examples/action_graph/setup_graspgen.sh` once per container. For basket sorting, include both `--baskets` and `--scene-graph`. MuJoCo rehearses the deposits before the viewer opens.

For a [timed hold](examples/action_graph/README.md#timed-holds), change the duration to `1 minute` or `10 minutes`. The timer starts after the lift succeeds. The robot keeps its grip when the timer expires.

### Sort objects into three baskets

The UR5e can sort into open red, yellow and green baskets on a separate table beside its base. This example starts a repeatable scene with a red cube, a small blue tissue box and, when HomebrewedDB is mounted, the green rabbit.

```bash
docker exec -it vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/action_graph/run.py --baskets \
  --goal "Put all non living objects in the yellow basket" --visualize
```

Try “Place the red cube in the red basket” or “Put the tissue box in the green bucket”. To use your own detected objects instead of the example inventory, add `--scene-graph /workspace/outputs/seed1_graph/frame_0000_scene_graph.json`. [Sorting assumptions, limits and viewer commands](examples/action_graph/README.md#basket-sorting)

### Train and test the learned controller

The default `--visualize` run uses inverse kinematics (IK). Add `--collect-demo` to record a verified trajectory for [SmolVLA training and evaluation](examples/action_graph/README.md#smolvla-training-and-evaluation). The experimental policy takes the wrist RGB image, measured arm and finger joints, and the current graph subgoal. It predicts 10 steps of seven controls each. MuJoCo checks the result before advancing to another subgoal. Training requires UR5e demonstrations.

A requested effect can be clear even when the controller cannot execute it. On seed 1, “push the green rabbit to the upper left corner” requires motion along both axes. “Place the green rabbit on the red cube” exceeds the top-down gripper opening in both directions. The reverse request, [placing the red cube on the rabbit](examples/action_graph/README.md#stack-one-object-on-another), works with the rabbit’s simulated box collider. Inspect `desired_effects` and `reason` in the saved plan when execution stops.

### Remove an object from the table

To push a large object over the edge with the closed gripper, try this seed-1 example.

```bash
docker exec -it vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/action_graph/run.py \
  --scene-graph /workspace/outputs/seed1_graph/frame_0000_scene_graph.json \
  --goal "find where is hippo and push it out of the table" \
  --visualize
```

In the tested run Qwen matched “hippo” to `object_00`. The simulator tested possible pushes on copies of the scene and selected the left edge. The live graph changed from `on table` to `on floor`. See [off-table removal](examples/action_graph/README.md#off-table-removal) for how the controller checks the result.

Run this command to watch the robot lift the cube, carry it past the near edge, and release it over the simulated floor.

```bash
docker exec -it vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/action_graph/run.py \
  --scene-graph /workspace/outputs/seed1_graph/frame_0000_scene_graph.json \
  --planner qwen2.5 --goal "Put the red cube out of the table" \
  --visualize
```

This example selects the original planner. On seed 1, Qwen3 disagreed with its own check about whether “out of the table” meant sliding or carrying, so it stopped. The live graph shows the cube going from `on table` to `held_by gripper` to `on floor`. The [removal checks](examples/action_graph/README.md#off-table-removal) use MuJoCo contacts and bounds.

### Inspect a run

The same `--visualize` flag works for explicit world coordinates. It shows the robot overview, wrist RGB feed and live graph derived from MuJoCo poses and contacts. Look in the printed plan directory for `action_graph.json`, `simulation/action_visualization.mp4`, `simulation/action_result.json` and the per-step checkpoints. See the [primitive runner](examples/action_primitives/README.md) for the separate interactive 3D viewer.

## Run the ManiSkill example

The bounded smoke check uses the ManiSkill environment and the vendored source:

```bash
docker exec -e PYTHONPATH=/workspace/thirdparty/maniskill3 vla_scenegraph_env \
  /root/miniconda3/envs/maniskill/bin/python \
  /workspace/examples/maniskill3/parallel_in_single_scene.py --num-envs 2 --steps 2
```

Add `--render --steps 0` for the interactive viewer. See [the ManiSkill example guide](examples/maniskill3/README.md).
