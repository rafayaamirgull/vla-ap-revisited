# Phase 2, part 2 · Zero-shot action graphs

Describe the result you want in ordinary language. [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) selects objects and desired effects. The default controller uses inverse kinematics (IK). [SmolVLA](#smolvla-training-and-evaluation) provides a separate learned controller experiment.

## How the planner works

1. Python extracts a trailing hold duration and verifies the wrist RGB fingerprint. For a wrist graph with matching masks it also verifies each mask and measures the object's image bounds and median RGB. A detector label is a hypothesis. Seed 1 has two objects labeled “green frog.”
2. Qwen3 receives the image, request, object IDs, likely labels, image locations or world centers, and support or part links together. It proposes effects such as `push|object_01|upper_left`. For a single relative placement, a second question checks the requested relation without showing the first response. For removal, a second question must confirm the method. These checks use the same model and can still fail.
3. Python validates the IDs and expands the effects into a directed sequence of primitives. The geometry solver uses world-frame bounds from the full compact graph. For an unspecified `move`, it can try a push if both observed XY spans exceed 8.5 cm. Explicit carrying keeps the grasp requirement. An agreed `on` goal expands to `grasp → stack` when the object fits.
4. With `--visualize` or `--collect-demo`, MuJoCo checks the original capture and runs the plan in one continuous scene. The controller checks contacts and outcomes at each step. Table-area goals can shift to nearby free space using simulator collision bounds. Further interactions with an already moved object use its updated simulator bounds. This feedback comes from simulator state. The planner does not automatically rebuild perception or rewrite a failed plan.

Use `--planner qwen2.5` for the previous [Qwen2.5-VL-3B planner](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct). It interprets the task in text, then grounds each description using the image and graph.

## Setup

Use the [GPU container](../../README.md#run-the-ur5e-scene) with the repository mounted at `/workspace`. Install the shared Transformers, Accelerate, and bitsandbytes dependencies once per container.

```bash
docker exec vla_scenegraph_env /root/miniconda3/bin/python -m pip install \
  -r /workspace/examples/open_vocab_pipeline/requirements-discovery.txt
```

The first inference downloads about 8.9 GB for Qwen3 or 7.5 GB for Qwen2.5 under `outputs/action_graph/models/`. Transformers loads 4-bit NF4 weights on CUDA device 0. Qwen3 uses BF16 compute when supported, otherwise FP16. Run the perception and planning processes sequentially on a 6 GB GPU.

## GraspGen-X

[NVIDIA recommends GraspGen-X for the Robotiq 2F-85](https://github.com/NVlabs/GraspGen#readme). The [GraspGen-X](https://github.com/NVlabs/GraspGenX) worker uses the existing ManiSkill environment's CUDA PyTorch through a separate virtual environment. Run setup once per new container. Pinned source, model and gripper assets persist under `outputs/graspgen/` on the workspace mount.

```bash
docker exec vla_scenegraph_env bash /workspace/examples/action_graph/setup_graspgen.sh

docker exec -it vla_scenegraph_env /root/miniconda3/bin/python -u \
  /workspace/examples/action_graph/run.py \
  --scene-graph /workspace/outputs/seed1_graph/frame_0000_scene_graph.json \
  --graspgen --baskets --visualize \
  --goal "Place all non living objects in the yellow basket"
```

For a single lift, remove `--baskets` and use `--goal "Pick up the red cube"`. Replace `--visualize` with `--record` for headless replay. Omit both to save proposals without testing them. Omit `--graspgen` for the original geometric grasp planner.

1. Qwen chooses target IDs and actions. After releasing Qwen, the worker samples up to 128 grasps per target from the graph's companion world XYZ arrays. Keep the matching points, graph and RGB capture together. A repeated grasp or a push and grasp of the same object needs a fresh observation and is rejected.
2. The discriminator ranks poses. The adapter advances 136 mm along local Z from the gripper base to the pinch site and maps the closing axis from X to Y. The controller accepts approaches within about 20° of downward with the pinch site over 1 cm above the table.
3. UR5e IK tries candidates in score order on MuJoCo state copies. The lift must pass contact, target and neighboring-object checks. Basket sorting rehearses the full sequence up to eight times, excluding a failed transfer's grasp on retry. Only a successful rehearsal proceeds to replay. Selection uses simulator state and cannot guarantee real-world success or a globally optimal grasp.

Under `outputs/action_graph/plan_*/`, inspect `graspgen.log` for GPU inference, `grasps.npz` for world transforms and scores, and `a*_selection.json` for physics trials and failed transfers. The selected pinch transform is saved in `action_graph.json`. Check `simulation/action_result.json` for the actual outcome.

## One wrist frame

Use the [single-frame example](../../README.md#build-a-single-frame-3d-scene-graph) to make the input. The planner resolves the original RGB file through the graph's detection report. If the files have moved, pass `--image` explicitly. Both routes require the SHA-256 of decoded RGB pixels to match the graph.

```bash
docker exec vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/action_graph/run.py \
  --scene-graph /workspace/outputs/seed1_graph/frame_0000_scene_graph.json \
  --goal "Pick up the red cube and place it at world XY [0.30, 0.40] meters."
```

To watch a run without giving any coordinates, use the same graph with a desired outcome.

```bash
docker exec -it vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/action_graph/run.py \
  --scene-graph /workspace/outputs/seed1_graph/frame_0000_scene_graph.json \
  --goal "The little red block belongs beside the hippo." --visualize
```

Other examples include “I want the red thing in the middle of the table” and “Slide the red block 12 cm forward without lifting it”. Single-axis pushes need clearance behind the object and at the destination.

## Timed holds

```bash
docker exec -it vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/action_graph/run.py \
  --scene-graph /workspace/outputs/seed1_graph/frame_0000_scene_graph.json \
  --goal "Pick up the red cube and hold it for 10 seconds." \
  --visualize
```

End a single grasp request with a positive duration such as `10second`, `10 seconds`, `1 minute` or `the next 10 minutes`. The planner converts the duration to seconds and adds a separate `hold` node after `grasp`. Without a duration, the simulation ends after the verified lift.

The countdown starts after the lift. MuJoCo continues stepping with the actuator targets unchanged and checks both finger contacts every step. Loss of grip stops the action. The final state keeps the object in the gripper. Playback targets real time and can take longer on a slow renderer. The hold evidence in `simulation/action_result.json` includes the requested and elapsed simulation seconds and physics step count.

## Relative placement

For a single pick-and-place, try `Move the red cube beside the hippo`, `Put the red cube next to the hippo`, or `Place the red cube left of the hippo`. Right of is also supported. Use a single-frame wrist graph with observed world bounds and a table. For simulation replay use frame 0 and keep the original capture and dataset available.

Inspect `desired_effects`, `attempts[].response` and the compact scene to check IDs. The older planner reports `attempts[].grounding`. For seed 1 the hippo may appear as a CLIP alternative on a node labeled green frog.

The solver samples clear destinations based on object footprints. Left and right use world X. In front and behind use world +Y and −Y. Directional placements can be offset to shorten arm reach. “Beside” requires table contact, similar heights, and a nonoverlapping footprint gap of at most 8 cm. Table areas include center, left, right, near, far and the four corners. Upper left means −X and +Y in the workspace. A corner is centered one eighth of each table span from its edges, with a search radius of 7 cm along each axis. A single push must keep the other axis in that range. Relative displacements and explicit XY are in meters. Finite sampling can miss feasible destinations.

The live [MuJoCo controller](../action_primitives/README.md) requires a reproducible frame-0 capture and the original dataset. The dashboard, recording, checkpoints and execution report use the plan's `simulation/` subdirectory. A failed step stops the remaining sequence. Earlier motions are retained.

## Stack one object on another

```bash
docker exec -it vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/action_graph/run.py \
  --scene-graph /workspace/outputs/seed1_graph/frame_0000_scene_graph.json \
  --goal "find where is red cube and place it on green rabbit" --visualize
```

For a single wrist-scene stack, the IK controller first rehearses the grasp, lift, transfer, release and retreat on a copy of the simulation. It uses the support's collision bounds and checks vertical object contact, release, support contact with the table and stability over one simulated second. The live replay repeats the checks. The final graph should show `object_02 on object_01`. HomebrewedDB objects use box collision proxies, so the support is flatter than the visible mesh. This does not establish that the real toy can balance a cube.

The reverse request exceeds the fixed top-down gripper opening. Stacking is available in IK visualization only. SmolVLA demo collection and rollout still support grasp, table placement and push.

## Off-table removal

Use the [live removal commands](../../README.md#remove-an-object-from-the-table) with a frame-0 wrist graph.

**Push over an edge.** “Find where is hippo and push it out of the table” requests a single `push_off_table` action. The planner checks that the request calls for both sliding and leaving the table. Conflicting removal predictions stop execution.

The controller tests straight pushes toward the four world-axis edges in order of distance. Each trial runs on a copy of the current MuJoCo state using simulator collision bounds. It selects the first reachable push that makes gripper contact, leaves the entire target beyond the edge on the floor, and leaves each other object's final position within 1 cm of its start. The live replay repeats these checks. If no trial passes, the robot stays still. This action does not require the object to fit between the fingers.

**Carry and release.** “Put the red cube out of the table. throw it away” requests the same controlled drop as “Take the red cube off the table”. The simulation has no throwing motion or disposal bin.

The planner accepts `grasp` followed by `release_off_table` for the same object. The controller derives the release point from the observed footprint and the near table edge, leaving space for the robot stand. It checks reachability, both finger contacts, and drop-zone clearance before opening. The final graph must show floor contact, no table or finger-pad contact, and the entire collision box past the near edge. The checks use simulator state. Ordinary placement and push destinations must still be on the table.

## OP3DSG object and part graph

After the [multiview example](../../README.md#run-op3dsg-on-a-wrist-scan), use the same host shell where `GRAPH` and `SCAN` were defined. Choose a wrist view that shows the relevant part. The exported manipulation graph lacks a per-image fingerprint, so the caller supplies the matching scan view. The output records this pairing as `user_supplied_scan_view`.

```bash
docker exec vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/action_graph/run.py \
  --scene-graph "/workspace/$GRAPH/manipulation_graph.json" \
  --image "/workspace/$SCAN/rgb/000004.png" \
  --goal "Open the closed drawer by pulling its handle, then close it again."
```

The planner retains part links, possible actions, and local box extents. A linked part can be proposed as a handle. The controller needs an independently verified handle identity, contact geometry, and slide axis. An OP3DSG part ID is scoped to the scan and has no automatic mapping to the MuJoCo drawer fixture.

## Read the result

Add `--prompt-only` to either command to resolve the image and print the initial model prompt without downloading or loading Qwen. The compact scene keeps labels, IDs, metric geometry, relevant semantic uncertainty, and relations. It omits CLIP vectors, raw clouds, and simulator object metadata. Coordinates are rounded to 0.1 mm. Relations follow source, predicate, target order, with two reference IDs for `between`.

Each invocation prints a fresh directory under `outputs/action_graph/` or the supplied `--output-dir`. It contains `prompt.txt` and, after inference, `action_graph.json`. The latter includes the compact scene, image fingerprint, goal, raw responses, validation errors, action nodes, and directed edges.

For a successful pick-and-place proposal, the first node's `held` postcondition satisfies the second node's `held` precondition for the same object. Predicates refer to the current node's target and destination. The initial gripper is assumed empty.

| Primitive | Preconditions | Expected postconditions |
| --- | --- | --- |
| `grasp` | empty, reachable, fits_gripper | held |
| `hold` | held | held, duration_elapsed |
| `place` | held, destination_clear | empty, at_destination, supported |
| `stack` | held, support_clear | empty, on, stable |
| `release_off_table` | held, drop_zone_clear | empty, off_table |
| `push` | empty, supported, path_clear | empty, at_destination, supported |
| `push_off_table` | empty, supported, path_clear | empty, off_table |
| `pull` | empty, handle_verified, closed | empty, open |
| `push_drawer` | empty, handle_verified, open | empty, closed |

The validator checks target existence and type, predicate lists, gripper occupancy, drawer state transitions, and finite world XY destinations. It checks destination centers against known table bounds and rejects pushes shorter than 8 cm or off-axis by more than 3 cm. It rejects a grasp when both observed XY spans exceed 8.5 cm. For later pushes it assumes earlier moves reached their destinations.

- `proposed` means the sequence passed those checks. Review the goal match, identity, free space, and reachability before using a proposal. Physical preconditions and outcomes still require verification.
- `abstained` records a declined goal or a failed semantic check. The original planner also uses it for infeasible commands.
- `infeasible` saves Qwen3’s `desired_effects` and the validation failure in `reason` with no executable nodes.
- `invalid` records two failed responses, leaves the graph empty, and exits with a nonzero status. A single correction attempt includes the validation error and repeats the input constraints.

Run the model-free checks with the simulation Python.

```bash
docker exec vla_scenegraph_env /root/miniconda3/bin/python \
  -m unittest discover -s /workspace/examples/action_graph
```

## SmolVLA training and evaluation

The [SmolVLA base policy](https://huggingface.co/lerobot/smolvla_base) ships with a six-value robot configuration. This experiment loads its pretrained weights strictly and adapts the padded inputs and outputs to one wrist camera, six UR5e joints and one Robotiq driver. The [LeRobot guide](https://huggingface.co/docs/lerobot/main/smolvla) describes fine-tuning with robot demonstrations. Here the teacher is the contact-checked IK controller.

### Collect a verified trajectory

Run this from the repository root. Add `--visualize` to watch. With only `--collect-demo`, the simulator still needs a working OpenGL display.

```bash
docker exec vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/action_graph/run.py \
  --scene-graph /workspace/outputs/seed1_graph/frame_0000_scene_graph.json \
  --goal "The little red block belongs beside the hippo." --collect-demo
```

Only successful `grasp`, `place` and `push` sequences save `simulation/demo.npz`. Capture multiple layouts, objects and goals. Split training and evaluation by scene seed so nearly identical frames do not leak across splits.

At 10 Hz the recorder pairs a 256×192 RGB frame, six measured joint angles and the left finger driver angle with the next six servo setpoints and a gripper closure command scaled to [0,1]. Each sample also records simulation time, action node ID and an instruction with the graph target and relevant destination. For training, the six arm targets become offsets from the measured angles at that sample. The gripper command stays absolute. Chunks end at the subgoal boundary, and padding is masked out of the loss.

### Train an action expert

Install LeRobot in a separate environment inside the GPU container. This keeps the planner's Transformers and GUI dependencies intact. Repeat the setup after recreating a container started with `--rm`. Weights, demonstrations and checkpoints persist under the mounted `/workspace/outputs/action_graph`.

```bash
docker exec vla_scenegraph_env /root/miniconda3/bin/python \
  -m venv --system-site-packages /opt/graph-vla
docker exec vla_scenegraph_env /opt/graph-vla/bin/python -m pip install \
  'lerobot[smolvla]==0.5.1' 'torch==2.9.1' 'torchvision==0.24.1'
```

Use the plan directory printed by the collection command for `PLAN`. Run planning, training and evaluation sequentially on a 6 GB GPU.

```bash
PLAN=/workspace/outputs/action_graph/plan_REPLACE_ME
docker exec vla_scenegraph_env /opt/graph-vla/bin/python \
  /workspace/examples/action_graph/smolvla.py train \
  --demos "$PLAN/simulation/demo.npz" --steps 50
```

Supply more demo paths after `--demos` for a larger run. The script fits normalization statistics on these training trajectories, freezes the visual-language backbone and optimizes the action expert and projections. A fresh directory contains `training.json`, `expert.safetensors` and a predicted `training_sample.npy`. This short run tests the pipeline. Loss on sampled training windows cannot establish manipulation success.

### Compare predictions on held-out demonstrations

Collect a different scene with the same procedure. Use its demo path for `TEST_DEMO` and the training output for `CHECKPOINT`.

```bash
TEST_DEMO=/workspace/outputs/action_graph/plan_OTHER_SCENE/simulation/demo.npz
CHECKPOINT=/workspace/outputs/action_graph/smolvla_REPLACE_ME
docker exec vla_scenegraph_env /opt/graph-vla/bin/python \
  /workspace/examples/action_graph/smolvla.py evaluate \
  --checkpoints "$CHECKPOINT" --demos "$TEST_DEMO"
```

Pass several checkpoint directories after `--checkpoints` to compare them with the same random seed. Each evaluation window starts from recorded data. Evaluation scores the first five predictions, shortening windows at subgoal boundaries so that every recorded target is counted once. `evaluation_*/metrics.json` reports mean absolute error for arm offsets (radians) and raw gripper commands (fractions of full closure). The zero-offset reference predicts no arm motion. The script rejects a training path passed as an evaluation path. Keep scenes separate yourself if copying or regenerating datasets. Only a closed-loop rollout tests whether the robot completes the action.

### Evaluate learned actions in simulation

Use the checkpoint directory printed by training. Choose a proposed wrist plan for evaluation. Reusing the teaching plan only tests the integration.

```bash
CHECKPOINT=/workspace/outputs/action_graph/smolvla_REPLACE_ME
docker exec -it vla_scenegraph_env /opt/graph-vla/bin/python \
  /workspace/examples/action_graph/smolvla.py rollout \
  --checkpoint "$CHECKPOINT" --plan "$PLAN/action_graph.json" \
  --max-chunks 30 --visualize
```

The simulator rechecks the plan against its source graph. The policy predicts 10×7 values from the current wrist RGB, measured joints and subgoal. It applies the first five commands at 100 ms intervals and then observes again. This is a simulation clock. GPU inference can make playback slower. Evaluation stops on excessive joint commands, loss of the target to the floor or an unmet subgoal at the chunk limit. The next node starts only after the current node passes the simulator's contact and geometry checks. A failed trial exits with a nonzero status. There is no automatic IK fallback.

The optional native MuJoCo viewer shows the learned rollout. The plan's `rollout_*/` directory contains the three-panel recording, live simulator graph, checkpoints, `policy_trace.json` and `action_result.json`. The trace records each observation's joint state, predicted chunk and applied command count. Treat simulator contacts and poses as evaluation evidence. The policy does not infer a new semantic scene graph after each motion.

### What the laptop experiment verified

On an RTX 3060 Laptop GPU, the seed-1 request “The little red block belongs beside the hippo” produced `grasp(object_02) → place(object_02)`. IK lifted the cube 16 cm. The final simulator graph added `object_02 next_to object_00` and restored `object_02 on table`. That run yielded 163 training samples.

Two SmolVLA runs used that one demonstration, random seed 0, learning rate 0.0001 and a batch size of one. A separate 73-sample cube-only grasp tested a change in clutter with a similar starting pose. The last column uses closed-loop simulation in the original teaching scene.

| Training steps | Arm mean absolute error (rad) | Gripper mean absolute error | Closed-loop result |
| --- | ---: | ---: | --- |
| 50 | 0.0289 | 0.480 | Stopped on a 0.211 rad offset above the 0.20 rad step limit |
| 200 | 0.0228 | 0.221 | No grasp in 30 chunks. The closest recorded pinch point was 13.2 cm from the cube center |

The zero-offset arm reference scored 0.0236 rad. Replaying the recorded teacher commands through the same servos successfully moved the cube. Neither learned checkpoint completed the task. These measurements establish that collection, training and evaluation run on this GPU. Evaluating a useful policy will require varied demonstrations and independent test scenes.

## Basket sorting

Use the [sorting example](../../README.md#sort-objects-into-three-baskets) for a repeatable group task. To sort from a saved frame-0 wrist graph, run this command.

```bash
docker exec -it vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/action_graph/run.py --baskets \
  --scene-graph /workspace/outputs/seed1_graph/frame_0000_scene_graph.json \
  --goal "Place the red cube in the red basket" --visualize
```

The standalone example uses simulator labels and geometry. With a saved graph the planner uses the detected inventory and original wrist image. The side table can be outside the wrist view. Its basket positions come from calibrated simulation geometry and appear in `scene.baskets` in the saved plan. Add `--baskets` to the capture or viewer commands to include the side table from the start.

```bash
docker exec -it vla_scenegraph_env /root/miniconda3/bin/python \
  /workspace/examples/ur5e_eye_in_hand/view.py --baskets --seed 1 --hb-count 3
```

Qwen3 selects object and basket IDs from the request and image. For category requests the prompt treats animal figures as the living animals they depict. Inspect the proposed pairs without `--visualize` first if the category is ambiguous. Use `--record` instead of `--visualize` to save a video without opening a window.

Each pair expands into `grasp → deposit`. The current IK controller supports two separate landing slots per basket. It rehearses the entire sequence on a copy of the scene before live execution. A failed grasp or placement stops the batch. The live graph reports `inside` only after release when the object's collision bounds fit the interior and it contacts the basket bottom. After each deposit the controller checks all previous placements for another half second. Check `simulation/action_result.json` for the verified pairs.

Sorting uses Qwen3 and IK. The gripper still has an 8.5 cm opening. The example tissue box is deliberately small enough to grasp. A category request involving an oversized object may be rejected before any motion.

### Debug a sorting run

Each plan directory includes a timestamped `run.log`. It records the goal, input graph, labels, world centers, bounds, planner response, validation decisions and action graph. During sorting, look for the preview and live stages, body mapping, lift height, release coordinates, verified contents and error traces. Use `python -u` for unbuffered terminal output.

For seed 1, the cardboard box appears wider than the gripper in both world axes. The simulator's upright collision box measures 6.79 cm across its short side. The sorting controller uses that simulator geometry to rotate the wrist before grasping. It transfers the box first, rotates it into alignment with the basket and leaves the other side for the cube. The baskets have a 14.4 × 25.8 cm interior. This strategy depends on simulator geometry and does not infer a grasp pose from RGB alone.

```bash
docker exec -it vla_scenegraph_env /root/miniconda3/bin/python -u \
  /workspace/examples/action_graph/run.py \
  --scene-graph /workspace/outputs/seed1_graph/frame_0000_scene_graph.json \
  --baskets --goal "Place all non living objects in the yellow basket" --visualize
```
