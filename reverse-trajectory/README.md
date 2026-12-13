# reverse-trajectory

Train a reverse dexterous grasping policy on ShadowHand (24-DoF, free palm) in [ManiSkill 3](https://github.com/haosulab/ManiSkill) / SAPIEN. Episodes start on a DexGraspNet grasp and learn to retract smoothly without collision; reversing the collected rollouts produces collision-free approach-and-grasp trajectories.

**Released Dataset:** [`fffffq00/DexGS` on HuggingFace](https://huggingface.co/datasets/fffffq00/DexGS) — 5.19M filtered trajectories across all 5,355 DexGraspNet objects (`69.76 GB`).

## Structure

```text
reverse-trajectory/
├── src/              tasks, robots (ShadowHand), models, training, rollout, utils
├── scripts/          train.py, convert_dgn.py, collect.py, collect_dgn.sh, filter.py, replay.py
├── checkpoints/      pretrained MLP checkpoint (mlp_reverse_grasp/{ckpt.pt,config.toml})
└── demo/             32 bundled DexGraspNet demo objects (grasps + meshes)
```

## Install

Requires Python 3.12 (tested with `mani-skill 3.0.1`, `sapien 3.0.3`, `torch 2.8+`).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python -e .
```

---

## 1. Training

### Prepare Data
- **Quick start**: `demo/` ships 32 ready-to-run objects and is used by default.
- **Full DexGraspNet**: Official [DexGraspNet](https://github.com/PKU-EPIC/DexGraspNet) distributes grasps as 5,355 per-object `.npy` pickle files (palm-frame Euler angles + 22 MuJoCo-convention joints) alongside `meshdata/<object_code>/coacd/decomposed.obj`. Run `convert_dgn.py` once to convert poses/joint signs to our ShadowHand URDF convention (forearm-frame 6D rotation + 24 joints) and pack them into a single `.pt` file (~0.5 s load instead of scanning 5,355 `.npy` files on every worker launch):

```bash
python scripts/convert_dgn.py \
    --npy-dir /path/to/dexgraspnet \
    --output /path/to/dexgraspnet_shadow.pt
```

Then pass `--env.data-path` and `--env.obj-dir` to `train.py`.

### Train

```bash
# Reference MLP configuration (shared residual backbone + LayerNorm + ELU; run --help for all options)
# wandb runs offline by default; pass `--wandb.mode online` to upload logs.
python scripts/train.py --model mlp --mlp-shared-backbone --mlp-norm layernorm --mlp-activation ELU --mlp-residual \
    --cudagraphs --num-train-envs 1024 --device-id 0 \
    --env.data-path /path/to/dexgraspnet_shadow.pt --env.obj-dir /path/to/meshdata
```

---

## 2. Reverse Trajectory Dataset, Collection & Filtering

### Download Released Dataset
The full pre-collected and filtered dataset (`5,355` objects, `5,188,573` episodes, `683.6M` frames, `69.76 GB`) is hosted on HuggingFace at [`fffffq00/DexGS`](https://huggingface.co/datasets/fffffq00/DexGS) (`0000_0099/` unpacked for browsing + 53 zero-compression `.zip` archives):

```bash
hf download fffffq00/DexGS --repo-type dataset --local-dir datasets
(cd datasets && for z in *.zip; do unzip -q "$z"; done)
```

### Collect
Rollouts are saved as zstd-compressed HDF5 files (`metadata.json` in the output directory records shared joint order, pose layout, and conventions). A pretrained MLP checkpoint is bundled at `checkpoints/mlp_reverse_grasp/ckpt.pt`.

> **Note:** Saved trajectories are in **reverse** order (grasp at `t = 0` → open-hand retreat), not forward order. When reversing them (`[::-1]`) for forward grasping, we recommend starting from hand-to-object distance **`<= 0.8 m`** (trimming the far `0.8–1.0 m` tail), as the tail near `1.0 m` may still contain minor in-place wrist rotation / idling noise. On the released dataset, `<= 0.8 m` yields `518.2M` frames (`75.8%`) with a bell-shaped length distribution (mean `99.9 ± 33.0`, `p10/p50/p90/p99 = 58 / 97 / 146 / 181`, only `0.16%` at `200`).

```bash
# Selected objects: --grasp-start/--grasp-end slice grasp rows [start, end) per object (omit --grasp-end for all)
python scripts/collect.py \
    --checkpoint checkpoints/mlp_reverse_grasp/ckpt.pt \
    --data-path /path/to/dexgraspnet_shadow.pt --obj-dir /path/to/meshdata \
    --objects "core-bottle-.*,core-mug-.*" \
    --grasp-start 0 --grasp-end 10 --rollouts 4 --num-envs 256 --device-id 0

# Whole-dataset resumable collection: <start_obj> <end_obj> <gpu_id> [split]
# Slices object indices [start_obj, end_obj) in the .pt table; append `split` for 100-object folders
DATA=/path/to/dexgraspnet_shadow.pt OBJS=/path/to/meshdata \
    bash scripts/collect_dgn.sh 0 1000 0 split
```

### Filter
Applies safety (`max_force <= 10 N`, `!fail`), first-goal reachability, displacement trim (`<= 1.0 m`), trailing stationary-frame removal (`dp < 1 mm/step`, keeping 5 margin frames; disable with `--no-trim-still-tail`), and global sequence-length percentile filtering (`p0.1–p99.9`) across all subdirectories:

```bash
# Dry-run statistics
python scripts/filter.py --input-dir datasets --dry-run

# Filter into a new directory, or overwrite atomically in place
python scripts/filter.py --input-dir datasets --output-dir datasets_filtered
python scripts/filter.py --input-dir datasets --in-place
```

---

## 3. Tools

### Forward / Reverse Trajectory Visualization
Pure kinematic SAPIEN replay (no physics stepping) with a per-frame contact-force and state HUD:

```bash
python scripts/replay.py \
    --h5-path datasets/0000_0099/<file>.h5 --episode 0 --direction forward \
    --data-path /path/to/dexgraspnet_shadow.pt --obj-dir /path/to/meshdata
```

### Reading Episodes & Gym API

```python
from src.rollout.storage import read_episode
ep = read_episode("datasets/0000_0099/<file>.h5", 0)
```

```python
import gymnasium as gym
import src.tasks  # registers "ReverseGrasp-v1"

env = gym.make("ReverseGrasp-v1", robot_uids="shadowhand",
               control_mode="pd_joint_delta_root_vel", obs_mode="state_dict", num_envs=8)
```

## License

Apache-2.0 — see repository root `LICENSE`.
