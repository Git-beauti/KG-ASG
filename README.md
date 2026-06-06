# KG-ASG: Knowledge-Guided Adversarial Scenario Generation

KG-ASG is a cleaned, GitHub-ready version of our adversarial traffic scenario
generation code. It extends a CAT-compatible trajectory generator with a
Collision Expert, primary/support adversary assignment, rule and physical
constraints, and controller-conditioned closed-loop retry.

This release is organized to make the main entrypoints runnable from a fresh
checkout while avoiding large experiment artifacts. It includes five small
sample Waymo/MetaDrive scenarios under `sample_data/raw_scenes_5/`. Full
experiments require the full scenario set and model checkpoints.

## Visual overview

KG-ASG generates structured safety-critical scenarios where one primary
adversarial vehicle triggers the main conflict, while support vehicles shape
risk by restricting escape space without becoming uncontrolled extra colliders.

<p align="center">
  <img src="assets/figures/multicar_collision_modes.png" alt="KG-ASG multi-car adversarial collision modes" width="100%">
</p>

The figure above shows representative adversarial patterns produced by KG-ASG.
Green indicates the ego vehicle, red indicates the primary adversarial vehicle,
blue indicates a support vehicle, and gray indicates background traffic.

<p align="center">
  <img src="assets/figures/scene_type_stratification.png" alt="KG-ASG scenario-type stratification" width="100%">
</p>

KG-ASG is evaluated across typical traffic structures such as intersections,
road segments, highways, and roundabouts. The visualization highlights that the
same primary/support mechanism can express different risk geometries rather
than relying on one fixed collision template.

## Main entrypoints

```bash
python kg_asg_advgen.py     # open-loop adversarial scenario generation
python kg_asg_battle.py     # controller/planner closed-loop battle evaluation
python kg_asg_RLtrain.py    # adversarial RL training pipeline
```

The former CAT-specific filenames have been replaced by KG-ASG names. Internal
module names such as `advgen` and `metadrive` are kept stable because the
simulator and generator code depend on them.

## Quick smoke test

Use smoke tests first. They verify imports, bundled sample data, and expected
checkpoint locations without loading the large DenseTNT checkpoint or running
full experiments.

```bash
python kg_asg_advgen.py --smoke_test
python kg_asg_battle.py --smoke_test
python kg_asg_RLtrain.py --smoke_test
```

Expected result: each command prints `core imports are available`. It may also
report that `advgen/pretrained/densetnt.bin` is missing; that is normal for the
GitHub package.

## Environment

Create the simulator/generator environment:

```bash
conda env create -f environment.yaml
conda activate kg_asg
```

If your Collision Expert runs in a separate LLM environment, set:

```bash
export KG_ASG_COLLISION_EXPERT_PYTHON=/path/to/llm/env/bin/python
```

Otherwise KG-ASG will run the expert in the current Python environment when the
required `transformers/accelerate` dependencies are available.

## Required assets for full runs

The GitHub package intentionally excludes large files.

1. DenseTNT checkpoint:

```text
advgen/pretrained/densetnt.bin
```

2. Optional Collision Expert model:

```text
models/collision_expert_stage2/
```

3. Optional full scenario set:

```text
data/raw_scenes_500/
```

The bundled sample data is enough for path checks and small debugging runs, but
not for paper-scale evaluation.

## Minimal runnable examples

After placing `advgen/pretrained/densetnt.bin`, run a tiny sample generation:

```bash
python kg_asg_advgen.py \
  --num_scenarios 1 \
  --data_directory sample_data/raw_scenes_5 \
  --disable_dashboard \
  --results_json outputs/advgen_sample.json
```

Closed-loop controller battle on one sample scenario:

```bash
python kg_asg_battle.py \
  --ego_strategy idm \
  --num_scenarios 1 \
  --data_directory sample_data/raw_scenes_5 \
  --disable_dashboard \
  --results_json outputs/battle_idm_sample.json
```

Very short RL wiring check:

```bash
python kg_asg_RLtrain.py \
  --max_timesteps 10 \
  --eval_freq 10 \
  --disable_dashboard
```

For real training, use the full dataset and increase `--max_timesteps`.

## Default KG-ASG configuration

The entrypoints default to the optimized KG-ASG pipeline:

- TTC shortlist pre-screening;
- Collision Expert enabled;
- up to three adversarial vehicles;
- primary/support role assignment;
- support no-collision and primary-only collision constraints;
- support interaction objective.

These defaults can still be overridden from the command line for ablations.

## Repository layout

```text
KG-ASG/
  assets/figures/           # README visual examples
  kg_asg_advgen.py          # generation entrypoint
  kg_asg_battle.py          # closed-loop controller battle entrypoint
  kg_asg_RLtrain.py         # adversarial RL training entrypoint
  advgen/                   # KG-ASG adversarial trajectory generator
  Collision_expert/         # structured collision expert prompts/runtime
  control_algo/             # IDM, cruise, expert controllers
  agent_select/             # TTC/UIRAM-style candidate utilities
  metadrive/                # bundled MetaDrive-compatible simulator code
  sample_data/raw_scenes_5/ # tiny uploadable sample dataset
```

## Notes for GitHub upload

- Do not commit `advgen/pretrained/densetnt.bin` unless using Git LFS.
- Do not commit full datasets, logs, or `tmp/` artifacts.
- The `.gitignore` is already configured for these large runtime outputs.
