# KG-ASG: Collision-Knowledge-Guided Closed-Loop Adversarial Scenario Generation

KG-ASG is our proposed framework for autonomous-driving safety validation. It
constructs executable and interpretable safety-critical traffic scenarios by
coupling structured collision knowledge, primary-support attribution,
rule-constrained trajectory selection, and planner-controller feedback.

Given a reconstructed traffic scene, the Collision Expert predicts the target
collision mode, the primary adversarial vehicle, support vehicles, and their
interaction roles. KG-ASG then generates role-aware adversarial trajectories:
the primary vehicle induces the main conflict, while support vehicles shape the
surrounding risk structure without becoming additional colliders.

## Overview

<p align="center">
  <img src="assets/figures/multicar_collision_modes.png" alt="KG-ASG multi-car adversarial collision modes" width="100%">
</p>

<p align="center">
  <img src="assets/figures/scene_type_stratification.png" alt="KG-ASG scenario-type stratification" width="100%">
</p>

KG-ASG supports intersections, road segments, highways, and roundabouts. Green
denotes the ego vehicle, red the primary adversary, blue the support vehicle,
and gray the background traffic.

## Highlights

- Collision-knowledge guidance for target modes, risk semantics, and generation
  constraints.
- Primary-support attribution for interpretable multi-vehicle adversarial
  scenarios.
- Hard gates for road topology, signals, dynamics, interaction safety, and
  single-collider validity.
- Closed-loop retry, candidate re-ranking, and terminal refinement using
  controller feedback.

## Entrypoints

```bash
python kg_asg_advgen.py     # scenario generation
python kg_asg_battle.py     # closed-loop controller evaluation
python kg_asg_RLtrain.py    # adversarial RL training
```

## Setup

```bash
conda env create -f environment.yaml
conda activate kg_asg
```

If the Collision Expert uses a separate environment:

```bash
export KG_ASG_COLLISION_EXPERT_PYTHON=/path/to/llm/env/bin/python
```

## Assets

Five small Waymo/MetaDrive sample scenarios are provided in
`sample_data/raw_scenes_5/`. Full experiments require the complete scenario set
and pretrained checkpoints.

Pretrained trajectory-generation weights and Collision Expert weights will be
released in a later update. Expected layout:

```text
advgen/pretrained/densetnt.bin
models/collision_expert_stage2/
data/raw_scenes_500/
```

## Examples

```bash
python kg_asg_advgen.py \
  --num_scenarios 1 \
  --data_directory sample_data/raw_scenes_5 \
  --disable_dashboard \
  --results_json outputs/advgen_sample.json
```

```bash
python kg_asg_battle.py \
  --ego_strategy idm \
  --num_scenarios 1 \
  --data_directory sample_data/raw_scenes_5 \
  --disable_dashboard \
  --results_json outputs/battle_idm_sample.json
```

## Layout

```text
KG-ASG/
  kg_asg_advgen.py          # scenario generation
  kg_asg_battle.py          # closed-loop evaluation
  kg_asg_RLtrain.py         # adversarial RL training
  advgen/                   # adversarial trajectory generation
  Collision_expert/         # collision expert prompts and runtime
  control_algo/             # ego controllers
  agent_select/             # risk-based candidate utilities
  metadrive/                # MetaDrive-compatible simulator runtime
  sample_data/raw_scenes_5/ # sample scenarios
```
