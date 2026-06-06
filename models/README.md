# Optional model assets

Place optional local model assets here.

Recommended layout for Collision Expert inference:

```text
models/
  collision_expert_stage2/
    config.json
    tokenizer.json
    model-*.safetensors
```

If this directory is absent, run with cached expert outputs or disable expert
inference for debugging. Full KG-ASG experiments use the Stage-2 Collision
Expert adapter/merged model described in the paper.
