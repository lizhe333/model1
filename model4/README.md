# Model4: Full B2 Action-Conditioned Planning WAM

Model4 is a self-contained extension of the validated Model3 baseline. It
keeps Model3's observation encoder, Wan LoRA/adapters, recurrent action-query
bridge, Action-DiT proposal policy, data pipeline, and launcher. It adds the
full B2 loop instead of replacing that baseline:

```text
current observation -> Model3-compatible action proposals
candidate action -> action-conditioned Wan latent rollout
predicted future latent + task/query memory -> candidate outcome score
candidate scores -> selected 8-step action chunk
```

The defining change is on both sides of the train/inference boundary. During
training, Wan learns action-conditioned long- and policy-horizon dynamics.
During inference, every candidate is actually passed through the full Wan
Video-DiT rollout before selection. Future-video loss used only as an
auxiliary training regularizer is not the Model4 method.

The authoritative contract is
[`specs/07-model4-full-b2-wam.md`](../specs/07-model4-full-b2-wam.md).

## Architecture

- Wan2.1-T2V-1.3B with frozen base weights and Model3-compatible rank-64 LoRA
  over all 30 blocks;
- Model3 adapters and real Wan hidden states from layers 8, 16, and 24;
- one recurrent bank of 64 action queries and the inherited 16-layer
  Action-DiT proposal policy;
- normalized action chunks of shape `[B, 8, 7]`;
- explicit Wan action embeddings for long `[B, 32, 7]` and short
  `[B, 8, 7]` dynamics paths;
- a short rollout with the current latent plus two predicted future latent
  frames, aligned to the eight-action policy horizon;
- `OutcomeValueHead`, which consumes position-aware predicted future latents
  and task/proprio-conditioned query memory, but never raw candidate actions;
- `K=4` candidate rollouts by default, followed by score-based selection;
- no StateFusion conditioner and no adapter-only future proxy.

Model4 starts from the pinned Model3 step-35000 checkpoint. Model3-owned
weights are loaded by an explicit warm-start path; the Wan action embedding
and outcome head are Model4-only parameters. A Model3 checkpoint is not a
valid strict Model4 resume checkpoint.

## Supervision Semantics

The local LIBERO demonstrations do not contain reward, `done`, or success
labels. The two scalar supervision targets are therefore:

- demonstration progress after the eight-action horizon;
- whether that horizon reaches the end of the recorded demonstration.

These are progress and terminal-proximity proxies, not success probability,
not an online reward, and not evidence that the rollout will solve the task.
The head's scalar output is a candidate outcome score used for ranking. Actual
success remains a closed-loop LIBERO evaluation metric.

At online inference the policy may use only current observations, current
proprioception, task text, policy-owned noise, and model-predicted futures and
scores. Expert actions, recorded future frames/latents, future proprioception,
and simulator reward or success are forbidden.

Candidate identity reaches the score only through the action-conditioned Wan
future prediction. This prevents the scorer from bypassing the world model by
classifying raw action chunks directly.

## Temporal Data Contract

Model4 uses `action_video_freq_ratio=1`: 33 environment frames encode to nine
Wan latent frames. Four actions correspond to each latent transition, so the
eight-action proposal horizon aligns with exactly two future latent frames.
The older ratio-4 Model3 latent cache is not temporally valid for B2 training;
Model4 uses a separate ratio-1 cache.

## Source Ownership

```text
model4/
|-- models/           # Model4WAM, action-query policy, outcome scorer
|-- configs/          # experiment and Hydra manifests
|-- scripts/          # precompute, train, and evaluation entry points
|-- tests/            # CPU unit and contract tests
|-- third_party/
|   `-- light_wam/    # copied Light-WAM b2785f66 source and license
|-- config.py         # typed public config
|-- contracts.py      # scientific/runtime validation
|-- runtime.py        # Model4 Hydra factory
`-- launch.py         # validated launcher and evidence writer
```

Runtime source is complete under `model4/`. It does not import `model3`, the
outer `Light-WAM/`, or `Light-WAM-DiT/` source trees. Pretrained weights,
datasets, simulators, and latent caches remain external experiment assets and
are never copied into Git.

## Validate And Train

Validate the public contract without starting the backend:

```bash
python3 -m model4.launch \
  --config model4/configs/libero_spatial.json \
  --run-id model4-contract-check \
  --dry-run
```

Launch the registered four-GPU Spatial run:

```bash
bash model4/scripts/train_spatial.sh
```

Model4-owned launcher evidence is written under
`runs/I-003/model4/<run-id>/`; backend checkpoints and trainer artifacts are
written under `runs/I-003/model4/backend_runs/<run-id>/`.

The tuned formal run is active as
`2026-07-23_model4_full_b2_spatial_b8_ga2_gc_short`. Its launcher evidence
includes a persistent `logs/formal_training.log`; the backend uses physical
GPUs 0-3, batch 8 per process, gradient accumulation 2, effective global batch
64, and gradient checkpointing only on the doubled-batch short-dynamics Wan
forward. It was verified through step 159 at 17.98 effective samples/s with
approximately 41.3 GB framebuffer use per GPU. The original B1/GA16 run was
stopped at step 21 without a checkpoint and is retained as the utilization
baseline.

Do not attribute Model3's `483/500` result to Model4. Model4 needs its own
checkpoint identity, training evidence, and closed-loop evaluation.

The inherited 33-frame `Wan22Trainer.evaluate` path is intentionally disabled
with `EVAL_EVERY=0` because it injects recorded future actions. Model4
closed-loop evaluation uses the owned LIBERO evaluator and `infer_action`,
which receives only current online inputs and policy-owned noise.
