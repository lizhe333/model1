# Model4 Goal

Build a complete B2 action-conditioned planning WAM inside the Model3
framework. Preserve the validated Model3 proposal policy and warm-start its
weights, then make the video world model causally useful at decision time:

```text
candidate action
  -> full action-conditioned Wan future-latent rollout
  -> candidate outcome score
  -> action selection
```

This is an efficient Video-DiT-to-action experiment, not a VLA-Adapter
reproduction. The efficiency hypothesis is that Model3 PEFT modules plus a
small action embedding and outcome head can adapt a frozen Wan backbone
without full backbone fine-tuning. The method still has to execute the full
Wan rollout for each candidate; an observation-only hidden state or a
training-only future loss does not satisfy B2.

The candidate scorer must not consume raw candidate actions. Candidate
identity reaches the score only through the action-conditioned predicted
future, making the world-model rollout a required decision intermediary.

## Initial Implementation Goal

The initial implementation is accepted only when all gates in
`specs/07-model4-full-b2-wam.md` have current evidence:

1. complete, self-contained runtime code under `model4/`;
2. exact Model3 step-35000 warm-start identity and explicit Model4-only keys;
3. action-conditioned long and policy-horizon Wan dynamics;
4. finite long-video, short-dynamics, action, progress, terminal, and ranking
   losses with the required gradient paths;
5. candidate actions change predicted futures and outcome scores;
6. online selection uses those action-conditioned predicted outcomes;
7. strict Model4 checkpoint save/load with method ID
   `model4_full_b2_action_conditioned_planner_v1`;
8. one real distributed optimizer step on GPUs 0,1,2,3;
9. an active Model4-owned formal run on GPUs 0,1,2,3 with finite loss and
   recorded command, environment, parameter report, and artifacts.

## Evidence Boundary

LIBERO training metadata supplies episode boundaries, not reward, `done`, or
success labels. The outcome head is initially supervised with demonstration
progress and terminal-proximity proxies plus pairwise ranking. Its score must
be called a candidate outcome score; it is neither a task-success estimate nor
a success probability.

Closed-loop quality is a later gate. Model4 must be evaluated from its own
checkpoint; it cannot inherit Model3's `483/500` result. The eventual quality
target is at least `450/500` valid LIBERO Spatial successes while preserving
the online leakage and efficiency contracts, with any regression against
Model3 reported explicitly.

Model4 vendors the clean Light-WAM commit `b2785f66` with its license and
provenance. Datasets, weights, caches, simulator installations, videos, and
raw logs remain external assets.
