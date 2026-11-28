# Matched training volume and configuration

This is the controlled-comparison contract for T1–T5. It supersedes the short
T1/T5 GRPO drafts for new comparison runs. Training volume and public RL settings
are aligned; completed training, method superiority and byte-identical backends
are not claimed.

For the own-runtime implementation and guarded GPU commands, use the
[T1/T5 aligned GRPO launch guide](aligned_grpo_launch.md). Its default is a
non-executing dry-run; full training requires a separately reviewed semantic
smoke on the actual server.

## Source and evidence status

- The machine-readable comparison recipe is
  [`configs/experiment/midterm_grpo_aligned_20261125.json`](../../configs/experiment/midterm_grpo_aligned_20261125.json).
  Its `config_status` is `OWN_RUNTIME_READY_FOR_GPU_SMOKE`; its `execution_status`
  remains `NOT_LAUNCHED` until a real run is separately recorded.
- T1/T5 use the existing Dual-Track-OPD/veRL environment and low-level launchers,
  our aligned v2 reward, and our independent Geometry3K monitor. PR #18 provides
  the T2/T3 numerical/public RL reference, not a missing T1/T5 runtime to fetch.
- T2/T3 retain the PR #18 handoff definitions in
  `rlsd_rlrt_reproduction_20261124/configs/experiment_recipe.json` and method
  section 8.4. That package and its immutable hashes are unchanged.
- The old Dual-Track-OPD `midterm_t1_base_grpo.yaml` and
  `midterm_t5_base_sft_grpo.yaml` drafts remain
  `superseded_for_controlled_comparison`. Their historical 50-step/16-prompt
  settings must not be used for a new controlled run or presented as matched training.
- T4 has no new numerical ISO/MOPD training recipe in PR #18. Do not infer its
  training volume from the final checkpoint name.

## Common RL volume

`Prompt consumptions` count prompt draws, not necessarily unique prompts.
`Trajectories` are prompt consumptions multiplied by rollouts per prompt. Each
global step draws 256 prompts × 8 rollouts = 2,048 sequences. Every arm uses one
256-prompt actor mini-batch and one PPO epoch, so there is at most one planned
optimizer update per global step. Actual updates, skipped updates and realized
unique prompts require log reconciliation after filtering, resume or early stop.

| Task / RL stage | Source records before filtering | Global rollout steps | Prompt batch | Mini prompt batch | Rollouts/prompt | Prompt consumptions | Trajectories | Planned optimizer updates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 / GRPO | 30,000 | 400 | 256 | 256 | 8 | 102,400 | 819,200 | at most 400 |
| T2 / Base hybrid | 30,000 | 400 | 256 | 256 | 8 | 102,400 | 819,200 | at most 400 |
| T3 / post-MOPD hybrid | 15,000 | 400 | 256 | 256 | 8 | 102,400 | 819,200 | at most 400 |
| T5 / post-SFT GRPO | 15,000 | 400 | 256 | 256 | 8 | 102,400 | 819,200 | at most 400 |

Before filtering, mean record exposures are `102400/30000 ≈ 3.413` for T1/T2
and `102400/15000 ≈ 6.827` for T3/T5. Equal prompt/trajectory volume does not
imply equal unique-question coverage or equal end-to-end compute.

The PR reference trainer loops after dataloader exhaustion when `max_steps=400`
is explicit. Our standard veRL honors `total_training_steps=400` but its outer
loop remains finite-epoch limited. The own-runtime T1/T5 configurations therefore
use sufficient epoch-loop upper bounds of 4 and 7 respectively, with the same
400-step hard stop. This is a disclosed loop-control adaptation, not a claim that
our resolved YAML has the reference's `total_epochs=3`, and not a 1,200-step run.

### Pairwise data and initialization

| Comparison | Required shared inputs | Intentional difference | Valid interpretation |
| --- | --- | --- | --- |
| T1 versus T2 | Same immutable Base checkpoint; MOPD-route-v2 15k + RL-RSTG-ZVP 15k, in that order, 30k before filtering | GRPO versus hybrid; own verifier/runtime versus reference OSS v3/hybrid | Public-budget-aligned algorithm-route comparison after checkpoint and resolved-config verification; not a byte-identical-reward ablation |
| T5 versus T3 | Same pinned RL-RSTG-ZVP 15k | SFT versus MOPD parent and own GRPO versus hybrid | Training-route comparison, not an initialization-only or algorithm-only ablation |
| T1 versus T5 | Common public RL configuration only | Base versus SFT parent and 30k versus 15k RL data | Not an SFT-only ablation |
| T2 versus T3 | Common public RL configuration only | Base versus MOPD parent and 30k versus 15k RL data | Original route comparison, not an initialization-only ablation |

The pinned dataset revisions are:

- `lzy-vlm-lab-opd/MOPD-route-v2-train-15k` at
  `6374961a4945f5ee7462520ecd54bcc93ee9d0bc`;
- `lzy-vlm-lab-opd/RL-RSTG-ZVP-train-15k` at
  `df005b52aead28acf57b05a1f30487a220d398bb`.

Concatenate all selected rows without offline deduplication or downsampling; use
the dataloader shuffle seed 1. Prompt filtering, realized sampling and actual
consumption still need immutable manifests and logs. The fixed `unified.jinja`
renders the original question once as user content; the model chat template is
then applied once. Published `<think>` prompts are provenance, not directly
reused rendered training prompts.

### T5 SFT is a separate training stage

Do not fold SFT volume into the subsequent GRPO row or hide it when reporting
end-to-end compute. The unchanged T5 SFT stage has 148,054 train rows, global
batch 64, and 3 epochs. With its floor/drop-last step formula, this is 2,313
steps per epoch, 6,939 global/optimizer steps, and 444,096 consumed examples. It
drops 22 rows per epoch (66 row slots across three epochs). Filtering, resume,
and actual logs can change the realized accounting and must be reported.

T5 GRPO must bind to this run chain's finalized, validated step-6,939 SFT parent.
An old `launching` receipt, step 600/700 artifact, or directory name alone is not
completion evidence. T5 GRPO smoke uses the corresponding SFT smoke parent;
full requires SFT smoke review plus the finalized SFT full parent.

### T4 and the T3 parent checkpoint

The candidate shared MOPD checkpoint is
`lzy-vlm-lab-opd/qwen3-vl-8b-iso-mopd-route-v2-step351` at immutable revision
`f9582f3594ba0a47e513a50b658204e7c322fbbb`. If T3 reuses it, T4's final MOPD
artifact and T3's RL parent must be this exact checkpoint or an independently
verified byte/content-equivalent export. Record ISO and MOPD data, steps, and
optimizer volumes separately; PR #18 does not supply that upstream provenance.
T4 versus T3 can describe the incremental effect of the hybrid stage only when
that exact parent identity and the downstream evaluation protocol are verified.
Consequently, matched T3/T5 RL budgets alone do not establish equal end-to-end
SFT-versus-MOPD compute.

## Public RL configuration and own backend mapping

The JSON records the public numerical fields and actual own-runtime paths. The
new T1/T5 YAMLs feed `orchestration.stage_environment` and the same argument array
used by the real GRPO launcher. Exact tests compose those arguments with the real
backend's Hydra schema. Unsupported OPSD/teacher fields are not copied as no-op
flags and then presented as active algorithm controls.

| Field | Public T1/T2/T3/T5 value | Own T1/T5 implementation |
| --- | --- | --- |
| LR / schedule / optimizer | `1e-6`, constant, AdamW betas `[0.9, 0.999]`, weight decay `0.01` | Explicit `actor.optim` fields |
| PPO clip / dual clip / epochs | `0.2 / 0.28`, dual clip `3`, one epoch | `clip_ratio_low/high/c`, `ppo_epochs=1` |
| Gradient clipping | Max norm `1` | `actor.optim.clip_grad=1` |
| Advantage | Per-UID GRPO groups of 8; sample std with denominator `G-1`, epsilon `1e-6` | `norm_adv_by_std_in_grpo=True` |
| Loss reduction | Dynamic valid-token reduction | Standard veRL `token-mean` and dynamic micro-batches; PR-specific binary-group masking is not claimed |
| KL | Disabled | `use_kl_in_reward=False`, `use_kl_loss=False` |
| Prompt / response tokens | 4,096 / 4,096 | Explicit dataset limits and full filtering inspection |
| Data / rollout seed | 1 / 1 | `data.seed=1`, `rollout.seed=1` |
| Rollout sampling | Temperature 1, top-p 1, top-k -1 | Explicit rollout fields |
| Image pixels | 262,144–1,048,576 | Explicit processor kwargs |
| Actor / reference token budget per GPU | 8,192 / 8,192 | Initial H200 execution override: 32,768 / 32,768; actor and rollout log-prob use the larger dynamic budget; no reference worker runs without KL |
| Rollout max batched tokens | 32,768 | Initial H200 execution override: 65,536 |
| Rollout GPU memory fraction | 0.60 | Initial H200 execution override: 0.80, retaining `free_cache_engine=true` |
| Save / validation frequency | 50 / 50 | Full GRPO saves 25 / validates 50; smoke 1 / 1; T5 SFT 100 / 100; `val_before_train=false` |
| Hardware | One node, 8 GPUs | Target 8xH200 141GB; eight configured device IDs, fail-fast GPU preflight |

The `common` JSON retains the PR's resource and 50/50 checkpoint values as reference values;
`own_runtime.h200_resource_profile` records the actual initial resource overrides, and
`own_runtime.preemptible_grpo_policy` records the full-only 25/50 checkpoint/validation cadence,
one-regular retention, detached supervision, and explicit resume/restart boundary. The higher save frequency is a
preemptible-instance operational adjustment, not an algorithm/training-volume improvement;
validation remains every 50 steps. The resource overrides
reduce dynamic micro-batch splitting and increase rollout memory headroom without changing
400 steps, 256-prompt global/mini batches, eight rollouts, the optimizer, masks, or loss
normalization. The token budget controls the number of partitions, not a strict token cap
for each attention-workload-balanced partition. GPU peak memory and throughput therefore
remain `PROPOSED_REQUIRES_GPU_SMOKE`, not a locally established performance result. Do not
increase the actor budget to 65,536 without those measurements.

Own aligned v2 reward supports every observed type: `choice`, `exact`, `math`,
`transcription`, `auto`, `short_text`, `boolean`, `chartqa`, `vqa`, `numeric` and
`anls`. It is not represented as the reference `rstg_oss_verifier_v3`. Invalid
metadata scores zero and returns diagnostic fields; standard veRL does not
implement the PR's `binary_reward_groups/rlsd_loss_mask` path in this launcher.
These are material comparison boundaries, not details to hide.

The independent monitor is selected from Geometry3K official test only after
excluding exact ID, normalized-question, question-answer and image-byte overlap
with both RL sets and the full T5 SFT train. Seed 1 selects 256 eligible rows in
source order. It is not the original PR validation set and does not cover all
reward types. Exact exclusion is not semantic/paraphrase deduplication.

Controlled GRPO resume requires the tracker-named model, optimizer, per-rank RNG/LR-scheduler
extra state, dataloader state and HF export; historical attempts must also match the declared
Base/SFT parent. Checkpoint retention differs transparently from the reference: own runs keep
one rolling regular checkpoint plus separately protected validation-best/final, then prune other
regular intermediates after successful finalization. Best and final may remain separate physical
copies of the same step. The launch preflight uses a storage threshold for
this policy rather than inheriting the reference's approximately-1-TiB all-
checkpoint estimate; actual capacity still requires monitoring.

## Required resolutions before claims

1. **Own semantic GPU smoke:** verify actual propagation, 256 UID groups of eight,
   v2 reward metadata, loss/reduction, teacher-free pure GRPO, nonzero optimizer
   update, and checkpoint save/restore. A zero process exit is insufficient.
2. **Realized accounting:** reconcile filtered rows, 400 global steps, actual
   optimizer updates, repeated epochs and unique prompt counts from logs. Do not
   call 102,400 prompt consumptions “102,400 unique prompts”.
3. **T5 parent:** finish our own SFT smoke/full and record the final parent,
   immutable content identity, resolved config and log-reconciled SFT volume.
4. **Base equivalence:** the original T2 recipe still says
   `RECORD_ACTUAL_DOWNLOADED_REVISION`. Prove T2 used T1's pinned Base revision
   `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, or rerun T2 with it before calling
   T1/T2 initialization-controlled.
5. **Comparison reporting:** retain own-reward/monitor/backend and initialization
   differences in the report, and evaluate final artifacts with the common B6
   protocol. Training-volume alignment alone does not establish method advantage.

Changing any public setting requires a new pre-registration, run name, smoke,
and comparability review. Reports must distinguish planned from actual global
rollout steps and optimizer updates.
