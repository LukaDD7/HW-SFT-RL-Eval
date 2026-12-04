# T1 — Base + GRPO

- Issue: [#13](https://github.com/LukaDD7/HW-SFT-RL-Eval/issues/13).
- Owner: unassigned; independent reviewer: TBD.
- Status: Think seed-43 seven-task results have passed automated validation; independent review pending. See [the current results](../t1_grpo_think_seed43_results.md).
- Branch: `docs/midterm-t1-<owner>` from `docs/midterm-report-202611`.

## Scope

Verify the Base checkpoint and the actual GRPO data/configuration, retrain or
justify reuse, and produce the seven-task B6 evaluation and report. Record the
prompt dataset, rollout count/group semantics, batch/step calculation, KL and
other resolved algorithm parameters, and final optimizer step. Do not assume
that either new 15k dataset was used without evidence from the resolved config.

## Required handoff

- [ ] Follow the pre-registration in `task_acceptance.md`; record concrete arm ID and checkpoint reuse.
- [ ] Reconcile data revisions, prompt/rollout counts, batches, epochs, and optimizer steps with logs.
- [ ] Complete training smoke, final-run/export checks, and immutable checkpoint/config/log links.
- [x] Run seven-task smoke and full B6 under the current Think seed-43 single-generation protocol, including strict ReMI and truncation/completeness audits; see [the current results](../t1_grpo_think_seed43_results.md). Independent review remains pending.
- [ ] Submit `t1_base_grpo_<yyyymmdd>.md` from `../report_template.md`, obtain independent review, and merge the report PR.

Completion is defined by `task_acceptance.md`, not by a launched job or finite loss.
