# How Hermes loads skills and where Switchyard intervenes

Source review on December 18, 2026 against [Hermes edfde080](https://github.com/NousResearch/hermes-agent/tree/edfde08058b4e8a922ec863029e128f5e6366266) and [Switchyard 92934946](https://github.com/bgrablin/hermes-switchyard/tree/92934946e025240bf07d85e98fc162654c8dd193). The benchmark results below are the plugin authors' measurements on Hermes v1.0.0. I inspected the code without running either project.

## The two clocks

A Hermes conversation turn starts with a user message and can contain many model calls and tool batches. Switchyard can help a turn start with the right instructions. Its predictive skill hook runs after the final response, so it cannot respond to a discovery halfway through that same turn.

| Moment | Hermes | Switchyard |
| --- | --- | --- |
| Session setup | Builds an index and can render explicitly configured skills | Registers routing, lifecycle and observation hooks |
| User message arrives | Runs [pre_llm_call](https://github.com/NousResearch/hermes-agent/blob/edfde08058b4e8a922ec863029e128f5e6366266/agent/turn_context.py#L980-L1036) | Checks a staged prediction against the actual request, then loads, recommends or abstains |
| Model calls tools and reads results | Can request skill_view at any step | Observes skill reads for attribution. Its separate tool-result projection feature reduces output size |
| Final response completes | Runs [post_llm_call](https://github.com/NousResearch/hermes-agent/blob/edfde08058b4e8a922ec863029e128f5e6366266/agent/turn_finalizer.py#L523-L538) | Predicts likely skills for the next user message in the background |

## Hermes without the plugin

1. **Discovery.** The [prompt builder](https://github.com/NousResearch/hermes-agent/blob/edfde08058b4e8a922ec863029e128f5e6366266/agent/prompt_builder.py#L1294-L1426) uses the same resolution order as the loader. Project skills precede local ones, then the configured creation directory and external directories. It qualifies ambiguous names where possible. It can collapse peripheral categories to names while keeping them callable.
2. **Activation.** The normal interactive prompt explicitly requires loading even partial matches, including familiar tasks where the skill defines local conventions. Single-query sessions have separate guidance. [Slash commands, session preloads and skills.auto_load](https://github.com/NousResearch/hermes-agent/blob/edfde08058b4e8a922ec863029e128f5e6366266/agent/skill_commands.py#L889-L1065) also let users select instructions directly. Missing auto-load entries do not block startup.
3. **Reading.** [skill_view](https://github.com/NousResearch/hermes-agent/blob/edfde08058b4e8a922ec863029e128f5e6366266/tools/skills_tool.py#L836-L928) resolves the requested name, handles plugin namespaces, checks platform and disabled state, and serves the skill or a named supporting file. Rendering can include configured template or shell processing. Molecule should keep script execution explicit under its existing command policy.
4. **Context lifetime.** The [deduplication registry](https://github.com/NousResearch/hermes-agent/blob/edfde08058b4e8a922ec863029e128f5e6366266/tools/skills_tool_dedup.py#L1-L56) tracks the digest of the result actually served per task, resolved skill and file. Identical repeats get a short notice. Pruning, compression or replacement of the full result releases the entry. Setup-needed responses remain reloadable. [Compression markers](https://github.com/NousResearch/hermes-agent/blob/edfde08058b4e8a922ec863029e128f5e6366266/agent/context_compressor_tail.py#L120-L135) tell the agent to reload before relying on missing instructions.

## What Switchyard adds

- [Default policy](https://github.com/bgrablin/hermes-switchyard/blob/92934946e025240bf07d85e98fc162654c8dd193/README.md#L37) skips automatic turn-start routing below 40 discovered skills. An explicit candidate list bypasses that floor. The 12 shared engineering skills alone would skip this path.
- [Hosted selection](https://github.com/bgrablin/hermes-switchyard/blob/92934946e025240bf07d85e98fc162654c8dd193/hermes_switchyard/automatic.py#L1585-L1613) can narrow by name first and then share scanned descriptions for finalists within a deadline. Multiple requests can contribute to one decision.
- [Predictive staging](https://github.com/bgrablin/hermes-switchyard/blob/92934946e025240bf07d85e98fc162654c8dd193/hermes_switchyard/predictive_skill_stager.py#L1-L18) limits prediction input to a redacted 500-character summary, up to eight tool-name or file-extension signals and 24 local candidates. On the next request it can accept a confident matching prediction locally, narrow routing to eight candidates, or fall back if the goal changed.
- [Delivery](https://github.com/bgrablin/hermes-switchyard/blob/92934946e025240bf07d85e98fc162654c8dd193/hermes_switchyard/__init__.py#L2137-L2176) reuses Hermes' loader. Direct loading bypasses the registered tool's view accounting by default. [Receipts](https://github.com/bgrablin/hermes-switchyard/blob/92934946e025240bf07d85e98fc162654c8dd193/hermes_switchyard/automatic.py#L3412-L3538) distinguish an advisory recommendation from delivered instructions. Counting tool calls alone would miss successful preloads.

## Evidence and proposed Molecule experiment

In the [19-task, 72-skill benchmark](https://github.com/bgrablin/hermes-switchyard/blob/92934946e025240bf07d85e98fc162654c8dd193/docs/BENCHMARKS.md#L38-L46), stock Hermes and Switchyard with descriptions both loaded the correct skill on 17 tasks. Main model calls dropped from 38 to 31 and total tokens fell 11.2%. In a [separate multi-turn staging experiment](https://github.com/bgrablin/hermes-switchyard/blob/92934946e025240bf07d85e98fc162654c8dd193/docs/BENCHMARKS.md#L25-L32), the authors report 42.2% fewer tokens and 27% lower wall time versus stock. Neither result establishes better engineering outcomes for 12 skills.

Keep the [spec's metadata-only system catalog](../specs/2026-10-13-molecule-design.md#26-skills). Test a stronger instruction in [catalog_block](../../crates/molecule/src/skills.rs) first. Ask the model to load applicable project procedures before planning or editing, even for familiar work. Compare that baseline with assignment-time routing, then with routing after each fresh batch of observations. Keep the existing manual tools available throughout.

For the third arm, decide once per new evidence batch before the next [model request](../../crates/molecule/src/react.rs#L878), outside its recovery loop. Reuse the decision across retries. Apply a bounded wait, record late results, and revalidate scope and revision before delivery. Send only permitted summaries and metadata. A router responding to tool output cannot change another action already issued in the same batch.

Record candidate ID and revision, evidence step, decision, provider calls, wait time, delivery step, first relevant action, eviction and reload. Mark a skill active only while its full instructions remain visible. Extend [compaction tracking](../../crates/molecule/src/compaction.rs#L405) to cover automatic delivery if introduced. Keep task content out of default telemetry.

For a duplicate-webhook repair, label the first observation that reveals concurrent writes. Check whether transaction guidance reaches the model before it proposes the fix. Separately check that a concurrent regression test fails on the original code and passes on the fix. Include unrelated tasks to measure unnecessary loads. Replay can compare timing opportunities. Matched live runs are needed to measure changes in behavior and outcomes.
