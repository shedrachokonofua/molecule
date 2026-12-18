# Molecule telemetry correctness audit

Source review at ea5b006. The relevant Molecule sources also match Daimyo's 0b8a6fc pin. The examples below are predicted from control flow. No live traces, production incidence, billing records or runtime test results were available in this review. See the [architecture proposal](2026-12-18-skills-and-telemetry.md) for deployment and dashboard design.

## Correct before trusting dashboard totals

### 1. Tool durations cover the batch and repeated calls share the wrong parent

[ReAct](../../crates/molecule/src/react.rs#L1086) announces every call before running any of them. It emits results after the entire batch returns, including synthetic results for skipped calls. The [host](../../crates/molecule-host/src/linker.rs#L445) uses these announcements and results as span boundaries. The [invoke interface](../../wit/deps/molecule-tools.wit#L15) omits the call ID, so [dispatch](../../crates/molecule-host/src/linker.rs#L1440) picks the last open span with that name.

For two sequential invocations of the same provider tool taking 100 ms and 900 ms, both logical spans can show about one second. Both provider calls inherit the second span. Even a rejected unknown tool gets an execute_tool span. The tool result's error flag is ignored by the span recorder.

Carry call IDs through a versioned dispatch interface. Distinguish proposed, denied, skipped, queued, started and finished. Instrument actual execution in the provider and guest built-in paths. Keep the existing batch events for transcript compatibility. Test repeated names, parallel completion out of order, denial and cancellation. Assert distinct parents and one terminal status per call.

### 2. A failed model response can lose known usage

The [CLI stream](../../crates/molecule-cli/src/model.rs#L1154) stores output tokens before flagging truncation. [finish](../../crates/molecule-cli/src/model.rs#L1471) then returns a failure without usage. Both the [CLI meter](../../crates/molecule-cli/src/cli.rs#L1567) and the [host](../../crates/molecule-host/src/linker.rs#L1007) record only after success. The host also collapses [next_delta errors](../../crates/molecule-host/src/linker.rs#L981) into end of stream. A provider that repeats the error at finish can still surface it.

Finalize each attempt independently from response success. Preserve last reported counts, distinguish missing from zero and retain the first stream error. Test an Anthropic-style max_tokens termination with known counts, a transport drop with unknown counts and cancellation after partial usage. Check the span, budget and summary against the same record.

### 3. Accounting has more than one writer

The CLI counts a completion in its provider wrapper and also counts [guest usage events](../../crates/molecule-cli/src/trajectory.rs#L334). The stock agent currently avoids double counting by emitting no usage event. A custom component reporting the same completion through WIT would double the CLI tokens, cost and turn count. The stream resource also remains available after finish, with no host guard against repeated successful finalization.

Make the host the authoritative meter for host-served calls. Deduplicate by attempt ID. Keep guest-reported external usage explicitly separate. Test repeated finish, a guest reporting the same usage, and a compaction request alongside an ordinary turn. Count model requests, agent turns and user messages separately.

### 4. Estimated cost can silently stay at zero

[Pricing](../../crates/molecule-cli/src/config.rs#L860) falls back to zero for unknown names without overrides. A positive cost limit cannot trigger at those rates. Family substring matches also collapse variants. The [cost tracker](../../crates/molecule-cli/src/interactive.rs#L151) applies only two rates and the CLI discards cache counts. Even correctly parsed cache reads and writes cannot receive distinct prices.

Expose pricing coverage, model identity, rate revision and cache categories. Distinguish explicitly free from unknown. Reject a requested spend limit when prices are unavailable unless the operator explicitly accepts an unenforced limit. Test unknown, explicit zero, partial overrides and cached input. Record cumulative estimates separately from provider billing.

### 5. Detached jobs lose attribution

[Ordinary child usage](../../crates/molecule-host/src/linker.rs#L1018) rolls up correctly. [Detached jobs](../../crates/molecule-host/src/spawn.rs#L314) clear ancestor meters, which makes sense when jobs outlive a reply. But [job finalization](../../crates/molecule-host/src/linker.rs#L890) discards the resulting usage. The [CLI meter](../../crates/molecule-cli/src/trajectory.rs#L138) labels all provider usage as root, including children. The session total and parent outcome have different scopes.

Store job usage with origin, generation and attempt. Test a job finishing after its parent reply, followed by delivery in another turn. The session should include its usage once, the job should retain its own counts and the old reply should remain immutable.

## Trace continuity and diagnostics

| Finding | Impact and regression check |
| --- | --- |
| [CLI meter](../../crates/molecule-cli/src/cli.rs#L1548) omits model_name, whose [default](../../crates/molecule-host/src/hooks.rs#L44) is None. The standalone CLI has no tracing subscriber setup. | Delegate model identity and test through the real CLI wrapper with an opt-in subscriber. The current host test supplies its own named provider and subscriber. |
| [MCP context](../../crates/molecule-mcp/src/client.rs#L1051) holds one traceparent per provider turn. The [CLI](../../crates/molecule-cli/src/cli.rs#L714) passes None. Daimyo passes the run environment value in bins/daimyo-molecule/src/run.rs around line 2783. | Two tool calls can propagate the same upstream parent. Derive context at dispatch and verify distinct parent span IDs under one trace, including skill reads and concurrent jobs. |
| Molecule gen_ai.model and Daimyo model_call both contain counts for the same completion. Daimyo's wrapper lives in bins/daimyo-molecule/src/run.rs around line 2310. | Summing both span families would double usage. Pick one accounting source. Treat wrappers and retries as distinct diagnostic layers. Verify a fallback with two attempts and one logical call. |
| [Model spans](../../crates/molecule-host/src/linker.rs#L1071) lack terminal error fields. A span remains owned by the stream until resource drop. | Test finish followed by delayed drop. Record completion latency at finish, plus explicit error, cancellation and abandonment outcomes. |
| [Run CLI](../../crates/molecule-cli/src/cli.rs#L870) propagates join errors before saving the trajectory. [Event storage](../../crates/molecule-cli/src/trajectory.rs#L113) retains a growing vector even without a requested output file. | A host failure can lose the most useful recording. Stream requested output incrementally, bound chat history retention and test a trap after a successful call. |
| [Trajectory output](../../crates/molecule-cli/src/trajectory.rs#L269) includes reasoning, arguments and raw results. It drops message/block identity on final text, ignores deltas for JSON and omits structured result blocks. | Treat trajectories as sensitive, lossy diagnostics. Keep operational telemetry metadata-only. Test redaction separately from opt-in replay fidelity. |

## Test gate

The [existing telemetry test](../../crates/molecule-host/tests/telemetry.rs#L71) checks selected fields and content exclusion using one unknown tool. It can return early when the agent component is unavailable. Add component-required CI coverage for the cases above, plus fast in-memory host tests for accounting and span identity. For each fixture compare the event sequence, span tree, unsampled usage totals and CLI summary. A passing content check alone cannot establish parentage, duration or completeness.
