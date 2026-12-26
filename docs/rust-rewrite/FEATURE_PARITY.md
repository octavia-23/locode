# Locode Native Rust Core — Feature Parity Matrix

Status: **Milestone 6 Complete / Milestone 7 Cutover Ready (all 87 rows `UNIT_TESTED` or `INTEGRATION_TESTED`; live GPU/GUI/offline-VM verification pending)**  
Allowed statuses: `DISCOVERED` -> `IN_PROGRESS` -> `IMPLEMENTED` -> `UNIT_TESTED` -> `INTEGRATION_TESTED` -> `PARITY_VERIFIED` -> `ACCEPTED`  
*(Do not mark `PARITY_VERIFIED` until live GPU/GUI/offline-VM verification passes.)*

---

## 1. Coverage Summary

- `src/**/*.ts` (excluding `src/declarations.d.ts`): **64 / 64** files mapped (`FP-S01` .. `FP-S64`).
- `desktop/*.ts`: **23 / 23** files mapped (`FP-D01` .. `FP-D23`).
- `tests/**/*.test.ts`: **67** existing test files referenced.
- Evaluation harnesses: `scripts/local-edit-eval.ts` (`--offline`), `scripts/coding-bench.ts` (5 hidden-grader tasks).

---

## 2. Core Library Parity Matrix (`src/**/*.ts` — 64 Files)

| ID | Feature | TS Source | Existing Tests | Rust Target | Verification Method | Status |
| --- | --- | --- | --- | --- | --- | --- |
| FP-S01 | Architect escalation wrapper delegating deep-bug analysis to subagent | `src/agent/architect.ts` | `architect.test.ts`, `subagents.test.ts` | `locode-core::agent::architect` | Unit test w/ mock provider | UNIT_TESTED |
| FP-S02 | Context engine: token estimation, compaction, task state, repo map slot, verification ledger, budget breakdown | `src/agent/context.ts` | `agent-reliability.test.ts`, `compaction.test.ts`, `execution-policy-milestone.test.ts`, `provider-llamacpp.test.ts`, `regression-architecture-stabilization.test.ts`, `reliability-milestone.test.ts`, `small-model-upgrade.test.ts`, `tools.test.ts` | `locode-core::agent::context` | Unit + compaction invariant tests | UNIT_TESTED |
| FP-S03 | Main `AgentLoop`: init (memory/skills/MCP/journal), mode switching, cycle detection, run/resume/compact/raw preview/close | `src/agent/loop.ts` | `agent-e2e.test.ts`, `agent-reliability.test.ts`, `anti-stall-and-opencode-compat.test.ts`, `cloud-mode-relaxation.test.ts`, `compaction.test.ts`, `execution-policy-milestone.test.ts`, `harness-hardening.test.ts`, `journal-recovery.test.ts`, `provider-llamacpp.test.ts`, `review-session.test.ts`, `run-command.test.ts`, `slash-commands.test.ts`, `small-model-upgrade.test.ts`, `small-model.test.ts`, `stagnation.test.ts`, `turn-executor.test.ts`, `ui-features.test.ts` | `locode-core::agent::loop_runner` | E2E mock-provider tests (9 passing) | INTEGRATION_TESTED |
| FP-S04 | Instruction file loader (`LOCODE.md`, `AGENTS.md`, `CLAUDE.md`, `.locoderules`), `ProjectMemory`, multi-session `SessionMemory` w/ `/fork` & legacy `session.json` fallback | `src/agent/memory.ts` | `compaction.test.ts`, `session-forking.test.ts`, `small-model-upgrade.test.ts`, `tools.test.ts` | `locode-core::memory` | Unit + path-containment + legacy fixture tests | UNIT_TESTED |
| FP-S05 | `@file` mention resolver & workspace injection | `src/agent/mentions.ts` | `mentions.test.ts` | `locode-core::agent::mentions` | Unit test incl. traversal rejection | UNIT_TESTED |
| FP-S06 | System prompts (`buildCompactModePrompt`, `buildCompactSystemPrompt`, `buildSystemPrompt`, `loadProjectRules`) | `src/agent/prompt.ts` | `anti-stall-and-opencode-compat.test.ts`, `cloud-mode-relaxation.test.ts`, `regression-architecture-stabilization.test.ts`, `small-model-upgrade.test.ts`, `small-model.test.ts` | `locode-core::agent::prompt` | Snapshot/assertion unit tests | UNIT_TESTED |
| FP-S07 | RepoMap symbol extractor & token-budgeted map generator | `src/agent/repomap.ts` | `journal-recovery.test.ts`, `repomap.test.ts`, `small-model-upgrade.test.ts` | `locode-core::agent::repomap` | Unit test on multi-lang fixture repo | UNIT_TESTED |
| FP-S08 | `ReviewSession`: read-only range tracker, 10-attempt cap, assessment gate (`FINDING:` / `CLEAR`), structured report | `src/agent/review.ts` | `review-session.test.ts` | `locode-core::agent::review` | Unit test covering all edge cases (§4.15) | UNIT_TESTED |
| FP-S09 | `SKILL.md` progressive-disclosure loader (frontmatter parse, project/global precedence, lazy body load) | `src/agent/skills.ts` | `skills.test.ts` | `locode-core::agent::skills` | Unit test covering all edge cases (§4.14) | UNIT_TESTED |
| FP-S10 | Small-model helpers: task mode inference, allowlists, duplicate read / repetition / invented path guards | `src/agent/small-model.ts` | `desktop-experience.test.ts`, `review-session.test.ts`, `small-model-upgrade.test.ts`, `small-model.test.ts` | `locode-core::agent::small_model` | Unit tests for mode inference & guards | UNIT_TESTED |
| FP-S11 | `StagnationDetector` with local vs cloud thresholds & recovery directives | `src/agent/stagnation.ts` | `cloud-mode-relaxation.test.ts`, `edit-circuit-breaker.test.ts`, `run-command.test.ts`, `stagnation.test.ts` | `locode-core::agent::stagnation` | Unit test for every stagnation reason | UNIT_TESTED |
| FP-S12 | `SubagentRunner`: isolated ephemeral context, inherited parent approval (fail-closed), role tool gating, output redaction, forced synthesis | `src/agent/subagents/runner.ts` | `security-review-fixes.test.ts`, `subagents.test.ts` | `locode-core::agent::subagents` | Unit test covering all edge cases (§4.13) | UNIT_TESTED |
| FP-S13 | Subagent role types, allowed tool lists, and role system prompts | `src/agent/subagents/types.ts` | `subagents.test.ts` | `locode-core::agent::subagents` | Compiled types + runner tests | UNIT_TESTED |
| FP-S14 | `LocalVectorIndex`: sparse char-trigram + lexical RRF hybrid search (0 MB VRAM), secret-file exclusion, JSON persistence | `src/agent/vector-index.ts` | `vector-index.test.ts` | `locode-core::agent::vector_index` | Unit test on temp workspace + schema compat | UNIT_TESTED |
| FP-S15 | `CodeVerifier`: `oxc_parser` fast syntax check, JSON check, command auto-detect, `runFastLint` attribution, `sanitizeErrorOutput` | `src/agent/verifier.ts` | `agent-e2e.test.ts`, `execution-policy-milestone.test.ts`, `harness-hardening.test.ts`, `regression-architecture-stabilization.test.ts`, `reliability-milestone.test.ts`, `verifier-truncation.test.ts`, `verifier.test.ts` | `locode-core::agent::verifier` | Unit test covering all edge cases (§4.10) | UNIT_TESTED |
| FP-S16 | CLI entry point, flags, env loading, provider auto-selection, local server autostart, one-shot & REPL, SIGINT handling | `src/cli.ts` | `version.test.ts` (indirect) | `locode-cli::main` | CLI unit + `AgentLoop` wiring tests | INTEGRATION_TESTED |
| FP-S17 | `TestAssertionGuard` preventing unauthorized test assertion weakening/deletion | `src/engine/assertion-guard.ts` | `assertion-guard.test.ts` | `locode-core::engine::assertion_guard` | Unit tests on mutated test AST/lines | UNIT_TESTED |
| FP-S18 | `PermissionEngine`: read-only enforcement (shell redirection, mutating cmds/cmdlets), demo scoping, unredactable secret gating, fail-closed approvals | `src/engine/permission-engine.ts` | `desktop-experience.test.ts`, `edit-circuit-breaker.test.ts`, `execution-policy-milestone.test.ts`, `journal-recovery.test.ts`, `regression-architecture-stabilization.test.ts`, `reliability-milestone.test.ts`, `security-hardening.test.ts`, `turn-executor-chunked-parallel.test.ts`, `turn-executor.test.ts` | `locode-core::engine::permission_engine` | Unit test matrix over allow/ask/deny | UNIT_TESTED |
| FP-S19 | `RecoveryController`: cycle detection (p=1..4), empty response cap (3), failure circuit breaker, per-file edit breaker `CLOSED->OPEN->HALF-OPEN->LOCKED` | `src/engine/recovery-controller.ts` | `edit-circuit-breaker.test.ts`, `regression-architecture-stabilization.test.ts`, `reliability-milestone.test.ts` | `locode-core::engine::recovery_controller` | State-machine unit tests (§4.6) | UNIT_TESTED |
| FP-S20 | `RepairCoordinator`: verification category classifier, summary formatter, repair state evaluation | `src/engine/repair-coordinator.ts` | `turn-executor.test.ts`, `verifier.test.ts` | `locode-core::engine::repair_coordinator` | Unit test | UNIT_TESTED |
| FP-S21 | `ToolSchemaValidator`: JSON-schema validation for tool parameters | `src/engine/schema-validator.ts` | `regression-architecture-stabilization.test.ts` | `locode-core::engine::schema_validator` | Unit test | UNIT_TESTED |
| FP-S22 | `SessionRunner`: session statistics & turn loop execution helper | `src/engine/session-runner.ts` | `turn-executor.test.ts` | `locode-core::engine::session_runner` | Unit test | UNIT_TESTED |
| FP-S23 | `ToolDispatcher`: schema check, permission gate, approval prompt, journal events, file-change hashing | `src/engine/tool-dispatcher.ts` | `edit-circuit-breaker.test.ts`, `execution-policy-milestone.test.ts`, `journal-recovery.test.ts`, `regression-architecture-stabilization.test.ts`, `reliability-milestone.test.ts`, `turn-executor-chunked-parallel.test.ts`, `turn-executor.test.ts` | `locode-core::engine::tool_dispatcher` | Integration test w/ temp dir + journal | INTEGRATION_TESTED |
| FP-S24 | `TurnExecutor`: streaming turn lifecycle, chunked parallel read-only execution, breaker checks, progress tracker | `src/engine/turn-executor.ts` | `edit-circuit-breaker.test.ts`, `provider-llamacpp.test.ts`, `turn-executor-chunked-parallel.test.ts`, `turn-executor.test.ts`, `vector-index.test.ts` | `locode-core::engine::turn_executor` | Parallel read-only + edit-breaker integration tests | INTEGRATION_TESTED |
| FP-S25 | Engine shared types (`ExecutionState`, `DurableToolResult`, `PermissionEvaluation`, etc.) | `src/engine/types.ts` | (type-only) | `locode-core::engine::types` | Compiles cleanly & serde roundtrip | UNIT_TESTED |
| FP-S26 | `CheckpointManager`: CLI workspace snapshot/undo checkpoints | `src/git/checkpoint.ts` | `checkpoint.test.ts` | `locode-core::git_checkpoint` | Unit test w/ temp repo | UNIT_TESTED |
| FP-S27 | `HardwareDetector`: CLI hardware profile & recommended context | `src/hardware/detector.ts` | `hardware.test.ts` | `locode-core::hardware` | Unit test w/ synthetic profiles | UNIT_TESTED |
| FP-S28 | Library entry point re-exports | `src/index.ts` | (barrel) | `locode-core::lib` | Crate compile & workspace tests | UNIT_TESTED |
| FP-S29 | `ExecutionJournal`: versioned append-only event log, checksums, snapshot persistence | `src/journal/journal.ts` | `compaction.test.ts`, `edit-circuit-breaker.test.ts`, `journal-recovery.test.ts`, `verifier.test.ts` | `locode-core::journal` | Unit test + TS JSON fixture compat | UNIT_TESTED |
| FP-S30 | `JournalRecoveryManager`: interrupted tool & verification reconciliation, resume inspection report | `src/journal/recovery.ts` | `journal-recovery.test.ts` | `locode-core::journal` | Unit test for interrupted/partial logs | UNIT_TESTED |
| FP-S31 | Journal schema v1 event/payload/snapshot types | `src/journal/types.ts` | `journal-recovery.test.ts`, `verifier.test.ts` | `locode-core::journal` | Serde roundtrip against TS fixture | UNIT_TESTED |
| FP-S32 | `MCPManager`: `.mcp.json`/`mcp.json` discovery, explicit trust gate, stdio JSON-RPC 2.0 client, dynamic tool registration & cleanup | `src/mcp/manager.ts` | `mcp.test.ts`, `reliability-milestone.test.ts` | `locode-core::mcp` | Mock stdio JSON-RPC server integration test | INTEGRATION_TESTED |
| FP-S33 | MCP config types (`MCPServerConfig`, `MCPConfigFile`) | `src/mcp/types.ts` | `mcp.test.ts` (indirect) | `locode-core::mcp` | Serde roundtrip | UNIT_TESTED |
| FP-S34 | `AnthropicProvider`: Messages API, streaming SSE, tool_use/tool_result conversion, usage | `src/providers/anthropic.ts` | `provider-anthropic.test.ts`, `provider-factory.test.ts`, `provider-llamacpp.test.ts`, `regression-architecture-stabilization.test.ts` | `locode-core::providers::anthropic` | Local HTTP mock SSE test | INTEGRATION_TESTED |
| FP-S35 | Provider factory: `SUPPORTED_PROVIDERS`, default models/contexts, resolution, cloud detection, shared runtime | `src/providers/factory.ts` | `cloud-mode-relaxation.test.ts`, `llama-runtime.test.ts`, `provider-apinex.test.ts`, `provider-factory.test.ts`, `reliability-milestone.test.ts` | `locode-core::providers::factory` | Unit test covering all 12 provider IDs | UNIT_TESTED |
| FP-S36 | `GeminiProvider`: Gemini REST/SSE streaming, functionCall/functionResponse, thinking/usage | `src/providers/gemini.ts` | `provider-factory.test.ts`, `provider-gemini.test.ts`, `provider-llamacpp.test.ts`, `regression-architecture-stabilization.test.ts` | `locode-core::providers::gemini` | Local HTTP mock SSE test | INTEGRATION_TESTED |
| FP-S37 | `LlamaCppTurboQuantProvider`: `llama-server` `/v1/chat/completions` SSE, reasoning `<think>`, timings, tool rescue | `src/providers/llama-cpp.ts` | `llama-runtime.test.ts`, `provider-llamacpp.test.ts`, `regression-architecture-stabilization.test.ts`, `small-model.test.ts`, `tool-healing-safe.test.ts` | `locode-core::providers::llama_cpp` | Local HTTP mock SSE + rescue tests | INTEGRATION_TESTED |
| FP-S38 | `OllamaProvider`: native `/api/chat` & `/api/tags` NDJSON streaming | `src/providers/ollama.ts` | `provider-factory.test.ts`, `regression-architecture-stabilization.test.ts` | `locode-core::providers::ollama` | Local HTTP mock NDJSON test | INTEGRATION_TESTED |
| FP-S39 | `OpenAICompatibleProvider`: OpenAI/OpenRouter/Groq/NIM/APINex/LM Studio/vLLM SSE streaming, reasoning, usage | `src/providers/openai-compatible.ts` | `provider-factory.test.ts`, `provider-openai-streaming.test.ts`, `regression-architecture-stabilization.test.ts` | `locode-core::providers::openai_compatible` | Local HTTP mock SSE test | INTEGRATION_TESTED |
| FP-S40 | Tool argument parser: `splitTopLevelJsonObjects`, safe `recoverToolArguments`, prototype-pollution & identical-edit guards | `src/providers/tool-arguments.ts` | `eval-harness.test.ts`, `small-model-upgrade.test.ts`, `small-model.test.ts`, `tool-healing-safe.test.ts` | `locode-core::providers::tool_arguments` | Unit test covering all edge cases (§4.5) | UNIT_TESTED |
| FP-S41 | Provider trait, capabilities, stream chunks, normalized model request | `src/providers/types.ts` | 19 tests (shared interface) | `locode-core::providers::types` | Unit tests for default capabilities | UNIT_TESTED |
| FP-S42 | `RuntimeDetector`: `llama-server` binary discovery (`LOCODE_LLAMA_SERVER_PATH`, PATH, home) & flag probing | `src/runtime/detector.ts` | `llama-runtime.test.ts` | `locode-core::runtime::detector` | Unit test w/ fake executable & `--help` output | UNIT_TESTED |
| FP-S43 | `LlamaCppRuntime`: start/health/stop/restart lifecycle & `sanitizeExtraArgs` | `src/runtime/manager.ts` | `desktop-models.test.ts`, `llama-runtime.test.ts`, `provider-llamacpp.test.ts`, `regression-architecture-stabilization.test.ts`, `reliability-milestone.test.ts`, `security-hardening.test.ts`, `small-model.test.ts`, `tool-healing-safe.test.ts` | `locode-core::runtime::manager` | Unit test + mock child server lifecycle | INTEGRATION_TESTED |
| FP-S44 | Pricing table, preflight cost estimate, usage cost reconciliation | `src/runtime/pricing.ts` | `execution-policy-milestone.test.ts`, `journal-recovery.test.ts`, `provider-apinex.test.ts` | `locode-core::runtime::pricing` | Unit test | UNIT_TESTED |
| FP-S45 | Inference & harness execution profiles (`ultra-context`, `performance`, `large-context`, `balanced`; `local-conservative`, `local-turbo`, `cloud-frontier`, `hybrid`) | `src/runtime/profiles.ts` | `execution-policy-milestone.test.ts`, `hardware.test.ts`, `llama-runtime.test.ts`, `regression-architecture-stabilization.test.ts` | `locode-core::runtime::profiles` | Unit test | UNIT_TESTED |
| FP-S46 | `MultiStrategyEditEngine`: exact, line-number strip, whitespace/reindent, anchor context, unified diff, fuzzy hunk, closest-match diagnostic | `src/tools/edit-engine.ts` | `edit-engine.test.ts` | `locode-core::tools::edit_engine` | Unit test covering all 7 tiers & ambiguity errors | UNIT_TESTED |
| FP-S47 | File tools: `view_file`, `batch_read_files`, `write_file`, `edit_file`, `multi_edit_file` | `src/tools/file-ops.ts` | `agent-reliability.test.ts`, `assertion-guard.test.ts`, `cloud-mode-relaxation.test.ts`, `edit-engine.test.ts`, `harness-hardening.test.ts`, `regression-architecture-stabilization.test.ts`, `tools.test.ts` | `locode-core::tools::file_ops` | Unit + temp-dir integration tests | INTEGRATION_TESTED |
| FP-S48 | Tool registry (`12` built-ins + dynamic register/unregister + Ollama schema export) | `src/tools/index.ts` | `desktop-experience.test.ts`, `reliability-milestone.test.ts`, `small-model-upgrade.test.ts`, `small-model.test.ts`, `tool-healing-safe.test.ts`, `turn-executor-chunked-parallel.test.ts`, `turn-executor.test.ts`, `vector-index.test.ts` | `locode-core::tools::index` | Unit test | UNIT_TESTED |
| FP-S49 | Search tools: `list_dir`, `search_code` (gitignore-aware + binary check `isBinaryBuffer`) | `src/tools/search.ts` | `search.test.ts`, `security-hardening.test.ts`, `tools.test.ts` | `locode-core::tools::search` | Unit test on temp repo w/ `.gitignore` & binary files | UNIT_TESTED |
| FP-S50 | Security guards: `resolveSafePath`, command classifier (`deny`/`ask`/`allow`), SSRF static + DNS-pinned IPv4/IPv6 validator | `src/tools/security.ts` | `execution-policy-milestone.test.ts`, `reliability-milestone.test.ts`, `security-hardening.test.ts`, `security-review-fixes.test.ts`, `security.test.ts` | `locode-core::security` | Exhaustive unit test matrix (§4.1, §4.3, §4.4) | UNIT_TESTED |
| FP-S51 | `semantic_search` tool wrapper over `LocalVectorIndex` | `src/tools/semantic-search.ts` | `vector-index.test.ts` | `locode-core::tools::semantic_search` | Integration test w/ `vector_index` | INTEGRATION_TESTED |
| FP-S52 | `delegate_task` tool wrapper over `SubagentRunner` | `src/tools/subagent.ts` | `subagents.test.ts` | `locode-core::tools::subagent` | Integration test | INTEGRATION_TESTED |
| FP-S53 | `run_command`: sandbox wrapper (`bwrap`/`sandbox-exec`), Windows `wc -l` shim & PowerShell auto-detect, sanitized env, timeout/cancel, Job Object / POSIX group kill, output collapse/redaction | `src/tools/terminal.ts` | `execution-policy-milestone.test.ts`, `review-session.test.ts`, `run-command.test.ts`, `security-hardening.test.ts`, `security-review-fixes.test.ts`, `security.test.ts`, `tools.test.ts` | `locode-core::tools::terminal` | Unit + process-tree termination tests (§4.12) | INTEGRATION_TESTED |
| FP-S54 | Web tools: `safeFetchText` (DNS-pinned socket, redirect re-check, byte cap), `fetch_web`, `search_web` | `src/tools/web.ts` | `reliability-milestone.test.ts`, `security-hardening.test.ts`, `web.test.ts` | `locode-core::tools::web` | Local HTTP mock + SSRF redirect rejection tests | INTEGRATION_TESTED |
| FP-S55 | Core types (`ToolDefinition`, `ChatMessage`, `ChatImage`, `ProviderType`, `ThinkingLevel`, `AgentContext`) | `src/types.ts` | 31 tests (shared types) | `locode-core::types` | Serde roundtrip tests | UNIT_TESTED |
| FP-S56 | CLI slash commands (all 30+ commands/aliases incl. `/undo`, `/verify`, `/commit`, `/stats`, `/key`, `/provider`, `/context`, `/profile`, `/mode`, `/memory`, `/fork`, `/sessions`, `/resume`, `/journal`, `/theme`, `/diff`) | `src/ui/commands.ts` | `slash-commands.test.ts`, `ui-features.test.ts` | `locode-cli::commands` | Command dispatch unit tests | UNIT_TESTED |
| FP-S57 | Diff viewer: workspace diff stats, summary, colorized diff, TUI viewer | `src/ui/diff-viewer.ts` | `diff-viewer.test.ts` | `locode-cli::diff_viewer` | Unit test w/ temp git repo | UNIT_TESTED |
| FP-S58 | Interactive REPL prompt reader | `src/ui/prompt.ts` | `prompt.test.ts` | `locode-cli::prompt` | Unit / non-TTY smoke test | UNIT_TESTED |
| FP-S59 | `TerminalRenderer` (header, HUD, spinner, tool call/result, diff, markdown, telemetry) | `src/ui/renderer.ts` | 16 tests (shared interface) | `locode-cli::renderer` | Unit tests w/ buffer sink | UNIT_TESTED |
| FP-S60 | Theme palettes (`terracotta`, `nord`, `emerald`, `monokai`, `dracula`, `minimal`) + `~/.locode/theme` persistence | `src/ui/theme.ts` | `theme-and-palette.test.ts`, `ui-features.test.ts` | `locode-cli::theme` | Unit test | UNIT_TESTED |
| FP-S61 | Config utils: `~/.locode/.env` read/write, empty-key cleanup, prefix-based provider detection, masking, `opencode.json`/`config.json` loader | `src/utils/config.ts` | `anti-stall-and-opencode-compat.test.ts`, `provider-apinex.test.ts`, `provider-factory.test.ts`, `slash-commands.test.ts` | `locode-core::config` | Unit test w/ temp home dir | UNIT_TESTED |
| FP-S62 | Secret redactor: sensitive & unredactable files, key-name heuristic, structured JSON/KV/URL redaction, PEM/API key/Bearer patterns, message + tool_calls scrubber | `src/utils/secret-redactor.ts` | `execution-policy-milestone.test.ts`, `journal-recovery.test.ts`, `reliability-milestone.test.ts`, `security-hardening.test.ts`, `security-review-fixes.test.ts` | `locode-core::secret_redactor` | Exhaustive unit test matrix (§4.2) | UNIT_TESTED |
| FP-S63 | Universal tool-call rescue parser (`<tool_call>`, `<function=...>`, markdown fenced JSON, Python kwargs, embedded JSON, bare JSON) | `src/utils/tool-parser.ts` | `tool-parser.test.ts` | `locode-core::tool_parser` | Unit test for all 6 rescue formats | UNIT_TESTED |
| FP-S64 | Unified version constant (`LOCODE_VERSION = 0.5.0`) | `src/version.ts` | `version.test.ts` | `locode-core::version` | Assert `locode-cli --version` == `0.5.0` | UNIT_TESTED |

---

## 3. Desktop Backend Parity Matrix (`desktop/*.ts` — 23 Files)

| ID | Feature | TS Source | Existing Tests | Rust Target | Verification Method | Status |
| --- | --- | --- | --- | --- | --- | --- |
| FP-D01 | In-process desktop RPC router (13 `rpcHandlers` keys + 14 non-RPC types + `chats.json` 32 MB atomic store + `readImage` magic-byte/allowlist + `contextAgents` LRU cap 3 + `generateCommitMessage` fallback) | `desktop/agent.ts` | (covered via bridge contract) | `locode-core::desktop_store::host` + `locode-desktop::bridge` | In-process `DesktopHost` + `Worker` contract tests (101 RPC ops, 14 req types) | INTEGRATION_TESTED |
| FP-D02 | Autotune: hybrid memory flags, extra-arg merge, optimal launch plan builder, candidate sweep | `desktop/autotune.ts` | `desktop-tensor-spill.test.ts`, `desktop-tuning-integration.test.ts` | `locode-core::runtime::autotune` | Unit test matrix matching TS snapshots | UNIT_TESTED |
| FP-D03 | Calibration: deterministic hardware fingerprint, working-config cache (30d TTL, atomic write), stale prune, speed measure | `desktop/calibration.ts` | `desktop-inference.test.ts`, `desktop-moe-autotune.test.ts`, `desktop-tuning-integration.test.ts`, `desktop-workspace.test.ts` | `locode-core::runtime::calibration` | Unit test + TS JSON fixture roundtrip | UNIT_TESTED |
| FP-D04 | Catalog: model catalog, quant fit/recommendation, context/thinking presets, KV & flash-attn compatibility, `stripBlockedExtraArgs`, disk-space & SHA-256 verify | `desktop/catalog.ts` | `desktop-cuda-and-gsq.test.ts`, `desktop-inference.test.ts`, `desktop-models.test.ts`, `desktop-moe-autotune.test.ts`, `desktop-tuning-integration.test.ts` | `locode-core::runtime::catalog` | Unit tests | UNIT_TESTED |
| FP-D05 | Changes: unified hunk parsing, selective hunk apply/decide, external modification conflict detection, task grouping, checkpoints, snapshot retention policy | `desktop/changes.ts` | `desktop-backend-ops.test.ts`, `desktop-experience.test.ts` | `locode-core::desktop_store::changes` | Unit test w/ temp dir + conflict fixtures | UNIT_TESTED |
| FP-D06 | Managed CUDA 12.4 runtime (`b13598`): manifest, status, DLL preflight, download/SHA-256/extract/install, remove guard | `desktop/cuda-runtime.ts` | `desktop-cuda-and-gsq.test.ts` | `locode-core::runtime::cuda_runtime` | Unit test w/ mocked archive & checksum fail | UNIT_TESTED |
| FP-D07 | Guided demo workspace creator & verifier | `desktop/demos.ts` | `desktop-experience.test.ts` | `locode-core::desktop_store::demos` | Unit test | UNIT_TESTED |
| FP-D08 | Diagnostics bundle exporter (JSON + Markdown) with home-path & secret redaction | `desktop/diagnostics.ts` | `desktop-metrics-discovery.test.ts` | `locode-core::desktop_store::diagnostics` | Unit test verifying zero leaked secrets/user paths | UNIT_TESTED |
| FP-D09 | Local model discovery: default dirs, fast fingerprint, recursive GGUF scan, Ollama manifest hints, duplicate groups, catalog recommendations | `desktop/discovery.ts` | `desktop-metrics-discovery.test.ts` | `locode-core::runtime::discovery` | Unit test on temp model dirs | UNIT_TESTED |
| FP-D10 | GGUF v2/v3 parser: bounded reader, header/count validation, `recurrent_layers` bool array, split shards, tensor layout hook, `validateGGUF`/`validateGGUFHeader` | `desktop/gguf.ts` | `desktop-inference.test.ts`, `desktop-moe-autotune.test.ts`, `desktop-tensor-spill.test.ts`, `desktop-tuning-integration.test.ts` | `locode-core::runtime::gguf` | Synthetic GGUF binary tests (§4.7) | UNIT_TESTED |
| FP-D11 | Desktop Git ops: porcelain-z parser, branch header, info/status/branches/checkout/diff/log/stage/unstage/commit/discard/stash/init/diff summary (no shell interpolation) | `desktop/git.ts` | `desktop-backend-ops.test.ts` | `locode-core::desktop_store::git` | Integration tests w/ real temp git repo | INTEGRATION_TESTED |
| FP-D12 | Image extension -> MIME map | `desktop/image-formats.ts` | (used by `workspace.ts`, `agent.ts`) | `locode-core::desktop_store::image_formats` | Unit test | UNIT_TESTED |
| FP-D13 | Local inference manager: library scan, activation, failure classification & recovery loop, thinking caps, hardware enumeration, engine dispatch | `desktop/local.ts` | `desktop-inference.test.ts`, `desktop-moe-autotune.test.ts`, `desktop-ple.test.ts`, `desktop-tensor-spill.test.ts`, `desktop-tuning-integration.test.ts` | `locode-core::runtime::local` | Unit tests + local mock `llama-server` | INTEGRATION_TESTED |
| FP-D14 | Memory estimator: 4 optimization presets, thread formula, KV bytes/elem, weight split, load estimate, safe GPU layers | `desktop/memory.ts` | `desktop-inference.test.ts` (indirect) | `locode-core::desktop_store::memory` | Parity tests comparing numeric outputs vs TS | UNIT_TESTED |
| FP-D15 | Inference metrics store: ring buffer (`max=500`), filter/query, mean/median/p95/min/max, model summary, config comparison, JSON/CSV export, clear | `desktop/metrics.ts` | `desktop-metrics-discovery.test.ts` | `locode-core::desktop_store::metrics` | Unit test + TS JSON fixture compat | UNIT_TESTED |
| FP-D16 | Standalone PLE Engram table discovery (`*-engram-*.gguf`), `--ple` help flag check, arg builder | `desktop/ple.ts` | `desktop-ple.test.ts` | `locode-core::runtime::ple` | Unit test covering all edge cases (§4.9) | UNIT_TESTED |
| FP-D17 | Prompt templates: 6 built-ins, CRUD, duplicate, pin (incl. built-in pins), `{{file|selection|diff|cwd}}` render, caps (200 / 4 MB) | `desktop/prompts.ts` | `desktop-prompts.test.ts` | `locode-core::desktop_store::prompts` | Unit test + TS JSON fixture compat | UNIT_TESTED |
| FP-D18 | Hardware-aware catalog fit evaluation & quant ranking | `desktop/recommendations.ts` | `desktop-tuning-integration.test.ts` | `locode-core::runtime::recommendations` | Unit test | UNIT_TESTED |
| FP-D19 | Strata engine integration: runtime discovery, supported arch check, pack inspect/prep, engine selection, uniform profile buffer, env/args builder | `desktop/strata.ts` | `desktop-strata.test.ts` | `locode-core::runtime::strata` | Unit test w/ fake runtime dirs | UNIT_TESTED |
| FP-D20 | System commit/available RAM probe with caching (`parseWindowsCimMemory` / Win32 API) | `desktop/sysmem.ts` | `desktop-tuning-integration.test.ts` | `locode-core::runtime::sysmem` | Unit test | UNIT_TESTED |
| FP-D21 | Tensor span measurement, shard merge, dense FFN `-ot <regex>=CPU` spill planner & decade alternation | `desktop/tensors.ts` | `desktop-tensor-spill.test.ts` | `locode-core::runtime::tensors` | Unit test covering all edge cases (§4.8) | UNIT_TESTED |
| FP-D22 | Multi-shell PTY terminal manager (`portable-pty`), session limits, shutdown epoch race safety, listening port discovery (`netstat`/`tasklist`/`lsof`) | `desktop/terminal.ts` | `desktop-backend-ops.test.ts` | `locode-core::desktop_store::terminal` | Unit + ConPTY spawn/write/resize/kill test (§4.11) | INTEGRATION_TESTED |
| FP-D23 | Workspace ops: listing w/ gitignore, read/inspect/imagePreview, optimistic save (`WorkspaceConflictError`), create/rename/move/delete, search/replace, pins, reveal, snapshots | `desktop/workspace.ts` | `desktop-backend-ops.test.ts`, `desktop-workspace.test.ts` | `locode-core::desktop_store::workspace` | Integration tests w/ temp workspace & conflict cases | INTEGRATION_TESTED |

---

## 4. Critical Module Edge Cases (Must-Pass Invariants)

### 4.1 `resolveSafePath` (`src/tools/security.ts`)
- Lexical containment check inside `normalize(resolve(cwd))` with trailing separator guard (prevents `/repo` matching `/repo-evil`).
- Case-insensitive comparison on Windows (`win32`) including drive-letter checks.
- Existing target: `lstat` symlink check resolves relative targets against `dirname(resolved)` and validates both `realLinkTarget` and `realTarget` against `realpath(cwd)` (catches symlinks AND Windows NTFS junctions).
- Non-existent target (`ENOENT`, e.g., `write_file`): walks up to deepest existing ancestor directory and verifies `realpath(ancestor)` is still inside `realCwd`.
- `allowOutside = true` bypasses containment only when explicitly permitted by policy.

### 4.2 Secret Redactor (`src/utils/secret-redactor.ts`)
- `isSensitiveFile`: `.env` / `.env.*`, `.pem/.key/.pkcs12/.p12/.pfx/.jks/.keystore/.kdbx/.ovpn/.der`, `id_{rsa,dsa,ecdsa,ed25519}`, credential basenames (`credentials.json`, `client_secret.json`, `secrets.json`, `auth.json`, `token.json`, `secrets.yaml/.yml`, `secret.yaml/.yml`, `.npmrc`, `.netrc`, `.dockercfg`, `service-account*`, `service_account*`), `.aws/credentials`, `.docker/config.json`, `.ssh/`, `.gnupg/`.
- `isUnredactableSensitiveFile`: excludes inert templates (`.env.example`, `.env.sample`, `.env.template`, `.env.dist`) and `.ssh/*.pub` public keys; includes `.env`, `.key`, private/secret/key/`id_*` `.pem`, binary keystores, and credential directories.
- `isSensitiveKeyName`: catches camelCase & segment-delimited secrets (`apiToken`, `userAuth`, `db_pass`, `jwt_secret`) without false positives on `author`, `keyboard`, `tokens`, `tokenizer`, `hotkey`.
- `redactStructuredContent`: recursively redacts JSON string values under sensitive keys; single-line-safe KV/`export KEY=...` redaction (no cross-line swallowing); URL query params (`?token=`, `api_key=`, `apikey=`, `secret=`, `password=`, `access_token=`, `auth=`).
- `redactSecrets`: PEM/PGP private key blocks, API prefixes (`sk_live_`/`rk_live_`, `sk-ant-`, `sk-or-v1-`, `sk-`/`sk-proj-`, `AIza`, `gsk_`, `nvapi-`, `hf_`, `glpat-`, `npm_`, `pypi-`, `ghp_`/`gho_`/`ghu_`/`ghs_`/`ghr_`, `github_pat_`, `xox[baprs]-`, `AKIA`/`ABIA`/`ACCA`/`ASIA`), credentialed DB/HTTP URLs, `Bearer` tokens (`>= 15` chars), generic key/token/password assignments (`>= 6` chars).
- `redactSecretsFromMessages`: scrubs string & multimodal array `content` plus `tool_calls[].function.arguments` (both JSON string and object forms).

### 4.3 Command Filter (`src/tools/security.ts`)
- Unconditional `deny`: disk formatters (`mkfs`, `fdisk`, `parted`, `gdisk`, `sfdisk`, `format`, `diskpart`, `format-volume`, `clear-disk`, `initialize-disk`), `shutdown`/`reboot`/`init 0`/`halt`/`stop-computer`/`restart-computer`, Windows `format X:`, `rd /s /q` or `del /f /s /q` on root/drive, `git clean -*x`, `dd` writing to `/dev/*` except `null`/`zero`/`full`/`urandom`/`random`/`stdout`/`stderr`.
- Wrapper unwrapping: strips inline `VAR=val` assignments and `env`, `sudo` (`-u`/`-g`), `command`, `exec`, `nohup`, `nice` (`-n`), `time` before checking normalized command name (collapsing backslash escapes like `r\m` and stripping `.exe`/`.cmd`/`.bat`).
- Destructive deletion detection: POSIX `rm` (`-r -f`, `-fr`, `--recursive --force`, quoted targets), PowerShell `Remove-Item`/`ri` (`-Recurse`/`-r`, `-Force`/`-fo`, `-Path`/`-LiteralPath`), POSIX `find <target> -delete` targeting `/`, `\`, `/*`, `~`, `*`, `$HOME`, `${HOME}`, `X:\`, `$env:USERPROFILE`/`SYSTEMROOT`/`WINDIR`/`HOMEDRIVE`, `%USERPROFILE%`, or repeated slashes.
- Compound splitting: `splitCompoundCommands` splits on `;`, `\n`, `\r`, `&&`, `||`, `|` while respecting quotes and escapes; any `deny` in any branch denies the entire chain.
- Substitutions & inline scripts: `extractCommandSubstitutions` (`$(...)`, `` `...` ``, `<(...)`, `>(...)`), `extractInlineScripts` (`sh/bash/zsh -c`, `powershell/pwsh -Command/-EncodedCommand` with UTF-16LE base64 decode, `cmd /c /k`, `node/tsx/python/perl/ruby/php -e/-c/-r`, `deno eval`, nested `system`/`exec`/`eval`); inner `deny` propagates to outer `deny`; otherwise returns `ask`.
- `isBase64OrHexDecodePipe`: flags `base64 -d` / `xxd -r` / `openssl enc -d` piped to interpreter, PowerShell `FromBase64String` + `iex`, Python `b64decode` + `exec`/`subprocess`, Node `Buffer.from(...,'base64')` + `eval`/`child_process`.
- Recursion guard: `depth > 8` fails to `ask`.

### 4.4 SSRF / DNS Guard (`src/tools/security.ts`)
- `normalizeHostname`: trims, lowercases, strips IPv6 brackets `[...]`, strips zone ID (`%eth0` / `%25eth0`), strips trailing FQDN dots.
- Only `http:` and `https:` protocols permitted.
- Static blocks: `localhost`, `*.localhost`, `127.0.0.1`, `::1`, `0.0.0.0`, `169.254.169.254`, `metadata.google.internal`, `metadata`.
- IPv4 blocks: `0/8`, `10/8`, `127/8`, `100.64/10`, `169.254/16`, `172.16/12`, `192.0.0/24`, `192.0.2/24`, `192.168/16`, `198.51.100/24`, `203.0.113/24`, `224/4`, `240/4`, `255.255.255.255`.
- IPv6 blocks (expanded to 8×16-bit hextets, fail-closed on unparseable): `::`, `::1`, `::ffff:0:0/96` & `::/96` (delegated to IPv4 check for both dotted-quad and hex forms), `64:ff9b::/96` (delegated), `64:ff9b:1::/48`, `100::/64`, `2001:db8::/32`, `2002::/16` (delegated), `fc00::/7`, `fe80::/10`, `fec0::/10`, `ff00::/8`.
- DNS resolution checks ALL returned A/AAAA records and returns pinned addresses so HTTP socket connects directly to verified IPs (preventing DNS rebinding).

### 4.5 Glued JSON Splitting & Safe Argument Recovery (`src/providers/tool-arguments.ts`)
- `splitTopLevelJsonObjects`: O(n) single-pass scanner tracking quotes, backslash escapes, and brace depth; requires first char `{` and last char `}`; rejects empty, truncated, unbalanced, trailing garbage, non-object JSON (arrays/primitives), and non-finite numbers (`NaN`/`Infinity`); never invents missing quotes or braces.
- `recoverToolArguments`: only applies safe non-inventive repairs — full/embedded markdown fence stripping, control-char escaping inside strings, trailing-comma stripping outside strings, single unambiguous top-level object extraction.
- Returns specific `multiple_objects` error when glued objects are detected.
- Rejects `__proto__`, `constructor`, `prototype` keys at raw-text and nested-object levels.
- Rejects identical `edit_file` (`target_content === replacement_content`).
- Enforces schema `required`, primitive/array/object types, finite numbers, integers, and `enum` values.

### 4.6 Edit Circuit Breaker (`src/engine/recovery-controller.ts`)
- Per-file state machine: `closed -> open -> half_open -> locked` (path normalized, case-insensitive on Windows).
- `seedFileHash` records pre-edit SHA-256 so the **first** `A -> B -> A` revert trips oscillation immediately.
- Keeps last `MAX_PAST_HASHES = 8` SHA-256 hashes per file.
- `oscillation`: reverting to any hash in `pastHashes` increments `oscillationCount` and sets `openedReason = 'oscillation'`; transitions `closed -> open`, and `half_open` or `oscillationCount >= 2` -> **`locked`**.
- `churn`: trips when `editCount > maxEditChurn` (default local `6`, cloud `20`) **AND** `staleErrorEdits >= minStaleEdits` (default local `3`, cloud `5`); `half_open` with `halfOpenEditsUsed >= 1` -> **`locked`**.
- `checkEditAllowed`: `open` blocks blind edits; `locked` permanently blocks edits for the turn.
- `recordInspection`: file read (`view_file`/`batch_read_files`/`grep_search`/`search_code`) on the path moves `open -> half_open`; broad `run_command` (no single path) moves ONLY `churn`-opened breakers (prevents `node --test -> flip -> node --test` oscillation loop). **Never** unlocks `locked`.
- `recordVerificationOutcome`: pass resets `staleErrorEdits = 0` and closes `half_open`; changed error signature resets `staleErrorEdits = 0` and closes `churn`-opened `half_open`.

### 4.7 Hybrid Recurrent KV Accounting (`desktop/gguf.ts` + `desktop/memory.ts`)
- Bounded GGUF v2/v3 parser (`HEADER_MIN_BYTES = 24`, `DEFAULT_MAX_KV_ENTRIES = 2048`, `DEFAULT_MAX_SCAN_BYTES = 64 MiB`, `MAX_KEY_BYTES = 1024`, `MAX_STRING_VALUE_BYTES = 16 MiB`, tolerates versions up to 10 with warning on > 3).
- Reads `*.attention.recurrent_layers` BOOL array (count `1..=8192`; validates every byte `<= 1`), storing `_locode.recurrent_layer_count` and `_locode.attention_layer_count` so KV cache memory scales only with attention layers instead of all layers.
- Skips huge non-scalar arrays (e.g., 256K tokenizer table, > 500,000 entries -> `metadataTruncated = true`).
- Validates split GGUF shards (`-00001-of-0000N.gguf`), rejects non-primary shard selection & missing shards, merges tensor layouts across up to 128 shards verifying `split.tensors.count`.

### 4.8 Dense FFN `-ot` Tensor Spill (`desktop/tensors.ts`)
- `measureTensors`: sorts tensors by offset, validates power-of-2 alignment `1..=65536`, rejects `offset % alignment != 0`, `entries[0].offset != 0`, or `span < ceil(elements / 8)`. Tracks `groups` (`ngram`, `experts`, `shared`, `router`, `attention`, `embedding`, `output`, `ffn`, `other`), `layers[]`, `routed[]`, `ffn[]`.
- `planTensorOverrides`: returns `None` when `isMoe`, `layout.experts > 0`, `overflowMb <= 0`, `fixedGpuMb >= vramBudgetMb`, or spilled weights still don't fit VRAM.
- Uses measured per-layer `layout.ffn` spans when present, otherwise architecture-estimated FFN ratio clamped to `[0.35, 0.75]` (default `0.62`).
- Ranks layers by largest FFN span descending (tie-break lower layer index), emits compact decade-grouped alternation (`formatLayerAlternation`) compatible with both JS `RegExp` and llama.cpp `std::regex`: `-ot ^blk\.<alt>\.ffn_(gate|up|down|gate_up)\.=CPU`.

### 4.9 `--ple` Engram Discovery (`desktop/ple.ts`)
- Matches `^(.+)-engram-(.+)\.gguf$` (case-insensitive) in model directory (location rank 0) and direct non-symlink `engram/` subdirectory (location rank 1).
- Exact stem match (with split suffix stripped) = rank 0; quant-stripped stem match = rank 1.
- Rejects dotfiles, temp/partial names (`.part`/`.tmp`/`.partial`/`.download`/`.incomplete`/`.crdownload`), symlinks, non-files, 0-byte files, paths escaping `realpath(modelDir)`, self-match, and invalid GGUF headers.
- `supportsPleFlag`: checks `llama-server --help` output for `--ple` token boundary.
- `hasExplicitPleFlag`: detects `--ple` / `--ple=...` stopping at `--`.
- `buildPleArgs`: emits `["--ple", plePath]` only when supported, non-empty, no NUL, does not start with `-`, and not already specified.

### 4.10 `oxc_parser` Fast Syntax Check (`src/agent/verifier.ts`)
- Replaces `esbuild.transformSync` with `oxc_parser` for `.ts`, `.tsx`, `.js`, `.jsx`, `.mjs`, `.cjs` (plus `serde_json` for `.json`).
- Returns structured diagnostics `{ file, line, message, code }` with elapsed `durationMs`.
- `runFastLint`: runs in-memory check first; falls back to `python -m py_compile` for `.py`, `typecheck`/`check`/`lint`/`tsc --noEmit` for Node/TS, `cargo check` for Rust. If workspace command fails without mentioning `targetFile`, status MUST be **`inconclusive`** (never falsely `passed`).
- `sanitizeErrorOutput`: strips npm boilerplate, locates high-signal failure section (`failing tests:`, `FAILURES`, `AssertionError`, `error TS\d+`), preserves start + tail of failure section under char budget (`default 2500`).

### 4.11 ConPTY Multi-Shell Terminal (`desktop/terminal.ts`)
- Profiles: Windows (`powershell`, `pwsh`, `cmd`, `git-bash`, `wsl`), POSIX (`zsh`, `bash`, `sh`), 30s cache with forced refresh.
- Limits: `MAX_SESSIONS_TOTAL = 16`, `MAX_SESSIONS_PER_PROJECT = 8`, `clampSize` `[2, 1000]` (defaults `80x24`), session ID `<= 128` chars.
- Race safety: `shutdownEpoch` + `pendingStarts` cancellation ensures closing/unmounting during async PTY spawn kills any late-spawned child immediately.
- Sanitizes env (strips `API_KEY`, `SECRET`, `TOKEN`, `PASSWORD`, `CREDENTIAL`, `PRIVATE_KEY`, `NODE_OPTIONS`).
- Listening port detection: shell-free `netstat.exe -ano -p TCP` + `tasklist.exe /FO CSV /NH` on Windows, `lsof -iTCP -sTCP:LISTEN -n -P` on POSIX; flags common dev ports & dev runtimes.

### 4.12 Windows Job Object Cleanup (`desktop/src-tauri/src/bridge.rs` + `src/tools/terminal.ts`)
- Win32 `JobObject` with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` (`0x2000`), verified struct size (`144` bytes on 64-bit, `112` on 32-bit).
- Applied to every child spawned by `run_command` and managed `llama-server` / `strata` processes (replaces `taskkill /F /T /PID` fallback; POSIX uses `process_group(0)` + `kill(-pid, SIGKILL)`).
- Non-blocking drop: closes stdin via `try_lock`, waits up to `40 x 50ms` (2s) gracefully, then kills and drops the Job Object handle to guarantee zero orphaned grandchildren.

### 4.13 `SubagentRunner` Parent Approval Inheritance (`src/agent/subagents/runner.ts`)
- Fail-closed approval inheritance: `auto_approve = config.auto_approve.or(context.auto_approve).unwrap_or(false)` (never hardcoded `true`).
- Enforces `read_only = true` for `explorer` and `architect` roles in `PermissionEngine`.
- Clamps `max_steps` to `[1, 10]` (default `5`); enforces `SUBAGENT_ALLOWED_TOOLS[role]` allowlist; rejects unknown/disallowed tools and halts remainder of failed batch.
- Redacts secrets from all tool outputs before returning to subagent history.
- Forces final no-tool synthesis prompt on `max_steps` exhaustion with deterministic fallback summary.

### 4.14 `SKILL.md` Loader (`src/agent/skills.ts`)
- Root precedence: `<cwd>/.locode/skills`, `<cwd>/.agents/skills`, `extraDirs`, `<home>/.agents/skills`, `<home>/.gemini/config/skills`.
- Default `maxSkills = 32`; deduplicates by parsed `name` (or directory name fallback), sorted alphabetically.
- Normalizes CRLF; parses YAML frontmatter `name` & `description` (stripping surrounding quotes); truncates `description` to 220 chars.
- Progressive disclosure: index exposes only `name: description` (~20–40 tokens/skill); full body loaded only via `loadSkillBody`.

### 4.15 `ReviewSession` (`src/agent/review.ts`)
- Tool allowlist: `view_file`, `search_code`, `list_dir` only; inspection cap `attempts < 10`.
- `view_file` (when `!outline`): one file per batch, max 80 lines per range (`end <= start + 79`), trims/advances past already-covered intervals, rejects ranges after known EOF or fully covered.
- Duplicate inspection signature guard (sorted arg keys).
- Assessment gate: after a successful `view_file`, `pendingEvidence` blocks further inspections until model responds with one line: `FINDING: <file:line ...>` (stored up to 8 findings, 500 chars each; if truncated requires second line) or `CLEAR`; any other text increments `unassessedRanges`.
- Budget trimming preserves system tail & trims longest message down to 32 chars if needed.
- `report()` outputs findings, inspected line coverage, assessed/unassessed counts, pending flag, and "Remaining areas are unverified."

---

## 5. Evaluation Harnesses (Parity Gate Tools)

| Script | Mode | Purpose |
| --- | --- | --- |
| `scripts/local-edit-eval.ts` | `--offline` (deterministic scripted provider) | 4 tasks: `single-file-bugfix`, `multi-file-edit`, `readonly-question`, `refactor-and-test`. Checks completion, first-attempt rate, mode accuracy, tool/invalid/blocked calls, unnecessary files. |
| `scripts/coding-bench.ts` | Live local/remote model | 5 hidden-grader tasks: `retry-queue-scheduler`, `csv-parser-edge`, `lru-ttl-cache`, `semver-resolver`, `log-redactor`. |
