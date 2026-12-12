# IntelliRouter — Architecture and Design Decisions

**Research:** IntelliRouter: SLM–LLM Collaborative Agent Systems for cost and latency optimization (LJMU MSc ML & AI)

**Repository:** `projeshMondal/IntelliRouter05` (private), branch `main`  
**Reviewed baseline:** [61st commit](https://github.com/projeshMondal/IntelliRouter05/commit/e6b5b1803e359599af6094b661ba886f5c7524f3), `e6b5b1803e359599af6094b661ba886f5c7524f3`, 5 December 2026, 12:50:42 IST.  
**Companions:** [DEVELOPMENT_STATE.md](DEVELOPMENT_STATE.md), [TRAINING_AND_EXPERIMENTS.md](TRAINING_AND_EXPERIMENTS.md), [NEW_CHAT_HANDOVER.md](NEW_CHAT_HANDOVER.md).

This replaces the November 19 architecture handover (8th commit). It consolidates earlier design decisions, the current module inventory, selected source implementations and the latest committed preparation artifacts. It distinguishes implemented collection/dispatch, offline ML experiments, and proposed live routing. It is not a claim that every source line or binary artifact has been independently audited or that a final router is deployed.

## 1. Purpose and boundaries

IntelliRouter selects a local small language model (SLM) or cloud large language model (LLM) **for each model inference**, rather than assigning one model permanently to an agent or routing the entire user request once. The goal is to preserve task performance while improving the quality, latency and cost trade-off in collaborative multi-agent execution. Local inference is not assumed to be faster or free in total economic terms.

The initial research proposal included RouterBench, MT-Bench and WildChat-related routing data. The implementation moved to AWS Multi-Agent Collaboration Scenarios (MACS) and MASEval, because the router requires multi-agent inference steps, tool calls, branch context and evolving graph state. Travel and mortgage are the implemented training domains. Software development is a possible extension, not part of the current combined training or held-out test cohort.

The intended router considers current trigger/task, relevant branch history, graph state, and eventually uncertainty, model economics and cache state. **Current ML target is the predicted quality gap** from trigger, history and structural features. Confidence, dynamic latency/cost/cache-aware selection, repeat-failure escalation as a live rule, and final end-to-end comparative testing are not established as integrated production behavior at this commit.

Do not modify the execution prompt just to compute routing features. Feature projection and execution message construction are separate concerns. Preserve the original upstream MASEval and MACS trees; project-specific integration belongs in `baselines/`, `intellirouter/`, notebooks and tests.

## 2. System overview

```mermaid
flowchart TD
    A[MACS scenario / MASEval runner] --> B[LangGraph supervisor and agents]
    B --> C[LangChain chat model adapter]
    C --> D[RandomRouter / forced backend dispatch]
    D --> E[Local SLM - Ollama]
    D --> F[Cloud LLM - OpenAI compatible]
    B --> G[Callbacks and trace store]
    C --> G
    E --> G
    F --> G
    G --> H[Evolving execution graph]
    G --> I[Branch-scoped event replay]
    H --> J[Decision context and graph features]
    I --> K[Incremental event embeddings]
    J --> L[Pre-inference feature capture]
    K --> L
    C --> M[Primary workflow + shadow replay]
    M --> N[Joint LLM judge v3.2]
    L --> O[Paired inference dataset]
    N --> O
    O --> P[Preparation / grouped nested CV]
    P --> Q[Offline MLP quality-gap predictor]
    Q -. future integration .-> D
    B --> R[MASEval workflow evaluation]
```

The diagram shows logical data flow, not a synchronous call stack. The offline model currently does not replace `RandomRouter` in the live dispatch path. Callback-time capture may occur after backend choice, but must contain only evidence available before the response. Actual live routing requires an efficient feature builder at or before dispatch.

## 3. Runtime and model dispatch

Reference implementation: Windows 11, PowerShell, VS Code/Jupyter, `uv`, Python 3.12, local Ollama, cloud OpenAI-compatible API, LangChain/LangGraph and MASEval. API keys supplied through environment variables, not committed. Use `http://127.0.0.1:11434/v1` for Ollama (historical localhost connection overhead was observed). Do not infer deployment latency from a single sample.

Latest mortgage repeat-3 notebook (`25_macs_mortgage_training_repeat3.ipynb`) config:

| Role | Configured model / value |
|---|---|
| Local candidate | `qwen2.5:7b` |
| Cloud candidate | `gpt-4.1-mini` |
| Joint judge | `gpt-5.4-mini-2026-03-17` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2`, CPU |
| Simulated tool / user | `gemini-2.5-flash` / `gemini-2.5-flash` |
| Workflow evaluator | `gemini-3.8-flash` (configured identifier, not independently verified provider availability) |
| Candidate temperature | 0.0 |
| Max candidate output | 1024 tokens |
| Max supervisor invocations | 5 |
| Router and ordering seed | 42 |

Check each notebook's configuration and run manifest before asserting exact settings for historical trials. `intellirouter/router.py` implements `ModelConfig`, `RouteResult`, and `RandomRouter`; `intellirouter/langchain_adapter.py` provides LangChain integration including forced backend selection. Earlier smoke tests validated Ollama and Gemini/OpenAI compatibility; historical Gemini thought-signature issues are a reminder to test continuation across providers and preserve tool schemas and message semantics.

## 4. Evolving execution graph

### 4.1 Nodes, edges and provenance

The recorder creates one node per execution occurrence, not per static agent. Nodes represent chain/runnable spans, LLM inferences and tools (including delegation). Attributes include occurrence/run IDs, ancestry, agent, times, status, tool call IDs, trace pointers and post-completion provider metadata when available.

| Relationship | Evidence / interpretation |
|---|---|
| `contains` | Callback parent-child run lineage; structural containment only |
| `invokes_tool` | Model tool-call ID linked to a tool execution |
| `result_in_context` | Tool result visible in later model input; not proof that it was necessary or correctly used |
| Delegation ancestry / `within_delegation` | Nested delegation occurrence, not a universal semantic task identity |
| `next_user_round` | Sequential top-level rounds; not proof of dependency |

Workflow definition may contain loops, while occurrence-level events preserve causal progression. Parallel branches can overlap; timestamp order alone does not establish causality. A callback success means execution returned, not that the user goal was achieved. Maintain provenance (`observed`, `observed_in_context`, `derived`, `unknown`); retain unknown requirement status rather than inventing dependency necessity.

### 4.2 Scope, trigger and time boundary

Historical MACS scope reconstruction uses the outer root run ID and nearest enclosing delegation occurrence. Different calls to the same agent are not necessarily one semantic task; structural repeat indicators are proxies, not proof of retry intent. Where the framework offers explicit delegation metadata, prefer it to name-based inference.

At inference i, derive context using one decision `as_of`. Do not use that inference's own selected model, completion, generated tokens, elapsed time, judge score or subsequent tool result as a predictor. Prior completed and prompt-visible evidence is admissible under the selected scope. A trigger may contain more than one event. A `HumanMessage` is a message role, not reliable evidence of a human source.

Canonical contract: `baselines/router_input_contract.py` (`RouterDecisionContext` v1.0), with decision IDs and time, work item/objective, trigger, context, dependencies, graph state, requirements and resources. `macs_router_input_adapter.py` reconstructs MACS context; `live_router_context.py` provides callback-time debug reconstruction; `router_context_projection.py` provides display projection, not a second authoritative contract. `objective_resolution.py` supports evidence-aware objective/purpose resolution. Current step objective must be distinguished from original scenario goal.

### 4.3 Trace store and snapshots

Full callback-visible model/tool I/O resides in append-only JSONL (e.g. `results/traces/task-000003-<UTC timestamp>-<suffix>.jsonl`). Graph nodes keep compact references (`input_trace_id`, `output_trace_id`) and structural metadata. Callback-visible content is not necessarily an exact provider HTTP payload. Paired graph snapshots are optional diagnostics (`graph_snapshot_writer.py`); avoid full graph serialization on every inference in production. Earlier opt-in benchmark flags include `graph_snapshot_dir`, `capture_router_context`, `strict_graph_snapshots`; verify the current adapter before using them.

### 4.4 Structural features (authoritative raw column order)

The latest combined R3 manifest retains **ten raw graph features**. The ninth-feature experiment G9 removes `recent_execution_errors_last_5` (not simply the last array column). Mean/max and variance are training-cohort properties, not global constants.

| # | Exact column | Intended structural signal |
|---:|---|---|
| 1 | `history_event_count` | Number of eligible history events |
| 2 | `previous_same_scope_inferences` | Earlier inferences in same execution scope |
| 3 | `delegation_depth` | Nesting depth |
| 4 | `active_sibling_delegations` | Concurrent sibling delegation activity |
| 5 | `newly_visible_tool_results_in_scope` | Newly visible tool results in scope |
| 6 | `distinct_new_producer_branches` | Distinct producers for newly visible results |
| 7 | `distinct_visible_producer_branches` | Distinct producers for visible results |
| 8 | `recent_execution_errors_last_5` | Recent execution errors proxy |
| 9 | `failed_visible_dependency_results` | Failed visible dependency results proxy |
| 10 | `equivalent_repeat_count_in_scope` | Equivalent request/repeat indicator within scope |

Exact operational definitions and identity logic live in `baselines/graph_routing_features.py`, `branch_conversation_history.py`, `history_identity.py` and context adapters; do not treat these concise meanings as replacement code. These features intentionally avoid benchmark-specific agent names or domain IDs as predictors. They can nevertheless encode domain differences (notably mortgage has zero delegation depth/siblings in committed R3 data). G11 adds trigger/history cosine; user has explicitly decided not to proceed with G11 after R2 experiments. Raw G10 data stays intact; G9/G10 selection remains experimental.

## 5. Branch-aware history and incremental embeddings

### 5.1 History policy (established decision)

Only relevant **prompt-visible, branch-scoped** history should inform a decision. Do not concatenate the complete global transcript or indiscriminately include sibling private history. A supervisor can transmit information between agents via messages/delegation; use visible evidence rather than assumed shared knowledge. Preserve order, deduplicate by identity, and distinguish instructions, responses, tool requests and tool results. Prefer clean text and minimal producer markers; never discard semantic constraints. Avoid embedding retry/dependency counters as text: they are separately extracted structural features.

`branch_conversation_history.py`, `history_identity.py`, `intellirouter_event_replay.py`, `intellirouter_incremental_history.py` support event reconstruction and identity. Identity fixes and chunk migration scripts exist; retain the current v3.2 artifacts rather than rebuilding historical data casually.

### 5.2 Encoder design

Chosen technique: incremental event embeddings with content caching and relevance-weighted history aggregation (H2). A trigger vector and a history vector are separate, both 384-dimensional using MiniLM-L6-v2. Cache embeddings of unique clean event/chunk text and reuse across decisions where identity matches. Encode only new text when possible; reaggregate history for the current trigger. This is not a vector DB requirement, nor a reverse mapping from vector to original text.

Model max sequence length 256 tokens; allow up to 254 content tokens for a single event, and split longer events into chunks targeting 220 tokens, accounting for special tokens. Do not silently truncate long events or confuse character length with tokenizer tokens. Earlier chunk warning fixed with `embedding_chunking_v2.py`, `embedding_policy_guard.py`, and related migration tools. Confirm the current tokenization and aggregation implementation before re-implementing it. Repeat-3 notebook sets embedding temperature 0.20, no top-k cap. Empty history needs a deterministic representation; the cosine experiment explicitly treats zero-norm/empty history as undefined and maps to zero, preserving `history_event_count` as a disambiguator.

The embedding cache is distinct from provider prompt-token caching. Cache economics have not been integrated into learned decision inputs. Runtime cost of tokenization, encoding, aggregation, graph feature generation and MLP inference should be measured separately from backend latency.

## 6. Training data collection: paired candidate evaluation

```mermaid
sequenceDiagram
    participant A as Agent workflow
    participant C as Capture / graph / embeddings
    participant P as Primary model
    participant S as Shadow model
    participant J as Joint judge
    participant D as Dataset
    A->>C: Capture current messages, tools and decision-time features
    A->>P: Execute selected primary inference
    P-->>A: Primary response only
    A->>A: Continue workflow, execute primary tool calls
    C->>S: Replay same inference input and schema
    S-->>C: Shadow candidate (no workflow side effects)
    C->>J: Shared context + two anonymized candidates
    J-->>C: Two verdicts / shared equivalent verdict
    C->>D: Aligned features, scores, telemetry, provenance
```

Diagram is conceptual: current bounded-generation notebooks separate primary-workflow and shadow/judge phases. Each scenario runs with LLM primary and SLM primary, repeated to capture different trajectories. At a given inference, the other model sees the same input and tool schemas; only primary output affects the actual environment. Do not compare independent workflow step numbers as if they were paired inputs. Shadow tool calls are not executed and cannot be credited with successful tool execution. The two scores are labels for the same observed decision state; the shadow model does not produce an independent counterfactual workflow GSR.

Active modules: `paired_shadow.py`, `generation_guard.py`, `joint_training_capture_v32.py`, `joint_judge_v32.py`, `joint_judge_replay.py`, `training_data_assembler.py`, `baselines/intellirouter_runtime_capture.py`. Historical v2/v3/v3.1 variants are retained; use the v3.2 bounded collection contract for current data. Primary output cap policy (`stop_primary_judge_shadow_v1`) is intentional: distinguish a bounded output from an operational failure, retain provenance, and handle missing pairs explicitly. Recovery must not fabricate a verdict or repeat API work unnecessarily.

## 7. Quality label and confidence

Joint prompt version `step_quality_v3.2_joint`. Candidates A/B are ordered deterministically from inference ID and seed, model identity blinded, tool calls validated against available schemas. Canonicalization strips transport-only metadata while preserving content, argument types, tool order, invalid calls and finish reason. Identical candidates may share one structured verdict; semantic equivalence must not be silently inferred by coercion or paraphrase. Judge assesses current objective and applicable context, not downstream hypothetical outcomes. Default joint config includes 35,000 context characters, 1,800 output tokens, 90-second timeout and two retries; verify notebook overrides. Context truncation was repaired in earlier datasets; no truncated or missing evidence should be silently represented as full-quality labels.

| Criterion | Weight |
|---|---:|
| Requirement adherence | 0.30 |
| Action correctness | 0.35 |
| Grounding | 0.25 |
| Step progress | 0.10 |

Python computes weighted score in [0,1]; critical error (including deterministic invalid tool schema) caps score at 0.49. Insufficient evidence may produce null, not a fabricated zero. `llm_judge.py` defines shared weights/cap; `joint_judge_v32.py` applies the paired protocol. Keep criterion scores, reasons, critical flags and statuses for audit.

Target: `y_quality_gap = llm_judge_quality_score - slm_judge_quality_score`, in [-1,1]. Positive = LLM better; negative = SLM better; zero = equal observed scores. Predict continuous gap rather than train only a binary winner. The judge is an imperfect proxy; it is not ground-truth end-to-end success. MASEval workflow evaluator provides overall GSR and `overall_partial_gsr` separately.

Earlier confidence experiments captured token logprobs, geometric mean token probability, mean/min logprob, etc. High SLM confidence coexisted with poor workflow GSR. Post-response confidence is not a pre-decision predictor, cross-provider calibration is nontrivial, and missing logprobs must not become zero confidence. Confidence remains exploratory and is not an input of the current trained MLP.

## 8. Offline model architecture

```mermaid
flowchart LR
    T[Trigger 384] --> T1[Dense 32 ReLU] --> T2[Dense 16 ReLU]
    H[History 384] --> H1[Dense 32 ReLU] --> H2[Dense 16 ReLU]
    G[Graph 9 or 10] --> G1[Dense 16 ReLU] --> G2[Dense 16 ReLU]
    T2 --> F[Concatenate 48]
    H2 --> F
    G2 --> F
    F --> S[Dense 32 ReLU + dropout 0.2]
    S --> S2[Dense 16 ReLU]
    S2 --> O[Dense 1 tanh: predicted gap]
```

Diagram is the reference medium M4, not a final selected deployment model. Small/medium/large and input branch ablations are described in TRAINING_AND_EXPERIMENTS.md. Keras with AdamW, MSE loss, MAE/RMSE metrics. Graph scaler fitted only within applicable training partition; constant columns mapped to zero. PCA/log transforms are experiments, not blanket requirements. The full three-branch architecture is the research hypothesis, not a demonstrated winner: M2 trigger+history was best among R2 MLPs by combined MAE. A final recommendation requires R3 comparison and end-to-end validation.

## 9. Live decision policy (proposed, not integrated)

A quality-only starting rule is SLM if predicted gap <= threshold, LLM otherwise. Tolerance controls how much expected quality degradation is acceptable. A practical next design should add eligibility/capability constraints, uncertainty/safety checks, and estimates of per-model cost/latency; then select within an explicitly defined trade-off. Do not use actual shadow score, actual future token usage, or actual future latency in live selection. Do not equate actual oracle with a feasible router. Tune thresholds using development data only; freeze before held-out workflows.

Potential workflow evaluation modes: always-SLM, always-LLM, prompt/trigger-only router, graph-aware IntelliRouter, and another external router only if its integration is comparable. Keep simulation models, user behavior policies, tools, budgets and evaluation method consistent. Log decision features, selected model, predicted gap, latency, provider tokens/cached tokens, actual model cost and workflow outcome. Local cost assumption must be stated (API cost zero is not total compute cost). Report overhead, local offload, workflow wall time, overall and partial GSR; use paired scenario-level comparisons where possible. No final policy/threshold or claim of quality-preserving savings exists yet at the reviewed commit.

## 10. Module map

| Component | Current implementation files |
|---|---|
| MACS adapter/evaluation | `baselines/macs_langgraph_baseline.py`, `aws_macs_evaluator.py` |
| Graph/trace | `baselines/evolving_execution_graph.py`, `intellirouter_traced_graph.py`, `intellirouter_trace_store.py`, `graph_snapshot_writer.py`, `inference_trace.py`, `execution_span_trace.py` |
| Context | `baselines/router_input_contract.py`, `macs_router_input_adapter.py`, `live_router_context.py`, `router_context_projection.py`, `objective_resolution.py` |
| Graph features | `baselines/graph_routing_features.py` |
| History/embedding | `baselines/branch_conversation_history.py`, `history_identity.py`, `intellirouter_event_replay.py`, `intellirouter_incremental_history.py`, `intellirouter_incremental_embeddings.py`, `embedding_chunking_v2.py`; root `intellirouter_incremental_embeddings.py` also exists: inspect imports to find active implementation |
| Runtime capture | `baselines/intellirouter_runtime_capture.py`, `intellirouter/training_data_capture.py`, `training_data_assembler.py` |
| Dispatch | `intellirouter/router.py`, `langchain_adapter.py` |
| Pairing, output limits, judge | `intellirouter/paired_shadow.py`, `generation_guard.py`, `joint_training_capture_v32.py`, `joint_judge_v32.py`, `joint_judge_replay.py`, `judge_checks.py`, `llm_judge.py` |
| ML | `intellirouter/training/{mlp,trainer,preprocessing,evaluation,combined_cv_repeat2,ablation_cv_repeat2,feature_cv_repeat2,cosine_ablation_repeat2}.py` |
| Preparation | root `prepare_combined_v32_repeat3.py` (latest), `prepare_combined_v32_repeat2.py`, `prepare_combined_v32.py` |

## 11. Design safeguards for subsequent changes

- Keep all folds and held-out IDs fixed unless an actual leakage issue requires a documented revision. Repetitions of one scenario do not create independent scenario groups.
- Use domain-qualified scenario keys, exact input hashes, trial/inference identity, immutable versioned datasets, and artifact checksums.
- Preserve raw data and earlier experiment artifacts. New repeat-3 modules/results must not overwrite R2 or silently relax R2-specific preflight assertions.
- Measure and report quality, safety/critical errors, API cost and latency separately. Do not present retrospective savings as live performance.
- Validate code against pinned HEAD; add tests, use minimal patches, and let user run locally and push changes. Do not auto-push.
