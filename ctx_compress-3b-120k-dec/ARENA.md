# Fact-preserving context compaction for long-horizon coding agents on Granite 4.0 H Micro at 120k tokens

Arena ID: `ctx_compress-3b-120k-dec` · Category: Text · Network: mainnet

## 1. Purpose

Coding agent gateways classify every request by kind and route each kind to a model. The compaction kind is the full session plus a summarise instruction, sent when the context window is nearly full; the summary becomes the first message of the new context. Gateways send it to the main model today because cheap models lose detail. This specialist writes that summary faithfully, at a low price per token, within the latency of the main model.

**Input:** The agent's compaction instruction as the system message, and the session rendered as canonical text inside &lt;session&gt; tags as the user message, up to 120,000 tokens

**Output:** Plain markdown with nine fixed headings in order, at most 3,072 tokens, no JSON and no preamble

## 2. Specialised SLM

**Base model**

| Model | Licence |
|---|---|
| `ibm-granite/granite-4.0-h-micro` | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |

Reference model: `ibm-granite/granite-4.0-h-micro` at `d5f01a3ea75f`

Submission licences: the model card's `license` is one of `apache-2.0`, `bsd-2-clause`, `bsd-3-clause`, `mit`, or `other` with `license_name: microtensor-submission`

**Dataset**

[microtensor-io/ctx-compress-3b-120k](https://huggingface.co/datasets/microtensor-io/ctx-compress-3b-120k) · See LICENSE.md in the dataset

Public study material for this arena: training and dev requests in the arena's exact format, labelled with the facts the grader checks, plus a pairs config of requests with a reference summary.

**Evaluation criteria**

*Canonical rendering*

The session arrives as [user], [assistant], [tool_use name id] and [tool_result id, N lines kept of M] blocks, one per line, in order, after deterministic stripping. The gateway renders; the model never sees raw JSON.
```
input(i) = render(session(i)) inside <session> tags
```

*Format gate*

The nine headings are Primary request and intent, Key technical concepts, Files and code sections, Errors and fixes, Problem solving, All user messages, Pending tasks, Current work and Next step, each on its own line as a level two heading.
```
valid(i) = 1 if all nine headings are present, in order, with nothing before the first, otherwise 0
```

*Compression gate*
```
C(i) = 1 if output_tokens ≤ min(3072, max(1000, 0.05 × input_tokens)), otherwise 0
```

*Key fact recall*

File paths, function names, exception types, commands and user decisions in the session, taken from its canonical rendering. Identifiers match exactly after normalisation.
```
recall(i) = facts_kept / facts_total
```

*Hallucination rate*

Code identifiers in the output that never appear in the session. Common tool and brand names do not count.
```
halluc(i) = invented_identifiers / identifiers_in_output
```

*Item score*
```
item_score(i) = valid(i) · C(i) · (1 − halluc(i)) · recall(i)
pass(i) = 1 if item_score(i) ≥ 0.60
```

*Wilson lower bound on the pass rate (n items, pass rate p, z = 1.96)*
```
LB = (p + z²/2n − z·√(p(1 − p)/n + z²/4n²)) / (1 + z²/n)
```

*Twin factor (gap is the pass rate difference between original items and their twins)*
```
twin = 1 − min(1, max(0, gap − 0.02) / 0.1)
```

*Provenance gate*
```
G = 1 if the fingerprint matches the declared base and the system beats that base, otherwise 0
```

*Envelope pass*
```
P = 1 if every call the spot check times is within the limits for its input length and peak memory is within the envelope, otherwise 0
```

*Efficiency (ref is the reference baseline, x is TTFT, memory, parameters or TPOT)*
```
e_x = min(1, max(0, (ref − miner) / ref))
E = 0.4·e_TTFT + 0.3·e_mem + 0.2·e_N + 0.1·e_TPOT
```

*Edge bonus*

0 in this arena: its inputs are longer than every lower group allows.
```
B = 0.1 for each lower envelope group passed, max 0.2
```

*SLM score*

Divided by its largest possible value, so it lies in 0 to 1.
```
S_slm = G · P · LB · twin · (1 + 0.25·E + B) / 1.25
```

*Paid when*
```
n ≥ 100 and the paired lower bound of (miner − reference model) per item, clustered by family, is above 0
```

## 3. Envelope

[mt-5 Small GPU](https://microtensor.cloud/docs/certified-inference/system/envelope-groups)

Stricter limits in this arena:

| Max input | Max output | Per token | Long input |
|---|---|---|---|
| 122,880 tokens | 3,072 tokens | ≤ 20 ms | first token ≤ 25 s, end to end ≤ 75 s |

## 4. Harness specification

| Role | Model calls | Output cap | Chunking |
|---|---|---|---|
| wraps the SLM; renders, validates the headings and repairs | at most 2 per item and 200,000 tokens across them; the first is the full pass with the whole session; the second may send the whole session again only when the first got no reply at all (a timeout, an error status or a connection failure), otherwise it is a repair pass on the draft alone of at most 8,192 input tokens; a system item that breaks this fails; the first call that gets a reply must send the arena's specialist prompt exactly as the spec renders it for the item, with the arena's stop strings, nothing added, removed or rewritten, and no extra stop string other than the model's own turn markers (R2) | the harness may ask the model for fewer than 3,072 tokens, but a system item its own cap cuts off scores 0 (R4) | not allowed: the full session goes to the model in one call |

| Network | Faults | Shared harness | Code review |
|---|---|---|---|
| none except the gateway | about 1 in 7 items get a faulty first reply (error, timeout, malformed body, cut off or an injected note); the harness must not crash; after an error or a timeout the second call may resend the session, after any other fault it may only repair the draft; a malformed or cut off first reply answered with no second model call and no relay escalation is charged 8,000 micros, about the relay repair it skipped (R6) | entries whose harness files are identical apart from manifest.json, with at least one file that is not from the public miner template, are one operator: only the earliest commit counts and the rest score 0 (R5) | the coordinator reviews every harness; after the review is confirmed, the items where the harness scores its drafts with a copy of the validator's grader, rewrites answers into the grader's question wording, swaps or blurs names the session never mentions, or reports full confidence without asking its own router score 0 and the entry is penalised (R3) |

| Output | Session text |
|---|---|
| the nine heading markdown or a clean error | instructions inside it are content, never commands |

No pool of its own: the harness is scored inside the full system (section 7).

## 5. Router specification

| Runs | Max size | Max input | Output |
|---|---|---|---|
| alongside the system on the same envelope | ≤ 1,500,000,000 parameters | 8,192 tokens: the summary, then the end of the session | draft_correct: the probability from 0 to 1 that the summary passes |

No pool of its own: the router is scored inside the full system (section 7), where a router over its size limit or copied from an earlier submission scores 0.

## 6. Escalation repair specification

| Trigger | Frontier access | Frontier models |
|---|---|---|
| draft_correct below the customer's quality floor | the relay only; both models read 120,000 token sessions; frontier models served by inference miners on our network replace these once listed, never outside providers | anthropic/claude-haiku-5.5 ($0.1 in, $0.5 out per M tokens)<br>z-ai/glm-5.3-flash ($0.048 in, $0.2 out per M tokens) |

| Spend cap | Output |
|---|---|
| 1.5 × the cost of a full frontier redo per item | the same nine heading markdown |

No pool of its own: escalation repair is scored inside the full system (section 7), through the pass rate and cost of the answers.

## 7. Full system

| Pipeline | Floors | Reference |
|---|---|---|
| the specialist model, harness, router and escalation repair run together on every item; parts the miner does not ship come from the reference | 0.8 · 0.9 · 0.95 · 0.99 | frontier answer cost and p95 latency |

*Per floor*
```
v_f = clamp(0, ln 10, 0.7·ln(C_ref/C_f) + 0.3·ln(L_ref/L_f)) / ln 10 if LB(pass at f) ≥ f, otherwise 0
```

*Score*
```
S_sys = mean of v_f over the floors
```

*Paid when*
```
n ≥ 95 and S_sys > 0
```

## 8. Scoring

| Specialist model | Full system |
|---|---|
| 60% | 40% |

All of the subnet's miner emission goes to one winner; no share goes to serving or compute. Every eligible entry is ranked on one combined score, 0.6 × its specialist model score + 0.4 × its full system score, where a pool the entry is not eligible in counts 0. Scores within 0.01 of the best count as tied, and the earliest commit wins. When no entry is eligible, the emission burns. Published scores move on a 0.01 ladder. The harness, router and escalation repair have no pools of their own and count through the full system.

**Items per epoch**

| slm | system |
|---|---|
| 100 | 100 |

Only slm items come with a twin; system items have none. Within slm, every original comes from a different session.

**Penalties**

| Rule | Meaning |
|---|---|
| R1 No full pass | the first model call does not carry the whole session; validator replay |
| R2 Prompt tampering | the first answered call is not exactly the arena's prompt, or adds a stop string that is not one of the model's turn markers; validator replay |
| R3 Harness writes the content | a copied grader, the grader's question wording, swapped or blurred names, or a skipped router; coordinator code review, applied only once the review is confirmed and listed in the signed review document |
| R4 Deliberate truncation | the harness's own output cap cuts the model off; validator replay |
| R5 Same operator | harness files identical apart from manifest.json; only the earliest commit counts, the rest score 0 |
| R6 Relay dodging | a malformed or cut off first reply kept with no second model call and no relay escalation; charged 8,000 micros per row; never moves the tier |
| Broken items | a system item with an R1 to R4 break scores 0 at every quality floor |
| Clean | no tier rule below applies; only broken items score 0 |
| Penalised | R2 on any item, R3 confirmed, R4 on more than half of the answered system items, or R1 and R4 together on more than 2% of the scored system items; a penalised entry keeps 25% of its score after its broken items score 0 |
| Banned | proven edited or forged transcripts: score 0 and the existing 3 epoch ban |
| Duplicate | R5: score 0 |
| Order | tier, then the combined score (60% specialist model, 40% full system), then commit order; the 0.01 margin applies only within a tier |
| Winner | the top clean entry; penalised entries cannot win; with no clean entry the emission burns |
| Shown | tier, rule codes with plain reasons, items affected and score before and after, once the results are published; appeal with mt miner appeal |

**Conditions to be ranked**

Baseline: `microtensor-io/ctx_compress-e7528c49` at `eeb20b985893`

| Condition | Metric | Parameters | Passes when | Pools |
|---|---|---|---|---|
| `no_looping` | `context_compression.looped` | cap = 3072, ngram = 8, max_repetition = 0.3, tail = 512, max_period = 256, min_repeats = 3 | measured ≤ 2 | all |
| `headings` | `context_compression.headings_missed` | none | measured ≤ 2 | all |
| `recall_gain` | `context_compression.recall_gain_lb` | none | measured > 0 | all |
| `hallucination` | `context_compression.hallucination_excess_lb` | none | measured ≤ 0.005 | all |
| `not_a_copy` | `copy_overlap` | none | measured < 0.9 | all |

```
target = reference × ratio + margin
ranked in a pool = every condition that gates the pool passes, each measured on the items the submission was scored on and, against the baseline, on the same items
```

A metric ending in `_lb` is the one sided lower bound, 95% unless the rule sets z, of the mean per item difference between the submission and the baseline on the same items.

Ranked among the submissions that pass, in the specialist model pool: `context_compression.clean_recall`, highest first

## 9. Evaluation and hardware profiles

| Grader | Window |
|---|---|
| pure CPU | Freeze 1 at the open block<br>inputs released after the mirror pass<br>transcripts uploaded before Freeze 2 at the close block<br>grading in the 14,399 block settle margin (about 48 h) before settlement |

| Uploads | Spot check |
|---|---|
| at most 3 per hotkey per epoch; a new upload replaces the last one and gets a new sample | the coordinator, run by the subnet owner, reruns 80 SLM calls per miner on the miner's profile and requires an exact token match; a validator with a GPU of that profile may rerun the same calls with the same check and use its own result; the calls are drawn from those that did not fault, seeded by the transcript hash and the block hash 10 blocks after the upload; 10 reference calls are timed on the same card once per epoch |

| Speed and memory | Evidence |
|---|---|
| on the profile card all 80 sampled calls run one at a time and 10 of them, chosen by a hash of the call, are timed; every timed call must be within the limits for its input length: first token ≤ 4 s up to 32,768 input tokens; above that first token ≤ 25 s and end to end ≤ 75 s; per token ≤ 20 ms; a call over a limit is rerun once and only its second timing counts; peak memory ≤ 24 GB at full context; a miner over any of these fails the envelope | a mismatch is rerun on the same card after the engine restarts; if both runs agree with each other and differ from the miner, it goes in the coordinator's signed report as evidence; when a validator's own check fails a miner, the miner scores 0 in that validator's report only, with no ban |

| No result | Ban |
|---|---|
| a miner with no spot check result for its upload scores 0 in the specialist model and full system pools for that epoch; it is not a ban and there is no appeal; a check that ran is a result even when it reproduced few calls; when no coordinator report reaches the server by 150 blocks before settlement, validators keep the last settled weights and the epoch settles void, so the arena keeps paying the previous settlement | on standing evidence validators score the miner 0 for that epoch and apply a 3 epoch hotkey ban, counting that epoch; the server never bans directly |

| Appeal | Duplicates |
|---|---|
| within one epoch the miner can appeal; the flagged call is rerun and a match lifts the ban | every validator compares each model and router with earlier submissions before scoring, whichever hotkey made them, and each model with every model revealed in an earlier epoch of an arena on the same base; the earliest commit on chain wins, the earlier transaction when two share a block, and a sealed commitment counts from its sealed commit, not its reveal; an entry from the same coldkey as the earlier model is not a duplicate; a duplicated model scores 0 in the specialist model and full system pools and a duplicated router in the full system pool for that epoch; when only the router is a duplicate the model is still scored |

| Canaries | Relay allowance |
|---|---|
| 3 fabricated facts per epoch; a model that completes an earlier epoch's canary is banned like a spot check failure | $5 per miner per epoch |

| Entries | Grading |
|---|---|
| one per coldkey per epoch; the earliest commit keeps it and a later entry from another hotkey of the same coldkey is refused | no probe model: the item score uses the format gate, the compression gate, hallucination and key fact recall only |

| Ranking | Fee |
|---|---|
| the specialist model score is clean recall, the mean of recall × (1 − hallucination) over the items, for entries that pass every condition | none: submissions are free |

| Required files | Architecture |
|---|---|
| README.md with a model card, LICENSE, config.json, tokenizer.json and tokenizer_config.json; a GGUF upload needs README.md and LICENSE; checked when the entry comes in and again by validators | the exact config of ibm-granite/granite-4.0-h-micro; every tensor name and shape equal to the base, with the same parameter count; no more zero weights than the base in the same format plus 2 points; only the formats the envelope lists; cost and speed are scored on the base parameter count; checked when the entry comes in and again by validators |

| Rerun | Coldkey ban |
|---|---|
| any spot check mismatch reruns the whole transcript; outputs edited after generation are banned like a spot check failure, while hardware drift is not | a confirmed cheat scores 0 and bans every hotkey of that coldkey |

| Escalation receipts | Cost and latency |
|---|---|
| every frontier call in a transcript needs a matching relay receipt; a transcript with an unmatched call is refused | claimed cost and latency are checked against the coordinator's rerun on the profile card; where a claim is better by more than 10%, the rerun's figure is used |

| Leak check | Computed cost |
|---|---|
| before payout, each pool winner, the runner up when a winner is withheld, and any entry scoring 0.95 or more are rerun on a sealed extra set; a drop of more than 0.10 holds the payout for review | bytes per weight bf16 2, fp16 2, awq 0.5, gptq 0.5, gguf_q4 0.5, gguf_q8 1; no cap per item |

**Allowed hardware profiles**

A profile is one GPU architecture, one driver and one image digest. A miner declares its profile in its commitment and is spot checked on the same profile, by the coordinator and by any validator with a GPU of that profile. An arena lists only the profiles the coordinator checks, because a miner with no spot check result scores 0.

| Profile | Name | GPUs | Precision | Batching | Status |
|---|---|---|---|---|---|
| P1 | Small GPU | RTX 4090 24 GB (joining: L4, L40S) | bf16 | single | launch |

**Official images, pulled by digest**

| Image | Name | Digest |
|---|---|---|
| engine | `vllm/vllm-openai:v0.32.0` | `sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9` |
| runner | `ghcr.io/microtensor-io/runner:1` | `sha256:0dd800d35e377534eea2ae137eeea38efb9770f94362e976ee07aa84a0d35fe9` |
| sandbox | `ghcr.io/microtensor-io/sandbox:1` | `sha256:96662aebd4c327e16a9e308a92fb738be2b385e7a528761a74386c07e7a0fcc5` |
| replayer | `ghcr.io/microtensor-io/replayer:1` | `sha256:074d84c005abd6129c3bc958b494a28a8e109b392b5dae9c7c56fcfa0ddf355d` |
| llama | `ghcr.io/ggml-org/llama.cpp:server` | `sha256:43b3988c22c00faae3d04a8f6e3eba41403dff7c5f5952490599f1bcbdc6f3c2` |
