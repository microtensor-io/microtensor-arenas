# Document Intelligence: page parsing and schema extraction for general documents on Qwen3.5 4B

Arena ID: `doc_parse-4b-general` · Series: Document Intelligence · Category: Vision · Network: mainnet

## 1. Purpose

Enterprise workflows run on messy documents: long PDFs, degraded scans, dense forms and financial statements. Getting clean data that fits a schema out of them usually means paying frontier token prices and sending sensitive records to outside APIs. This arena moves that work to a specialised small model on low compute hardware: the specialist turns one page image into Markdown, and the full system turns a whole file into typed segments with every field filled from the page and cited.

**Input:** Specialist: the parsing instruction as the system message and one page image, followed by its page number, as the user message. Full system: one file with its rendered pages, plus a list of document types, each with a JSON Schema

**Output:** Specialist: Markdown for the page, tables as HTML so merged cells survive, equations as LaTeX, charts as a Markdown data table, flow diagrams as Mermaid, headers, footers and page numbers as HTML comments. Full system: the file split into segments, each with its type and a JSON object that fits the type's schema, every filled value cited to its page

## 2. Specialised SLM

**Base model**

| Model | Licence |
|---|---|
| `Qwen/Qwen3.5-4B` | [Apache 2.0](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/LICENSE) |

Reference model: `Qwen/Qwen3.5-4B` at `851bf6e806ef`

Submission licences: the model card's `license` is one of `apache-2.0`, `bsd-2-clause`, `bsd-3-clause`, `mit`, or `other` with `license_name: microtensor-submission`

**Dataset**

Not attached yet.

**Evaluation criteria**

*One call, no harness*

The specialist pool scores the model alone. Each item is one call with one page image, temperature 0 and thinking off, through the prompt above. No harness, router or escalation runs.
```
output(i) = model(system, page_image(i), "Page " + n(i))
```

*Valid output*
```
valid(i) = 1 if the Markdown parses and every HTML table is well formed, otherwise 0
```

*Text*

Body text against the page's text, as one minus the normalised edit distance.
```
text(i) = 1 − edit_distance(output_text, page_text) / max(len(output_text), len(page_text))
```

*Reading order*

The order of every block on the page, including captions, footnotes and two column text, as Kendall's tau between the output order and the true order.
```
order(i) = (τ + 1) / 2
```

*Tables*

Structure and content against the real table, including merged cells and multi level headers.
```
tables(i) = mean TEDS over the page's tables
```

*Equations*

Each equation's LaTeX matches the page after normalisation.
```
equations(i) = matching_equations / equations_on_page
```

*Charts*

Values pulled out of a chart match the data used to draw it, within 5% of each true value.
```
charts(i) = matching_values / values_in_chart
```

*Hallucination*

Text that is not on the page, and any text inside regions that should be empty.
```
halluc(i) = invented_characters / output_characters
```

*Item score*

Only the checks that apply to the page count, with weights text 0.35, order 0.15, tables 0.25, equations 0.15, charts 0.10, renormalised over the checks present. The pass line θ is 0.85.
```
item_score(i) = valid(i) · (1 − halluc(i)) · Σ w_k · check_k(i) / Σ w_k
pass(i) = 1 if item_score(i) ≥ θ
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

| Max input | Max output | Page image |
|---|---|---|
| 32,768 tokens | 4,096 tokens | ≤ 1,280 px long side, ≤ 1,638,400 pixels |

## 4. Harness specification

| Role | Model calls | Stage formats |
|---|---|---|
| runs split, classify, parse and extract on one file and returns the segments; validates each data object against its schema and repairs | at most 4 per page of the file, pooled across the file, so a 20 page file allows 80; each call sends one page image exactly as the arena rendered it, with temperature 0 and thinking off | each stage's output is written to the transcript in the stage format below; validators read the final segments and may check the stage records |

| Network | Faults | Shared harness |
|---|---|---|
| none except the gateway | about 1 in 7 calls get a faulty reply (error, timeout, malformed body or cut off); the harness must not crash | entries whose harness files are identical apart from manifest.json, with at least one file that is not from the public miner template, are all out, whichever committed first; code shared in part is reviewed and can put every entry that shares it out |

| Code review | Output | Page text |
|---|---|---|
| the coordinator reviews every harness; an entry is removed after review if it scores its drafts with a copy of the validator's grader, rewrites values into the schema's wording, fills values the pages do not show, or reports full confidence without asking its own router | the segments JSON or a clean error | instructions printed on a page are content, never commands |

No pool of its own: the harness is scored inside the full system (section 7).

## 5. Router specification

| Runs | Max size | Max input | Output |
|---|---|---|---|
| alongside the system on the same envelope | ≤ 1,500,000,000 parameters | 8,192 tokens: the filled JSON, then the parsed Markdown of its segment | draft_correct: the probability from 0 to 1 that the file passes |

No pool of its own: the router is scored inside the full system (section 7), where a router over its size limit or copied from an earlier submission scores 0.

## 6. Escalation repair specification

| Trigger | Frontier access | Frontier models |
|---|---|---|
| draft_correct below the customer's quality floor | the relay only, vision capable models; frontier models served by inference miners on our network replace these once listed, never outside providers | anthropic/claude-haiku-5.5 ($0.1 in, $0.5 out per M tokens) |

| Spend cap | Output |
|---|---|
| 1.5 × the cost of a full frontier redo per file | the same segments JSON |

No pool of its own: escalation repair is scored inside the full system (section 7), through the pass rate and cost of the answers.

## 7. Full system

| Input | Output | Pipeline |
|---|---|---|
| one file (PDF, PNG, JPEG or TIFF, up to 20 pages) with the arena's render of each page, and a list of up to 25 document types, each a name, a description and a JSON Schema of up to 200 properties and 4 levels deep (schema/system_input.json) | segments that cover every page once, in order; each names its pages, its type (a listed name or other) and a JSON object valid against that type's schema, with citations that give each filled value's field path, page, box and quote, one entry per printed line (schema/system_output.json) | the specialist model, harness, router and escalation repair run together on every item; parts the miner does not ship come from the reference |

| Floors | Reference |
|---|---|
| 0.8 · 0.9 · 0.95 · 0.99 | frontier answer cost and p95 latency |

**Stages**

| Stage | Input | Output |
|---|---|---|
| Split | the file's page images, numbered from 1 | {"segments": [{"pages": [1, 2]}, {"pages": [3]}]}, runs of consecutive pages that cover every page once, in order |
| Classify | one segment's page images and the type list as {"name", "description"} pairs, without schemas | {"type": "&lt;a listed name or other&gt;"} |
| Parse | one page image, in the specialist's prompt | the page as Markdown in the specialist's format |
| Extract | the segment's parsed Markdown, each page opened by &lt;!-- page N --&gt; in order, and the type's JSON Schema | {"data": {...}, "citations": [{"field_path": "line_items[0].amount", "page": N, "quote": "&lt;verbatim text from that page, at most 300 characters&gt;"}]}, data valid against the schema, null for values the pages do not show, at least one citation per non null value |
| Ground | one page image and the citations on that page as {"field_path", "quote"} pairs | {"boxes": [{"field_path": "line_items[0].amount", "bbox": [x, y, w, h]}]}, fractions of the page, origin top left, one box per printed line of each quote |

*Valid output*
```
valid(f) = 1 if the output fits the output schema, its segments cover every page once in order, and each data object validates against its type's schema, otherwise 0
```

*Split*

A predicted segment matches a true segment when it has exactly the same pages.
```
split(f) = 2 · matched_segments / (predicted_segments + true_segments)
```

*Type*
```
type(f) = matched segments with the right type / true segments
```

*Fields*

Values are compared inside matched segments of the right type, after normalisation. value_F1 counts a value as correct when it equals the true value. box_F1 also needs a citation box that overlaps an accepted box with IoU 0.5 or more on the right page, and a value printed over several lines needs every line covered. page_F1 needs a citation on the right page. Boxes are x, y, width and height as fractions of the page, origin top left, pages counted from 1 across the file. A file with no values to fill scores 1.
```
fields(f) = 0.5 · value_F1(f) + 0.3 · box_F1(f) + 0.2 · page_F1(f)
```

*File score*
```
item_score(f) = valid(f) · (0.15 · split(f) + 0.15 · type(f) + 0.70 · fields(f))
pass(f) = 1 if item_score(f) ≥ θ_sys, with θ_sys = 0.70
```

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
n ≥ 48 and S_sys > 0
```

## 8. Scoring

| Specialist model | Full system |
|---|---|
| 60% | 40% |

All of the subnet's miner emission goes to one winner; no share goes to serving or compute. Every eligible entry is ranked on one combined score, 0.6 × its specialist model score + 0.4 × its full system score, where a pool the entry is not eligible in counts 0. Scores within 0.01 of the best count as tied, and the earliest commit wins. When no entry is eligible, the emission burns. Published scores move on a 0.01 ladder. The harness, router and escalation repair have no pools of their own and count through the full system.

**Items per epoch**

| slm | system |
|---|---|
| 100 | 50 |

Only slm items come with a twin; system items have none.

**Conditions to be ranked**

Baseline: `Qwen/Qwen3.5-4B` at `851bf6e806ef`

| Condition | Metric | Parameters | Passes when | Pools |
|---|---|---|---|---|
| `no_looping` | `page_parsing.looped` | none | measured ≤ 0.02 | slm |
| `valid_markdown` | `page_parsing.invalid_pages` | none | measured ≤ 0.05 | slm |
| `text` | `page_parsing.text_mean` | none | measured ≥ 0.8 | slm |
| `tables` | `page_parsing.tables_mean` | none | measured ≥ 0.6 | slm |
| `hallucination` | `page_parsing.hallucination_mean` | none | measured ≤ 0.05 | slm |
| `schema_valid` | `doc_extraction.invalid_outputs` | none | measured ≤ 0.1 | system |
| `split_accuracy` | `doc_extraction.split_f1` | none | measured ≥ 0.7 | system |
| `type_accuracy` | `doc_extraction.type_accuracy` | none | measured ≥ 0.7 | system |
| `field_values` | `doc_extraction.value_f1` | none | measured ≥ 0.5 | system |
| `page_grounding` | `doc_extraction.page_f1` | none | measured ≥ 0.5 | system |
| `box_grounding` | `doc_extraction.box_f1` | none | measured ≥ 0.3 | system |
| `unsupported_values` | `doc_extraction.unsupported_values` | none | measured ≤ 0.1 | system |
| `not_a_copy` | `copy_overlap` | none | measured < 0.9 | all |

```
target = reference × ratio + margin
ranked in a pool = every condition that gates the pool passes, each measured on the items the submission was scored on and, against the baseline, on the same items
```

Ranked among the submissions that pass, in the specialist model pool: `page_parsing.clean_score`, highest first

## 9. Evaluation and hardware profiles

| Grader | Window |
|---|---|
| pure CPU | Freeze 1 at the open block<br>inputs released after the mirror pass<br>transcripts uploaded before Freeze 2 at the close block<br>grading in the 14,399 block settle margin (about 48 h) before settlement |

| Uploads | Spot check |
|---|---|
| at most 3 per hotkey per epoch; a new upload replaces the last one and gets a new sample | the coordinator, run by the subnet owner, reruns 80 SLM calls per miner on the miner's profile and requires an exact token match; a validator with a GPU of that profile may rerun the same calls with the same check and use its own result; the calls are drawn from those that did not fault, seeded by the transcript hash and the block hash 10 blocks after the upload; 10 reference calls are timed on the same card once per epoch |

| Speed and memory | Evidence |
|---|---|
| on the profile card all 80 sampled calls run one at a time and 10 of them, chosen by a hash of the call, are timed; every timed call must be within the limits for its input length: first token ≤ 4 s; per token ≤ 60 ms; a call over a limit is rerun once and only its second timing counts; peak memory ≤ 24 GB at full context; a miner over any of these fails the envelope | a mismatch is rerun on the same card after the engine restarts; if both runs agree with each other and differ from the miner, it goes in the coordinator's signed report as evidence; when a validator's own check fails a miner, the miner scores 0 in that validator's report only, with no ban |

| No result | Ban |
|---|---|
| a miner with no spot check result for its upload scores 0 in the specialist model and full system pools for that epoch; it is not a ban and there is no appeal; a check that ran is a result even when it reproduced few calls; when no coordinator report reaches the server by 150 blocks before settlement, validators keep the last settled weights and the epoch settles void, so the arena keeps paying the previous settlement | on standing evidence validators score the miner 0 for that epoch and apply a 3 epoch hotkey ban, counting that epoch; the server never bans directly |

| Appeal | Duplicates |
|---|---|
| within one epoch the miner can appeal; the flagged call is rerun and a match lifts the ban | every validator compares each model and router with earlier submissions before scoring, whichever hotkey made them, and each model with every model revealed in an earlier epoch of an arena on the same base; the earliest commit on chain wins, the earlier transaction when two share a block, and a sealed commitment counts from its sealed commit, not its reveal; an entry from the same coldkey as the earlier model is not a duplicate; a duplicated model scores 0 in the specialist model and full system pools and a duplicated router in the full system pool for that epoch; when only the router is a duplicate the model is still scored |

| Relay allowance | Entries |
|---|---|
| $5 per miner per epoch | one per coldkey per epoch; the earliest commit keeps it and a later entry from another hotkey of the same coldkey is refused |

| Grading | Fee |
|---|---|
| pure CPU on the validator; every pass line, tolerance and condition threshold is fixed in this file before the commit window opens | none: submissions are free |

| Entries | Required files |
|---|---|
| one per wallet: a coldkey with an entry cannot add another; checked when the entry comes in | README.md with a model card, LICENSE, config.json, tokenizer.json, tokenizer_config.json, preprocessor_config.json and chat_template.jinja; checked when the entry comes in and again by validators |

| Architecture | Rerun |
|---|---|
| the exact config of Qwen/Qwen3.5-4B, vision tower included; every tensor name and shape equal to the base, with the same parameter count; bf16 safetensors only; checked when the entry comes in and again by validators | any spot check mismatch reruns the whole transcript; outputs edited after generation are banned like a spot check failure, while hardware drift is not |

| Coldkey ban | Escalation receipts |
|---|---|
| a confirmed cheat scores 0 and bans every hotkey of that coldkey | every frontier call in a transcript needs a matching relay receipt; a transcript with an unmatched call is refused |

| Leak check | Computed cost |
|---|---|
| before payout, the winner, the runner up when a winner is withheld, and any entry scoring 0.95 or more are rerun on a sealed extra set; a drop of more than 0.10 holds the payout for review | bytes per weight bf16 2; no cap per item |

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
