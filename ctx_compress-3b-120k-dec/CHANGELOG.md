# Changelog

- New mainnet arena with the task, envelope, base model, conditions, baseline and serving price of ctx_compress-3b-120k: sessions of up to 120,000 tokens in, a nine heading summary of at most 3,072 tokens out, greedy at temperature 0, every count in the arena's Granite tokenizer at d5f01a3e. Granite 4.0 H Micro is the only base.
- Grading uses no probe model: item score = valid · C · (1 − halluc) · recall, passing at 0.60.
- One winner takes all of the miner emission, ranked on one combined score: 0.6 × the specialist model score + 0.4 × the full system score, where a pool the entry is not eligible in counts 0. Scores within 0.01 of the best count as tied, and the earliest commit wins. The specialist model score is clean recall, recall × (1 − hallucination), for entries that pass every condition.
- One entry per coldkey per epoch. Submissions are free.
- Submission licences: apache-2.0, mit, bsd-3-clause, bsd-2-clause, or the microtensor submission licence. Required files, licence and the base architecture are checked when an entry comes in and again by validators.
- The spot check reruns 80 calls per miner.
- Study material is the dataset microtensor-io/ctx-compress-3b-120k. The exam is new.
- Each round runs 30 hours of commits, 1 hour of mirroring and 24 hours of evaluation, then 48 hours of grading until the round settles. Round 1 opens at block 9,654,747 (Sat 5 Dec 2026, 09:00 UTC) and commits close at block 9,663,747 (Sun 6 Dec, 15:00 UTC).
- Second model call: the first call is the full pass; the second may send the whole session again only when the first got no reply at all (a timeout, an error status or a connection failure), otherwise it is a repair pass on the draft alone of at most 8,192 input tokens, with at most 200,000 tokens across both. Validators check it on every system item, and an item that breaks it fails. The reference harness follows it (microtensor-miner-template 7df819b).
- The specialist model score is divided by its largest possible value, 1.25, instead of being left uncapped, so it lies in 0 to 1 and keeps its order.
- The duplicate check also compares each model with every model revealed in an earlier epoch of an arena on the same base, ctx_compress-3b-120k included. An entry from the same coldkey as the earlier model is not a duplicate.
- Round 1 commits close 24 hours later, at block 9,670,947 (Mon 7 Dec 2026, 15:00 UTC). Evaluation runs from block 9,671,247 to 9,678,447 and the round settles at block 9,692,846.
- Harness rules: the first answered call must send the arena prompt unchanged; an own output cap that cuts most answered items puts the entry out; a malformed or cut off first reply with no second call and no relay is charged 8,000 micros; identical harnesses with a non-template file are all out, and partly shared code is reviewed; the coordinator reviews every harness for a copied grader, grader question wording, swapped or blurred names and skipped routers.
