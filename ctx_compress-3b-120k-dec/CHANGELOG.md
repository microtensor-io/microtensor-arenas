# Changelog

- New mainnet arena with the task, envelope, base model, conditions, baseline and serving price of ctx_compress-3b-120k: sessions of up to 120,000 tokens in, a nine heading summary of at most 3,072 tokens out, greedy at temperature 0, every count in the arena's Granite tokenizer at d5f01a3e. Granite 4.0 H Micro is the only base.
- Grading uses no probe model: item score = valid · C · (1 − halluc) · recall, passing at 0.60.
- One winner takes all of the miner emission, ranked on one combined score: 0.6 × the specialist model score + 0.4 × the full system score, where a pool the entry is not eligible in counts 0. Scores within 0.01 of the best count as tied, and the earliest commit wins. The specialist model score is clean recall, recall × (1 − hallucination), for entries that pass every condition.
- One entry per coldkey per epoch. Submissions are free.
- Submission licences: apache-2.0, mit, bsd-3-clause, bsd-2-clause, or the microtensor submission licence. Required files, licence and the base architecture are checked when an entry comes in and again by validators.
- The spot check reruns 80 calls per miner.
- Study material is the dataset microtensor-io/ctx-compress-3b-120k. The exam is new.
- Each round runs 30 hours of commits, 1 hour of mirroring and 24 hours of evaluation, then 48 hours of grading until the round settles. Round 1 opens at block 9,654,747 (Sat 5 Dec 2026, 09:00 UTC) and commits close at block 9,663,747 (Sun 6 Dec, 15:00 UTC).
