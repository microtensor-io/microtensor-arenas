# Changelog

- New mainnet arena with the task, envelope, base model, conditions, baseline and serving price of ctx_compress-3b-120k: sessions of up to 120,000 tokens in, a nine heading summary of at most 3,072 tokens out, greedy at temperature 0, every count in the arena's Granite tokenizer at d5f01a3e. Granite 4.0 H Micro is the only base.
- Grading uses no probe model: item score = valid · C · (1 − halluc) · recall, passing at 0.60.
- Each pool pays its top eligible miner 100%. Scores within 0.01 of the pool's best count as tied, and the earliest commit wins.
- One entry per coldkey per epoch. Submissions are free.
- Submission licences: apache-2.0, mit, bsd-3-clause, bsd-2-clause, or the microtensor submission licence. Required files, licence and the base architecture are checked when an entry comes in and again by validators.
- The spot check reruns 80 calls per miner.
- Study material is the dataset microtensor-io/ctx-compress-3b-120k. The exam is new.
- Each round runs 24 hours of commits, 1 hour of mirroring and 24 hours of evaluation, then 48 hours of grading until the round settles.
