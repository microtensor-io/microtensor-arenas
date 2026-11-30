# Dataset

[microtensor-io/ctx-compress-3b-120k](https://huggingface.co/datasets/microtensor-io/ctx-compress-3b-120k)

Licence: Per source; ODC-BY 1.0, CC BY 4.0, each repository's permissive licence and the Microtensor dataset terms

Public study material for this arena. 16,000 coding agent sessions from public datasets and 2,000 from Microtensor's public generator, cut into 31,973 training and 1,363 dev requests in the arena's exact format, labelled with the facts and probes the grader checks. The real sessions come from SWE-chat (Claude Code, ODC-BY 1.0), Open-SWE-Traces (CC BY 4.0) and CoderForge-Preview (each repository's own permissive licence), from permissive repositories only. A pairs config holds 2,028 real Claude Code sessions with the summary Claude Code wrote at compaction. The dev split holds out whole repositories. Hidden items come from a private generator under a secret seed and are never published. Miners get their inputs when the window opens, and labels release only after Freeze 2.

Build more dev items in the arena's exact format with

```
pip install -e '.[compress]'
mta dev --arena ctx_compress-3b-120k --count 1000 --seed 7 --out data/dev
mta check data/dev
```
