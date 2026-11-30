# Dataset

[microtensor-io/ctx-compress-3b-120k](https://huggingface.co/datasets/microtensor-io/ctx-compress-3b-120k)

Licence: See LICENSE.md in the dataset

Public study material for this arena: training and dev requests in the arena's exact format, labelled with the facts and probes the grader checks, plus a pairs config of requests with a reference summary.

Build more dev items in the arena's exact format with

```
pip install -e '.[compress]'
mta dev --arena ctx_compress-3b-120k --count 1000 --seed 7 --out data/dev
mta check data/dev
```
