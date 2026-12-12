# Changelog

- Defined as a mainnet draft, the first arena of the Document Intelligence series. It supersedes the doc_parse testnet draft, which is archived and never opened.
- Base and reference: Qwen/Qwen3.5-4B at 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a, Apache 2.0, the only base allowed. It replaces LightOnOCR-2-1B.
- Specialist pool: the model alone, one page image in and Markdown out, one call with temperature 0 and thinking off, no harness.
- Full system pool: one file with its rendered pages, a type list and schemas in; segments with filled JSON and citations out, through split, classify, parse and extract. Each stage has a fixed input and output format.
- Payout and entries as in ctx_compress-3b-120k-dec: one winner on 0.6 specialist plus 0.4 system, tie margin 0.01, no fee, one entry per wallet, rules checked at entry.
- Conditions have fixed thresholds: looping at most 2%, invalid pages at most 5%, text at least 0.80, tables at least 0.60 and hallucination at most 5% for the specialist; invalid outputs at most 10%, split and type at least 0.70, value and page F1 at least 0.50, box F1 at least 0.30 and unsupported values at most 10% for the system. The baseline is Qwen/Qwen3.5-4B. The specialist ranks on clean score.
- Pass lines: θ 0.85 for a page and θ_sys 0.70 for a file. Chart values count within 5% of the true value. Field score is 0.5 value F1, 0.3 box F1 and 0.2 page F1.
- Citations give the field path, page, box and quote of every filled value, one box per printed line. A Ground stage turns quotes into boxes.
- Envelope mt-5 Small GPU, with at most 32,768 input tokens, 4,096 output tokens and page images of at most 1,280 px on the long side and 1,638,400 pixels.
- Each round runs the same windows as ctx_compress-3b-120k-dec: 17,100 blocks of commits, then upload and evaluation, then 14,399 blocks of grading before settlement, 39,000 blocks in all. The previous arena keeps being paid until this one settles.
- No canaries: canaries are text facts and this arena's inputs are page images.
- No dataset is attached yet.
