# Fixed-budget prefix V-cache experiments

These are the inputs to the quality and decoder tables in Section 4 of the English manuscript and Section 13 of the Chinese verification manuscript. Every example has a dataset-local ID. The results contain scores, lengths and timings. Model weights and dataset text are obtained from the pinned upstream sources. [English section](../../value-cache-study.tex) · [中文章节](../../value-cache-zh.typ)

## Read the results without a GPU

Run the following command with Python 3.10 or later. It verifies the repeated BF16 and pooled-2/4 results at every example or article, recomputes exact-match counts, perplexities and timing medians, and checks the two byte counts that make up the cache.

~~~bash
python check_results.py
~~~

| Measurement | Records |
|---|---|
| Greedy exact words on all 5,153 LAMBADA examples | [Original policies](packed-lambada-greedy.json) · [Matched 2/4-bit scores](matched-lambada-greedy.json) |
| WikiText-2 test, 512 and 4,096 prefix tokens | [512](packed-wikitext.json) · [4,096](packed-wikitext-test-4096.json) · [512 matched](matched-wikitext-test-512.json) · [4,096 matched](matched-wikitext-test-4096.json) |
| WikiText-2 validation, 512 and 4,096 prefix tokens | [512](packed-wikitext-valid.json) · [4,096](packed-wikitext-valid-4096.json) · [512 matched](matched-wikitext-valid-512.json) · [4,096 matched](matched-wikitext-valid-4096.json) |
| Decode latency, memory and packing cost | [57 process-level measurements](packed-speed.json) · [Codec and implementation checks](packed-checks.json) |

The initial 2/BF16 allocation protects a few tokens using past attention squared times an estimated rounding variance. The matched experiment keeps the affine quantizer, K precision, exact bit counts, historical queries, suffix precision and decoder fixed. Its four rules use the temporal squared mean times the squared-error gain, the mean of squared historical weights times that same gain, or mean attention times either the squared-error or RMS-error gain. The last three are local controls inspired by related objectives. ReadKV chooses how many bits to fetch for each current query. RDKV also allocates K bits and can evict tokens. [QAQ](https://arxiv.org/abs/2403.04643v1) · [RDKV](https://arxiv.org/abs/2605.08317) · [ReadKV](https://arxiv.org/abs/2610.11245)

## Reproduce quality measurements

The reported environment was Python 3.12, PyTorch 2.9.1+cu129, Transformers 4.57.1, Triton 3.5.1, FlashAttention 2.7.4.post1, NumPy 1.26.4 and PyArrow 22.0.0 on NVIDIA H100 80 GB HBM3. All commands below run from this directory. Scripts accept a local model snapshot and parquet inputs through `--model-dir` and `--data-file`. [Model snapshot](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) · [WikiText revision](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3) · [LAMBADA revision](https://huggingface.co/datasets/EleutherAI/lambada_openai/tree/900124bf3b8235c6daf21033af9948b3f07346c4)

~~~bash
python packed_quality.py --dataset lambada --serial --batch 28 --output packed-lambada-greedy.json
python packed_quality.py --matched --dataset lambada --serial --batch 28 --output matched-lambada-greedy.json
python packed_quality.py --dataset wikitext --batch 4 --output packed-wikitext.json
python packed_quality.py --matched --dataset wikitext --batch 4 --output matched-wikitext-test-512.json
~~~

For the other WikiText tables, use the same commands with `--prefix-tokens 4096`, `--wiki-split validation`, or both, and the corresponding output filename listed above. LAMBADA groups equal-length prefixes, packs the cache and greedily generates every subword of the answer. WikiText restores the same packed values to chronological order for batched BF16 SDPA. Its intervals pair by article, and the LAMBADA intervals pair by example. Each contrast uses 10,000 bootstrap replicates without a multiple-comparison correction. Run the following check to compare physical byte packing, appends across tile boundaries, parallel and serial predictions, and the alternative contiguous storage layout.

~~~bash
python verify_packed.py --lambada-result packed-lambada-greedy.json --output packed-checks.json
~~~

## Reproduce hardware measurements

Give each shape an exclusive GPU and use the same card for all of its comparisons. The device tag lets readers verify which runs used the same card. Each worker loads the same BF16 weights in a fresh process. The timing covers all model layers, the vocabulary projection, greedy token selection and the KV append for 32 successive steps under a warmed CUDA Graph. Preparation measures the work to construct the cache after prefill. For the largest shape we report the median of nine preparation trials, three from each process. The recorded whole-device sample includes allocator reservations and runtime memory. The active PyTorch peak and prefix tensor bytes are separate fields.

~~~bash
python bench_decode.py --cases 1x512 1x4096 8x4096 1x16384 8x16384 --output run1.json
python bench_decode.py --cases 1x4096 8x16384 --methods flash_arena dense_arena two_four_arena --run-id 2 --output run2.json
python bench_decode.py --cases 1x4096 8x16384 --methods flash_arena dense_arena two_four_arena --run-id 3 --output run3.json
python bench_decode.py --merge run1.json run2.json run3.json --output packed-speed.json
~~~
