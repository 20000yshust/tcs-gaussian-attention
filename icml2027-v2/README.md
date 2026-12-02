# Gaussian Self-Attention at Long Contexts

The manuscript is in `paper.pdf`. Section 6 reports Gaussian predictions through 1,048,576 tokens and experiments on Qwen3.5-27B and Qwen3.5-122B-A10B through exactly 1,000,000 tokens. Appendix L.3 gives the Gaussian and block identities and the assumptions for transfer. Appendices L.7 through L.10 cover the original curves, independently scored forecasts, compute budgets, learned values and complete-decoder interventions. The full set of numerical experiments is in `supplementary.zip`.

## Finite-length mean pooled absolute error

Run these commands from the directory containing `scripts/`, `data/` and `tables/`, using Python, NumPy and SciPy.

```bash
OPENBLAS_NUM_THREADS=2 python scripts/finite_length.py --out data/finite-length.json
OPENBLAS_NUM_THREADS=1 python scripts/two_layer_ideal_reference.py --jobs 20:512:2560 \
  --block-size 128 --workers 8 --output data/finite-length-full-reference.jsonl
OPENBLAS_NUM_THREADS=1 python scripts/check_finite_length.py --workers 8 \
  --full-reference data/finite-length-full-reference.jsonl
```

The quadrature evaluates the full and causal arithmetic means of `M_n = sum_i |Y_i| / n` on the Gaussian rank-one head at strength 2. The five lengths are 32K, 64K, 256K, 512K and 1M. The JSON records three quadrature grids, the analytic checks, the endpoint ratio and the two-point exponents for both the whole window and adjacent lengths. The `--horizon` and `--lengths` options select another window.

The second command supplies a separate full-attention check at 1M. It draws 262,144 binned Gaussian key clouds in blocks 512 through 2559. The sampler resumes from saved blocks. The earlier 65,536-cloud estimate in the two-layer reference table uses blocks 0 through 511.

The last command reads the original all-row full-attention data, samples causal rows from 4,096 independent million-token contexts and summarizes the additional endpoint check. It writes `tables/finite-length.tex`, the means, standard errors and ratio intervals in `data/finite-length-checks.json`, and the per-context causal estimates in `data/finite-length-causal.npz`. Each row of the `means` array is one context, with columns indexed by `lengths`.

## Paired Qwen3.5 text experiments

We evaluate the first full causal attention layer (block four) of two released BF16 checkpoints. The 27B model uses dense feed-forward layers and has 24 query heads. The 122B-A10B model uses a mixture of experts and has 32 query heads. Both attend to every causal key on the sampled rows. [Qwen3.5-27B checkpoint and model card](https://huggingface.co/Qwen/Qwen3.5-27B/tree/81a287ca484a5e71148f5beb7f367bb5286d70f9) · [Qwen3.5-122B-A10B checkpoint and model card](https://huggingface.co/Qwen/Qwen3.5-122B-A10B/tree/dc4d348443bc740c68e2d77492492c11606384d5)

Each model processes the same 24 article-disjoint WikiText-103 raw streams of 1,000,000 tokens. The manifests give article membership, truncation offsets and a SHA-256 hash for each complete stream. Retokenizing with the two checkpoint tokenizers gives identical tokens. Both checkpoints use native positions through 262,144 tokens and support the published factor-four YaRN extension through 1,010,000. We measure the common endpoint of exactly 1,000,000. Each position setting is fixed across its own length series. [WikiText dataset revision](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3)

### Replay from archived observations

Run from the directory containing `scripts/`, `data/`, `figures/` and `tables/`. The archived panel arrays have dimensions stream, position-setting/length, panel, head and metric. There are two independently randomized panels of 1,024 query positions per stream and length. The same quantiles are used across checkpoints, lengths and position settings. All preceding tokens are processed with the real embedding and three preceding decoder layers. The measured native amplitudes use the projected learned values before the output gate and projection.

```bash
OPENBLAS_NUM_THREADS=1 python scripts/summarize_qwen35.py
OPENBLAS_NUM_THREADS=2 python scripts/qwen35_forecast.py
OPENBLAS_NUM_THREADS=1 python scripts/plot_qwen35.py
```

These commands regenerate the full eight-setting comparison, table, paired percentile bootstrap intervals and normalized response figure. The supplementary JSON includes the single-panel endpoint ratios, the per-head ratios and learned-value deviations from an independent finite-stream reference. The forecast fits one rank-one Gaussian strength per checkpoint using only the 32,768-token mean on the 12 reference streams and scores the prediction on the other 12 streams at 1,000,000 tokens. The rank-one parameter describes this one-statistic calibration. To regenerate the separate, fixed-strength Gaussian benchmark on the same token counts, run the command below.

```bash
OPENBLAS_NUM_THREADS=2 python scripts/finite_length.py --lengths 32768 65536 262144 524288 1000000 \
  --out data/qwen-gaussian-comparison.json
```

### Rerun from checkpoint weights

The archived environment used Python 3.12, Transformers 5.25.0, tokenizers 0.23.1, huggingface-hub 2.5.0, kernels 0.19.1, PyArrow 24, PyTorch 2.12.0a0 with CUDA 13.2, flash-linear-attention 0.4.2 and causal-conv1d 1.6.0. The summaries use NumPy, SciPy and Matplotlib. Set `CKPT_DIR`, `WIKI_DIR` and `RUN_DIR` to working directories. These Bash commands fetch the shards containing the measured model prefixes.

```bash
hf download Qwen/Qwen3.5-27B config.json tokenizer.json model.safetensors.index.json \
  model.safetensors-{00001,00007,00008,00009,00010,00011}-of-00011.safetensors \
  --revision 81a287ca484a5e71148f5beb7f367bb5286d70f9 --local-dir "$CKPT_DIR/dense"
hf download Qwen/Qwen3.5-122B-A10B config.json tokenizer.json model.safetensors.index.json \
  model.safetensors-{00003,00012,00019,00026,00030,00034,00037,00038,00039}-of-00039.safetensors \
  --revision dc4d348443bc740c68e2d77492492c11606384d5 --local-dir "$CKPT_DIR/moe"
hf download Salesforce/wikitext --repo-type dataset --revision b08601e04326c79dfdd32d625aee71d232d685c3 \
  --include 'wikitext-103-raw-v1/train-*.parquet' --local-dir "$WIKI_DIR"
for tag in dense moe; do
  if [[ "$tag" == dense ]]; then model=Qwen/Qwen3.5-27B; else model=Qwen/Qwen3.5-122B-A10B; fi
  python scripts/trained_corpus.py --checkpoint "$model" --model "$CKPT_DIR/$tag" \
    --wiki "$WIKI_DIR/wikitext-103-raw-v1" --out "$RUN_DIR/contexts-$tag"
  cmp "$RUN_DIR/contexts-$tag/manifest.json" "data/qwen35-$tag-contexts.json"
  python scripts/check_qwen35.py --model "$CKPT_DIR/$tag" --contexts "$RUN_DIR/contexts-$tag" \
    --out "data/qwen35-$tag-check.json"
done
```

The archived run used eight B300 GPUs, with one checkpoint prefix and one stream per worker. On a machine with one sufficiently large GPU, the streams for each checkpoint can be processed sequentially with `--ids {0..23}`. The following commands run the main experiment and repeat four streams per checkpoint with a smaller prefix block size.

```bash
for gpu in {0..7}; do
  if (( gpu < 4 )); then tag=dense; else tag=moe; fi
  j=$((gpu % 4))
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    python scripts/qwen35_length.py --model "$CKPT_DIR/$tag" --contexts "$RUN_DIR/contexts-$tag" \
      --out "$RUN_DIR/runs-$tag" --ids "$j" "$((j+4))" "$((j+8))" "$((j+12))" "$((j+16))" "$((j+20))" &&
    python scripts/qwen35_length.py --model "$CKPT_DIR/$tag" --contexts "$RUN_DIR/contexts-$tag" \
      --out "$RUN_DIR/blocks-$tag" --block-size 4096 --ids "$j"
  ) &
done
wait
python scripts/summarize_qwen35.py --runs "$RUN_DIR"
```

The implementation checks cover the explicit FP32 DeltaNet recurrence on short text, the upstream eager full attention forward, and an independent tiled normalization and value sum on selected long rows including the final token. The released uncertainty intervals resample whole matched text streams. Each checkpoint has its own trained scores, values and head count.

### Short-prefix forecasts on fresh texts

The original study informed this design. The original protocol and its library-size and recurrent-state controls are in `data/qwen35-transfer-protocol.json`, `data/qwen35-transfer-library-protocol.json` and `data/qwen35-transfer-state-protocol.json`. Each was fixed before measurements on the new texts. The 24 new evaluation streams are IDs 24 through 47, regardless of the generic parity labels in the corpus manifest. All their articles are disjoint from the earlier streams and the extra reference library. The identifiers and hashes of the locked numerical forecasts are recorded with the observations. The source library stays fixed in the uncertainty calculation. Resampling whole evaluation texts and independent synthetic draws propagates text and Monte Carlo variation.

Replay the comparisons and the paired error intervals from the archived panel arrays with `python scripts/summarize_qwen35_transfer.py score`. To reconstruct the frozen predictions as well, run the three commands below in a working copy. The Gaussian quadrature uses NumPy and SciPy. The scoring command verifies the archived forecast hashes.

~~~bash
OPENBLAS_NUM_THREADS=1 python scripts/qwen35_transfer_baselines.py --workers 8
python scripts/summarize_qwen35_transfer.py lock
python scripts/summarize_qwen35_transfer.py score
~~~

For a checkpoint rerun, first create the original 24 streams for each tokenizer as above. Continue the article permutation to create the evaluation texts and then exclude the 48 streams' articles when building the additional 240 short reference texts. Both checkpoints use the same tokenizer file hash. These commands use a single GPU sequentially. Draw IDs and evaluation IDs can also be divided across GPUs.

~~~bash
python scripts/trained_corpus.py --model "$CKPT_DIR/dense" --checkpoint Qwen/Qwen3.5-27B \
  --wiki "$WIKI_DIR/wikitext-103-raw-v1" --contexts 48 --out "$RUN_DIR/contexts48"
python scripts/trained_corpus.py --model "$CKPT_DIR/dense" --checkpoint Qwen/Qwen3.5-27B \
  --wiki "$WIKI_DIR/wikitext-103-raw-v1" --contexts 240 --tokens-per-stream 32768 --seed 193845 \
  --exclude-manifest "$RUN_DIR/contexts48/manifest.json" --out "$RUN_DIR/extra"
cmp "$RUN_DIR/extra/manifest.json" data/qwen35-transfer-library-contexts.json
for tag in dense moe; do
  common=(--tag "$tag" --model "$CKPT_DIR/$tag" --reference-manifest "data/qwen35-$tag-contexts.json"
          --contexts "$RUN_DIR/contexts-$tag" --out "$RUN_DIR/transfer" --ids {0..63})
  for size in 4096 2048; do
    python scripts/qwen35_transfer.py forecast "${common[@]}" --size "$size"
  done
  python scripts/qwen35_transfer.py forecast "${common[@]}" --size 4096 --mechanism continuous
  for method in expanded_replace expanded_distinct; do
    python scripts/qwen35_transfer.py forecast "${common[@]}" --size 4096 \
      --extra "$RUN_DIR/extra" --mechanism "$method"
  done
done
python scripts/summarize_qwen35_transfer.py lock --runs "$RUN_DIR/transfer"
for tag in dense moe; do
  python scripts/qwen35_transfer.py observe --tag "$tag" --model "$CKPT_DIR/$tag" \
    --reference-manifest "data/qwen35-$tag-contexts.json" --contexts "$RUN_DIR/contexts48" \
    --locked data/qwen35-transfer-forecasts.json --out "$RUN_DIR/transfer" --ids {24..47}
done
python scripts/summarize_qwen35_transfer.py score --runs "$RUN_DIR/transfer" --manifest "$RUN_DIR/contexts48/manifest.json"
~~~

The archived draw arrays and evaluation arrays retain both query panels and every head, ordered as stream, length, panel, head. The numerical forecasts use the mean marked response, the observable defined in Appendix L.7. Computing attention on the simulated keys still requires evaluating all visible keys at the target positions. The added library contains 252 short references in total, or 8,257,536 calibration tokens per checkpoint. The continuous-state control uses the original 393,216 calibration tokens and processes each assembled synthetic sequence through the real model prefix at full length.

### Budgeted 1M forecasts and complete-decoder interventions

The budget protocol uses 24 further article-disjoint million-token texts. The synthetic block law and the twelve short calibration texts are shared with the preceding study, with fresh draws and fresh evaluation articles. The three metrics are the Gaussian-mark response, learned-value RMS before the gate, and RMS of the gated and projected attention update. The primary forecast runs the recurrent prefix to 262,144 tokens per draw. It transfers the mean correction over that prefix's last half to the remaining query positions. The 65,536-token cap, full recurrent replay, the cached forecast, a constant and a power law are controls. Synchronized warm-run times are in the results JSON.

These commands replay the locked 1M forecasts and the downstream suffix comparisons from the archived observations using NumPy. The last command draws the stream-level loss changes with Matplotlib.

~~~bash
python scripts/summarize_qwen35_budget.py lock
python scripts/summarize_qwen35_budget.py score
python scripts/summarize_qwen35_budget.py downstream
python scripts/summarize_qwen35_budget.py diagnostics
python scripts/plot_qwen35_downstream.py
~~~

To regenerate the inputs, keep the original 24-stream reference directories prepared above. The corpus command excludes every article used in the earlier 48 million-token streams and the 240 additional short references. The archived data include the fresh stream hashes. Dividing draw IDs or evaluation IDs across GPUs does not change their identities. Hardware, kernels and process scheduling affect wall times and BF16 rounding. For a new hardware run, generate a new numerical lock before collecting fresh observations.

~~~bash
python scripts/summarize_qwen35_budget.py corpus --model "$CKPT_DIR/dense" \
  --wiki "$WIKI_DIR/wikitext-103-raw-v1" --contexts "$RUN_DIR/budget-contexts"
cmp "$RUN_DIR/budget-contexts/manifest.json" data/qwen35-budget-contexts.json
for tag in dense moe; do
  ref=(--tag "$tag" --model "$CKPT_DIR/$tag" --contexts "$RUN_DIR/contexts-$tag"
       --reference-manifest "data/qwen35-$tag-contexts.json" --out "$RUN_DIR/budget-runs")
  python scripts/qwen35_budget.py calibrate "${ref[@]}" --ids {0..22..2}
  python scripts/qwen35_budget.py forecast  "${ref[@]}" --ids {0..63}
done
python scripts/summarize_qwen35_budget.py lock --runs "$RUN_DIR/budget-runs"
for tag in dense moe; do
  python scripts/qwen35_budget.py observe --tag "$tag" --model "$CKPT_DIR/$tag" \
    --contexts "$RUN_DIR/budget-contexts" --out "$RUN_DIR/budget-runs" --ids {0..23}
done
python scripts/summarize_qwen35_budget.py score --runs "$RUN_DIR/budget-runs"
~~~

The next-token study uses all 64 text-decoder layers of 27B and all 48 of 122B-A10B, the final normalization and the language-model head. Download the remaining official shards at the original pinned revisions. The archived run used the Blackwell CuTe implementation in flash-attention 4.0.0b13. Each of eight fresh streams per model supplies the last 1,024 teacher-forced targets. At block four the suffix branches use full attention, the renormalized most recent 32,768 keys, or a zero attention update. Previous positions are shared. All later layers run separately on each suffix. A second unmodified suffix measures numerical variation. Per-token NLL, forward KL and top-1 disagreements, and the mass assigned to distant keys, are archived. Confidence intervals resample whole stream IDs.

~~~bash
hf download Qwen/Qwen3.5-27B --revision 81a287ca484a5e71148f5beb7f367bb5286d70f9 \
  --include '*.safetensors' --local-dir "$CKPT_DIR/dense"
hf download Qwen/Qwen3.5-122B-A10B --revision dc4d348443bc740c68e2d77492492c11606384d5 \
  --include '*.safetensors' --local-dir "$CKPT_DIR/moe"
for tag in dense moe; do
  python scripts/qwen35_downstream.py --check --tag "$tag" --model "$CKPT_DIR/$tag" \
    --contexts "$RUN_DIR/contexts-$tag" --out "$RUN_DIR/budget-runs"
  python scripts/qwen35_downstream.py --tag "$tag" --model "$CKPT_DIR/$tag" \
    --contexts "$RUN_DIR/budget-contexts" --out "$RUN_DIR/budget-runs" --ids {0..7}
  python scripts/qwen35_downstream.py --probe-updates --tag "$tag" --model "$CKPT_DIR/$tag" \
    --contexts "$RUN_DIR/budget-contexts" --out "$RUN_DIR/budget-runs" --ids {0..7}
  python scripts/qwen35_downstream.py --tile 4096 --tag "$tag" --model "$CKPT_DIR/$tag" \
    --contexts "$RUN_DIR/budget-contexts" --out "$RUN_DIR/budget-runs/tile-4096" --ids {0..7}
done
python scripts/summarize_qwen35_budget.py downstream --runs "$RUN_DIR/budget-runs"
python scripts/summarize_qwen35_budget.py diagnostics --runs "$RUN_DIR/budget-runs"
python scripts/plot_qwen35_downstream.py
~~~

The primary data archive stores a score array per checkpoint with dimensions text, target, branch (full, recent, zero) and metric (NLL, forward KL, top-1 change). It also stores scores for the duplicate full branch and distant attention mass at the 32 probe positions. Each `minus_duplicate` entry in the summary subtracts the duplicate's metric on the same text. For KL and top-1 change, both metrics use the first full branch as the reference.

The primary decoder run processes the prefix in 8,192-token tiles. A follow-up repeats all eight matched texts in 4,096-token tiles with the same 32,768-key attention window. Both executions carry recurrent state and all prior keys across tile boundaries. The diagnostics archive contains the alternate run in the same format and a separate array of shape eight texts by 32 positions by four measurements. The four entries are distant attention mass and the across-coordinate mean squares of the full update, the recent-only update and their difference after gating and output projection. The reported relative RMS change takes the square root of the ratio of pooled mean squares. The paired tiling comparison uses differences in each text's intervention contrast, with each text counted once.
