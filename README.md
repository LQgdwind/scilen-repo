## Setup

Python 3.11+. Serving requires Linux, Bash 4+, vLLM, curl and lsof. The Qwen3-30B launcher uses GPUs 4–7 and ports 8004–8007.

```sh
python -m pip install -r requirements.txt
python -m pip install -r training/requirements.txt
python -m unittest discover -s tests -v
```

## Evaluation

Each benchmark contains 500 questions. For `--require-reference`, provide a JSONL file with `question`, `answer` and `metrics` in the original order. The included files lack standalone answers. Metric definitions are missing at SciFR lines 14, 339 and 417 and SSB line 378.

```sh
python evaluation/benchmark.py text --audit-only
python evaluation/benchmark.py vis --audit-only
```

Set `CHECKPOINT`, `SCIFR_BANK` and `SSB_BANK` to local paths. Configure services and keys via environment variables.

| Service | Variables |
|---|---|
| Agent | `VLLM_BASE_URL`, `VLLM_MODEL_NAME`, `VLLM_API_KEY`, `SCILENS_MAX_TOKENS` |
| Judge | `JUDGE_BASE_URL`, `JUDGE_MODEL`, `JUDGE_API_KEY` |
| Summarization | `SUMMARY_API_BASE`, `SUMMARY_MODEL_NAME`, `SUMMARY_API_KEY` |
| Retrieval | `EMBEDDING_URL`, `FAISS_HOST` |

```sh
bash evaluation/qwen3-30ba3b-serve.sh "$CHECKPOINT"
bash evaluation/qwen3-30b_run_evalbenchmark.sh text runs/scifr --bank "$SCIFR_BANK" --workers 4 --require-reference
bash evaluation/qwen3-30b_run_evalbenchmark.sh vis runs/ssb --bank "$SSB_BANK" --workers 4 --require-reference
```

The agent uses temperature 0.6, top-p 0.95, up to 200 rounds and the last five tool observations. Judge temperature is 0. Metric and rubric weights each sum to 1 at their respective levels.

SSB scores the chart type, axes and data from successful plot calls. Each call must have a matching result.

Use `--seeds` for five distinct seeds (default 0–4). `--aggregate-only` reports the mean and sample standard deviation over questions valid in all five runs. Incomplete reports exit with status 2.

### Single run

```sh
bash evaluation/qwen3-30b_run_eval.sh "$SCIFR_BANK" runs/one.jsonl 4 0
python text_benchmark/judge.py runs/one.jsonl "$SCIFR_BANK" runs/one.scores.jsonl --require-reference
```

### Paired comparison

`python evaluation/compare.py manifest.json` runs paired Wilcoxon tests with Holm correction. Map each of six benchmarks to two summary paths. Supply the four external benchmark results separately.

## Graph and QA generation

```sh
python KG_construct/bulid_oag_stream.py --data_dir "$OAG" --output_dir "$KG"
python KG_construct/build_oag_triples.py --work_dir "$KG"
python data_synthesis/paper_summary.py --work_dir "$KG"
python KG_construct/subgraph_sample.py --work_dir "$KG" --seed 0
```

Set `PAPER_INFO`, `MAPPING_DIR` and `CITATION_TRIPLES` for MongoDB. In `database/db_start.py`, `--step import` and the default `--step all` drop the target collection before import. `--step index` rebuilds indexes.

QA generation uses `MATRIX_API_KEY` and `MATRIX_BASE_URL`. Filtering uses `VERIFIER_API_KEY`, `VERIFIER_BASE_URL`, `INPUT_DIR` and `OUTPUT_DIR`.

```sh
bash data_synthesis/graph2qa.sh "$KG/splits/train.jsonl" runs/qa-train
bash data_synthesis/graph2visqa.sh "$KG/splits/train.jsonl" runs/vis-train
python data_filter/correctness_filter.py
python data_filter/deduplicate.py train.jsonl train_filtered.jsonl "$SCIFR_BANK" "$SSB_BANK"
```

## Training metrics

`training/objectives.py` provides masked SFT and IcePop losses. IcePop inputs have shape `[prompt, rollout, token]`.

```sh
python training/rollout_metrics.py trajectories.jsonl step_metrics.jsonl --format-weight "$FORMAT_WEIGHT"
```

Set `FORMAT_WEIGHT` in [0, 1]. Sort the input JSONL by `step`. Each row needs `step` and a boolean `included`. Rows with `included: true` also require `trajectory_id`, `messages`, `format_pass` and `criteria` with weights totaling 100.
