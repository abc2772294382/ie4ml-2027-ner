# Local calibration of isolated mentions

This Task 1 variant starts from [two-direction agreement](../tail/README.md). It keeps the original reranker log odds as a prior. It can remove a weak isolated prediction or restore one isolated proposal near the same paper's selection threshold. The calibrated result preserves all additions from the two-direction agreement step.

## Training inputs

Use the [neighbor workflow](../neighbor/README.md), the [pointer count calibration](../quota/README.md) and the [last-word decoder](../tail/README.md) for all upstream settings. Use only the 80 training papers. Run NumPy 1.26.4 and SciPy 1.13.1 with one CPU thread per library. Run with assertions enabled. Keep training inputs, model files and outputs in a private working copy.

Use the four random partitions from `semq/pipeline.py` (`groups_for`). Sort document keys, shuffle with Python's `random.Random(45)`, take every fourth key starting from offsets 0 through 3 and restore file order within each group. For each partition produce held-out proposals from the complementary groups, including both independently trained pointers. Fit the reference and neighbor rerankers on the complementary training proposals. Use the count calibration estimated on those groups for the held-out mask. Each upstream decision must precede the use of the held-out annotation in this export. Shared upstream training caches limit the independence of comparisons between variants.

Write one private UTF-8 JSON Lines file per partition with 20 objects, one per paper. Use arrays of four integers for every mention, in sentence, start, end and type order. Sentence and type indices start at zero. Word offsets are inclusive and counted from the beginning of the paper. Use the ten types in [pointer order](../pointer/loader.py).

| Field | Value |
| --- | --- |
| `index` | Zero-based line index in the training file |
| `points` | Original ordered proposal union from the reranker, before count selection |
| `score` | For each point, log odds of the neighbor probability plus 0.5 for any same-type first-pointer overlap in its sentence |
| `keep` | Boolean mask from the calibrated paper counts in the same order, before two-direction additions |
| `evidence` | Object mapping each of the eight names below to unique coordinate rows |
| `gold` | Deduplicated training mentions in the same coordinate convention |

Use the same extraction as in [the blind predictor](apply_local.py). For `gp_high` retain per-class GlobalPointer logits at least zero. Use SciBERT scores at least 0.50 for `span` and at least 0.25 for `span_floor`. For `q4`, `q8` and `mean`, use the two word logit arrays and their float32 average respectively. Intersect the typed spans decoded at penalties 0 and 0.5 for each array separately. The proposal union is GlobalPointer at a logit of at least -4 plus `mean`. The complete first- and last-word projections are `first` and `end`.

## Decision rule

For a paper with both retained and rejected points, take the midpoint between the two scores nearest the count boundary. Drop edit options farther than 1.5 log odds away. Protect all existing overlaps, all new proposals touching a retained mention and all retained spans overlapping a same-type first-and-last agreement. Build a training target by toggling one option and recomputing the whole sentence with [exact-first typed partial matching](../deberta/evaluation/matching.py). A positive target means an added prediction gains a match or a removed prediction loses one.

[The calibrator](edge.py) gives each eligible sentence total weight one. It adds a regularized linear correction to the original log odds. Features include an intercept, score relative to the log odds of 0.4, type indicators and exact and overlapping evidence for each channel. The quadratic penalty uses precision 4 for the intercept and 16 for the other coefficients.

Fit four models, each on three of the four training partitions. Compute each model's break-even probability as baseline hits divided by the sum of baseline predictions and reference mentions on its fitting papers. For an addition subtract this probability from the estimated gain probability. For a removal reverse the subtraction. Require a strictly positive minimum over all four models. Pick at most one edit per sentence by this minimum, breaking ties by coordinate.

## Run

Use the combined root as the working directory. Finish the full-training upstream runs for the blind evaluation split first. Use exactly the same blind projection, receipts and model folders across all steps. Supply unused output paths.

~~~sh
python -B local/test_local.py -v
mkdir -p work/local
python -B local/learn.py --folds work/train_parts/0.jsonl work/train_parts/1.jsonl work/train_parts/2.jsonl work/train_parts/3.jsonl --out work/local/models.json
python -B local/apply_local.py --blind work/evaluation.blind.jsonl --gp work/gp_eval/logits.npz --span work/span_eval/scores.npz --intro work/intro/evaluation --scale8 work/adapt/evaluation --reference work/mix_seven --binding work/seven_binding.json --params work/neighbor --pointer work/pointer_model --last work/tail_model --model work/local/models.json --out work/local/model.jsonl
cd deberta
python -B -E -S -m submission check --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/local/model.jsonl
python -B -E -S -m submission pack --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/local/model.jsonl --archive ../work/local/predictions.zip
python -B -E -S -m submission verify --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/local/model.jsonl --archive ../work/local/predictions.zip
~~~

The blind command performs no fitting. Use the training file and held-out training proposals only in the training step. The commands do not upload predictions.
