# Joint decisions for overlapping mentions

Start with [two-direction agreement](../tail/README.md). This Task 1 variant uses the way a phrase appears elsewhere in the same paper to decide whether a competing mention is a useful alternative. It does not run the other optional calibration variants.

## Data and environments

Supply your own authorized files. Keep annotations, proposals, vectors, parameters and predictions in private storage. Follow the [combined instructions](../README.md) for base models and upstream runs. Use three environments.

- Extract word vectors on one accelerator with a CUDA-compatible interface. Use PyTorch 2.8.0, Transformers 4.57.0, NumPy 1.26.4 and the pinned DeBERTa-v3-large directory in the combined instructions. Use SentencePiece 0.1.99 for tokenization. Tokenization and extraction can also run separately via the functions in [vectors.py](vectors.py). Preserve the order of every paper, sentence and word.
- Fit this final selector on CPU with Python 3.9, NumPy 2.0.2 and SciPy 1.13.1. Run with assertions enabled and one thread per math library.
- For blind application, use the original [neighbor reranker](../neighbor/README.md) CPU environment with NumPy 1.26.4, SciPy 1.13.1 and PyTorch 2.8.0 CPU. Set the Python hash seed to zero and all thread counts to one before starting the process.

Create the four files in [training inputs](../local/README.md#training-inputs). Use held-out scores, first and last pointers, the ordered proposal pool, the selected mask before agreement and training references. Do not run the isolated calibration layer. Shared upstream training caches limit independence across variants.

## Method

Build one pair for an unselected proposal B that intersects just one selected proposal A. A must be in the original selected mask and have no other selected overlaps. Require the words of A or B to recur in a candidate in another sentence of that paper, ignoring case. Protect existing nested and multi-label groups. A proposal available only from a pointer gets a missing-score flag and a default log odds of -2.

Freeze the encoder. Project each contextual wordpiece vector from 1024 to 64 dimensions with a fixed sign matrix, then average the pieces of each word. Compare the mention and its four-word flanks to other occurrences, separating matches by type and selection status. The model uses 72 structural and score features plus 34 similarity features.

Remove A from the sentence and leave all other selected mentions fixed. Recompute the [typed, exact-first matching](../deberta/evaluation/matching.py) for each of the three alternatives. Each outcome gives the additional hits for A alone, B alone and both.

| Outcome | Interpretation |
| --- | --- |
| 000 | Neither option adds a match |
| 101 | A is useful |
| 011 | B is useful |
| 111 | Either one can claim the same match |
| 112 | Both add separate matches |

Fit a regularized softmax with a score prior, sharing unit training weight among all alternatives of each A. For each possible action, subtract the expected hits from keeping A and charge half of the fitting-set baseline micro F1 per net extra prediction. Retain the worst estimate across the four fitted models. Choose at most one action per sentence, with coordinates and then action order breaking ties. Keep A unchanged unless the gain exceeds the margin.

Each model is fitted on three training partitions. Pool the predictions on the fourth partition from each corresponding model. Pick the margin maximizing partial micro F1 on those held-out predictions. Try no changes, 0.15, 0.10, 0.05, 0.025 and 0 in this order, retaining the first in a tie. The blind projection supplies no labels or tuning signal.

## Run from the combined root

Use new paths for each run. The private training file must contain the same papers and order used for the proposal export, with sentence words and training annotations. The blind input contains document identifiers and sentences only.

~~~sh
mkdir -p work/joint

# Vector environment, once per split
python -B context_pairs/vectors.py --base work/deberta_base --input work/train.jsonl --output work/joint/train_vectors
python -B context_pairs/vectors.py --base work/deberta_base --input work/evaluation.blind.jsonl --output work/joint/eval_vectors

# Selector fitting environment
python -B context_pairs/test_pairs.py -v
python -B context_pairs/train_pairs.py --train work/train.jsonl --folds work/train_parts/0.jsonl work/train_parts/1.jsonl work/train_parts/2.jsonl work/train_parts/3.jsonl --vectors work/joint/train_vectors --out work/joint/models.json

# Neighbor CPU environment
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B context_pairs/apply_pairs.py --blind work/evaluation.blind.jsonl --gp work/gp_eval/logits.npz --span work/span_eval/scores.npz --intro work/intro/evaluation --scale8 work/adapt/evaluation --reference work/mix_seven --binding work/seven_binding.json --params work/neighbor --pointer work/pointer_model --last work/tail_model --vectors work/joint/eval_vectors --model work/joint/models.json --out work/joint/model.jsonl
cd deberta
python -B -E -S -m submission check --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/joint/model.jsonl
python -B -E -S -m submission pack --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/joint/model.jsonl --archive ../work/joint/predictions.zip
python -B -E -S -m submission verify --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/joint/model.jsonl --archive ../work/joint/predictions.zip
~~~

The final commands validate the evaluation archive locally. No upload step is included.
