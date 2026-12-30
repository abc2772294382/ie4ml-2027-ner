# Neural overlap vote

This optional CPU model keeps the original document counts and adds a third vote to the [ordered overlap model](../rerank/README.md). It operates on proposals, without access to evaluation annotations. Run it from a fresh, private working copy. All fitted parameters belong in your private work directory.

## Inputs and environment

1. From the repository root, follow the [seven-projection guide](../README.md#running-the-seven-projection-mix) through the reference ensemble, its binding and both full and held-out exports. The four source systems and training targets are unchanged. Finish the blind exports for the same split before the prediction step. Return to the common root. This script refits the ordered model from the original training folds.
2. Use Python 3.9 with the pinned mix CPU packages and the CPU-only build of PyTorch 2.8.0. Use a separate environment for the CPU model. Start without custom module search paths. Keep assertions enabled. Each training run needs a new output directory. The tests use synthetic features only.

~~~sh
set -e
python -m pip install -r mix/requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B neighbor/test_vote.py -v
python -B neighbor/vote.py train --train-file inputs/train.jsonl --gp-root work --span-root work --intro work/intro --scale8 work/adapt --reference work/mix_seven --binding work/seven_binding.json --out work/neighbor
~~~

## Algorithm

The training rows come from the four held-out training folds in fold order. Assign disjoint document indices before concatenating proposals. Use the ordered 43 features with the ten class indicators zeroed, the original incremental one-to-one match targets and no development labels. For the network only, standardize by training population statistics, set constant columns to zero and clip to the interval [−6, 6].

Two proposals are neighbors if their inclusive spans directly intersect in a sentence of the same document. Split neighbors into earlier proposals of the same type, later proposals of that type and other types. Use proposal order for earlier and later. Encode every row with the same 32-unit SiLU layer. For each of the three groups form a weighted mean with weights proportional to intersection over union. An empty group gives zero. Feed the target encoding, these three means and the three log-transformed counts to a binary classifier with two hidden layers. This is one message-passing step.

Fit for 16 epochs per seed (45 and 145), shuffling entire sentences within each epoch. Use binary cross entropy, AdamW, a cosine schedule, gradient norm clipping at 2 and a final partial batch when needed. Average the two final probabilities. Give the logistic, boosted tree and neural votes equal weight. Keep as many predictions per document as the original seven-projection reference at its inclusive 0.38 threshold. Resolve score ties by original row order. This imposes no category budgets or hard overlap constraints.

## Inference

Use the same exports and working copy as for fitting. Keep the environment variables above and use a new process. The output file and archive must be absent before the first run. Exact numerical results near a cutoff may depend on the hardware and software build.

~~~sh
mkdir work/neighbor_blind
python -B neighbor/vote.py predict --blind work/evaluation.blind.jsonl --gp work/gp_eval/logits.npz --span work/span_eval/scores.npz --intro work/intro/evaluation --scale8 work/adapt/evaluation --reference work/mix_seven --binding work/seven_binding.json --params work/neighbor --out work/neighbor_blind/model.jsonl
cd deberta
python -B -E -S -m submission check --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/neighbor_blind/model.jsonl
python -B -E -S -m submission pack --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/neighbor_blind/model.jsonl --archive ../work/neighbor_blind/predictions.zip
python -B -E -S -m submission verify --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/neighbor_blind/model.jsonl --archive ../work/neighbor_blind/predictions.zip
~~~

These commands create and check a local archive. The guide covers fitting the final system and producing predictions. Keep private texts, exports, model states and predictions out of version control.
