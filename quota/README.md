# Calibrated count for the pointer reranker

The [pointer workflow](../pointer/README.md) assigns a fixed number of proposals to each paper. This variant keeps that ordering and lets the count move by at most one twentieth of its original value, rounded up. It makes each decision independently for one paper.

## Run the submitted rule

Start at the combined root in a new private working copy. Follow the [pointer guide](../pointer/README.md) through training, blind decoding and the CPU environment setup. Keep the same inputs, file bytes, fitted models and versions. Use the following commands for the final ranking and packaging step. The reference cutoff is built in. No threshold estimation is required for inference.

~~~bash
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B quota/test_quota.py -v
mkdir work/quota_blind
python -B quota/predict.py --blind work/evaluation.blind.jsonl --gp work/gp_eval/logits.npz --span work/span_eval/scores.npz --intro work/intro/evaluation --scale8 work/adapt/evaluation --reference work/mix_seven --binding work/seven_binding.json --params work/neighbor --pointer work/pointer_model --out work/quota_blind/model.jsonl
cd deberta
python -B -E -S -m submission check --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/quota_blind/model.jsonl
python -B -E -S -m submission pack --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/quota_blind/model.jsonl --archive ../work/quota_blind/predictions.zip
python -B -E -S -m submission verify --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/quota_blind/model.jsonl --archive ../work/quota_blind/predictions.zip
~~~

For a paper with N candidates, K is the count of original reference probabilities at least 0.38. Sort by the pointer-adjusted probability in descending order, keeping proposal order for ties. The pointer adds 0.50 to log odds once for a same-type overlap in the same sentence. Count adjusted scores at least 0.4334092545668212. Clamp that count to K plus or minus ceil(K/20) and to [0, N]. Keep the corresponding prefix. For instance, K of 31 allows 29 through 33 predictions if N is large enough.

## How the threshold was estimated

Use only the training set for this step. The cutoff balances expected new partial matches against the cost of extra predictions in micro F1. For a fixed baseline with H hits, P predictions and G gold entities, one more prediction helps on average if its expected net contribution exceeds H/(P+G).

1. Use the four held-out training partitions from the [neighbor workflow](../neighbor/README.md). For each partition train the [pointer](../pointer/README.md) on the other three partitions, retaining original paper order. Decode only the held-out papers with their labels removed. Use fresh directories and the original training settings for each run.
2. For each held-out group collect the original reference probabilities and the output of the neighbor reranker. Fit the final reference model, ordered votes, feature statistics and two neural votes on the complementary groups of held-out training proposals. Use the original proposal order. Apply the same overlap bonus as in [reorder.py](../pointer/reorder.py). This is a training calibration procedure. Shared upstream models across the folds limit its use as an independent performance estimate.
3. For a private replay, write a NumPy archive with three arrays. Use `coords` for integer rows of paper index, sentence index, inclusive start word, inclusive end word and type index in the [label order](../deberta/evaluation/data.py). Remap paper indices to their zero-based positions in the original training file. Word indices are paper-global. Use aligned floating point vectors `baseline` for the reference probabilities and `adjusted` for probabilities after the pointer bonus. Preserve the order within each paper.
4. Run the command below from the combined root. [estimate.py](estimate.py) walks the allowed count window in each paper. It recomputes strict-first one-to-one partial matches in the affected sentence on every addition. An exact boundary can replace an existing match, so the target is the change in total hits. It fits one log-odds offset by equating the sum of predicted marginal probabilities to the observed total. The slope stays at one. Subtract the offset from the log odds of H/(P+G) and convert back to a probability to obtain the cutoff.

~~~bash
python -B quota/estimate.py --train inputs/train.jsonl --proposals work/training_margins.npz
~~~

The held-out estimates and the supplied cutoff depend on the upstream training runs. Small numeric differences may change marginal selections. Preserve the fixed cutoff above to reproduce inference. The [synthetic tests](test_quota.py) cover exact threshold ties, count limits, paper isolation and competing proposals.
