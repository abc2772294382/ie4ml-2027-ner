# Paired selection for named entities

Start with [two-direction agreement](../tail/README.md). Keep the number of predictions of every type in every paper fixed. Use the same evidence and eligibility rules as in [local calibration](../local/README.md#training-inputs). Only the paired models in this directory make changes. They have their own objective and receive the original proposals directly.

## Learning a preference

Within each training paper, form pairs of an unselected point and a selected point of the same type in distinct sentences. Apply the original isolated-mention protections and the 1.5 log-odds window before pairing. For the first point, compute whether adding it increases the number of partial matches. For the second, compute whether removing it decreases the number of matches. Recompute each affected sentence with the exact-first one-to-one matcher. Different sentences make these effects additive.

Keep a training pair only if these two binary values differ. Its label is one if the unselected point gains a match while removing the other costs none. The weight is the average reciprocal number of feasible partners of the two points, counting partners before dropping ties.

The conditional logistic regression uses the raw difference of the pointer-adjusted log odds as an offset. Its correction uses the score difference and differences of the eight exact and eight overlapping evidence indicators. It has a shared weight vector and a deviation per type. The quadratic penalty has precision 16 for shared weights and 64 for deviations. Each of four fits leaves out a different training partition. All training papers contribute to three fits.

## Prediction

Use the original quotas and the two-direction agreement supplement. Preserve the unrounded calculation of the prior. Compute the log odds of the raw neighbor probability and then add 0.5 for same-class first-pointer overlap. Compare the worst corrected score difference over the four models for every eligible pair. Take only strictly positive differences in descending order, resolving ties by the coordinates of the entering and leaving mentions. Once used, both sentences are unavailable for further changes.

## Reproduction

From the combined root, prepare the four private training partitions in the [local training format](../local/README.md#training-inputs) and all blind inputs from that workflow. Use the same single-threaded environment. Run with assertions enabled in a private working copy. Use unchanged original training bytes in their original line order.

~~~sh
python -B paired/test_pairs.py -v
mkdir -p work/paired
python -B paired/train_pairs.py --train inputs/train.jsonl --folds work/train_parts/0.jsonl work/train_parts/1.jsonl work/train_parts/2.jsonl work/train_parts/3.jsonl --out work/paired/models.json
python -B paired/apply_pairs.py --blind work/evaluation.blind.jsonl --gp work/gp_eval/logits.npz --span work/span_eval/scores.npz --intro work/intro/evaluation --scale8 work/adapt/evaluation --reference work/mix_seven --binding work/seven_binding.json --params work/neighbor --pointer work/pointer_model --last work/tail_model --model work/paired/models.json --out work/paired/model.jsonl
cd deberta
python -B -E -S -m submission check --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/paired/model.jsonl
python -B -E -S -m submission pack --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/paired/model.jsonl --archive ../work/paired/predictions.zip
python -B -E -S -m submission verify --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/paired/model.jsonl --archive ../work/paired/predictions.zip
~~~

The fitting command verifies the random groups against the training file and checks sentence bounds and label alignment. Only use evaluation inputs at inference and packaging time. These commands leave all outputs local.
