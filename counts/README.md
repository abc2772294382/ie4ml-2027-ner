# Document calibration for named entities

Start with [two-direction agreement](../tail/README.md). Keep the same original scores, selection masks and eligibility rules as [local calibration](../local/README.md). Fit one slope for the whole training subset. No predictions from the paired or local calibration models are used.

## Training inputs

Prepare [four out-of-fold files](../local/README.md#training-inputs) in the original training order within each random group. Add one integer field named `reference` to each training row. For that document, count the original pool entries whose probability from the [mixed baseline](../mix_adapt/README.md) is at least 0.38. Use the original, unrounded average of the two probability estimates in the same fold. The count is taken before reranking, first-word support or any supplement. The sum of the binary keep mask supplies the second count. Do not use the gold count for either value.

For each paper, compute twenty times the relative change in the count, clipped to the interval from -1 to 1. Use zero for a missing denominator. The training target uses the isolated candidates and their marginal utility labels. Compute the sum of label minus original probability divided by the sum of probability times one minus probability. Use the sigmoid of the pointer-adjusted log odds as the probability. Limit this correction to the interval from -2 to 2.

Fit an equal-paper regression on the centered values, adding 10 to the denominator of the slope. Each of four fits excludes a different random group. Only the slope and the training input mean are retained. No labels are used to estimate a new paper's count change.

## Inference

Measure the cutoff halfway between the last selected and first rejected score in the initial mask. In each fit, multiply the centered count change by the slope and limit the shift to the interval from -0.5 to 0.5. Only change an isolated candidate when every fit moves it strictly to the other side of the cutoff. Rank changes by the smallest margin, breaking ties by coordinates. Keep at most one change per sentence.

Run from the root of a private working copy with the same single-threaded environment and assertions enabled. Prepare the blind inputs using the [local workflow](../local/README.md). The training stage only uses the original training articles.

~~~sh
python -B counts/test_counts.py -v
mkdir -p work/counts
python -B counts/train_counts.py --train inputs/train.jsonl --folds work/train_parts/0.jsonl work/train_parts/1.jsonl work/train_parts/2.jsonl work/train_parts/3.jsonl --out work/counts/models.json
python -B counts/apply_counts.py --blind work/evaluation.blind.jsonl --gp work/gp_eval/logits.npz --span work/span_eval/scores.npz --intro work/intro/evaluation --scale8 work/adapt/evaluation --reference work/mix_seven --binding work/seven_binding.json --params work/neighbor --pointer work/pointer_model --last work/tail_model --model work/counts/models.json --out work/counts/model.jsonl
cd deberta
python -B -E -S -m submission check --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/counts/model.jsonl
python -B -E -S -m submission pack --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/counts/model.jsonl --archive ../work/counts/predictions.zip
python -B -E -S -m submission verify --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/counts/model.jsonl --archive ../work/counts/predictions.zip
~~~

The fitting command verifies the random groups against the training file and checks sentence bounds and label alignment. Only use evaluation inputs at inference and packaging time. These commands leave all outputs local.
