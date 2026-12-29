# Seven-projection word evidence with the original CPU mixer

Add this directory as a sibling of mix/ and adapt/ in the combined source tree. Leave the existing workflows and fitted artifacts unchanged. The original mix workflow already accepts two compatible word exports. Use a fresh destination for each fit and a separate binding for each projection family. The small guard checks the right encoder family, the two training sources and the parameter digest. The decision script compares the fixed replacement with both preceding fits. Neither script changes feature extraction or classification.

## Produce the inputs

Run from the common root. Follow the [cross guide](../cross/README.md) for the original train input, the two-field validation projection, GP and endpoint out-of-fold exports and their full fits. Follow the [semantic guide](../semq/README.md) for work/semantic, and the [mixed guide](../mix/README.md) for work/mix, the original Q/V reference. Retain work/gp0 through work/gp3, work/fold0 through work/fold3, work/intro, work/scale8 and the full-fit dense exports. The ordinary semantic and Q/V fits are needed for the training comparison only.

Use the [seven-projection guide](../adapt/README.md) to produce work/adapt/fold0 through work/adapt/fold3, work/adapt/validation and, only for an authorized unlabeled run, work/adapt/evaluation. Use the same training and projected texts as the original mixed system. Start each encoder fold from its base and train only on the 60 papers outside its held-out 20. For full fits train on all 80 training papers. Use the original groups, seed 45 and the third epoch. Keep the original same-paper prefix on the left. On the right use the ordinary core, seven_projections, the ordered q, v, k, o, gate, up and down projections, and extra seed 450708. The two token streams must share word order, assignment of both lanes, ten label axes and the O B I L U state order.

Each word export needs the eight files and READY.sha256 described in the mixed guide. The right slot of that CLI is named --scale8 for both variants. For the new fit it points to work/adapt. Training first averages the two float32 logit tensors. The original GP threshold of −4 and agreement between both legal word decodes at penalties 0 and 0.5 define the typed candidates. The endpoint encoder contributes support. Keep all 27 features and the original one-to-one incremental target. Average logistic regression and the fixed shallow histogram classifier equally and accept probabilities at least 0.38. Preserve all accepted types even when boundaries coincide.

## CPU reproduction and training decision

Use the CPU environment in [mix requirements](../mix/requirements.txt) including scikit-learn 1.0.2. Keep assertions on. Use local private storage with LF source files. No additional dependencies are needed.

~~~sh
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B mix_adapt/test_guard.py
python -B mix/workflow.py train --train-file inputs/train.jsonl --gp-root work --span-root work --intro work/intro --scale8 work/adapt --out work/mix_seven
python -B mix_adapt/guard.py bind --mode seven --fit work/mix_seven --intro work/intro --scale8 work/adapt --out work/seven_binding.json
python -B mix_adapt/guard.py bind --mode qv --fit work/mix --intro work/intro --scale8 work/scale8 --out work/qv_binding.json
python -B mix_adapt/decision.py --train inputs/train.jsonl --semantic work/semantic --original work/mix --adapted work/mix_seven --out work/seven_decision.json
~~~

Check the training decision before opening validation. The two minimum partial micro F1 gains are 0.003 against the semantic reference and 0.0015 against the original mixed reference. Both comparisons must pass the same document, fold, uncertainty, short-paper, unseen-phrase and strict-match checks. The paired bootstrap draws whole papers with replacement 2,000 times using seed 42. There is no threshold search. The original mixed decision remains separate. The shared upstream training papers limit the independence of this estimate.

## Unlabeled prediction

Only the separate evaluation step may use annotations. Supply an unchanged two-field projection containing doc_id and sentences, the original full dense exports, both full word exports, the new parameters and their binding. Confirm that all four full fits used the prescribed checkpoints and identical original word coordinates. Keep every fit, binding and output private.

~~~sh
python -B mix_adapt/guard.py predict --mode seven --fit work/mix_seven --binding work/seven_binding.json --blind work/validation.blind.jsonl --gp work/gp_val/logits.npz --span work/span_val/scores.npz --intro work/intro/validation --scale8 work/adapt/validation --out work/seven_val.jsonl
~~~

Use the original mixed workflow for the preceding version. To check that version through the guard, use --mode qv, work/mix, its Q/V binding and work/scale8/validation. Never use a Q/V binding for a seven-projection fit. Retain a sealed copy of the predictions before consulting the separate scorer. Validation was also used in upstream studies. Avoid selecting new hyperparameters from this comparison.

For authorized evaluation follow the cross and mixed guides to verify the original input, create its two-field projection and obtain work/gp_eval, work/span_eval and work/intro/evaluation. Pair these with the corresponding seven-projection export. Preserve the original input for the local packaging commands.

~~~sh
mkdir work/seven_blind
python -B mix_adapt/guard.py predict --mode seven --fit work/mix_seven --binding work/seven_binding.json --blind work/evaluation.blind.jsonl --gp work/gp_eval/logits.npz --span work/span_eval/scores.npz --intro work/intro/evaluation --scale8 work/adapt/evaluation --out work/seven_blind/model.jsonl
cd deberta
python -B -E -S -m submission check --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/seven_blind/model.jsonl
python -B -E -S -m submission pack --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/seven_blind/model.jsonl --archive ../work/seven_blind/predictions.zip
python -B -E -S -m submission verify --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/seven_blind/model.jsonl --archive ../work/seven_blind/predictions.zip
~~~

The CPU path was exercised from cached encoder exports. Training all upstream encoders from scratch on another machine has not been verified. Exact probabilities can depend on dependency versions and numerical kernels. The commands only produce local files.
