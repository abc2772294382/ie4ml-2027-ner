# Ordered overlap reranking

This optional final stage uses the four encoders, proposal generator and target construction from the [seven-projection mix](../README.md#running-the-seven-projection-mix). Follow that guide from the common root through the training of the CPU ensemble and its seven-projection binding. Keep the original fit, the predicted word scores, both span exports and their metadata. Work in an authorized private working copy. The reference workflows remain independently usable.

## Training

Use the same pinned CPU environment and the same original training file. Set the numerical thread limits as in the [mixed workflow](../mix/README.md). Keep CPU fitting and prediction in separate processes. For each of the four seed-45 folds the model sees the candidates from encoders that held out those papers. The fit combines these four sets of training predictions in fold order. It only reads training labels. The reference model and the new model must share exactly the same coordinates, original feature matrix, binary targets and export identifiers.

Within each paper, sentence and type, find proposals with a nonempty direct intersection in inclusive word coordinates. Split the neighbors into earlier and later rows in the original candidate order. Compute eight features separately on each side. These consist of the natural log of one plus the count, maximum intersection over union, five maxima of rescaled model support and maximum fraction of the current span covered. Empty sides give zeros. The support columns in the original zero-based feature layout are 1, 23 and 24 through 26. Column 1 uses x/5 + 0.55, column 23 stays unchanged and the last three use (x+1)/2.

Append these 16 features, zero the original class indicators in columns 10 through 19 and retain the other columns. Refit the same L2 logistic regression and 100-stage shallow histogram tree classifier. Average their probabilities. Each paper keeps as many predictions as its own reference model selected at the inclusive 0.38 threshold. Order rows by decreasing new probability and preserve candidate order at ties. There are no class quotas. Keep any local scores separate from blind evaluation.

~~~sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0
python -B rerank/test_rank.py -v
python -B rerank/rank.py train --train-file inputs/train.jsonl --gp-root work --span-root work --intro work/intro --scale8 work/adapt --reference work/mix_seven --binding work/seven_binding.json --out work/ordered.json
~~~

## Blind prediction and archive

Complete the authorized dense and word exports under the [seven-projection instructions](../mix_adapt/README.md). Use the verified two-field projection, the same reference parameters and the full seven-projection export. The original input is used for format checking and archive construction. Run in the CPU environment from the common root.

~~~sh
mkdir work/ordered_blind
python -B rerank/rank.py predict --blind work/evaluation.blind.jsonl --gp work/gp_eval/logits.npz --span work/span_eval/scores.npz --intro work/intro/evaluation --scale8 work/adapt/evaluation --reference work/mix_seven --binding work/seven_binding.json --params work/ordered.json --out work/ordered_blind/model.jsonl
cd deberta
python -B -E -S -m submission check --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/ordered_blind/model.jsonl
python -B -E -S -m submission pack --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/ordered_blind/model.jsonl --archive ../work/ordered_blind/predictions.zip
python -B -E -S -m submission verify --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/ordered_blind/model.jsonl --archive ../work/ordered_blind/predictions.zip
~~~

All commands run locally. Preserve source bytes and keep the source checkout separate from private inputs and generated files. Numerical differences across hardware or software versions can affect close rankings.
