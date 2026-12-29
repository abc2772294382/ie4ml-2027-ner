# Paired word evidence and two CPU classifiers

Place mix/, intro/ and scale8/ next to the existing semq/, cross/, qwen/, scibert/ and deberta/ directories. This extension leaves those pipelines unchanged. Use a clean private checkout with LF line endings, enabled assertions and fresh output paths. All commands start at the common root and use a POSIX shell. Keep data, derived files, weights and learned parameters private. Use only authorized task inputs and base checkpoints under the terms in the linked upstream guides.

This is a fixed exploratory run. Its training-only gain missed the predeclared minimum. The preceding semantic baseline remains the reference. The audit documents that decision and never chooses a new configuration. Do not select a new threshold, model or checkpoint from validation or blind outputs.

## Inputs and environments

* Use the [cross instructions](../cross/README.md) through **CPU fit, training-only decision and validation**. Supply inputs/train.jsonl and inputs/validation.jsonl. Generate independent SciBERT endpoint and DeBERTa GlobalPointer (GP) folds, then their full fits and dense validation exports. Keep work/foldN and work/gpN with short.npz and config.json, plus work/validation.blind.jsonl, work/span_val/scores.npz and work/gp_val/logits.npz. The endpoint model uses epoch three and GP uses epoch six. The separate DeBERTa word tagger is unused.
* To reproduce the training comparison, follow steps 2 and 3 in the [semantic guide](../semq/README.md) to produce work/semantic. Its ordinary 4B fold outputs serve only as the reference in audit.py. Do not feed them to the paired model.
* In the [word classifier environment](../qwen/README.md) use Python 3.12 with the shared requirements and a compatible BF16 accelerator. Follow the [opening-context](../intro/README.md) and [larger model](../scale8/README.md) instructions for pinned inventories. Put the 4B and 8B base files in qwen/base and scale8/base respectively. Run each command in a fresh process. These jobs can run sequentially.
* The CPU environment uses Python 3.9 and the versions in mix/requirements.txt. Scikit-learn is needed to fit and test the tree exporter. Inference uses NumPy and SciPy with the shared source. When moving between environments, leave PYTHONPATH unset for the CPU steps. Start with the default sibling layout and leave CROSS_SYSTEMS unset.

## Word-level evidence

The split sorts training document keys, shuffles with Python random.Random(45), takes every fourth key and restores source order. Each of four independent fits starts from the public base, learns from the complementary 60 papers and scores only the held-out 20. Each separate full fit uses all 80 training papers. Use epoch three throughout. Both classifiers use a repeated core and second-copy supervision. Only the smaller model receives the same-paper opening prefix of up to 96 subwords. Validation labels never enter the reranker fit.

~~~sh
set -e
export PYTHONPATH="$PWD/qwen"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B -m qwen_ner.data --train inputs/train.jsonl --validation inputs/validation.jsonl --out work/lang
mkdir -p work/intro work/scale8
for i in 0 1 2 3
do
  python -B -m intro.run fold --base qwen/base --data work/lang --train inputs/train.jsonl --fold "$i" --out "work/intro/fold$i"
  python -B scale8/run_scale8.py fold --base scale8/base --data work/lang --fold "$i" --out "work/scale8/fold$i"
done
python -B -m intro.run full --base qwen/base --data work/lang --train inputs/train.jsonl --out work/intro_full
python -B scale8/run_scale8.py full --base scale8/base --data work/lang --train inputs/train.jsonl --out work/scale8_full
python -B -m intro.run validation --base qwen/base --data work/lang --model work/intro_full --out work/intro/validation
python -B scale8/run_scale8.py validation --base scale8/base --data work/lang --model work/scale8_full --out work/scale8/validation
unset PYTHONPATH
~~~

Each READY.sha256 covers config.json, predictions.npz, predictions.jsonl, index.npz, short.npz, fixed05.npz, gap.npz and roles.npz. Keep each export intact. The integration verifies the receipt, model revision, training exclusions, token order, original sentence offsets and label axes. It requires matching float32 logits shaped [words, 20, 5] with two lanes per class and states O B I L U. The shared supervision and lane assignment are essential. Coordinates use zero-based paper and sentence ordinals and inclusive document-level word boundaries.

## CPU training and audit

~~~sh
python -m pip install -r mix/requirements.txt
python -m pip check
python -B mix/test_mix.py -v
python -B mix/workflow.py train --train-file inputs/train.jsonl --gp-root work --span-root work --intro work/intro --scale8 work/scale8 --out work/mix
python -B mix/audit.py --train inputs/train.jsonl --semantic work/semantic --fit work/mix --out work/mix-audit.json
~~~

Average the two float32 logit tensors elementwise. Decode that mean with the shared legal path algorithm at zero and 0.5 non-background penalty. Retain GP logits at least -4, followed by additional unique typed spans common to both decodes. GP rows use descending score. Additions use descending forced-path mean. Ties use start, end and label. Reuse all 27 semantic features, including original endpoint support and continuous lane margins. Keep the existing one-to-one target. A row is positive if appending it increases the number of same-type partial matches with exact matches given priority.

For each held group fit on the other three groups of out-of-fold evidence. Then fit once on the complete training evidence. Use the original logistic regression with L2 strength 10 and a histogram gradient boosting classifier with seed 45, depth 3, at most eight leaves, minimum leaf size 128, 100 rounds, learning rate 0.065, L2 strength 5 and no early stopping. Use equal arithmetic weights on the two probabilities and accept values at least 0.38. No extra suppression is applied. The private parameters.json stores the numeric split tables, linear parameters, source digests and ordered feature names. Training checks numeric tree replay against the library classifier. Keep the exact same implementation and output of the full fit for every prediction.

The audit pairs papers against the semantic baseline and reports the 0.003 partial micro F1 target, group and paper wins, a paired paper bootstrap, leave-out checks, strict matches, short papers and unseen expressions. The upstream training sets overlap across folds, so this is not a fully nested estimate. Validation also informed upstream work. The CPU path was replayed from cached encoder exports. A fresh end-to-end training run on new hardware was not performed. Floating-point and library differences can alter results.

## Fixed validation

Prediction takes only the two-field projection (doc_id and sentences), dense encoder exports and fitted parameters. Only the separate scoring step receives annotations. The same command handles authorized blind inputs.

~~~sh
python -B mix/workflow.py predict --blind work/validation.blind.jsonl --gp work/gp_val/logits.npz --span work/span_val/scores.npz --intro work/intro/validation --scale8 work/scale8/validation --params work/mix/parameters.json --out work/mix_val.jsonl
cd deberta
python -B -E -S -m submission check --source validation --input ../work/validation.blind.jsonl --pred ../work/mix_val.jsonl
python -B -m evaluation score --train ../inputs/train.jsonl --gold ../inputs/validation.jsonl --pred ../work/mix_val.jsonl --strict --out ../work/mix_report.json
cd ..
~~~

## Optional authorized blind inference

Use **Authorized evaluation and local packaging** in the cross guide through the two dense exports. Keep the unmodified source for packaging. Independently verify its SHA-256 in EVAL_SHA and the two-field projection digest in PROJECTION_SHA. In the word classifier environment use the same two full fits.

~~~sh
export PYTHONPATH="$PWD/qwen"
python -B -m qwen_ner.data --train inputs/train.jsonl --validation inputs/validation.jsonl --evaluation inputs/ie4ml-evaluation-input.jsonl --expected-sha "$EVAL_SHA" --out work/lang_blind
python -B -m intro.run evaluation --base qwen/base --data work/lang_blind --model work/intro_full --out work/intro/evaluation --expected-sha "$EVAL_SHA" --expected-projection "$PROJECTION_SHA"
python -B scale8/run_scale8.py evaluation --base scale8/base --data work/lang_blind --model work/scale8_full --out work/scale8/evaluation
unset PYTHONPATH
~~~

Return to the CPU environment. The output retains nested and equal-boundary types, sorts by start, end and label within sentences and writes an empty relation list for every sentence. These commands only prepare and check a local archive.

~~~sh
mkdir work/mix_blind
python -B mix/workflow.py predict --blind work/evaluation.blind.jsonl --gp work/gp_eval/logits.npz --span work/span_eval/scores.npz --intro work/intro/evaluation --scale8 work/scale8/evaluation --params work/mix/parameters.json --out work/mix_blind/model.jsonl
cd deberta
python -B -E -S -m submission check --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/mix_blind/model.jsonl
python -B -E -S -m submission pack --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/mix_blind/model.jsonl --archive ../work/mix_blind/predictions.zip
python -B -E -S -m submission verify --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/mix_blind/model.jsonl --archive ../work/mix_blind/predictions.zip
cd ..
~~~
