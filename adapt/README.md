# Seven-projection 8B word classifier

Place this package beside the shared `qwen/` and `scale8/` folders. Run from their common parent with Python 3.12, a BF16-capable GPU and the pinned packages in `scale8/requirements.txt`. Keep Python assertions on. Use a fresh process per mode and private directories for data and model files.

## Assets and protocol

Use the original [Qwen3-8B-Base revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4](https://huggingface.co/Qwen/Qwen3-8B-Base/tree/49e3418fbbbca6ecbdf9608b4d22e5a407081db4) under Apache 2.0. Place the ten files listed in `scale8/assets.json` in `base/`. All hashes are checked before local loading. The shared Qwen documentation covers the dataset terms. Supply your own authorized files.

Keep the frozen backbone, double-pass word inputs and two BILOU lanes per type. Use rank 8, alpha 16 on all layers for query, value, key, attention output, gate, up and down. Initialize the original query, value and classifier first. Extend them with a separate CPU random stream seeded with 450708 and zero output matrices. The original training seed is 45. The model learns 21,823,488 adapter and 4,247,140 head parameters. The shared optimizer uses AdamW at 0.00015 and 0.0008, weight decay 0.01, 10% warmup, linear decay and gradient clipping at 1. Keep three epochs, 4096 padded positions and at most 16 examples per batch. Only second-pass original words have targets. No opening prefix is used.

## Training and checks

```sh
python -m pip install -r scale8/requirements.txt
export PYTHONPATH="$PWD/qwen"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 QWEN_BASE="$PWD/base"
python -B -m unittest -v adapt.test_adapt qwen_ner.test_packing
python -B -m qwen_ner.data --train data/train.jsonl --validation data/validation.jsonl --out inputs
python -B -m adapt.run full --base base --data inputs --train data/train.jsonl --out trained
python -B -m adapt.run validation --base base --data inputs --model trained --out evidence/validation
python -B -m adapt.check --source inputs/validation.jsonl --out evidence/validation --receipt validation-check.json
for k in 0 1 2 3; do
  python -B -m adapt.run fold --base base --data inputs --train data/train.jsonl --fold "$k" --out "evidence/fold$k"
  python -B -m adapt.check --source "inputs/held$k.jsonl" --out "evidence/fold$k" --receipt "check$k.json"
done
```

The full fit uses 80 papers. Each split verifies both the 60 training papers and the 20 held-out inputs against the fixed document assignment, initializes from the base with fresh adapters and scores once after epoch three. No fold can accept a task checkpoint. Validation and evaluation require the full three-epoch adapter and its matching metadata.

## Optional authorized blind scoring

Use trusted input and projected-file hashes supplied separately. Preparation rejects annotations or overlap in document identifiers and complete token sequences. Only the two-field projection is accepted by the scoring process. Keep the output private.

```sh
python -B -m qwen_ner.data --train data/train.jsonl --validation data/validation.jsonl --evaluation "$BLIND_INPUT" --expected-sha "$SOURCE_SHA" --out blind-inputs
python -B -m adapt.run evaluation --base base --data blind-inputs --model trained --out evidence/evaluation --expected-sha "$SOURCE_SHA" --expected-projection "$PROJECTION_SHA"
python -B -m adapt.check --source blind-inputs/evaluation.jsonl --out evidence/evaluation --receipt evaluation-check.json
```

## Interoperability

Use a separate evidence root for this branch. Its configuration requires `architecture=seven_projections`, the seven ordered targets and `extra_seed=450708`. Preserve the original two-projection evidence separately. The shared publisher creates config.json, predictions.jsonl, predictions.npz, short.npz, fixed05.npz, index.npz, gap.npz and roles.npz with READY.sha256. Scores are float32 [words,20,5] with two adjacent lanes per type and O/B/I/L/U states. Word intervals are inclusive and document-relative. The independent check rebuilds both legal decodes from the scores at zero and 0.5 per non-background word. It checks indices, support and both lanes. Use the shared evidence reader.

A fresh training run can differ numerically across devices. Archived validation and four held-out sets were checked for split, order and score compatibility. This review does not include fresh training of all five fits. The package includes no data, trained parameters, fitted coefficients, predictions or submission logic.
