# Whole-word opening context for the double-pass 4B classifier

Place this folder next to the shared `qwen/` folder. Run the commands from their common parent. The module uses the public word classifier, optimizer step, frozen asset loader, data preparation and evidence format from that folder. No change to the shared files is required. Use a private working directory for model files, documents and generated evidence.

## Source and runtime

Use the [Qwen3-4B-Base revision 906bfd4b4dc7f14ee4320094d8b41684abff8539](https://huggingface.co/Qwen/Qwen3-4B-Base/tree/906bfd4b4dc7f14ee4320094d8b41684abff8539) under its Apache-2.0 license. Provide the files in the shared `qwen/qwen_ner/assets.json` inventory in `base/`. They are checked before local safetensors loading. See the shared Qwen README for the data access terms. Supply your own authorized train and validation files. The optional blind input must have no entity or relation annotations.

Use Python 3.12.3 with one visible accelerator, BF16 and scaled dot-product attention support, plus the packages pinned in `qwen/requirements.txt`. Keep assertions enabled. Use a clean environment without optional kernel extensions. Run each training or inference command in a new process. On systems with a different path separator, set the equivalent Python module search path.

```sh
python -m pip install -r qwen/requirements.txt
export PYTHONPATH="$PWD/qwen"
export QWEN_BASE="$PWD/base"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B -m unittest -v intro.test_intro qwen_ner.test_packing
python -B -m qwen_ner.data --train data/train.jsonl --validation data/validation.jsonl --out inputs
```

## What changes

Take the longest initial sequence of complete words within 96 subwords of the same document, including sentence separators. Only include words preceding the current core. Add a double newline if the prefix is nonempty. Keep the entire original double-pass core, its causal attention and its second-pass word targets. No prefix position is a scored word. Use the original unextended lengths for batch grouping and shuffling. The actual model input can therefore exceed the original padded-token budget. A long sentence may cross cores. Collect scores in the original document order before decoding whole sentences.

The backbone is frozen. Use query and value adapters of rank 8 and scale 16/8 on each of 36 layers, the shared 512-unit word head, two BILOU lanes per type, seed 45 and three epochs. AdamW uses 0.00015 for adapters and 0.0008 for the head, weight decay 0.01, gradient clipping at 1, a 10% linear warmup and linear decay. The shared objective uses background weight 0.25 and focal exponent 1. Batches have at most 16 examples with a pre-extension budget of 4,096. All modes use the identical type order. The reference full fit selected epoch three on the unpenalized local validation score. This entry point fixes that epoch and omits intermediate exports.

## Full fit, validation and four independent folds

```sh
python -B -m intro.run full --base base --data inputs --train data/train.jsonl --out trained
python -B -m intro.run validation --base base --data inputs --model trained --out evidence/validation
python -B -m intro.check --source inputs/validation.jsonl --out evidence/validation --receipt validation-check.json
for k in 0 1 2 3; do
  python -B -m intro.run fold --base base --data inputs --fold "$k" --train data/train.jsonl --out "evidence/fold$k"
  python -B -m intro.check --source "inputs/held$k.jsonl" --out "evidence/fold$k" --receipt "fold$k-check.json"
done
```

The preparation step verifies each original input digest and generates a fixed document split. Full training uses 80 papers. Each independent fold starts from the same public base and trains on 60 papers. It validates the complement and exact input identities before training and scores only the 20 held-out documents after removing all annotations. A learned full model cannot initialize a fold.

## Optional authorized blind inference

Use only independently verified source and two-field projection digests. The preparation command checks for duplicate IDs and identical word sequences across sets. The inference command verifies both digests again, accepts only document identifiers and original word lists, and checks against the training and validation identities stored with the adapter. Keep this output private.

```sh
python -B -m qwen_ner.data --train data/train.jsonl --validation data/validation.jsonl --evaluation "$BLIND_INPUT" --expected-sha "$SOURCE_SHA" --out blind-inputs
python -B -m intro.run evaluation --base base --data blind-inputs --model trained --out evidence/evaluation --expected-sha "$SOURCE_SHA" --expected-projection "$PROJECTION_SHA"
python -B -m intro.check --source blind-inputs/evaluation.jsonl --out evidence/evaluation --receipt evaluation-check.json
```

## Evidence and limits

Each READY.sha256 manifest covers config.json, predictions.jsonl, predictions.npz, index.npz, short.npz, fixed05.npz, gap.npz and roles.npz. The float32 array has shape [words,20,5]. Columns 2i and 2i+1 carry the two lanes of type i, with states O, B, I, L and U. Coordinates use zero-based document and sentence ordinals and inclusive document-level word endpoints. The primary decode has zero penalty. The fixed diagnostic subtracts 0.5 per non-background word before legal path decoding. The shared Evidence class reads either original or prefixed scores. Its support values are uncalibrated. The independent check rebuilds both decodes, word and sentence offsets, support, gap and per-lane arrays from the complete logits.

Use the hashes from a single coherent run. An independent retraining or another device can produce different floating-point values. The portable variant was checked against archived split identities, batch order and evidence. A fresh four-fold retraining is outside this review. This patch contains no task examples, model parameters, output scores or submission logic.
