# IE4ML Task 1 | DeBERTa word tagger

Run the commands from **deberta/** in a fresh private copy. This system shares the [DeBERTa setup](../README.md) and evaluation tools with the span model. It trains its own word classifier from the pretrained encoder. The two systems use different task checkpoints and manifests.

## Setup

Follow the [data and access instructions](../../README.md#inputs-and-environment). Keep the original train.jsonl and validation.jsonl in the sibling directory `../inputs/`. Use the original evaluation file only with the organizers' authorization. The [GSAP-ERE data](https://doi.org/10.60914/c4c1d-s0587) by [Otto et al.](https://ojs.aaai.org/index.php/AAAI/article/view/40537) carry CC BY-NC 4.0 terms. Respect the competition terms separately. Use [Microsoft DeBERTa-v3-large](https://huggingface.co/microsoft/deberta-v3-large/tree/64a8c8eab3e352a784c658aef62be1662607476f) under its upstream terms. That revision is marked MIT. Place ordinary copies of README.md, config.json, tokenizer_config.json, spm.model and pytorch_model.bin in `../deberta-base/`. Do not place task checkpoints there.

Use the Python 3.12.3 environment described in the DeBERTa guide, with the shared requirements.txt, a compatible PyTorch 2.11.0 build and one visible BF16 accelerator. Keep assertions enabled and preserve LF line endings. The tests require only Python, zlib and NumPy. Shell commands below use POSIX syntax. Stop on error. Keep every input, output and fitted model private.

```sh
set -e
python -B -m unittest -v token_ner.test_tags token_ner.test_decode span_ner.test_packing evaluation.test_evaluation submission.test_preflight
python -B -m token_ner.portable check --manifest token_ner/frozen.json --base ../deberta-base
mkdir ../word-work
```

## Training

The encoder sees neighboring sentences for context. The head concatenates the first and last subword states for each original word. Each of ten types has two independent tag sequences, allowing two overlapping mentions of the same type. The five states are outside (O), beginning (B), inside (I), last (L) and unit (U). Each word contributes once, with no loss on context or padding. The loss multiplies cross entropy by one minus the probability of the correct tag and weights O by 0.25.

Train on the 80 training papers with seed 45 and up to 12 packs per batch. AdamW uses encoder and head peak rates of 8e-6 and 5e-4, weight decay 0.01, 10% linear warmup, linear decay and gradient norm clipping at 1. The controller creates a blind input for the 10 validation papers and checks predictions against labels outside the model process. It selects the highest validation partial micro F1 at penalty zero, keeps the earlier checkpoint on a tie and stops after two consecutive non-improvements or six epochs.

```sh
python -B -m token_ner.portable train --manifest token_ner/frozen.json --base ../deberta-base --train ../inputs/train.jsonl --validation ../inputs/validation.jsonl --out ../word-work/experiment
export MANIFEST=../word-work/experiment/trained.json
export CHECKPOINT=../word-work/experiment/fit/best.safetensors
export VALID_BLIND=../word-work/experiment/blind.jsonl
```

The reference selected epoch 6. Check the selected epoch in trained.json before comparing to the reference. Use the three variables above for a new run. Fresh training may produce different weights and results. Historical score and prediction hashes in the manifest describe the original run.

**Alternative for authorized holders of the original checkpoint only.** Skip the training block, put the original file at `../word-work/best.safetensors` and run the following block instead. The original task weights are not distributed.

```sh
export MANIFEST=token_ner/frozen.json
export CHECKPOINT=../word-work/best.safetensors
export VALID_BLIND=../word-work/validation.blind.jsonl
python -B -c "from pathlib import Path as P; from token_ner.portable import prepare; prepare(P('../inputs/validation.jsonl'), P('../word-work/validation.blind.jsonl'))"
```

## Validation

Decode each channel separately with a legal BILOU path per sentence. Subtract 0.5 from every non-O tag score at every word. The original validation study compared penalties of -1, -0.5, 0, 0.5 and 1. Each leave-one-paper-out comparison chose 0.5 on the remaining nine papers. Partial micro F1 was 0.761223 at zero and 0.770138 at 0.5. The same validation split informed checkpoint selection, so these are local estimates. Use the fixed penalty for both validation and evaluation.

```sh
python -B -m token_ner.portable check --manifest "$MANIFEST" --base ../deberta-base --checkpoint "$CHECKPOINT"
python -B -m token_ner.portable predict --manifest "$MANIFEST" --base ../deberta-base --checkpoint "$CHECKPOINT" --input "$VALID_BLIND" --input-sha256 0e19cb3b07b7a12085ff4072b4e2cc1db60eb3bab42ede86c19a24e81e3eb5fc --out ../word-work/validation
python -B -m token_ner.decode --input "$VALID_BLIND" --scores ../word-work/validation/predictions.npz --penalty 0.5 --out ../word-work/replay.jsonl
cmp ../word-work/validation/model.jsonl ../word-work/replay.jsonl
python -B -m submission check --source validation --input "$VALID_BLIND" --pred ../word-work/validation/model.jsonl
python -B -m evaluation score --strict --train ../inputs/train.jsonl --gold ../inputs/validation.jsonl --pred ../word-work/validation/model.jsonl --out ../word-work/report.json
```

The score archive contains float32 logits with shape (words, 20, 5), document lengths, labels and tags. Channel indices are twice the type index plus 0 or 1. The last axis follows O, B, I, L, U. The decode command needs only the two-field projection and the paired scores.

## Authorized evaluation and local packaging

Skip this stage without access. Keep the same MANIFEST and CHECKPOINT pair. The projection rejects nonempty annotations. Inference reads only document IDs and sentences. The [packaging tool](../submission/README.md) checks the four output fields against the unmodified original input and writes one root member named predictions.jsonl. Run the commands once in a fresh destination. Nothing is uploaded.

```sh
export SOURCE=../inputs/ie4ml-evaluation-input.jsonl
python -B -m token_ner.project --source "$SOURCE" --sha256 cd8b2040178877f1a9a7d31f83f52a50e36d6fc5072ad6135470a72b4ca1e74c --out ../word-work/evaluation.blind.jsonl
python -B -m token_ner.portable predict --manifest "$MANIFEST" --base ../deberta-base --checkpoint "$CHECKPOINT" --input ../word-work/evaluation.blind.jsonl --input-sha256 f4b2bc3d637f0fbfbe06a8764df08da48feaccff80a9d3f324ba7d15c2794c13 --out ../word-work/evaluation
python -B -E -S -m submission check --source evaluation --input "$SOURCE" --pred ../word-work/evaluation/model.jsonl
python -B -E -S -m submission pack --source evaluation --input "$SOURCE" --pred ../word-work/evaluation/model.jsonl --archive ../word-work/evaluation/predictions.zip
python -B -E -S -m submission verify --source evaluation --input "$SOURCE" --pred ../word-work/evaluation/model.jsonl --archive ../word-work/evaluation/predictions.zip
```

