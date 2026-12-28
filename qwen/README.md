# Qwen3-4B-Base evidence for the IE4ML entity pipeline

Place this folder alongside the existing cross, deberta and scibert folders. Run every command below from qwen/ in a private workspace. This is an upstream feature producer. Its two decodes are inputs for downstream checks. No bundling, submission or account access is needed.

## Sources and scope

Obtain the unchanged 80-paper train.jsonl and 10-paper validation.jsonl from the [shared task](https://www.codabench.org/competitions/18734/) under its access terms. The underlying [GSAP-ERE dataset](https://doi.org/10.60914/c4c1d-s0587) by Otto et al. is available under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep all materials and outputs private. Get the unannotated evaluation file separately only if authorized. This patch contains code and the public base inventory. It does not ship documents, learned parameters or predictions.

Download exactly the files in [assets.json](qwen_ner/assets.json) from the [pinned Qwen3-4B-Base revision](https://huggingface.co/Qwen/Qwen3-4B-Base/tree/906bfd4b4dc7f14ee4320094d8b41684abff8539) into base/. See the upstream Apache-2.0 license and model card. The runner checks every SHA-256 before loading the built-in Qwen3Model and the published tokenizer. It uses safetensors and local files only. No repository Python code, inference API, generative decoding, chat template, quantization or additional external training data are used.

[Ewais, Hashish and Ali, Just Pass Twice, ACL 2026](https://aclanthology.org/2026.acl-long.526/) motivated the concatenated input. Our supervised method independently implements the repeated context, updates query and value low-rank adapters and learns a ten-type dual-lane BILOU classifier. It does not use definition embeddings or reproduce the paper's zero-shot experiments. This folder reuses the project's word-level tagging, loss and decoding functions. Its small span_ner module holds only the label order.

## Setup

Use a separate Python 3.12.3 environment with a compatible PyTorch build that supports bfloat16 and scaled dot-product attention. The reference versions are listed in requirements.txt. Avoid optional audio and kernel extensions. Use normal Python mode with assertions enabled. Prepare the public base before switching to offline execution. Keep the working data directories outside any directory you intend to publish.

```sh
python -m pip install -r requirements.txt
python -m pip check
python -B -m unittest discover -v
python -B -m qwen_ner.data --train ../data/train.jsonl --validation ../data/validation.jsonl --out inputs
```

For a private run that also needs evaluation features, replace the last command with the following command. Supply the independently verified digest of the original file as EVAL_SHA. Use a new output directory for every preparation.

```sh
python -B -m qwen_ner.data --train ../data/train.jsonl --validation ../data/validation.jsonl --evaluation ../data/ie4ml-evaluation-input.jsonl --expected-sha "$EVAL_SHA" --out inputs
```

The preparation step validates the original train and validation digests. It projects validation and optional evaluation input to document IDs and word lists only. It checks for duplicate papers by ID and token sequence. It builds the same four groups as the other encoders by shuffling sorted training IDs with Python seed 45, distributing them round-robin and restoring input order within each group. Keep inputs/groups.json and inputs/inputs.json with the private experiment.

## Reproduce the fixed recipe

Run each command in a fresh process. Full training starts from the verified public base and saves only the task adapter, classifier and their matching training record. The reference experiment picked the third epoch by unpenalized validation overlap micro F1. The reproduction fixes that epoch in advance. It omits intermediate validation exports, which do not update the model. The four independent fits each start from the public base and train on 60 papers. Only the 20-paper complement is scored after epoch three. No held-out labels are used for selection.

```sh
python -B -m qwen_ner.portable full --base base --data inputs --train ../data/train.jsonl --out trained
python -B -m qwen_ner.portable validation --base base --data inputs --model trained --out evidence/validation
python -B -m qwen_ner.portable fold --base base --data inputs --fold 0 --out evidence/fold0
python -B -m qwen_ner.portable fold --base base --data inputs --fold 1 --out evidence/fold1
python -B -m qwen_ner.portable fold --base base --data inputs --fold 2 --out evidence/fold2
python -B -m qwen_ner.portable fold --base base --data inputs --fold 3 --out evidence/fold3
```

For authorized blind inference only, reuse the full training checkpoint and the two-field evaluation input. Do not edit predictions.

```sh
python -B -m qwen_ner.portable evaluation --base base --data inputs --model trained --out evidence/evaluation
```

Each group has a READY.sha256 receipt for eight files. Verify with sha256sum -c READY.sha256 inside the group. Compare the training and scoring ID lists and the token hashes in config.json with the equivalent encoder split. The model-specific configuration and prediction hashes change after retraining. A downstream implementation that pins the original artifacts must use the hashes of the newly trained counterparts together. Changing a file hash never substitutes for verifying split agreement.

## What the classifier learns

A word is encoded separately with one leading space except at sentence starts. Tokenizer normalization is checked inside each original word. The mapping records first and last subword indices and never uses UTF-8 offsets as word positions. Adjacent sentences in one document form a core of at most 255 subwords, with newline separators. Long sentences split at intact words. A double newline separates the two identical cores. The causal mask stays in force. Only the second copy provides supervised positions, with each original word owned exactly once. Right padding never precedes a scored position. The two endpoint representations are concatenated, normalized and passed through a 512-unit classifier with GELU, layer normalization and dropout.

Use seed 45, three epochs, rank 8 and alpha 16 for Q and V projections at every layer, a frozen BF16 encoder and FP32 trainable parameters. AdamW uses learning rates 0.00015 and 0.0008 for adapters and classifier, weight decay 0.01, gradient clipping at 1, 10 percent warmup and linear decay. Batches use a 4,096 padded-subword budget capped at 16 examples. The loss is cross entropy multiplied by one minus the probability of the true label, with background weight 0.25. The two independent lanes per type preserve same-type overlaps. A legal path is decoded within each original sentence after restoring the document scores.

## Output contract

- predictions.npz holds unquantized float32 logits [words,20,5], document lengths, labels and O B I L U states. predictions.jsonl contains the legal zero-penalty decode. Each sentence has an empty relation list.
- index.npz includes document offsets and sentence bounds. short.npz contains the zero-penalty coordinates, margin and support. fixed05.npz independently decodes a penalty of 0.5 per non-background word. Coordinates use zero-based document and sentence ordinals, inclusive document-level first and last word and a zero-based type.
- gap.npz holds the maximum non-background score minus the background score for each word, type and lane. roles.npz aligns two-lane support vectors with short.npz. The first lane has many more positive instances. Keep the lanes separate for diagnostics.
- The Evidence class accepts arbitrary same-sentence spans. inside averages the per-word gap. start and end use B and L, or U for a singleton. boundary averages those endpoint differences. path averages the forced BILOU logit minus O across the span. minimum gives its weakest position. score returns the larger lane's path average. These are raw support values, not calibrated probabilities.

```python
from pathlib import Path
from qwen_ner.evidence import Evidence
import numpy as np
root = Path("evidence/validation")
ev = Evidence(root)
with np.load(root/"short.npz", allow_pickle=False) as f:
    candidate = f["coords"][0]
    assert ev.score(*candidate) == ev.roles(*candidate)["path"].max()
```

The original private run verified a fresh reload against its validation outputs. The cleaned reproduction entry point has synthetic tests and a validation evidence check. It has not been retrained from scratch in a new environment. Exact numerical identity across devices, software builds and random kernels is not guaranteed.
