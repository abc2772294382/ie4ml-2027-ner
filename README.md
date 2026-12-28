# IE4ML 2027 Task 1 | Named entity recognition

Choose a workflow for [IE4ML](https://nfdi4ds.github.io/nslp-sdp-2027/docs/ie4ml_shared_task.html). Each produces its own predictions and archive. Start in the working directory listed below and follow the directory changes in each guide, in a private working copy. Preserve the original file bytes. Source files use LF. The pinned Qwen inventory (`qwen/qwen_ner/assets.json`) uses CRLF with no final newline. Use a source archive or disable automatic CRLF conversion before checkout.

| Working directory | Model and decision rule | Start here |
| --- | --- | --- |
| `scibert/` | SciBERT encodes complete sentences. A classifier uses span boundaries and width. The reference run used seed 45, epoch 3 and sigmoid probability >= 0.60. | [Setup, training, selection and packaging](scibert/README.md) |
| `deberta/` | DeBERTa-v3-large uses neighboring sentences and a GlobalPointer head to score start/end pairs per type. The reference run used seed 45, epoch 6 and raw logit > 0. | [Setup, training and prediction](deberta/README.md) and [archive commands](deberta/submission/README.md) |
| `deberta/` | The word tagger uses a separate DeBERTa-v3-large model with two BILOU tag sequences per entity type. The reference used epoch 6 and a 0.5 penalty per non-background tag. | [Word tagging and packaging](deberta/token_ner/README.md) |
| Combined root | A span reranker fits logistic regression on four out-of-fold splits using both the GlobalPointer and SciBERT scores. It accepts candidates at probability >= 0.38. | [Fold training, scoring, fitting and packaging](cross/README.md) |
| Combined root | The semantic reranker augments the cross model with word-level evidence from Qwen3-4B-Base. It uses the third Qwen epoch, 27 features and a fixed probability threshold of 0.38 inclusive. | [Complete workflow](semq/README.md) and [Qwen setup](qwen/README.md) |

## Inputs and environment

Obtain **IE4ML Training Data** from the [competition](https://www.codabench.org/competitions/18734/) under its access terms. Use the unchanged `train.jsonl` and `validation.jsonl` files. Train only on the 80 training documents. The 10 validation documents support local selection. For final inference, authorized participants should obtain **NER - Evaluation** and preserve the original `ie4ml-evaluation-input.jsonl`. Skip this stage without access. Never use the online development or evaluation documents for training.

For encoder training and inference, use a separate Python 3.12.3 environment per encoder, a compatible PyTorch 2.11.0 build and one visible BF16-capable device with a CUDA-compatible interface. Install the system's own `requirements.txt` and run `python -m pip check`. Leave optional audio and kernel extensions such as `librosa` and `kernels` out. Run Python without optimization so validation assertions remain active. Use the pinned [SciBERT](https://huggingface.co/allenai/scibert_scivocab_uncased/tree/24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1) or [DeBERTa](https://huggingface.co/microsoft/deberta-v3-large/tree/64a8c8eab3e352a784c658aef62be1662607476f) files specified by the chosen guide. The optional DeBERTa downloader needs network access during setup only. The word tagger shares deberta/requirements.txt. The reranker also needs the separate CPU environment in its guide. Start each workflow in a fresh private copy so that work directories never overlap.

## Running the semantic reranker

Start at the combined root in a fresh private copy. Follow the [semantic guide](semq/README.md) in order. The Qwen classifier supplies evidence to this workflow. Use the [pinned base](https://huggingface.co/Qwen/Qwen3-4B-Base/tree/906bfd4b4dc7f14ee4320094d8b41684abff8539) in `qwen/base/` and a separate environment with `qwen/requirements.txt`. Keep the two span encoders in their own environments and use `semq/requirements.txt` for CPU fitting. The encoder commands require a CUDA-compatible device with BF16 support. Qwen also uses scaled dot-product attention. CPU-only execution covers cached-score replay and tests.

Use `inputs/` at the combined root throughout this workflow. The [Qwen guide](qwen/README.md) also has a standalone example with different paths. Use the commands in the semantic guide for the combined run. Start a new Python process for each command to keep the identically named helper modules separate. Leave `CROSS_SYSTEMS`, `QWEN_BASE` and custom project paths in `PYTHONPATH` unset. Run the Qwen tests with its pinned tokenizer in place. For an authorized evaluation run, verify the unmodified organizer file and set `EVAL_SHA` to its SHA-256 before step 5. The reference input digest is `cd8b2040178877f1a9a7d31f83f52a50e36d6fc5072ad6135470a72b4ca1e74c`.

## Reproduction and output

1. Run the tests in the chosen guide. Train from the public encoder to obtain a task checkpoint. Original task weights are not distributed. For a new standalone GlobalPointer run use `experiment/trained.json` and its selected checkpoint for both validation and final inference. The word tagger and reranker have their own manifest paths and checkpoint instructions. Keep original-checkpoint commands separate from retraining.
2. Check validation predictions and the local score before proceeding. Each guide reports historical validation results from a split also used for model selection. The local overlap matcher may differ from official scoring. Training and inference may vary across devices and builds.
3. Project authorized evaluation input to document IDs and sentences only. Run automatic prediction without manual edits. Each UTF-8 JSON line contains `doc_id`, `sentences`, `predicted_ner` and `predicted_rel`. Entity offsets count original tokens across the document from zero, including both endpoints. Each sentence has an empty relation list.
4. Run the system's check, pack and verify commands. Each `predictions.zip` contains one root member named `predictions.jsonl`. Use a fresh private destination for each run. Keep data, models, outputs, reports and logs out of any public copy. These tools do not submit results.

## Optional DeBERTa overlap filter

After running the standalone DeBERTa GlobalPointer prediction command, you can apply [non-maximum suppression](deberta/filter_nms.py) to the original output and its matching score matrix. Run from `deberta/`.

```sh
python -B filter_nms.py --raw prediction/model.jsonl --logits prediction/logits.npz --out prediction/filtered.jsonl
```

The script first reproduces every raw prediction with logit > 0. Within each document, sentence and entity type, it visits spans in descending score order, breaking ties by start and then end. It discards a span if the intersection over union of its inclusive token positions with a retained span is at least 0.50. Different types may share the same span. Use the [filtered archive commands](deberta/submission/README.md#optional-filtered-output) to keep the two outputs separate.

[GSAP-ERE](https://doi.org/10.60914/c4c1d-s0587) by Otto et al. is available under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Competition materials have separate access terms. See the individual guides for citations, upstream model revisions and dependency details.
