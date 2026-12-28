# IE4ML 2027 Task 1 | Named entity recognition

Choose a workflow for [IE4ML](https://nfdi4ds.github.io/nslp-sdp-2027/docs/ie4ml_shared_task.html). Each produces its own predictions and archive. Start in the working directory listed below and follow the directory changes in each guide, in a private working copy with LF line endings. Use a source archive or disable automatic CRLF conversion before checkout.

| Working directory | Model and decision rule | Start here |
| --- | --- | --- |
| `scibert/` | SciBERT encodes complete sentences. A classifier uses span boundaries and width. The reference run used seed 45, epoch 3 and sigmoid probability >= 0.60. | [Setup, training, selection and packaging](scibert/README.md) |
| `deberta/` | DeBERTa-v3-large uses neighboring sentences and a GlobalPointer head to score start/end pairs per type. The reference run used seed 45, epoch 6 and raw logit > 0. | [Setup, training and prediction](deberta/README.md) and [archive commands](deberta/submission/README.md) |
| `deberta/` | The word tagger uses a separate DeBERTa-v3-large model with two BILOU tag sequences per entity type. The reference used epoch 6 and a 0.5 penalty per non-background tag. | [Word tagging and packaging](deberta/token_ner/README.md) |
| Combined root | A span reranker fits logistic regression on four out-of-fold splits using both the GlobalPointer and SciBERT scores. It accepts candidates at probability >= 0.38. | [Fold training, scoring, fitting and packaging](cross/README.md) |

## Inputs and environment

Obtain **IE4ML Training Data** from the [competition](https://www.codabench.org/competitions/18734/) under its access terms. Use the unchanged `train.jsonl` and `validation.jsonl` files. Train only on the 80 training documents. The 10 validation documents support local selection. For final inference, authorized participants should obtain **NER - Evaluation** and preserve the original `ie4ml-evaluation-input.jsonl`. Skip this stage without access. Never use the online development or evaluation documents for training.

For encoder training and inference, use a separate Python 3.12.3 environment per encoder, a compatible PyTorch 2.11.0 build and one visible BF16-capable device with a CUDA-compatible interface. Install the system's own `requirements.txt` and run `python -m pip check`. Leave optional audio and kernel extensions such as `librosa` and `kernels` out. Run Python without optimization so validation assertions remain active. Use the pinned [SciBERT](https://huggingface.co/allenai/scibert_scivocab_uncased/tree/24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1) or [DeBERTa](https://huggingface.co/microsoft/deberta-v3-large/tree/64a8c8eab3e352a784c658aef62be1662607476f) files specified by the chosen guide. The optional DeBERTa downloader needs network access during setup only. The word tagger shares deberta/requirements.txt. The reranker also needs the separate CPU environment in its guide. Start each workflow in a fresh private copy so that work directories never overlap.

## Reproduction and output

1. Run the tests in the chosen guide. Train from the public encoder to obtain a task checkpoint. Original task weights are not distributed. For a new standalone GlobalPointer run use `experiment/trained.json` and its selected checkpoint for both validation and final inference. The word tagger and reranker have their own manifest paths and checkpoint instructions. Keep original-checkpoint commands separate from retraining.
2. Check validation predictions and the local score before proceeding. Each guide reports historical validation results from a split also used for model selection. The local overlap matcher may differ from official scoring. Training and inference may vary across devices and builds.
3. Project authorized evaluation input to document IDs and sentences only. Run automatic prediction without manual edits. Each UTF-8 JSON line contains `doc_id`, `sentences`, `predicted_ner` and `predicted_rel`. Entity offsets count original tokens across the document from zero, including both endpoints. Each sentence has an empty relation list.
4. Run the system's check, pack and verify commands. Each `predictions.zip` contains one root member named `predictions.jsonl`. Use a fresh private destination for each run. Keep data, models, outputs, reports and logs out of any public copy. These tools do not submit results.

## Optional DeBERTa overlap filter

After running the DeBERTa prediction command, you can apply [non-maximum suppression](deberta/filter_nms.py) to the original output and its matching score matrix. Run from `deberta/`.

```sh
python -B filter_nms.py --raw prediction/model.jsonl --logits prediction/logits.npz --out prediction/filtered.jsonl
```

The script first reproduces every raw prediction with logit > 0. Within each document, sentence and entity type, it visits spans in descending score order, breaking ties by start and then end. It discards a span if the intersection over union of its inclusive token positions with a retained span is at least 0.50. Different types may share the same span. Use the [filtered archive commands](deberta/submission/README.md#optional-filtered-output) to keep the two outputs separate.

[GSAP-ERE](https://doi.org/10.60914/c4c1d-s0587) by Otto et al. is available under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Competition materials have separate access terms. See the individual guides for citations, upstream model revisions and dependency details.
