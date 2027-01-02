# IE4ML 2027 Task 1 | Named entity recognition

Choose a workflow for [IE4ML](https://nfdi4ds.github.io/nslp-sdp-2027/docs/ie4ml_shared_task.html). Each produces its own predictions and archive. Start in the working directory listed below and follow the directory changes in each guide, in a private working copy. Preserve the original file bytes. Source files use LF. The pinned Qwen inventories (`qwen/qwen_ner/assets.json` and `scale8/assets.json`) use CRLF with no final newline. Use a source archive or disable automatic CRLF conversion before checkout.

| Working directory | Model and decision rule | Start here |
| --- | --- | --- |
| `scibert/` | SciBERT encodes complete sentences. A classifier uses span boundaries and width. The reference run used seed 45, epoch 3 and sigmoid probability >= 0.60. | [Setup, training, selection and packaging](scibert/README.md) |
| `deberta/` | DeBERTa-v3-large uses neighboring sentences and a GlobalPointer head to score start/end pairs per type. The reference run used seed 45, epoch 6 and raw logit > 0. | [Setup, training and prediction](deberta/README.md) and [archive commands](deberta/submission/README.md) |
| `deberta/` | The word tagger uses a separate DeBERTa-v3-large model with two BILOU tag sequences per entity type. The reference used epoch 6 and a 0.5 penalty per non-background tag. | [Word tagging and packaging](deberta/token_ner/README.md) |
| Combined root | A span reranker fits logistic regression on four out-of-fold splits using both the GlobalPointer and SciBERT scores. It accepts candidates at probability >= 0.38. | [Fold training, scoring, fitting and packaging](cross/README.md) |
| Combined root | The semantic reranker augments the cross model with word-level evidence from Qwen3-4B-Base. It uses the third Qwen epoch, 27 features and a fixed probability threshold of 0.38 inclusive. | [Complete workflow](semq/README.md) and [Qwen setup](qwen/README.md) |
| Combined root | The exploratory mix averages two sets of word logits, then averages the logistic and tree probabilities at the same inclusive 0.38 threshold. | [Paired workflow](mix/README.md) |
| Combined root | The seven-projection mix replaces the 8B adapters and repeats the paired training comparison. | [Guarded workflow](mix_adapt/README.md) |
| Combined root | The ordered overlap reranker preserves each paper's seven-projection output count and changes the within-paper ranking. | [Training, blind inference and packaging](rerank/README.md) |
| Combined root | The neural overlap vote adds a third probability estimate while preserving each paper's output count. | [Training, tests and prediction](neighbor/README.md) |
| Combined root | A first-word pointer model gives a single bonus to same-type overlapping proposals at a fixed output count. | [Training, tests and prediction](pointer/README.md) |
| Combined root | Calibrate the number of predictions per paper while preserving the pointer ranking. | [Count calibration and inference](quota/README.md) |
| Combined root | Keep calibrated predictions and add uncovered spans when the first-word and last-word models agree. | [Two-direction agreement](tail/README.md) |
| Combined root | Calibrate isolated additions and removals near the selection threshold. Require agreement across four training subsets. | [Local calibration](local/README.md) |
| Combined root | Exchange isolated mentions in separate sentences while preserving each paper's counts for every type. | [Paired selection](paired/README.md) |
| Combined root | Adjust only isolated mentions near the original cutoff using the change in each paper's initial count. | [Document calibration](counts/README.md) |
| Combined root | Compare overlapping mentions using other occurrences in the same paper and the gains from four possible decisions. | [Joint decisions](context_pairs/README.md) |

## Inputs and environment

Obtain **IE4ML Training Data** from the [competition](https://www.codabench.org/competitions/18734/) under its access terms. Use the unchanged `train.jsonl` and `validation.jsonl` files. Train only on the 80 training documents. The 10 validation documents support local selection. For final inference, authorized participants should obtain **NER - Evaluation** and preserve the original `ie4ml-evaluation-input.jsonl`. Skip this stage without access. Never use the online development or evaluation documents for training.

For encoder training and inference, use a separate Python 3.12.3 environment per encoder, a compatible PyTorch 2.11.0 build and one visible BF16-capable device with a CUDA-compatible interface. Install the system's own `requirements.txt` and run `python -m pip check`. Leave optional audio and kernel extensions such as `librosa` and `kernels` out. Run Python without optimization so validation assertions remain active. Use the pinned [SciBERT](https://huggingface.co/allenai/scibert_scivocab_uncased/tree/24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1) or [DeBERTa](https://huggingface.co/microsoft/deberta-v3-large/tree/64a8c8eab3e352a784c658aef62be1662607476f) files specified by the chosen guide. The optional DeBERTa downloader needs network access during setup only. The word tagger shares deberta/requirements.txt. The reranker also needs the separate CPU environment in its guide. Start each workflow in a fresh private copy so that work directories never overlap.

## Running the semantic reranker

Start at the combined root in a fresh private copy. Follow the [semantic guide](semq/README.md) in order. The Qwen classifier supplies evidence to this workflow. Use the [pinned base](https://huggingface.co/Qwen/Qwen3-4B-Base/tree/906bfd4b4dc7f14ee4320094d8b41684abff8539) in `qwen/base/` and a separate environment with `qwen/requirements.txt`. Keep the two span encoders in their own environments and use `semq/requirements.txt` for CPU fitting. The encoder commands require a CUDA-compatible device with BF16 support. Qwen also uses scaled dot-product attention. CPU-only execution covers cached-score replay and tests.

Use `inputs/` at the combined root throughout this workflow. The [Qwen guide](qwen/README.md) also has a standalone example with different paths. Use the commands in the semantic guide for the combined run. Start a new Python process for each command to keep the identically named helper modules separate. Leave `CROSS_SYSTEMS`, `QWEN_BASE` and custom project paths in `PYTHONPATH` unset. Run the Qwen tests with its pinned tokenizer in place. For an authorized evaluation run, verify the unmodified organizer file and set `EVAL_SHA` to its SHA-256 before step 5. The reference input digest is `cd8b2040178877f1a9a7d31f83f52a50e36d6fc5072ad6135470a72b4ca1e74c`.

## Running the exploratory mix

Follow the [mix guide](mix/README.md) from the root of a fresh private copy. Keep the organizer files in `inputs/`. Follow the cross guide once through validation, then steps 2 and 3 of the semantic guide to build the comparison baseline. The original 4B word scores are used only for that comparison. The paired model uses the same span exports and two separate third-epoch fits, [4B with opening context](intro/README.md) and [8B with the original input](scale8/README.md). Both use query and value adapters. Their guides link to the pinned public bases and terms.

Use the model setup from the Qwen guide with the 4B files in `qwen/base/` and the 8B files in `scale8/base/`. For this combined run, use the paths and commands in the mix guide throughout. The standalone guides use different working paths. Set `PYTHONPATH` to the absolute path of the shared `qwen/` directory only for the paired word commands. Unset it before running the CPU commands. Use the separate CPU environment with `mix/requirements.txt`. For authorized blind inference, set `EVAL_SHA` as above and `PROJECTION_SHA` to the verified SHA-256 of `work/evaluation.blind.jsonl` from the cross guide. The reference projection digest is `f4b2bc3d637f0fbfbe06a8764df08da48feaccff80a9d3f324ba7d15c2794c13`.

The training comparison missed the prespecified 0.003 minimum improvement in partial micro F1. Keep the negative audit result and retain the preceding semantic model as the reference. The separate prediction commands reproduce the fixed exploratory choice. They do not change the audit or perform selection. The final local archive is `work/mix_blind/predictions.zip`.

## Running the seven-projection mix

Start at the common root. Follow **Running the exploratory mix** above through its CPU training and audit once. Keep both reference fits and the original negative audit. Reuse the same word inputs, the 4B opening-context scores, the two span encoders and the pinned 8B base. The new right branch adds key, attention output and three feed-forward projections to query and value. See the [classifier guide](adapt/README.md) for its initialization and base terms. For this combined run use the paths below in place of its standalone paths.

In the 8B environment with `scale8/requirements.txt`, use fresh processes for four independent folds and the full fit. Store the new scores separately from `work/scale8`.

~~~sh
set -e
export PYTHONPATH="$PWD/qwen" QWEN_BASE="$PWD/scale8/base"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B -m unittest -v adapt.test_adapt qwen_ner.test_packing
for i in 0 1 2 3
do
  python -B -m adapt.run fold --base scale8/base --data work/lang --train inputs/train.jsonl --fold "$i" --out "work/adapt/fold$i"
  python -B -m adapt.check --source "work/lang/held$i.jsonl" --out "work/adapt/fold$i" --receipt "work/seven_check$i.json"
done
python -B -m adapt.run full --base scale8/base --data work/lang --train inputs/train.jsonl --out work/adapt_full
unset PYTHONPATH QWEN_BASE
~~~

Switch to the CPU environment. Run **CPU reproduction and training decision** in the [guarded workflow](mix_adapt/README.md) in order, including both bindings. The shared training command accepts either family in the `--scale8` slot. Use `work/adapt` for the new fit. Keep both bindings and all fitted files unchanged. Check both training comparisons before validation. Prediction checks the binding but does not enforce the decision.

~~~sh
python -B -c 'import json, sys; sys.exit(0 if json.load(open("work/seven_decision.json"))["passed"] is True else 1)'
~~~

After a pass, return to the 8B environment for validation.

~~~sh
export PYTHONPATH="$PWD/qwen" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B -m adapt.run validation --base scale8/base --data work/lang --model work/adapt_full --out work/adapt/validation
python -B -m adapt.check --source work/lang/validation.jsonl --out work/adapt/validation --receipt work/seven_validation_check.json
unset PYTHONPATH
~~~

In the CPU environment run the validation command under **Unlabeled prediction** in the guarded workflow. Preserve its output, then score it separately.

~~~sh
cd deberta
python -B -E -S -m submission check --source validation --input ../work/validation.blind.jsonl --pred ../work/seven_val.jsonl
python -B -m evaluation score --train ../inputs/train.jsonl --gold ../inputs/validation.jsonl --pred ../work/seven_val.jsonl --strict --out ../work/seven_report.json
cd ..
~~~

For authorized blind inference, use the cross and exploratory mix guides through the dense exports, `work/lang_blind` and `work/intro/evaluation`. Reuse verified outputs if already present. The old 8B evaluation is unnecessary. With the same verified `EVAL_SHA` and `PROJECTION_SHA`, run the full three-epoch adapter in the 8B environment.

~~~sh
export PYTHONPATH="$PWD/qwen" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B -m adapt.run evaluation --base scale8/base --data work/lang_blind --model work/adapt_full --out work/adapt/evaluation --expected-sha "$EVAL_SHA" --expected-projection "$PROJECTION_SHA"
python -B -m adapt.check --source work/lang_blind/evaluation.jsonl --out work/adapt/evaluation --receipt work/seven_evaluation_check.json
unset PYTHONPATH
~~~

Return to the CPU environment and run the final block of the guarded workflow from the common root. It creates and verifies `work/seven_blind/predictions.zip`. Use the guarded prediction command for this branch throughout.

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
