# IE4ML 2027 Task 1 | DeBERTa-v3-large + GlobalPointer

This is the single-model reproduction path. It contains no competition text, model weights, account details or submission client. The model supports multiple labels at the same inclusive word interval, nested entities and other overlaps. Its encoder consumes adjacent sentences within a paper. Each valid within-sentence start and end is scored once. Context, other windows and padding are excluded from supervision.

## Resources and conditions

Use the official IE4ML Task 1 pre-tokenized train and validation JSONL files (80 and 10 documents). Obtain competition evaluation inputs through the organizers. The underlying [GSAP-ERE dataset](https://doi.org/10.60914/c4c1d-s0587) is distributed under CC BY-NC 4.0. Cite Otto et al., [GSAP-ERE](https://ojs.aaai.org/index.php/AAAI/article/view/40537). The system uses the [Microsoft DeBERTa-v3-large release](https://huggingface.co/microsoft/deberta-v3-large/tree/64a8c8eab3e352a784c658aef62be1662607476f) marked MIT, the [Global Pointer](https://arxiv.org/abs/2208.03054) approach and [cross-sentence context](https://aclanthology.org/2020.coling-main.78/). Retain applicable upstream terms and attribution. No text or labels from the competition evaluation set are used for training or model selection.

Use Python 3.12.3 and a compatible PyTorch 2.11.0 build on a single visible BF16 accelerator. Install requirements.txt in an isolated environment. The reference device required its vendor-specific PyTorch build. No optional audio or fused-kernel extensions were used. A working SentencePiece build for the interpreter is required. The reference run used version 0.1.99. Install from source if the matching wheel is unavailable. Exact binary agreement across runtimes and newly trained runs is not guaranteed. Source checksums in frozen.json require LF line endings.

Place README.md, config.json, tokenizer_config.json, spm.model and pytorch_model.bin from the pinned Microsoft revision under a local base directory. An optional public-file downloader is provided. Run it only during initial resource setup. It downloads the five files to runs/span_ner/deberta/base and checks the revision, Git blobs and large-file hashes. The rest of the workflow is offline.

~~~bash
python -B -m span_ner.deberta.fetch
export BASE=runs/span_ner/deberta/base
python -B -m span_ner.deberta.portable check --manifest frozen.json --base "$BASE"
python -B -m unittest -v span_ner.test_packing evaluation.test_evaluation submission.test_preflight
~~~

## Training from the public base

Set TRAIN and VALID to the unmodified, word-tokenized split paths. Their reference SHA-256 hashes are 4994234825c15576faccb376342aefb31b258d9dbb5805c64429a8517768d96a and 7b59a6565dc0cc5f90567d391740c9decbeccdde5c68cbeb09ae7d9627233a9e. Use a fresh output folder. The model receives only IDs and sentences for validation. The controller holds the labels and evaluates each epoch using the offline proxy. Only training labels are used for gradients.

~~~bash
python -B -m span_ner.deberta.portable train --manifest frozen.json --base "$BASE" --train "$TRAIN" --validation "$VALID" --out experiment
~~~

The training seed is 45. AdamW uses peak rates 8e-6 and 5e-4 for encoder and head, 0.01 weight decay and a gradient norm cap of 1. Schedule six epochs, 10% linear warmup and linear decay. Pack up to 12 sequences per batch, reducing the count for long buckets. Target words are grouped by sentences up to a nominal 206 subwords, with neighboring context up to 254, 382 or 510 subwords. The maximum width is 64 original words, covering all training labels. Empty tokenizer output gets one UNK placeholder. Class-specific 64-dimensional start and end vectors use rotary word positions. The training objective sums log(1 + sum exp(-positive logits)) and log(1 + sum exp(negative logits)) per pack and class.

Select the highest pooled validation partial micro F1 at raw logit > 0, taking the earlier epoch on ties. Stop after two consecutive non-improvements. The recorded curve was 0.663442, 0.720953, 0.746732, 0.738485, 0.757274, 0.760444. Epoch 6 won. A diagnostic global threshold grid {-2,-1,0,1,2} selected 0 on the full validation split and on all ten leave-one-paper-out folds. The selection still uses validation labels for the epoch. The frozen rule is logit > 0 for every type. No per-document rules or score averaging are used. Offline matching locks exact matches before assigning remaining same-type overlaps one-to-one in sorted order.

## Offline replay and validation

Use frozen.json and the authorized original checkpoint for byte-level replay. Its SHA-256 is 9af2993087bd5fc5d4b62398b0429f8c91af2509cbe565d0edd3ca2009b6b751. For an independent retraining, set MANIFEST to experiment/trained.json and CHECKPOINT to the selected weights under experiment/fit instead. The resulting hashes may differ. The original manifest is preserved.

~~~bash
export MANIFEST=frozen.json
python -B -m span_ner.deberta.portable check --manifest "$MANIFEST" --base "$BASE" --checkpoint "$CHECKPOINT"
python -B -m span_ner.deberta.portable predict --manifest "$MANIFEST" --base "$BASE" --checkpoint "$CHECKPOINT" --input experiment/blind.jsonl --input-sha256 0e19cb3b07b7a12085ff4072b4e2cc1db60eb3bab42ede86c19a24e81e3eb5fc --out replay
python -B -m evaluation score --gold "$VALID" --train "$TRAIN" --pred replay/model.jsonl --strict --out validation-report.json
~~~

For an exact replay without training, prepare the blind validation input by keeping doc_id and sentences in that order from each validation row, using json.dumps with ensure_ascii=False, default separators and one LF per row. The original validation prediction hash is e9f791d0a7fdb8c836810165b9ceb135e06c9789ae0460bc85e5836a43ac1c41. The reference partial P/R/F1 are 0.806306/0.719518/0.760444. Exact P/R/F1 are 0.765432/0.683043/0.721894.

## Authorized evaluation inference

Set SOURCE to the organizer's unmodified evaluation file. Run the following once in a fresh directory. The projection rejects nonempty labels. The blind input is limited to the original document IDs and token lists. The inference process performs one forward pass per pack. It emits model.jsonl, logits.npz and candidates.jsonl.gz. Keep the score files private. Scores are uncalibrated logits with a separate candidate export cutoff of -6. The NPZ holds loc columns [document index in input order, sentence index, inclusive global start, inclusive global end], logits and labels.

~~~bash
python -B -m span_ner.deberta.export --source "$SOURCE" --target evaluation-blind.jsonl --sha256 cd8b2040178877f1a9a7d31f83f52a50e36d6fc5072ad6135470a72b4ca1e74c
python -B -m span_ner.deberta.portable predict --manifest "$MANIFEST" --base "$BASE" --checkpoint "$CHECKPOINT" --input evaluation-blind.jsonl --input-sha256 f4b2bc3d637f0fbfbe06a8764df08da48feaccff80a9d3f324ba7d15c2794c13 --out prediction
python -B -m submission check --source evaluation --input "$SOURCE" --pred prediction/model.jsonl
~~~

The reference output for 20 documents and 3,966 sentences contains 10,292 typed mentions and one empty relation list per sentence. Its SHA-256 is 7869a8861bcfa058f1382f440da2d465f2d3b768b2b59be7af5384e52a3fd47d. To reconstruct the archive locally use the separate submission README. The validator never contacts a platform. Do not copy any authorized input, predictions, scores, logs or checkpoints into a source distribution.
