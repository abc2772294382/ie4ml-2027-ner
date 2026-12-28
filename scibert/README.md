# IE4ML 2027 Task 1 | SciBERT span classifier

This is the three-epoch named entity recognition system. Run the commands
from this directory. All inputs, intermediate files, checkpoints and outputs
stay private. There is no upload step.

## Quick check

Python 3.9+ with zlib is sufficient for the synthetic tests, selection and
packaging. Keep the fixture bytes unchanged, including LF line endings.

```sh
python -B -E -S -m unittest -v submission.test_preflight test_recipe
python -B -E -S -m submission pack --source synthetic --input submission/fixtures/synthetic.input.jsonl --pred submission/fixtures/synthetic.pred.jsonl
```

Expect 2 fictional documents, 3 sentences and 4 entities. The synthetic
archive is verified in memory. Both write and submission flags stay false.

## Private inputs and installation

1. Obtain **IE4ML Training Data** under the [competition terms](https://www.codabench.org/competitions/18734/).
   Use the unchanged, decoded `train.jsonl` (80 papers) and `validation.jsonl`
   (10 papers). The original run decoded GSAP-ERE train and dev with the
   authors' vocabulary. The competition files match those bytes. No test
   or leaderboard data enter training or selection.
2. For the final stage only, sign in individually and obtain the authorized
   Task 1 Evaluation input. Use the original `ie4ml-evaluation-input.jsonl`
   from that archive. Skip the final stage if access is unavailable.
   File digests in `recipe.py` and `submission/preflight.py` identify the
   precise versions used. These checks were recorded locally.
3. Place those JSONL files in a private sibling directory `../inputs`.
   Obtain only `config.json`, `vocab.txt` and `pytorch_model.bin` from the
   [pinned SciBERT revision](https://huggingface.co/allenai/scibert_scivocab_uncased/tree/24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1)
   and put ordinary copies in `../scibert-base`. Model commands verify all three
   SHA-256 digests before loading local files. No automatic downloads.
4. For model commands use a clean Python 3.12.3 environment with a compatible
   PyTorch 2.11.0 build and one BF16-capable device. The example uses a
   CUDA-compatible backend. Set `--device` for your runtime. Allow several GB
   of disk space for three checkpoints and the base model.

```sh
python -m pip install -r requirements.txt
python -m pip check
mkdir ../work
```

The pins cover model dependencies observed in the run. The original
environment overlaid Transformers, Tokenizers and Hugging Face Hub and
disabled optional kernels and audio support. Use a clean environment without
those optional packages. Device libraries, drivers and remaining transitive
dependencies are platform-specific. Exact numerical agreement across builds
is unverified. Each output file or model output directory must be new.

## Train and reproduce selection

```sh
python -B workflow.py prepare --train ../inputs/train.jsonl --validation ../inputs/validation.jsonl --out ../work/validation.blind.jsonl
python -B workflow.py train --base ../scibert-base --device cuda:0 --train ../inputs/train.jsonl --blind ../work/validation.blind.jsonl --out ../work/train
python -B workflow.py select --validation ../inputs/validation.jsonl --run ../work/train
python -B workflow.py grid --base ../scibert-base --device cuda:0 --checkpoint ../work/train/epoch3.safetensors --blind ../work/validation.blind.jsonl --out ../work/grid
python -B workflow.py calibrate --validation ../inputs/validation.jsonl --run ../work/train --grid ../work/grid
python -B -E -S -m submission check --source validation --input ../work/validation.blind.jsonl --pred ../work/grid/t60.jsonl
```

Run one step at a time. Stop on error or a different selection. Only
`prepare`, `select` and `calibrate` read validation labels. The model sees
only document IDs and original sentences for validation and evaluation.
The training set alone supplies supervised targets. The grid recomputes
scores once. Calibration requires a byte-identical replay at 0.50. If you
already hold the original private checkpoint, add `--reference` to `grid`
and `predict` to enforce its file hash. Retrained checkpoints may differ
even at the same seed. Compare validation predictions before drawing
conclusions about numerical reproducibility.

## Generate and verify predictions

```sh
python -B workflow.py project --input ../inputs/ie4ml-evaluation-input.jsonl --out ../work/evaluation.blind.jsonl
python -B workflow.py predict --base ../scibert-base --device cuda:0 --checkpoint ../work/train/epoch3.safetensors --blind ../work/evaluation.blind.jsonl --out ../work/result
python -B -E -S -m submission check --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/result/predictions.jsonl
python -B -E -S -m submission pack --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/result/predictions.jsonl --archive ../work/result/predictions.zip
python -B -E -S -m submission verify --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/result/predictions.jsonl --archive ../work/result/predictions.zip
```

The ZIP has one root member, `predictions.jsonl`. Each UTF-8 line preserves
`doc_id` and `sentences` and adds sentence-level `predicted_ner` and
`predicted_rel` lists. Relations are empty per sentence. Each entity is
`[begin, end, label]` with zero-based, inclusive **document token** indices.
Packing sorts triples and serializes compact JSON in source order. Compare
the uncompressed member hash across systems. Exact ZIP checks require the
same Python and zlib build. Never redistribute inputs, projections or outputs.

## Method and historical validation checks

- Seed 45 for Python, NumPy and PyTorch. Lowercased fast WordPiece tokenization
  uses original word alignment. Replace a word dropped by tokenization with
  a period for encoding only. Pack complete sentences within one document,
  normally up to 192 pieces including special tokens. Longer sentences form
  separate packs, up to 510 content pieces. Shuffle packs each epoch and
  batch short and long packs separately, 16 at a time.
- Enumerate every span of 1 to 12 original tokens within each sentence.
  Project 768-dimensional SciBERT states to two 192-dimensional halves.
  Concatenate first and last subword features with a 32-dimensional width
  embedding. A 192-unit hidden layer feeds 10 independent logits. Preserve
  overlapping spans and multiple labels per span. Training had 49,288 distinct
  positive targets after excluding 101 over-width mentions and one duplicate.
- Use BF16 autocast, eager attention, FP32 logits and sigmoid. The summed
  binary cross entropy is weighted by squared probability error and by
  0.75 for positives or 0.25 for negatives. Divide the sum by the batch's
  positive count clamped to a minimum of one. AdamW uses encoder/head peak
  rates 3e-5 and 5e-4, decay
  0.01, epsilon 1e-8, gradient norm limit 1, 66 linear warmup steps and
  linear decay over 663 total steps. Dropout, bias and layers are in `model.py`.
- At 0.50 choose the highest validation partial micro F1, earliest epoch
  on ties. The three historical values were 0.659564, 0.712410 and 0.716384.
  The local scorer reserves exact typed matches, then greedily pairs sorted
  overlapping spans of the same type one-to-one and pools document counts.
- Test global cutoffs 0.45 through 0.65 in steps of 0.05. Pick on nine papers,
  score the held-out paper and repeat. Break ties by distance to 0.50 then
  lower cutoff. Adopt the full-set winner only if pooled held-out gain is
  at least 0.005, at least seven papers improve and gain after removing the
  longest paper is at least 0.002. Otherwise keep 0.50.
- Historical held-out threshold selection reached 0.730608 with eight wins.
  Epoch 3 and probability **>= 0.60** yielded 6,194 entities and 0.736116
  on the same validation set used for selection. These local estimates can
  be optimistic. The organizer's matching implementation may differ.
  No official score is reported here.

## Attribution and reuse

Training data come from Otto et al., [GSAP-ERE](https://ojs.aaai.org/index.php/AAAI/article/view/40537)
([dataset DOI](https://doi.org/10.60914/c4c1d-s0587),
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)).
Observe the separate competition access terms. The pretrained encoder and
tokenizer are SciBERT (Beltagy, Lo and Cohan, 2019) from AllenAI at the
revision above. Check upstream terms before use. No upstream weights,
rules, datasets or third-party source are bundled. This system trains its
own span head and fine-tunes the encoder. No additional license is granted
here for the authors' code.
