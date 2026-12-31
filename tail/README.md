# Supplement with two-direction agreement

Run the [calibrated count workflow](../quota/README.md) through the generation of its model JSONL. Keep the first-word checkpoint, its predictions and its input records. Every calibrated prediction is retained. This extension adds a mention only when two independently trained decoders predict exactly the same paper, sentence, inclusive document-level word bounds and label. It must also have no word in common with any calibrated mention of that type in that sentence. We check coverage against the fixed baseline, so two additions can be nested. No text rules, class-specific thresholds or score feedback are used.

## What changes

The second model uses the final word of a mention as the anchor. It emits the type and points back to the first word. Encoder pieces and their attention order stay unchanged. Only the embeddings collected for the pointer are read backwards within each sentence fragment of a pack. For a three-word fragment, local indices 0, 1, 2 map to words 2, 1, 0. A prediction from local 0 to local 1 therefore covers original words 1 and 2. Coordinates are restored before matching.

Rebuild supervision from the original training annotations. If a span crosses a pack boundary, skip the terminal decision and all positive actions sharing its last word. Count ignored word positions separately from omitted mentions. This avoids teaching a premature stop when a span cannot be represented. Class order, the prefix, batch construction, three epochs, final update, seeds, optimizer and adapter settings are shared with the [first-word model](../pointer/README.md). Each model starts from the same frozen [Qwen3-4B-Base revision](https://huggingface.co/Qwen/Qwen3-4B-Base/tree/906bfd4b4dc7f14ee4320094d8b41684abff8539). Do not initialize the second model with the fitted first model.

## Reproduce

Use the pointer environment from the repository root with one visible device for fitting. Use the same training file and the exact blind projection supplied to the first model. Blind papers contain only `doc_id` and `sentences`. Keep training, development and evaluation papers separate. Create fresh destinations and leave private inputs, weights and all outputs outside the public source tree.

~~~sh
python -B tail/test_tail.py -v
python -B tail/ending.py --base qwen/base --train inputs/train.jsonl --blind work/evaluation.blind.jsonl --out work/tail_inputs
python -B tail/fit.py --base qwen/base --data work/tail_inputs --out work/tail_model
mkdir -p work/combined
python -B tail/merge.py --blind work/evaluation.blind.jsonl --baseline work/quota_blind/model.jsonl --first work/pointer_model --last work/tail_model --out work/combined/model.jsonl
cd deberta
python -B -E -S -m submission check --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/combined/model.jsonl
python -B -E -S -m submission pack --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/combined/model.jsonl --archive ../work/combined/predictions.zip
python -B -E -S -m submission verify --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/combined/model.jsonl --archive ../work/combined/predictions.zip
~~~

To decode again from an existing last-word checkpoint, use a fresh output directory and pass `--resume work/tail_model` to `tail/fit.py`. For a different blind split, prepare its inputs with the same training bytes, recompute both decoders and generate the calibrated baseline for that split. Keep model receipts beside the arrays. Merge verifies both prediction files, common training and blind file digests, document and sentence alignment, uniqueness, label IDs and span bounds. Check and pack the merged predictions only once. No command uploads results.
