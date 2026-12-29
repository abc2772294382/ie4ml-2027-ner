# Qwen3-8B-Base word tagging

Place scale8/ next to the public qwen/ directory from the same release. Run the following commands inside scale8/ in a private workspace. This extension reuses the shared tagging, training, data preparation and evidence code. Its entry point binds the pinned base inventory and the wider classifier for the duration of one process. No shared file is edited. It requires the sibling source tree and only the 8B weights. It does not include task data, learned parameters or predictions.

## Sources and requirements

- Read [the shared instructions](../qwen/README.md) for task access, attribution and data terms. Obtain the original train and validation JSONL files through the authorized task source. Use unannotated evaluation inputs only with authorization. Keep inputs and outputs private.
- Download the ten files listed in [assets.json](assets.json) from [Qwen3-8B-Base at the pinned revision](https://huggingface.co/Qwen/Qwen3-8B-Base/tree/49e3418fbbbca6ecbdf9608b4d22e5a407081db4) into base/. The model card specifies Apache-2.0. The shared runner verifies all file hashes before model loading. It uses built-in Qwen3Model, local safetensors and the published tokenizer. The unused generation head is ignored. The tokenizer is identical to the one required by the sibling code.
- Use Python 3.12.3 and a compatible PyTorch build with BF16 and scaled dot-product attention. Dependencies are inherited from the shared requirements. The repeated core was motivated by [Just Pass Twice](https://aclanthology.org/2026.acl-long.526/). This supervised implementation uses a learned classifier and low-rank adapters. It does not reproduce the paper's zero-shot setup.

## Prepare

Use a separate environment and keep assertions enabled. These are POSIX shell commands. For other shells set PYTHONPATH to the sibling qwen directory before running Python.

```sh
export PYTHONPATH=../qwen
python -m pip install -r requirements.txt
python -m pip check
python -B -m unittest -v test_scale8
python -B -m qwen_ner.data --train ../data/train.jsonl --validation ../data/validation.jsonl --out inputs
```

If authorized to generate blind features, replace the data preparation command with the one below. Use a fresh output directory and supply the independently verified input digest in EVAL_SHA.

```sh
python -B -m qwen_ner.data --train ../data/train.jsonl --validation ../data/validation.jsonl --evaluation ../data/ie4ml-evaluation-input.jsonl --expected-sha "$EVAL_SHA" --out inputs
```

## Train and export

Start each command in a separate process. The four fold commands use the same sorted, seed-45 shuffled training ID partition as the sibling pipeline. Each starts from the public base with a new head and adapters, supervises its own 60 papers, and scores only its unannotated 20-paper complement at the end of epoch three. The full model uses all 80 training papers. Its original validation selection chose epoch three. The shared reproduction fixes that epoch and omits intermediate validation exports. Validation and authorized evaluation use the full checkpoint only.

```sh
python -B run_scale8.py full --base base --data inputs --train ../data/train.jsonl --out trained
python -B run_scale8.py validation --base base --data inputs --model trained --out evidence/validation
python -B run_scale8.py fold --fold 0 --base base --data inputs --out evidence/fold0
python -B run_scale8.py fold --fold 1 --base base --data inputs --out evidence/fold1
python -B run_scale8.py fold --fold 2 --base base --data inputs --out evidence/fold2
python -B run_scale8.py fold --fold 3 --base base --data inputs --out evidence/fold3
```

Only for an authorized blind run with previously prepared evaluation input, run this command once.

```sh
python -B run_scale8.py evaluation --base base --data inputs --model trained --out evidence/evaluation
```

## Contract and limitations

The model uses the original adjacent-sentence core of up to 255 subwords twice with a double newline separator, no extra prefix and the original causal mask. Each word contributes once via its second-copy first and last subword representations. A 36-layer frozen encoder with width 4096 feeds a classifier with input width 8192. Query and value projections alone receive rank-8 LoRA updates with alpha 16. Use seed 45, three epochs, a 4096 padded-token budget, AdamW at 0.00015 for adapters and 0.0008 for the classifier, 10 percent warmup and linear decay. The two typed BILOU lanes, legality constraints and loss are inherited unchanged.

The shared [output contract](../qwen/README.md#output-contract) applies. Each directory contains config.json, index.npz, short.npz, fixed05.npz, predictions.npz, predictions.jsonl, gap.npz and roles.npz plus READY.sha256. Verify the receipt inside the group with `sha256sum -c READY.sha256`. The two legal decodes use zero and 0.5 non-background penalties. For downstream use, import qwen_ner.evidence.Evidence from the sibling tree and pass the intended 8B evidence directory. Check model, revision, split IDs and word hashes before use. Keep the new hashes together after retraining.

The original private model was independently reloaded and reproduced its full validation outputs. This portable extension has synthetic and interface checks. It has not been retrained from scratch in a fresh environment. Exact numerical identity across libraries and hardware is not guaranteed.
