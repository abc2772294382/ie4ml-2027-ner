# Check and package Task 1 predictions

Run from the **deberta** directory in a private working copy. Python 3.9+ with zlib suffices for these commands. The synthetic check uses fictional documents and builds its archive in memory.

```sh
python -B -E -S -m unittest -v submission.test_preflight
python -B -E -S -m submission pack --source synthetic --input submission/fixtures/synthetic.input.jsonl --pred submission/fixtures/synthetic.pred.jsonl
```

For an authorized evaluation run, set `SOURCE` to the original organizer file. The [model guide](../README.md) produces `prediction/model.jsonl`. The following shell commands require a new private output directory.

```sh
umask 077
mkdir ../deberta-archive
python -B -E -S -m submission check --source evaluation --input "$SOURCE" --pred prediction/model.jsonl
python -B -E -S -m submission pack --source evaluation --input "$SOURCE" --pred prediction/model.jsonl --archive ../deberta-archive/predictions.zip
python -B -E -S -m submission verify --source evaluation --input "$SOURCE" --pred prediction/model.jsonl --archive ../deberta-archive/predictions.zip
```

Stop on any error. The validator checks the source hash, document IDs, original sentences, entity offsets and empty per-sentence relations. Packing writes one canonical member, `predictions.jsonl`, without overwriting an archive. Verification rebuilds it locally and compares bytes. Use the same Python and zlib build for byte comparisons. The validation split supports only the check command.

## Optional filtered output

For the optional same-type overlap filter, keep the raw model output unchanged. Run these commands from the same directory. Skip the first line if you already generated the filtered file from this prediction.

```sh
python -B filter_nms.py --raw prediction/model.jsonl --logits prediction/logits.npz --out prediction/filtered.jsonl
umask 077
mkdir ../filtered-archive
python -B -E -S -m submission check --source evaluation --input "$SOURCE" --pred prediction/filtered.jsonl
python -B -E -S -m submission pack --source evaluation --input "$SOURCE" --pred prediction/filtered.jsonl --archive ../filtered-archive/predictions.zip
python -B -E -S -m submission verify --source evaluation --input "$SOURCE" --pred prediction/filtered.jsonl --archive ../filtered-archive/predictions.zip
```
