# IE4ML Task 1 | Reproducing the cross-encoder span reranker

Place this directory next to **scibert/** and **deberta/** in a private working copy of the two source trees. Preserve LF line endings. This extension reuses both implementations and the DeBERTa evaluation and submission tools. It provides a new raw-score exporter for SciBERT because the standalone prediction command saves only thresholded entities. No data, learned parameters, model files, predictions or logs are distributed here.

## What is fitted

Sort the 80 training paper IDs, shuffle with a separate Python Random(45), distribute round-robin into four groups and restore source order within each group. For each held-out group, independently initialize both models from their original pretrained bases. Train SciBERT for three epochs and DeBERTa for six on exactly the other 60 papers. Score the 20 unseen papers only after the final epoch. Keep their order identical for both encoders. The four smaller models per architecture supply out-of-fold (OOF) scores. Do not use a full-data checkpoint to generate these scores.

For every GP logit at least −4, derive 20 features from the GP score, span width, type, competing types, same-type overlaps and repeated phrases in the current paper. Repeat lookup uses case-folded word sequences within one document. Add the SciBERT score for the same type and boundaries and the maximum same-type score intersecting that span in the sentence. To store support evidence, retain all ten scores at positions where any GP logit reaches −6 or any SciBERT probability reaches .25, respectively. Missing support is zero. No entity boundary is extended or created from a SciBERT-only span.

Sort candidates within each sentence by descending GP score, then by start, end and type. A positive training target records an increase in one-to-one partial matches when adding the candidate. The scorer locks exact matches, then pairs remaining same-type overlaps. The two logistic models have 20 or 22 coefficients including the intercept. The L2 penalty is 10 with the intercept exempt. Use double precision for fitting and prediction and the frozen acceptance probability .38. There is no final hard suppression. Equal-boundary types and nesting are allowed. Predictions are sorted by inclusive document-global start, end and type within the original sentence.

## Environment and files

Use the two upstream guides for the pinned pretrained files, dependencies, attribution and competition access terms. Keep authorized original train.jsonl and validation.jsonl in **inputs/** at the combined root. Use **scibert-base/** with the three files required by the SciBERT guide and **deberta-base/** with the five files required by the DeBERTa guide. Retain the original unmodified evaluation file only if authorized. Work on copies and keep **work/** private.

Use the corresponding model environment for each encoder, with Python 3.12.3, its pinned requirements, a compatible PyTorch 2.11.0 build and one visible BF16-capable device. Disable optional audio and fused kernel extensions. Use a separate CPU environment for the steps marked CPU. The reference calibration used Python 3.9.12 with the NumPy and SciPy versions in this directory. Do not set Python optimization flags. The commands use relative paths and start from the combined root unless a change of directory is shown. Use fresh output paths for each run. Stop on any failed assertion or different training-only decision.

### CPU checks and grouping

```sh
python -m pip install -r cross/requirements.txt
python -m pip check
mkdir work
cd cross
python -B systems.py
python -B -m unittest -v test_signals test_cross
cd ..
python -B cross/prepare.py groups --train inputs/train.jsonl --out work/groups.json
```

The group file SHA-256 is ec1f33881bf2c281fc392c277d6d258a88f469c8b3719d5feae93097ef8762dd. If the extension lives outside the combined checkout, CROSS_SYSTEMS can point at the directory containing the two original source trees. All examples assume the sibling layout.

### SciBERT fold training and score export

Run the fold command four times, changing the fold number and the matching output suffix together. The loop below is for a POSIX shell. On other platforms invoke the inner command separately with 0, 1, 2 and 3. The full training command receives one validation projection without annotations. Its saved third epoch is fixed regardless of intermediate validation results.

```sh
set -e
for i in 0 1 2 3
do
  python -B cross/span_scores.py fold --train inputs/train.jsonl --groups work/groups.json --base scibert-base --fold "$i" --out "work/fold$i"
done
python -B scibert/workflow.py prepare --train inputs/train.jsonl --validation inputs/validation.jsonl --out work/validation.blind.jsonl
python -B scibert/workflow.py train --base scibert-base --device cuda:0 --train inputs/train.jsonl --blind work/validation.blind.jsonl --out work/span_full
python -B cross/span_scores.py export --base scibert-base --split validation --blind work/validation.blind.jsonl --checkpoint work/span_full/epoch3.safetensors --out work/span_val
```

Each fold writes scores.npz, short.npz and config.json. The full export writes scores.npz and config.json. The scores are raw sigmoid probabilities. The four coords columns give document ordinal, sentence ordinal, start and end. Every index is zero-based. Each row carries ten values in labels order. The doc_ids array verifies source order.

### DeBERTa fold training and score export

The full training command uses the upstream fixed six-epoch training loop without interactive selection. The helper pins the newly trained sixth epoch in a new manifest. The upstream portable prediction command then validates the checkpoint and input hashes and exports the raw matrix. Full training writes checkpoints at every epoch, so reserve enough private space. The fold helper writes only scores and configuration. The GPU steps do not require SciPy.

```sh
set -e
for i in 0 1 2 3
do
  python -B cross/gp_fold.py --train inputs/train.jsonl --groups work/groups.json --base deberta-base --reference deberta/frozen.json --fold "$i" --out "work/gp$i"
done
cd deberta
python -B -m span_ner.deberta.portable check --manifest frozen.json --base ../deberta-base
python -B -m span_ner.deberta.run train --base ../deberta-base --train ../inputs/train.jsonl --input ../work/validation.blind.jsonl --out ../work/gp_full --seed 45 --batch 12 --epochs 6 --encoder-lr 8e-6 --head-lr 5e-4
python -B ../cross/gp_manifest.py --checkpoint ../work/gp_full/epoch6.safetensors --out ../work/gp_trained.json
python -B -m span_ner.deberta.portable predict --manifest ../work/gp_trained.json --base ../deberta-base --checkpoint ../work/gp_full/epoch6.safetensors --input ../work/validation.blind.jsonl --input-sha256 0e19cb3b07b7a12085ff4072b4e2cc1db60eb3bab42ede86c19a24e81e3eb5fc --out ../work/gp_val
cd ..
```

The GP dense logits.npz uses loc coordinates in the same convention and logits in labels order. It does not carry document IDs. Always use the paired blind input and its verified hash from the encoder call. Do not mix exports from different runs or rely on thresholded predictions or candidate text files as score sources.

### CPU fit, training-only decision and validation

```sh
python -B cross/rank.py --train inputs/train.jsonl --groups work/groups.json --gp-root work --span-root work --out work/rank
python -B cross/select_oof.py --train inputs/train.jsonl --rank work/rank --out work/decision.json
python -B cross/apply.py --blind work/validation.blind.jsonl --gp work/gp_val/logits.npz --span work/span_val/scores.npz --parameters work/rank/parameters.json --decision work/decision.json --out work/cross_val.jsonl
cd deberta
python -B -E -S -m submission check --source validation --input ../work/validation.blind.jsonl --pred ../work/cross_val.jsonl
python -B -m evaluation score --train ../inputs/train.jsonl --gold ../inputs/validation.jsonl --pred ../work/cross_val.jsonl --strict --out ../work/cross_report.json
cd ..
```

The training-only comparison refits the calibrator on three groups to score the fourth, then fits once on all OOF scores for inference. The comparison starts with GP logit strictly greater than zero and same-type non-maximum suppression at intersection over union ≥ .50. It tests the GP-only reranker first and then the 22-feature version against the winning single-model control. Each upgrade requires at least .002 higher pooled partial F1, three improving groups and no more than .005 exact F1 loss. The reference selected **cross**. A different result stops this workflow. Do not use validation to adjust the rule. A held-out paper can have influenced the base models used to generate other groups. These comparisons share upstream training data and do not constitute a fully nested independent test.

| System | OOF partial F1 | Validation partial F1 | Validation exact F1 |
|---|---:|---:|---:|
| Raw GP | .752088 | .760444 | .721894 |
| GP with suppression | .757732 | .766481 | .724067 |
| GP-only reranker | .773838 | .778786 | .724792 |
| GP with SciBERT support | .783186 | .782088 | .726964 |

The reference validation partial precision and recall are .776408 and .787852. Validation had previously informed upstream checkpoint selection. These figures describe the original local scorer and data. The model weights and fitted coefficients must be regenerated privately. Retraining on other hardware or library builds may produce different values. The CPU fit and replay have been checked using the previously exported model scores. Fresh full encoder training through these adapters has not been independently repeated.

### Authorized evaluation and local packaging

Skip this section without authorized access. The following projection is run once in the SciBERT environment. Use the original file for submission checks, and only the projection for inference.

```sh
python -B scibert/workflow.py project --input inputs/ie4ml-evaluation-input.jsonl --out work/evaluation.blind.jsonl
python -B cross/span_scores.py export --base scibert-base --split evaluation --blind work/evaluation.blind.jsonl --checkpoint work/span_full/epoch3.safetensors --out work/span_eval
```

Switch to the DeBERTa environment.

```sh
cd deberta
python -B -m span_ner.deberta.portable predict --manifest ../work/gp_trained.json --base ../deberta-base --checkpoint ../work/gp_full/epoch6.safetensors --input ../work/evaluation.blind.jsonl --input-sha256 f4b2bc3d637f0fbfbe06a8764df08da48feaccff80a9d3f324ba7d15c2794c13 --out ../work/gp_eval
cd ..
```

Finally switch to the CPU environment. The reranker needs only the blind paper IDs and token lists, dense matrices, privately fitted parameters and matching training decision. The input to the packaging tool remains the original organizer file. Each sentence has an empty predicted_rel list. The canonical ZIP may differ in whitespace from model.jsonl. Verification rebuilds the exact archive locally. No command submits an archive.

```sh
mkdir work/candidate-005
python -B cross/apply.py --blind work/evaluation.blind.jsonl --gp work/gp_eval/logits.npz --span work/span_eval/scores.npz --parameters work/rank/parameters.json --decision work/decision.json --out work/candidate-005/model.jsonl
cd deberta
python -B -E -S -m submission check --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/candidate-005/model.jsonl
python -B -E -S -m submission pack --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/candidate-005/model.jsonl --archive ../work/candidate-005/predictions.zip
python -B -E -S -m submission verify --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/candidate-005/model.jsonl --archive ../work/candidate-005/predictions.zip
```

See the [SciBERT guide](../scibert/README.md), the [DeBERTa guide](../deberta/README.md) and their data and model licenses. Keep all generated inputs, outputs and manifests outside the source distribution.
