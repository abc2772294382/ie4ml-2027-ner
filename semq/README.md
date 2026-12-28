# Semantic support for cross reranking

Place semq/ beside cross/, deberta/, scibert/ and qwen/ in a clean, private combined checkout. Preserve LF line endings. This patch reuses the existing span score exporters, one-to-one scorer and packaging tools. The separate Qwen patch supplies the third encoder and its legal word-level outputs. Download and use the original shared-task inputs and pretrained bases only under their applicable terms. Keep all inputs, private work products, fitted parameters and predictions out of the source distribution.

## Preparation

Start at the combined root. Use inputs/train.jsonl and inputs/validation.jsonl, plus the independently verified original inputs/ie4ml-evaluation-input.jsonl only for an authorized blind run. Read the [cross guide](../cross/README.md) and [Qwen guide](../qwen/README.md) for pinned base inventories and separate encoder environments. Use scibert-base/, deberta-base/ and qwen/base/. The CPU commands below use Python 3.9 and the versions in requirements.txt. Keep assertions on and use fresh output paths. Stop if any step fails. The examples use a POSIX shell. On other systems run the four fold commands separately with matching indices.

~~~sh
set -e
python -m pip install -r semq/requirements.txt
python -m pip check
python -B semq/test_semantic.py -v
python -B semq/test_pipeline.py -v
~~~

### 1. Generate the two original encoder families

Follow the cross guide, starting at **CPU checks and grouping** and continuing through **CPU fit, training-only decision and validation**. Use the unchanged arguments in that guide from the combined root. This creates work/groups.json, the four SciBERT work/foldN and GP work/gpN directories including short.npz and config.json, work/rank, work/decision.json, the validation projection work/validation.blind.jsonl, the full checkpoints and their validation exports work/span_val/scores.npz and work/gp_val/logits.npz. Keep the original cross baseline and its decision, which must select cross. The full-data models never generate scores for fitting the reranker.

### 2. Generate the Qwen training folds

In the separate Qwen environment, prepare the same original files and run each fit in a fresh process. This guide uses inputs/ for the shared files in place of the example data/ directory in the Qwen guide. The grouping sorts training IDs, shuffles with a dedicated Python random.Random(45), takes every fourth ID and restores source order within groups. Each encoder must train independently on the 60 remaining papers and export scores only for the held-out 20. The fixed epochs are three for SciBERT and Qwen and six for GP.

~~~sh
cd qwen
python -B -m unittest discover -v
python -B -m qwen_ner.data --train ../inputs/train.jsonl --validation ../inputs/validation.jsonl --out ../work/qdata
for i in 0 1 2 3
do
  python -B -m qwen_ner.portable fold --base base --data ../work/qdata --fold "$i" --out "../work/qscore/fold$i"
done
python -B -m qwen_ner.portable full --base base --data ../work/qdata --train ../inputs/train.jsonl --out ../work/qfull
cd ..
~~~

Every Qwen score group ends with an eight-file READY.sha256 receipt. The integration checks hashes, model family, label and document order, token digest, word counts and sentence bounds. predictions.npz contains float32 logits [words,20,5] with lanes 2c and 2c+1 for class c and states O B I L U. index.npz maps original words to papers and sentences. short.npz and fixed05.npz are legal decodes with zero and 0.5 non-background penalty. Each coordinate is a zero-based paper ordinal, sentence ordinal, inclusive document-level start and end, then type ordinal. gap.npz and roles.npz are diagnostics. The reranker computes continuous features directly from the original logits, including at positions absent from the Qwen decode.

### 3. CPU fit and decision

~~~sh
python -B semq/pipeline.py train --train-file inputs/train.jsonl --gp-root work --span-root work --q-root work/qscore --out work/semantic
python -B semq/decide.py --train inputs/train.jsonl --cross work/rank --cross-decision work/decision.json --fit work/semantic --out work/semantic-decision.json
~~~

Retain all GP candidates at logit >= -4. Add only identical typed spans present in both Qwen decodes. Keep the old 22 inputs including both SciBERT support features. GP support positions have maximum logit >= -6 and SciBERT support positions have maximum probability >= 0.25. An added position absent from GP support uses -6 and no other-type support. Original GP rows come first in descending GP score within each sentence. Additions follow in descending required-path mean. Ties use start, end and class. A positive target records an increase in exact-first one-to-one partial matches when appending a row.

Both variants add GP membership and maximum typed intersection over union with a zero-penalty Qwen span in the sentence. The primary soft variant also takes three features from the single lane with the higher mean required-path margin, preferring the first lane on ties. Subtract O from each state. Use U for one token and B, zero or more I, then L for longer spans. Transform mean internal non-background support, mean required endpoint margin and minimum required-path margin separately with tanh(x/6). The agree variant omits these last three inputs and is diagnostic only.

Fit double-precision logistic regression with L2 strength 10 and unpenalized intercept on three groups, score the fourth, and repeat. Fit once on all 80 training papers' out-of-fold evidence for subsequent inference. Threshold is fixed at 0.38 inclusive. The selection gate requires at least +0.004 partial micro F1 against cross, 41 winning papers, three winning folds, a positive paired document bootstrap lower bound (2,000 samples, seed 42), positive differences after dropping each paper or the two longest together, strict and short-paper F1 drops at most 0.005, and unseen prediction precision and gold recall drops at most 0.01. Short means under 6,000 words. Unseen surfaces are case-folded whole token sequences relative to each group's training complement. No validation label participates. A different decision stops inference. Other upstream folds share training papers, so this estimate is not fully nested.

### 4. Locked validation

Run the first block in the Qwen environment and the next in the CPU environment. Only document IDs and token lists enter prediction. The scoring command receives labels separately. Use inference.py for the primary model. The optional pipeline.py predict command accepts compact GP and endpoint tables for two-variant diagnostics only.

~~~sh
cd qwen
python -B -m qwen_ner.portable validation --base base --data ../work/qdata --model ../work/qfull --out ../work/qscore/validation
cd ..
~~~

~~~sh
python -B semq/inference.py --blind work/validation.blind.jsonl --gp work/gp_val/logits.npz --span work/span_val/scores.npz --qwen work/qscore/validation --params work/semantic/parameters.json --decision work/semantic-decision.json --out work/semantic_val.jsonl
cd deberta
python -B -E -S -m submission check --source validation --input ../work/validation.blind.jsonl --pred ../work/semantic_val.jsonl
python -B -m evaluation score --train ../inputs/train.jsonl --gold ../inputs/validation.jsonl --pred ../work/semantic_val.jsonl --strict --out ../work/semantic_report.json
cd ..
~~~

The reference cross, agree and soft partial F1 values were respectively 0.783186, 0.789900 and 0.795044 out of fold. On ten validation papers they were 0.782088, 0.785040 and 0.788533. Soft reached strict F1 0.728667. Six validation papers improved, but the paired difference interval included zero. Upstream epochs were previously informed by validation. These observations do not establish a guaranteed gain. Do not adjust thresholds or switch variants based on these ten papers. The CPU integration was replayed from cached encoder outputs. Fresh full encoder training has not been independently repeated with this patch. Floating-point hardware, libraries and retraining can change scores.

### 5. Optional authorized blind run

Use the original, unmodified organizer input and its verified SHA-256 in EVAL_SHA. Follow **Authorized evaluation and local packaging** in the cross guide through the two upstream exports only. This creates work/evaluation.blind.jsonl, work/span_eval/scores.npz and work/gp_eval/logits.npz. Do not regenerate or select any encoder checkpoint. In the Qwen environment create a separate input projection and use the same full adapter.

~~~sh
cd qwen
python -B -m qwen_ner.data --train ../inputs/train.jsonl --validation ../inputs/validation.jsonl --evaluation ../inputs/ie4ml-evaluation-input.jsonl --expected-sha "$EVAL_SHA" --out ../work/qblind
python -B -m qwen_ner.portable evaluation --base base --data ../work/qblind --model ../work/qfull --out ../work/qscore/evaluation
cd ..
~~~

Finally switch to the CPU environment. Keep the archive outside all source trees. The scorer never expands spans or suppresses nested or equal-boundary types. It sorts by start, end and label within each sentence and writes empty relation lists. Use the original input for the packaging tools. No command submits an archive.

~~~sh
mkdir work/candidate-006
python -B semq/inference.py --blind work/evaluation.blind.jsonl --gp work/gp_eval/logits.npz --span work/span_eval/scores.npz --qwen work/qscore/evaluation --params work/semantic/parameters.json --decision work/semantic-decision.json --out work/candidate-006/model.jsonl
cd deberta
python -B -E -S -m submission check --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/candidate-006/model.jsonl
python -B -E -S -m submission pack --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/candidate-006/model.jsonl --archive ../work/candidate-006/predictions.zip
python -B -E -S -m submission verify --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/candidate-006/model.jsonl --archive ../work/candidate-006/predictions.zip
cd ..
~~~
