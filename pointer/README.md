# First-word pointer evidence

Use this optional extension after the [neural overlap vote](../neighbor/README.md). Follow its prerequisites from a clean private copy of the repository. Complete both seven-projection exports, private training of the overlap model and the blind exports. Return to the common root. Keep inputs, intermediate arrays, parameter files and predictions private. The commands below use the evaluation split. Run each command in a fresh process with Python assertions enabled.

## What the vote adds

For each word, the model predicts whether to emit a mention. If it does, it picks a type and points to an inclusive final word within the same sentence and packed segment. More mentions can start at the same word. Training orders them by type and then end position, followed by a stop action. If a training start has a mention crossing a pack boundary, it contributes no loss. The decoder orders successive pairs strictly and checks termination. During inference it never receives target actions.

The extra model uses the same double pass over each pack, up to 96 pieces of opening context, and the frozen [Qwen3-4B-Base revision](https://huggingface.co/Qwen/Qwen3-4B-Base/tree/906bfd4b4dc7f14ee4320094d8b41684abff8539) as the 4B classifier. Seven rank-8 adapters per block use a scaling factor of 16/8. Seed 45 initializes the run, seed 450708 initializes the five additional projections and seed 4518 initializes the pointer head. Training uses AdamW, learning rates 0.00015 for the adapters and 0.0008 for the head, a linear 10% warm-up, linear decay and three passes over the training papers. Use only the last update. Do not train on development or evaluation documents.

## Pointer model

Use the separate [4B environment](../qwen/requirements.txt) with Python 3.12.3, a compatible PyTorch 2.11.0 build, and one visible BF16-capable device. The GPU run used scaled dot-product attention. Allow enough device memory for the long packs and allocator cache. Hardware and library differences can affect the scores. The input to the blind branch must contain only document IDs and tokenized sentences. The packer validates document separation and the shared tokenizer. The training branch takes only the official training data.

~~~sh
export PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -B pointer/test_head.py
python -B pointer/prepare.py --base qwen/base --train inputs/train.jsonl --blind work/evaluation.blind.jsonl --out work/pointer_inputs
python -B pointer/loader.py work/pointer_inputs
python -B pointer/run.py --base qwen/base --data work/pointer_inputs --out work/pointer_model
~~~

The fitted directory contains the trainable parameter delta and its record, plus the blind predictions. To repeat inference with this fitted model, use the same command with `--resume work/pointer_model` and a different, empty output path that does not yet exist. For the same machine and software build, compare the two `pred.npy` files. Each row holds the zero-based document index, sentence index, inclusive document-level start and end, and class index in the shared label order. For a new split, regenerate both input packages from the unchanged training file and the new blind file.

## Final ranking and packaging

Use the [CPU environment](../neighbor/README.md#inputs-and-environment) with its single-thread settings. Use exactly the same blind file and training file across steps. A proposal gets a single +0.50 adjustment to its log odds if any generated span in that document and sentence overlaps it and has the same type. Keep the reference number of predictions per document, using the original proposal order to resolve ties. The pointer never introduces extra proposals. This guide reproduces the final system. Separate research folds and leaderboard analysis are outside its scope.

~~~sh
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B pointer/test_reorder.py -v
mkdir work/pointer_blind
python -B pointer/reorder.py --blind work/evaluation.blind.jsonl --gp work/gp_eval/logits.npz --span work/span_eval/scores.npz --intro work/intro/evaluation --scale8 work/adapt/evaluation --reference work/mix_seven --binding work/seven_binding.json --params work/neighbor --pointer work/pointer_model --out work/pointer_blind/model.jsonl
cd deberta
python -B -E -S -m submission check --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/pointer_blind/model.jsonl
python -B -E -S -m submission pack --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/pointer_blind/model.jsonl --archive ../work/pointer_blind/predictions.zip
python -B -E -S -m submission verify --source evaluation --input ../inputs/ie4ml-evaluation-input.jsonl --pred ../work/pointer_blind/model.jsonl --archive ../work/pointer_blind/predictions.zip
~~~
