"""No-network training controller and checksum verification for the portable distribution."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from evaluation.data import load
import hashlib


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def check_source(manifest, base=None, checkpoint=None):
    cfg = read_json(manifest)
    for key, value in cfg["files"].items():
        assert sha(Path(key)) == value, key
    if base is not None:
        for key, value in cfg["base"].items():
            assert sha(base/key) == value, key
    if checkpoint is not None:
        assert sha(checkpoint) == cfg["checkpoint"]
    print("checked",len(cfg["files"]),"source files", "manifest",sha(manifest))
    return cfg


def prepare(validation, target):
    rows = list(map(json.loads, validation.read_bytes().splitlines()))
    assert len(rows) == 10
    blind = [{"doc_id":r["doc_id"],"sentences":r["sentences"]} for r in rows]
    with target.open("xb") as dst:
        for x in blind:
            dst.write((json.dumps(x,ensure_ascii=False)+"\n").encode())


def train(args, cfg):
    assert sha(args.train)==cfg["train"] and sha(args.validation)==cfg["validation"]
    tr, _ = load(args.train, "ner")
    val, _ = load(args.validation, "ner")
    assert len(tr) == 80 and len(val) == 10 and not (tr.keys() & val.keys())
    assert sum(len(d.sentences) for d in tr.values()) == 20756
    assert sum(len(d.sentences) for d in val.values()) == 2939
    args.out.mkdir(parents=True, exist_ok=False)
    blind = args.out/"blind.jsonl"
    prepare(args.validation, blind)
    out = args.out/"fit"
    run = [sys.executable, "-B", "-u", "-m", "token_ner.run", "train",
           "--base",args.base,"--out",out,"--train",args.train,"--input",blind,
           "--seed","45","--batch","12","--epochs","6","--encoder-lr","8e-6","--head-lr","5e-4"]
    top, best, curve = -1., 0, {}
    with subprocess.Popen(run, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            if not line.startswith("{"):
                continue
            data = json.loads(line)
            if data["event"] != "select":
                continue
            n = data["epoch"]
            report = out/f"epoch{n}.json"
            subprocess.run([sys.executable, "-B", "-m", "evaluation", "score", "--strict",
                            "--bootstrap","0","--gold",args.validation,"--pred",
                            out/f"epoch{n}.jsonl","--out",report], check=True)
            score = read_json(report)["partial"]["micro"]["f1"]
            curve[n] = score
            if score > top:
                best, top = n, score
            proc.stdin.write("keep\n" if n==best else "stop\n" if n-best >= 2 else "next\n")
            proc.stdin.flush()
        assert proc.wait() == 0 and best
    checkpoint = out/"best.safetensors"
    # Never overwrite the original reference manifest with newly trained weights.
    cfg.update(checkpoint=sha(checkpoint),epoch=best,curve=curve)
    (args.out/"trained.json").write_text(json.dumps(cfg,sort_keys=True,indent=2)+"\n",encoding="utf8")
    print("new run",best,curve,"checkpoint",checkpoint,"sha256",cfg["checkpoint"])


def main():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["check","train","predict"])
    for k in ("manifest","base","checkpoint","input","train","validation","out"):
        parser.add_argument("--"+k,type=Path,required=(k=="manifest"))
    parser.add_argument("--input-sha256")
    a = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false",WANDB_MODE="disabled")
    cfg = check_source(a.manifest,a.base,a.checkpoint)
    if a.action=="check":
        return
    assert a.base and a.out
    if a.action=="train":
        assert a.train and a.validation
        train(a,cfg)
    else:
        assert a.checkpoint and a.input and a.input_sha256
        assert sha(a.input)==a.input_sha256
        subprocess.run([sys.executable,"-B","-m","token_ner.infer",
                        "--manifest",a.manifest,"--manifest-sha256",sha(a.manifest),
                        "--input-sha256",a.input_sha256,
                        "--base",a.base,"--checkpoint",a.checkpoint,
                        "--input",a.input,"--out",a.out],check=True)


if __name__ == "__main__":
    main()
