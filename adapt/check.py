"""Validate both decodes, score axes, document identity and interval coordinates."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from qwen_ner.evidence import Evidence,index
from token_ner.evidence import read,sha
from token_ner.folds import blind,digest
from token_ner.tags import LABELS,segments

NAMES=("config.json","short.npz","index.npz","fixed05.npz","predictions.npz",
       "predictions.jsonl","roles.npz","gap.npz")

def verify(root,source):
    rows=(root/"READY.sha256").read_text().splitlines()
    assert rows==[sha(root/k)+"  "+k for k in NAMES]
    cfg=json.loads((root/"config.json").read_bytes())
    assert cfg["architecture"]=="seven_projections" and not cfg.get("context_variant")
    assert cfg["seed"]==45 and cfg["epochs"]==3 and cfg["threshold"]==0
    assert cfg["model"]=="Qwen/Qwen3-8B-Base" and cfg["rank"]==8 and cfg["alpha"]==16
    assert cfg["revision"]=="49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
    assert cfg["lanes"]==2 and cfg["extra_seed"]==450708
    assert cfg["targets"]==["q_proj","v_proj","k_proj","o_proj","gate_proj","up_proj","down_proj"]
    params=cfg.get("params",cfg.get("parameters"))
    assert params["trainable"]==26070628 and params["adapter"]==21823488
    names={n for n in params["learned_tensors"] if n.startswith("encoder.")}
    expected={f"encoder.layers.{i}.{m}.{k}_proj.{v}" for i in range(36) for v in "ab"
              for m,keys in [("self_attn",("q","v","k","o")),("mlp",("gate","up","down"))] for k in keys}
    assert names==expected
    assert tuple(cfg["labels"])==LABELS
    assert cfg["full_sha256"]==sha(root/"predictions.npz")
    assert cfg["prediction_sha256"]==sha(root/"predictions.jsonl")
    docs=read(source)
    assert all(set(d)=={"doc_id","sentences"} for d in docs)
    pred=read(root/"predictions.jsonl")
    assert [blind(p) for p in pred]==docs
    assert all(set(p)=={"doc_id","sentences","predicted_ner","predicted_rel"} for p in pred)
    assert all(p["predicted_rel"]==[[] for _ in p["sentences"]] for p in pred)
    ids=[d["doc_id"] for d in docs]
    assert len(set(ids))==len(ids) and ids==cfg["scoring_ids"]
    assert not set(ids)&set(cfg["training_ids"]) and digest(docs)==cfg["scoring_tokens_sha256"]
    tokens={d["doc_id"]:digest(d["sentences"]) for d in docs}
    assert tokens==cfg["by_doc_tokens_sha256"] and not set(tokens.values())&set(cfg["training_by_doc"].values())
    counts=[sum(map(len,d["sentences"])) for d in docs]
    ev=Evidence(root)
    assert ev.z.shape==(sum(counts),20,5) and ev.ids==ids
    with np.load(root/"predictions.npz",allow_pickle=False) as f:
        assert f["lengths"].tolist()==counts
    with np.load(root/"index.npz",allow_pickle=False) as f:
        for k,x in index(docs).items():assert np.array_equal(f[k],x),k
    with np.load(root/"gap.npz",allow_pickle=False) as f:
        assert f["doc_ids"].tolist()==ids and tuple(f["labels"])==LABELS
        assert np.array_equal(f["doc_starts"],ev.docs)
        assert str(f["tokens_sha256"])==digest(docs)
        assert np.array_equal(f["gap"],(ev.z[:,:,1:].max(-1)-ev.z[:,:,0]).reshape(-1,10,2))
    arrays=np.split(ev.z,ev.docs[1:])
    sizes=[]
    for cost,filename in [(0.,"short.npz"),(.5,"fixed05.npz")]:
        coords,margin=[],[]
        for i,groups in enumerate(segments(docs,arrays,cost,True)):
            assert len(groups)==len(docs[i]["sentences"])==len(pred[i]["predicted_ner"])
            for j,spans in enumerate(groups):
                if not cost:assert list(map(tuple,pred[i]["predicted_ner"][j]))==sorted(spans)
                for a,b,k in sorted(spans):
                    coords.append((i,j,a,b,LABELS.index(k)))
                    margin.append(spans[a,b,k])
        with np.load(root/filename,allow_pickle=False) as f:
            assert np.array_equal(f["coords"],np.array(coords,dtype=np.int32).reshape(-1,5))
            assert tuple(f["labels"])==LABELS and f["doc_ids"].tolist()==ids
            assert str(f["tokens_sha256"])==digest(docs)
            if cost:assert f["penalty"]==cost
            else:
                assert np.array_equal(f["margin"],np.array(margin,np.float32))
                values=[ev.roles(*x) for x in coords]
                assert np.array_equal(f["support"],[v["path"].max() for v in values])
                with np.load(root/"roles.npz",allow_pickle=False) as g:
                    assert np.array_equal(g["coords"],f["coords"])
                    for key in values[0]:
                        assert np.array_equal(g[key],[v[key] for v in values]),key
        sizes.append(len(coords))
    signatures={}
    for name in NAMES:
        if name.endswith(".npz"):
            with np.load(root/name,allow_pickle=False) as f:
                for key in f.files:
                    v=f[key]
                    signatures[name+"/"+key]=[str(v.dtype),list(v.shape),hashlib.sha256(v.tobytes()).hexdigest()]
    return dict(ready=sha(root/"READY.sha256"),files={k:sha(root/k) for k in NAMES},arrays=signatures,
                docs=len(docs),sentences=sum(len(d["sentences"]) for d in docs),words=sum(counts),decodes=sizes)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--receipt",required=True,type=Path)
    a=ap.parse_args()
    assert __debug__
    result=verify(a.out,a.source)
    with a.receipt.open("x",encoding="utf-8") as fp:json.dump(result,fp,indent=2)
    print("verified",result["ready"],len(result["arrays"]))
