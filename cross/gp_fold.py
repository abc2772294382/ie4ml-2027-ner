"""Six fixed training epochs on 60 papers, then one blind GP score export."""
import argparse, json, random, sys
from pathlib import Path
import numpy as np
from systems import use
use("deberta")
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',type=Path,required=True)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--fold',type=int,choices=range(4),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--groups',type=Path,required=True)
    args=p.parse_args()
    import torch
    import transformers
    from transformers import get_linear_schedule_with_warmup
    from span_ner.deberta.run import DebertaPointer, Words, dump_logits
    from span_ner.model import test_loss
    from span_ner.run import guard, log, sha, timer, step, read
    from span_ner.packing import LABELS, WIDTH, batches, pack
    assert __debug__ and torch.cuda.device_count()==1
    guard()
    start=timer()
    args.out.mkdir(parents=True,exist_ok=False)
    from systems import PINS
    assert sha(args.reference)==PINS['deberta']['frozen.json']
    config=json.loads(args.reference.read_bytes())
    for key,h in config['base'].items():assert sha(args.base/key)==h
    upstream=Path(sys.modules['span_ner'].__file__).resolve().parent.parent
    for key,h in config['files'].items():assert sha(upstream/key)==h
    assert config['epoch']==6 and config['batch']==12 and tuple(config['labels'])==LABELS and WIDTH==64
    assert sha(args.train)=='4994234825c15576faccb376342aefb31b258d9dbb5805c64429a8517768d96a'
    args.seed=45;args.batch=12;args.epochs=6;args.encoder_lr=8e-6;args.head_lr=5e-4
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    raw=read(args.train,True)
    ids=sorted(d['doc_id'] for d in raw)
    assert len(ids)==len(set(ids))==80
    random.Random(45).shuffle(ids)
    folds=json.loads(args.groups.read_bytes())
    assert len(folds)==4 and all(set(ids[i::4])==set(folds[i]) and len(folds[i])==20 for i in range(4))
    held=set(folds[args.fold])
    train=[d for d in raw if d['doc_id'] not in held]
    blind=[{k:d[k] for k in ('doc_id','sentences')} for d in raw if d['doc_id'] in held]
    del raw
    assert len(train)==60 and len(blind)==20
    train_ids=[d['doc_id'] for d in train]
    score_ids=[d['doc_id'] for d in blind]
    assert not set(train_ids)&set(score_ids) and score_ids==folds[args.fold]
    meta=dict(fold=args.fold,training_ids=train_ids,scoring_ids=score_ids,seed=args.seed,
              base_sha256=config['base']['pytorch_model.bin'],train_sha256=sha(args.train),
              reference_sha256=sha(args.reference),script_sha256=sha(Path(__file__)),
              groups_sha256=sha(args.groups),labels=LABELS,width=WIDTH,epochs=args.epochs,
              batch=args.batch,lr=[args.encoder_lr,args.head_lr],torch=torch.__version__,
              transformers=transformers.__version__,selection='fixed_epoch_6')
    tok=Words(args.base)
    args.pad=tok.pad_token_id
    test_loss("cuda")
    tr,train_stats=pack(train,tok,training=True)
    va,score_stats=pack(blind,tok)
    assert train_stats['roundtrip']==train_stats['unique'] and score_stats.get('roundtrip',0)==0
    count=len(batches(tr,args.batch))
    log("train_data",steps=count,**train_stats)
    log("blind_data",**score_stats)
    model=DebertaPointer(args.base).to("cuda")
    log("ready",parameters=sum(p.numel() for p in model.parameters()),seconds=timer()-start)
    opt=torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=args.encoder_lr),
        dict(params=[p for k,p in model.named_parameters() if not k.startswith('encoder.')],lr=args.head_lr)],
        weight_decay=.01,eps=1e-8,foreach=True)
    nsteps=count*args.epochs
    scheduler=get_linear_schedule_with_warmup(opt,round(.1*nsteps),nsteps)
    for ep in range(1,args.epochs+1):
        losses=[]
        begin=timer()
        for i,batch in enumerate(batches(tr,args.batch,True),1):
            loss,grad=step(model,opt,batch,args)
            scheduler.step()
            losses.append(loss)
            if i==1 or i%50==0 or i==count:
                log('step',epoch=ep,step=i,seconds=timer()-begin,mean_loss=float(np.mean(losses)),
                    loss=loss,gradient=grad,lr=scheduler.get_last_lr())
                guard()
        assert len(losses)==count
    dump_logits(model,va,args)
    file=args.out/'logits.npz'
    compact=args.out/'short.npz'
    with np.load(file) as f:
        z=f['logits']
        idx=np.flatnonzero(z.max(axis=1)>=-6)
        assert len(z)==score_stats['candidates'] and np.isfinite(z).all()
        np.savez_compressed(compact,coords=f['loc'][idx],scores=z[idx],idx=idx,
                    doc_ids=score_ids,labels=LABELS,full_size=len(z),floor=-6.)
    meta.update(train_stats=train_stats,score_stats=score_stats,steps_per_epoch=count,
                full_sha256=sha(file),short_sha256=sha(compact),short_rows=len(idx))
    (args.out/'config.json').write_text(json.dumps(meta,indent=2))
    log('done',seconds=timer()-start,short_bytes=compact.stat().st_size,full_bytes=file.stat().st_size)

if __name__=='__main__':main()
