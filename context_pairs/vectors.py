"""Frozen sentence to contextual word vectors. No labels, folds or candidates."""
from pathlib import Path
import json,hashlib,time,datetime,functools,argparse
import numpy as np
def ck(b,why):
    if not b:raise ValueError(why)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while block:=f.read(4<<20):h.update(block)
    return h.hexdigest()
def wr(p,d):
    with p.open('x') as f:json.dump(d,f,sort_keys=True,allow_nan=False)
def emit(tag,**kw):
    print(json.dumps(dict(ts=datetime.datetime.now(datetime.timezone.utc).isoformat(),event=tag,**kw)),flush=True)
def tokenize(base,documents):
    import sentencepiece as spm
    ck(sha(base/'spm.model')=='c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd','tokenizer file')
    sp=spm.SentencePieceProcessor(model_file=str(base/'spm.model'))
    ck([sp.piece_to_id(t) for t in ('[PAD]','[CLS]','[SEP]','[UNK]')]==[0,1,2,3],'tokenizer')
    @functools.lru_cache(100000)
    def token(word):return sp.encode(word,out_type=int) or [3]
    return [[[token(w) for w in s] for s in doc] for doc in documents]

def work(base,tokenized,output):
    start=time.monotonic()
    check={'config.json':'ddec8b81d079d218ce9e54fc0af5d1d5937d6d53b5d42e70c1f251a1cebc830d',
           'spm.model':'c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd',
           'pytorch_model.bin':'dd5b5d93e2db101aaf281df0ea1216c07ad73620ff59c5b42dccac4bf2eef5b5'}
    ck(all(sha(base/f)==pin for f,pin in check.items()),'base input')
    import torch
    from transformers import DebertaV2Model
    torch.set_num_threads(3)
    ck(torch.cuda.is_available() and torch.cuda.device_count()==1,'select one accelerator')
    torch.cuda.set_device(0)
    if torch.cuda.get_device_properties(0).total_memory>=90*(1<<30):
        torch.cuda.set_per_process_memory_fraction(82/96,0)
    emit('loading',torch=torch.__version__)
    model,info=DebertaV2Model.from_pretrained(str(base),local_files_only=True,output_loading_info=True,weights_only=True)
    ck(not info['missing_keys'] and not info['mismatched_keys'] and not info['error_msgs'],'encoder weights')
    model=model.eval().requires_grad_(False).float().to('cuda')
    ck(model.config.hidden_size==1024 and not any(p.requires_grad for p in model.parameters()),'freeze')
    sign=(np.random.RandomState(2042).randint(2,size=(1024,64))*2-1).astype('f')/8
    proj=torch.from_numpy(sign).to('cuda')
    documents=[f'{i:02d}' for i in range(len(tokenized))]
    inputs={};outputs={};max_len=0;words=0;pieces=0;fragments=0;sentences=0;proof=None
    emit('ready',extra_weight_count=len(info['unexpected_keys']),torch_peak=torch.cuda.max_memory_allocated())
    def call(batch):
        L=max(len(row[0]) for row in batch)
        x=np.zeros((len(batch),L),dtype='int64')
        mask=x.copy()
        for ib,(seq,_,_) in enumerate(batch):
            x[ib,:len(seq)]=seq
            mask[ib,:len(seq)]=1
        with torch.inference_mode():
            vec=model(input_ids=torch.as_tensor(x,device='cuda'),attention_mask=torch.as_tensor(mask,device='cuda')).last_hidden_state
            out=(vec@proj).float().cpu().numpy()
        ck(np.isfinite(out).all(),'nonfinite')
        return out
    for d in documents:
        sentences0=tokenized[int(d)]
        inputs[d]=hashlib.sha256(json.dumps(sentences0,separators=(',',':')).encode()).hexdigest()
        tasks=[];n=0
        for sent in sentences0:
            seq=[1];slices=[];sentences+=1
            for ids in sent:
                ck(1<=len(ids)<=510 and all(type(i)==int and 0<=i<128000 for i in ids),'tokenized word')
                if len(seq)+len(ids)>511:
                    tasks.append((seq+[2],slices,len(tasks)));fragments+=1;seq=[1];slices=[]
                l=len(seq);seq.extend(ids)
                slices.append((n,l,len(seq)));n+=1;pieces+=len(ids)
            if slices:tasks.append((seq+[2],slices,len(tasks)))
        tasks.sort(key=lambda q:(len(q[0]),q[2]))
        max_len=max(max_len,max(len(q[0]) for q in tasks))
        arr=np.full((n,64),np.nan,dtype='f')
        i=0
        while i<len(tasks):
            size=min(24,max(1,2048//len(tasks[min(len(tasks)-1,i+23)][0])))
            batch=tasks[i:i+size]
            val=call(batch)
            if proof is None:
                v2=call(batch)
                proof=float(np.max(np.abs(val-v2)));ck(proof<=.0001,'unstable inference')
            for ix,(seq,slices,order) in enumerate(batch):
                for w,l,r in slices:arr[w]=val[ix,l:r].mean(axis=0)
            i+=len(batch)
        ck(np.isfinite(arr).all() and np.min(np.linalg.norm(arr,axis=1))>0,'vector coverage')
        ck(torch.cuda.max_memory_allocated()<82*(1<<30) and torch.cuda.max_memory_reserved()<86*(1<<30),'memory')
        small=arr.astype('float16');ck(np.isfinite(small).all(),'storage range')
        file=output/(d+'.npy')
        with file.open('xb') as f:np.save(f,small,allow_pickle=False)
        ck(np.array_equal(np.load(file,allow_pickle=False),small),'reopen')
        words+=n;outputs[d]=dict(n=n,h=sha(file))
        emit('doc',d=d,n=n,total=words,sec=round(time.monotonic()-start,2))
    report=dict(inputs=inputs,outputs=outputs,models=check,program=sha(Path(__file__)),
            projected=hashlib.sha256(sign.tobytes()).hexdigest(),frozen=True,repeat_max=proof,words=words,sentences=sentences,pieces=pieces,
            split=fragments,max_len=max_len,seconds=round(time.monotonic()-start,3),allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),versions=dict(torch=torch.__version__,numpy=np.__version__,transformers=__import__('transformers').__version__))
    wr(output/'result.json',report)
    emit('finished',hash=sha(output/'result.json'),words=words,splits=fragments)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('base','input','output'):
        ap.add_argument('--'+key,type=Path,required=True)
    args=ap.parse_args()
    docs=[json.loads(line)['sentences'] for line in args.input.read_bytes().splitlines()]
    args.output.mkdir(parents=True)
    work(args.base,tokenize(args.base,docs),args.output)
