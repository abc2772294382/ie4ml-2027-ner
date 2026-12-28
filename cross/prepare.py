"""Create deterministic four-paper-group manifests or compact a dense NPZ losslessly above its floor."""
import argparse,random
from signals import *

def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='cmd',required=True)
    fold=sub.add_parser('groups')
    fold.add_argument('--train',type=Path,required=True)
    fold.add_argument('--out',type=Path,required=True)
    for name in ('gp','span'):
        p=sub.add_parser(name)
        p.add_argument('--blind',type=Path,required=True)
        p.add_argument('--archive',type=Path,required=True)
        p.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.cmd=='groups':
        ids=[d['doc_id'] for d in lines(args.train)]
        assert len(ids)==len(set(ids))==80
        ordered=sorted(ids)
        random.Random(45).shuffle(ordered)
        groups=[[k for k in ids if k in set(ordered[i::4])] for i in range(4)]
        with args.out.open('xb') as f:f.write((json.dumps(groups,indent=2)+'\n').encode())
        print('groups',sha(args.out))
        return
    docs=lines(args.blind)
    assert all(set(d)=={'doc_id','sentences'} for d in docs)
    compact(args.archive,docs,args.out,args.cmd)
    rows=read_scores(args.out,docs,args.cmd=='gp')
    print('input',sha(args.archive),'output',sha(args.out),'positions',sum(len(v) for d in rows for v in d.values()))

if __name__=='__main__':main()
