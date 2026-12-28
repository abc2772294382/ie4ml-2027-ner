"""Pin a newly trained epoch-six GP before calling the upstream portable inference command."""
import argparse
import json
from pathlib import Path
from systems import use
from signals import LABELS,sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    root=use('deberta')
    from safetensors import safe_open
    cfg=json.loads((root/'frozen.json').read_bytes())
    for name,h in cfg['files'].items():
        assert sha(root/name)==h
    with safe_open(str(a.checkpoint),framework='pt',device='cpu') as checkpoint:
        info=checkpoint.metadata() or {}
        assert info['epoch']=='6' and info['seed']=='45'
        assert tuple(json.loads(info['labels']))==LABELS
    assert cfg['epoch']==6 and cfg['threshold']==0
    cfg['checkpoint']=sha(a.checkpoint)
    with a.out.open('xb') as target:
        target.write((json.dumps(cfg,indent=2,sort_keys=True)+'\n').encode())

if __name__=='__main__':main()
