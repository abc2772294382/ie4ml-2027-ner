"""Resolve the two sibling code trees. The optional root override is only for a separate checkout."""
from pathlib import Path
import hashlib
import os
import sys

PINS={
    'scibert':{
        'model.py':'fea02ab005ad158eb044ca29aed179fa34cf8fc68cecd332b150bb0453c4766c',
        'recipe.py':'f1afce2d9f0139c3fabbe589c711d233108a0f94e62d3edc61adbe8b790a482d',
        'submission/preflight.py':'1dfbef836691dea8e9320e15978900e7d20d6113cd59b47df8041c32b79397c1'},
    'deberta':{
        'evaluation/matching.py':'d67d4bd23e366d0a49c774ae599d6bccde03baf1b9a1834755f88598f7d9cc4e',
        'frozen.json':'9be77df4e3ebd4bb30f7faca069cd121e058704790527e0d738d50a2afa7b717'}}

def use(name):
    if not __debug__:
        raise RuntimeError('Python assertions must be enabled')
    root=Path(os.environ.get('CROSS_SYSTEMS',Path(__file__).resolve().parent.parent))/name
    for path,h in PINS[name].items():
        if hashlib.sha256((root/path).read_bytes()).hexdigest()!=h:
            raise ValueError('Unexpected upstream content or line endings in '+name+'/'+path)
    sys.path.insert(0,str(root.resolve()))
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
                      TOKENIZERS_PARALLELISM='false',WANDB_MODE='disabled')
    return root

if __name__=='__main__':
    for name in PINS:
        use(name)
    print('Checked the two source trees.')
