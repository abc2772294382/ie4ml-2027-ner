"""Reuse the combined source tree. Only the CPU tools are imported."""
from pathlib import Path
import os
import sys

ROOT = Path(os.environ.get('CROSS_SYSTEMS', Path(__file__).resolve().parent.parent))
CROSS = ROOT / 'cross'
sys.path.insert(0, str(CROSS))
from systems import use

DEBERTA = use('deberta')
MATCHING = DEBERTA / 'evaluation/matching.py'


def ready(folder):
    """Verify the source receipt and required raw model identity before inference."""
    from signals import sha, load_json
    names = {'index.npz', 'short.npz', 'fixed05.npz', 'predictions.npz',
             'predictions.jsonl', 'roles.npz', 'gap.npz', 'config.json'}
    rows = [s.split() for s in (folder/'READY.sha256').read_text().splitlines()]
    assert len(rows) == len(names) and set(name for h,name in rows) == names
    assert all(sha(folder/name) == h for h,name in rows)
    cfg = load_json(folder/'config.json')
    assert cfg['model'] == 'Qwen/Qwen3-4B-Base'
    assert cfg['revision'] == '906bfd4b4dc7f14ee4320094d8b41684abff8539'
    assert cfg['seed'] == 45 and cfg['epochs'] == 3 and cfg['lanes'] == 2
    assert cfg['threshold'] == 0 and cfg['rank'] == 8 and cfg['alpha'] == 16
    assert cfg['full_sha256'] == sha(folder/'predictions.npz')
    assert cfg['prediction_sha256'] == sha(folder/'predictions.jsonl')
    assert set(cfg['training_ids']).isdisjoint(cfg['scoring_ids'])
    return cfg

