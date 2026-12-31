"""Train the last-word model or decode a new blind split with its final update."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from ending import TailSide, info, project, sha
from run import arrays, make_model, network, train


def decode(held, model, out):
    model.eval()
    seen = np.zeros(len(held.words), dtype=bool)
    predictions = []
    with torch.inference_mode():
        for i in range(len(held.order)):
            b = held.batch(i)
            ix = b["ix"]
            assert "actions" not in b and not seen[ix].any() and len(ix) == len(np.unique(ix))
            entities, depths = model(*arrays(b))
            assert len(entities) == sum(depths)
            predictions.append(project(held.words, ix, entities))
            seen[ix] = True
    assert seen.all()
    joined = np.concatenate(predictions)
    coords = np.ascontiguousarray(joined[np.lexsort(joined.T[::-1])], dtype="<i4")
    assert len(coords) == len(set(map(tuple, coords.tolist())))
    path = out / "pred.npy"
    with path.open("xb") as f:
        np.save(f, coords, allow_pickle=False)
    assert np.array_equal(np.load(path, allow_pickle=False), coords)
    return sha(path.read_bytes())


def main(base, data, out, resume=None):
    torch.set_num_threads(4)
    assert __debug__ and torch.cuda.device_count() == 1
    data = data.resolve()
    meta = info(data)
    held = TailSide(data, False)
    fit = None if resume else TailSide(data, True)
    out.mkdir(parents=True, exist_ok=False)
    model, init = make_model(base, True)
    key = dict(direction="end", initial=init, train_npz=meta["train"]["sha256"],
               train_file=meta["train_file"])
    if resume is None:
        result = train(fit, model, out)
    else:
        old = json.loads((resume / "tail.json").read_bytes())
        assert all(old[k] == v for k, v in key.items())
        state = load_file(str(resume / "delta.safetensors"), device="cpu")
        assert old["delta"] == network.digest(state)
        model.load_delta(state)
        assert network.digest(model.delta()) == old["delta"]
        result = dict(delta=old["delta"])
    result.update(key, blind_file=meta["blind_file"], spans=decode(held, model, out))
    torch.cuda.synchronize()
    with (out / "tail.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="Directory containing the trained last-word model.")
    main(**vars(parser.parse_args()))
