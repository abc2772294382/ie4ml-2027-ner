"""Download only pinned public data files. Never log signed redirects."""
import hashlib
import json
from pathlib import Path
import time
import requests

REPO = "microsoft/deberta-v3-large"
REV = "64a8c8eab3e352a784c658aef62be1662607476f"
ROOT = Path("runs/span_ner/deberta")
BASE = ROOT/"base"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(path, row):
    if not path.is_file() or path.stat().st_size != row["size"]:
        return False
    if "lfs" in row:
        return sha(path) == row["lfs"]["sha256"]
    blob = ("blob %d\x00"%row["size"]).encode()+path.read_bytes()
    return hashlib.sha1(blob).hexdigest() == row["blobId"]


def fetch():
    BASE.mkdir(parents=True, exist_ok=True)
    meta = ROOT/"meta.json"
    if not meta.exists():
        r = requests.get(f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true", timeout=20)
        r.raise_for_status()
        meta.write_bytes(r.content)
    info = json.loads(meta.read_bytes())
    assert info["id"] == REPO and info["sha"] == REV and info["cardData"]["license"] == "mit"
    assert not info["private"] and not info["gated"]
    rows = {r["rfilename"]: r for r in info["siblings"]}
    checks = []
    for name in ("README.md", "config.json", "tokenizer_config.json", "spm.model", "pytorch_model.bin"):
        path = BASE/name
        row = rows[name]
        tmp = path.with_suffix(path.suffix+".part")
        for attempt in range(5):
            if check(path, row):
                break
            start = tmp.stat().st_size if tmp.is_file() else 0
            headers = {"Range":f"bytes={start}-"} if 0 < start < row["size"] else {}
            try:
                with requests.get(f"https://huggingface.co/{REPO}/resolve/{REV}/{name}",
                                  stream=True, timeout=(15,60), headers=headers) as r:
                    print(name, r.status_code, start, flush=True)
                    r.raise_for_status()
                    if r.status_code == 206:
                        assert r.headers["Content-Range"].startswith(f"bytes {start}-")
                    with tmp.open("ab" if r.status_code == 206 else "wb") as f:
                        for block in r.iter_content(1 << 20):
                            f.write(block)
                assert check(tmp, row)
                tmp.replace(path)
                break
            except Exception as e:
                print(type(e).__name__, flush=True)
                time.sleep(2)
        if not check(path, row):
            raise RuntimeError(name)
        checks.append(sha(path)+"  base/"+name)
        print(checks[-1], flush=True)
    (ROOT/"model.sha256").write_bytes(("\n".join(checks)+"\n").encode())


if __name__ == "__main__":
    fetch()
