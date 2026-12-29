"""Score nonoverlapping slices of the repository's DeepSeek prefill fixture."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

FIXTURE = "e9cbdd21ecfdba0b81e4c9dad5cfa127034379e42a615d6e0b93960b54ba2470"
ROW = np.dtype([("position","<i8"),("target","<i4"),("logp","<f4",(129280,))])


def blocks(fixture):
    raw = fixture.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == FIXTURE
    body = list(map(int,raw.splitlines()[1].split(b",")))
    assert len(body) == 15410
    return [body[i:i+65] for i in range(0,32*480,480)]


def check(rows, ids):
    assert np.array_equal(rows["position"],np.arange(64))
    assert np.array_equal(rows["target"],ids[1:])
    values = rows["logp"].astype(np.float64)
    norm = np.log(np.exp(values).sum(axis=1,keepdims=True))
    assert np.isfinite(values).all() and np.max(np.abs(norm)) < 5e-5
    return values-norm


def score(reader, path, fixture, export):
    with export.open("xb") as out:
        for ids in blocks(fixture):
            offset = path.stat().st_size
            command = b"GEN 1 temperature=0 score=0 score_top=0 ppl_t=16 "
            reader.send(command+",".join(map(str,ids)).encode("ascii"))
            while reader.line()[1][0] != "DONE":
                pass
            assert path.stat().st_size == offset+64*ROW.itemsize
            rows = np.fromfile(path,dtype=ROW,count=64,offset=offset)
            check(rows,ids)
            rows.tofile(out)


def compare(fixture, baseline, candidate):
    dataset = blocks(fixture)
    assert baseline.stat().st_size == candidate.stat().st_size == 2048*ROW.itemsize
    result = []
    with baseline.open("rb") as ref, candidate.open("rb") as trial:
        for i,ids in enumerate(dataset):
            x,y = [check(np.fromfile(f,dtype=ROW,count=64),ids) for f in (ref,trial)]
            kl = np.sum(np.exp(x)*(x-y),axis=1)
            assert kl.min() >= -1e-10
            result.append(dict(index=i, baseline=float(-x[np.arange(64),ids[1:]].mean()),
                               candidate=float(-y[np.arange(64),ids[1:]].mean()), kl=float(kl.mean()),
                               matches=int((x.argmax(1)==y.argmax(1)).sum())))
    return result


def summary(rows):
    assert len(rows) == 32 and [r["index"] for r in rows] == list(range(32))
    assert all(0 <= r["matches"] <= 64 and r["kl"] >= -1e-10 for r in rows)
    delta = [r["candidate"]-r["baseline"] for r in rows]
    return dict(baseline_ppl=math.exp(mean(r["baseline"] for r in rows)),
                candidate_ppl=math.exp(mean(r["candidate"] for r in rows)),
                ppl_ratio=math.exp(mean(delta)), nll_delta=mean(delta),
                block_se=stdev(delta)/math.sqrt(len(delta)), kl=mean(r["kl"] for r in rows),
                matches=sum(r["matches"] for r in rows), targets=2048)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("fixture","baseline","candidate"):
        cli.add_argument(arg,type=Path)
    args = cli.parse_args()
    records = compare(args.fixture,args.baseline,args.candidate)
    print(json.dumps(dict(fixture=FIXTURE,blocks=records,summary=summary(records)),allow_nan=False))
