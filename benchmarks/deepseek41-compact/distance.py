"""Compare replay.py --scores arrays. The reference is the first argument."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    if path.suffix == ".f32":
        a = np.fromfile(path,dtype="<f4").reshape(1,83,129280).astype(np.float64)
        a -= np.log(np.exp(a).sum(2, keepdims=True))
    else:
        a = np.load(path,allow_pickle=False)
    assert a.dtype == np.float64 and a.shape[1:] == (83,129280) and np.isfinite(a).all()
    assert np.max(np.abs(np.exp(a).sum(2)-1)) < 1e-10
    return a


def compare(x,y):
    p,q = np.exp(x),np.exp(y)
    matches = x.argmax(1) == y.argmax(1)
    kl = (p*(x-y)).sum(1)
    tv = .5*np.abs(p-q).sum(1)
    assert np.all(2*tv*tv <= kl+1e-10)
    return dict(rows=len(x), identical=int((x==y).all(1).sum()), same_top1=int(matches.sum()),
                mean_tv=float(tv.mean()),mean_kl=float(kl.mean()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference",type=Path,help="replay scores, or an 83 by 129280 float32 log-probability file (.f32)")
    cli.add_argument("trial",type=Path)
    args = cli.parse_args()
    prompts = json.loads(Path(__file__).with_name("prompts.json").read_text(encoding="utf8"))["reference"]
    chats = [tuple([0,128803]+ids+[128804,128822]) for _,ids in prompts]
    prefixes = list(dict.fromkeys(t[:k] for t in chats for k in range(1,len(t)+1)))
    ends = [prefixes.index(t) for t in chats]
    assert len(ends)==16 and len(prefixes)==83
    x,y = read(args.reference), read(args.trial)
    assert len(x)==len(y) or len(x)==1
    for i,trial in enumerate(y):
        ref = x[i%len(x)]
        print(json.dumps(dict(pass_number=i+1, prefixes=compare(ref,trial),chats=compare(ref[ends],trial[ends]),
                              first_vs_current=compare(y[0],trial))))


if __name__=="__main__":
    main()
