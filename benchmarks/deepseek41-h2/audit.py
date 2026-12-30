"""Recompute the four decode runs and the two earlier references from numeric records."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


def metrics(batches):
    def rate(*names):
        tokens = 0
        elapsed = 0
        for name in names:
            streams = batches[name]["times"]
            start = max(t[0] for t in streams)
            stop = min(t[-1] for t in streams)
            assert stop > start
            tokens += sum(start < x <= stop for row in streams for x in row)
            elapsed += stop - start
        return tokens / elapsed

    result = [rate("solo1", "solo2"), rate("pair1", "pair2"), rate("series")]
    for k in (1, 8, 32, 64):
        batch = batches[f"load{k}x1"]
        request, = batch["requests"]
        assert request["recall"] and request["prompt"] == k * 1024
        result.extend([batch["times"][0][0], 1000 * request["prompt"] / request["read_ms"]])
    result.append(sum(max(t[-1] for t in b["times"]) for name, b in batches.items() if name != "prime"))
    return result


def audit(data):
    expected = None
    scores = None
    for i, run in enumerate(data["runs"] + list(data["references"].values())):
        batches = run["batches"]
        assert list(batches) == list(data["inputs"])
        outputs = []
        for key, batch in batches.items():
            assert len(batch["gpu"]) == 2 and all(x[2] == 250 for x in batch["gpu"])
            reqs = batch["requests"]
            assert [r["prompt"] for r in reqs] == data["inputs"][key]["tokens"]
            for r, ts in zip(reqs, batch["times"], strict=True):
                assert r["reused"] == 0 and r["out"] == len(ts) == data["inputs"][key]["cap"]
                assert 0 < ts[0] <= ts[-1] and ts == sorted(ts)
                outputs.append(r["token_hash"])
        if i < 4:
            assert run["divisor"] == (3, 2, 2, 3)[i]
            expected = expected or outputs
            assert outputs == expected
            assert len(run["scores"]) == (64 if i < 2 else 0)
            if i < 2:
                for width in (1, 8):
                    rows = [r for r in run["scores"] if r["width"] == width]
                    assert len(rows) == 32 and all(r["n"] == 64 for r in rows)
                    pairs = [(r["ids"], r["sha"]) for r in rows]
                    scores = scores or pairs
                    assert pairs == scores
                    print("width", width, "PPL", round(math.exp(statistics.mean(r["nll"] for r in rows)), 5))
        print(run["binary"][:10], *(round(x, 3) for x in metrics(batches)))


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("runs.json").read_bytes())
    audit(data)
    if len(sys.argv) == 2:
        for name, digest in data["files"].items():
            assert hashlib.sha256((Path(sys.argv[1]) / name).read_bytes()).hexdigest() == digest, name
        print("All 25 measured files match.")
