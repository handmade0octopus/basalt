"""Standalone check of the eight retained starts, pool measurements and score digests."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import sys


def rate(batches, *keys):
    tokens = seconds = 0
    for key in keys:
        streams = batches[key]["times"]
        start = max(t[0] for t in streams)
        end = min(t[-1] for t in streams)
        assert end > start
        tokens += sum(start < x <= end for row in streams for x in row)
        seconds += end - start
    return tokens / seconds


def audit(data):
    assert len(data["switches"]) == 45
    assert data["parity"] == "DECODE plans=320 entries=31040 cpu_groups=960 outputs=79462400"
    pool = data["pool"]
    assert [r["name"] for r in pool] == ["oldpool", "newpool", "newpool", "oldpool"] * 2
    assert len({r["sha"] for r in pool}) == 1
    gains = []
    for rows in zip(*(run["times"] for run in pool), strict=True):
        assert all(row[:6] == rows[0][:6] and len(row) == 15 for row in rows)
        if 11 in rows[0][1:3]:
            old, new = ([median(rows[i][6:]) for i in group] for group in ((0, 3, 4, 7), (1, 2, 5, 6)))
            assert all(x > y for x, y in zip(old, new))
            gains.append(median(old) / median(new))
    assert len(gains) == 18
    print("Pool: 72 wins; range of median speedups", min(gains), max(gains))
    hashes, scores, results = {}, [], {}
    expected = ["q3", "h2", "h2", "q3", "packed", "q3", "q3", "packed"]
    assert [run["variant"] for run in data["runs"]] == expected
    for i, run in enumerate(data["runs"]):
        tag = run["variant"]
        assert run["binary"] == data["binaries"][tag]
        assert run["ready_mib"] == ([38038, 45640] if tag == "packed" else [38388, 45740])
        jobs = run["batches"]
        assert list(jobs) == list(data["inputs"])[:12 if i < 4 else 28]
        assert sum(len(b["requests"]) for b in jobs.values()) == (18 if i < 4 else 34)
        for key, batch in jobs.items():
            spec = data["inputs"][key]
            assert [r["prompt"] for r in batch["requests"]] == spec["tokens"]
            for j, (r, ts) in enumerate(zip(batch["requests"], batch["times"], strict=True)):
                assert r["out"] == len(ts) == spec["cap"] and r["reused"] == 0
                assert 0 < ts[0] <= ts[-1] and ts == sorted(ts)
                assert r["read_ms"] > 0 and r["accepted"] <= r["offered"]
                assert r["token_hash"] == hashes.setdefault((key, j), r["token_hash"])
                if key.startswith("load"):
                    assert r["recall"]
        assert len(run["scores"]) == (64 if i < 2 else 0)
        if i < 2:
            for width in (1, 8):
                rows = [s for s in run["scores"] if s["width"] == width]
                assert len(rows) == 32 and all(s["n"] == 64 for s in rows)
                pairs = [(s["ids"], s["sha"]) for s in rows]
                scores = scores or pairs
                assert pairs == scores
                print("PPL", tag, width, math.exp(mean(s["nll"] for s in rows)))
        read = jobs["load64x1"]
        seconds = sum(max(t[-1] for t in b["times"]) for k, b in jobs.items()
                      if k != "prime" and not k.startswith("work"))
        row = [rate(jobs, "solo1", "solo2"), rate(jobs, "pair1", "pair2"), rate(jobs, "series"),
               rate(jobs, "sustained2"), rate(jobs, "sustained4"), seconds,
               read["times"][0][0], 65536000 / read["requests"][0]["read_ms"]]
        if i >= 4:
            row.append(rate(jobs, *(k for k in jobs if k.startswith("work"))))
        results.setdefault(("cpu" if i < 4 else "allocation", tag), []).append(row)
        print(i + 1, tag, *[round(x, 4) for x in row])
    for key, rows in results.items():
        assert len(rows) == 2
        print(*key, *[round(mean(col), 4) for col in zip(*rows, strict=True)])


if __name__ == "__main__":
    assert __debug__
    report = json.loads(Path(__file__).with_name("runs.json").read_bytes())
    audit(report)
    if len(sys.argv) == 2:
        for name, pin in report["files"].items():
            assert hashlib.sha256((Path(sys.argv[1]) / name).read_bytes()).hexdigest() == pin, name
        print("Checked the three changed source files.")
