"""Recompute simultaneous emission rates, first-token times and reference summaries. Python 3.10+."""
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ORDER = ("tp2-joint", "split-front", "split-front", "tp2-joint", "tp2-joint", "split-front")
BINARIES = {
    "tensor": "2450ae91fc947ef4d4427929c35b7ae9c7b58f5063b30a3e0b0a1e4b6d6eacfc",
    "split": "a5cba6d59f974d46c84c04d449f20a25403de04a2916375fc48af29ba0327a8f",
}


def data():
    if not __debug__:
        raise RuntimeError("enable assertions")
    for row in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, name = row.split()
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name
    return json.loads(gzip.decompress((HERE / "measurements.json.gz").read_bytes()))


def timing(times):
    start = max(t[0] for t in times)
    end = min(t[-1] for t in times)
    rates = [sum(start < t <= end for t in row) / (end-start) if end > start else 0 for row in times]
    return start, rates


def main():
    record = data()
    assert tuple(record["order"]) == ORDER
    totals = [0, 0, 0, 0]
    windows = set()
    scores = {"split": [], "tensor": []}
    print("Start  Mode      128K s   2x64K s      1M s   Continuation tok/s   Fixed tok/s")
    for i, name in enumerate(ORDER, 1):
        arm = record["arms"][f"{name}.{i}"]
        mode = arm["mode"]
        assert arm["sha256"] == BINARIES[mode]
        assert arm["profile"] == "bc1ba1f1d041fb3c155010b733fbcefb23c0cba9c50c0dc9d9500ac806bc16a3"
        assert arm["prefill"]["counts"]["peer access: 2 of 2"] == 1
        batches = arm["batches"]
        times = {}
        for key, batch in batches.items():
            assert [g[2] for g in batch["gpu"]] == [250, 250]
            assert batch["n"] == len(batch["times"]) == len(batch["requests"])
            totals[0] += 1
            start, rates = timing(batch["times"])
            times[key] = (start, sum(rates))
            for j, (req, stamps) in enumerate(zip(batch["requests"], batch["times"], strict=True)):
                assert stamps == sorted(stamps) and req["sent"] < stamps[0] <= stamps[-1] <= batch["wall"]+1e-6
                assert req["out"] == len(stamps) == batch["cap"]
                assert req["prompt"] == req["read"]+req["reused"]
                assert abs(batch["common_tps"][j] - rates[j]) < .001
                if key.startswith("load"):
                    assert req["sha256"] == record["manifest"][key][j] and req["reused"] == 0
                if key.startswith("fixed"):
                    assert req["sha256"] == record["fixed"][j]
                    assert req["reused"] == (65535 if key == "fixed2048" else 0)
                assert not req.get("foreign")
                if key == "mixed" and j == 0:
                    # The short writer was never given codes. Only the 32K reader has both.
                    assert req["slot"] == 1 and req["prompt"] == 72 and not req["recall"]
                elif batch["marks"]:
                    assert req["recall"]
                    totals[3] += 1
                totals[1] += 1
                totals[2] += req["out"]
        follow = batches["write64x2"]
        assert follow["cap"] == (2048 if i <= 2 else 384)
        assert all(r["reused"] == 65551 for r in follow["requests"])
        windows.add(tuple(r["sha256"] for r in follow["requests"]))
        for label in ("cpu_first", "cpu_repeat"):
            scores[mode].append(arm["scores"]["comparisons"][label])
        long_read = f"{times['load1024x1'][0]:.3f}" if "load1024x1" in times else "-"
        fixed = f"{times['fixed2048'][1]:.3f}" if "fixed2048" in times else "-"
        print(f"{i:5}  {mode:6} {times['load128x1'][0]:9.3f} {times['load64x2'][0]:9.3f}"
              f" {long_read:>9} {times['write64x2'][1]:20.3f} {fixed:>13}")
        for key in ("scale1", "scale2", "scale4", "scale8", "scale12", "scale16"):
            if key in times:
                print(f"       {key}: {times[key][1]:.3f} simultaneous tok/s")
        if i <= 2:
            changes = arm["native"]
            assert all(x["reused"] == 32767 and x["read"] == 1 and x["recall"] for x in changes)
            if i == 1:
                assert [x["mib"] for x in changes] == [8192, 16384, 65536, 8192, None]
                assert changes[2]["refused"] and changes[2]["free"] == changes[1]["after"]
    assert len(windows) == 1 and totals == [69, 165, 79696, 65]
    print("Batches / requests / outputs (tokens) / marked retrievals:", *totals)
    for mode, rows in scores.items():
        for group in ("prefixes", "chats"):
            values = [row[group] for row in rows]
            print(mode, group, "top-1", sum(r["matches"] for r in values), "/", sum(r["n"] for r in values),
                  f"TV {mean(r['tv'] for r in values):.5f}, KL {mean(r['kl'] for r in values):.5f}")
    for kind, number in (("pair", 181), ("shard", 280)):
        rows = (HERE / f"{kind}.txt").read_text().splitlines()
        assert len(rows) == number and rows[-1].startswith("PASS")
        for key, expected in ({"CHECK": 144} if kind == "pair" else {"HEAD": 51, "ROUTE": 176}).items():
            checks = [s.split() for s in rows if s.startswith(key+" ")]
            assert len(checks) == expected
            print(key, len(checks), "max relative L2", max(float(s[-3]) for s in checks),
                  "max absolute", max(float(s[-1]) for s in checks))


if __name__ == "__main__":
    main()
