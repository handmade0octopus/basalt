"""Verify the recorded runs and recompute rates from token delivery timestamps. Python 3.10+."""
from bisect import bisect_right
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
BASE = "ce3b75dac1f76535f343d05915ce3f70f10978d8"
HEAD = "e70bf7f09b1ce357924f4eb8d630dc142fb3adc9"
BIN = "24f116d204ba316ca2484ef1ac422f5bfdc2303821216ebd13e691a1dcdf76ce"
CONTROL = {"stock": "a62f22bd282346cc13f5a63338ecc4b60cac6688a73cc027270f62b946dc136a",
           "daily": "2450ae91fc947ef4d4427929c35b7ae9c7b58f5063b30a3e0b0a1e4b6d6eacfc"}
ORDER = ("stock", "daily", "fixed", "compact", "split", "split", "compact")
WIDTHS = (1, 2, 4, 8, 12, 16)
HZ = 10_000_000  # 0.1 microsecond resolution in the archive


def data():
    if not __debug__:
        raise RuntimeError("run without -O")
    names = set()
    for line in (HERE/"SHA256SUMS").read_text().splitlines():
        pin, name = line.split()
        assert name == Path(name).name and hashlib.sha256((HERE/name).read_bytes()).hexdigest() == pin, name
        assert name not in names
        names.add(name)
    assert {"audit.py","replay.py","prompts.json","measurements.json.gz"} <= names
    return json.loads(gzip.decompress((HERE/"measurements.json.gz").read_bytes()))


def timing(times):
    start = max(ts[0] for ts in times)
    end = min(ts[-1] for ts in times)
    rates = [sum(start < t <= end for t in ts)/(end-start) if end > start else 0 for ts in times]
    return start, rates


def quality(arm):
    heads = arm["heads"]
    assert len(heads["sha256"]) == len(heads["cpu"]) == 3 and len(heads["repeat"]) == 2
    for row in heads["cpu"] + heads["repeat"] + list(heads["against"].values()):
        for key, n in (("prefixes",83), ("chats",16)):
            q = row[key]
            assert q["n"] == n and 0 <= q["matches"] <= n
            assert 0 <= q["tv"] <= q["worst_tv"] <= 1
            assert 2*q["tv"]**2 <= min(q["kl"], q["reverse"])+1e-10
        assert 0 <= row["identical"] <= row["prefixes"]["matches"]
    for pin, row in zip(heads["sha256"][1:], heads["repeat"], strict=True):
        assert (pin == heads["sha256"][0]) == (row["identical"] == 83)
    entries = arm.get("blocks", [])
    if entries:
        assert len(entries) == 32
        for i, v in enumerate(entries):
            assert v["index"] == i and v["count"] == 64 and 0 < v["nll"] < 30
            assert all(0 <= z["matches"] <= 64 and z["kl"] >= -1e-10 for z in v["against"].values())


def probe_checks(probes, *, followup=False):
    assert len(probes) == (8 if followup else 9)
    assert all(row.get("returncode") == 0 and row["ok"] for row in probes.values())
    for probe, label, count in (("pair","CHECK",144), ("shard","HEAD",51), ("shard","ROUTE",176)):
        p = probes["ds41_tp_"+probe+"_parity"]
        assert p["identical"]
        rows = [l.split() for l in p["result"] if l.startswith(label+" ")]
        assert len(rows) == count and all(r[-4] == "rel" and r[-2] == "max" for r in rows)
        print(label, len(rows), "max relative L2", max(float(r[-3]) for r in rows),
              "max absolute", max(float(r[-1]) for r in rows))
    shard = probes["ds41_tp_shard_parity"]["result"]
    assert sum(l.startswith("SINGLE ") and l.endswith(" exact") for l in shard) == 27
    assert sum(l.startswith("VMM ") and l.endswith(" remap ok") for l in shard) == 2
    assert sum("match=1" in l for l in probes["ds41_prefill_index_parity"]["result"]) == 110
    assert sum("CPU bits exact" in l for l in probes["ds41_engram_parity"]["result"]) == 4
    for key, prefix in (("mixed", "PASS mixed cases 288 "), ("writers", "PASS writer cases 96 "),
                        ("index", "PASS index compression 80 closed 266 selections 240 rows 1080"),
                        ("compact", f"PASS compact layers 40 pairs 480 overlay 320 rollback 1 trim {3 if followup else 2} rings 144")):
        assert probes[f"ds41_tp_{key}_parity"]["result"][-1].startswith(prefix)


def check_batch(key, batch, manifest, counts):
    n, times, rows = batch["n"], batch["times"], batch["requests"]
    assert len(times) == n == len(rows)
    assert [r["slot"] for r in rows] == ([1,0] if key == "mixed" else list(range(n)))
    assert [g[2] for g in batch["gpu"]] == [250,250]
    start, rates = timing(times)
    assert abs(max(0,min(ts[-1] for ts in times)-start) - batch["common_s"]) < .000501
    counts["batches"] += 1
    hw = batch["hardware"]
    counts["link_samples"] += hw["link_samples"]
    counts["link_errors"] += hw.get("link_errors",0)
    counts["major_faults"] += hw.get("major_faults",0)
    for j, (ts, r, rate) in enumerate(zip(times,rows,rates,strict=True)):
        assert ts == sorted(ts) and 0 <= r["sent"] < ts[0] <= ts[-1] <= batch["wall"]+1e-7
        assert r["read"]+r["reused"] == r["prompt"] and r["out"]+r["prompt"] <= 1048576
        assert not (r["file_lookups"] or r.get("ssd"))
        assert all(re.fullmatch("[a-f0-9]{64}", r[k]) for k in ("sha256","token_hash"))
        assert abs(batch["common_tps"][j]-rate) < .000501+rate*1.01e-7/max(1e-7,batch["common_s"])
        assert len(ts) == r["out"] and 0 < r["out"] <= batch["cap"]
        if key.startswith("scale"):
            assert r["finish"] == "length" and not r["reused"] and r["out"] == batch["cap"]
            assert n == int(key[5:]) and batch["cap"] == (512 if n >= 8 else 192)
            counts["scale_tokens"] += r["out"]
        if key in ("retrieval", "load128x1", "load1024x1"):
            assert [r["sha256"]] == manifest["load1x1" if key == "retrieval" else key]
            assert not r["reused"] and r["out"] == 16
        if key == "mixed" and j == 1 or key.startswith("resize"):
            assert [r["sha256"]] == manifest["load32x1"]
        if batch["marks"] and (key != "mixed" or j == 1):
            counts["marked"] += 1
            counts["correct"] += int(r["recall"] and not r["foreign"])
        counts["foreign"] += int(r.get("foreign", False))
        counts["requests"] += 1
        counts["tokens"] += r["out"]
    return start, sum(rates)


def matched(batches):
    """One shared duration, after a ten-second warm-up. Count whole bursts at the right edge."""
    lines = [[[round(t*HZ) for t in ts] for ts in b["times"]] for b in batches]
    bounds = [(max(t[0] for t in line),min(t[-1] for t in line)) for line in lines]
    stop = min(end-start for start,end in bounds)//HZ
    if stop <= 10:
        return
    for times, (start,end) in zip(lines,bounds,strict=True):
        total = sum(bisect_right(ts,start+stop*HZ)-bisect_right(ts,start+10*HZ) for ts in times)
        # The minimum count on (t,t+10s] is attained at the start or as a token leaves on the left.
        floor = min(bisect_right(ts,t+10*HZ)-bisect_right(ts,t) for ts in times
                    for t in [start]+[v for v in ts if start < v <= end-10*HZ])
        yield stop-10, total/(stop-10), floor/10, max(ts[-1] for ts in times)/HZ


def compare(arms, scaling_only=False):
    assert [a["name"] for a in arms] == ["compact","split","split","compact"]
    for a,b in ((arms[0],arms[3]),(arms[1],arms[2])):
        assert (a["flags"],a["argv"]) == (b["flags"],b["argv"])
    print("ABBA: compact  split  split  compact   |   mean compact / split    change")
    def show(title, entries):
        a,b,c,d = entries
        left, right = (a+d)/2, (b+c)/2
        print(f"{title:18}", " ".join(f"{x:8.3f}" for x in entries),
              f"   | {left:8.3f} / {right:8.3f}  {100*(left/right-1):+.2f}%")
    for key in [f"scale{n}" for n in WIDTHS]+([] if scaling_only else ["load128x1"]):
        batches = [a["batches"][key] for a in arms]
        assert len({tuple((r["sha256"],r["slot"],r["prompt"],r["reused"],r["out"]) for r in b["requests"])
                    for b in batches}) == 1
        points = [timing(b["times"]) for b in batches]
        if key == "load128x1":
            show("128K first (s)", [t for t,_ in points])
            continue
        show(key+" tok/s", [sum(r) for _,r in points])
        stats = list(matched(batches))
        if stats:
            duration = stats[0][0]
            show(f"  matched {duration}s", [v[1] for v in stats])
            show("  slowest 10s", [v[2] for v in stats])
            show("  last token (s)", [v[3] for v in stats])


def summarize(groups):
    print("CPU reference: top-1 matches (prefixes, chat endings), mean TV, mean KL in nats")
    for group, arms in groups.items():
        rows = [r for arm in arms for r in arm["heads"]["cpu"]]
        totals = [f"{sum(r[k]['matches'] for r in rows)}/{sum(r[k]['n'] for r in rows)}" for k in ("prefixes","chats")]
        print(f"{group:8}", *totals, *(f"{mean(r['prefixes'][k] for r in rows):.6f}" for k in ("tv","kl")))
        print("  top-1 changes from first pass:",
              [83-v["prefixes"]["matches"] for arm in arms for v in arm["heads"]["repeat"]])
    blocks = {k:a["blocks"] for k,group in groups.items() for a in group if "blocks" in a}
    for name, entries in blocks.items():
        print(name, f"2048 targets: NLL {mean(v['nll'] for v in entries):.6f},",
              f"PPL {math.exp(mean(v['nll'] for v in entries)):.5f}")
        for ref in entries[0]["against"]:
            key = ref.split("-",1)[1]
            diff = [v["nll"]-base["nll"] for v,base in zip(entries,blocks[key],strict=True)]
            print(" ",ref,"to",name, f"KL {mean(v['against'][ref]['kl'] for v in entries):.7f},",
                  f"matches {sum(v['against'][ref]['matches'] for v in entries)}/2048,",
                  f"paired NLL change {mean(diff):+.6f}, block SE {stdev(diff)/math.sqrt(len(diff)):.6f}")


def api(http, *, initial=False):
    assert http["ready"]["images"] and http["ready"]["context"] == 1048576
    assert http["auth"]["clients"] == 6 and len(http["aliases"]) == 6
    assert all(r["ok"] for r in http["aliases"])
    assert all(http[k]["end"] and http[k]["correct"] for k in ("openai","anthropic"))
    assert http["tools"]["called"] and http["tools"]["correct"]
    assert http["responses"]["done"] and http["responses"]["correct"]
    assert http["cancel"]["drained"] and http["retained"]["correct"]
    if initial:
        assert http["vision"]=={"error":"HTTPError","cause":"encoder reserve"}
        vision="vision failed (VRAM reserve)"
    else:
        for key in ("vision","vision_repeat"):
            assert len(http[key]) == 2 and all(r["correct"] for r in http[key])
        assert len({r["image"] for key in ("vision","vision_repeat") for r in http[key]})==4
        assert http["warm_text"]["end"] and http["warm_text"]["output"]==256
        for readings in [http["before_vision"],http["after_vision"],http["warm_text"]["cards"]]:
            assert len(readings)==2 and all(g[1]>=1024 and g[2]==250 for g in readings)
        vision="vision 4/4"
    assert http["cache"]["correct"] and http["cache"]["cached"] > 8192
    tasks = http["tasks"]
    assert len(tasks) == 24 and all("ok" in r for r in tasks.values())
    print("HTTP tasks",sum(r["ok"] for r in tasks.values()),"/",len(tasks),
          "tokens",sum(r["tokens"] for r in tasks.values()),vision,"cache reuse",http["cache"]["cached"])


def validate(record, *, partial=False):
    assert record["head"] == HEAD and record["stock"] == BASE
    assert record["tree"] == "c1bb53af3f506a24eba4d6b33dd387a706861261"
    assert record["profile"] == "bc1ba1f1d041fb3c155010b733fbcefb23c0cba9c50c0dc9d9500ac806bc16a3"
    assert record["reference"] == "df9ef4fb5fedcbe727c62e19bbd55e538f18ffe661d552a90a861a9efc5923d6"
    assert tuple(record["order"]) == (ORDER[:len(record["order"])] if partial else ORDER)
    probe_checks(record["fixtures"])
    groups, counts, previous = {}, Counter(), -1
    assert len(record["arms"]) == len(record["order"])
    for i,name in enumerate(record["order"],1):
        label = f"{i}-{name}"
        arm = record["arms"][label]
        groups.setdefault(name,[]).append(arm)
        assert arm["name"] == name and arm["exe"] == CONTROL.get(name,BIN)
        args = arm["argv"]
        assert args[args.index("--pool-workers")+1] == "22" and args[args.index("--spec")+1] == "8"
        mode = "split" if name in ("stock","split") else "tensor"
        assert args[args.index("--gpu-mode")+1] == mode
        if name == "compact":
            for k,v in {"BUSY_AT":8,"BUSY_ROWS":1,"BUSY_FETCH":16,"BUSY_LINK":36,"COMPACT":1,
                        "DELTA":1,"WIDE_DECODE":255,"WRITER_INDEX":7,"ADAPT":1}.items():
                assert arm["flags"]["BASALT_DS41_TP_"+k] == str(v)
            assert arm["placement"]["temporary"]
        if name == "fixed":
            assert arm["flags"]["BASALT_DS41_TP_ADAPT"] == "0"
            assert all(v["identical"]==83 for v in arm["heads"]["repeat"])
        if name == "stock":
            assert not arm["flags"]
        quality(arm)
        assert ("blocks" in arm) == (i in (1,2,4,5))
        assert ("native" in arm) == (i==7)
        sequence = ["prime","scale1"] + ([f"scale{n}" for n in WIDTHS[1:]] if name in ("compact","split") else [])
        sequence += ["codes","retrieval"]+([] if name=="fixed" else ["load128x1"])
        if name in ("compact","split"):
            sequence.append("mixed")
        if i == 7:
            sequence += ["load1024x1","resize_seed"]+[f"resize{j}" for j in range(5)]
        assert set(arm["batches"]) == set(sequence), label
        for key in sequence:
            batch = arm["batches"][key]
            assert batch["start_s"] > previous
            previous = batch["start_s"]+batch["wall"]
            first, _ = check_batch(key,batch,record["manifest"],counts)
            if key == "load1024x1":
                print("1,046,528-token first (s)",first)
        if "native" in arm:
            rows = arm["native"]
            assert [v["mib"] for v in rows] == [8192,16384,65536,8192,None]
            assert [v["refused"] for v in rows] == [False,False,True,False,False]
            assert all(v["recall"] and v["reused"]>32512 for v in rows)
            assert all(min(v["free"]) >= (16384 if v["refused"] else v["mib"] or 0)-32 for v in rows)
            print("Memory changes, reused tokens:", [v["reused"] for v in rows])
    print(dict(counts))
    summarize(groups)
    if len(record["order"]) == len(ORDER):
        compare([record["arms"][f"{i}-{ORDER[i-1]}"] for i in range(4,8)])
    if not partial:
        assert counts["requests"]==322 and counts["batches"]==65 and counts["scale_tokens"]==79680
        assert counts["tokens"]==84656 and counts["marked"]==counts["correct"]==136 and counts["foreign"]==0
        assert counts["link_samples"]==2614 and not counts["link_errors"] and not counts["major_faults"]
        assert "http" in record
    if "http" in record:
        api(record["http"],initial=True)
    return counts


if __name__ == "__main__":
    from standard import verify
    record = data()
    validate(record)
    verify(record)
