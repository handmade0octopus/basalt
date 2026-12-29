"""Audit the second window, or replay a single basalt-bench start with a local build."""
import argparse
from contextlib import redirect_stdout
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

if __package__:
    from .audit import HERE, BASE, CONTROL, api, compare, data, probe_checks, timing
    from .replay import environment
else:
    from audit import HERE, BASE, CONTROL, api, compare, data, probe_checks, timing
    from replay import environment

HEAD = "bd0fe72aae66057437726b4ea5fec50cf3335b4b"
TREE = "d13fe00536c35d0a878a710d89bc43beb8e51c35"
ORDER = ("compact","stock","stock","compact")
TESTS = ("tg conv","tg struct","tg prose","pp16384","pp131072")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_sample(s):
    assert s["fixture"] == "e9cbdd21ecfdba0b81e4c9dad5cfa127034379e42a615d6e0b93960b54ba2470"
    rows, stats = s["blocks"], s["summary"]
    assert [v["index"] for v in rows] == list(range(32))
    assert all(0 <= r["matches"] <= 64 and r["kl"] >= -1e-10 for r in rows)
    delta = [r["candidate"]-r["baseline"] for r in rows]
    assert stats["targets"]==2048 and stats["matches"]==sum(r["matches"] for r in rows)
    for key,value in {
        "nll_delta":mean(delta),"block_se":stdev(delta)/math.sqrt(32),
        "kl":mean(r["kl"] for r in rows),"ppl_ratio":math.exp(mean(delta)),
        "candidate_ppl":math.exp(mean(r["candidate"] for r in rows)),
        "baseline_ppl":math.exp(mean(r["baseline"] for r in rows))
    }.items():
        assert math.isclose(value,stats[key],abs_tol=1e-12)
    print("Public prefill fixture, stock to compact:",stats)
    print("Higher compact NLL on",sum(d>0 for d in delta),"of",len(delta),"slices")
    if sum(delta)>0:
        print(f"Largest increase: slice {delta.index(max(delta))}, {100*max(delta)/sum(delta):.2f}% of net increase")
        print(f"NLL change omitting that slice: {(sum(delta)-max(delta))/(len(delta)-1):+.6f} nats/token")


def results(rows):
    for r in rows:
        assert r["repetition"]==1
        if r["test"].startswith("tg "):
            assert r["tokens"] > 0 and r["drafted"] >= r["accepted"] >= 0
            assert math.isclose(r["tok_s"],1000*r["tokens"]/r["decode_ms"],rel_tol=2e-5)
            if "windows" in r:
                assert math.isclose(r["ms_per_window"],r["decode_ms"]/r["windows"],rel_tol=2e-5)
                assert math.isclose(r["passes_per_s"],1000/r["ms_per_window"],rel_tol=2e-5)
        else:
            assert r["first_token_s"] > 0 and r["reused_tokens"]==0
            # The upstream depth scales only the 15,410-token body; the wrapper and nonce are fixed.
            assert int(r["test"][2:])==r["depth_tokens"]
            assert r["prompt_tokens"]==25 + 15410*(r["depth_tokens"]//16384)


def changes(starts):
    """Before/after percentages use the means of the recorded, unrounded input fields."""
    assert tuple(row["arm"] for row in starts)==ORDER
    for i,test in enumerate(TESTS):
        trials = [row["results"][i] for row in starts]
        assert all(r["test"]==test for r in trials)
        seconds = test.startswith("pp")
        field = "first_token_s" if seconds else "tok_s"
        a,b,c,d = [r[field] for r in trials]
        before, after = (b+c)/2, (a+d)/2
        same_direction = (a<b and d<c) if seconds else (a>b and d>c)
        yield test,before,after,100*(after/before-1),same_direction


def check_http(record, extra):
    assert set(extra["http"])==set(ORDER)
    assert len({v["bridge"] for v in extra["http"].values()})==1
    assert extra["server_sources"]=="38768fbbbbc7147d8a515b74975210e337c015d05c16c2cb5e8081f8653fe583"
    assert extra["vision"]=="22fac260c90f56b49f7395c53a039670e18c8add620fbc295419919d8aacf346"
    # Compare the PNG bytes used on the test host. Other zlib versions can encode the same pixels differently.
    images = {
        "vision":["6d28eccd061faa26adf99ba6594e1052fa8cfe8395d1bf70608fae953ed83019",
                  "f8d768462efbd28135f63c32b85ed593a1cf17ebe0deaf274c11944e6ff0cda9"],
        "vision_repeat":["cf435f47eb1660e7980ab33874199c49a300f7990ff1030c16c1f88b2fe81a20",
                         "122602bbc18e3be7674693c936c71ebc9aa16321bd6d8039bb1cd3990433d940"]
    }
    expected = {"stock":(CONTROL["stock"],15216,12939),"compact":(extra["executable"],15374,13359)}
    for label,(exe,tokens,reasoning) in expected.items():
        v = extra["http"][label]
        assert v["safe_path"] and v["engine"]==exe
        assert v["responses_py"]=="79c71a3e6d266f8a7e43174604cebd88b8f6d0b959c9df0ed934823780e4e280"
        assert v["http_exit"]["code"]==0 and v["ready"]["effort"]=="max"
        assert v["auth"]["denied"]==25 and v["auth"]["resize_denied"]==12
        for key,pins in images.items():
            assert isinstance(v[key],list) and [r["image"] for r in v[key]]==pins, (label,key)
        assert (v["cache"]["cached"],v["cache"]["input"])==(10069,10084)
        assert set(v["tasks"])==set(record["http"]["tasks"])
        tasks = v["tasks"].values()
        assert all(r["ok"] and r["finish"]=="stop" for r in tasks)
        assert sum(r["tokens"] for r in tasks)==tokens and sum(r["reasoning"] for r in tasks)==reasoning
        print(label,end=" ")
        api(v)


def host_summary(rows, board):
    """Time-weighted package power and activity within full ten-second delivery intervals."""
    intervals = [sample for row in rows for sample in row["host"]]
    elapsed = sum(s["seconds"] for s in intervals)
    assert elapsed>0 and all(8<=s["samples"]<=11 for s in intervals)
    assert all(len(pair)==2 and min(pair)>=0 for s in intervals for pair in s["ticks"])
    package = sum(s["energy_uj"] for s in intervals)/elapsed/1e6
    cpu,guest = [sum(ticks[i] for s in intervals for ticks in s["ticks"])/elapsed/100 for i in (0,1)]
    assert 0<package<600 and 0<=guest<=cpu<=65
    readings = [s for s in board if len(s)==13 and any(
        row["start_s"]<=s[0]<row["start_s"]+row["wall_s"] for row in rows)]
    assert readings
    print(f"  {len(intervals)} intervals: package {package:.1f} W, busy logical CPUs {cpu:.2f}, "
          f"including guests {guest:.2f}; sampled peak CPU {max(r[3] for r in readings)} C, "
          f"DIMM {max(max(r[5:]) for r in readings)} C")
    return package,cpu,guest,max(r[3] for r in readings),max(max(r[5:]) for r in readings)


def replay_totals(extra):
    public = extra["public"]
    calls = [r for label in extra["play_order"] for r in public[label] if "key" in r]
    totals = (len(calls),sum(len(r["times"]) for r in calls),
              sum(len(ts) for r in calls for ts in r["times"]),sum(len(r["recall"]) for r in calls))
    assert totals == (37,216,80640,37) and all(all(r["recall"]) for r in calls)
    busy = [r for r in calls if r["key"] in ("scale8","scale12","scale16")]
    assert len(busy)==12 and sum(len(r["host"]) for r in busy)==41
    assert sum(r["hardware"]["link_samples"] for r in busy)==1155
    for r in busy:
        hw = r["hardware"]
        assert all(hw[k]==0 for k in ("link_errors","major_faults","read_bytes","memory_pressure_us","io_pressure_us"))
        assert len(hw["pcie"])==len(hw["cards"])==2
    print("Public replay: batches, requests, tokens, marked answers:",*totals)
    print("16 writers, both GPUs: W and receive traffic in million kB/s")
    for r in busy:
        if r["key"]=="scale16":
            hw = r["hardware"]
            print(f"  {sum(g[3] for g in hw['cards']):.2f} W, {sum(g[0] for g in hw['pcie'])/1e6:.2f}")
    return totals


def verify(record, extra=None, *, partial=False):
    if extra is None:
        assert "  standard.json.gz" in (HERE/"SHA256SUMS").read_text()
        extra = json.loads(gzip.decompress((HERE/"standard.json.gz").read_bytes()))
    assert extra["head"]==HEAD and extra["tree"]==TREE and extra["stock"]==BASE
    assert extra["executable"]=="332390cac2d5df2b16eedd4899ff44978cb918c2064d2d6fb8a29ebbbb2ea085"
    assert extra["bench"]=="4334b38bd471de005ae933eae9983c8af880bad0fff913e3123f546de25ea13c"
    assert extra["profile"]==record["profile"]
    assert extra["fixtures"]=={
        "conv.ids":"3a1936bc192f5ea182411e3ed7225b86eedda042af68db137ae131641d8e32d6",
        "struct.ids":"dfbc1b254c016a356f2b23c1718772e1844d7c42715ad8a391cf4ef4a8c5aa4a",
        "prose.ids":"bd33d16da4fe3cfc5545da76379091acc3a2e8fc9c3a33b58aed32b436ac086c",
        "prefill.ids":"e9cbdd21ecfdba0b81e4c9dad5cfa127034379e42a615d6e0b93960b54ba2470"
    }
    for name in ("audit.py","replay.py","sample.py","distance.py","image_check.py"):
        assert digest(HERE/name)==extra["replay_files"][name]
    if not partial or "manual" in extra:
        for name in ("ds41_tp_pair_parity","ds41_tp_shard_parity"):
            assert extra["manual"][name]["result"]==record["fixtures"][name]["result"]
        probe_checks(extra["manual"],followup=True)
    starts = extra["starts"]
    standalone = HERE/"basalt-bench.json"
    assert digest(standalone)=="e994737a868690192c80a8198fe10fab28f120b939336d340d1f7d4fa2414456"
    published = json.loads(standalone.read_bytes())
    assert all(extra[k]==published[k] for k in ("head","stock","tree","bench","executable","profile","fixtures"))
    assert starts==published["starts"][:len(starts)]
    engines = {"compact":extra["executable"],"stock":CONTROL["stock"]}
    presets = {name:record["arms"][label] for name,label in (("compact","4-compact"),("stock","1-stock"))}
    for i,row in enumerate(starts):
        name = ORDER[i]
        assert row["arm"]==name and row["exe"]==engines[name]
        assert row["flags"]==presets[name]["flags"]
        assert [gpu["power_limit_w"] for gpu in row["gpus"]]==[250,250]
        assert not row["lossy"] and row["info"]["expert_slots"]==("4320" if name=="compact" else "5620")
        assert row["info"]["batch_slots"]=="16" and row["info"]["spec"]=="8"
        assert row["links"][0]["last_below_gen4_s"] is None and row["links"][1]["last_below_gen4_s"]<78
        assert all(x["widths"]==[16] and x["max_replays"]==0 for x in row["links"])
        assert all(sum(x["generation_counts"].values())==row["hardware"]["link_samples"] for x in row["links"])
        assert sum(sum(x["generation_counts"][k] for k in "123") for x in row["links"])==row["hardware"]["link_errors"]
        assert row["seed"]=="1214" and row["repetitions"]==1
        assert [r["test"] for r in row["results"]]==list(TESTS)
        assert row["info"]["quant"]=="IQ3_XXS" and row["info"]["spill_experts"]=="0"
        if i:
            assert row["start_s"]>=starts[i-1]["start_s"]+starts[i-1]["seconds"]-1e-6
        args = row["argv"]
        assert args[:12] == ["--engine","$ENGINE","--fixtures","$FIXTURES","-o","json","-t","conv,struct,prose",
                              "-p","16384,131072","--seed","1214"]
        assert args[12:] == presets[name]["argv"][1:-2]
        actual = row["engine_args"]
        for k,v in zip(args[12::2],args[13::2],strict=True):
            assert actual[actual.index(k)+1] == v
        results(row["results"])
    if len(starts)==4:
        print("basalt-bench: compact, stock, stock, compact | mean compact / stock")
        for i,name in enumerate(TESTS):
            trial = [v["results"][i] for v in starts]
            fields = ["tokens","tok_s","ms_per_window","passes_per_s","acceptance_pct"] if i<3 else ["first_token_s"]
            for field in fields:
                if any(field not in r for r in trial):
                    print(name,field,"unavailable")
                    continue
                a,b,c,d = [r[field] for r in trial]
                print(f"{name:10} {field:14}",*(f"{x:8.3f}" for x in (a,b,c,d)),f"| {(a+d)/2:.3f} / {(b+c)/2:.3f}")
        print("Stock to compact: two starts each; lower is better for first-token time")
        for test,before,after,delta,won_both in changes(starts):
            units = "s" if test.startswith("pp") else "tok/s"
            print(f"{test:10} {before:.3f} to {after:.3f} {units} ({delta:+.2f}%), both orders favored compact: {won_both}")
    if partial:
        return
    assert len(starts)==4
    assert extra["order"]==["bench-"+a for a in ORDER]+["api-stock","api-compact","public-sample"]
    assert set(extra["telemetry"])=={"usage","faults","links","host","board"}
    assert len(extra["board"])==251
    assert all(len(s)==13 and (s[2] is None or 0<s[2]<600) and all(0<=t<=125 for t in s[3:])
               for s in extra["board"])
    assert all(a[0]<b[0] for a,b in zip(extra["board"],extra["board"][1:]))
    check_http(record,extra)
    public = extra["public"]
    assert extra["play_order"]==["1-stock","4-compact","5-split","6-split","7-compact"]
    repeated = []
    previous = starts[-1]["start_s"]+starts[-1]["seconds"]
    for label in extra["play_order"]:
        arm = record["arms"][label]
        name = arm["name"]
        transcript = public[label]
        meta = transcript[1]
        assert meta["name"]==name and meta["same_profile"] and meta["profile"]==record["profile"]
        assert meta["executable"]==engines.get(name,engines["compact"])
        settings = json.dumps([arm["argv"],arm["flags"]],sort_keys=True).encode()
        assert meta["settings"]==hashlib.sha256(settings).hexdigest()
        assert meta["start_s"] >= previous-1e-6
        assert transcript[0]=={"verified":"all recorded public prompt hashes and 16 chat tokenizations"}
        previous = meta["start_s"]+meta["seconds"]
        calls = [r for r in transcript if "key" in r]
        sequence = sorted(arm["batches"],key=lambda k:arm["batches"][k]["start_s"])
        assert [r["key"] for r in calls]==(sequence if label in ("1-stock","4-compact") else sequence[:7])
        current = {}
        at=meta["start_s"]
        for r in calls:
            batch = arm["batches"][r["key"]]
            first,rates = timing(r["times"])
            assert at-1e-6 <= r["start_s"] and r["start_s"]+r["wall_s"] <= previous+1e-6
            at = r["start_s"] + r["wall_s"]
            assert len(r["outputs"])==batch["n"] and all(len(pin)==64 and len(bytes.fromhex(pin))==32
                                                        for pin in r["outputs"])
            assert first==r["first_s"] and math.isclose(sum(rates),r["simultaneous"])
            assert r["reused"]==[v["reused"] for v in batch["requests"]] and all(r["recall"])
            assert len(r["times"])==batch["n"] and all(0<len(ts)<=batch["cap"] and
                                                       0<ts[0]<=ts[-1]<=r["wall_s"] and ts==sorted(ts)
                                                        for ts in r["times"])
            assert len(r["recall"])==(int(bool(batch["marks"]))*(1 if r["key"]=="mixed" else batch["n"]))
            if r["key"].startswith("scale"):
                assert all(len(ts)==batch["cap"] for ts in r["times"])
                current[r["key"]] = dict(requests=batch["requests"],times=r["times"])
                hw = r["hardware"]
                assert hw["link_samples"] and not hw["link_errors"] and not hw.get("major_faults",0)
                if batch["n"]>=8:
                    assert len(r["host"])==int((min(ts[-1] for ts in r["times"])-first)//10)
                    assert all(len(t["ticks"])==64 and 7<t["seconds"]<=10 for t in r["host"])
        if name != "stock":
            repeated.append(dict(name=name,flags=arm["flags"],argv=arm["argv"],batches=current))
        print(label,"replayed",len(calls),"batches,",sum(len(r["recall"]) for r in calls),"marked answers")
        if name!="stock":
            assert sum(len(ts) for r in current.values() for ts in r["times"])==19776
            print("  CPU pool (whole process):",meta["pool"][0][2],"GB/s")
            host_summary([r for r in calls if r["key"] in ("scale8","scale12","scale16")],extra["board"])
    replay_totals(extra)
    print("Repeat on",HEAD)
    compare(repeated,scaling_only=True)
    assert len(public["distance"])==3 and len(public["sample"])==1
    for label in ("1-stock","4-compact"):
        scores, = [v for v in public[label] if "score_hashes" in v]
        assert len(scores["score_hashes"])==3 and len(scores["repeat_top1"])==2
        assert all(0<=n<=83 for n in scores["repeat_top1"])
        print(label,"top-1 matches to first pass, out of 83:",*scores["repeat_top1"])
    repeat = [83]+scores["repeat_top1"]
    for i,row in enumerate(public["distance"]):
        assert row["pass_number"]==i+1
        for name,n in (("prefixes",83),("chats",16),("first_vs_current",83)):
            values = row[name]
            assert values["rows"]==n and 0<=values["identical"]<=values["same_top1"]<=n
            assert 0<=2*values["mean_tv"]**2<=values["mean_kl"]+1e-10
        assert row["first_vs_current"]["same_top1"]==repeat[i]
        print("Stock to compact pass",i+1,"top-1 matches, prefixes / chat ends:",
              row["prefixes"]["same_top1"],row["chats"]["same_top1"])
    audit_sample(public["sample"][0])
    return extra


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--start",type=int,choices=range(1,5))
    for param in ("bench","engine","pack","profile","fixtures"):
        cli.add_argument("--"+param,type=Path)
    args = cli.parse_args()
    with redirect_stdout(sys.stderr if args.start else sys.stdout):
        extra = verify(data())
    if not args.start:
        return
    if not all((args.bench,args.engine,args.pack,args.profile,args.fixtures)):
        cli.error("supply --bench, --engine, --pack, --profile and --fixtures")
    for name,pin in extra["fixtures"].items():
        assert Path(name).name==name and digest(args.fixtures/name)==pin
    row = extra["starts"][args.start-1]
    print("matching profile:",digest(args.profile)==extra["profile"],"engine:",digest(args.engine)==row["exe"],file=sys.stderr)
    replacements = {"$"+k.upper():str(getattr(args,k).resolve()) for k in ("engine","fixtures","pack","profile")}
    cmd = [args.bench.resolve()]+[replacements.get(a,a) for a in row["argv"]]
    subprocess.run(cmd,env=environment(row["flags"]),check=True)


if __name__=="__main__":
    main()
