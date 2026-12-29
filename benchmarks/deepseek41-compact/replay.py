"""Regenerate public inputs and replay one fresh engine start or the manual GPU probes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import random
import re
import subprocess
import tempfile
import threading
import time

if __package__:
    from .audit import HERE, ORDER, WIDTHS, data, timing
else:
    from audit import HERE, ORDER, WIDTHS, data, timing


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def csv(ids):
    return ",".join(map(str,ids)).encode("ascii")


def codes(i):
    return [str(613057+293*i), str(845209-391*i)]


def prepare(encode, record):
    """Recreate the same slices from the original eight-batch generator."""
    text = json.loads((HERE/"prompts.json").read_text(encoding="utf8"))
    def chat(question):
        return csv([0,128803]+encode(question)+[128804,128822])
    prompts = {"prime":[chat(text["prime"])], "codes":[chat(q) for q in text["codes"]]}
    for n in WIDTHS:
        prompts[f"scale{n}"] = [chat(f"{800+n*20+i} "+question) for i,question in enumerate(text["writers"][:n])]
    sources = {}
    for batch,k in ((0,1),(1,32),(3,128),(7,1024)):
        i = batch%4
        if i not in sources:
            rng = random.Random(121426+i)
            ids = [0,128803]+encode(f"Telemetry bench {i+1}. Keep the ALPHA and BRAVO inspection codes.\n")
            for cut in (112000,810000):
                while len(ids)<cut:
                    ids.extend(encode("".join(
                        f"t={rng.randrange(10000000)} rpm={rng.randrange(600,7400)} oil={rng.randrange(60,118)} "
                        f"load={rng.randrange(10,193)} sensor={rng.choice(('air','oxygen','fuel','inlet','exhaust'))}\n"
                        for _ in range(1024))))
                if cut == 112000:
                    ids.extend(encode(f"\nINSPECTION NOTE: The ALPHA inspection code is {codes(i)[0]}.\n\n"))
            sources[i] = ids[160000:810000]
        seq = sources[i]
        length = k*1024-(2048 if k == 1024 else 0)
        start = batch*43877%len(seq)
        body = (seq[start:]+seq+seq)[:length]
        front = [0,128803]+encode(f"{100+batch*11} - logger 1. Remember both inspection codes.\n")
        body[:len(front)] = front
        for tag, code, at in zip(("ALPHA","BRAVO"),codes(0),(length//6,length*4//5)):
            note = encode(f"\nINSPECTION NOTE: The {tag} inspection code is {code}.\n\n")
            body[at:at+len(note)] = note
        end = encode(text["end"])+[128804,128822]
        body[-len(end):] = end
        key = f"load{k}x1"
        prompts[key] = [csv(body)]
        assert list(map(sha,prompts[key])) == record["manifest"][key]
    prompts["retrieval"] = prompts["load1x1"]
    prompts["mixed"] = [chat(text["mixed"]), prompts["load32x1"][0]]
    for arm in record["arms"].values():
        for key, batch in arm["batches"].items():
            inputs = prompts["load32x1" if key.startswith("resize") else key]
            assert list(map(sha,inputs)) == [r["sha256"] for r in batch["requests"]], key
    chats = text["reference"]
    for q, ids in chats:
        assert encode(q) == ids
    prompts["reference"] = [[0,128803]+ids+[128804,128822] for _,ids in chats]
    return prompts


class Reader:
    def __init__(self, proc, tok):
        self.proc, self.tok = proc,tok
        self.events = queue.Queue()
        threading.Thread(target=self.read,daemon=True).start()
        while self.line()[1][0] != "READY":
            pass

    def read(self):
        for line in self.proc.stdout:
            if line.strip():
                self.events.put((time.monotonic(),line.decode().split()))
        self.events.put((time.monotonic(),["EOF"]))

    def line(self):
        when, row = self.events.get(timeout=900)
        if row[0] in ("ERR","EOF","BWAIT","YIELDED"):
            raise RuntimeError(" ".join(row[:10]))
        return when,row

    def send(self, command):
        self.proc.stdin.write(command+b"\n")
        self.proc.stdin.flush()

    def batch(self, key, prompts, batch):
        n, cap = len(prompts), batch["cap"]
        slots = [r["slot"] for r in batch["requests"]]
        ids, times = [[] for _ in prompts],[[] for _ in prompts]
        commands = [(f"BGEN {slots[j]} {cap} temperature=0 "+("more=1 " if j+1<n else "")).encode()+p
                    for j,p in enumerate(prompts)]
        reused, active, pending = [],set(),0
        dispatch = time.time()
        t0 = time.monotonic()
        self.send(commands[0])
        while pending < n or active:
            at, row = self.line()
            if row[0] in ("T","BT"):
                j,offset = (pending,1) if row[0]=="T" else (slots.index(int(row[1])),2)
                assert j < n and (j==pending or slots[j] in active)
                burst = list(map(int,row[offset:]))
                ids[j].extend(burst)
                times[j].extend([at-t0]*len(burst))
            elif row[0]=="DONE":
                assert int(row[2]) == batch["requests"][pending]["prompt"] and int(row[12])==0
                reused.append(int(row[8]))
            elif row[0]=="BADM":
                assert int(row[1]) == slots[pending] and len(reused) == pending+1
                if int(row[2]):
                    active.add(slots[pending])
                pending += 1
                if pending < n:
                    self.send(commands[pending])
            elif row[0]=="BDONE":
                assert int(row[2]) == len(ids[slots.index(int(row[1]))]) and int(row[11])==0
                active.remove(int(row[1]))
        assert reused == [r["reused"] for r in batch["requests"]]
        assert all(0 < len(s) <= cap and all(0 <= token < 129280 for token in s) for s in ids)
        if key.startswith(("scale","load")) or key == "retrieval":
            assert all(len(s)==cap for s in ids)
        recalls = []
        if batch["marks"]:
            for j, seq in enumerate(ids):
                if key=="mixed" and j==0:
                    continue
                nums = re.findall(r"(?<!\d)\d{6}(?!\d)",self.tok.decode(seq[:64]))
                want = codes(slots[j])[:batch["marks"]]
                foreign = any(c in nums for other in range(16) if other!=slots[j] for c in codes(other))
                recalls.append(not foreign and nums[:len(want)] == want)
        first, rates = timing(times)
        print(json.dumps(dict(key=key,dispatch=dispatch,first_s=first,simultaneous=sum(rates),wall_s=at-t0,reused=reused,
                              times=times,outputs=[sha(str(x).encode()) for x in ids],recall=recalls)),flush=True)
        assert all(recalls)

    def score(self, prompts, path, output):
        import numpy as np
        dtype = np.dtype([("position","<i8"),("target","<i4"),("logp","<f4",(129280,))])
        passes = []
        for _ in range(3):
            seen = {}
            for prompt in prompts:
                at = path.stat().st_size
                self.send(b"GEN 1 temperature=0 score=0 score_top=0 ppl_t=1 "+csv(prompt+[13]))
                while self.line()[1][0] != "DONE":
                    pass
                assert path.stat().st_size == at+len(prompt)*dtype.itemsize
                rows = np.fromfile(path,dtype=dtype,count=len(prompt),offset=at)
                assert np.array_equal(rows["target"],prompt[1:]+[13])
                assert np.array_equal(rows["position"],np.arange(len(prompt)))
                for j, row in enumerate(rows):
                    seen.setdefault(tuple(prompt[:j+1]),row["logp"])
            assert len(seen)==83
            values = np.stack(list(seen.values())).astype(np.float64)
            normalizer = np.log(np.exp(values).sum(axis=1,keepdims=True))
            assert np.isfinite(values).all() and abs(normalizer).max()<5e-5
            passes.append(values-normalizer)
        print(json.dumps(dict(score_hashes=[sha(v.tobytes()) for v in passes],
                              repeat_top1=[int((p.argmax(1)==passes[0].argmax(1)).sum()) for p in passes[1:]])))
        if output:
            with output.open("xb") as stream:
                np.save(stream,np.stack(passes),allow_pickle=False)


def environment(flags):
    env = {k:v for k,v in os.environ.items() if not k.startswith("BASALT_")}
    assert all(re.fullmatch("BASALT_DS41_[A-Z0-9_]+",k) and v.isdecimal() for k,v in flags.items())
    return dict(env, **flags) | dict(CUDA_VISIBLE_DEVICES="0,1", CUDA_DEVICE_ORDER="PCI_BUS_ID",
                                     CUDA_CACHE_DISABLE="1", LC_ALL="C")


def probes(args, record):
    for name, row in sorted(record["fixtures"].items()):
        assert re.fullmatch(r"(?:ds41_(?:tp_)?[a-z_]+_parity|peer_reassign_test)", name)
        if name=="peer_reassign_test":
            continue  # the archived peer allocation probe used the separate stock checkout
        pack = name.startswith("ds41_tp_") and name != "ds41_tp_index_parity"
        binary = args.probes.resolve()/name
        subprocess.run([binary,*([args.pack.resolve()] if pack else [])],env=environment(row["env"]),check=True)


def run(args, record, tok, prompts):
    arm = record["arms"][f"{args.start}-{ORDER[args.start-1]}"]
    profile = sha(args.profile.read_bytes())
    assert args.pack.stat().st_size == 444791641178, "use the text pack"
    print(json.dumps(dict(name=arm["name"],profile=profile,same_profile=profile==record["profile"],
                          settings=sha(json.dumps([arm["argv"],arm["flags"]],sort_keys=True).encode()),
                          executable=sha(args.exe.read_bytes()))),flush=True)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/"scores"
        path.touch()
        subs = {"$PACK":str(args.pack.resolve()),"$PROFILE":str(args.profile.resolve()),"$SCORES":str(path)}
        cmd = [str(args.exe.resolve())]+[subs.get(x,x) for x in arm["argv"]]
        proc = subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=environment(arm["flags"]))
        try:
            client = Reader(proc,tok)
            for key,batch in sorted(arm["batches"].items(),key=lambda x:x[1]["start_s"]):
                if key.startswith("resize"):
                    continue
                if key=="mixed" and "blocks" in arm:
                    print(json.dumps({"omitted":"private block scores before mixed load"}),flush=True)
                client.batch(key,prompts[key],batch)
                if args.scaling_only and key=="scale16":
                    break
                if key == ("retrieval" if arm["name"]=="fixed" else "load128x1"):
                    client.score(prompts["reference"],path,args.scores)
            if args.sample:
                if __package__:
                    from .sample import score
                else:
                    from sample import score
                score(client,path,*args.sample)
            client.send(b"QUIT")
            if proc.wait(timeout=120):
                raise RuntimeError("engine failed")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tokenizer",type=Path,nargs="?")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--start",type=int,choices=range(1,8))
    mode.add_argument("--probes",type=Path,help="build directory with manual native probe binaries")
    for key in ("pack","exe","profile","scores"):
        cli.add_argument("--"+key,type=Path)
    cli.add_argument("--sample",nargs=2,type=Path,metavar=("PREFILL_IDS","OUTPUT"),
                     help="after timing, write 2,048 full-vocabulary rows for sample.py (1.06 GB)")
    cli.add_argument("--scaling-only",action="store_true",help="stop after the 16-writer batch")
    args = cli.parse_args()
    record = data()
    if args.probes:
        if not args.pack:
            cli.error("--probes requires --pack")
        return probes(args,record)
    if not args.tokenizer:
        cli.error("supply a local tokenizer.json")
    if args.start and not all((args.exe,args.pack,args.profile)):
        cli.error("--start requires --exe, --pack and --profile")
    if (args.sample or args.scores) and not args.start:
        cli.error("--sample and --scores require --start")
    if args.scaling_only and (args.start not in (4,5,6,7) or args.scores or args.sample):
        cli.error("--scaling-only requires --start 4-7 without score exports")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(args.tokenizer))
    assert tok.get_vocab_size()==129280
    prompts = prepare(lambda s:tok.encode(s,add_special_tokens=False).ids,record)
    print(json.dumps({"verified":"all recorded public prompt hashes and 16 chat tokenizations"}),flush=True)
    if args.start:
        run(args,record,tok,prompts)


if __name__=="__main__":
    main()
