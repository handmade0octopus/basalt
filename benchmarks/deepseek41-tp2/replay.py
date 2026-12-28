"""Generate and verify synthetic prompts, optionally run a single primary timing sequence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import random
import re
import subprocess
import threading
import time

from audit import ORDER, data, timing

FRESH = [(1, 1), (32, 1), (64, 1), (128, 1), (64, 2), (256, 1), (512, 1), (1024, 1)]
TASKS = (
    "a Python streaming statistics package for engine temperatures, including Welford variance",
    "a C++17 bounded queue with a single producer and a single consumer for telemetry",
    "a Rust parser for tagged sensor readings with units, timestamps and missing values",
    "an SQL schema and indexed queries for time series and detecting sensor dropouts",
    "a C99 fixed-size moving average for a microcontroller and its overflow checks",
    "a Go command line parser that merges files of time-stamped engine readings",
    "a JavaScript plot of a telemetry stream with adjustable sampling intervals",
    "a Python state machine for debouncing an intermittent coolant warning",
)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def csv(ids):
    return ",".join(map(str, ids)).encode()


def query(i):
    return (f"For telemetry bench {i + 1}, design and implement {TASKS[i % len(TASKS)]}. "
            "Give a complete, well explained implementation, examples, a detailed test suite and an explanation "
            "of complexity and corner cases. Write at least 1200 words.")


def project(i, turn):
    return (f"Independent telemetry project {i + 1}, task {turn}. "
            f"Implement {TASKS[(i+turn) % len(TASKS)]}. Write a detailed tutorial with at least "
            "5000 words. Include complete source code, worked examples, 40 individually explained tests, "
            "expected outputs, failure modes, complexity and performance. Begin with the implementation.")


def codes(i):
    return [str(613057 + i*293), str(845209 - i*391)]


def note(word, code):
    return f"\nINSPECTION NOTE: The {word} inspection code is {code}.\n\n"


def history(encode, i, medium):
    rng = random.Random(121426+i)
    ids = [0, 128803] + encode(f"Telemetry bench {i+1}. Keep the ALPHA and BRAVO inspection codes.\n")
    # Generate just the history prefix used by the measurement. Insert after complete text blocks.
    cut = 65536 if medium else 810000
    points = (11000, 49000, cut) if medium else (112000, cut)
    for j, at in enumerate(points):
        while len(ids) < at:
            ids.extend(encode("".join(
                f"t={rng.randrange(10000000)} rpm={rng.randrange(600, 7400)} oil={rng.randrange(60, 118)} "
                f"load={rng.randrange(10, 193)} sensor={rng.choice(('air', 'oxygen', 'fuel', 'inlet', 'exhaust'))}\n"
                for _ in range(128 if medium else 1024))))
        if at != cut:
            ids.extend(encode(note(("ALPHA", "BRAVO")[j], codes(i)[j])))
    if medium:
        tail = encode("\n\nEnd of data. First write the ALPHA and BRAVO inspection codes in that order as two "
                      "six-digit numbers on the first line. Then do the following task.\n"+query(i)) + [128804, 128822]
        return ids[:cut-len(tail)] + tail
    return ids[160000:cut]


def prepare(encode, record):
    src = [history(encode, i, False) for i in range(4)]
    prompts = {"prime": [csv([0, 128803] + encode(query(9)) + [128804, 128822])]}
    for batch, (k, n) in enumerate(FRESH):
        length = k*1024 - (2048 if k == 1024 else 0)
        key = f"load{k}x{n}"
        prompts[key] = []
        for i in range(n):
            front = [0, 128803] + encode(f"{100+batch*11+i} - logger {i+1}. Remember both inspection codes.\n")
            end = encode("\nEnd of data. Write the ALPHA and BRAVO inspection codes in that order "
                         "as two six-digit numbers on the first line. Then "+query(i)) + [128804, 128822]
            seq = src[(batch+i) % 4]
            start = (batch*43877 + i*11717) % len(seq)
            body = (seq[start:] + seq + seq)[:length]
            body[:len(front)] = front
            for word, val, at in zip(("ALPHA", "BRAVO"), codes(i), (length//6, length*4//5)):
                tokens = encode(note(word, val))
                body[at:at+len(tokens)] = tokens
            body[-len(end):] = end
            prompts[key].append(csv(body))
        assert list(map(sha, prompts[key])) == record["manifest"][key], key
    prompts["fixed_seed"] = []
    for i in range(2):
        base = history(encode, i, True)
        tail = encode("\nEnd of records. First give both ALPHA and BRAVO inspection codes in order "
                      "as six-digit numbers on a single line. Then "+project(i, 2)) + [128804, 128822]
        prompts["fixed_seed"].append(csv(base[:-len(tail)] + tail))
    assert list(map(sha, prompts["fixed_seed"])) == record["fixed"]
    for n in (1, 2, 4, 8, 12, 16):
        key = f"scale{n}"
        prompts[key] = [csv([0, 128803] + encode(f"{800+n*20+i} "+project(i, 5)) + [128804, 128822])
                        for i in range(n)]
    prompts["mixed"] = [csv([0, 128803] + encode("9901 "+project(0, 6)) + [128804, 128822]), prompts["load32x1"][0]]
    for key, seq in prompts.items():
        if key != "mixed" and not key.startswith("scale"):
            continue
        for name in ("tp2-joint.5", "split-front.6"):
            batch = record["arms"][name]["batches"][key]
            assert list(map(sha, seq)) == [r["sha256"] for r in batch["requests"]]
    return prompts


class Client:
    def __init__(self, proc, tok):
        self.proc, self.tok = proc, tok
        self.rx = queue.Queue()
        threading.Thread(target=self.read, daemon=True).start()
        while self.line()[1][0] != "READY":
            pass

    def read(self):
        for raw in self.proc.stdout:
            if raw.strip():
                self.rx.put((time.monotonic(), raw.decode().split()))
        self.rx.put((time.monotonic(), ["EOF"]))

    def line(self):
        stamp, row = self.rx.get(timeout=900)
        if row[0] in ("ERR", "EOF", "BWAIT", "YIELDED"):
            raise RuntimeError(row[0])
        return stamp, row

    def batch(self, key, prompts, cap, expected=None):
        n = len(prompts)
        commands = [(f"BGEN {j} {cap} temperature=0 "+("more=1 " if j+1 < n else "")).encode() + p + b"\n"
                    for j, p in enumerate(prompts)]
        ids, times, reused = [[] for _ in prompts], [[] for _ in prompts], []
        active = set()
        pending = 0

        def send():
            self.proc.stdin.write(commands[pending])
            self.proc.stdin.flush()

        t0 = time.monotonic()
        send()
        while pending < n or active:
            at, row = self.line()
            if row[0] in ("T", "BT"):
                slot, offset = (pending, 1) if row[0] == "T" else (int(row[1]), 2)
                tokens = list(map(int, row[offset:]))
                ids[slot].extend(tokens)
                times[slot].extend([at-t0]*len(tokens))
            elif row[0] == "DONE":
                reused.append(int(row[8]))
            elif row[0] == "BADM":
                assert int(row[1]) == pending and len(reused) == pending+1
                if int(row[2]):
                    active.add(pending)
                pending += 1
                if pending < n:
                    send()
            elif row[0] == "BDONE":
                active.remove(int(row[1]))
        assert all(len(seq) == cap for seq in ids)
        if expected is not None:
            assert reused == [r["reused"] for r in expected["requests"]], (key, reused)
            assert list(map(sha, prompts)) == [r["sha256"] for r in expected["requests"]], key
            if expected["marks"]:
                for i, seq in enumerate(ids):
                    nums = re.findall(r"(?<!\d)\d{6}(?!\d)", self.tok.decode(seq[:64]))
                    assert nums[:2] == codes(i)
                    assert not any(x in nums for j in range(16) if j != i for x in codes(j))
        first, rates = timing(times)
        print(json.dumps(dict(key=key, first_s=first, simultaneous=sum(rates), wall_s=at-t0,
                              reused=reused, times=times, outputs=[sha(str(x).encode()) for x in ids])), flush=True)
        return ids


def primary(args, record, tok, encode, prompts):
    arm = record["arms"][f"{ORDER[args.start-1]}.{args.start}"]
    mode = arm["mode"]
    profile = sha(args.profile.read_bytes())
    print(json.dumps({"mode": mode, "binary": sha(args.exe.read_bytes()), "profile": profile,
                      "same_initial_profile": profile == arm["profile"]}), flush=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("BASALT_")}
    env.update(CUDA_VISIBLE_DEVICES="0,1", CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_CACHE_DISABLE="1",
               LC_ALL="C", **arm["flags"])
    command = [str(args.exe.resolve()), "--serve", "--model", str(args.pack.resolve()), "--gpu", "0,1",
               "--gpu-mode", mode, "--max-context", "1048576", "--max-running", "16", "--kv", "fp8",
               "--ple-io", "ram", "--expert-profile", str(args.profile.resolve()), "--pool-workers",
               "30" if mode == "tensor" else "22", "--ram-reserve-mib", "12288", "--vram-reserve-mib", "1024",
               "--prompt-cache", "6", "--spec", "8"]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
    try:
        client = Client(proc, tok)
        client.batch("prime", prompts["prime"], 32)
        batches = arm["batches"]
        for key, batch in sorted(batches.items(), key=lambda x: x[1]["start_s"]):
            if key.startswith("load"):
                replies = client.batch(key, prompts[key], 16, batch)
                if key == "load64x2":
                    more = [p + b"," + csv(reply+[1, 128803]+encode(project(i, 2))+[128804, 128822])
                            for i, (p, reply) in enumerate(zip(prompts[key], replies))]
                    follow = batches["write64x2"]
                    if list(map(sha, more)) != [r["sha256"] for r in follow["requests"]]:
                        raise ValueError("different 64K answer; continuation inputs no longer match")
                    client.batch("write64x2", more, follow["cap"], follow)
            elif key in ("fixed_seed", "fixed2048", "cached1m"):
                group = "load1024x1" if key == "cached1m" else "fixed_seed"
                client.batch(key, prompts[group], batch["cap"], batch)
        proc.stdin.write(b"QUIT\n")
        proc.stdin.flush()
        if proc.wait(timeout=120):
            raise RuntimeError("engine exited with an error")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def main():
    from tokenizers import Tokenizer
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tokenizer", type=Path)
    cli.add_argument("--start", type=int, choices=range(1, 7))
    for name in ("exe", "pack", "profile"):
        cli.add_argument("--"+name, type=Path)
    args = cli.parse_args()
    record = data()
    tok = Tokenizer.from_file(str(args.tokenizer))
    assert tok.get_vocab_size() == 129280

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    prompts = prepare(encode, record)
    print(json.dumps({"verified": "fresh, fixed, scale and mixed prompts"}), flush=True)
    if args.start:
        if not all((args.exe, args.pack, args.profile)):
            cli.error("--start also requires --exe, --pack and --profile")
        primary(args, record, tok, encode, prompts)


if __name__ == "__main__":
    main()
