# DeepSeek 1214: matched routed decode with MMQ prompts

Use this experiment to study how expert placement affects decode rounding on
two peer-accessible Ada GPUs. For maximum throughput on this fixture, the
earlier integer path was faster. For the matched FP16 path, dividing the
weighted misses by two improved paired decode in both run orders. Both
divisors retain the four-transfer cap and stage the packed weights by DMA.

The [candidate](https://github.com/handmade0octopus/basalt/commit/302c08ce2c074a22aba162ae1fab2e6bcabf67a4)
is the complete measured source on `bd0fe72aa`. It includes the decode
increment in [#138](https://github.com/FahadAlAlawi/Basalt-RTX40/pull/138)
and the attention, rank and softplus changes under review separately in
#139–141. The [control](https://github.com/handmade0octopus/basalt/commit/5a704c741e9c981c74f7edf2c13e4ac24d0cd474)
changes one expression in `tp_decode.cpp` to divide by three. These two
commits preserve the tested files for replay. The individual PRs have
different scopes and should be reviewed separately.

## Four fresh starts

Rates are tokens/s. Each input column gives **TTFT in seconds / fresh prefill
tokens/s**. The last column sums submission through final token across nine
batches, excluding startup, warmup and scoring.

| Start / divisor | Solo | Pair total | Sequence | 8K | 64K | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| 1 / 3 | 80.146 | 87.095 | 128.318 | 3.459 / 2401 | 12.962 / 5072 | 44.250 |
| 2 / 2 | 85.680 | 99.611 | 138.520 | 3.470 / 2394 | 12.951 / 5075 | 42.938 |
| 3 / 2 | 85.286 | 99.464 | 139.633 | 3.460 / 2401 | 12.971 / 5068 | 42.953 |
| 4 / 3 | 79.597 | 87.920 | 128.454 | 3.454 / 2405 | 13.005 / 5056 | 44.208 |

Paired throughput rose 14.4% and 13.1%. The read times were close. All
eleven timed output hashes and the warmup matched across starts. The
proposal counts differed, so the gain includes changes in drafting work.
All 16 fresh reads recovered both requested codes.

For context, these are the two earlier **single starts** on the same inputs.
The integer TP2 run included the three precision fixes on an earlier engine.
It is not a one-variable comparison to #138.

| Reference | Solo | Pair total | Sequence | 8K | 64K | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| Maya v1.2.45 | 66.52 | 64.85 | 81.48 | 3.626 / 2260 | 17.698 / 3703 | 56.15 |
| Earlier integer TP2 | 100.19 | 116.37 | 169.59 | 3.427 / 2427 | 13.047 / 5039 | 41.12 |

Maya used two slots, TP2, 22 threads, 8192 prompt chunks, DSpark at 0.65,
1M context and 1024 MiB reserve per GPU. The 192-token sequence matched
across engines. All six coding replies differed from Maya. In a separate
48-task HTTP run, both passed 48/48 (215.93 s combined candidate, 269.52 s
Maya). A previous 24-task run took 3.6% longer on the candidate despite
19 faster tasks. Generation lengths vary. These small checks do not
establish a general speed or answer-quality advantage.

## Checks and limits

After timing, starts 1 and 2 scored the same 32 public 65-token slices of
`data/bench/deepseek41/prefill.ids` at verification widths 1 and 8. Use
[`blocks`](https://github.com/handmade0octopus/basalt/blob/22add1ae5a20d99c59aede64d08abf2a30bd7961/benchmarks/deepseek41-compact/sample.py)
without adding BOS. All 2,048 full next-token vectors matched across widths
and divisors by digest, perplexity **6.22452** throughout. Maya scored
6.2326; the paired 95% interval for the relative difference spans roughly
−5.07% to +5.07%. The [earlier stock and compact runs](https://github.com/handmade0octopus/basalt/tree/22add1ae5a20d99c59aede64d08abf2a30bd7961/benchmarks/deepseek41-compact)
gave 6.37678 and 6.74586. Prior workloads, placement and arithmetic differ.
The new result does not isolate or close the original regression.

`ds41_tp_fp16_parity` matched 79,462,400 joined FP32 output elements
against CPU across 320 plans and 960 CPU groups. The test launches the
shards in turn. Attention and router fixtures passed; the router selected
the libstdc++ reference `11d46ab9fc3c2499`. All 144 projection cases met
their tolerances, including 106 changed Q8 codes in 22,747,392 shared
prompt values. End-to-end equality across placements is still open.
Separate pressure tests cleared 10 tok/s per writer over rolling ten-second
windows with four writers; three writers dipped below it at eight. The
later-start slowdown, STQ, non-P2P and Windows dual-Ada coverage remain open.

## Audit and replay

`python3 audit.py` uses only the standard library. It prints each binary
prefix, solo, paired and sequence rates, TTFT/prefill pairs at 1K, 8K, 32K
and 64K, then total seconds. Supply the **candidate** source root as the
argument to check the 25 file digests. `runs.json` contains numeric token
arrival times, engine counters, input and output hashes, score digests and
mean negative log likelihood per fragment. Full vectors are not distributed.
Decode counts tokens strictly after the latest first token through the
earliest last token, pooling tokens and seconds across like batches.
TTFT starts at native submission. Prefill uses the engine's `read_ms`.

Linux x86-64, EPYC 7452, two 48 GiB RTX 4090 D cards at 250 W per card,
CUDA 13.5, SM89. Use Flash 1214 UD-IQ3_XXS, lossless MXFP8 Engram, DSpark
and vision pack SHA-256 `22fac260c90f56b49f7395c53a039670e18c8add620fbc295419919d8aacf346`.
Initial ranking is fixed by `expert_profile` in `runs.json`, then adaptive.
Keep the same ranking for both builds; the measured profile is not
distributed. Substituting the bundled profile can change rates and scores.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=deepseek41 \
  -DBUILD_TESTING=ON -DBASALT_PYTHON_ENV=OFF
cmake --build build --target basalt ds41_tp_fp16_parity serving_session_test prefill_plan_test
build/ds41_tp_fp16_parity "$PACK"
build/serving_session_test
build/prefill_plan_test
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 CUDA_CACHE_DISABLE=1
export $(python3 -c 'import json; print(*[f"{k}={v}" for k,v in json.load(open("runs.json"))["switches"].items()])')
"$ENGINE" --serve --model "$PACK" --gpu 0,1 --gpu-mode tensor \
  --max-context 1048576 --max-running 8 --kv fp8 --ple-io ram \
  --expert-profile "$PROFILE" --pool-workers 22 --ram-reserve-mib 12288 \
  --vram-reserve-mib 1024 --prompt-cache 6 --spec 8
```

Use an independent build per revision. Run the shell example from the
source root with `runs.json` copied there, setting `ENGINE` to that build's
binary. Keep its `data/profiles/deepseek41-dspark-3x128.prof` alongside the
runtime data. For the first two starts add `--ppl-out "$SCORES"` with a
fresh file per process. Use the public [compact prompt generator and
native BGEN reader](https://github.com/handmade0octopus/basalt/blob/22add1ae5a20d99c59aede64d08abf2a30bd7961/benchmarks/deepseek41-compact/replay.py)
with the following fixture choices. `inputs` gives batch order, output caps,
input lengths and SHA-256 of comma-separated decimal token IDs without a
trailing newline. Use temperature zero and slots 0 then 1 for pairs.

* Use `prime` unchanged. Generate fresh reads with `(batch,k)` equal to
  `(0,1), (1,8), (2,32), (3,64)`. Keep the corresponding batch index even
  when the read is submitted later.
* Use `chat(f"{300+i} "+text["writers"][i])` for indices 0, (1,2), (3,4), 5
  in solo1, pair1, pair2, solo2 respectively.
* For `series`, use `chat("Write the integers 1 through 1000 in order, separated by commas and a single space. Start with 1, 2, 3, 4, 5 and continue. No title, commentary, line breaks or code fences.")`.
