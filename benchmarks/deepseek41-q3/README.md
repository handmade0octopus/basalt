# DeepSeek 1214: AVX2 expert unpacking and dense TP allocations

The CPU change raised four-writer decode from **109.77 to 114.54 tok/s**.
Packing the Q8_0 allocations freed **350 MiB on GPU 0 and 100 MiB on GPU 1**
at startup. The second change had a small, mixed effect on throughput.

| Trial and binary | Solo | Pair | Sequence | 2 × 512 | 4 × 512 | 4,288 tokens (s) | 64K TTFT (s) / prefill (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU control, H2 | 84.59 | 98.27 | 137.77 | 115.16 | 109.77 | 74.817 | 12.970 / 5,067 |
| CPU change, Q3_K | 87.44 | 103.68 | 140.40 | 120.78 | 114.54 | 73.147 | 12.965 / 5,070 |
| Allocation control, Q3_K | 86.50 | 104.06 | 140.42 | 119.50 | 114.48 | 73.238 | 12.964 / 5,071 |
| Packed Q3_K | 89.05 | 103.68 | 138.97 | 119.80 | 115.08 | 73.007 | 12.954 / 5,074 |

Each row averages two fresh starts. CPU order: Q3_K, H2, H2, Q3_K.
Allocation order: packed, Q3_K, four other experimental starts excluded
here, Q3_K, packed. The two original solo tasks favor packing; 16 additional
solo tasks averaged 76.21 vs 76.33 tok/s, with eight faster on each binary.
All 18 output hashes matched across the CPU trial and all 34 across the
allocation comparison, including priming. These samples cannot establish
general answer quality or a consistent speed gain from packing.

The matched CPU/GPU decode fixture checked 79,462,400 joined FP32 elements.
On the first two CPU starts, the score digests for 32 fragments × 64
targets matched at widths 1 and 8. Perplexity was 6.224522 throughout.
The 22-worker pool won all 72 paired measurements involving Q3_K.
For each layer, input count and job count, take the median of nine loops
per process, then the ratio of medians across four processes per binary.
The resulting speedups were 1.16–1.54×. Layer 6 is an unaffected control.

The measured allocation build requires TP heads and shared ownership.
Its two device allocations hold 3,999,662,080 and 2,495,610,880 bytes.
READY usage fell from 38,388 / 45,740 to 38,038 / 45,640 MiB in both
orders. The more general review patch also keeps the separate allocations
when either condition is false. The timings here apply to the measured
source only. Neither change resolves the earlier Windows, STQ, non-P2P
or late-admission questions.

## Replay

Run `python3 audit.py ../..` from this directory with Python 3.10+.
It checks the three changed source digests, recomputes the table from
per-token timestamps, checks reply and score hashes, and reduces the pool
records. The last column printed for allocation runs is the additional
solo rate. `runs.json` contains numeric data and digests. The pack,
ranking, full scores and generated text are excluded.

Use separate source trees for the [H2 control](https://github.com/handmade0octopus/basalt/commit/302c08ce2c074a22aba162ae1fab2e6bcabf67a4),
its next commit on this branch (Q3_K), and the following commit (packed).
Follow the [H2 build and input recipe](https://github.com/handmade0octopus/basalt/tree/dbc234055edf273602fda670d49c8676e63f5d90/benchmarks/deepseek41-h2)
with this `runs.json`, **four** native slots, 22 workers, CUDA 13.5,
EPYC 7452 and two 48 GiB RTX 4090 D cards capped at 250 W. The measured
builds reused unchanged H2 objects. Binary hashes identify those builds;
rebuilding with a different toolchain may change them.

Use the same first ten batches as H2, starting with `prime`. Then apply
`chat` to each synthetic question in `prompts.json`, first `sustained2`
then `sustained4`. `inputs` records the expected token counts,
input digests and output caps in order. The 16 supplementary prompts
use `chat` and a cap of 128. For the pool, substitute `q3_pool.cpp` for
the source of the `ds41_tp_fp16_parity` target, link once per CPU revision
and pass the same pack. Hash binary stdout and record stderr separately.

Decode counts deliveries strictly after the last first token through the
first final token. Combine like batches by total tokens / total seconds
within each start. Total time sums dispatch through last token over the
eleven timed batches, excluding priming and supplementary tasks. TTFT
starts at native submission. Prefill uses the engine's read duration.
