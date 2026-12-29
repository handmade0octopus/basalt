# DeepSeek V4.1 Flash 1214 on two Ada GPUs

29 December 2026 · Measurements for [Basalt-RTX40 #135](https://github.com/FahadAlAlawi/Basalt-RTX40/pull/135). The comparison uses two 48 GiB RTX 4090 D cards, 250 W per card, PCIe 4.0 ×16 with bidirectional CUDA peer access, an EPYC 7452 and 512 GiB host RAM. Linux x86-64, driver 620.70.06, CUDA 13.5, SM89. All configurations start with the same ranking of experts. Placement, scheduling and generated replies can differ. These results compare complete configurations.

**What changes with the PR?** Enabling compact tensor mode cut time to first token on a [123,305-token benchmark prompt](#stock-comparison-with-basalt-bench) from **39.882 to 25.106 s** compared with unmodified RTX40. Structured generation rose from **171.35 to 197.99 tok/s** with the same 6,461-token output length. Both starts of each configuration used the same benchmark driver.

**Quality remains open.** Both servers passed 24/24 graded tasks and 4/4 images. On 2,048 targets from a public repository fixture, compact had **5.79% higher perplexity** than stock. An earlier sample on different text was close to flat. Keep the mode opt-in while investigating this difference.

**How much does tensor mode add over the PR's optimized split mode?** On a separate 131,072-token retrieval, compact took **24.759 / 24.353 s** to deliver the first token. Optimized split took **29.084 / 29.032 s**. The mean fell by 15.49%. All four retrieved both inspection codes. See the [writer measurements](#concurrent-requests) for differences between starts and the [quality checks](#numerical-and-functional-checks) for differences in output probabilities.

## Builds and order

| Source | Use |
| --- | --- |
| [ce3b75dac1f76535f343d05915ce3f70f10978d8](https://github.com/FahadAlAlawi/Basalt-RTX40/commit/ce3b75dac1f76535f343d05915ce3f70f10978d8) | Stock RTX40, split at layers 19/20, no experimental environment settings. This is the base of the PR branch. |
| [bf7c9972da98bff5744e673c771cfb47182d6cb9](https://github.com/handmade0octopus/basalt/commit/bf7c9972da98bff5744e673c771cfb47182d6cb9) | Earlier tensor build, called `daily` in the data. The native test uses 16 slots. |
| [e70bf7f09b1ce357924f4eb8d630dc142fb3adc9](https://github.com/handmade0octopus/basalt/commit/e70bf7f09b1ce357924f4eb8d630dc142fb3adc9) | Native comparison `083134`, including optimized split, fixed-placement TP2, compact TP2, memory changes and manual probes. The peer allocation probe used stock. |
| [bd0fe72aae66057437726b4ea5fec50cf3335b4b](https://github.com/handmade0octopus/basalt/commit/bd0fe72aae66057437726b4ea5fec50cf3335b4b) | Clean rebuild for `basalt-bench`, paired HTTP checks and the public replay. Since the native comparison, `ef758a236` renamed eight optional trace labels and `bd0fe72aa` releases temporary expert pages before loading the image encoder. |

Run `python3 audit.py` in this directory with Python 3.10+ and assertions enabled. The audit verifies the manifest, checks per-request lengths and prompt digests, recomputes delivery rates and summarizes scores and task checks. `measurements.json.gz` contains the first run, `standard.json.gz` the follow-up. Both include executable SHA-256 values and the exact environment switches. The command lines replace local paths with variables. `source` and `log` digests identify the corresponding original files. No private prompts, generated text, model weights or usage-derived profiles are included.

The four `data/bench/deepseek41/*.ids` fixtures are byte-identical in stock, the PR head and [official Basalt at `f3f0a0d9d`](https://github.com/jesdga95/basalt/tree/f3f0a0d9d9c66c4a6e4624ee295224ef11b15c42/data/bench/deepseek41). Both measured engines target Ada and come from the RTX40 fork. There is no Blackwell measurement here.

## Concurrent requests

`083134` started stock, daily, fixed, compact, split, split, compact, each in a fresh process. Starts 4–7 compare two configurations of **the same executable**. All used `--gpu 0,1 --max-context 1048576 --max-running 16 --kv fp8 --ple-io ram --pool-workers 22 --ram-reserve-mib 12288 --vram-reserve-mib 1024 --prompt-cache 6 --spec 8` with the text pack and a frozen initial ranking. Graph replay was disabled. `--gpu-mode tensor` uses paired experts and 32+32 attention heads. `--gpu-mode split` keeps whole experts and assigns layers 0–19 to GPU 0 and 20–39 to GPU 1.

Compact uses 27/32 initial pages, 4,320 paired slots and temporary space on the second GPU for two more pages during short decode. It can return this space when a long read arrives. `TP_BUSY_AT/ROWS/FETCH/LINK` were `8/1/16/36`, `TP_WIDE_DECODE=255`, `TP_WRITER_INDEX=7`, `TP_COMPACT=1`, `TP_DELTA=1`, `ADMIT_MS=500` (all under `BASALT_DS41_`). The adaptive scheduler shortens the draft window under load. The optimized split starts reported 5,440 whole-expert slots and stock reported 5,620. All seven starts reported `kv=fp8+fp4` for `--kv fp8`, with zero experts spilling to disk. `arms[label].flags` has every switch, including helper, index and transfer settings.

For the simultaneous rate, count tokens strictly after the last writer's first token through the first writer's last token. A single delivery may include multiple tokens. Admission and remaining tails are outside that interval. `audit.py` also prints the time from dispatch to the final token, the slowest writer in **any** rolling ten seconds of overlap, and the aggregate rate over the same whole seconds in all four starts after dropping the first ten. Prompts are fresh. Each writer generates 192 tokens at widths 1/2/4 and 512 at 8/12/16. Different output histories change expert reuse.

| `083134` | Compact 4 | Split 5 | Split 6 | Compact 7 |
| --- | ---: | ---: | ---: | ---: |
| 1 writer, tok/s | 105.29 | 84.82 | 60.71 | 75.56 |
| 2 writers, tok/s | 144.05 | 138.80 | 97.92 | 92.84 |
| 4 writers, tok/s | 156.18 | 164.95 | 85.44 | 87.00 |
| 8 writers, tok/s | 175.31 | 163.07 | 94.86 | 103.63 |
| 12 writers, tok/s | 194.02 | 189.52 | 119.24 | 114.72 |
| 16 writers, tok/s | 207.83 | 203.43 | 124.42 | 114.20 |
| 16 writers, slowest 10 s per writer, tok/s | 12.0 | 10.2 | 6.7 | 6.1 |
| 16 writers, final token, s | 45.71 | 47.82 | 77.14 | 78.11 |
| Fresh 131,072 tokens, first token, s | 24.759 | 29.084 | 29.032 | 24.353 |

**Both configurations slowed in the second half.** The CPU pool reported 78.2, 59.4, 37.7 and 37.9 GB/s in order. This metric covers the whole process and includes different work outside the scaling batches. At 16 writers, the first card's average PCIe receive traffic fell from 14.84 to 9.24 million kB/s on split, while its average GPU clock rose from 2,415 to 2,602 MHz. The bus samples showed Gen4 ×16 with zero replays and there were no observed major page faults in either batch. These counters leave the cause unresolved. Compact led at eight writers in both orders. At 12 and 16 the lead changed hands. Counting only seconds 10–38 of simultaneous delivery at 16 writers gave **197.14 / 192.86 / 118.29 / 112.00 tok/s**.

Across the seven starts, the native batch log contains 65 batches, 322 requests and 84,656 output tokens. All 136 marked answers passed, including all 16 slot checks per start. While another slot was writing, a fresh 32K reader waited 18.285 / 48.711 / 47.660 / 17.511 seconds from its own submission to its first token. The last compact process also read 1,046,528 fresh tokens, returned both codes and reached the first token in **214.784 s**. No other process in this run repeated the 1M case.

After that read, the owner/peer page counts went **27/32 → 19/26 → 11/19 → 19/26 → 26/32** as the per-GPU reserve changed from 1 to 8 to 16 GiB, back to 8 GiB and then to default. A 64 GiB request made at the 16 GiB setting was refused with free memory unchanged at 25,072 / 18,114 MiB. The next decode grew temporary storage on GPU 0, leaving 19,060 / 18,114 MiB. Each of the five replies reused 32,767 of 32,768 tokens and recovered both codes.

### Concurrent repeat on bd0fe72aa

The slowdown repeated. **Compact finished the eight-writer batch sooner in both orders. At 16 writers the faster mode changed between pairs.** Neither mode sustained 10 tok/s per writer across every rolling ten seconds at 12 or 16 writers. The single-request comparison below cannot predict performance under sustained load.

In `092545` the public replay ran stock first, then compact / optimized split / optimized split / compact. The labels retain the configuration numbers from `083134`. Each process started fresh. The last four used the same PR executable, warm-up, writer prompts and output caps. Each completed 19,776 scaling tokens. Only stock and the first compact process continued to retrieval and scoring. All 37 marked answers passed across 37 replay batches, 216 requests and 80,640 output tokens. The separate 131,072-token retrieval took 36.599 s on stock and 24.324 s on compact; these two starts had different preceding workloads.

| `092545` | Compact 4 | Split 5 | Split 6 | Compact 7 |
| --- | ---: | ---: | ---: | ---: |
| 1 writer, tok/s | 105.30 | 81.68 | 56.94 | 73.55 |
| 2 writers, tok/s | 146.43 | 131.39 | 89.00 | 85.07 |
| 4 writers, tok/s | 155.87 | 154.66 | 103.71 | 95.23 |
| 8 writers, tok/s | 178.24 | 172.79 | 94.77 | 102.84 |
| 12 writers, tok/s | 191.57 | 194.60 | 120.21 | 115.64 |
| 16 writers, tok/s | 211.15 | 203.60 | 131.86 | 120.12 |
| 8 writers, equal 9 s, tok/s | 172.44 | 173.56 | 90.11 | 98.67 |
| 12 writers, equal 20 s, tok/s | 178.80 | 186.00 | 111.90 | 109.20 |
| 16 writers, equal 28 s, tok/s | 200.57 | 192.57 | 130.57 | 117.14 |
| 8 writers, slowest 10 s per writer, tok/s | 21.0 | 13.8 | 8.2 | 11.6 |
| 12 writers, slowest 10 s per writer, tok/s | 14.7 | 15.0 | 8.8 | 8.5 |
| 16 writers, slowest 10 s per writer, tok/s | 12.1 | 11.2 | 6.9 | 6.8 |
| 8 writers, final token, s | 26.17 | 27.22 | 48.94 | 43.10 |
| 12 writers, final token, s | 36.87 | 36.97 | 59.23 | 57.97 |
| 16 writers, final token, s | 44.95 | 47.84 | 73.73 | 74.43 |

**Why the measures differ:** at 12 writers split led on simultaneous throughput in both pairs. Compact finished slightly sooner in both. On the later starts it took 5.27 s for every compact writer to receive a first token, compared with 8.84 s on split. The first six rows exclude that time. The equal-duration rows also exclude the first ten seconds of overlap.

| Host and device readings | Compact 4 | Split 5 | Split 6 | Compact 7 |
| --- | ---: | ---: | ---: | ---: |
| CPU pool, GB/s over process lifetime | 78.4 | 70.6 | 37.3 | 37.8 |
| CPU package, W at 8–16 writers | 132.4 | 132.7 | 123.6 | 118.4 |
| Busy logical CPUs, including guests | 23.27 | 23.91 | 23.88 | 23.43 |
| Sampled peak CPU / hottest DIMM, °C | 45 / 63 | 46 / 66 | 45 / 69 | 45 / 67 |
| Both GPUs, W at 16 writers | 466.04 | 460.02 | 404.19 | 396.65 |
| Both GPU receive counters, million kB/s at 16 writers | 30.17 | 31.25 | 19.21 | 17.32 |

The second split process already ran slower with one writer. At 16, both cards received less traffic and used less power despite similar CPU activity. The [CPU pool counter](https://github.com/handmade0octopus/basalt/blob/bd0fe72aae66057437726b4ea5fec50cf3335b4b/src/core/tier_reports.cpp#L81-L85) divides the bytes processed by the time spent in its gate/up and down batches. Actual DRAM bandwidth was unmeasured. The first compact reading also includes work after scaling. Across the twelve 8–16 writer batches, 1,155 PCIe samples showed Gen4 ×16 and zero replays. The sampled counters showed no major faults, physical reads, memory pressure or I/O pressure. These observations do not identify the cause of the slowdown or prove thermal throttling.

Package power and activity use the time between the first and last complete one-second samples within each of 41 ten-second overlap intervals. Guest activity accounts for 0.05–0.14 logical CPUs. Board sampling began 172.7 s into the run, before the public replay. `board` holds 251 observations: elapsed seconds, query duration, package watts since the prior observation, CPU, motherboard and eight DIMM temperatures. Peaks use queries started within each batch. GPU counters cover each full 16-writer batch, including admission and tails. Receive traffic includes host and peer transfers.

## Stock comparison with basalt-bench

The four processes run compact, stock, stock, compact. Each uses the same `basalt-bench` executable from the PR, explicitly selecting its engine. One pass each: `-t conv,struct,prose -p 16384,131072 --seed 1214 -o json` with `data/bench/deepseek41` from the repository. `conv` and `prose` use temperature 0.6 and `struct` uses greedy decoding. Prompt nonces and sampling use the same seed. Early stops can change output length; the JSON includes lengths, acceptance, windows, decode time, prompt reuse and clocks. The depth labels scale the fixture's 15,410-token body. With the 25 wrapper and nonce tokens the actual prompts contain **15,435 and 123,305 tokens**. The 131,072-token retrieval above uses a separate synthetic prompt.

| Metric | Compact 1 | Stock 2 | Stock 3 | Compact 4 | Mean stock → compact | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 123,305 input tokens, first token (s) | 25.062 | 39.885 | 39.879 | 25.150 | 39.882 → 25.106 | −37.05% |
| 15,435 input tokens, first token (s) | 5.024 | 7.326 | 7.287 | 5.022 | 7.307 → 5.023 | −31.25% |
| Structured (tok/s) | 197.603 | 172.403 | 170.305 | 198.368 | 171.35 → 197.99 | +15.54% |
| Conversation (tok/s) | 88.073 | 82.484 | 79.698 | 89.531 | 81.09 → 88.80 | +9.51% |
| Prose (tok/s) | 76.676 | 75.372 | 73.082 | 77.936 | 74.23 → 77.31 | +4.15% |

Both orders favored compact on all five measurements. The percentages use the unrounded means. All structured runs generated 6,461 tokens. Conversation lengths were 976 / 887 / 858 / 995 and prose lengths were 1,155 / 1,195 / 1,085 / 1,200. The two prefill fixtures had zero prefix reuse. Each engine reported zero disk spill and the benchmark reported no lossy flags. These are individual requests. See the [before/after comment](https://github.com/FahadAlAlawi/Basalt-RTX40/pull/135#issuecomment-8181319231) and [per-start JSON](https://github.com/handmade0octopus/basalt/blob/017a487956de36224dc9c5ed9a15f6ac9d17efb5/benchmarks/deepseek41-compact/basalt-bench.json).

On the structured fixture, **generating 6,461 tokens took 5.07 seconds less** (37.707 → 32.634 s of decode time). The benchmark reported more verification passes per second (26.72 → 31.04), even as draft acceptance fell from 97.42% to 95.70%. Acceptance also fell on conversation and prose. These counters describe the combined effect of changing the engine, placement and mode.

`hardware.link_errors` counts every sample per card below Gen4 ×16 or with a nonzero replay counter, including startup. The 86 / 86 / 87 / 85 flagged samples were all Gen1 or Gen2 on GPU 1 within the first 78 seconds of each process. Width was always ×16 and the replay counters were zero. `links` reports these separately. No major page faults were observed.

## Numerical and functional checks

On both `e70bf7f09` and `bd0fe72aa` the 144 real-weight projection, 51 attention and 176 routed comparisons matched all numerical rows of the earlier [pair and shard fixtures](https://github.com/handmade0octopus/basalt/tree/a28eed9f98501cba215033c7bad9b682cb5bf46c/benchmarks/deepseek41-tp2). Max relative L2 / absolute errors were 1.366e-4 / 5.176e-2, 2.778e-7 / 7.153e-7 and 1.251e-4 / 3.610e-3 respectively. All 27 single-segment controls were exact. The compact probe checked 40 layers, 480 pairs, 320 temporary slots, rollback, two trims and 144 ring updates. The corrected build also passed a third trim with the owner extension partially filled, followed by a regrowth and byte check. The 110 ordered index results matched. The MXFP8 expansion matched CPU bits. These intermediate checks alone cannot establish end-to-end equivalence.

**Short chats:** each native process scored the first occurrence of each of 83 distinct causal prefixes from 16 public chats, three times, over the full 129,280-token vocabulary. A dummy target exposes the distribution at the final position. The independent CPU reference used the publisher's weights on short contexts. Log-probabilities were normalized in float64. Forward KL is from CPU to trial, in nats; total variation is half the sum of absolute probability differences. Prefixes and repeats are correlated. This CPU reference also varies with reduction shape. The reference digest identifies the local raw file; the archive includes aggregate distances and hashes.

| Comparison to CPU | Prefix top-1 | Chat-ending top-1 | Mean TV | Mean KL |
| --- | ---: | ---: | ---: | ---: |
| Stock | 213/249 | 46/48 | 0.16112 | 0.20756 |
| Daily | 214/249 | 46/48 | 0.15956 | 0.21105 |
| Fixed TP2 | 219/249 | 48/48 | 0.15375 | 0.19914 |
| Compact TP2 | 428/498 | 94/96 | 0.16525 | 0.21996 |
| Optimized split | 424/498 | 93/96 | 0.16468 | 0.21164 |

Fixed placement reproduced all 83 full distributions on both repeats. With adaptive placement, top choices changed on 5–8 of 83 positions per repeat on compact, 5–9 on optimized split, 7–9 on stock and 5–6 on daily. The fixed control also has a smaller slot budget and different workload history. It is a repeatability check.

**HTTP and vision:** the initial `e70bf7f09` run used the earlier Python server through the credential bridge. It passed 24/24 graded tasks, tool use, streaming, cancellation and cache reuse. Its first image request failed: the image encoder could not fit above the VRAM reserve after text generation. The paired decode cache manages its own pages separately from the regular expert tier. `bd0fe72aa` trims them before the first encoder allocation. The initial error is preserved in `measurements.json.gz`.

With each build's own server package and the same 1 GiB reserve, **both builds passed 24/24 graded tasks and 4/4 image checks**. The first image pair followed text generation and cancellation. The second used new dimensions after a cache-reuse check and 256 tokens of text. All graded requests finished with `stop`. Both servers also passed OpenAI and Anthropic streaming, tool calls, Responses, cancellation, six test credentials, access controls and clean shutdown.

| HTTP, eight slots | Stock `ce3b75dac` | Compact `bd0fe72aa` |
| --- | ---: | ---: |
| Graded completion tokens, including reasoning | 15,216 | 15,374 |
| Reasoning tokens | 12,939 | 13,359 |
| Cached / total input tokens on follow-up | 10,069 / 10,084 | 10,069 / 10,084 |
| Free MiB on GPU 0 / 1 before first image pair | 1,710 / 1,674 | 1,096 / 2,572 |
| Free MiB after first pair | 1,664 / 1,630 | 2,106 / 2,570 |
| Free MiB after 256 more text tokens | 1,620 / 1,588 | 2,014 / 2,542 |

These are snapshots between requests. They cannot establish the minimum free memory during encoder execution. The small set of graded tasks also leaves differences in model behavior on other inputs unmeasured.

### Public score comparison on bd0fe72aa

On the public fixture, **compact gave the observed tokens lower probability on average**. `sample.py` takes 32 nonoverlapping 65-token slices of `data/bench/deepseek41/prefill.ids`, starting at offsets 0, 480, …, 14,880 within the body. It scores the last 64 tokens of each slice, checks the positions, targets and normalization, then compares the full vocabulary. Both engines used the same weights. Stock and compact each ran this diagnostic once, after different timing workloads, with adaptive expert placement. The data cannot isolate a change in arithmetic from placement or run history.

The blocks are raw text fragments. **None begins with a beginning-of-sentence token** (ID 0); every block in the earlier diagnostic below began with one. The comparison within each sample uses the same input on both engines. The scoring request specifies `ppl_t=16`; [the server clamps the request](https://github.com/handmade0octopus/basalt/blob/bd0fe72aae66057437726b4ea5fec50cf3335b4b/src/program/serve/request_image.cpp#L20-L28) to the [session limit](https://github.com/handmade0octopus/basalt/blob/bd0fe72aae66057437726b4ea5fec50cf3335b4b/src/models/deepseek41/session_internal.hpp#L162) of eight rows here.

| `092545`, 2,048 next-token targets | Result |
| --- | ---: |
| Stock → compact perplexity | 6.37678 → 6.74586 (+5.79%) |
| Compact minus stock negative log likelihood, nats/token | +0.056265 ± 0.032459 paired block SE |
| Stock → compact mean KL, nats | 0.155185 |
| Same top token | 1,817/2,048 (88.72%) |

Compact scored worse on 18 of 32 slices. Slice 26 (zero-based) contributed 40% of the net NLL increase. Omitting it as a sensitivity check still gives +0.034806 nats/token. All reported totals retain every slice. `standard.json.gz` includes the per-slice results under `public.sample[0].blocks`. The slices come from a single fixture. The block SE describes their spread and does not measure variation across engine starts. A larger comparison should match placement and workload history, repeat each engine against itself, and check both raw and normally wrapped inputs.

Separately, the three passes over the 83 short prefixes gave **73 / 74 / 75** matching top choices between stock and compact, including **14 / 16 / 15** of the 16 chat endings. Against each configuration's own first pass, stock matched 74 / 75 and compact 76 / 77 of 83. This measures how often the most likely token changed. The short chats and the public fixture exercise different contexts.

### Earlier score comparison on e70bf7f09

The first 64 next-token targets of 32 pre-existing evaluation samples gave these results. `blocks` stores per-sample scores. The raw inputs and logits for this comparison are private. A paired standard error is the sample standard deviation of the 32 within-block NLL differences divided by √32. This measures spread across blocks and does not account for deployment variability.

| Build | PPL | Mean NLL change vs stock ± block SE, nats | KL from stock | Same top token as stock |
| --- | ---: | ---: | ---: | ---: |
| Stock | 20.61355 | — | — | — |
| Daily | 20.45828 | −0.007561 ± 0.006045 | 0.025968 | 1939/2048 |
| Compact | 20.61224 | −0.000064 ± 0.003601 | 0.011164 | 1957/2048 |
| Optimized split | 20.53297 | −0.003917 ± 0.004273 | 0.009196 | 1963/2048 |

Compact minus daily was +0.007497 ± 0.005769 nats per target. These small samples cannot prove equal quality. Basalt's full BF16 conversation reference for this model was unavailable. Two frozen decode hashes for BF16 GEMV and compressor rows/index keys failed equally on both sides of the [earlier stock comparison](https://github.com/handmade0octopus/basalt/blob/a28eed9f98501cba215033c7bad9b682cb5bf46c/benchmarks/deepseek41-tp2/kernels.json); those historical checks are separate.

## Reproduce

Build each engine from its own source revision. The example below uses the PR checkout:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=deepseek41 \
  -DBUILD_TESTING=ON -DBASALT_PYTHON_ENV=OFF
cmake --build build -j 8 --target basalt basalt-bench ds41_engram_parity \
  ds41_prefill_index_parity ds41_tp_pair_parity ds41_tp_shard_parity \
  ds41_tp_writers_parity ds41_tp_mixed_parity ds41_tp_index_parity \
  ds41_tp_compact_parity
```

Use a compatible local text pack with six Unsloth UD-IQ3_XXS shards (`b2c616c4982785309538f17e1e2a4b22bc99b625`), Q8_0 dense projections, original MXFP8 Engram and official DSpark. [Pack metadata](pack.json) records the section lengths, offsets, hashes and layout. The pack preserves Engram bytes with a 280-row prefix and corresponding bias in all 48 head offsets. The model and expert sources must fit host RAM. The GPU path needs peer reads and device-local VMM. STQ packs, other devices and transport without peer access remain untested.

The measured profile orders 40 × 384 experts by prior frequency with stable layer/expert ties. Keep one profile throughout. A substitute such as `data/profiles/deepseek41-40x384.prof` can change timings and output probabilities. The script reports whether its digest matches `bc1ba1f1d041fb3c155010b733fbcefb23c0cba9c50c0dc9d9500ac806bc16a3`. Use tokenizer JSON `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b` with Python `tokenizers` and NumPy. Keep the power cap fixed and run only one engine at a time.

```sh
# From this directory; use absolute paths to each checkout and local input.
python3 replay.py "$TOKENIZER"  # CPU only: regenerate and verify all public prompts
python3 replay.py --probes "$PR/build" --pack "$PACK"

# Native 083134: --start 1 stock, 2 daily, 3–7 e70bf7f09.
python3 replay.py "$TOKENIZER" --start 4 --exe "$NATIVE/bin/basalt" \
  --pack "$PACK" --profile "$PROFILE" > start4.jsonl

# Standard ABBA: repeat for i=1,2,3,4. Select stock for 2 and 3.
python3 standard.py --start 1 --bench "$PR/bin/basalt-bench" --engine "$PR/bin/basalt" \
  --fixtures "$PR/data/bench/deepseek41" --pack "$PACK" --profile "$PROFILE"

# Public score comparison and concurrent repeat on the corrected PR head.
F="$PR/data/bench/deepseek41/prefill.ids"
python3 replay.py "$TOKENIZER" --start 1 --exe "$STOCK/bin/basalt" --pack "$PACK" \
  --profile "$PROFILE" --scores stock.npy --sample "$F" stock.bin > stock.jsonl
python3 replay.py "$TOKENIZER" --start 4 --exe "$PR/bin/basalt" --pack "$PACK" \
  --profile "$PROFILE" --scores compact.npy --sample "$F" compact.bin > compact.jsonl
python3 distance.py stock.npy compact.npy
python3 sample.py "$F" stock.bin compact.bin
for i in 5 6 7; do
  python3 replay.py "$TOKENIZER" --start "$i" --exe "$PR/bin/basalt" \
    --pack "$PACK" --profile "$PROFILE" --scaling-only > "repeat-$i.jsonl"
done
```

`replay.py` sends native `BGEN` requests with temperature zero, issuing the next one after `BADM`. It checks every public input hash, slot ordering, reuse and marked answers. It skips private scoring before the mixed batch and leaves live memory changes to the original harness. This changes cache history for the mixed requests in starts 4 and 5. The public comparison adds scoring after timing. Allow about 1.06 GB per `.bin` and 258 MB per `.npy`, plus temporary space. `distance.py` also accepts an independent `83 × 129280` little-endian float32 `.f32` reference in the prefix order above.

For the HTTP test use the vision-enabled pack (SHA-256 `22fac260c90f56b49f7395c53a039670e18c8add620fbc295419919d8aacf346`), `--vision dynamic --max-running 8 --conversation-cache-disk-mib 4096` and a fresh conversation cache for each server. Keep the GPU mode, reserves, profile and environment switches of the corresponding native start. Each server used its own checkout with `PYTHONSAFEPATH=1`. All 304 Python source files under `serve/` were identical between the two builds.

To repeat the image check, pass `image_check.check` a function that takes a `messages` list and returns a parsed, nonstreaming Chat Completions response. Use temperature 0, `reasoning_effort="none"` and a 32-token cap. After text generation and cancellation call `check(complete)`, then run a long cache-reuse request and a 256-token text stream (`prompts.json`, `writers[0]`). Call `check(complete, repeat=True)` to force new images. The two pairs use 384 × 256 and 320 × 288 PNGs with alternating red and blue halves. The separate graded task set uses two concurrent requests, temperature 0, `high` reasoning and an 8,000-token cap. Only its numeric results are available here.
