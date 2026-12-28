# DeepSeek V4.1 Flash 1214: two-card tensor and layer split

These are the source trees and numeric results for six native starts. The comparison uses two optimized configurations. The later PR rebases the implementation and adjusts telemetry and test commands; its real-weight checks are included separately.

| Tree | Revision | Executable SHA-256 |
| --- | --- | --- |
| TP2, `joint` | `bf7c9972da98bff5744e673c771cfb47182d6cb9` | `2450ae91fc947ef4d4427929c35b7ae9c7b58f5063b30a3e0b0a1e4b6d6eacfc` |
| Split, `front` | `3a78a44729d4a50af0453070b4f2269e1746a7c4` | `a5cba6d59f974d46c84c04d449f20a25403de04a2916375fc48af29ba0327a8f` |

Both measured trees were archived from the cumulative patches against Basalt-RTX40 `1ed0b395ed711d4e206f1166fa55d2c88d2397e6`. Start order: **TP2, split, split, TP2, TP2, split**. The first four form ABBA. Same initial profile, **different adaptive placement** and scheduling. Timings are descriptive; this does not isolate the tensor kernels or provide a fixed-placement speedup.

## Inspect the data

Run `python3 audit.py` here with Python 3.10+. It checks SHA-256, all 69 batches, 165 requests, 79,696 output tokens, 65 marked retrievals and the continuation input hashes. It computes client time to the last first token and simultaneous output rates from individual emission timestamps. The count is strictly after the last first token through the earliest last token, including bursts. Admission and the tail are outside this rate. `wall` includes both. Each measurement uses a monotonic clock; one `BT` event can deliver several tokens with the same stamp.

`measurements.json.gz` contains the numeric arm records from run 134016, including all arrival times, request and output digests, per-start environment flags, placement and memory observations, hardware samples and scoring summaries. The service and maintenance records have been excluded. `kernels.json` includes index microbenchmarks and the two stock decode hash exceptions. `shardcheck22.json` and `shardcheck13.json` are the measured builds' fixture reports. `pair.txt` and `shard.txt` are the numeric stdout of the PR's real-weight tests on `ae0fccfd1974dde01deec1f1390b7e6bcd9c1bfe`, matching the corresponding original rows.

| Start | 128K first token, s | Two fresh 64K, s | Continuation tok/s (tokens per reply) | Fixed questions tok/s |
| --- | ---: | ---: | ---: | ---: |
| TP2 1 | 24.607 | 26.550 | 147.813 (2048) | — |
| Split 2 | 28.895 | 31.079 | 138.410 (2048) | — |
| Split 3 | 29.159 | 31.066 | 115.672 (384) | 145.195 |
| TP2 4 | 24.777 | 26.577 | 118.476 (384) | 146.298 |
| TP2 5 | 24.740 | 26.551 | 121.318 (384) | 144.453 |
| Split 6 | 29.013 | 30.979 | 120.727 (384) | 149.781 |

Only starts 1 and 2 went to 1,046,528 prompt tokens: **217.361 vs 248.542 seconds**, both codes correct. Each reused 1,046,527 tokens on replay. Both 2,048-token continuations together took 29.396 vs 31.333 seconds, but the slower TP2 writer lost 1.12 tok/s. Fixed replays (starts 3–6, BAAB) averaged 145.376 TP2 vs 147.488 split. With fresh short prompts split led at 2, 8, 12 and 16 writers. At 16, TP2 delivered 155.76 vs 211.61 tok/s. The 1M and concurrency extremes are single comparisons.

## Reproduce the primary timing sequence

Linux x86-64, EPYC 7452, two 48 GiB RTX 4090 D cards at **250 W each**, CUDA 13.5, driver 620.70.06, PCIe 4.0 ×16 with bidirectional peer access. The model is RAM-resident and requires substantial host memory. Build each measured revision in its own checkout:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=deepseek41 -DBUILD_TESTING=ON
cmake --build build --target basalt -j 8
```

Use a local pack with the six Unsloth UD-IQ3_XXS trunk shards (revision `b2c616c4982785309538f17e1e2a4b22bc99b625`), original MXFP8 Engram and official 1214 DSpark. `pack.json` records section offsets, lengths, hashes and expert layout. The measurement pack preserved the Engram bytes and added a 280-row alignment prefix with the same bias on all 48 head offsets. The synthetic generator used tokenizer JSON SHA-256 `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b`. No weights, tokenizers or usage-derived profiles are distributed here.

Keep a single expert profile for all six starts. The measured ordering ranks all 40 × 384 experts by descending pre-run frequency with stable layer/expert ties, SHA-256 `bc1ba1f1d041fb3c155010b733fbcefb23c0cba9c50c0dc9d9500ac806bc16a3`. A different profile can change timing and results. In particular, CPU/GPU placement affects rounding. Both arms used 22 active expert workers. The instrumented tensor build created a pool of 30 and activated 22. Graph replay was disabled. The runner reads each arm's flags directly from the archive.

```sh
# From this directory, with the Python tokenizers package available:
python3 replay.py "$TOKENIZER_JSON"  # CPU only: regenerate and check input hashes
# On an idle pair, one start at a time, with the corresponding measured binary:
python3 replay.py "$TOKENIZER_JSON" --start 1 --exe "$JOINT/bin/basalt" \
  --pack "$PACK" --profile "$PROFILE" > start-1.jsonl
```

For starts 2, 3 and 6 use `"$FRONT/bin/basalt"`; for 4 and 5 use `"$JOINT/bin/basalt"`. The native command is `bin/basalt --serve --model "$PACK" --gpu 0,1 --gpu-mode "$MODE" --max-context 1048576 --max-running 16 --kv fp8 --ple-io ram --expert-profile "$PROFILE" --pool-workers "$POOL" --ram-reserve-mib 12288 --vram-reserve-mib 1024 --prompt-cache 6 --spec 8`. The original harness also set `--ppl-out` for separate scoring after the primary sequence. The public runner omits scoring, live memory changes, scaling and mixed arrivals; their numeric results remain in the archive. The public runner's input generation was checked against the stored digests. The timed data came from the original harness.

Prime once with a 32-token reply, then use `BGEN` with `temperature=0`, issuing the next request after `BADM`. Fresh replies are 16 tokens. Each continuation appends the actual generated IDs before its next question. Reject the comparison if the two resulting inputs differ from the stored digests. The fixed questions are independently seeded and replayed verbatim, so they do not depend on those answers.

## Numerical limits

Against full-vocabulary CPU reference scores on the same 83 prefixes (16 chat endings) twice per start, TP2 matched 428/498 choices and 95/96 endings; split matched 423/498 and 92/96. Mean total variation was 0.16240 vs 0.15985; mean forward KL was 0.21653 vs 0.20504 nats. Repeated prefixes are correlated. This is a small diagnostic, with no full-corpus perplexity or general quality claim. The two frozen upstream hashes for BF16 GEMV and compressor rows/index keys failed identically in stock and candidate under this toolchain. The upstream verdicts remain in `kernels.json`.
