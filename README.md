# DeepSeek-V4.1-Flash Recurrent-Depth Loop Adapters (`sushi-dsv41-loop-v1`)

**Base Model:** DeepSeek-V4.1-Flash-1017 (`40` layers, `5120` hidden, `4×` mHC hyper-connections, Sparse MLA + SWA + Engram; trained against `476 GB` MXFP4/MXFP8 base, served via EXL3 `2.9-bpw` hybrid + DSpark speculative decoding)  
**Hardware:** `8× NVIDIA CMP 170HX` (`GA100` SM80, GPU 0 `64 GB`, GPUs 1–7 `80 GB`, strictly power-capped at **`160 W`**)  
**Published Adapters ([Release `v1.0-round1`](https://github.com/repeaterdroid/dsv41-loop-rft/releases/tag/v1.0-round1)):**
- **`dsv41-loop-r1-t2-loop`** (`T=2, ω=0.0`, `123 MB` `.tar.gz`): **`86/99 (86.87%)`** on 3-seed LiveCodeBench v6 (`all33 @high`) — **`+7.07pp`** over Stock, **`+8.08pp`** over upstream `r5a T=2`, **`+3.03pp`** (`+4/39` on `R13` hard) over matched `T=1 CONTROL`, **`96.6%` (`86/89`) non-cap accuracy**, `0` timeouts, `0` empty stops.
- **`dsv41-loop-r1-t1-ctrl`** (`T=1 CONTROL`, `121 MB` `.tar.gz`): **`83/99 (83.84%)`** on LiveCodeBench v6 (`+4.04pp` vs Stock), **`90.37%`** full GSM8K (`1,192/1,319`, beating Stock `90.14%`), and **`0.861×` Stock wall-clock** (`179.7s` vs `208.6s`, faster on `66/99` paired runs).

---

## 1. Executive Summary & Published Artifacts

Both published adapters use the pure `sushi-dsv41-loop-v1` bundle format (`loop.json`, `entry.safetensors`, `core/adapter.safetensors`, `coda/adapter.safetensors`, `136 MB` uncompressed) and load directly into the production `dsv41_loop` vLLM plugin with coda LoRA folding (`coda_folded=4/4`) and CUDA graphs enabled.

| Published Adapter | Recommended Serving Mode | LCB v6 `all33 @high` (`99`) | `R13` Hard (`39`) | Full GSM8K (`1,319`) | Retention (`6`) | Mean LCB Wall (`vs Stock`) | DSpark `c=1 / c=8` `τ` | Download |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`dsv41-loop-r1-t2-loop`** | **`DEPTH=2, OMEGA=0.0`** | **`86/99` (`86.87%`)** | **`33/39` (`84.6%`)** | `89.39%` (`p=0.40`) | **`6/6 PASS`** | `230.4s` (`1.104×`) | **`4.205 / 3.705`** | [`dsv41-loop-r1-t2-loop.tar.gz`](https://github.com/repeaterdroid/dsv41-loop-rft/releases/download/v1.0-round1/dsv41-loop-r1-t2-loop.tar.gz) |
| **`dsv41-loop-r1-t1-ctrl`** | **`DEPTH=1, OMEGA=0.0`** | `83/99` (`83.84%`) | `29/39` (`74.4%`) | **`90.37%` (`+0.23pp`)** | **`6/6 PASS`** | **`179.7s` (`0.861×`)** | `3.792 / 3.504` | [`dsv41-loop-r1-t1-ctrl.tar.gz`](https://github.com/repeaterdroid/dsv41-loop-rft/releases/download/v1.0-round1/dsv41-loop-r1-t1-ctrl.tar.gz) |

> [!TIP]
> **Which adapter should I deploy?**
> - Choose **`dsv41-loop-r1-t2-loop` at `DEPTH=2, OMEGA=0.0`** for maximum hard coding / reasoning accuracy (`86.87%` overall, `84.6%` on `R13` hard, `96.6%` non-cap accuracy, `0` timeouts).
> - Choose **`dsv41-loop-r1-t1-ctrl` at `DEPTH=1, OMEGA=0.0`** for a strict Pareto upgrade over Stock in **both** accuracy and speed (`+4.04pp` LCB v6, `+0.23pp` GSM8K, `13.9%` faster per-problem LCB latency, `718.3 tok/s` at `c=8`).
> - **Never serve `T=2` with `LoopCD-Hidden` (`OMEGA=0.3`):** across both upstream `r5a` and our adapter, `ω=0.3` degrades reasoning and re-introduces premature `empty=True` stops (`86/99 → 71/99`). Always lock **`DSV41_LOOP_CD_OMEGA=0.0`**.

---

## 2. Full 7-Arm Benchmark Results

### 2.1. 3-Seed LiveCodeBench v6 (`all33 @high`, `t=1.0`, `top_p=1.0`, `32K` cap, `c=8`, `99` runs/arm)

All model-written solutions were graded inside an ephemeral, zero-network, read-only, unprivileged Docker container (`--network=none --read-only --cap-drop=ALL --pids-limit=64 --memory=512m --user 65534:65534`). Every arm was evaluated on the same `8× CMP 170HX` (`160 W`) node with seeds `{42, 100, 2026}`. Exact summary and paired comparison JSONs live in [`results/`](results/).

| Arm | `all33` Pass@1 | Seeds (`42 / 100 / 2026`) | `lcb20` (`60`) | `R13` Hard (`39`) | Any / All-3 (`/33`) | `32K` Caps | Non-Cap Acc | Non-Cap `empty` | Mean Tok | Mean Wall | Med Wall | `p90` Wall | LCB `τ` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stock (`T=1`)** | `79/99` (`79.80%`) | `25 / 28 / 26` | `48/60` (`80.0%`) | `28/39` (`71.8%`) | `30 / 21` | `16` | `79/83` (`95.2%`) | `0` | `16,432` | `208.6s` | `214.9s` | `427.7s` | `2.322` |
| **`r5a` `T=1 CTRL`** *(upstream)* | `82/99` (`82.83%`) | `28 / 27 / 27` | `49/60` (`81.7%`) | `30/39` (`76.9%`) | `29 / 24` | `9` | `82/90` (`91.1%`) | `0` | `13,852` | **`166.2s`** | **`178.3s`** | `393.0s` | `2.344` |
| **`r5a` `T=2 ω=0.0`** *(upstream)* | `78/99` (`78.79%`) | `27 / 24 / 27` | `46/60` (`76.7%`) | `25/39` (`64.1%`) | `29 / 23` | `13` | `78/86` (`90.7%`) | `0` | `13,770` | `207.3s` | `190.0s` | `516.1s` | `2.219` |
| **`r5a` `T=2 ω=0.3`** *(upstream)* | `77/99` (`77.78%`) | `25 / 25 / 27` | `44/60` (`73.3%`) | `30/39` (`76.9%`) | `29 / 20` | `10` | `77/89` (`86.5%`) | `5` | `12,896` | `193.2s` | `192.8s` | `423.5s` | `2.293` |
| **`ours_v2` `T=1 CTRL`** | `83/99` (`83.84%`) | `27 / 27 / 29` | `49/60` (`81.7%`) | `29/39` (`74.4%`) | `29 /` **`26`** | `10` | `83/89` (`93.3%`) | `0` | `15,401` | `179.7s` | `204.2s` | **`340.2s`** | **`2.503`** |
| **`ours_v2` `T=2 ω=0.0`** | **`86/99` (`86.87%`)** | **`27 / 30 / 29`** | **`51/60` (`85.0%`)** | **`33/39` (`84.6%`)** | **`31` / `25`** | `10` | **`86/89` (`96.6%`)** | `0` | `15,777` | `230.4s` | `260.9s` | `468.0s` | `2.471` |
| **`ours_v2` `T=2 ω=0.3`** | `71/99` (`71.72%`) | `22 / 25 / 24` | `43/60` (`71.7%`) | `24/39` (`61.5%`) | `30 / 15` | `16` | `71/83` (`85.5%`) | `4` | `16,195` | `240.5s` | `248.7s` | `492.5s` | `2.462` |

### 2.2. Full GSM8K (`1,319`), DSpark Speculative Acceptance (`/metrics`), and Retention Gate

| Arm | Full GSM8K (`1,319`) | GSM8K Wall / Tok/s | GSM8K `τ` | DSpark `c=1` `τ` (`tok/s`) | DSpark `c=4` `τ` (`tok/s`) | DSpark `c=8` `τ` (`tok/s`) | Retention (`6` checks) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock (`T=1`)** | `1,189/1,319` (`90.14%`) | `251.8s` / `389.3` | `2.979` | `3.905` (`246.4`) | `3.529` (`535.2`) | `3.479` (`706.7`) | — |
| **`r5a` `T=1 CTRL`** | `1,176/1,319` (`89.16%`) | `236.1s` / `406.3` | `2.995` | `3.872` (`229.4`) | `3.521` (`532.6`) | `3.530` (`707.4`) | — |
| **`r5a` `T=2 ω=0.0`** | `1,181/1,319` (`89.54%`) | `263.2s` / `367.9` | `3.028` | `3.967` (`192.9`) | `3.701` (`416.7`) | `3.587` (`568.5`) | — |
| **`r5a` `T=2 ω=0.3`** | `1,175/1,319` (`89.08%`) | `260.4s` / `371.6` | `3.045` | `3.892` (`190.3`) | `3.454` (`389.0`) | `3.488` (`580.6`) | — |
| **`ours_v2` `T=1 CTRL`** | **`1,192/1,319` (`90.37%`)** | **`234.0s` / `425.8`** | `3.127` | `3.792` (`224.3`) | `3.585` (`514.5`) | `3.504` (**`718.3`**) | **`6/6 PASS`** |
| **`ours_v2` `T=2 ω=0.0`** | `1,179/1,319` (`89.39%`) | `262.2s` / `374.1` | `3.116` | **`4.205`** (`203.6`) | `3.561` (`411.2`) | **`3.705`** (`610.6`) | **`6/6 PASS`** |
| **`ours_v2` `T=2 ω=0.3`** | `1,176/1,319` (`89.16%`) | `263.1s` / `376.0` | `3.144` | `4.094` (`204.5`) | `3.617` (`411.8`) | `3.631` (`625.3`) | **`6/6 PASS`** |

All three v2 arms passed **6/6** checks in [`scripts/retention_probe.py`](scripts/retention_probe.py): single-tool DSML call, multi-tool typed DSML call, raw strict JSON, thinking-mode JSON, non-thinking chat with zero `<think>` tag leak, and multi-turn recall.

### 2.3. Head-to-Head Paired Comparisons & Hard Problem Wins

| Paired Comparison (`A` vs `B`) | Score (`A` vs `B`) | Paired Wins (`onlyA / onlyB`) | Exact McNemar `p` | All-Paired Wall Ratio (`B/A`) | `B` Faster (All) | Jointly Solved (`n`) | Joint Wall Ratio (`B/A`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock vs **`ours_v2 T=1 CTRL`** | `79` vs **`83`** | `3 / 7` | `0.3438` | **`0.861×`** | **`66/99`** | `76` | **`0.891×`** |
| Stock vs **`ours_v2 T=2 ω=0.0`** | `79` vs **`86`** | `5 / 12` | `0.1435` | `1.104×` | `41/99` | `74` | `1.137×` |
| `r5a T=2 ω=0.0` vs **`ours_v2 T=2 ω=0.0`** | `78` vs **`86`** | `3 / 11` | **`0.0574`** | `1.112×` | `37/99` | — | — |
| `r5a T=1 CTRL` vs **`ours_v2 T=2 ω=0.0`** | `82` vs **`86`** | `4 / 8` | `0.3877` | `1.387×` | `18/99` | `78` | `1.441×` |
| `ours_v2 T=1 CTRL` vs **`ours_v2 T=2 ω=0.0`** | `83` vs **`86`** | `4 / 7` | `0.5488` | `1.282×` | `22/99` | `79` | `1.288×` |
| `ours_v2 T=1 CTRL` vs `ours_v2 T=2 ω=0.3` | **`83`** vs `71` | `16 / 4` | **`0.0118`** | `1.339×` | `26/99` | `67` | `1.197×` |

**Notable hard-problem separations (`R13`):**
- **`abc392_g` (`R13`):** Stock `1/3` (`265.4s`), `r5a T=1` `0/3`, `ours_v2 T=1` `0/3` (`3× TLE` at `236.0s`), **`ours_v2 T=2 ω=0.0` `3/3` in `215.5s` avg** (consistently found the fast algorithm with zero timeouts).
- **`arc194_e` (`R13`):** Stock `0/3`, `r5a T=1` `0/3`, `ours_v2 T=1` `0/3`, **`ours_v2 T=2 ω=0.0` `1/3`** (only arm among the four to solve it).
- **`3701`, `abc397_g`, `arc194_b`, `arc193_a` (`R13`):** Both `ours_v2` arms swept **`3/3`** across all four problems, beating Stock's `2/3` on every one and running `~55–115s` faster per problem on `3701`, `abc397_g`, and `arc194_b`.

---

## 3. Architecture & Fast v2 Training Pipeline

```mermaid
flowchart LR
    subgraph FrozenStem["Frozen Stem (Offline NVMe Cache, 24-thread os.pread Engram)"]
        S0["Layers 0-20<br/>36 shards, 128 GB<br/>Boundary-20 State (h_20, KV, topk)"]
    end

    subgraph Tail["Trainable Tail (4-GPU 1F1B Pipeline [5,5,5,4], Triton MXFP4 Grouped GEMMs)"]
        A["Anchor<br/>Layers 20-23<br/>(Frozen)"]
        E["Entry Residual Mixer<br/>entry.p1.{a,b,gm,gs}<br/>rank=128, 4x mHC"]
        C["Core Layers 24-35<br/>Rank-16 LoRA (alpha=32)<br/>8 targets/layer"]
        D["Coda Layers 36-39<br/>Rank-16 LoRA (alpha=32)<br/>Folded at inference"]
        A -->|"Pass 1 (p=0)"| C
        C -->|"T=2 loop back"| E
        E -->|"Pass 2 (p=1, LoRA on)"| C
        C --> D
    end

    subgraph Loss["Loss + Stock Anchor"]
        KL["Pre-Cached Stock Top-128 KL<br/>lambda=0.2 (KL-only on sft_chat)"]
        CE["On-Policy Shortest-Correct RFT CE<br/>+ early_think=0.5 guard"]
    end

    S0 --> A
    D --> KL
    D --> CE
```

### 3.1. Why `ours_v2 T=2 (ω=0.0)` Beats Both Matched `T=1 CTRL` and Upstream `r5a T=2`

In our Stage 0 baseline reproduction, upstream `r5a T=2 ω=0.0` (`78/99`) actually trailed its own `T=1 CONTROL` (`82/99`) by `-4.04pp` and dropped to `25/39 (64.1%)` on `R13`. Our Round 1 v2 training reversed that completely (`86/99` vs `83/99`, **`33/39 = 84.6%`** on `R13`, **`96.6%` non-cap accuracy**) via five coordinated changes:

1. **100% Intact On-Policy RFT + Fixed `<think>` Preservation:** Generated `319` Docker-verified shortest-correct on-policy traces (`190` code + `129` math) directly from Stock DeepSeek-V4.1-Flash, combined with verified coding/math and KL-only chat (`1,412` manifest entries, `3.53M` effective tokens up to `8K` with `2×` on-policy RFT oversampling). Preserved `<think>...</think>` reasoning spans verbatim (`100%` EOS-terminated, `0` truncated).
2. **Pre-Cached Stock Top-128 Sparse KL (`λ=0.2`) + KL-Only Chat Retention:** Exported exact Stock top-128 logprobs + `p(</think>)` + `p(EOS)` sidecars (`2.1 GB`) alongside the L20 cache, anchoring general behavior and preserving DSpark speculative acceptance (`τ = 4.205` at `c=1`, `3.705` at `c=8` — `+7.4%` faster decode than `r5a T=2`). Chat rows (`sft_chat`) take KL loss only (`is_retention=True`, zero CE overwrite).
3. **3-Way AdamW Parameter Groups:** Differentiated learning rates let the loop entry gate open cleanly in `300` steps without perturbing the core/coda LoRA:
   - Core + Coda LoRA (`rank=16, scale=2.0`, `wq_a/wq_b/wkv/wo_a/wo_b/shexp_w1/w3/w2`): `lr = 3e-5`, `wd = 0.01`
   - Entry mixer projections (`entry.p1.{a,b}`): `lr = 1e-4` (`3.33×`), `wd = 0.01` → learned `entry.p1.b` L2 `= 1.4036`
   - Entry gates (`entry.p1.{gm,gs}`): `lr = 6e-4` (`20×`), **`wd = 0.0`** → learned `entry.p1.gs` L2 `= 1.3378`, `abs_mean = 0.0075`
4. **Early-`</think>` Guard (`early_think_weight=0.5`):** Penalized premature `</think>` probability spikes inside the first `1024` tokens of reasoning traces (`th` converged to `0.00000`, `0` non-cap empty stops at `ω=0.0`).
5. **Trained Pure `T=2` (and Matched `T=1 CTRL`) Side-by-Side from Fresh Stock Init (`300` steps, `grad_accum=4`):** Across the final 50 matched steps, `t2_loop` converged to `ce=0.4796` vs `t1_ctrl`'s `ce=0.4890` (`-0.0094` nats), `kl=0.0587` vs `0.0515`.

### 3.2. Fast v2 SM80 Training Engine (`2.4×` Speedup, `0.00e+00` Parity)

Training a `476 GB` MoE tail on `160 W` CMP 170HX cards (4 GPUs per arm, running `T=1 CTRL` on GPUs `0–3` and `T=2` on GPUs `4–7` simultaneously) initially took `~64–66 s/step`. Re-engineering the trainer brought it down to **`25.8 s/step` (`T=1`)** and **`29.7 s/step` (`T=2`)** (`2.2–2.6×` faster, `300` steps in `129–148 min`) with verified `0.00e+00` loss and gradient parity against serial execution:

- **True 4-GPU 1F1B Micro-Batch Pipelining (`[5,5,5,4]` stage split):** Balanced VRAM across GPUs `4–7` (`49–67 / 81.9 GiB`, zero OOMs) with Stage-0 activation checkpointing and adaptive `ckpt_above_seqlen=1536`.
- **Fused SM80 Triton W4A16 MXFP4 Grouped GEMMs:** Pure-GPU zero-sync tile table + fused `_mxfp4_grouped_nt` / `_mxfp4_grouped_nn` Triton kernels for routed MoE experts, saving `gate/up` activations in-memory for `m_tot <= 12288`.
- **Fused 20-Iteration 4×4 Sinkhorn Triton Kernel + BF16 Tensor-Core Sparse MLA & Indexer:** Eliminated Python loop overhead across 19 tail mHC blocks.
- **24-Thread `os.pread` + `POSIX_FADV_RANDOM` Engram Cache Reader:** Replaced `QD=1` `mmap` random faults (`105 tok/s`) with `305K` cold rows/s (`1,180 tok/s` combined L0–20 cache export).

### 3.3. Why `LoopCD-Hidden` (`ω=0.3`) Fails at `T=2`

Both `r5a T=2 ω=0.3` (`5` non-cap `empty=True`) and `ours_v2 T=2 ω=0.3` (`4` non-cap `empty=True`, `86/99 → 71/99`, `p=0.0118` vs `T=1 CTRL`) exhibit the exact same failure signature: `finish_reason=stop`, `content_chars=0`, immediately after `</think>` with thousands of reasoning tokens intact. Extrapolating `h_2 + 0.3(h_2 - h_1)` at inference time occasionally amplifies the stopping/EOS subspace and perturbs deep-pass calibration (`non-cap acc: 96.6% → 85.5%`). Serving `T=2` at **`ω=0.0`** eliminates every empty stop while delivering the highest score of all 7 arms.

---

## 4. Quickstart: Downloading & Serving the Published LoRAs

### 4.1. Download and Verify SHA256 Checksums

```bash
bash scripts/download_adapters.sh
```

Or download a single bundle directly from [Release `v1.0-round1`](https://github.com/repeaterdroid/dsv41-loop-rft/releases/tag/v1.0-round1):

```bash
# Option A: Max accuracy (86.87% LCB v6, T=2 omega=0.0)
curl -fLO https://github.com/repeaterdroid/dsv41-loop-rft/releases/download/v1.0-round1/dsv41-loop-r1-t2-loop.tar.gz
tar -xzf dsv41-loop-r1-t2-loop.tar.gz

# Option B: Max speed + GSM8K (83.84% LCB v6, 90.37% GSM8K, 0.861x Stock wall, T=1 CONTROL)
curl -fLO https://github.com/repeaterdroid/dsv41-loop-rft/releases/download/v1.0-round1/dsv41-loop-r1-t1-ctrl.tar.gz
tar -xzf dsv41-loop-r1-t1-ctrl.tar.gz

# Verify integrity against repo manifest
sha256sum -c adapters/SHA256SUMS.txt --ignore-missing
python3 scripts/verify_bundle.py dsv41-loop-r1-t2-loop
```

### 4.2. vLLM Serving Environment (`dsv41_loop` Plugin)

Mount the extracted directory at `/adapters/active` and set the `dsv41_loop` environment variables:

```bash
# For dsv41-loop-r1-t2-loop (86.87% LCB v6 — recommended for max accuracy)
DSV41_LOOP_DIR=/adapters/active
DSV41_LOOP_DEPTH=2
DSV41_LOOP_ZERO=0
DSV41_LOOP_CD_OMEGA=0.0        # IMPORTANT: keep at 0.0 (do not use 0.3)
DSV41_LOOP_FOLD_CODA=1
DSV41_LOOP_TRITON_OPS=1
DSV41_LOOP_ALLOW_CUDAGRAPH=1
DSV41_LOOP_ALLOW_BOUNDED_REPLAY=1
DSV41_LOOP_LORA_DTYPE=bf16
```

```bash
# For dsv41-loop-r1-t1-ctrl (83.84% LCB v6, 90.37% GSM8K, 0.861x wall — loop.json has "control": true)
DSV41_LOOP_DIR=/adapters/active
DSV41_LOOP_DEPTH=1
DSV41_LOOP_ZERO=0
DSV41_LOOP_CD_OMEGA=0.0
DSV41_LOOP_FOLD_CODA=1
DSV41_LOOP_TRITON_OPS=1
DSV41_LOOP_ALLOW_CUDAGRAPH=1
DSV41_LOOP_ALLOW_BOUNDED_REPLAY=1
DSV41_LOOP_LORA_DTYPE=bf16
```

### 4.3. Verify Live Endpoint Retention

```bash
python3 scripts/retention_probe.py --base-url http://127.0.0.1:8002 --model dsv41-loop --arm my_check --out retention_out.json
```

---

## 5. Round 2 Roadmap (In Progress)

In Round 1 (`≤8K` traces, `300` steps), **10 of `ours_v2 T=2 ω=0.0`'s 13 total LiveCodeBench failures (`77%`) were `32K` token cap-hits** — whenever it finished within `32K` tokens, it passed **`86/89 (96.6%)`**. Round 2 is currently underway with:
- A **`1K → 32K` full-spectrum** 100% on-policy verified dataset (`680` unique traces evenly spanning `1K–4K`, `4K–8K`, `8K–16K`, `16K–32K`, and DSML/chat retention; `0` overlap verified across all `175` LiveCodeBench v6 and `1,324` GSM8K problems).
- **`600` training steps** (`~3.76` epochs) with `32K`-capable Stock KL sidecars and lossless block-packed `cand_20` NVMe caching.
- Goal: cut the remaining long-horizon `32K` cap-hits and push `T=2 ω=0.0` wall-clock down near Stock while lifting both `T=1 CTRL` and `T=2 ω=0.0` Pass@1 further.

---

## 6. Repository Layout

- `adapters/` — `loop.json`, `core/adapter_config.json`, `coda/adapter_config.json`, and `SHA256SUMS.txt` for both published Round 1 v2 bundles (weights hosted as Release `v1.0-round1` assets).
- `results/` — Exact JSON summaries (`lcb_*_summary.json`, `compare_*.json`, `gsm8k_all_arms_summary.json`, `*_dspark.json`, `*_retention.json`) for all 7 evaluated arms.
- `scripts/` — [`download_adapters.sh`](scripts/download_adapters.sh), [`verify_bundle.py`](scripts/verify_bundle.py), and [`retention_probe.py`](scripts/retention_probe.py).

## Acknowledgments

Built on the `sushi-dsv41-loop-v1` loop architecture and `dsv41_loop` vLLM serving plugin (`jasontitus/mlx-stq-trainer`, `jasontitus/dsv41-loop-eval`) and the CMP 170HX EXL3/DSpark serving stack (`morrowmake/vllm-cmp170hx`).
