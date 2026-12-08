# DeepSeek-V4.1-Flash Recurrent-Depth Loop Adapters (`sushi-dsv41-loop-v1` & `v2`)

**Base Model:** DeepSeek-V4.1-Flash-1017 (`40` layers, `5120` hidden, `4×` mHC hyper-connections, Sparse MLA + SWA + Engram; trained against `476 GB` MXFP4/MXFP8 base, served via EXL3 `2.9-bpw` hybrid + DSpark speculative decoding)  
**Hardware:** `8× NVIDIA CMP 170HX` (`GA100` SM80, `624 GiB` HBM2e — GPU 0 `64 GB`, GPUs 1–7 `80 GB` — `160 W`/card baseline, `1,280 W` total cluster cap with [`gpu-power-pool`](https://github.com/repeaterdroid/gpu-power-pool) dynamic `300 W` boost pooling in Round 2)  
**Published Round 1 Adapters ([Release `v1.0-round1`](https://github.com/repeaterdroid/dsv41-loop-rft/releases/tag/v1.0-round1)):**
- **`dsv41-loop-r1-t2-loop`** (`T=2, ω=0.0`, `123 MB` `.tar.gz`): **`86/99 (86.87%)`** on 3-seed LiveCodeBench v6 (`all33 @high`) — **`+7.07pp`** over Stock, **`+8.08pp`** over upstream `r5a T=2`, **`+3.03pp`** (`+4/39` on `R13` hard) over matched `T=1 CONTROL`, **`96.6%` (`86/89`) non-cap accuracy**, `0` timeouts, `0` empty stops.
- **`dsv41-loop-r1-t1-ctrl`** (`T=1 CONTROL`, `121 MB` `.tar.gz`): **`83/99 (83.84%)`** on LiveCodeBench v6 (`+4.04pp` vs Stock), **`90.37%`** full GSM8K (`1,192/1,319`, beating Stock `90.14%`), and **`0.861×` Stock wall-clock** (`179.7s` vs `208.6s`, faster on `66/99` paired runs).

**Round 2 In Progress ([Section 5](#5-round-2-in-progress-pass-0-untied-dynamic-depth-loop-adapters-sushi-dsv41-loop-v2)):**
- **`sushi-dsv41-loop-v2`** (`14,962` verified trajectories · **`137.22M` tokens** · `1K → 64K` context · `r=64` / `entry_rank=384` · **`5.90 TiB`** lossless `BF16` Boundary-20 cache): Upgrades from unadapted Pass-0 (`v1`) to **Pass-0-Untied Dynamic-Depth (`T ∈ {1, 2, 3}` from one resident bundle)** across 9 multi-turn agentic, full-spectrum reverse-engineering, software-engineering, tool-calling, and STEM reasoning domains, followed by **Prefix-Forked `Step-RPO` (`π₁`)** and **Self-Play Outer Iteration-2 `ReST^EM` (`π₂`)**, evaluated against [`Frontier-RE-Agent-Bench v1.0`](https://github.com/repeaterdroid/frontier-re-agent-bench) (`340` air-gapped Docker tasks).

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

![Round 1 LiveCodeBench v6 Accuracy Gains](assets/chart1_lcb_accuracy_breakdown.png)

![Accuracy vs. Latency Pareto Frontier](assets/chart2_pareto_accuracy_vs_latency.png)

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

![Failure Anatomy, GSM8K Retention & DSpark Speculative Speed](assets/chart3_failure_modes_and_retention.png)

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

## 3. Round 1 Training Details

### 3.1. Architecture & Fast v2 Training Pipeline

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

### 3.2. Round 1 Dataset Composition (`<= 8K`, Zero Truncation, Zero Contamination)

We constructed an `8K`-capped dataset (`drop_not_truncate=True`, `0` encode errors, `0` contaminated examples, `100%` EOS-terminated, `<think>...</think>` reasoning spans preserved verbatim) anchored by **319 verified on-policy shortest-correct RFT traces** generated directly from Stock DeepSeek-V4.1-Flash (`190` Docker-verified coding solutions + `129` SymPy-verified math solutions), oversampled `2×` in the cache manifest (`1,124` unique train / `115` val → **`1,412` manifest entries**, **`3,532,941` effective tokens**; sequence lengths `min=37, p50=1,663, p90=6,381, max=8,171`).

| Domain Bucket | Unique (Train / Val) | Manifest Entries | Effective Tokens | Mean Seq Len | Mean Asst Tok | `p50 / p90 / max` | `<think>` Rows | Loss Mode |
|---|---:|---:|---:|---:|---:|---|---:|---|
| **`rft_code`** *(on-policy, Docker)* | `190` (`171 / 19`) | `342` (`2×`) | `864,058` | `2,526.5` | `1,921.4` | `1,983 / 5,098 / 6,656` | `190/190` (`100%`) | CE + Stock KL + Early-Think |
| **`rft_math`** *(on-policy, SymPy)* | `129` (`117 / 12`) | `234` (`2×`) | `614,594` | `2,626.5` | `2,470.7` | `2,382 / 4,882 / 6,815` | `129/129` (`100%`) | CE + Stock KL + Early-Think |
| **`sft_code`** *(verified code CoT)* | `220` (`200 / 20`) | `200` (`1×`) | `1,005,086` | `5,025.4` | `4,321.7` | `5,001 / 7,713 / 8,171` | `220/220` (`100%`) | CE + Stock KL + Early-Think |
| **`sft_agentic`** *(DSML tools)* | `260` (`240 / 20`) | `240` (`1×`) | `396,002` | `1,650.0` | `899.5` | `1,342 / 3,351 / 5,736` | `1/260` | CE + Stock KL |
| **`sft_math`** *(concise math)* | `160` (`144 / 16`) | `144` (`1×`) | `93,108` | `646.6` | `586.6` | `581 / 1,163 / 2,062` | `0/160` | CE + Stock KL |
| **`sft_long_ctx`** *(long context)* | `80` (`72 / 8`) | `72` (`1×`) | `494,614` | `6,869.6` | `200.5` | `6,863 / 6,957 / 7,453` | `0/80` | CE + Stock KL |
| **`sft_chat`** *(retention anchor)* | `200` (`180 / 20`) | `180` (`1×`) | `65,479` | `363.8` | `322.1` | `299 / 692 / 2,414` | `0/200` | **KL-only (`CE = 0`)** |
| **Total** | **`1,239` (`1,124 / 115`)** | **`1,412`** | **`3,532,941`** | `2,502.1` | — | `1,663 / 6,381 / 8,171` | `540` | — |

- **Offline Boundary-20 (`L0–20`) NVMe Cache:** `36` safetensors shards (`128 GB`) exported from the frozen `476 GB` MXFP4/MXFP8 base (`StemRunner` `[4,6,5,6]` split + 24-thread `os.pread` + `POSIX_FADV_RANDOM` Engram lookup at `305K` cold rows/s / `1,180 tok/s`).
- **Pre-Cached Stock Top-128 KL Sidecars:** `36` matching `stock_shard_*.safetensors` files (`~2.1 GB`, exported at `~1,800 tok/s`) storing exact Stock top-128 log-probabilities (with residual tail-mass KL accounting), `p(</think>)`, and `p(EOS)` — eliminating the redundant Stock `L24–39` forward pass and second `129,280`-vocab softmax on every step.

### 3.3. Hyperparameters, Optimizer & Side-by-Side Configuration

Both `t1_ctrl` (`GPUs 0–3`) and `t2_loop` (`GPUs 4–7`) were trained **fresh from Stock initialization** in parallel on the exact same NVMe cache, seed (`42`), data ordering, and loss weights:

| Parameter | `dsv41-loop-r1-t1-ctrl` (`T=1 CONTROL`) | `dsv41-loop-r1-t2-loop` (`T=2 LOOP`) |
|---|---|---|
| **Loop Depth / Control** | `control=True`, `fixed_depth=1` | `control=False`, `fixed_depth=2` |
| **Trainable Layers** | Core `L24–35` + Coda `L36–39` (16 layers) | Entry `p1` (`L24`) + Core `L24–35` + Coda `L36–39` |
| **LoRA Config** | `rank=16`, `scale=2.0` (`alpha=32`), 8 targets (`wq_a, wq_b, wkv, wo_a, wo_b, shexp_w1, shexp_w3, shexp_w2`) | Identical (`360` core tensors + `120` coda tensors) |
| **Entry Mixer (`entry.p1`)** | Inactive / zeroed (`control=True`) | `entry_rank=128`, `hidden=5120`, `hc_mult=4` (`a, b, gm, gs`) |
| **Steps / Batch / Effective** | `300` steps, `batch_size=1`, `grad_accum=4` (`1,200` sequences ≈ `0.85` epoch) | Identical (`300` steps, `1,200` sequences) |
| **3-Way AdamW LRs** | LoRA `3.0e-5` (`wd=0.01`) | LoRA `3.0e-5` (`wd=0.01`), Entry mixer `a,b`: `1.0e-4` (`3.33×`, `wd=0.01`), Entry gates `gm,gs`: `6.0e-4` (`20×`, **`wd=0.0`**) |
| **Schedule / Clip / Betas** | `20`-step linear warmup → cosine decay to `3.0e-6`, `betas=(0.9, 0.95)`, `max_grad_norm=1.0` | Identical |
| **Regularization & Guards** | `kl_weight=0.2` (Stock top-128), `kl_only_domains=sft_chat`, `early_think_weight=0.5`, `short_trace_think_cutoff=1024`, `loss_chunk_size=512` | Identical (`contraction=0`, `cd_consistency=0`, `halting=0`) |
| **Pipeline & Activation Ckpt** | 4-GPU 1F1B `[5,5,5,4]` on GPUs `0–3`, Stage-0 ckpt + `ckpt_above_seqlen=1536` | 4-GPU 1F1B `[5,5,5,4]` on GPUs `4–7`, Stage-0 ckpt + `ckpt_above_seqlen=1536` |
| **Wall-Clock / Step Speed** | **`129.1 min`** (`25.83 s/step`), `160 W` cap | **`148.4 min`** (`29.67 s/step`, `49–67 / 81.9 GiB`), `160 W` cap |

### 3.4. Training Curves (`t1_ctrl` vs `t2_loop`, 50-Step Buckets)

![Round 1 Training Dynamics & Problem-Level Hard Wins](assets/chart4_training_curves_and_r13_wins.png)

Across every single 50-step window on identical shuffled sequences, `t2_loop` achieved consistently lower cross-entropy than `t1_ctrl` (`-0.007` to `-0.012` nats), `early_think` penalty stayed at `0.00000`, the residual gate `gs` opened smoothly from `0.0000 → 0.0038`, and the loop step ratio `sr` converged cleanly around `0.22–0.25`:

| Steps | `t1_ctrl` Loss / CE / KL | `t1_ctrl` `dt` | `t2_loop` Loss / CE / KL | `t2_loop` `ΔCE` vs `t1` | `t2_loop` `th` | `t2_loop` `gs` (end) | `t2_loop` `sr` | `t2_loop` `dt` | LR (end) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1–50` | `0.5363 / 0.5320 / 0.0217` | `26.69s` | `0.5256 / 0.5204 / 0.0258` | **`-0.0116`** | `0.00000` | `0.0023` | `0.179` | `30.96s` | `2.93e-5` |
| `51–100` | `0.4830 / 0.4754 / 0.0378` | `24.42s` | `0.4742 / 0.4644 / 0.0488` | **`-0.0110`** | `0.00000` | `0.0030` | `0.247` | `28.26s` | `2.50e-5` |
| `101–150` | `0.4993 / 0.4900 / 0.0464` | `28.39s` | `0.4914 / 0.4811 / 0.0517` | **`-0.0089`** | `0.00000` | `0.0034` | `0.237` | `32.36s` | `1.82e-5` |
| `151–200` | `0.4860 / 0.4766 / 0.0472` | `22.88s` | `0.4786 / 0.4678 / 0.0538` | **`-0.0088`** | `0.00000` | `0.0036` | `0.244` | `26.80s` | `1.08e-5` |
| `201–250` | `0.4651 / 0.4560 / 0.0456` | `26.84s` | `0.4593 / 0.4492 / 0.0508` | **`-0.0068`** | `0.00000` | `0.0037` | `0.219` | `31.00s` | `5.15e-6` |
| `251–300` | `0.4993 / 0.4890 / 0.0515` | `25.75s` | `0.4913 / 0.4796 / 0.0587` | **`-0.0094`** | `0.00000` | `0.0038` | `0.247` | `28.67s` | `3.00e-6` |

### 3.5. Learned Weight Diagnostics (`ours_v2` vs Upstream `r5a`)

| Adapter | Core `lora_b` Mean / Max L2 | Coda `lora_b` Mean / Max L2 | `entry.p1.b` L2 (`abs_mean`) | `entry.p1.gm` L2 (`abs_mean`) | `entry.p1.gs` L2 (`abs_mean`, `max`) |
|---|---:|---:|---:|---:|---:|
| **`ours_v2 T=1 CTRL`** | `0.1152 / 0.4901` | `0.1129 / 0.4891` | `0.0000` (`0.00000`) | `28.6219` (`0.20000`) | `0.0000` (`0.00000`, `0.00000`) |
| **`ours_v2 T=2 LOOP`** | `0.0934 / 0.4151` | `0.1020 / 0.4524` | **`1.4036`** (`0.00139`) | `29.2507` (`0.20421`) | `1.3378` (`0.00750`, `0.03511`) |
| **`r5a` *(upstream, 400 steps)*** | `0.0737 / 0.2806` | `0.1028 / 0.3798` | `1.3928` (`0.00136`) | `3.9236` (`0.02156`) | `2.8475` (`0.01606`, `0.08389`) |

Notice how our 3-way LR (`1e-4` mixer / `6e-4` gates, `wd=0.0`) moved `entry.p1.b` to virtually the exact same L2 norm (`1.4036` vs `r5a`'s `1.3928`) in 300 steps while preserving `gm ≈ 0.20` (`0.171–0.243`) and opening `gs` conservatively (`max=0.035`), which kept DSpark acceptance (`τ=4.205` at `c=1`, `τ=3.705` at `c=8`) and non-cap accuracy (`96.6%`) dramatically higher than `r5a T=2`.

### 3.6. Verification Gates & Fast v2 SM80 Engine Engineering (`2.4×` Speedup)

Before training, the trainer passed two strict correctness gates:
- **Blocker 1 Trainer/Serving Parity Gate:** Verified the MXFP4/MXFP8 trainer forward pass against live EXL3 `2.9-bpw` vLLM serving traces (`97.4–98.1%` top-1 agreement, `100%` top-5 agreement).
- **CUDA Test & 1F1B Gradient Parity Gate:** `30/30` CUDA unit tests passed (`0` skips), and real 2-GPU CUDA 1F1B execution matched serial execution with **`loss_diff = 0.00e+00`** and **`max_grad_diff = 0.00e+00`** on both `T=1 CTRL` and `T=2 LOOP`.

Training a `476 GB` MoE tail on `160 W` CMP 170HX cards initially ran at `~64–66 s/step`. Re-engineering the trainer cut step time to **`25.83 s/step` (`T=1`)** and **`29.67 s/step` (`T=2`)** (`2.2–2.6×` speedup):
- **True 4-GPU 1F1B Micro-Batch Pipelining (`[5,5,5,4]` stage split):** Eliminated the 75% serial pipeline bubble across 4 GPUs per arm with Stage-0 activation checkpointing and adaptive `ckpt_above_seqlen=1536` (`49–67 / 81.9 GiB` VRAM, zero OOMs).
- **Fused SM80 Triton W4A16 MXFP4 Grouped GEMMs:** Pure-GPU zero-sync tile table + fused `_mxfp4_grouped_nt` / `_mxfp4_grouped_nn` Triton kernels for routed MoE experts, caching `gate/up` activations in-memory for `m_tot <= 12288`.
- **Fused 20-Iteration 4×4 Sinkhorn Triton Kernel + BF16 Tensor-Core Sparse MLA & Indexer:** Eliminated Python loop overhead across 19 tail mHC blocks.
- **24-Thread `os.pread` + `POSIX_FADV_RANDOM` Engram Cache Reader:** Replaced `QD=1` `mmap` random faults (`105 tok/s`) with `305K` cold rows/s (`1,180 tok/s` combined L0–20 cache export).

### 3.7. Why `LoopCD-Hidden` (`ω=0.3`) Fails at `T=2`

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

## 5. Round 2 (In Progress): Pass-0-Untied Dynamic-Depth Loop Adapters (`sushi-dsv41-loop-v2`)

While Round 1 validated that recurrent latent refinement (`T=2, ω=0.0`) outperforms a matched-parameter single-pass adapter (`T=1 CONTROL`) by **`+3.03pp` overall and `+10.2pp` (`+4/39`) on `R13` hard problems** using only `≤ 8K` single-turn traces (`3.53M` tokens), **10 of Round 1's 13 LiveCodeBench failures (`77%`) were `32K` token cap-hits** (`96.6%` non-cap accuracy), and Round 1 covered neither `16K–64K` multi-turn agentic execution nor systems-level reverse engineering.

**Round 2 (`sushi-dsv41-loop-v2`)** scales post-training by **`38.8×` in token volume (`137.22M` tokens across `14,962` verified trajectories)**, **`8×` in sequence length (`1K → 64K`)**, and **`4×` in LoRA rank (`r=64`, `entry_rank=384`)**, while introducing a **Pass-0-Untied recurrent architecture** capable of serving **`T ∈ {1, 2, 3}` dynamically from a single adapter bundle**.

### 5.1. Round 1 → Round 2 Scaling Overview

| Dimension | Round 1 (`sushi-dsv41-loop-v1`, Published) | Round 2 (`sushi-dsv41-loop-v2`, Active Run) | Scale / Upgrade |
|---|---|---|---|
| **Encoded Dataset (`Train / Val`)** | `1,239` (`1,124` train / `115` val) | **`14,962` (`14,662` train / `300` stratified val)** | **`12.1×` trajectories** |
| **Token Volume & Context Window** | `3.53M` tokens (`max = 8,171`) | **`137.22M` tokens (`p95 = 27,308`, `max = 63,862`)** | **`38.8×` tokens · `8×` context** |
| **Lossless `BF16` Boundary-20 Cache** | `128 GB` (`36` local NVMe shards) | **`5.90 TiB` (`6,042.4 GiB` across local NVMe + `5GbE` `HTTP 206` tier)** | **`47.2×` pure `BF16` cache** |
| **LoRA & Residual Mixer Capacity** | `rank=16` (`alpha=32`), `entry_rank=128` (`136 MB`) | **`rank=64` (`scale=1.0` rsLoRA), `entry_rank=384` (`~500 MB`)** | **`4×` LoRA rank · `3×` mixer** |
| **Loop Architecture & Serving Depth** | Unadapted Stock Pass-0; separate `T=1` & `T=2` bundles | **Pass-0-Untied (`core_p0` + `core_loop` + `entry.{p1,p2}`); dynamic `T ∈ {1, 2, 3}` in one bundle** | **Zero Pass-0 role entanglement** |
| **Domain Scope** | Single-turn code/math + short DSML/chat | **9-domain multi-turn Docker RE (`50%`), SWE, Stateful Tool Sagas, STEM & `8K–32K` Retention (`50%`)** | **Full agentic `20`-turn loop** |
| **Optimization Pipeline** | Single-stage `T=2` RFT (`300` steps) | **Phase 1 (`T=1` + QR-SVD Soup) → Unified Phase 2 (`T=2,3` + Tail EMA) → `Step-RPO` (`π₁`) → Outer Iter-2 `ReST^EM` (`π₂`)** | **4-stage SFT + process RL** |
| **8-GPU `L20` Cache Export Speed** | `1,180 tok/s` (`160 W` static cap) | **`6,050–6,165 tok/s` (8-GPU async multi-stream pipeline + [`gpu-power-pool`](https://github.com/repeaterdroid/gpu-power-pool) `300 W` boost within `1,280 W`)** | **`~5.2×` export throughput** |
| **Held-Out Evaluation Benchmarks** | LCB v6 (`all33`), GSM8K (`1,319`), 6-check retention | **LCB v6, GSM8K, BFCL v3, IFEval, RULER `16K–64K` + [`Frontier-RE-Agent-Bench v1.0`](https://github.com/repeaterdroid/frontier-re-agent-bench) (`340` tasks)** | **Bare-loop + Antigravity parity** |

---

### 5.2. Architecture: Pass-0-Untied Dynamic-Depth Loop (`sushi-dsv41-loop-v2`)

In `sushi-dsv41-loop-v1`, Pass `p = 0` executed **unadapted Stock `L24–35`** (`lora_on = False`), forcing `core_lora` on `p ≥ 1` to simultaneously absorb `100%` of static beyond-base domain adaptation (multi-ISA reverse engineering, multi-file SWE, strict DSML tool schemas) *and* perform iterative latent-workspace refinement—compounding static domain shifts across `p = 1, 2` while requiring a separate `T=1` control bundle for single-pass serving.

**`sushi-dsv41-loop-v2`** decouples static domain competence from recurrent multi-pass reasoning on the **exact same Boundary-20 (`L20`) + Stock sidecar cache** (`+0` extra cache bytes, `0` base-weight re-quantization):

```mermaid
flowchart LR
    subgraph Cache["Two-Tier Lossless BF16 Cache (5.90 TiB)"]
        S0["Frozen Stem L0-20<br/>h_20, MLA KV, block-packed cand_20<br/>+ exact Stock label_logp & entropy"]
    end

    subgraph UntiedTail["Pass-0-Untied Trainable Tail (L24-39, r=64, entry_rank=384)"]
        A["Frozen Anchor<br/>Layers 20-23"]
        P0["Pass p=0 (Draft Pass)<br/>Core L24-35 + core_p0 (r=64)<br/>Trained Phase 1, Frozen Phase 2"]
        E1["Entry Mixer p1<br/>entry.p1.{a,b,gm,gs}<br/>rank=384, 4x mHC"]
        L1["Pass p=1 (Refinement 1)<br/>Core L24-35 + core_loop (r=64)"]
        E2["Entry Mixer p2<br/>entry.p2.{a,b,gm,gs}<br/>rank=384, 4x mHC"]
        L2["Pass p=2 (Refinement 2)<br/>Core L24-35 + core_loop (r=64)"]
        Coda["Readout Coda L36-39<br/>coda (r=64, Frozen Phase 2)<br/>Preserves DSpark ~50%+ accept"]

        A --> P0
        P0 -->|"T=1 (@none)"| Coda
        P0 -->|"s_0 (no_grad in Phase 2)"| E1
        E1 --> L1
        L1 -->|"T=2 (@low/@medium)"| Coda
        L1 -->|"s_1 (1-step trunc BPTT)"| E2
        E2 --> L2
        L2 -->|"T=3 (@high/@max)"| Coda
    end

    S0 --> A
```

Key architectural invariants of `sushi-dsv41-loop-v2`:
1. **Step-0 Bitwise Fixed-Point Continuity:** Phase 1 trains `core_p0` (`L24–35`, `r=64`) and `coda` (`L36–39`, `r=64`) at `T = 1`. Before Phase 2 Step 0, `core_p0` and `coda` are frozen (`requires_grad = False`), `core_loop` is warm-started via `core_loop ← core_p0.clone()`, and `entry.{p1, p2}` initialize at exact zero (`gs = 0, b = 0`). At Phase-2 Step 0, `T = 2` and `T = 3` emit **100% bitwise-identical logits to Phase 1 (`T = 1`)** (`0` transition loss spike), guaranteeing that every subsequent loss reduction arises strictly from multi-pass latent refinement.
2. **`torch.no_grad()` Pass-0 Acceleration (`33%` Faster `T=2`, `35%` Lower `64K` Peak VRAM):** Because both `anchor_h` and `core_p0` are frozen in Phase 2 and `Step-RPO`, Pass `p = 0` builds **zero autograd graph, zero activation checkpoints, and zero backward pass**—reducing core forward+backward evaluations per step from `6 → 4` at `T = 2` and `9 → 7` at `T = 3`.
3. **Effort-Coupled Dynamic Test-Time Compute From One Resident Bank (`~59 MB/GPU`):** Because `core_p0` and `coda` stay frozen during joint `T ∈ {2, 3}` (`50/50`) Phase-2 training, a single loaded vLLM adapter bank (`cd_omega = 0.0`) natively routes `reasoning_effort = "none" → T = 1` (`1.0×` latency, zero loop overhead), `low/medium → T = 2`, and `high/max → T = 3`, while keeping `L36–39` aligned with the shared `DSpark` speculative drafter and preserving `< 1.5 ms` CUDA-Graph `.copy_()` adapter hot-swapping.

---

### 5.3. Round 2 Dataset (`14,962` Verified Trajectories · `137,217,011` Tokens · `1K → 64K`)

Curated from **`18,121` execution-verified rollouts** down to **`14,962` encoded trajectories** (`14,662` train [`14,285` `≤ 32K` + `377` `32K–64K`] + `300` frozen validation, `drop_not_truncate=True`, `100%` EOS-verified, `14,321 / 14,337 = 99.89%` exact vLLM server `prompt_tokens` parity, `0%` overlap with all held-out benchmarks):

| Domain Slice | Train (`≤32K` / `>32K`) | Frozen Val | Total Encoded | Avg Turns | Avg Asst Tok | Verification & Curation Gate | Loss Mode |
|---|---:|---:|---:|---:|---:|---|---|
| **`gamere`** *(C++ vtables/ECS, Unity IL2CPP/C#, Java, Godot 3/4 `.pck`/`.gdc`/`GDExtension`, SPIR-V/BCn, Cross-ISA Matching Decomp)* | `2,694` (`2,669 / 25`) | `54` | **`2,748`** (`18.4%`) | `9.38` | `4,384` | `99.7%` in-loop offline Docker compiler/byte-match/vector verified (`graphics_shader_re` subfamily held out in Val) | CE + `0.2` Stock KL + Early-Think |
| **`softre`** *(Win64 `PE32+`, Stripped `Rust` & `Go`, Bytecode VMs/`.wasm`/Lua 5.4, Wire Protocols, `CFF`/`MBA`/`SIMD`, Android `JNI`/GDB)* | `2,430` (`2,178 / 252`) | `50` | **`2,480`** (`16.6%`) | `12.67` | `6,387` | `99.8%` in-loop offline Docker execution verified (`rust_go_re` subfamily held out in Val) | CE + `0.2` Stock KL + Early-Think |
| **`embeddedre`** *(Bare-Metal Cortex-M/RV32/SVD, `SPI`/`QSPI`/`NAND`/`.dtb`, `I2C`/`SMBus`, `UART`/ARM `SWD`, `JTAG`/CoreSight, `CAN-FD`/`UDS`/ECU `.dbc`)* | `2,204` (`2,190 / 14`) | `45` | **`2,249`** (`15.0%`) | `6.89` | `3,657` | `94.9%` in-loop offline Docker `dtc`/`cantools`/cross-ELF verified (`firmware_re` subfamily held out in Val) | CE + `0.2` Stock KL + Early-Think |
| **`swe`** *(Multi-File Systems & Terminal Repository Bugfixing across `C/C++`, `Rust`, `Go`, `Python`)* | `1,813` (`1,757 / 56`) | `37` | **`1,850`** (`12.4%`) | `12.15` | `4,005` | Standalone Docker test-suite verified + `0%` `≥3×` identical-command loop filter (*SWE-Prime*) | CE + `0.2` Stock KL + Early-Think |
| **`stateful_tool`** *(Multi-Turn Transactional REST/SQL/MCP Sagas + `690` Irrelevance/Missing-Arg Abstentions)* | `1,783` (`1,771 / 12`) | `36` | **`1,819`** (`12.2%`) | `4.12` | `785` | `100%` final DB state + rollback invariant verified; `≥ 38%` (`690`) strict tool-abstention guards | CE + `0.2` Stock KL |
| **`coding`** *(Competitive Algorithms: Best-of-2 `shortest_correct` + `CE ≤ 1.15`-Gated `R1-0528` CoTs)* | `1,323` (`1,323 / 0`) | `27` | **`1,350`** (`9.0%`) | `1.00` | `6,159` | Ephemeral air-gapped Docker unit-test verified; Best-of-2 shortest pass prevents `32K` cap-hit bloat | CE + `0.2` Stock KL + Early-Think |
| **`math`** *(Symbolic & Olympiad Proofs)* | `536` (`536 / 0`) | `11` | **`547`** (`3.7%`) | `1.00` | `3,157` | Deterministic `SymPy` / exact algebraic equivalence verified | CE + `0.2` Stock KL + Early-Think |
| **`science`** *(Graduate Physics, Chemistry & Quantitative STEM)* | `436` (`436 / 0`) | `10` | **`446`** (`3.0%`) | `1.00` | `2,424` | Programmatic numeric/symbolic tolerance + dual-verifier gated | CE + `0.2` Stock KL + Early-Think |
| **`retention`** *(`@none` Non-Thinking Chat + `8K–32K` Long-Context RAG/RULER Anchor)* | `1,443` (`1,425 / 18`) | `30` | **`1,473`** (`9.8%`) | `1.00` | `209` | `100%` pure unhinted Stock DS (`0` `<think>` leaks at `@none`) | **KL-only (`CE = 0`)** |
| **Total Round 2 Corpus** | **`14,662` (`14,285 / 377`)** | **`300`** | **`14,962`** | — | — | **`137,217,011` tokens (`≤4K`: `5,243` · `4K–8K`: `3,188` · `8K–16K`: `4,193` · `16K–32K`: `1,953` · `32K–64K`: `385`)** | — |

Three forensic dataset principles govern Round 2 curation:
- **Native Headless Sleigh / Ghidra C-Decompiler Inside All RE Sandboxes:** All offline RE Docker sandboxes ship system-wide `radare2 6.2.6` + `r2ghidra` (`pdg`) + `/usr/local/bin/decompile` (`77–268 ms` per offline C-pseudocode lift across stripped `x86-64`, `Win64 PE32+`, headerless `Cortex-M4` `.bin`, `RISC-V`, and `PowerPC` ECU binaries), grounding `7,477` (`50.0%`) multi-turn RE & decompilation trajectories in real tool execution (`loss_mask = 0` on all tool/compiler outputs).
- **Anti-Echo-Chamber Surprise & Evidence-First Clue Rationalization (`354` Hard Rescues):** Pure Pass-1 self-rollouts have low base prediction surprise (`CE ≈ 0.3–0.4`), under-stimulating the recurrent `entry.{p1,p2}` gates (`sr < 0.10`). Round 2 prunes trivial `2/2` canary solves, blends `CE ≤ 1.15`-gated `671B DeepSeek-R1-0528` competitive proofs for single-turn deductive surprise, and rescues `0/2` frontier misses via an **Evidence-First Clue Ladder**—re-rolling natively under Stock DeepSeek, stripping the clue, dropping any pre-evidence identifier leaks (`1,697` candidates rejected), masking meta-citation sentences while preserving `loss_mask = 1` on `</think>`, and enforcing an exact **`stock_ce ≤ 1.35` sidecar gate**.
- **Eliminating the `< 1,024`-Token `</think>` Termination Ratchet:** Lowering `short_trace_think_cutoff` from `1024 → 128` restores positive `</think>` termination gradients on concise `@low`/`@high` derivations while Best-of-2 `shortest_correct` selection prevents `32K` reasoning bloat.

---

### 5.4. 4-Stage Post-Training Pipeline (`Phase 1` → `Unified Phase 2` → `Step-RPO` `π₁` → `Outer Iter-2` `π₂`, With `RPO` Strictly Last)

1. **Stage 2A — Phase 1 Single-Pass Domain Specialist (`T = 1`, `core_p0` + `coda`, `600` Steps):**
   - Trained on `torchrun --nproc_per_node=8` (`DP=2 × PP=4` `[4,5,5,5]`, `grad_accum = 24` with intra-step cross-bucket/cross-domain interleaving = `48` sequences/step, `lr = 3.0e-5 → 3.0e-6`, `warmup = 60`, `0.2` exact Stock KL).
   - **Fast QR + `192×192` Rank-64 Orthonormal SVD Checkpoint Soup:** Merges `[76%, 88%, 100%]` milestone checkpoints ($\alpha = [0.25, 0.35, 0.40]$, `retained_energy ≥ 0.99`) factored as unit-orthonormal $A_{\text{soup}}$ and singular-scaled $B_{\text{soup}}$ (avoiding $\sqrt{S}$ small-singular-value gradient saddles), auto-selected against `best` and `final` on `val_l20_cache` (`300` traces) at `T = 1`.
2. **Stage 2B — Unified Phase 2 Multi-Depth Recurrent Refinement (`T ∈ {2, 3}` `50/50`, `550` Steps + `10`-Step `32K–64K` Tail Polish):**
   - Freezes `core_p0` and `coda`; co-adapts `core_loop` (`r=64`) and untied `entry.{p1, p2}` (`entry_rank = 384`, rsLoRA-scaled `mixer_lr_mult = 1.92×`, `gate_lr_mult = 20×` cold / `3×` warm) in a single cosine schedule (`550` steps on `≤ 32K` + capped `10`-step `lr = 3.0e-6` polish on the `377` `32K–64K` traces so long-horizon context generalizes without shifting the length prior).
   - Maintains an on-CPU `FP32` Cosine-Tail Polyak EMA (`β = 0.992` over the final `40%` of steps) and selects the winning checkpoint (`ema_final` vs. `best` vs. `final`) strictly on **mean active loop depth `0.5 * (val_ce_T2 + val_ce_T3)`**.
3. **Stage 2C — Nats-Per-Token Prefix-Forked `Step-RPO` (`1,000` Pairs Across `5` Failure Buckets, `100` Steps → Locks `π₁`):**
   - Pairs verified winners against matched-effort losers across `5` targeted failure modes (`reasoning_wrong_answer` [`427`], `hard_re_tool` [`200`], `anti_loop_caphit` [`190`], `horizon_20turn` [`119`], and container-snapshotted multi-turn `swe_p2p_fork` [`64`]), strictly excluding `val_task_ids` and masking shared prefix turns `1..k-1` to `loss_mask = 0` for exact suffix credit assignment.
   - Normalizes preference log-ratios in **nats per supervised token** (`β = 2.0`, eliminating the `8,000×` raw token-sum length bias on `32K` cap-hit losers), precomputes exact reference margins under $\pi_{\text{ref}} = \pi_{\text{Phase2-winner}}^{(d)}$ (`d ∈ {2, 3}`), and executes `y_win` (`+c + 0.5·CE_win + 0.1·KL_stock`) and `y_lose` (`-c + 0.1·KL_stock`) as sequential `1F1B` microbatches at **`1×` single-sequence VRAM**.
4. **Stage 2D — Self-Play Outer Iteration 2 (`45 / 45 / 10` Progressive-Horizon `128K` `ReST^EM` → Final `Group/Step-RPO`, `π₁ → π₂`):**
   - Following **Progressive Horizon Expansion** (*Long-MDR*, [arXiv:2610.05195](https://arxiv.org/abs/2610.05195)) from Iteration 1 (`1K → 64K`) to Iteration 2 (`1K → 128K`), Stage 2D serves `π₁` (`cd_omega = 0.0`) with `Adaptive-G (2 → 6)` sampling over the `~1,800`-task frontier hard pool (tasks where unhinted Stock scored `0/2`), exports `L20` shards only for new solves and `64K–128K` rows, and constructs a **zero-copy `45% / 45% / 10%` (`3,200`-sequence) stationary mixture**: **`45%` (`1,440`) new `≤ 64K` `π₁` frontier solves + `45%` (`1,440`) stratified 9-domain Iteration-1 replay + `10%` (`320`) `64K–128K` agentic long-horizon trajectories**.
   - **2026H2 Agent-Native `64K–128K` Internal Distribution (`40 / 30 / 15 / 15` Across `320` Sequences):** Rather than passive codebase dumps or uncompacted `<think>` history bloat, the `320` `64K–128K` rows allocate **`40%` (`128`)** to **`ICLR`-evicted multi-turn RE & systems SWE** ([arXiv:2609.29875](https://arxiv.org/abs/2609.29875) — prior-turn `<think>` blocks evicted once actions/observations materialize, matching test-time chat history and packing `3×` denser tool observations), **`30%` (`96`)** to **`CAMP-II` persistent-`/work` Bash file-memory exploration** ([arXiv:2611.14009](https://arxiv.org/abs/2611.14009) — creating, revising, and querying scratch notes/scripts in `/work` across `15–20`-file repos without custom memory APIs), **`15%` (`48`)** to **`MEMENTO` hindsight-verified context-folding handshakes** ([arXiv:2611.00244](https://arxiv.org/abs/2611.00244) — state-checkpoint summaries at `96K–112K` verified by downstream post-fold solve rates), and **`15%` (`48`)** to **`KL-only` (`CE = 0`) `64K–128K` RAG / RULER anchors**.
   - **Why `10%` Sequence Share (`2–3 / 24` Intra-Step Microbatches) Is Mathematically Optimal:** Because each microbatch loss $\mathcal{L}_m$ is normalized per supervised token (`1 / 24` step weight) while $\bar{T}_{\text{long}} \approx 92\text{K}$ vs. $\bar{T}_{\text{short}} \approx 9.2\text{K}$ (`10×` length ratio), a **`10.0%` sequence share yields a `52.6%` long-token share** (without letting long templates burn `91%` of FLOPs as a `50%` sequence share would) and assigns **`10.0%` per-step gradient weight**—matching the `~8–10%` position-sensitive `>64K` active parameter subspace (`L24/28/32` `64`-dim `q_pe` + `entry.{p1,p2}`, since global `L20` YOCO KV & the Sparse MLA Indexer are frozen, `9/12` `core_loop` layers are `128`-token local SWA, and `448/512` MLA query dims carry `0` RoPE). Supervising `loss_mask = 1` **strictly on concise (`1.2K–3.5K`-tok) final turns inside `[64K, 128K]`** concentrates `100%` of long-microbatch SNR onto `>64K` retrieval without shifting within-turn `</think>` length priors.
   - **Single Stationary `1 × PP=8` SFT Warmup Followed Strictly by `128K`-Inclusive Final `Group/Step-RPO`:** Runs `150`-step Continuation SFT on `1 × PP=8` (`[4,2,2,2,2,2,2,3]`, `grad_accum = 24`, `lr = 1.2e-5 → 1.2e-6`, `gate_lr_mult = 3.0`, frozen `core_p0 + coda`, `EMA = 0.99`), immediately followed by **`80`-step same-policy `Group/Step-RPO` (`lr = 8.0e-6`, `β = 2.0`, carrying `15–20%` prefix-masked `64K–128K` forks contrasting lossless vs. lossy `MEMENTO` compaction notes, `CAMP-II` `/work` file-memory reuse vs. context-thrashing re-reads, and late-turn verification vs. loop collapse) as the strictly final weight update** ([arXiv:2609.17848](https://arxiv.org/abs/2609.17848), [arXiv:2610.05195](https://arxiv.org/abs/2610.05195)), gated monotonically against `π₁` via 3-seed paired sign-flip tests.

---

### 5.5. Latent Loop Refinement vs. Tokenized `<think>` Compression

In Round 1 (`T=2, ω=0.0`), recurrent looping already reduced `32K` token cap-hits by **`37.5%` vs. Stock (`16 → 10`)**, even though Round 1 trained with SFT-only losses and `short_trace_think_cutoff = 1024` (which masked out positive `</think>` gradients on `< 1,024`-token turns). In Round 2 (`sushi-dsv41-loop-v2`), two balanced optimization forces govern how latent passes (`T = 2, 3` vs. `T = 1` at matched reasoning effort) compress wasted `<think>` tokens without collapsing valid derivations:

1. **Where `T = 2, 3` Compresses `<think>` Tokens & Episode Turns (`~15–30%` Reduction on Hard Search/Agentic Tasks):**
   - **Multi-Turn Hypothesis Accuracy Eliminates Wasted Recovery Turns (`75%+` of Corpus):** In `10–20`-turn reverse-engineering and systems-SWE episodes, token bloat is dominated by flawed early hypotheses (e.g., misidentifying a struct, vtable, or MMIO register offset on Turn 4 and burning `4–6` extra shell turns × `1,500+` `<think>` tokens debugging downstream symptoms). Refining ABI, opcode, and state invariants across latent passes `p = 0 → 1 → 2` *before* emitting each DSML tool call eliminates entire error-recovery turns (`4K–10K` fewer `<think>` tokens per solved episode).
   - **Fork-Token Disambiguation Suppresses Verbalized Backtracking:** Long `20K–32K` single-turn `<think>` chains on frontier algorithmic and STEM problems consist primarily of dead-end search branches followed by `"Wait, let me reconsider..."` self-correction spirals rather than linear proofs. Higher pass-`2/3` accuracy at uncertain fork tokens avoids entering dead-end branches, reaching a verified conclusion and triggering `</think>` thousands of tokens before the cap.
   - **Direct Anti-Bloat Preference Supervision (`Step-RPO` + `cutoff = 128` + Best-of-2 `shortest_correct`):** Lowering `short_trace_think_cutoff` from `1024 → 128` restores positive `</think>` termination gradients on concise tool/RE turns, while **`309 / 1,000` (`30.9%`)** of Stage 2C `Step-RPO` pairs (`190` `anti_loop_caphit` + `119` `horizon_20turn`) explicitly pair a concise verified pass against a rambling, cap-hit, or 20-turn-timeout failure on the **identical prompt and effort** under length-unbiased nats-per-token `RPO` (`β = 2.0`)—directly rewarding `T = 2, 3` for resolving search in latent workspace passes rather than token bloat.
2. **Why Clean Derivations Do Not Collapse — & Controlling for Simpson's Paradox in Evaluation:**
   - **Asymmetric Early-Stop Guard (`early_think_weight = 0.5` + `0.2` Stock KL):** Keeping $\text{ReLU}\bigl(p_{\theta}(\text{end-think}) - p_{\text{stock}}(\text{end-think})\bigr)^2$ (`0.5`) active prevents `T = 2, 3` from prematurely truncating `<think>` mid-derivation while Stock still assigns near-zero termination probability (avoiding the `ω = 0.3` empty-stop pathology documented in Section 3.7). Consequently, on straightforward single-turn problems where `T = 1` already follows a direct linear proof without backtracking, `T = 2, 3` preserves natural derivation cadence rather than artificially halving clean proofs.
   - **Matched-Effort & Jointly-Solved Accounting:** Because `T = 2, 3` solves additional frontier tasks that genuinely require `12–18` turns or `20K+` tokens where `T = 1` fails or aborts early (just as Round 1 `T=2` solved `86/99` at `15,777` mean tokens vs. `T=1 CTRL`'s `83/99` at `15,401`), raw *solved-only* token averages suffer from survivorship / Simpson's paradox. Round 2's pre-registered evaluation therefore measures `<think>` compression strictly across **(a) all-paired tasks**, **(b) cap-hit & 20-turn-timeout rates**, and **(c) jointly-solved tasks at fixed, matched reasoning effort (`T = 1` vs. `T = 2` vs. `T = 3`)**.

---

### 5.6. Systems Engineering Enabling `5.90 TiB` / `64K` Training on `8× CMP 170HX` (`1,280 W` Cap)

- **8-GPU Async Multi-Stream Pipelined `L20` Export (`6,050–6,165 tok/s`, `5.2×` Round 1):** Replaced synchronous single-example 4-stage execution (`2/8` GPUs active at a time, `2,068 tok/s`) with a thread-safe `IndexedCheckpoint` reader and 4-stage `Queue(maxsize=1)` + CUDA-event DMA pipeline across `2 × 4-GPU` workers (`[5,5,5,6]` Stem / `[5,5,5,4]` Tail), eliminating per-example `empty_cache()` sync barriers and driving all `8/8` GPUs simultaneously at **`98.5%` (`1,261 / 1,280 W`)** cluster power utilization under [`gpu-power-pool`](https://github.com/repeaterdroid/gpu-power-pool) (`160 W` base, `300 W` dynamic boost ceiling, `45–53 °C` core, `0` uncorrected ECC).
- **Two-Tier Local NVMe + `5GbE` `HTTP/1.1 206 Range` Lossless `BF16` Cache Streaming:** Rather than quantizing `h_20` to `FP8`, `100K`-token `safetensors` shards spill seamlessly past local NVMe capacity over wired `5GbE` to a multi-drive `HTTP/1.1 206 Partial Content` range server (`>300 MB/s` wire throughput + local `/tmp` ring prefetching vs. `~40 MB/s` trainer consumption = **`0.0 ms` GPU I/O stall** across all `5.90 TiB`).
- **Switch-Local `DP=2 × PP=4` Multi-Process `torchrun` & `SM80` `BF16` Tensor-Core LoRA Kernels:** Eliminates single-process Python GIL contention (`1` rank/GPU), keeps `≤ 32K` microbatches (`97.4%` of corpus) inside PCIe switch-local 4-GPU islands (`0` slow root-complex `PHB` crossings, `20 ms` `262 MB` BF16 LoRA AllReduce), replaces `O(T log T)` `64K` MLA candidate sorts with `torch.topk`, and runs all `r=64` LoRA and `256`-expert router projections on `SM80` `BF16` Tensor Cores (`FP32` register accumulation).

---

### 5.7. Zero-Overlap Held-Out Evaluation & Companion Benchmark ([`Frontier-RE-Agent-Bench v1.0`](https://github.com/repeaterdroid/frontier-re-agent-bench))

To evaluate Round 2 without benchmark saturation or agent-harness confounds, we built and open-sourced **[`Frontier-RE-Agent-Bench v1.0`](https://github.com/repeaterdroid/frontier-re-agent-bench)** (`340` air-gapped Docker tasks across a single calibrated **`100 Standard · 100 Hard · 140 Extreme`** difficulty gradient and `6` capability domains: byte-exact `-O2`/`-O3` C11, C++17 `_ZTV*`/`_ZThn` vtable, NVIDIA `SM80` `.cubin` SASS & `spirv-opt -O` shader decompilation; unmapped silicon-MMIO + XOR-masked computed-goto bare-metal firmware; `4.6K–4.9K` LOC `6+` bug polyglot systems repos; and zero-slack `15`-RPC `29`-tool transactional sagas; `340 / 340` cleanroom oracles verified, `0%` overlap with Round 2 training).

Round 2 checkpoints (`Stock` vs. `Phase 1 T=1` vs. `Phase 2 T=2,3` vs. `Step-RPO π₁` vs. `Iter-2 π₂`) are gated under a strict **two-tier evaluation protocol**:
1. **Confound-Free Internal Checkpoint Selection:** Minimal `20`-turn `4`-tool reference loop (`eval_suite.frontier_bench_eval --mode eval`, `cd_omega = 0.0`) + 3-seed LiveCodeBench v6 (`all33`), GSM8K (`1,319`), BFCL v3 (incl. `live_irrelevance`), IFEval (`541`), RULER `16K/32K/64K`, and `/metrics` `DSpark` acceptance `τ`, tested via exact paired two-sided sign-flip / McNemar tests.
2. **Cross-Model Frontier Parity Showdown:** Evaluating the winning local vLLM checkpoint (`--runner agy-sdk-vllm`) head-to-head against frontier cloud coding agents (`--runner agy-cli`) inside the **identical Google Antigravity `localharness` runtime** (`eval_suite.agy_unified_eval --suite unified`).

---

### 5.8. Recent Literature Grounding (Jul–Nov 2026)

- **Long-Horizon Agentic SFT → RL Staging & Horizon Expansion:** *Long-MDR: Long-Context RL for Multimodal Deep-Research Agents* ([arXiv:2610.05195](https://arxiv.org/abs/2610.05195), Oct 2026); *SFT or RL for Tool-Calling Agents? A Controlled Study Across Data, Method, and Scale* ([arXiv:2609.17848](https://arxiv.org/abs/2609.17848), Sep 2026); *SINKFLEX-RL: Efficient RL for Long-Horizon Tool-Use Agentic Tasks* ([arXiv:2608.10357](https://arxiv.org/abs/2608.10357), Aug 2026).
- **Persistent Workspace File-Memory, Learned Compaction & `<think>` History Eviction:** *CAMP-II: Coding Agent Memory Post-Training II* ([arXiv:2611.14009](https://arxiv.org/abs/2611.14009), Nov 2026); *MEMENTO: Learning Context Management for Long Context Processing Agents* ([arXiv:2611.00244](https://arxiv.org/abs/2611.00244), Nov 2026); *When Can Agents Forget Their Reasoning? Interaction-Aware Compression for Long-Horizon Agents (ICLR)* ([arXiv:2609.29875](https://arxiv.org/abs/2609.29875), Sep 2026).
- **Recurrent-Depth / Looped Transformer Dynamics & Stability:** *Recurrent Looped Transformers (RLT)* ([arXiv:2610.07591](https://arxiv.org/abs/2610.07591), Oct 2026); *TAPS: Trajectory-Adaptive Recursive Reasoning* ([arXiv:2609.36653](https://arxiv.org/abs/2609.36653), Sep 2026); *DeepLoop* ([arXiv:2607.13491](https://arxiv.org/abs/2607.13491), Jul 2026).

---

## 6. Repository Layout

- `adapters/` — `loop.json`, `core/adapter_config.json`, `coda/adapter_config.json`, and `SHA256SUMS.txt` for both published Round 1 v2 bundles (weights hosted as Release `v1.0-round1` assets).
- `assets/` — High-DPI (`2×` retina) comparison charts covering LiveCodeBench v6 gains, Accuracy vs. Latency Pareto frontier, failure anatomy / GSM8K / DSpark throughput, and Round 1 training dynamics + hard-problem wins.
- `results/` — Exact JSON summaries (`lcb_*_summary.json`, `compare_*.json`, `gsm8k_all_arms_summary.json`, `*_dspark.json`, `*_retention.json`) for all 7 evaluated arms.
- `scripts/` — [`download_adapters.sh`](scripts/download_adapters.sh), [`verify_bundle.py`](scripts/verify_bundle.py), and [`retention_probe.py`](scripts/retention_probe.py).

## Acknowledgments

Built on the `sushi-dsv41-loop-v1` loop architecture and `dsv41_loop` vLLM serving plugin (`jasontitus/mlx-stq-trainer`, `jasontitus/dsv41-loop-eval`) and the CMP 170HX EXL3/DSpark serving stack (`morrowmake/vllm-cmp170hx`).
