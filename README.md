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

## 5. Round 2 Roadmap (In Progress)

In Round 1 (`≤8K` traces, `300` steps), **10 of `ours_v2 T=2 ω=0.0`'s 13 total LiveCodeBench failures (`77%`) were `32K` token cap-hits** — whenever it finished within `32K` tokens, it passed **`86/89 (96.6%)`**. Round 2 is currently underway with:
- A **`1K → 32K` full-spectrum** 100% on-policy verified dataset (`680` unique traces evenly spanning `1K–4K`, `4K–8K`, `8K–16K`, `16K–32K`, and DSML/chat retention; `0` overlap verified across all `175` LiveCodeBench v6 and `1,324` GSM8K problems).
- **`600` training steps** (`~3.76` epochs) with `32K`-capable Stock KL sidecars and lossless block-packed `cand_20` NVMe caching.
- Goal: cut the remaining long-horizon `32K` cap-hits and push `T=2 ω=0.0` wall-clock down near Stock while lifting both `T=1 CTRL` and `T=2 ω=0.0` Pass@1 further.

---

## 6. Repository Layout

- `adapters/` — `loop.json`, `core/adapter_config.json`, `coda/adapter_config.json`, and `SHA256SUMS.txt` for both published Round 1 v2 bundles (weights hosted as Release `v1.0-round1` assets).
- `assets/` — High-DPI (`2×` retina) comparison charts covering LiveCodeBench v6 gains, Accuracy vs. Latency Pareto frontier, failure anatomy / GSM8K / DSpark throughput, and Round 1 training dynamics + hard-problem wins.
- `results/` — Exact JSON summaries (`lcb_*_summary.json`, `compare_*.json`, `gsm8k_all_arms_summary.json`, `*_dspark.json`, `*_retention.json`) for all 7 evaluated arms.
- `scripts/` — [`download_adapters.sh`](scripts/download_adapters.sh), [`verify_bundle.py`](scripts/verify_bundle.py), and [`retention_probe.py`](scripts/retention_probe.py).

## Acknowledgments

Built on the `sushi-dsv41-loop-v1` loop architecture and `dsv41_loop` vLLM serving plugin (`jasontitus/mlx-stq-trainer`, `jasontitus/dsv41-loop-eval`) and the CMP 170HX EXL3/DSpark serving stack (`morrowmake/vllm-cmp170hx`).
