# Ling-3.3-flash (FITQ 2.0 2.5 bpw (`fq2p5`) + Official DSpark, 1M Context + Vision) on 1x Apple M5 Ultra (512 GB)

**[Live Telemetry Dossier (Dense4 `20261230-135047-logic`)](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dense4bpw-dspark-m5-ultra-512/20261230-135047-logic/)** | **[Live Telemetry Dossier (FP8 Backbone `20261226-111450-logic`)](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/20261226-111450-logic/)** | **[HF Dense4 Weights (`171.82 GiB`)](https://huggingface.co/BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw)** | **[HF FP8-Backbone Weights (`178.01 GiB`)](https://huggingface.co/BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw)** | **[Official Lossless Baseline](https://recipes.c21r.com/target/ling-33-flash-fp8-dspark-2x-m5-ultra-rdma/)**

Run the **550B-parameter (`inclusionAI/Ling-3.3-flash`, hybrid KDA + MLA + BailingCSAIndexer + 512-expert MoE + Qwen3-MoE-ViT vision)** model paired with the official **BF16 DSpark drafter** (`inclusionAI/Ling-3.3-flash-dspark`, 3-layer MLA SWA-2048 + 128E top-4 MoE + rank-256 Markov head, `block_size=5`) on a single **Apple M5 Ultra (512 GB unified)** at native **1M context (`1,048,576` tokens)** using **TensorFold native Metal 4 NAX** ([PR #12052](https://github.com/ashhart/TensorFold/pull/12052), stacked on [PR #11922](https://github.com/ashhart/TensorFold/pull/11922)).

## At a Glance (`20261226-111450-logic` on 1x Apple M5 Ultra 512 GB)

| Metric | Verified Result | Details |
|---|---:|---|
| **Checkpoint & Pinned Weight SHA** | **`178.01 GiB`** | [`BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw`](https://huggingface.co/BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw) @ `82d36bfa6711` (`177.92 GiB` weights, universal FP8 backbone) |
| **Official Drafter** | **BF16 DSpark** | [`inclusionAI/Ling-3.3-flash-dspark`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark) (clean weights `5f452e1905d3`, config `209b980dcb8f`, `block_size=5`, `block=4.27ms, target(1=62.92ms, 6=70.39ms)`) |
| **Engine PR & Commit** | **PR `#12052` (`38c2f49a2a`)** | [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold) `pr/ling33-metal-quant` (measured run commit `7ce16ac88c`) |
| **Context / Cold Load** | **`1,048,576` tok / `46.6s`** | Single M5 Ultra 512 GB, `TF_LING_BACKBONE=bf16`, `1.77 GiB` Qwen3-MoE-ViT vision tower, warm prefix cache enabled |
| **Speculative Decode** | **`48.6 tok/s` (`3.47x`)** | vs `14.0 tok/s` plain (`57.2` code, `61.8` structured), **`4/4` EXACT** greedy parity, `3.42 tok/rnd`, `48%` accept, `70.5 ms/rnd` |
| **Cold Prefill (`4.1K / 16.4K / 32.8K`)** | **`739.9 / 742.9 / 722.2 tok/s (4.1K / 16.4K / 32.8K)`** | 4,144 tok: 739.9 tok/s (5.60s); 16,431 tok: 742.9 tok/s (22.12s); 32,813 tok: 722.2 tok/s (45.43s) |
| **Logic Gate (Thinking Off / On)** | **`10/10 (100.0%) @ 47.5 tok/s` / `10/10 (100.0%) @ 41.8 tok/s (0 leaks)`** | Zero truncations, zero `<think>` leaks |
| **MMLU-57 / GSM8K-50 (Thinking Off)** | **`50/57 (87.7%) @ 41.4 tok/s` / `49/50 (98.0%) @ 51.8 tok/s`** | Official lossless FP8 + DSpark baseline: `51/57` MMLU, `50/50` GSM8K |
| **Built-in Vision (`Qwen3-MoE-ViT`)** | **`6/6 (100.0%) @ 35.5 tok/s (10.7s)`** | Native multimodal image inputs |
| **Structured / Tools / Agentic** | **`18/18` (`12/12` parity) / `5/5` / PASS** | Hermes multi-turn agentic: PASS (37.3s, 6 replies, 4/4 modules, 0 repeats, T1 766.2 tok/s, 88.4% warm cache, 3.69s avg TTFT) |

## Official Lossless vs 2.5 bpw Comparison

| Configuration | Hardware | Context | Spec Decode | Plain Decode | Prefill (4K / 16K / 32K) | Logic (Off / On) | MMLU | GSM8K | Vision | Struct / Tools |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| [Official FP8 + DSpark](https://recipes.c21r.com/target/ling-33-flash-fp8-dspark-2x-m5-ultra-rdma/) | 2x M5 Ultra 512 GB | 1M | 35.1 tok/s (`3.55x`) | 9.9 tok/s | 194 / 192 / 191 tok/s | 10/10 / 10/10 | 51/57 | 50/50 | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + 4 bpw Dense + DSpark](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dense4bpw-dspark-m5-ultra-512/20261230-133516-logic/) | 1x M5 Ultra 512 GB | 1M | **53.2 tok/s (`2.30x`)** | **23.1 tok/s** | **1,020 / 1,054 / 1,019 tok/s** | **10/10 / 10/10** | 50/57 | 49/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + 4 bpw Dense + DSpark](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dense4bpw-dspark-m5-ultra-512/20261230-135047-logic/) | 1x M5 Ultra 512 GB | 1M | 45.1 tok/s (`2.22x`) | 20.3 tok/s | 671 / 681 / 667 tok/s | **10/10 / 10/10** | 50/57 | **50/50** | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + FP8 Backbone + DSpark](https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-m5-ultra) | 1x M5 Ultra 512 GB | 1M | 47.0 tok/s (`3.09x`) | 15.2 tok/s | 998 / 1,015 / 975 tok/s | 9/10 / 10/10 | 50/57 | 48/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + FP8 Backbone + DSpark](https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-m5-ultra) | 1x M5 Ultra 512 GB | 1M | 48.6 tok/s (`3.47x`) | 14.0 tok/s | 740 / 743 / 722 tok/s | 10/10 / 10/10 | 50/57 | 49/50 | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + 4 bpw Dense + DSpark](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dense4bpw-dspark-2x-dgx-spark-roce/20261230-160927-logic/) | 2x DGX Spark 128 GB | 256K | 37.6 tok/s (`1.99x`) | 18.9 tok/s | 535 / 454 / 420 tok/s | 10/10 / 10/10 | 51/57 | 49/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + 4 bpw Dense + DSpark](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dense4bpw-dspark-2x-dgx-spark-roce/20261230-152246-logic/) | 2x DGX Spark 128 GB | 256K | 31.5 tok/s (`1.71x`) | 18.4 tok/s | 523 / 483 / 457 tok/s | 9/10 / 10/10 | 51/57 | 48/50 | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + FP8 Backbone + DSpark](https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-2x-dgx-sparks) | 2x DGX Spark 128 GB | 256K | 29.8 tok/s (`2.10x`) | 14.2 tok/s | 545 / 470 / 446 tok/s | 10/10 / 10/10 | 52/57 | 48/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + FP8 Backbone + DSpark](https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-2x-dgx-sparks) | 2x DGX Spark 128 GB | 256K | 35.8 tok/s (`2.27x`) | 15.8 tok/s | 599 / 481 / 386 tok/s | 10/10 / 10/10 | 50/57 | 50/50 | 6/6 | 18/18 / 5/5 |

## Dense 4.0 bpw Backbone Variant (`20261230-135047-logic`)

Quantizing `579` dense/attention/shared linear projections to FITQ 2.0 4.0 bpw (`fq4`, `rot_in=128, rot_out=128`) plus `42` `plain8` projections (`kv_a`, `b_proj`) while keeping `1,174` `exact` tensors (router gates, `w_kc`/`w_vc`, BailingCSAIndexer, embeddings, `lm_head`, norms, Qwen3-MoE-ViT) in lossless BF16 cuts disk footprint to `171.82 GiB` and raises 1x M5 Ultra plain decode from `14.0` to **`20.3 tok/s` (+45.0%)** while achieving **`50/50 (100.0%)`** GSM8K (`48.4 tok/s`), `50/57` MMLU (`40.0 tok/s`), **`10/10` logic off (`49.3 tok/s`) / `10/10` on (`41.5 tok/s`, `0` leaks)**, **`45.1 tok/s`** speculative decode (`2.22x`, `53.3` struct, `48.4` code, `44.0` list, `34.9` prose, `4/4` EXACT, `3.19 tok/rnd`, `62%` accept, `70.7 ms/rnd`), `670.7 / 680.9 / 667.2 tok/s` cold prefill (4K/16K/32K), `41.4s` Hermes agentic (turn1 `701.1 tok/s`, `88.4%` warm cache, `3.85s` avg TTFT), `6/6` vision (`30.5 tok/s`), `18/18` structured (`12/12` parity), and `5/5` tools.

- **Live Dossier & Logic Gate:** [`20261230-135047-logic`](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dense4bpw-dspark-m5-ultra-512/20261230-135047-logic/) | [10-Question Logic Gate](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dense4bpw-dspark-m5-ultra-512/)
- **Pinned Weights:** [`BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw`](https://huggingface.co/BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw) @ `de9b009509b873cd9b6adf829a2f2c4d599c4897` (`171.82 GiB`, `124.0s` cold load)
- **Engine Branch:** [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/tree/feat/ling33-dense4-metal) `feat/ling33-dense4-metal` (`5a3a6d9488`, specialized coalesced `fq4` warp-shuffle and Metal 4 NAX pipelines)

```bash
hf download BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw \
  --revision de9b009509b873cd9b6adf829a2f2c4d599c4897 \
  --local-dir ~/models/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw

git clone --branch feat/ling33-dense4-metal --single-branch \
  https://github.com/cantkow/TensorFold.git ~/github/TensorFold
cd ~/github/TensorFold && git checkout 5a3a6d9488 && zig build native -Doptimize=ReleaseFast

MODEL="$HOME/models/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw" \
NAME="Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw" \
TENSORFOLD_API_KEY="apikey" ./serve_target.sh up 8888
```

## Quantization and Architecture Notes

Routed MoE experts (layers 4..71, 512 experts/layer, 546B routed weights) are quantized from the official lossless FP8 checkpoint (`inclusionAI/Ling-3.3-flash` @ `dc830a57e4d0`) to FITQ 2.0 2.5 bpw (`fq2p5` trellis with signed `fitq_manifest.json`). Dense layers 0..3, KDA/MLA/CSA attention projections, BailingCSAIndexer weights, and shared experts are stored verbatim in official FP8 E4M3 block-128; embeddings, `lm_head`, and the Qwen3-MoE-ViT vision tower remain lossless BF16. Setting `TF_LING_BACKBONE=bf16` on Metal natively dequantizes the official FP8 backbone tensors to exact BF16 at load, allowing this single 178.01 GiB universal checkpoint to run on both 1x Apple M5 Ultra 512 GB (Metal 4 NAX, 1M context) and 2x NVIDIA DGX Spark 128 GB (CUDA SM12.1).

## Quick Start

### 1. Download Pinned Weights (`178.01 GiB`) and Official DSpark Drafter

```bash
hf download BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw \
  --revision 82d36bfa6711343debc5cc8e326954f05d8c3560 \
  --local-dir ~/models/Ling-3.3-flash-FITQ2-2.5bpw

# Download official DSpark clean weights and config
hf download inclusionAI/Ling-3.3-flash-dspark \
  --revision 5f452e1905d30e78829b2fb0b3bdd9ad461c80db \
  --local-dir ~/models/Ling-3.3-flash-dspark
hf download inclusionAI/Ling-3.3-flash-dspark config.json \
  --revision 209b980dcb8f \
  --local-dir ~/models/Ling-3.3-flash-dspark
```

### 2. Build TensorFold Native Metal (`Zig 0.17.0` + Xcode Metal Toolchain)

```bash
git clone --branch pr/ling33-metal-quant --single-branch \
  https://github.com/cantkow/TensorFold.git ~/github/TensorFold
cd ~/github/TensorFold
git checkout 38c2f49a2a
zig build native -Doptimize=ReleaseFast
```

### 3. Launch on `0.0.0.0:8888`

```bash
git clone https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-m5-ultra.git
cd ling-33-flash-fitq2-2p5bpw-m5-ultra
TENSORFOLD_API_KEY="apikey" ./serve_target.sh up 8888
TENSORFOLD_API_KEY="apikey" ./serve_target.sh status 8888
```

### 4. Query the Server (OpenAI-Compatible API)

```bash
curl -sS http://<mac-ip>:8888/v1/chat/completions \
  -H "Authorization: Bearer apikey" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Ling-3.3-flash-FITQ2-2.5bpw",
    "messages": [{"role": "user", "content": "Explain how DSpark speculative decoding pairs with hybrid KDA+MLA MoE inference in 3 bullets."}],
    "max_tokens": 512
  }'
```

## Qualification Results (`recipe-harness`)

### 10-question logic gate (Thinking Off vs Thinking On)

Live interactive results (side-by-side Before/After replies and full Chain of Thought): [10-Question Logic Gate](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/) | [Run `20261226-111450-logic` Dossier](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/20261226-111450-logic/)

- **Thinking Off** (`max_tokens=16,384`): **10/10 (100.0%)** | **47.5 tok/s** | 9,053 completion tokens | 190.7s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **41.8 tok/s** | 11,417 completion tokens | 30,764 reasoning chars | 272.9s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 46.2 tok/s, 37.23s, 1,721 tok) | **PASS** (`3`, 35.8 tok/s, 109.64s, 3,920 tok, 14,484c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 47.1 tok/s, 7.77s, 366 tok) | **PASS** (`C`, 48.3 tok/s, 13.04s, 630 tok, 1,291c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 49.6 tok/s, 18.33s, 909 tok) | **PASS** (`Bob`, 45.7 tok/s, 47.67s, 2,180 tok, 5,184c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 54.1 tok/s, 14.81s, 801 tok) | **PASS** (`Delta`, 44.7 tok/s, 11.33s, 506 tok, 1,067c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 54.7 tok/s, 6.55s, 358 tok) | **PASS** (`25`, 49.5 tok/s, 6.79s, 336 tok, 500c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 56.5 tok/s, 6.34s, 358 tok) | **PASS** (`23`, 50.3 tok/s, 12.91s, 649 tok, 1,164c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 57.4 tok/s, 6.58s, 378 tok) | **PASS** (`68`, 54.1 tok/s, 13.03s, 705 tok, 1,049c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **PASS** (`21`, 43.2 tok/s, 75.69s, 3,272 tok) | **PASS** (`21`, 38.0 tok/s, 35.10s, 1,332 tok, 4,257c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 53.1 tok/s, 6.53s, 347 tok) | **PASS** (`58`, 49.6 tok/s, 15.56s, 772 tok, 827c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 50.0 tok/s, 10.86s, 543 tok) | **PASS** (`100`, 49.2 tok/s, 7.86s, 387 tok, 941c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/dedup-invariant/) |

### speculative decoding (drafted vs undrafted)

- **Speculative Decoding**: Drafted **48.6 tok/s** vs Undrafted **14.0 tok/s** (**3.47x** speedup) | Greedy parity **4/4** exact | Engine **3.42 tok/round**, 48% accepted

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 32.4 | 13.9 | **2.33x** | 0.53s | **EXACT** (`b26497411692`) |
| `code` | 57.2 | 14.2 | **4.03x** | 0.65s | **EXACT** (`91c19783ee1c`) |
| `structured` | 61.8 | 14.0 | **4.41x** | 0.69s | **EXACT** (`69b57203e1de`) |
| `list` | 42.9 | 13.9 | **3.09x** | 0.69s | **EXACT** (`9da4f4ace5ad`) |

### built-in vision check

- **Built-in Vision Check**: **6/6 (100.0%)** | **35.5 tok/s** | 381 completion tokens | 10.7s total

| # | Case | Dimension | Expected | Result |
|---:|---|---|---|---|
| 1 | `color-shape` | Color and shape recognition | `red circle` | **PASS** (`red circle`, 20.8 tok/s, 1.35s, 28 tok) |
| 2 | `ocr-code` | Verbatim alphanumeric OCR | `CODE-4829` | **PASS** (`CODE-4829`, 36.5 tok/s, 2.00s, 73 tok) |
| 3 | `object-count` | Visual object counting | `5` | **PASS** (`5`, 42.2 tok/s, 1.68s, 71 tok) |
| 4 | `spatial-layout` | Spatial localization (left vs right) | `triangle` | **PASS** (`triangle`, 35.7 tok/s, 1.40s, 50 tok) |
| 5 | `multi-image-compare` | Multi-image OCR + arithmetic | `164` | **PASS** (`164`, 40.9 tok/s, 1.69s, 69 tok) |
| 6 | `chart-bar-max` | Chart / bar height comparison | `B` | **PASS** (`B`, 34.4 tok/s, 2.62s, 90 tok) |

### checks

| Check | Result |
|---|---|
| agentic-hermes | right; 6 replies, 4/4 trail modules read, 0 repeat reads, longest identical run 1, peak prompt 24009 tokens; turn1 13160 tok @ 766.2 tok/s (17.175s), warm cache 88.4% (avg ttft 3.69s), 37.3 s |
| gsm8k | gsm8k (thinking off): 49/50 (98.0%); 0 errors, 0 cut, 51.8 tok/s (220s) |
| mmlu | mmlu (thinking off): 50/57 (87.7%, 57 subj x 1); 0 errors, 2 cut, 41.4 tok/s (404s) |
| prefill | 4144 tokens 739.9 tok/s (5.601 s), 16431 tokens 742.9 tok/s (22.116 s), 32813 tokens 722.2 tok/s (45.432 s) |
| structured | 18/18 obey, drafted == plain 12/12; a bad regex -> 400 |
| tools | 5/5 tool cases right |

## WebGL2 GPU Demos, Torchlight Depths & 3D Voxel Suites

All five core WebGL2 GPU shaders (`demo-suite`), the self-playing 3D isometric game (`torchlight-depths`), and all three 3D voxel scenes (`voxel`, `voxel-coral`, `voxel-demo94`) were measured in both Thinking Off (`direct`) and Thinking On (`thinking`) modes and published to [`recipes.c21r.com`](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/).

| Suite / Scene | Run | First-Shot Pass | Rendered | Notes & Live Link |
|---|---|---:|---:|---|
| `black-hole-lensing` | [`20261226-135711-demo-suite`](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/20261226-135711-demo-suite/) | **2/2** | **2/2** | 45.7 tok/s avg, `zfight=0px`, [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/black-hole-lensing.thinking.scene.html) |
| `fractal-golden-cathedral` | `20261226-135711-demo-suite` | **1/2** | **1/2** | Thinking PASS (41.5 tok/s), [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/fractal-golden-cathedral.thinking.scene.html) |
| `gpu-curl-particles` | `20261226-135711-demo-suite` | 0/2 | **1/2** | Direct rendered (81.7 tok/s avg), [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/gpu-curl-particles.direct.scene.html) |
| `chrome-glass-kinetics` | `20261226-135711-demo-suite` | **1/2** | **2/2** | Thinking PASS (40.4 tok/s, 81.5 avg), [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/chrome-glass-kinetics.thinking.scene.html) |
| `navier-stokes-cymatics` | `20261226-135711-demo-suite` | **1/2** | **2/2** | Thinking PASS (40.9 tok/s, 81.8 avg), [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/navier-stokes-cymatics.thinking.scene.html) |
| `torchlight-depths` | [`20261226-172442-torchlight-depths`](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/20261226-172442-torchlight-depths/) | 0/2 | **2/2** | Thinking 60.2 FPS (dist 20.92), Direct 58.2 FPS (82.8 tok/s avg), [Play Live](https://recipes.c21r.com/demos/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/torchlight-depths.thinking.scene.html) |
| `terraced-aqueduct-glasshouse` | [`20261226-183202-voxel`](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/20261226-183202-voxel/) | 0/2 | **2/2** | 42.0 tok/s avg (`dup=2` thinking), [3D Scene](https://recipes.c21r.com/voxel/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/terraced-aqueduct-glasshouse.thinking.scene.html) |
| `sunken-coral-metro` | [`20261226-190027-voxel-coral`](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/20261226-190027-voxel-coral/) | 0/2 | **2/2** | Direct `zfight=0px`, 45.1 tok/s avg, [3D Scene](https://recipes.c21r.com/voxel/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/sunken-coral-metro.thinking.scene.html) |
| `second-voxelity-94` | [`20261226-214241-voxel-demo94`](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/20261226-214241-voxel-demo94/) | 0/2 | **1/2** | Thinking rendered (118.3 tok/s, `zfight=0px`, `cop=0`, `dup=0`), [Live Demoscene](https://recipes.c21r.com/voxel/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/second-voxelity-94.thinking.scene.html) |

## Related Links

- **Live Target Dossier (Dense4):** https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dense4bpw-dspark-m5-ultra-512/
- **Live Target Dossier (FP8 Backbone):** https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-m5-ultra-512/
- **Ling-3.3-flash Family Hub & Live Demos:** https://recipes.c21r.com/models/ling-3-3-flash/ | [WebGL2 Demos](https://recipes.c21r.com/modalities/demos/) | [3D Voxels](https://recipes.c21r.com/modalities/voxel/) | [3D Games](https://recipes.c21r.com/modalities/games/)
- **Dense4 Weights (Hugging Face):** https://huggingface.co/BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw
- **Universal FP8-Backbone Weights (Hugging Face):** https://huggingface.co/BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw
- **2x NVIDIA DGX Spark Recipe:** https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-2x-dgx-sparks
- **1x M5 Ultra EXL3 2.5 bpw (`mul1`) Recipe:** https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-m5-ultra
- **Official Lossless FP8 Reports:** [Plain](https://recipes.c21r.com/target/ling-33-flash-fp8-2x-m5-ultra-rdma/) | [With DSpark](https://recipes.c21r.com/target/ling-33-flash-fp8-dspark-2x-m5-ultra-rdma/)
