# Basalt-Ampere (`sm_86` / `sm_80`) Benchmarks

Community-measured throughput runs on NVIDIA Ampere GPUs (`sm_86` and `sm_80`). All numbers below are real measured runs with GPU, driver, and flags recorded so results stay comparable across releases.

## `v0.11.0-ampere.4` Multi-Model Suite — Single RTX 3090 (24 GB, `sm_86`)

Measured on `sync/v0.11.0-ada.4` (`1067ee5a0`, synced through `v0.11.0-ada.4`), single NVIDIA GeForce RTX 3090 (400 W power limit, driver `595.112.07`, CUDA 13.5), AVX2 host with 61 GiB RAM:

```sh
basalt-bench --model <pack.basalt> -p 16384 -t conv,struct,prose --seed 1 -- --kv int8
```

| Model / Pack | Loaded | 16K Prefill | `conv` Decode | `struct` Decode | `prose` Decode | Accept (`conv` / `struct` / `prose`) | Draft Len (`conv` / `struct` / `prose`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Muse-Glimmer-1.5-30B `NVFP4`** *(DFlash 2, 100% VRAM)* | 16.3 GiB | **2,916 t/s** | **133 t/s** | **731 t/s** | **95 t/s** | 20.8% / 95.7% / 12.7% | 14.78 / 31.97 / 14.93 |
| **Qwen4-35B-A3B `NVFP4`** *(DFlash 2)* | 23.2 GiB | **4,096 t/s** | **265 t/s** | **546 t/s** | **209 t/s** | 64.6% / 94.0% / 58.8% | 2.51 / 6.82 / 1.47 |
| **Qwen4-35B-A3B `UD-IQ3_XXS`** *(DFlash 2, 100% VRAM)* | 20.2 GiB | **4,158 t/s** | **253 t/s** | **494 t/s** | **224 t/s** | 66.1% / 94.3% / 63.0% | 2.40 / 6.79 / 1.75 |
| **Qwen4-35B-A3B `UD-Q3_K_XL`** *(DFlash 2)* | 21.9 GiB | **4,616 t/s** | **254 t/s** | **481 t/s** | **207 t/s** | 66.0% / 94.7% / 59.6% | 2.43 / 6.85 / 1.54 |
| **Qwen4-35B-A3B `UD-Q4_K_M`** *(DFlash 2, VRAM + RAM)* | 26.3 GiB | **4,191 t/s** | **222 t/s** | **414 t/s** | **194 t/s** | 68.3% / 92.7% / 63.3% | 2.43 / 6.72 / 1.88 |
| **Mistral 5 Nano `MXFP4`** *(MTP, 24 GB VRAM + RAM)* | 52.0 GiB | **2,451 t/s** | **111 t/s** | **321 t/s** | **124 t/s** | 50.5% / 95.5% / 54.1% | 1.50 / 17.02 / 1.28 |

> Note: On machines with `>= 64 GiB` free RAM and dedicated RTX 3090 VRAM (zero SSD spill), Mistral 5 Nano reaches `111 t/s` chat decode (`321 t/s` structured) and `2,451 t/s` 16K prefill cold (`3,500–4,483 t/s` with higher cache / warm decode; see community runs below).

## Qwen4-35B-A3B (`llama.cpp` vs. Basalt-Ampere) — Single RTX 3090 (24 GB, `sm_86`)

65K context; Basalt-Ampere ran with DFlash 2 and `--vision dynamic`, while `llama.cpp` ran with MTP n2 and no mmproj loaded.

| Quant | Engine | Decode Avg | Think Decode | Peak Coding | Prefill (1K / 23K) | 4-Stream Conc. | Vision | VRAM / RAM |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **UD-IQ3_XXS** | `llama.cpp` (MTP n2) | 151.5 t/s | 171.3 t/s | — | 4,609 / 4,666 t/s | — | 40/50 | 20.4 GB VRAM |
| **UD-IQ3_XXS** | **Basalt-Ampere (DFlash 2)** | **220.0 t/s (+45%)** | **369.1 t/s (2.15×)** | **301 t/s** | **5,726 / 6,112 t/s (+31%)** | **291.9 t/s** | **42/50** | **21.9 GB VRAM (100% VRAM)** |
| **UD-Q3_K_XL** | `llama.cpp` (MTP n2) | 153.8 t/s | 189.0 t/s | — | 4,709 / 3,838 t/s | — | 39/50 | 22.4 GB VRAM |
| **UD-Q3_K_XL** | **Basalt-Ampere (DFlash 2)** | **162.3 t/s (+6%)** | **253.8 t/s (+34%)** | — | **5,547 / 6,042 t/s (+57%)** | **235.5 t/s** | **42/50** | **23.6 GB VRAM + 0.9 GB RAM** |

## Mistral 5 Nano — High-RAM Single RTX 3090 Community Runs

Community measurements on `ampere-sm86` (`dense_f16` + int8 MXFP4 expert path, zero SSD spill):

| GPU / Power Cap | Driver / CUDA | Setup | Prefill | Warm Decode | Contributor |
|---|---|---|---:|---:|---|
| RTX 3090 (390 W) | 580.196.07 / nvcc 13.5 | `-p 16384 --max-context 32768 --kv fp8 --spec 4 --vision --expert-cache 4900` | **4,483 t/s** (16K) | — | `@anttttti` |
| RTX 3090 (300 W) | 620.85 | `--kv int8`, auto cache, ctx 262K | ~3,500–3,600 t/s | **127.3 t/s** (100K) / **123.5 t/s** (200K) | `@s1arsky` |

## Windows 11 Single RTX 3090 (24 GB, `sm_86`) — Community Runs

Measured on `v0.11.0-ampere.2` (`3c7a824a83`) and `v0.11.0-ampere.4` (`f81bbd5e3f`), single RTX 3090 (350 W power cap, driver `610.88`, CUDA 13.3/13.0), i5-12600KF (AVX2), 128 GiB RAM, Windows 11 IoT LTSC (`basalt-bench -p 16384 -t conv,struct,prose --seed 1`); full verification in [Discussion #139](https://github.com/dunkman/Basalt-Ampere/discussions/139):

| Model / Pack | Loaded | 16K Prefill | `conv` Decode | `struct` Decode | `prose` Decode | Accept (`conv` / `struct` / `prose`) | Contributor |
|---|---:|---:|---:|---:|---:|---:|---|
| **Qwen3.8-Flash-Next 125B `NVFP4-DQ6_K`** *(`--kv int8 --spec 8 --ple-io direct`, 1M ctx)* | 78.4 GiB *(16.3 GiB VRAM + 57.5 GiB RAM + NVMe PLE)* | **2,817 t/s** | **76 t/s** | **126 t/s** | **77 t/s** | 67.9% / 98.1% / 65.7% | `@djaafer1975` (#133, #134) |
| **Qwen4-35B-A3B abliterated `NVFP4`** *(`--kv int8 --ple-io ram --drafter mtp --spec 8 --vision dynamic`, 1M ctx)* | 47.5 GiB *(19.4 GiB VRAM, 100% resident)* | **8,235 t/s** | **226 t/s** | **430 t/s** | **211 t/s** | 68.1% / 94.5% / 59.2% | `@djaafer1975` (#134) |
| **Qwen3.8-Flash-Next 125B `NVFP4-DQ6_K`** *(`--kv int8 --spec 8 --ple-io direct`, 1M ctx)* | 78.4 GiB *(16.3 GiB VRAM + 57.5 GiB RAM + NVMe PLE)* | **3,667 t/s (+30.2%)** | **76 t/s** | **134 t/s (+6.3%)** | **85 t/s (+10.4%)** | 67.4% / 97.8% / 67.5% | `@djaafer1975` (#133, #134, #139, `ampere.4`) |
| **Qwen4-35B-A3B abliterated `NVFP4`** *(`--kv int8 --ple-io ram --drafter mtp --spec 8 --vision dynamic`, 1M ctx)* | 47.5 GiB *(19.4 GiB VRAM, 100% resident)* | **7,688 t/s** (cold; 8,534–9,153 warm) | **263 t/s** | **489 t/s** | **242 t/s** | 68.0% / 94.9% / 59.2% | `@djaafer1975` (#134, #139, `ampere.4`) |

## Submitting Your Ampere Run

Have an RTX 3060 / 3070 / 3080 / 3090 (single or dual), RTX A4000 / A5000 / A6000, or A100 / A30 (`sm_80`)?

- **Standardized community runs (preferred):** Follow [docs/ampere-community.md](ampere-community.md) to generate a validated JSON row with `basalt-bench --community --model PACK --submitter NAME --community-dir docs/ampere-community` and open a PR with only that file under `docs/ampere-community/runs/`.
- **Custom-flag runs or `llama.cpp` comparisons:** Open a PR updating this page (or post in [Issues](https://github.com/dunkman/Basalt-Ampere/issues)) with:
  - Exact GPU(s), power limit, driver version, CUDA toolkit, and OS
  - Commit hash or release tag (e.g., `v0.11.0-ampere.4`)
  - Model pack + exact CLI flags (`--kv`, `--max-context`, `--spec`, `--gpu-mode`, `--vision`)
  - `basalt-bench` output (prefill & decode `tok/s`, acceptance, VRAM / RAM usage)
