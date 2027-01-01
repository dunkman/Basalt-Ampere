<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-ampere-lockup-dark.png"><img src="assets/basalt-ampere-lockup-light.png" alt="Basalt-Ampere (sm_86 / sm_80)" width="520"></picture></p>

**Basalt-Ampere** is the community NVIDIA Ampere (`sm_86` — RTX 3090, RTX 3080, RTX 3060, RTX A4000–A6000, etc., and `sm_80` — A100 / A30) fork of [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (`main`, synced through `v0.12.0-ada.3`), built on upstream [Basalt](https://github.com/jesdga95/basalt). Run local LLMs on Linux or Windows x64, chat in your browser, or connect any client through the OpenAI- and Anthropic-compatible APIs — with offloaded mixture-of-experts weights in system RAM or across multiple GPUs.

Thanks to **Sudoeste** for suggesting publishing standalone `sm_86` as its own fork!

<p align="center"><img src="docs/img/frontend-ampere.gif" alt="Basalt-Ampere web UI streaming live on RTX 3090" width="760"></p>

<p align="center">
  <a href="#quick-start-ampere-sm_86--sm_80">Quick start</a> · <a href="#rtx-3090-24-gb-sm_86-benchmarks-llamacpp-vs-basalt-ampere">Benchmarks</a> · <a href="https://dunkman.github.io/Basalt-Ampere/bench/">Live Dashboard</a> · <a href="#models">Models</a> · <a href="#documentation">Documentation</a> · <a href="https://github.com/dunkman/Basalt-Ampere/issues">Issues</a> · <a href="https://github.com/sponsors/dunkman">Sponsor</a>
</p>

Ada (`sm_89`) fork: [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) · Upstream project: [basaltllm.com](https://basaltllm.com) and [Discord](https://discord.gg/HMakYWw9G6).

## RTX 3090 (24 GB, `sm_86`) Benchmarks: `llama.cpp` vs. Basalt-Ampere

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/ampere-bench-dark.png"><img src="assets/ampere-bench-light.png" alt="RTX 3090 Qwen4-35B-A3B Benchmarks: llama.cpp vs Basalt-Ampere" width="760"></picture></p>

Measured standalone on a single NVIDIA RTX 3090 (24 GB) running **Qwen4-35B-A3B** (65K context, `--vision dynamic` enabled on Basalt-Ampere; `llama.cpp` ran without mmproj loaded):

| Model Quant | Engine | Decode Avg | Think Decode | Prefill (1K / 23K) | 4-Stream Conc. | Vision | VRAM / RAM |
|---|---|---:|---:|---:|---:|---:|---|
| **UD-IQ3_XXS** | `llama.cpp` (MTP n2) | 151.5 t/s | 171.3 t/s | 4,609 / 4,666 t/s | — | 40/50 | 20.4 GB VRAM |
| **UD-IQ3_XXS** | **Basalt-Ampere (DFlash 2)** | **220.0 t/s (+45%)** | **369.1 t/s (2.15×)** | **5,726 / 6,112 t/s (+31%)** | **291.9 t/s** | **42/50** | **21.9 GB VRAM (100% VRAM)** |
| **UD-Q3_K_XL** | `llama.cpp` (MTP n2) | 153.8 t/s | 189.0 t/s | 4,709 / 3,838 t/s | — | 39/50 | 22.4 GB VRAM |
| **UD-Q3_K_XL** | **Basalt-Ampere (DFlash 2)** | **162.3 t/s (+6%)** | **253.8 t/s (+34%)** | **5,547 / 6,042 t/s (+57%)** | **235.5 t/s** | **42/50** | **23.6 GB VRAM + 0.9 GB RAM** |

- **Peak coding throughput:** `UD-IQ3_XXS` reaches **301 t/s** on coding prompts with DFlash 2 while staying 100% resident in 24 GB VRAM alongside 65K context and dynamic vision.

### `v0.12.0-ampere.4` Multi-Model Benchmarks on Single RTX 3090 (24 GB, `sm_86`)

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/ampere-models-dark.png"><img src="assets/ampere-models-light.png" alt="RTX 3090 v0.12.0-ampere.4 Multi-Model Benchmarks" width="760"></picture></p>

Standardized cold runs with `basalt-bench --community` (`community-1` preset, 64K context, `--kv int8`) on the official `v0.12.0-ampere.4` Linux `sm_86` release (`223fe496f0`) using a single RTX 3090 (400 W, driver `595.112.13`, CUDA 13.5, AVX2 host with 62 GiB RAM; exact JSON rows in [docs/ampere-community/runs/](docs/ampere-community/runs/) and live on the [Community Benchmark Dashboard](https://dunkman.github.io/Basalt-Ampere/bench/)):

| Model / Pack | Loaded | 16K Prefill | 64K Prefill | `conv` Decode | `struct` Decode | `prose` Decode | Accept (`conv` / `struct`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Muse-Glimmer-1.5-30B `NVFP4`** *(DFlash 2, 100% VRAM)* | 16.3 GiB | **3,216 t/s** | **2,827 t/s** | **129 t/s** | **791 t/s** | **101 t/s** | 19.4% / 96.0% |
| **Mistral 5 Nano `MXFP4`** *(MTP, 24 GB VRAM + RAM)* | 52.0 GiB | **2,529 t/s** | **4,594 t/s** | **162 t/s** | **727 t/s** | **179 t/s** | 45.6% / 97.2% |
| **Qwen4-35B-A3B `STQ-4.000bpw-24GB`** *(DFlash 2)* | 31.5 GiB | **3,736 t/s** | **5,676 t/s** | **270 t/s** | **591 t/s** | **226 t/s** | 59.2% / 94.6% |
| **Qwen4-35B-A3B `NVFP4`** *(DFlash 2)* | 31.4 GiB | **3,177 t/s** | **5,346 t/s** | **247 t/s** | **545 t/s** | **207 t/s** | 59.2% / 92.2% |
| **Qwen4-35B-A3B `UD-Q4_K_M`** *(DFlash 2, VRAM + RAM)* | 37.3 GiB | **4,599 t/s** | **6,318 t/s** | **229 t/s** | **436 t/s** | **172 t/s** | 63.6% / 92.1% |

- **Community benchmarks & cross-gen comparisons:** Browse all submitted Ampere runs (plus optional side-by-side **Basalt-Ada** 40-series and **Blackwell** 50-series reference comparisons) on the [Ampere Benchmarks Dashboard](https://dunkman.github.io/Basalt-Ampere/bench/), or see [docs/ampere-community.md](docs/ampere-community.md) to submit runs from 3060 / 3080 / 3090 / A4000 / A6000 / A100 cards.

## Running on Ampere (`sm_86` / `sm_80`)

- **GPU & format support:** Every model family builds cleanly under `-DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=all` (RTX 30-series / RTX A-series) and `-DCMAKE_CUDA_ARCHITECTURES=80` (A100 / A30). Standard GGUF-converted packs (`IQ3_XXS`, `Q3_K_XL`, `Q4_K_M`, `Q8_0`, etc.), NVFP4 (via per-row symmetric int8 `m16n8k32` tensor cores), official `hc_fp8` packs, STQ-Trellis (`v8`) packs, FP8 prefill, and `mxfp8`/`mxfp4` MoE experts all run natively on Ampere. Hardware-only FP8/FP4/TMA/cluster fast paths remain gated to Ada/Blackwell (`sm_89+`/`sm_120+`).
- **Expert placement & multi-GPU:** Supported MoE models offload overflow experts to system RAM or [peer GPUs](docs/configuration/gpus.md) (`--gpu-mode peer`, `split`, `tensor`, or `pool`), including dual-GPU Mistral 5 MXFP4/GGUF peer prompt compute and DeepSeek V4.1 2×A100 peer/split prefill. For an Ada main card with Ampere peer GPUs, build with `-DCMAKE_CUDA_ARCHITECTURES=89 -DPEER_AMPERE=ON`.
- **Long context & memory management:** Hybrid `--kv k8v4` (plus `--kv-resident`) on Qwen4, Flash-Next, and Mistral 5 Nano (`k8v4`/`nvfp4` experimental), host-VMM KV backing (`--kv-resident host`), RAM-backed MTP LRU caching on `<= 16 GiB` cards, [`POST /v1/trim`](docs/api.md) memory trim, and `--no-ui` headless API mode.
- **Branches & release notes:** **`ampere-sm86`** is the default branch of this repo; **`main`** stays synced to upstream `KurrynDev13/Basalt-Ada`. See [Releases](https://github.com/dunkman/Basalt-Ampere/releases) for full per-release changelogs.

## Requirements

- Linux x86-64 with AVX2 or Windows 10 1903+ x64, an NVIDIA Ampere (`sm_86` / `sm_80`) or Ada (`sm_89`) GPU, and enough system RAM for any offloaded experts ([platforms](docs/platforms.md)).
- NVIDIA driver R580 or newer and cuBLAS 13 (included with the CUDA 13 toolkit, or fetched automatically on Windows with `tools/get-cublas.ps1`).
- For source builds: CUDA 13 toolkit, CMake 3.24+ (3.30+ for presets), Ninja, and either GCC 13+ on Linux or Visual Studio 2022 with the C++ workload and MSVC 19.44+ on Windows.
- Prebuilt Linux archives require glibc 2.38 and `GLIBCXX_3.4.32` (Ubuntu 24.04+ or equivalent). On older distributions (e.g. Ubuntu 22.04), build from source or use a container ([platforms](docs/platforms.md#release-archives)).

## Quick start (Ampere `sm_86` / `sm_80`)

### Install or build

**Prebuilt archives.** Unpack the archive for your platform (`linux-x64` or `windows-x64` for `sm_86`; `linux-x64-sm80` for A100/A30) from [Basalt-Ampere releases](https://github.com/dunkman/Basalt-Ampere/releases). Inside the extracted folder, use [uv](https://docs.astral.sh/uv/getting-started/installation/) to create the server's Python environment:

```sh
cd basalt-v0.12.0-ampere.4-linux-x64
uv sync --locked
```

On Windows, `basalt.exe` loads `cublas64_13.dll` and `cublasLt64_13.dll` at run time. Either install the CUDA 13 toolkit, or run the bundled helper script to download and SHA-256-verify them directly from NVIDIA into `bin\`:

```powershell
.\tools\get-cublas.ps1
```

**From source.** On Windows, run from an x64 Visual Studio 2022+ Developer Command Prompt / PowerShell. The build creates `.venv` automatically (and downloads `uv` if needed):

```sh
git clone https://github.com/dunkman/Basalt-Ampere
cd Basalt-Ampere
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=all
cmake --build build
```

Use `-DCMAKE_CUDA_ARCHITECTURES=80` for A100/A30, or replace `-DBASALT_MODELS=all` with specific models (e.g. `-DBASALT_MODELS=qwen4exp,mistral5`) for faster builds. See [building](docs/building.md) for all options.

### Check your machine

Run `bin/basalt doctor` on Linux or `.\bin\basalt.exe doctor` in PowerShell. It checks the driver, GPU, cuBLAS, Python packages, and default port (8080). If you use a [configuration file](docs/configuration/index.md), add `--config basalt_config.json` to verify its model paths and port.

### Start a model

From the Basalt-Ampere folder, download the [Qwen4 NVFP4 pack](docs/models/qwen4-35b-a3b.md) (or any other [model](#models)):

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

`uv tool run` runs the Hugging Face CLI in an isolated environment. If CMake fetched `uv` during a source build, replace `uv` with the executable path printed after `made by` in configure output (in PowerShell: `& "<path-to-uv.exe>" tool run ...`).

Start the server with `--open` to launch the web console in your browser (or add `--no-ui` for API-only mode):

```sh
bin/basalt serve models/Qwen4-35B-A3B-NVFP4.basalt --alias qwen4 --kv int8 --open
```

In PowerShell, use `.\bin\basalt.exe` in place of `bin/basalt`. Once the console logs `loaded`, open **Chat** at [127.0.0.1:8080](http://127.0.0.1:8080/) or check readiness at [`/health`](http://127.0.0.1:8080/health).

### Try the API

Send a message to the OpenAI-compatible endpoint from a second terminal:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

In PowerShell:

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

See [configuration](docs/configuration/index.md) and [example configurations](docs/configuration/examples.md) for JSON config files (`--config basalt_config.json`), longer context sizes, and multi-GPU setups. The server's API reference is served at `/openapi.json`, `/docs` (Swagger UI), and `/redoc` ([api](docs/api.md)).

## Models

The default build (`-DBASALT_MODELS=all`) includes every model below except the deprecated Qwen3.6-35B-A3B. To run an existing Qwen3.6 pack, [build from source](docs/building.md#building-only-some-models) with `-DBASALT_MODELS=qwen35moe`.

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DMTP, DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4.1-flash](docs/models/hy41-flash.md) | 1M | DFly2.1 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4.1-flash-Basalt) ([STQ](docs/models/hy41-flash.md#community-stq-packs)) | [precision](docs/precision/hy41-flash.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs), [STQ](docs/models/hy4-flash.md#community-stq-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ([STQ](docs/models/museglimmer.md#stq-packs)) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ links point to smaller mixed-bitrate trellis-quantized packs (1.50 to 4.00 bpw). See the [model comparison](docs/models/index.md) for supported pack formats, context limits, drafting options, and multi-GPU configurations.

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B, and Muse Glimmer 1.5 can read video. Install [FFmpeg libraries](docs/platforms.md#ffmpeg-for-video) and start the server with `--vision dynamic`. See [video input](docs/running.md#video) for request examples and limits.

## Documentation

- **About** · [what Basalt is and who makes it](docs/about.md).
- **Run** · [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models** · [Model guides](docs/models/index.md), [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality** · [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop** · [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [Ampere community runs](docs/ampere-community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents** · In a Basalt-Ampere checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Support

If Basalt-Ampere keeps your RTX 30-series, A-series, or A100 cards running fast, you can support ongoing maintenance and hardware testing via [GitHub Sponsors](https://github.com/sponsors/dunkman).

## Credits

- **Upstream** · [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (`jesdga95`) and [contributors](https://github.com/jesdga95/basalt/graphs/contributors). [Project website](https://basaltllm.com) · [Discord](https://discord.gg/HMakYWw9G6).
- **Basalt-Ada contributors** · [KurrynDev13](https://github.com/KurrynDev13), [BenjaminBilbro](https://github.com/BenjaminBilbro), [briancappello](https://github.com/briancappello), [dunkman](https://github.com/dunkman), [akodoreign](https://github.com/akodoreign), [damien1141](https://github.com/damien1141), [chenwenqing550-source](https://github.com/chenwenqing550-source), [yusrmuttaqien](https://github.com/yusrmuttaqien), [raph559](https://github.com/raph559), and [BrilZliaN](https://github.com/BrilZliaN).
- **Basalt-Ampere contributors** · [dunkman/Basalt-Ampere contributors](https://github.com/dunkman/Basalt-Ampere/graphs/contributors).
- **Code** · [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models** · [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4.1-flash and Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.
- **LPTune** · [LatentPort/latentport](https://github.com/LatentPort/latentport) (Apache-2.0),
  adapters [LPTune-Qwen4-35b-Efficient](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient)
  and [LPTune-Qwen3.8-27b-Efficient](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient).

Thank you to everyone who has contributed or sponsored [Basalt-Ampere](https://github.com/sponsors/dunkman) and upstream [Basalt](https://github.com/jesdga95/basalt).

## License

MIT, see [LICENSE](LICENSE).
