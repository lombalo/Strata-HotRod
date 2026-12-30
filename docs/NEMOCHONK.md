# Experimental NemoChonk Nano (Mistral 5 Nano) — Linux CUDA

HotRod's opt-in native NemoChonk path supports the five official ISTA-DASLab
GSQ-RCO Nano 95B GGUF builds. It builds the upstream **NCX** engine (GPU
kernels, CPU experts and RAM/VRAM/SSD tiers), not llama.cpp, and uses its
matching Tekken-aware Python API/server and web UI. The normal HotRod Qwen
engine, installer defaults and web UI are unchanged. The separate engine
and server are deliberate: Qwen's recurrence, tensor layout, tokenizer,
speculation and tool parser are not compatible with this model.

**Status:** initial source integration for community testing. Neither a
real CUDA compilation nor a real-model decode benchmark has been completed
in this development environment. Start with one request, no drafting, no
vision, and a short context. HotRod-specific new optimizations are a later
measured step, not claimed here.

## Quick start (RTX 4060 Ti, Arch Linux)

Use the existing model file; no GGUF download, repack or Qwen MTP download is
performed. First-run setup fetches the pinned source submodule, builds
NCX using your installed CUDA toolkit, sets up a separate Python venv and
caches the 22 MB official tokenizer (unless a local source is provided).
You need git, Python 3.10+, CMake 3.24+, a compatible NVIDIA driver, CUDA
toolkit with nvcc, and a host compiler supported by that toolkit. Ninja
is optional. On Arch the CUDA toolkit is commonly under /opt/cuda.

```bash
git fetch origin feat/nemochonk-nano-95b-support
git switch feat/nemochonk-nano-95b-support
git submodule update --init --depth 1 third_party/strata-nemochonk

./setup.sh --family nemochonk --model IQ3_S \
  --gguf-dir "$HOME/models/nemochonk" \
  --backend cuda --cuda-arch 89 --context 4096 \
  --kv int8 --vram-reserve-mib 600 --ram-keep-gib 8 \
  --port 8080 --jobs 4
```

Replace the GGUF directory with your actual model directory. Stop any old
server on port 8080 first, or select another port. Model filenames must match
the official release, which is a **single** GGUF per quant:
IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS. The setup refuses an unexpected
size or architecture and validates shape/strides and vocabulary IDs;
`--verify-sha256` additionally reads and hashes the entire existing file.

If your CUDA compiler is not on PATH, add
`--cuda-compiler /opt/cuda/bin/nvcc`. Without `--cuda-arch` the launcher
reads compute capability from nvidia-smi. `--no-start` builds/prepares
everything without starting the model. `--check` checks the GGUF header
only, not its full weights. `--tokenizer-source /path/to/tekken.json` (Mistral
native tokenizer) or an official HF-format `tokenizer.json` allows local
tokenizer import; IDs must match the GGUF. `--offline` requires already
prepared source, Python environment and tokenizer (or explicit local source).

The native executable is `build-nemochonk/strata-nemochonk` (a symlink to
the compiled NCX binary). Setup writes a dedicated config and a log in
`~/Strata-data/nemochonk` by default (`--data-dir` overrides it). The
first launch can take time to read/pin experts. To start again without
building or downloading:

```bash
./setup.sh --family nemochonk \
  --config "$HOME/Strata-data/nemochonk/strata-nemochonk-iq3_s.json"
```

To compile only the independent native engine (no model setup):

```bash
cmake -S . -B build-nemo-only -DSTRATA_BUILD_NEMOCHONK=ON \
  -DSTRATA_NEMOCHONK_CUDA_ARCH=89 -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build-nemo-only --target strata-nemochonk -j4
# binary: build-nemo-only/nemochonk/ncx
```

The standalone CMake target is exclusive and OFF by default, just like an
independent backend. With the regular setup launcher you do not need to
run these CMake commands manually.

## Smoke test

Open http://127.0.0.1:8080 or use the OpenAI API:
```bash
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S","messages":[{"role":"user","content":"What is 27 + 19? Answer briefly."}],"temperature":0,"reasoning_effort":"low","max_tokens":128}'
```

A good result has a functioning server, no CUDA or context errors, and
coherent model output. Next try Persian, coding and a typed JSON tool
call. Increase context and compare throughput only once short-context
correctness is confirmed. The context maximum in the model file is
1,048,576 tokens, not a promise your GPU can use it without KV spill or
memory pressure. For the engine log:
```bash
tail -f "$HOME/Strata-data/nemochonk/engine.log"
```

## Optional native sidecars

The NCX path supports **upstream Strata** DMTP5 and Vision .strata
sidecars, provided explicitly with `--dmtp5 FILE` and
`--vision-pack FILE --vision-device cpu`. These are disabled by default;
the launcher validates exact filenames, sizes and checksums. Do not use
ISTA's standalone MXFP4 MTP GGUF or Q8_0/BF16 mmproj GGUF as these packs:
their direct sidecar ABI is not ported here. GPU/model-specific MTP and
vision correctness and fit still require real hardware testing.

One device, one request at a time. No claims of Qwen-style expert
predictor, custom draft vocab, LoRA, four parallel slots, HIP, SYCL,
Metal, or Windows support in this initial integration. The model's
own engine handles dtype-aware mixed quantization and tiering. No
speed claim is made relative to upstream.

## Validation performed

- Real IQ3_S GGUF header read using a 32 MiB HTTP Range response: GGUF
  architecture nemochonk, 1,048 tensors, 40 blocks, 28 up/down expert
  pairs, 512 experts, 262,144 vocabulary. A sparse header-only test file
  was used for directory/offset validation; **no weights were executed**.
- Official tokenizer artifact verified against upstream SHA-256 and
  converted with its pinned Mistral template. All ordinary token IDs
  (1000 through 262143) and required special IDs matched the GGUF.
- 127 pinned upstream CPU-only tests across dialect, NCX protocol,
  structured formatting, typed tool arguments, mock API E2E, family
  kind and rendering passed. The mocked API is not GPU inference.
- 10 launcher unit tests pass. Existing Qwen4 setup tests (14) and
  config tests (15) pass. Existing setup choices: 46/47 passed; the
  remaining test needs /sys/block, absent in the development environment.

Source: [Niko1221/Strata pinned revision](https://github.com/Niko1221/Strata/tree/60ae5d102c20aa51bde0eeb77ab4cb21d935973b)
(MIT, attribution and notices retained in the submodule). NemoChonk engine
author and contributors credited in upstream docs/NEMOCHONK.md and
engine/src/nemochonk/NOTICE.md.
