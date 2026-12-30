# NemoChonk Nano 95B support — implementation plan

Status: **initial native integration implemented; hardware validation pending**. See [NemoChonk setup and test](NEMOCHONK.md) for the current branch, validation results and remaining limitations.

- HotRod base: `ac67d5ca8f4ab3a97ef7b5d40fffb43308ff904a` (fork main).
- Candidate upstream source: [Niko1221/Strata @ 60ae5d102c20aa51bde0eeb77ab4cb21d935973b](https://github.com/Niko1221/Strata/tree/60ae5d102c20aa51bde0eeb77ab4cb21d935973b).
- Related upstream HotRod request: [#39](https://github.com/sangharshadhyeta/Strata-HotRod/issues/39). Do not open a duplicate.
- First target: Arch Linux x86-64, NVIDIA Ada CUDA (sm_89), 8 GiB VRAM, 64 GiB RAM; user's already-downloaded ISTA IQ3_S model. No mandatory new model download.

## 1. Feasibility and architecture

NemoChonk is Mistral 5 Nano Preview, not NVIDIA Nemotron and not a Qwen derivative. The model has 95.2B total / 6.7B active parameters. The original config and ISTA tensor allocation show:
- Width 3072, vocabulary 262144, three wide residual streams.
- 32 GDP recurrent mixers (24 heads, key width 128, value width 64, three Householder updates); eight sparse MQA attention mixers (16 query heads, one KV head, indexer top 2048, NoPE).
- 28 MoE FFN layers and four dense FFNs. 512 routed experts, one shared expert, top 10, latent width 768, expert inner width 4096, normalized sigmoid routing and clamped squared-ReLU, not a gate/up/down SwiGLU layout.
- 72 logical sublayers in the original config. Map the precise GGUF block layout from the file's header and upstream reader; do not infer a layer index schedule from Qwen.
- One optional MTP layer, optional Pixtral vision and a maximum advertised context of 1,048,576 tokens. These are later gates, not launch defaults.

Current HotRod has an explicit architecture guard in `include/strata/artifact/model_family.hpp`; `include/strata/core/geometry.hpp` compiles the two Qwen4Exp geometries and assumes a regular GDN/QSA schedule and equal key/value widths. `include/strata/core/family_layout.hpp`, `src/core/layout.cpp`, `src/core/layer.cpp` and `tools/iq_pack.py` assume Qwen tensor names, layout and recurrence. A new enum or bigger constants alone would silently compute the wrong model.

**Recommended path:** port an isolated native NemoChonk engine from upstream Strata first, then adapt HotRod-specific optimizations behind measured gates. Do not rewrite GDP/DSA/MoE from scratch, use a llama.cpp subprocess as the final engine, or modify the Qwen default engine. HotRod already keeps the DeepSeek engine separate; follow that boundary. Upstream has two NemoChonk execution lanes; evaluate the NCX path first because its GGUF reader and dedicated GSQ-RCO integration are present at the pinned revision. Prove the exact ISTA file works before selecting the final lane; retain original attribution and MIT/third-party notices. Do not blindly copy the older .strata-only porting guide or require .strata conversion.

### Exact target weights

| Build | File size (decimal GB) | Relative task mean (ISTA report) |
|---|---:|---:|
| IQ3_S | 39.97 | 99.9% |
| IQ3_XXS | 37.01 | 99.8% |
| IQ2_S | 34.05 | 98.7% |
| IQ2_XS | 31.09 | 95.0% |
| IQ2_XXS | 28.14 | 95.8% |

Each is a single GGUF with mixed per-tensor quant types, not a uniform IQ type. For IQ3_S alone, upstream fixtures report about 37.22 GiB on disk, 2.56 GiB trunk, 1.50 GiB embeddings and 33.16 GiB routed experts. These are weight estimates, not runtime peak usage. An 8 GiB card can plausibly hold the trunk and selected experts if temporary buffers, KV, CUDA overhead and reserve fit; 64 GiB RAM makes a RAM-resident expert tier plausible. Measure actual allocations and avoid promising tokens/s. First prioritize IQ3_S for quality; IQ3_XXS is a secondary test.

## 2. Work breakdown / exit gates

### P0 — Reproduce, pin and audit (blocking)
- [ ] Inspect the actual local GGUF header only: architecture `nemochonk`, tensor lengths/types, block map and quantized strides. Use upstream's GGUF reader or adapt HotRod's `tools/gguf_reader.py` / `tools/quant_formats.py` for metadata. Reject missing or unsupported tensors.
- [ ] Build the pinned upstream native GGUF path and run the local IQ3_S on sm_89 with 4K context, one slot, no MTP or vision. Confirm which exact `ncx` / `strata-nemochonk` build target and flags are correct from pinned CMake and --help.
- [ ] Benchmark same GGUF with a pinned llama.cpp build that supports NemoChonk and with upstream Strata. Save exact commits, GPU driver/CUDA, free RAM/VRAM and raw logs. This establishes correctness and performance references.
- [ ] Inventory license/notices, transitive include dependencies, codec tables, CMake, CPU ISA dispatch and external libraries. Record the minimum source subset; don't import upstream desktop app or unrelated models.

### P1 — Native engine import with opt-in build
- [ ] Isolate proposed directories `src/nemochonk/` and `include/strata/nemochonk/` (or an equally isolated upstream-layout subtree); preserve per-file origins, license and NOTICE.
- [ ] Port the required NCX reader, GPU kernels, CPU SIMD dispatch, quant codecs, memory tiers, and source dependencies from upstream `engine/src/nemochonk/` and its CMake. Adapt root paths only as needed; no wholesale replacement of HotRod files.
- [ ] Introduce an OFF-by-default CMake option (proposed `STRATA_BUILD_NEMOCHONK`) and separately named binary `strata-nemochonk`. First compile CUDA sm_89, keep existing Qwen binaries unchanged. Build/test any other backend touched before review.
- [ ] Add checks for truncated GGUF, incompatible geometry/quant IDs, allocation overflow, invalid experts and wrong sidecars. Keep Qwen's existing architecture guard intact. Verify unsupported families fail early.
- [ ] Correctness gate: compare teacher-forced logits/top-k, GDP state, DSA selected indices and MoE choices against the exact same GGUF reference; deterministic batch/chunk equivalence, short greedy decode, finite values and context boundary cases. Quantized comparisons need documented tolerances; do not assume bitwise equality across different engines.

### P2 — Integrate HotRod's local workflow
- [ ] Add explicit family option `nemochonk` in `setup.py`, validated catalog entries (ISTA filenames, revision, sizes/checksums) and local GGUF import. Detect existing valid model file and reuse it; no repack into Qwen's `iq_pack.py` layout, no automatic huge download, no changes to Qwen defaults.
- [ ] Wire engine kind and launch configuration into `serve/` using the upstream `terminal/serve/nemochonk_kind.py` / NCX line-protocol tests as references. Map control messages, cancellation, stats, context and error handling rather than passing Qwen flags to another engine.
- [ ] Add Tekken tokenizer and GGUF Jinja rendering; support reasoning low/high/max and Mistral's thinking/tool-call control tokens. Port/test the upstream dialect parser, native or Python routing as appropriate. Verify typed JSON tool arguments, parallel tool calls, UTF-8 streaming (Persian and English), stop and cancel.
- [ ] Smoke OpenAI-compatible /v1 endpoints, UI stats and MCP compatibility for one slot. Bind localhost by default. Later test two/four independent requests; do not claim concurrency without session isolation and measured results.
- [ ] Keep automated setup tests GPU-free and use no model download by default. Add regression cases for all five ISTA filenames and unchanged Qwen setup/launch paths.

### P3 — HotRod performance, exactness first
- [ ] Profile the existing upstream CPU/RAM/VRAM/SSD placement on 8 GiB Ada + 64 GiB RAM (cache hit rate, PCIe bytes, CPU AVX2 throughput, prefill and decode). Test RAM residency, mmap fault behavior and reserve accounting.
- [ ] Evaluate adapting HotRod-style hot-expert profiles, prefetch/look-ahead, cache eviction/tiering and CPU/GPU overlap one by one. Reuse ideas only when applicable to two-matrix latent MoE; don't reuse Qwen's 3-matrix expert byte offsets or stand-in math.
- [ ] Make quality-altering approximations explicit opt-in, default off. Compare greedy output or teacher-forced logits against P1 baseline and run a small Persian/English/coding/tool-use suite. Performance changes need measured gains at unchanged quality where claimed.
- [ ] Context ladder 4K -> 32K -> 128K -> 256K -> 512K only after memory and state checks. 1M is a model limit, not a guarantee on this GPU. Track sustained throughput, TTFT, PP and TG separately, peak RSS/VRAM, cache hit rate, swap/SSD I/O, and errors across long sessions.
- [ ] Benchmark llama.cpp vs pinned Strata vs HotRod port using identical model, prompt lengths, context, KV precision, settings, and hardware. Publish measured numbers only.

### P4 — Optional MTP and vision (separate commits)
- [ ] Add optional native MTP sidecar support after no-MTP correctness. The ISTA model card supplies a separate 3.53 GB MXFP4 MTP GGUF; inspect compatibility with the selected upstream path (may use different DMTP or sidecar ABI). Reuse user's sidecar if present. Never assume Qwen MTP/vocab-draft files are compatible.
- [ ] Test accepted draft ratio, decode throughput and exact rollback with/without drafts on same Mistral checkpoint, including tool calls and reasoning. On 8 GiB disable or reduce speculative depth if memory budget cannot accommodate it.
- [ ] Add optional Pixtral vision sidecar (ISTA Q8_0 1.83 GB; BF16 3.38 GB); validate image embedding placement, projector and memory fit. CPU vision if functional and measured. No mandatory sidecar download.

### P5 — Release readiness
- [ ] Full GPU-free fixtures/setup tests, CUDA sm_89 build and measured real-model run; follow HotRod AGENTS.md. Build HIP/SYCL when their code is changed; otherwise report them untested/unavailable for this experimental family.
- [ ] Document Linux install/manual run, local import and limits; test Windows later and avoid changing existing default flags or automatic setup behavior.
- [ ] Keep commits reviewable and independent. No PR until P1/P2 are working and the author/user is ready. Link existing HotRod issue #39 if a PR is later requested.

## 3. Key source references

- [Original Mistral parameters](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json)
- [ISTA GSQ-RCO GGUF model card (quant sizes, allocation, MTP, benchmarks)](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF)
- [Upstream NemoChonk engine](https://github.com/Niko1221/Strata/tree/60ae5d102c20aa51bde0eeb77ab4cb21d935973b/engine/src/nemochonk)
- [NCX GGUF loader/kernel path](https://github.com/Niko1221/Strata/tree/60ae5d102c20aa51bde0eeb77ab4cb21d935973b/engine/src/nemochonk/ncx)
- [Upstream exact ISTA GSQ-RCO integration tests](https://github.com/Niko1221/Strata/blob/60ae5d102c20aa51bde0eeb77ab4cb21d935973b/terminal/tests/terminal/test_nemochonk_gsqrco.py)
- [Upstream serve protocol tests](https://github.com/Niko1221/Strata/blob/60ae5d102c20aa51bde0eeb77ab4cb21d935973b/terminal/serve/test_nemochonk_ncx_protocol.py)
- [Upstream engine guide](https://github.com/Niko1221/Strata/blob/60ae5d102c20aa51bde0eeb77ab4cb21d935973b/docs/NEMOCHONK.md)

## Decision

Proceed with P0 before coding. Existing upstream support makes this practical as a focused port, not a greenfield architecture implementation. No performance or correctness result is claimed until a real-model test passes.
