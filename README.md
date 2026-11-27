# llama.cpp: Inkling 2 on Vulkan

A [llama.cpp](https://github.com/ggml-org/llama.cpp) fork that makes Inkling-2-Mini fast on consumer AMD GPUs through
the Vulkan backend. It was tuned on an RX 9060 XT 16 GB (RDNA4, gfx1200) with Mesa RADV, and runs the full 256k
context on that card by streaming some experts from system RAM.

The base is upstream [b12649](https://github.com/ggml-org/llama.cpp/releases/tag/b12649) plus
[Unsloth's b12649-mix-c7059d6](https://github.com/unslothai/llama.cpp/releases/tag/b12649-mix-c7059d6) build, which
brings Inkling 2 (`inkling2_loop`) support, banded flash attention for its relative bias, DSpark drafting and more.
That part is Unsloth's work, imported as one commit. Everything after it is this fork.

## What it adds

- **Vulkan kernels for Inkling 2 prefill:** banded flash attention with the relative bias projected inside the kernel
  (no dense mask), int8 `MUL_MAT_ID` for IQ3_XXS / IQ2_S / NVFP4 experts, SITU GLU fused into the expert matmul tiles,
  fused MoE combine, loop-controller projections and tiled short convolutions.
- **Decode fusions:** depth mix, short-conv steps, the row L2-norm clip chain, the router (top-k with eps) and the
  attention gates each run as one dispatch; graph fusion decisions are cached between tokens.
- **Experts in system RAM:** a `Vulkan0_System` buffer type for `-ot`, streamed to the GPU in staging slots during
  prefill (on the SDMA queue), plus a hot expert cache for decode that borrows idle memory, including KV rows the
  context has not reached yet.
- **Smaller things:** a vectorized `dist` sampler for full 201k vocabularies, cheaper DSpark draft steps, a 512-wide
  argmax, and diagnostics (`GGML_VK_GAP_STATS`, `GGML_VK_EXPERT_CACHE_STATS`, `LLAMA_INKLING_TRACE_UBATCHES`).

Outputs are checked bit-identical against the previous build for each change; KL divergence against the CPU
reference is ~0.005.

## Numbers (RX 9060 XT 16 GB, Ryzen 5 9600X)

Inkling-2-Mini UD-IQ3_XXS fully on the GPU, `llama-bench -fa 1 -ngl 99`, ub 512, depth 0 (measured in November
2026, possibly with a mild GPU overclock on both rows):

| | pp2048 | tg128 |
|---|---:|---:|
| Unsloth b12649 Vulkan | 548 | 53-55 |
| this fork | 1460 | 62.5 |

GSQ-RCO IQ3_S at 262,144 context, experts of 14 layers in system RAM, stock clocks: decode 66 / 62 / 58 / 51 t/s at
4k / 16k / 32k / 64k filled, prefill (pp2048) 1708 t/s empty and 1259 t/s at 64k, ~12.2 GiB VRAM.

## Build

```bash
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server llama-bench
```

## Run

The 256k setup, with experts of layers 0-7 and 18-23 in system RAM:

```bash
export radv_enable_transfer_queue=true GGML_VK_MAX_NODES_PER_SUBMIT=800 GGML_VK_EXPERT_CACHE_MB=0
export GGML_VK_FA_PROJECT_REL_BIAS=1 GGML_VK_SITU_EPILOGUE=1 GGML_VK_CONTROL_DOWN=1 GGML_VK_CONTROL_PROJECTION=1
export GGML_VK_INKLING_MIX_TAIL=1 GGML_VK_INKLING_MIX_NORM=1 GGML_VK_ROW_NORM_CLIP_SCALE=1 GGML_VK_INKLING_ATTN_GATE=1
./build/bin/llama-server -m Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf -ngl 99 -dev Vulkan0 -fa on \
    -c 262144 -ub 2048 -ctk q8_0 -ctv q8_0 -np 1 --fit off -lm dio \
    -ot '^blk\.([0-7]|1[89]|2[0-3])\.ffn_.*_exps\.weight$=Vulkan0_System' \
    --spec-type ngram-mod --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 16 --spec-ngram-mod-n-max 56
```

If the whole model fits in VRAM, drop `--fit off -lm dio -ot ...` and `GGML_VK_EXPERT_CACHE_MB`. Useful knobs:

| Variable | Effect |
|---|---|
| `GGML_VK_EXPERT_CACHE_MB=N` | Hot expert cache: set (even to 0) to enable; N MiB adds a dedicated VRAM pool on top of borrowed memory |
| `GGML_VK_EXPERT_CACHE_BORROW_KV=0` | Do not borrow unused KV rows for the cache |
| `GGML_VK_EXPERT_STAGE_SLOTS` | Prefill staging slots for RAM experts (default 2, 0 = off) |
| `GGML_VK_EXPERT_CACHE_INTERVAL`, `_INTERVAL_LONG` | Decode steps between cache refreshes (16, then 64 once a reply is long) |
| `GGML_VK_DISABLE_BANDED=1` | Back to the dense relative-bias path (slower, more VRAM) |
| `GGML_VK_DISABLE_*` | Turn off individual fusions (`INKLING_MIX`, `CONV_STEP`, `CONV_PREFILL`, `ROW_NORM_CLIP`, `CONTROL_MIX`) for A/B tests |

`--inkling2-loop-share-cache` shares one KV stream across the loop passes: half the KV memory, slightly different
outputs.

## Upstream

For everything else (other models, backends, the server API, conversion) see the
[upstream README](https://github.com/ggml-org/llama.cpp#readme). Licensed under MIT like upstream; see
[LICENSE](LICENSE) and [licenses/](licenses).
