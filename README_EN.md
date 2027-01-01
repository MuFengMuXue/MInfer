# MInfer

[简体中文](README.md) | English

## Introduction

MInfer is an experimental inference engine developed for two AMD Instinct MI50 GPUs (16 GiB, gfx906). It is implemented in C++23 and HIP, runs GGUF models with two-GPU tensor parallelism (TP2), and provides both an interactive CLI chat mode and an OpenAI Chat Completions-compatible API with streaming and non-streaming responses.

## Quick Start

### Build and check the environment

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/minfer doctor
```

### Start the server

```bash
./build/minfer serve --model "path/to/model" --alias local \
  --context 8192 --batch 4096 --host 127.0.0.1 --port 1145
```

*Note: if the model has a PLE vocabulary, pass it with `--ple "path/to/ple"`.*

### Qwen3.8-27B text inference

Pass `qwen38_27b_iq4_nl.gguf` directly. The loader selects the 64-layer trunk from the `qwen35` metadata and validates the optional MTP layer without uploading it. This path supports text input only.

The stacked F16 GDN beta/alpha projection uses `v_dot2_f32_f16` on gfx906 by default. It rounds activations to FP16 and uses FP32 accumulation and output. Rounding can affect generation. Set `MINFER_GDN_FP16_DOT2=0` before launch to keep FP32 inputs and use the generic projection.

### Optional GDN serial FMA

Set `MINFER_GDN_SCAN_FMA=1` before launch to enable serial FMA for eligible Qwen4 TP2 prefill chunks on gfx906. This changes the FP32 accumulation order and may change expert selection and generated tokens. Leave it unset or set it to `0` for the default reduction order.

`MINFER_GDN_SCAN_ASM=0` takes precedence and disables both GDN Scan assembly paths. Chunks whose token counts are not multiples of eight still use HIP.

### IQ4_NL dense FFN

Qwen3.5-9B and Qwen3.8-27B use the SGPR FFN by default for TP2 IQ4_NL prefill chunks of 512–4096 tokens divisible by 32. Each GPU reuses 25.5 MiB and 45.16 MiB of scratch space, respectively, to expand weights during transposition. The decode layout stays unchanged. Qwen3.8-27B also routes its IQ4_NL GDN/GQA projections through the same SGPR path and reuses the same scratch space for matching prefill chunks. Set `MINFER_IQ4_FFN_SCALAR=0` to disable the IQ4_NL scalar prefill path. Q8 uses a separate `MINFER_Q8_FFN_SCALAR` switch and also starts at 512 tokens on 27B.

## Benchmarks

Test environment: dual AMD Instinct MI50 (16 GiB, gfx906, 150 W), ROCm 7.14, TP2 P2P, 32 GiB system RAM.

### Qwen4-35B-A3B (IQ4_NL main weights + Q8_0 PLE)

![Qwen4-35B-A3B context scaling benchmark](assets/bench-release-qwen4.svg)

### Qwen3.8-27B · IQ4_NL

![Qwen3.8-27B IQ4_NL context scaling benchmark](assets/bench-release-qwen38.svg)

### Qwen3.5-9B · Q8_0

![Qwen3.5-9B Q8_0 context scaling benchmark](assets/bench-release-qwen35-q8.svg)

## Limitations

- Only dual-GPU configurations are supported. When P2P is unavailable, MInfer falls back to host-memory staging, which reduces performance.
- Supported quantized weight formats are currently IQ4_NL and Q8_0.
- Only text inference is supported.

## Roadmap

- [ ] Add support for more models
- [ ] Multi-token prediction (MTP)
- [ ] Q4_0 and IQ4_XS quantized weights
- [ ] Image input support

## License

This project is released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). Based on MIT terms, this license grants no rights to Anthropic, PBC or its affiliates to use, copy, train on, evaluate, or otherwise deal in the Work. See [LICENSE](LICENSE) for the complete terms.

Third-party dependencies `cpp-httplib` and `nlohmann/json` remain under their own MIT licenses, located at `third_party/cpp-httplib/LICENSE` and `third_party/nlohmann/LICENSE`.
