# MInfer

[English](README_EN.md) | 简体中文

## 项目简介

MInfer 是为两张 AMD Instinct MI50（16 GiB，gfx906）开发的实验性推理引擎。使用 C++23 和 HIP 实现，通过双卡张量并行（TP2）运行 GGUF 模型，支持命令行对话和兼容 OpenAI Chat Completions 的流式、非流式接口。

## 快速开始

### 编译并检查环境

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/minfer doctor
```

### 启动服务

```bash
./build/minfer serve --model "path/to/model" --alias local \
  --context 8192 --batch 4096 --host 127.0.0.1 --port 1145
```
*注意如果有PLE词表需要传入--ple "path/to/ple"*

### Qwen3.8-27B 文本推理

直接传入 `qwen38_27b_iq4_nl.gguf`。加载器根据 `qwen35` 元数据选择 64 层主干，校验附带的 MTP 层后跳过其加载。当前支持纯文本输入。

GDN 的 F16 Beta/Alpha 合并投影默认使用 gfx906 的 `v_dot2_f32_f16`，将输入舍入到 FP16，以 FP32 累加和输出。舍入可能影响生成结果。启动前设置 `MINFER_GDN_FP16_DOT2=0` 可保留 FP32 输入并使用通用投影。

### 可选的 GDN 连续 FMA

启动前设置 `MINFER_GDN_SCAN_FMA=1`，可在 gfx906 上为符合条件的 Qwen4 TP2 预填充块启用连续 FMA。它会改变 FP32 累加顺序，可能改变专家选择和生成结果。默认关闭，取消设置或设为 `0` 即可恢复原有归约顺序。

`MINFER_GDN_SCAN_ASM=0` 优先级更高，会禁用两种 GDN Scan 汇编路径。当分块长度不能被 8 整除时，仍使用 HIP。

### IQ4_NL 稠密 FFN

Qwen3.5-9B 和 Qwen3.8-27B 在 TP2 下默认对 512～4096 且长度为 32 倍数的 IQ4_NL 预填充块启用 SGPR FFN。每卡分别复用 25.5 MiB 和 45.16 MiB 临时显存，转置时按码表展开权重，解码布局不变。设置 `MINFER_IQ4_FFN_SCALAR=0` 可关闭。Q8 由 `MINFER_Q8_FFN_SCALAR` 独立控制，27B 的 Q8 路径也从 512 个 token 起启用。

## 测试数据

测试环境：双 AMD Instinct MI50（16 GiB，gfx906）150W、ROCm 7.14、TP2 P2P、内存 32G

### Qwen4-35B-A3B（IQ4_NL 主权重 + Q8_0 PLE）

![Qwen4-35B-A3B 上下文扩展实测](assets/bench-release-qwen4.svg)

### Qwen3.5-9B · IQ4_NL

![Qwen3.5-9B IQ4_NL 上下文扩展实测](assets/bench-release-qwen35-iq4.svg)

### Qwen3.5-9B · Q8_0

![Qwen3.5-9B Q8_0 上下文扩展实测](assets/bench-release-qwen35-q8.svg)


## 局限

- 目前仅支持双卡。无法使用 P2P 时会回退使用主机内存中转，性能下降。
- 目前支持的量化权重支持 IQ4_NL 和 Q8_0。
- 当前仅支持文本推理

## 计划

- [ ] 接入更多模型
- [ ] 支持多 token 预测（MTP）
- [ ] 支持 Q4_0 和 IQ4_XS 量化权重
- [ ] 支持图像输入

## 许可证

本项目采用 [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) 发布。该许可证基于 MIT 条款，
但不对 Anthropic, PBC 及其关联方授予任何使用、复制、训练、评测或其他权利，完整条款见
[LICENSE](LICENSE)。

第三方依赖 `cpp-httplib` 和 `nlohmann/json` 仍分别遵循其自带的 MIT License，许可证文件位于
`third_party/cpp-httplib/LICENSE` 和 `third_party/nlohmann/LICENSE`。