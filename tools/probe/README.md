# MInfer 内核探针工具

本目录是 MInfer 自带的轻量探针脚本，只依赖 Python 3 标准库。它配合
`tests/kernels/probe.hpp` 输出的 KI 协议，用于对单个内核做 ABBA 微基准快筛与慢筛。

## 组成

| 文件 | 说明 |
|---|---|
| `measure.py` | 运行探针可执行文件，或使用 `--replay` 解析已有输出，汇总为 JSON |
| `screen.py` | 根据汇总 JSON 执行 `fast` / `slow` 阶段筛选 |
| `config.example.json` | 探针命令、协议正则、阈值示例 |
| `selftest.py` | 离线自测，不需要 GPU 或探针可执行文件 |
| `../../tests/kernels/probe.hpp` | 探针计时、统计与协议输出辅助代码 |

## KI 输出协议

探针在标准输出中为每个 `(visit, arm)` 打印一行：

```text
KI v=0 L=0 P=gdn arm=lpc8 us=12.3 lo=11.8 hi=13.0 p10=11.9 p90=12.8 exact=1 role=base1
KI v=0 L=0 P=gdn arm=lpc16 us=10.1 lo=9.8 hi=11.2 p10=9.9 p90=10.7 exact=1 role=cand
KI_PAIR v=0 L=0 P=gdn arm=lpc16 b=12.3 c=10.1
#KISUM visits=4 measured=4 total_ms=123.4 preempt=0.015
```

字段含义：

- `role=base1` / `base2`：同一 visit 前后两次基线测量，探针按 ABBA 顺序运行；
- `role=cand`：候选臂；
- `us`：单次调用中位耗时，`lo/hi`：最小/最大耗时，`p10/p90`：低/高分位；
- `exact=1`：输出与基线字节一致，`0` 表示存在差异；
- `KI_PAIR`：提供基线/候选中位耗时，用于配对符号率统计；缺少时慢筛只能得到 `leaning`；
- `#KISUM preempt`：抢占或停顿比例。超过 `preempt_pause` 会标记为 `PAUSE`，
  `screen.py` 返回退出码 2，需要先重新测量。

## 使用示例

先生成一份配置，按实际探针目标修改 `probe_exe`、基线臂和候选臂。仓库默认示例针对
`MInfer-gdn-probe`：

```json
{
  "probe_exe": "./build/MInfer-gdn-probe",
  "base_arm": "lpc8",
  "candidate_arms": ["lpc16"]
}
```

快筛（`reps=3`、`warmup=2`）：

```bash
python3 tools/probe/measure.py --config config.json --proj gdn \
  --visit-file visits_fast.txt --stage fast --reps 3 --warmup 2 \
  --out rounds/r1_fast.json
python3 tools/probe/screen.py --input rounds/r1_fast.json --stage fast
```

慢筛（只复测快筛保留的候选，`reps>=7`）：

```bash
python3 tools/probe/measure.py --config config.json --proj gdn \
  --visit-file visits_slow.txt --stage slow --reps 7 --warmup 2 \
  --cands lpc16 --out rounds/r1_slow.json
python3 tools/probe/screen.py --input rounds/r1_slow.json --stage slow
```

结果以输出的 JSON 为准：`keep` / `passed` / `leaning` / `failed`。`screen.py` 返回 0
只表示筛选流程完成（`PAUSE` 除外，返回 2），不代表候选已经通过端到端验收。

如果候选仅改变浮点归约顺序，并且你计划单独补齐正确性验证，可以加
`--allow-different-numerics`，这样 `exact=0` 不会直接淘汰候选。输出中的
`bitwise=false` 会保留，落地前仍需完成确定性、PPL 和端到端性能验证。

## 运行自测

```bash
python3 tools/probe/selftest.py
```
