"""Exercise the real GGUF reader with sparse files and all 912 tensor descriptors."""
import csv
import io
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

exe = sys.argv[1]
types = {"F32": 0, "F16": 1, "Q8_0": 8, "IQ4_NL": 20, "BF16": 30}
sizes = {0: (1, 4), 1: (1, 2), 3: (32, 20), 8: (32, 34), 20: (32, 18), 23: (256, 136), 30: (1, 2)}


def run(*args, error=None):
    args = list(args)
    if args and not str(args[0]).startswith("--"):
        args = ["--model", args[0], *args[1:]]
    result = subprocess.run([exe, "plan", *args], text=True, capture_output=True, timeout=30)
    if error is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode in (1, 2) and error in result.stderr, result.stderr
    return list(csv.DictReader(io.StringIO(result.stdout), delimiter="\t"))


def pack(fmt, *args):
    return struct.pack("<" + fmt, *args)


def string(value):
    return pack("Q", len(value)) + value.encode("ascii")


def meta(key, value):
    if isinstance(value, str):
        return string(key) + pack("I", 8) + string(value)
    if isinstance(value, list):
        return string(key) + pack("IIQ", 9, 4, len(value)) + pack("I"*len(value), *value)
    return string(key) + pack("II", 4, value)


config = {
    "block_count": 41, "nextn_predict_layers": 1, "embedding_length": 2048,
    "attention.head_count": 16, "attention.head_count_kv": 2,
    "attention.key_length": 256, "attention.value_length": 256,
    "expert_count": 256, "expert_used_count": 8, "expert_feed_forward_length": 512,
    "expert_shared_feed_forward_length": 512, "ssm.group_count": 16, "ssm.time_step_rank": 32,
    "ssm.state_size": 128, "ssm.conv_kernel": 4, "ssm.inner_size": 4096,
    "attention.indexer.top_k": 2048, "attention.indexer.head_count": 4,
    "attention.indexer.key_length": 128, "hyper_connection.count": 4,
    "hyper_connection.low_rank": 256, "embedding_length_per_layer_input": 128,
    "ple.eos_token_id": 42, "ple.ngram_size": 3, "ple.heads_per_ngram": 8, "ple.conv_kernel": 4,
    "rope.dimension_count": 64, "full_attention_interval": 4,
    "attention.compress_ratios": [0, 0, 0, 4]*10+[4], "ple.layers": [1],
    "rope.dimension_sections": [11, 11, 10, 0], "ple.head_offsets": list(range(16)),
    "ple.head_vocab_sizes": [1]*16, "ple.layer_multipliers": [1, 2, 3],
}


def write(path, shard, entries, fault=""):
    values = {"split.no": shard, "split.count": 2, "split.tensors.count": 912}
    if not shard:
        values["general.architecture"] = "qwen4exp"
        values.update({"qwen4exp."+k: v for k, v in config.items()})
    header = bytearray(pack("4sIQQ", b"GGUF", 3, len(entries), len(values)))
    for key, value in values.items():
        header.extend(meta(key, value))
    offset = 0
    for i, row in enumerate(entries):
        name = row["name"]
        shape = list(map(int, row["shape"].split("x")))
        dtype = types[row["type"]]
        if "_exps." in name or name.startswith("per_layer_token"):
            dtype = 20
        if i == 0 and fault in ("Q4_1", "IQ4_XS"):
            dtype = 3 if fault == "Q4_1" else 23
        if i == 0 and fault == "shape":
            shape[1] -= 32
        block, size = sizes[dtype]
        if i == 0 and fault == "type":
            dtype = 99
        start = 0 if i == 1 and fault == "overlap" else offset
        header.extend(string(name) + pack("I", len(shape)) + pack("Q"*len(shape), *shape))
        header.extend(pack("IQ", dtype, start))
        offset += (math.prod(shape) // block * size + 31) & ~31
    with path.open("wb") as file:
        file.write(header)
        file.truncate(((len(header) + 31) & ~31) + offset)


with tempfile.TemporaryDirectory() as root:
    first, second = [Path(root)/f"test-0000{i}-of-00002.gguf" for i in (1, 2)]
    ref = run("--quartz-reference", "--manifest")
    assert len(ref) == 912
    for rank in (0, 1):
        run("--quartz-reference", f"--gpu{rank}-bytes", str(16 << 30), error=f"HIP {rank} short")
    table = ref.pop(1)
    write(first, 0, ref)
    run(first, error="cannot open shard")
    write(second, 1, [table])
    result = run(first, "--manifest")
    assert len(result) == 912 and result[-1]["shard"] == "2"
    assert result[-1]["type"] == "IQ4_NL" and int(result[-1]["bytes"]) == 160003584*72
    compact = run(first, "--layout", "compact", "--manifest")
    padded = run(first, "--layout", "padded", "--manifest")
    def gpu_total(rows):
        return sum(int(w["GPU0_bytes"]) for w in rows)
    assert gpu_total(compact) == 19103973120 - 41*3*67108864
    assert gpu_total(result) - gpu_total(compact) == 93970560 + (41*2048 + 84*8192)*16
    assert gpu_total(padded) - gpu_total(compact) == 450257024
    down = next(w for w in result if w["name"] == "blk.0.ffn_down_exps.weight")
    assert down["local_K"] == "256" and down["payload_stride"] == "128"
    shared = next(w for w in result if w["name"] == "blk.0.ffn_down_shexp.weight")
    assert shared["type"] == "Q8_0" and shared["payload_stride"] == "272"
    assert padded[-1]["payload_stride"] == "64" and padded[-1]["scale_stride"] == "8"
    run(first, "--layout", "unknown", error="unknown row layout")
    run(first, "--gpu0-bytes", str(16 << 30), "--gpu1-bytes", str(16 << 30))
    run(first, "--gpu0-bytes", "1", error="HIP 0 short")
    run(first, "--host-bytes", "1", error="pinned host short")
    write(second, 1, [table], "type")
    run(first, error="per_layer_token_embd.weight unsupported GGML type 99")
    write(second, 1, [table], "shape")
    run(first, error="invalid shape")
    write(second, 1, [ref[0]])
    run(first, error="duplicate tensor")
    write(second, 2, [table])
    run(first, error="invalid split metadata")
    write(second, 1, [table])
    with second.open("r+b") as file:
        file.truncate(second.stat().st_size - 1)
    run(first, error="truncated tensor")
    write(second, 1, [table])
    for unsupported in ("Q4_1", "IQ4_XS"):
        write(first, 0, ref, unsupported)
        run(first, error="unsupported model type " + unsupported)
    write(first, 0, ref[:-1])
    run(first, error="missing tensor")
    write(first, 0, ref, "overlap")
    run(first, error="overlapping tensors")
    first.write_bytes(b"GGUF")
    run(first, error="truncated")
