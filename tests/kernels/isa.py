"""Check gfx906 code generation without opening a HIP device."""
from pathlib import Path
import re
import subprocess
import sys

compiler, output = sys.argv[1:]
root = Path(__file__).resolve().parents[2]
subprocess.run([compiler, "-std=c++23", "-O3", "-DNDEBUG", "--offload-arch=gfx906",
                "--cuda-device-only", "-S", "-x", "hip", "-Iinclude", "-Isrc",
                "src/kernels/gemm/matmul.hip", "-o", output], cwd=root, check=True)

asm = Path(output).read_text()
counts = {}
for body in re.split(r"\s+\.type\s+\S+,@function", asm):
    symbol = re.search(r"\.amdhsa_kernel (\S+)", body)
    if not symbol:
        continue
    # Match a complete length-prefixed C++ identifier, not the suffix of grouped_gemm.
    kernel = re.search(r"\d+(down_r4|fused_expert|grouped_gemm|grouped|gem[vm])IL.*?TypeE(20|8)E"
                       r"(?:Lj(\d+)E)?(?:Lj(\d+)E)?", symbol[1])
    wide = re.search(r"wide_(i?q[48])ILb([01])ELb([01])EE", symbol[1])
    mirror = False
    variant = ""
    if wide:
        fmt, direct, short = wide.groups()
        kind, type_id, arg = "wide_" + fmt, "8" if fmt == "q8" else "20", "32"
        mirror = direct == "1"
        if short == "1":
            variant = "_short"
            if "ds_bpermute" in body or "_dpp" not in body:
                raise SystemExit("unexpected short K reduction")
    elif "11fused_gegluE" in symbol[1]:
        kind, type_id, arg = "fused_geglu", "20", "8"
    elif kernel:
        kind, type_id, arg, columns = kernel.groups()
        if kind == "fused_expert" and columns == "2":
            kind = "fused_pairs"
    else:
        continue
    name = {"20": "IQ4_NL", "8": "Q8_0"}[type_id]
    param = int(arg or 1)
    if kind == "grouped":
        label = f"width={param} cols=1"
    elif kind == "grouped_gemm":
        label = f"width={param} cols={columns}"
        param = (param, int(columns))
        # Fold and Rows follow Width and Columns in grouped_gemm.
        if pair := re.match(r"Lb([01])ELj2E", symbol[1][kernel.end():]):
            variant = "_paired_down" if pair[1] == "1" else "_paired"
            label += f" rows=2 fold={pair[1]}"
    else:
        label = f"cols={param} {variant.lstrip('_')}".rstrip()

    def field(key):
        return int(re.search(key + r"\s+(\d+)", body)[1])

    vgpr = field("NumVgprs:")
    lds = field("amdhsa_group_segment_fixed_size")
    scratch = field("amdhsa_private_segment_fixed_size")
    waves = field("Occupancy:")
    perm = body.count("v_perm_b32")
    dot = body.count("v_dot4_i32_i8")
    if mirror:
        label += " direct"
        if body.count("global_store_dwordx4") < 2:
            raise SystemExit("missing paired vector stores")
    print(f"{name} {kind} {label} VGPR={vgpr} LDS={lds} scratch={scratch} "
          f"waves/SIMD={waves} perm={perm} dot4={dot}")
    if scratch or vgpr > 128 or waves < 2 or not dot or "Folded Spill" in body:
        raise SystemExit("gfx906 kernel resource or dot4 regression")
    if kind == "wide_q8":
        # One shared input panel and one weight panel.
        if lds != 2 * 256 * 36 + 4096 * mirror or dot != 4 * 8 * 8:
            raise SystemExit("unexpected wide Q8 tile layout or dot4 count")
    elif kind == "wide_iq4":
        # Only activations in LDS. Decode one IQ4 block per lane for all 32 tokens.
        if lds != 256 * 36 + 4096 * mirror or perm != 24 or dot != 32 * 8:
            raise SystemExit("unexpected wide IQ4 tile layout or weight reuse")
    elif kind == "fused_geglu":
        # Three Q8 panels and two 8-column x 32-row FP32 planes.
        if lds != 3 * 256 * 36 + 2 * 8 * 32 * 4 or perm != 48 or dot != 128:
            raise SystemExit("unexpected fused IQ4 GEGLU tile layout or dot4 count")
    elif kind == "down_r4":
        if lds or perm != 4 * 24 or dot != 4 * 8 * param or "global_store_dwordx4" not in body:
            raise SystemExit("unexpected four-row Down mapping")
    elif kind in ("fused_expert", "fused_pairs"):
        # Per slot, 64 activation blocks plus 32 FP32 gate/up pairs.
        rows = 2 if kind == "fused_pairs" else 1
        if (lds != param * (64 * 36 + 32 * 8) or dot != rows * 16 * param
                or perm != (rows * 48 if type_id == "20" else 0)):
            raise SystemExit("unexpected fused expert storage or projection counts")
    elif variant == "_paired_down":
        if lds != 8 * 11 * 36:
            raise SystemExit("unexpected paired Down activation panel size")
    elif lds > 16384 or bool(lds) != (kind == "gemm"):
        raise SystemExit("unexpected LDS allocation")
    if bool(perm) != (type_id == "20"):
        raise SystemExit("unexpected codebook lookup")
    counts[type_id, kind + ("_direct" if mirror else variant), param] = perm, dot

for fmt, type_id in (("q8", "8"), ("iq4", "20")):
    if (type_id, "wide_" + fmt + "_short", 32) not in counts:
        raise SystemExit("missing short K projection")
for kind in ("down_r4", "fused_pairs"):
    for cols in (8, 16):
        if ("20", kind, cols) not in counts:
            raise SystemExit(f"missing IQ4 {kind} cols={cols} kernel")
if ("8", "wide_q8_direct", 32) not in counts or ("20", "wide_iq4_direct", 32) not in counts:
    raise SystemExit("missing direct TP2 projections")
if ("8", "wide_q8", 32) not in counts:
    raise SystemExit("missing wide Q8 GEMM")
if ("20", "wide_iq4", 32) not in counts:
    raise SystemExit("missing wide IQ4 GEMM")

for type_id in ("20", "8"):
    for cols in (4, 8):
        if (type_id, "fused_expert", cols) not in counts:
            raise SystemExit("missing fused expert kernel")
    if (type_id, "gemv", 1) not in counts:
        raise SystemExit("missing GEMV")
    perm, dot = counts[type_id, "gemm", 2]
    if counts[type_id, "gemm", 4] != (perm, 2 * dot):
        raise SystemExit("column doubling must reuse each unpacked weight")
    perm, dot = counts[type_id, "grouped", 64]
    if type_id == "20" and counts[type_id, "grouped", 16] != (perm, dot):
        raise SystemExit("short IQ4 grouped GEMV must preserve unpack and dot4 counts")
    widths = (8, 16, 64) if type_id == "20" else (8, 64)
    for width in widths:
        for cols in (4, 8):
            if counts[type_id, "grouped_gemm", (width, cols)] != (perm, cols * dot):
                raise SystemExit(f"grouped GEMM must reuse each unpacked weight across {cols} slots")

if counts.get(("20", "grouped_gemm_paired", (8, 8))) != (2 * 24, 2 * 8 * 8):
    raise SystemExit("unexpected paired IQ4 Gate/Up unpack or dot4 count")
if counts.get(("20", "grouped_gemm_paired_down", (8, 8))) != (2 * 24, 2 * 8 * 8):
    raise SystemExit("unexpected paired IQ4 Down unpack or dot4 count")
if ("20", "fused_geglu", 8) not in counts:
    raise SystemExit("missing fused IQ4 GEGLU kernel")
