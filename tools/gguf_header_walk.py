#!/usr/bin/env python3
"""Walk the GGUF v2/v3 header (KV metadata + tensor-info table) of a file
whose head is already fully written — e.g. a shard that wget is still filling.

Reads in bounded chunks, so the walker itself needs only ~a few MB of RAM and
never touches the bulk of the tensor data. Prints a summary of the metadata
(large arrays elided) and the tensor table (tensor name / dims / quant type /
file offset).

This is the "verify from real source" grounding tool: the tensor names it
dumps are what the Qwen4(HF)<->GGUF name map is built against, not a
re-derivation from memory.

Usage:
    python3 tools/gguf_header_walk.py MODEL.gguf [--max-bytes N]
                                                 [--dump-tensors FILE]
                                                 [--all-tensors]

Reference (read before changing formats/types):
  * llama.cpp constants.py  GGMLQuantizationType / GGUFValueType tables
    (see crates/barellm-gguf/src/reader.rs header comment for the exact
    pinned paths + line numbers).
"""

import argparse
import struct
import sys
from collections import Counter

# GGUFValueType names (llama.cpp constants.py, pinned as @7819 in reader.rs docs)
VT = {0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32", 6: "f32",
      7: "bool", 8: "str", 9: "array", 10: "u64", 11: "i64", 12: "f64"}

# GGMLQuantizationType subset used by Qwen4 GGUFs (names from reader.rs table)
QT_NAME = {
    0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 30: "BF16", 39: "MXFP4", 40: "NVFP4", 43: "F8_E4M3",
}

TRUNC = 96


def quant_name(t: int) -> str:
    return QT_NAME.get(t, f"type{t}")


class Cursor:
    INT_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
                   10: "<Q", 11: "<q"}
    MAX_ARRAY_ELEMS = 8_000_000  # sanity cap; qwen4 token lists are ~260k

    def __init__(self, buf: bytes):
        self.buf = buf
        self.pos = 0

    def need_scalars(self, n: int):
        if self.pos + n > len(self.buf):
            raise Truncated(f"need {n} bytes at pos {self.pos}")

    def skip(self, n: int):
        self.need_scalars(n)
        self.pos += n

    def u8(self) -> int:
        self.need_scalars(1)
        v = self.buf[self.pos]
        self.pos += 1
        return v

    def u32(self) -> int:
        self.need_scalars(4)
        (v,) = struct.unpack_from("<I", self.buf, self.pos)
        self.pos += 4
        return v

    def u64(self) -> int:
        self.need_scalars(8)
        (v,) = struct.unpack_from("<Q", self.buf, self.pos)
        self.pos += 8
        return v

    def string(self) -> bytes:
        n = self.u64()
        if n > (1 << 30):
            raise ValueError(f"string too large: {n}")
        self.skip(n)
        return self.buf[self.pos - n:self.pos]

    def value(self, depth: int = 0, want_preview: bool = True, vt: int | None = None):
        """Read one value, consuming it fully. Returns (kind, preview).

        Pass vt when the caller already consumed the GGUFValueType word, so it
        is not read twice."""
        if vt is None:
            vt = self.u32()
        if vt == 8:  # string
            s = self.string().decode("utf-8", errors="replace")[:TRUNC]
            return "str", s
        if vt == 9:  # array (always travelled to find its end)
            etype = self.u32()
            n = self.u64()
            if n > self.MAX_ARRAY_ELEMS:
                raise ValueError(f"array too large: {n}")
            ename = VT.get(etype, f"type{etype}")
            preview: list = []
            for _ in range(n):
                # GGUF array elements carry NO per-element vtype word; they
                # are raw values of the array's etype.
                if want_preview and depth < 2 and len(preview) < 4:
                    _, v = self.value(depth + 1, True, vt=etype)
                    preview.append(v)
                else:
                    self.value(depth + 1, False, vt=etype)
            s = f"[{ename} len={n}]"
            if preview:
                s += f" {preview}"
            return "array", s
        if vt == 7:
            return "bool", str(bool(self.u8()))
        if vt == 6:
            self.need_scalars(4)
            (v,) = struct.unpack_from("<f", self.buf, self.pos)
            self.pos += 4
            return "f32", f"{v:.8g}"
        if vt == 12:
            self.need_scalars(8)
            (v,) = struct.unpack_from("<d", self.buf, self.pos)
            self.pos += 8
            return "f64", f"{v:.10g}"
        if vt in self.INT_SCALARS:
            fmt = self.INT_SCALARS[vt]
            self.need_scalars(struct.calcsize(fmt))
            (v,) = struct.unpack_from(fmt, self.buf, self.pos)
            self.pos += struct.calcsize(fmt)
            return VT[vt], str(v)
        raise KeyError(f"unknown GGUFValueType {vt}")


class Truncated(Exception):
    pass


def read_head(path: str, max_bytes: int) -> bytes:
    chunks = []
    total = 0
    with open(path, "rb") as f:
        while total < max_bytes:
            want = min(4 << 20, max_bytes - total)
            b = f.read(want)
            if not b:
                break
            chunks.append(b)
            total += len(b)
    return b"".join(chunks)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path")
    ap.add_argument("--max-bytes", type=int, default=256 << 20,
                    help="head bytes to read (default 256 MiB)")
    ap.add_argument("--dump-tensors", metavar="FILE",
                    help="write full tensor table (name dims type offset) here")
    ap.add_argument("--all-tensors", action="store_true",
                    help="print the full tensor table instead of first/last 12")
    args = ap.parse_args()

    try:
        buf = read_head(args.path, args.max_bytes)
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if len(buf) < 24:
        print("error: file shorter than GGUF header", file=sys.stderr)
        return 1

    if buf[0:4] != b"GGUF":
        print(f"error: bad magic {buf[0:4]!r}", file=sys.stderr)
        return 1
    cur = Cursor(buf)
    cur.skip(4)  # magic already verified directly on buf
    version = cur.u32()
    if version not in (2, 3):
        print(f"error: unsupported version {version}", file=sys.stderr)
        return 1
    tensor_count = cur.u64()
    kv_count = cur.u64()

    print(f"file        : {args.path}  (head read: {len(buf):,} bytes)")
    print(f"version     : {version}")
    print(f"tensor_count: {tensor_count}")
    print(f"kv_count    : {kv_count}")
    print("--- metadata ---")

    for i in range(kv_count):
        try:
            key = cur.string().decode("utf-8", errors="replace")
            vt_raw = cur.u32()
            kind, val = cur.value(0, vt=vt_raw)
        except (Truncated, KeyError, ValueError, IndexError) as e:
            print(f"!! stopped at KV #{i} ({key if 'key' in dir() else '?'}): {e}")
            print(f"   raise --max-bytes if the KV section is longer than "
                  f"{len(buf):,} bytes")
            return 2
        val_s = val if val is not None else f"<{kind}>"
        if len(val_s) > 120:
            val_s = val_s[:120] + "…"
        print(f"  {key:42s} : {vt_raw:2d} {kind:12s} {val_s}")

    print("--- tensor table ---")
    try:
        rows = []
        for i in range(tensor_count):
            name = cur.string().decode("utf-8", errors="replace")
            n_dims = cur.u32()
            dims = [cur.u64() for _ in range(n_dims)]
            qtype = cur.u32()
            offset = cur.u64()
            rows.append((name, dims, qtype, offset))
    except (Truncated, IndexError, ValueError) as e:
        print(f"!! truncated reading tensor #{i}: {e}", file=sys.stderr)
        print(f"   need at least ~{cur.pos + (1 << 20):,} bytes", file=sys.stderr)
        return 2

    data_start_raw = cur.pos
    # general.alignment default 32; padding only matters for data placement
    alignment = 32
    pad = (-data_start_raw) % alignment
    print(f"  data offset (after pad to {alignment}): {data_start_raw} + {pad} "
          f"= {data_start_raw + pad}")

    type_hist = Counter(quant_name(q) for _, _, q, _ in rows)
    print(f"  quant-type histogram: " +
          ", ".join(f"{k}×{v}" for k, v in sorted(type_hist.items())))

    def fmt(r):
        name, dims, qtype, offset = r
        return f"  {name:64s} {'x'.join(map(str, dims)):28s} {quant_name(qtype):8s} @{offset}"

    shown = rows if args.all_tensors else (rows[:12] + ["..."] + rows[-12:]
                                           if len(rows) > 24 else rows)
    for r in shown:
        print(fmt(r) if r != "..." else "  …")

    if args.dump_tensors:
        with open(args.dump_tensors, "w") as f:
            for name, dims, qtype, offset in rows:
                f.write(f"{name}\t{'x'.join(map(str, dims))}\t"
                        f"{quant_name(qtype)}\t{offset}\n")
        print(f"\nfull table ({len(rows)} tensors) written to {args.dump_tensors}")

    return 0


if __name__ == "__main__":
    sys.exit(main())