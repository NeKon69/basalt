"""Read Basalt prefill captures. No model or CUDA installation required."""
import os
import struct
from pathlib import Path

import numpy as np


HEADER = struct.Struct("<4s7I")


def read_expert_sums(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return weighted float32 sums [layer, expert, channel] and uint64 counts [layer, expert]."""
    with open(path, "rb") as f:
        header = f.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError(f"{f.name}: truncated expert sums header")
        magic, version, layers, width, experts, k, r0, r1 = HEADER.unpack(header)
        if (magic, version, r0, r1) != (b"BES1", 1, 0, 0):
            raise ValueError(f"{f.name}: unknown expert sums format")
        bins = layers * experts
        size = HEADER.size + bins * (8 + 4 * width)
        if not layers or not width or not 0 < k <= experts or os.fstat(f.fileno()).st_size != size:
            raise ValueError(f"{f.name}: invalid expert sums shape or payload length")
        counts = np.fromfile(f, dtype="<u8", count=bins)
        sums = np.fromfile(f, dtype="<f4", count=bins * width)
    return sums.reshape(layers, experts, width), counts.reshape(layers, experts)


def read_shared_expert_sums(path: str | Path) -> np.ndarray:
    """Return gate-weighted float32 sums [layer, channel] from the .shared sidecar."""
    with open(path, "rb") as f:
        header = f.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError(f"{f.name}: truncated shared expert sums header")
        magic, version, layers, width, *reserved = HEADER.unpack(header)
        if (magic, version) != (b"BSS1", 1) or any(reserved):
            raise ValueError(f"{f.name}: unknown shared expert sums format")
        n = layers * width
        if not n or os.fstat(f.fileno()).st_size != HEADER.size + 4 * n:
            raise ValueError(f"{f.name}: invalid shared expert sums shape or payload length")
        return np.fromfile(f, dtype="<f4", count=n).reshape(layers, width)


def _layer_header(f):
    header = f.read(HEADER.size)
    if len(header) != HEADER.size:
        raise ValueError(f"{f.name}: truncated layer header")
    magic, version, layers, width, count, dtype, streams, first = HEADER.unpack(header)
    if (magic, version, dtype) != (b"BLS1", 1, 1):
        raise ValueError(f"{f.name}: unknown layer format or dtype")
    n = count * layers * streams * width
    if not n or first + count > 2**32 or os.fstat(f.fileno()).st_size != HEADER.size + 2 * n:
        raise ValueError(f"{f.name}: invalid layer shape or payload length")
    return range(first, first + count), (count, layers, streams, width)


def read_layer_states(path: str | Path) -> tuple[range, np.ndarray]:
    """Return absolute token positions and float32 [position, layer, stream, channel]."""
    with open(path, "rb") as f:
        positions, shape = _layer_header(f)
        bits = np.fromfile(f, dtype="<u2").astype(np.uint32)
    bits <<= 16  # BF16 is the high half of an IEEE float32
    return positions, bits.view(np.float32).reshape(shape)


def read_layer_routes(path: str | Path) -> tuple[range, np.ndarray, np.ndarray]:
    """Return positions, int32 expert IDs and float32 weights [position, layer, k].

    Pass the .bls.routes file or its .bls base path. The state file is optional.
    Missing sidecars (older or dense captures) raise FileNotFoundError.
    """
    base = Path(path)
    if base.suffix == ".routes" and not Path(f"{base}.routes").exists():
        base = base.with_suffix("")
    with open(f"{base}.routes", "rb") as f:
        header = f.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError(f"{f.name}: truncated router header")
        magic, version, layers, width, count, k, streams, first = HEADER.unpack(header)
        if (magic, version) != (b"BLR1", 1):
            raise ValueError(f"{f.name}: unknown router format")
        n = count * layers * k
        if not n or not width or not streams or first + count > 2**32 or os.fstat(f.fileno()).st_size != HEADER.size + 8 * n:
            raise ValueError(f"{f.name}: invalid router shape or payload length")
        positions = range(first, first + count)
        if base.exists():
            with base.open("rb") as states:
                if _layer_header(states) != (positions, (count, layers, streams, width)):
                    raise ValueError(f"{f.name}: mismatched layer capture")
        ids = np.fromfile(f, dtype="<i4", count=n)
        weights = np.fromfile(f, dtype="<f4", count=n)
    shape = layers, count, k
    return positions, ids.reshape(shape).swapaxes(0, 1), weights.reshape(shape).swapaxes(0, 1)
