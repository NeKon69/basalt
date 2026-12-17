"""python3 -m unittest tools.test_layer_states"""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layer_directions import directions  # noqa: E402
from layer_states import read_expert_sums, read_layer_routes, read_layer_states, read_shared_expert_sums  # noqa: E402


class LayerStatesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def dump(self, name, rows, first=0):
        p, l, h, d = rows.shape
        path = self.root / name
        header = struct.pack("<4s7I", b"BLS1", 1, l, d, p, 1, h, first)
        bits = rows.astype("<f4").view("<u4") >> 16
        path.write_bytes(header + bits.astype("<u2").tobytes())
        return path

    def test_positions_and_order(self):
        rows = np.arange(-24, 24).reshape(2, 3, 4, 2)
        pos, actual = read_layer_states(self.dump("a", rows, 17))
        self.assertEqual(pos, range(17, 19))
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_array_equal(actual, rows)

    def test_malformed(self):
        path = self.dump("a", np.ones((1, 2, 4, 3)))
        data = path.read_bytes()
        for bad in [data[:25], data[:-1], data + b"x", b"?" + data[1:],
                    data[:4] + b"\x02" + data[5:], data[:20] + b"\x00" + data[21:]]:
            path.write_bytes(bad)
            with self.assertRaises(ValueError):
                read_layer_states(path)

    def test_expert_sums(self):
        path = self.root / "sums"
        header = struct.pack("<4s7I", b"BES1", 1, 2, 2, 3, 2, 0, 0)
        counts = np.array([[2, 1, 1], [0, 2**33, 2**33]], dtype="<u8")
        sums = np.array([[[1, 2], [-3, 4], [5, 6]], [[0, 0], [8, 9], [10, 11]]], dtype="<f4")
        data = header + counts.tobytes() + sums.tobytes()
        path.write_bytes(data)
        actual, hits = read_expert_sums(path)
        np.testing.assert_array_equal(actual, sums)
        np.testing.assert_array_equal(hits, counts)
        for bad in (data[:31], data[:-1], data + b"x", b"!" + data[1:], data[:20] + b"\x04" + data[21:]):
            path.write_bytes(bad)
            with self.assertRaises(ValueError):
                read_expert_sums(path)

    def test_shared_expert_sums(self):
        path = self.root / "sums.bes.shared"
        header = struct.pack("<4s7I", b"BSS1", 1, 2, 3, 0, 0, 0, 0)
        sums = np.array([[6, 4, 1.5], [-2, 0, 3]], dtype="<f4")
        data = header + sums.tobytes()
        path.write_bytes(data)
        actual = read_shared_expert_sums(path)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_array_equal(actual, sums)
        for bad in (data[:31], data[:-1], data + b"x", b"BES1" + data[4:],
                    data[:4] + struct.pack("<I", 2) + data[8:],
                    data[:12] + bytes(4) + data[16:], data[:16] + struct.pack("<I", 1) + data[20:]):
            path.write_bytes(bad)
            with self.assertRaises(ValueError):
                read_shared_expert_sums(path)

    def test_routes(self):
        rows = np.ones((2, 3, 4, 5))
        path = self.dump("a.bls", rows, 17)
        with self.assertRaises(FileNotFoundError):
            read_layer_routes(path)
        sidecar = Path(f"{path}.routes")
        ids = np.arange(24, dtype="<i4").reshape(3, 2, 4) + 256
        weights = (ids - 255).astype("<f4") / 32
        header = struct.pack("<4s7I", b"BLR1", 1, 3, 5, 2, 4, 4, 17)
        data = header + ids.tobytes() + weights.tobytes()
        sidecar.write_bytes(data)
        pos, actual, w = read_layer_routes(path)
        self.assertEqual(pos, range(17, 19))
        self.assertEqual(actual.dtype, np.int32)
        self.assertEqual(w.dtype, np.float32)
        np.testing.assert_array_equal(actual, ids.transpose(1, 0, 2))
        np.testing.assert_array_equal(w, weights.transpose(1, 0, 2))
        for bad in [data[:20], data[:-1], data + b"x", b"?" + data[1:], data[:28] + b"\0" + data[29:],
                    struct.pack("<4s7I", b"BLR1", 1, 3, 5, 2, 0, 4, 17)]:
            sidecar.write_bytes(bad)
            with self.assertRaises(ValueError):
                read_layer_routes(path)
            np.testing.assert_array_equal(read_layer_states(path)[1], rows)

    def test_standalone_routes(self):
        base = self.root / "sample.bls"
        path = self.root / "sample.bls.routes"
        ids = np.arange(12, dtype="<i4").reshape(2, 3, 2)
        weights = (ids + 1).astype("<f4") / 16
        payload = ids.tobytes() + weights.tobytes()
        header = struct.pack("<4s7I", b"BLR1", 1, 2, 5, 3, 2, 4, 17)
        path.write_bytes(header + payload)
        for arg in (path, str(base)):
            positions, actual, w = read_layer_routes(arg)
            self.assertEqual(positions, range(17, 20))
            np.testing.assert_array_equal(actual, ids.swapaxes(0, 1))
            np.testing.assert_array_equal(w, weights.swapaxes(0, 1))
        with self.assertRaises(FileNotFoundError):
            read_layer_states(base)
        for bad in [header[:20], header + payload[:-1], header + payload + b"x",
                    b"BLS1" + header[4:] + payload, header[:28] + b"\xff" * 4 + payload,
                    header[:12] + bytes(4) + header[16:] + payload,
                    header[:24] + bytes(4) + header[28:] + payload]:
            path.write_bytes(bad)
            with self.assertRaises(ValueError):
                read_layer_routes(path)

    def test_equal_prompt_weights(self):
        x = np.arange(12).reshape(1, 2, 2, 3)
        a = [self.dump("a", x), self.dump("b", np.concatenate([x + 2, x + 6]))]
        b = [self.dump("c", np.ones_like(x))]
        np.testing.assert_array_equal(directions(a, b)["vectors"], x[0].mean(axis=1) + 1)
        np.testing.assert_array_equal(directions(a, b, True)["vectors"], x[0] + 1)
        with self.assertRaises(ValueError):
            directions(a, [self.dump("d", x[:, :, :1])])
