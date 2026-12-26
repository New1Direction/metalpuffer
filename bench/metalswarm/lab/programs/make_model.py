"""Write a small Core ML network without coremltools: eight 3x3 convolutions with ReLU, 32 channels, 64x64.

  make_model.py OUT.mlmodel

Weights come from a fixed generator, so every machine tests the same bytes. The file is the plain
protobuf of Apple's published NeuralNetwork specification, version 4.
"""

import random
import struct
import sys

CHANNELS, SIDE, LAYERS = 32, 64, 8


def varint(n: int) -> bytes:
    out = b""
    while n > 127:
        out, n = out + bytes([n & 127 | 128]), n >> 7
    return out + bytes([n])


def number(field: int, value: int) -> bytes:
    return varint(field << 3) + varint(value)


def nested(field: int, body: bytes | str) -> bytes:
    body = body.encode() if isinstance(body, str) else body
    return varint(field << 3 | 2) + varint(len(body)) + body


def feature(name: str) -> bytes:
    shape = nested(1, b"".join(map(varint, (CHANNELS, SIDE, SIDE))))
    return nested(1, name) + nested(3, nested(5, shape + number(2, 65568)))  # float32 multi-array


def layer(name: str, source: str, target: str, body: bytes) -> bytes:
    return nested(1, nested(1, name) + nested(2, source) + nested(3, target) + body)


def model() -> bytes:
    rng, net = random.Random(20261225), b""
    for i in range(LAYERS):
        weights = struct.pack(f"<{CHANNELS * CHANNELS * 9}f", *(rng.gauss(0, 1 / (3 * CHANNELS**0.5)) for _ in range(CHANNELS * CHANNELS * 9)))
        pair = lambda field, v: nested(field, varint(v) * 2)  # noqa: E731
        conv = number(1, CHANNELS) + number(2, CHANNELS) + number(10, 1) + pair(20, 3) + pair(30, 1) + pair(40, 1) + nested(51, b"") + nested(90, nested(1, weights))
        net += layer(f"conv{i}", "x" if i == 0 else f"h{i}", f"c{i}", nested(100, conv))
        net += layer(f"relu{i}", f"c{i}", "y" if i == LAYERS - 1 else f"h{i + 1}", nested(130, nested(10, b"")))
    description = nested(1, feature("x")) + nested(10, feature("y"))
    return number(1, 4) + nested(2, description) + nested(500, net)


if __name__ == "__main__":
    with open(sys.argv[1], "wb") as f:
        f.write(model())
