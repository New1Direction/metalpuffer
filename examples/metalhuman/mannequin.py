#!/usr/bin/env python3
"""Rebuild mannequin.bin, the body that demo.mm draws over the physics capsules.

The figure is the mannequin from Quaternius' Universal Animation Library (CC0):
https://quaternius.itch.io/universal-animation-library, glTF edition (.gltf + .bin).
This poses it like the physics body at rest, matches the bone lengths, moves its
53 bones onto the 11 physics bodies and bakes how open each point is to the light.

    python3 mannequin.py AnimationLibrary_Godot_Standard.gltf mannequin.bin
"""
import json
import pathlib
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

# The physics body at rest, relative to the hips: x forward, y left, z up (mh_model in metalhuman.h).
HIP, THIGH, SHIN, SOLE = 0.0965, 0.411, 0.390, 0.079
SHOULDER, CHEST, ARM = 0.176, 0.498, 0.259
WIDE = 0.945  # girth, so the figure is as slim as its shorter height asks for
CURL, HANG = np.radians(24), np.radians(86)


def load(path):
    g = json.loads(path.read_text())
    raw = (path.parent / g["buffers"][0]["uri"]).read_bytes()
    kind = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    size = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

    def read(i):
        a = g["accessors"][i]
        v = g["bufferViews"][a["bufferView"]]
        at, n = v.get("byteOffset", 0) + a.get("byteOffset", 0), size[a["type"]]
        return np.frombuffer(raw, kind[a["componentType"]], a["count"] * n, at).reshape(-1, n)

    turn = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)  # glTF: y up, z forward
    skin = g["skins"][0]
    bind = np.linalg.inv(read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float))
    names = [g["nodes"][j]["name"].removeprefix("DEF-") for j in skin["joints"]]
    parent = {c: i for i, n in enumerate(g["nodes"]) for c in n.get("children", [])}
    up = [skin["joints"].index(parent[j]) if parent.get(j) in skin["joints"] else -1 for j in skin["joints"]]
    parts, base = [], 0
    for joint, p in enumerate(g["meshes"][0]["primitives"]):
        a = p["attributes"]
        parts.append((read(a["POSITION"]) @ turn.T, read(a["NORMAL"]) @ turn.T, read(a["JOINTS_0"]).astype(int),
                      read(a["WEIGHTS_0"]).astype(float), np.full(len(read(a["POSITION"])), joint),
                      read(p["indices"]).reshape(-1, 3).astype(int) + base))
        base += len(parts[-1][0])
    return names, up, bind[:, :3, 3] @ turn.T, [np.concatenate(x) for x in zip(*parts)]


def about_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def onto_z(d):
    """The smallest rotation that points d straight down."""
    d, z = d / np.linalg.norm(d), np.array([0, 0, -1.0])
    v = np.cross(d, z)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + d @ z)


def fit(names, up, pivot):
    """One affine map per bone, from the modelled pose to the physics body at rest."""
    at = dict(zip(names, pivot))
    maps, body = [], []
    for i, name in enumerate(names):
        left = not name.endswith(".R")
        side, s, first = (1, ".L", 1) if left else (-1, ".R", 6)
        hip, knee, ankle, shoulder, elbow, hand = (
            at[n + s] for n in ("thigh", "shin", "foot", "upper_arm", "forearm", "hand"))
        root = name.split(".")[0]
        if root == "thigh":
            k = THIGH / np.linalg.norm(knee - hip)
            maps.append((np.diag([WIDE, WIDE, k]) @ onto_z(knee - hip), hip, [0, side * HIP, 0]))
            body.append(first)
        elif root == "shin":
            k = SHIN / np.linalg.norm(ankle - knee)
            maps.append((np.diag([WIDE, WIDE, k]) @ onto_z(ankle - knee), knee, [0, side * HIP, -THIGH]))
            body.append(first + 1)
        elif root in ("foot", "toe"):
            maps.append((np.diag([WIDE, WIDE, SOLE / ankle[2]]), ankle, [0, side * HIP, -THIGH - SHIN]))
            body.append(first + 2)
        elif root == "upper_arm":
            k = ARM / np.linalg.norm(elbow - shoulder)
            maps.append((about_x(-side * HANG) @ np.diag([WIDE, k, WIDE]), shoulder, [-0.03, side * SHOULDER, CHEST]))
            body.append(first + 3)
        elif root == "forearm":
            out = [-0.03, side * (SHOULDER + ARM * np.cos(HANG)), CHEST - ARM * np.sin(HANG)]
            maps.append((about_x(-side * HANG) * WIDE, elbow, out))
            body.append(first + 4)
        elif np.linalg.norm(pivot[i] - hand) < 0.25 and abs(pivot[i][1]) > 0.7:
            # Hands: the wrist follows the forearm, and the fingers curl a little at every joint.
            m, p, q = maps[up[i]]
            here = m @ (pivot[i] - p) + q
            relax = 0 if root == "hand" else CURL * (0.35 if root == "thumb" else 1)
            maps.append((m @ about_x(-side * relax), pivot[i], here))
            body.append(first + 4)
        else:
            maps.append(None)
            body.append(0)
    return maps, body


def torso(p, hips, shoulders):
    """The trunk, neck and head are one physics body."""
    q = p.copy()
    lower = CHEST / (shoulders - hips)
    z = p[:, 2] - hips
    q[:, 2] = np.where(p[:, 2] < shoulders, z * lower, CHEST + (p[:, 2] - shoulders) * 0.90)
    q[:, 0] = p[:, 0] * WIDE + 0.030 * np.clip(z / (shoulders - hips), 0, 1) ** 2
    q[:, 1] = p[:, 1] * WIDE
    return q


def weld(p, n, limit=0.7):
    """Give points that share a place one normal, unless they meet at a real edge."""
    place = np.unique(np.round(p, 5), axis=0, return_inverse=True)[1].ravel()
    order = np.argsort(place, kind="stable")
    out = n.copy()
    for same in np.split(order, np.nonzero(np.diff(place[order]))[0] + 1):
        if len(same) > 1:
            out[same] = (n[same] @ n[same].T > limit) @ n[same]
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def openness(p, n, tri, some, rays=96, reach=0.45):
    """Share of the light that reaches each of some points past the figure itself."""
    rng = np.random.default_rng(1)
    u, v = (np.arange(rays) + rng.random(rays)) / rays, (np.arange(rays) * 0.61803398875) % 1
    r, t = np.sqrt(u), 2 * np.pi * v
    disk = np.stack([r * np.cos(t), r * np.sin(t), np.sqrt(1 - u)], 1)
    a, b, c = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
    e1, e2, mid = b - a, c - a, (a + b + c) / 3
    size = np.sqrt(np.max([((q - mid) ** 2).sum(1) for q in (a, b, c)], 0))
    out = np.empty(len(some))
    for i, (o, k) in enumerate(zip(p[some], n[some])):
        side = np.cross(k, [1, 0, 0] if abs(k[0]) < 0.7 else [0, 1, 0])
        side /= np.linalg.norm(side)
        d = disk @ np.stack([side, np.cross(k, side), k])
        o = o + 0.002 * k
        near = np.nonzero((np.linalg.norm(mid - o, axis=1) < reach + size) & (((mid - o) @ k) > -size))[0]
        pv = np.cross(d[:, None], e2[near][None])
        det = (pv * e1[near]).sum(2)
        inv = 1 / np.where(abs(det) < 1e-12, 1e-12, det)
        s = o - a[near]
        x = (pv * s).sum(2) * inv
        qv = np.cross(s, e1[near])
        y, far = (d @ qv.T) * inv, (qv * e2[near]).sum(1) * inv
        far = np.where((x >= 0) & (y >= 0) & (x + y <= 1) & (far > 1e-4), far, np.inf).min(1, initial=np.inf)
        out[i] = np.clip(far / reach, 0, 1).mean()
    return out


def main(source, target):
    names, up, pivot, (p, n, joint, weight, part, tri) = load(pathlib.Path(source))
    at = dict(zip(names, pivot))
    maps, body = fit(names, up, pivot)
    weight = weight / weight.sum(1, keepdims=True)
    trunk = torso(p, at["thigh.L"][2], at["upper_arm.L"][2])
    q, m = np.zeros_like(p, float), np.zeros((len(p), 3, 3))
    for j, x in enumerate(maps):
        w = (weight * (joint == j)).sum(1)
        q += w[:, None] * (trunk if x is None else (p - x[1]) @ x[0].T + x[2])
        m += w[:, None, None] * (np.diag([WIDE, WIDE, WIDE]) if x is None else x[0])
    n = np.einsum("nij,nj->ni", np.linalg.inv(m).transpose(0, 2, 1), n)
    n = weld(q, n / np.linalg.norm(n, axis=1, keepdims=True))

    share = np.zeros((len(p), 11))
    for j, b in enumerate(body):
        share[:, b] += (weight * (joint == j)).sum(1)
    bone = np.argsort(-share, 1, kind="stable")[:, :4]
    part4 = np.take_along_axis(share, bone, 1)
    part4 = np.round(255 * part4 / part4.sum(1, keepdims=True)).astype(int)
    part4[:, 0] += 255 - part4.sum(1)

    with ProcessPoolExecutor(4) as pool:
        some = np.array_split(np.arange(len(p)), 4)
        light = np.concatenate(list(pool.map(openness, [q] * 4, [n] * 4, [tri] * 4, some)))
    rows = np.zeros(len(p), np.dtype([("p", "<f4", 3), ("n", "<i2", 4), ("b", "u1", 4), ("w", "u1", 4)]))
    rows["p"], rows["b"], rows["w"] = q, bone, part4
    rows["n"][:, :3] = np.round(n * 32767)
    rows["n"][:, 3] = np.round((0.02 + 0.98 * light) * 32767) * np.where(part, -1, 1)  # below zero: a dark joint
    pathlib.Path(target).write_bytes(struct.pack("<4sII", b"MHM1", len(p), tri.size) + rows.tobytes() + tri.astype("<u2").tobytes())
    print(f"{target}: {len(p)} points, {len(tri)} triangles, from {q.min(0).round(3)} to {q.max(0).round(3)} m")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
