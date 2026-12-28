#!/usr/bin/env python3
"""Make engine/letters.bin, the steel letters of the headline.

Each letter is cut from sheet metal, welded along its edge and blown up with pressure, as in
hydroforming. The bulge solves the Poisson equation inside the weld, which is the shape a thin skin
takes under even pressure. Small buckles run in from the weld, where real sheet metal has to shrink.

    pip install numpy scipy shapely triangle fonttools brotli
    python3 letters.py ../fonts/gasoek-one.woff2 ../engine/letters.bin

The file is gzipped. Inside, little endian: "MPL3", letter count, grid cells per letter height, grid
columns and grid rows. Then per letter: character code, points, corners and first grid column as uint32,
then its width, left bearing and the position of its first grid cell as float32. Then for all letters
together, as int16: point x, point y, corners, pressure and buckles. All but the character table are
stored as differences, along the list for points and corners and in both directions for the two grids,
low bytes before high bytes. js/letters.js undoes that.

The page samples the pressure with a smooth curve and takes its square root to get the bulge, once per
pixel, so reflections stay clean at any size.
"""
import gzip
import struct
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import shapely
import shapely.geometry as sg
import triangle
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.ttLib import TTFont

LETTERS = "METALPUFR"
FLANGE = 0.013          # the flat welded rim
STEP = 0.026            # spacing of points along the edge
CELLS = 96              # grid cells per letter height
EDGE = 5                # empty cells around each letter


def outline(font, char, steps=14):
    """The letter as a polygon, with capitals one unit tall."""
    glyphs, name = font.getGlyphSet(), font.getBestCmap()[ord(char)]
    pen = DecomposingRecordingPen(glyphs)
    glyphs[name].draw(pen)
    tall = font["OS/2"].sCapHeight or 700
    rings, ring, at = [], [], None
    for op, args in pen.value:
        if op == "moveTo":
            ring, at = [args[0]], args[0]
        elif op == "lineTo":
            ring.append(args[0])
            at = args[0]
        elif op in ("qCurveTo", "curveTo"):
            points = list(args)
            if op == "qCurveTo":  # a run of quadratic curves with implied points between them
                curves = []
                for i in range(len(points) - 1):
                    end = points[i + 1] if i == len(points) - 2 else tuple((np.array(points[i]) + points[i + 1]) / 2)
                    curves.append((points[i], end))
                for c, e in curves:
                    a, c, e = map(np.array, (at, c, e))
                    ring += [tuple((1 - t) ** 2 * a + 2 * t * (1 - t) * c + t * t * e) for t in np.linspace(0, 1, steps + 1)[1:]]
                    at = tuple(e)
            else:
                a, c, d, e = map(np.array, (at, *points))
                ring += [tuple((1 - t) ** 3 * a + 3 * t * (1 - t) ** 2 * c + 3 * t * t * (1 - t) * d + t ** 3 * e)
                         for t in np.linspace(0, 1, steps + 1)[1:]]
                at = tuple(e)
        elif op == "closePath" and len(ring) > 2:
            rings.append(np.array(ring, float) / tall)
    shape = sg.Polygon()
    for r in rings:  # inner outlines cut holes
        shape = shape.symmetric_difference(sg.Polygon(r).buffer(0))
    return shape, font["hmtx"][name][0] / tall


def loops(shape, step):
    """Evenly spaced points along every edge of a shape, keeping its corners."""
    out = []
    for poly in getattr(shape, "geoms", [shape]):
        for ring in (poly.exterior, *poly.interiors):
            p = np.asarray(ring.simplify(0.0006).coords)[:-1]
            a, b = p - np.roll(p, 1, 0), np.roll(p, -1, 0) - p
            bend = abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))
            corner = np.nonzero(bend > 0.35)[0]
            line = sg.LinearRing(p)
            stops = sorted(line.project(sg.Point(p[i])) for i in corner) or [0.0]
            pts = []
            for s, e in zip(stops, stops[1:] + [stops[0] + line.length]):
                n = max(1, round((e - s) / step))
                pts += [line.interpolate((s + (e - s) * k / n) % line.length).coords[0] for k in range(n)]
            out.append(np.array(pts))
    return out


def mesh(rings, holes, area):
    points, edges, n = [], [], 0
    for r in rings:
        points.append(r)
        edges.append(np.stack([np.arange(len(r)), np.roll(np.arange(len(r)), -1)], 1) + n)
        n += len(r)
    job = dict(vertices=np.concatenate(points), segments=np.concatenate(edges))
    if len(holes):
        job["holes"] = np.array(holes)
    return triangle.triangulate(job, f"pq28a{area:.7f}")


def inside_points(shape):
    return [np.array(sg.Polygon(r).representative_point().coords[0])
            for p in getattr(shape, "geoms", [shape]) for r in p.interiors]


def solve(p, t, fixed):
    """Finite elements for -laplace(u) = 1, with u = 0 at the weld."""
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    area = 0.5 * ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    g = np.stack([np.stack([b[:, 1] - c[:, 1], c[:, 0] - b[:, 0]], 1), np.stack([c[:, 1] - a[:, 1], a[:, 0] - c[:, 0]], 1),
                  np.stack([a[:, 1] - b[:, 1], b[:, 0] - a[:, 0]], 1)], 1) / (2 * area)[:, None, None]
    k = np.einsum("tid,tjd,t->tij", g, g, abs(area))
    n = len(p)
    K = sp.csr_matrix((k.ravel(), (np.repeat(t, 3, 1).ravel(), np.tile(t, 3).ravel())), (n, n))
    f = np.bincount(t.ravel(), np.repeat(abs(area) / 3, 3), n)
    free = np.setdiff1d(np.arange(n), fixed)
    u = np.zeros(n)
    u[free] = spl.spsolve(K[free][:, free].tocsc(), f[free])
    return u


def buckles(p, rings, seed):
    """Shallow folds that run in from the weld. They fade before they meet the ones from the other side."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(p))
    best = np.full(len(p), np.inf)
    for r in rings:
        line = sg.LinearRing(r)
        q = shapely.points(p)
        far, along = shapely.distance(line, q), shapely.line_locate_point(line, q)
        n = max(3, round(line.length / 0.17))
        phase, size = rng.uniform(0, 2 * np.pi, 3), rng.uniform(0.55, 1.0, 3)
        a = 2 * np.pi * along / line.length
        fold = np.sin(n * a + 0.9 * np.sin(3 * a + phase[0])) * (0.55 + 0.45 * np.sin(max(1, n // 4) * a + phase[1])) * size[0]
        depth = far / 0.070
        wave = fold * depth ** 1.5 * np.exp(1.5 * (1 - depth))
        out = np.where(far < best, wave, out)
        best = np.minimum(best, far)
    return out * 0.0050


def sample(p, t, value, at):
    """Read a finite element solution at other points. Outside the mesh the result is nan."""
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    tree = shapely.STRtree(shapely.polygons(np.stack([a, b, c, a], 1)))
    which, tri = tree.query(shapely.points(at), "intersects")
    out = np.full(len(at), np.nan)
    q, a, b, c = at[which], a[tri], b[tri], c[tri]
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    u = ((b[:, 1] - c[:, 1]) * (q[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (q[:, 1] - c[:, 1])) / d
    v = ((c[:, 1] - a[:, 1]) * (q[:, 0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (q[:, 1] - c[:, 1])) / d
    k = t[tri]
    out[which] = u * value[k[:, 0]] + v * value[k[:, 1]] + (1 - u - v) * value[k[:, 2]]
    return out


def letter(font, char):
    shape, advance = outline(font, char)
    weld = shape.buffer(-FLANGE, join_style="mitre", mitre_limit=2)
    # Solve on a fine mesh, then read it off on an even grid.
    fine = mesh(loops(weld, 0.010), inside_points(weld), 0.00006)
    p, t = fine["vertices"], fine["triangles"]
    u = solve(p, t, np.nonzero(fine["vertex_markers"].ravel() == 1)[0])
    x0, y0, x1, y1 = shape.bounds
    cols, rows = int(np.ceil((x1 - x0) * CELLS)) + 2 * EDGE, int(np.ceil((y1 - y0) * CELLS)) + 2 * EDGE
    gx, gy = np.meshgrid(x0 + (np.arange(cols) - EDGE) / CELLS, y0 + (np.arange(rows) - EDGE) / CELLS)
    at = np.column_stack([gx.ravel(), gy.ravel()])
    field = sample(p, t, u, at)
    # Carry the slope on past the weld, below zero, so the smooth curve through the grid has no kink there.
    out = np.isnan(field)
    foot = shapely.get_coordinates(shapely.shortest_line(weld.boundary, shapely.points(at[out]))).reshape(-1, 2, 2)[:, 0]
    away = at[out] - foot
    far = np.linalg.norm(away, axis=1)
    back = sample(p, t, u, foot - away / np.maximum(far, 1e-9)[:, None] * 0.008)
    field[out] = -np.nan_to_num(back, nan=0.0) / 0.008 * far
    fold = buckles(at, loops(weld, STEP), ord(char)) * (field > 0)
    grid = np.stack([field, fold], 1).reshape(rows, cols, 2)
    # The drawn shape: a pillow and a flat flange around it.
    rings = loops(weld, STEP)
    inner = [r for d, k in ((0.012, 1.0), (0.040, 1.3)) if not (s := weld.buffer(-d)).is_empty for r in loops(s, STEP * k)]
    pillow = mesh(rings + inner, inside_points(weld), 0.004)
    keep = [np.array(q.representative_point().coords[0]) for q in getattr(weld, "geoms", [weld])] + inside_points(shape)
    flat = mesh(loops(shape, STEP) + rings, keep, 0.01)
    points = np.concatenate([pillow["vertices"], flat["vertices"]])
    kind = np.concatenate([np.ones(len(pillow["vertices"])), np.zeros(len(flat["vertices"]))])
    corners = np.concatenate([pillow["triangles"], flat["triangles"] + len(pillow["vertices"])])
    return points, corners, kind, grid, advance, x0, y0


def packed(values, grid=False):
    """Differences, then all low bytes followed by all high bytes, which gzip likes."""
    v = np.round(values).astype(np.int64)
    for axis in range(2 if grid else 1):
        v = np.diff(v, axis=axis, prepend=0)
    v = v.astype("<i2").ravel()
    return v.view("u1").reshape(-1, 2).T.tobytes()


def main(source, target):
    font = TTFont(source)
    font.flavor = None
    made = [letter(font, c) for c in LETTERS]
    tall = max(m[3].shape[0] for m in made)
    head, column = [], 0
    for char, (p, t, _, grid, advance, x0, y0) in zip(LETTERS, made):
        head.append(struct.pack("<IIIIffff", ord(char), len(p), t.size, column, advance, x0, x0 - EDGE / CELLS, y0 - EDGE / CELLS))
        column += grid.shape[1]
        print(f"{char}: {len(p)} points, {len(t)} triangles, grid {grid.shape[1]} x {grid.shape[0]}, pressure {grid[..., 0].max():.4f}")
    grid = np.concatenate([np.pad(m[3], ((0, tall - len(m[3])), (0, 0), (0, 0)), "edge") for m in made], 1)
    # The pillow's points are marked by an odd x. The flange's are even.
    x = np.concatenate([np.round(m[0][:, 0] * 8192) * 2 + m[2] for m in made])
    y = np.concatenate([np.round(m[0][:, 1] * 16384) for m in made])
    data = struct.pack("<4sIIII", b"MPL3", len(LETTERS), CELLS, column, tall) + b"".join(head)
    data += packed(x) + packed(y) + packed(np.concatenate([m[1].ravel() for m in made]))
    data += packed(grid[..., 0] * 2 ** 18, True) + packed(grid[..., 1] * 2 ** 16, True)
    data = gzip.compress(data, 9, mtime=0)
    open(target, "wb").write(data)
    print(f"{target}: {len(data)} bytes")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
