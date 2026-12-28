"""Trace and paint CVAE centerlines in glyph-local (x, y) coordinates."""

from __future__ import annotations

from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

Point = tuple[int, int]


def _trace(mask: np.ndarray, prune_spurs: bool = False) -> list[np.ndarray]:
    """Visit each edge once, splitting at junctions and retaining closed loops."""
    points = {(int(x), int(y)) for y, x in np.argwhere(mask)}
    graph: dict[Point, set[Point]] = {p: set() for p in sorted(points)}
    for x, y in graph:
        for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
            q = x + dx, y + dy
            # Avoid diagonal shortcuts around a right angle.
            if q in points and not (dx and dy and (
                (x + dx, y) in points or (x, y + dy) in points
            )):
                graph[x, y].add(q)
                graph[q].add((x, y))

    # Sharp unbranched turns (e.g. W) can produce a short extra limb.
    # Remove it before tracing so the two real branches form one curve.
    if prune_spurs:
        for start in list(graph):
            if start not in graph or len(graph[start]) != 1:
                continue
            limb = [start]
            p = next(iter(graph[start]))
            while len(graph[p]) == 2 and len(limb) < 5:
                q, = graph[p] - {limb[-1]}
                limb.append(p)
                p = q
            if len(graph[p]) == 3 and len(limb) <= 4:
                graph[p].remove(limb[-1])
                for point in limb:
                    del graph[point]

    stops = {p for p, edges in graph.items() if len(edges) != 2}
    paths = [np.array([p], dtype=float) for p in graph if not graph[p]]
    for start in sorted(graph, key=lambda p: p not in stops):
        while graph[start]:
            path = [start]
            p = start
            while graph[p]:
                q = min(graph[p])
                graph[p].remove(q)
                graph[q].remove(p)
                path.append(q)
                p = q
                if p in stops:
                    break
            paths.append(np.array(path, dtype=float))
    return paths


def _repair(paths: list[np.ndarray], density: np.ndarray, radius: float) -> None:
    """Join facing ends only where faint decoder ink supports the connection."""
    while True:
        ends = Counter(tuple(p[k]) for p in paths for k in (0, -1))
        tips = []
        for i, path in enumerate(paths):
            if len(path) < 5:
                continue
            for oriented in (path, path[::-1]):
                if ends[tuple(oriented[-1])] == 1:
                    v = oriented[-1] - oriented[-5]
                    tips.append((i, oriented, v / np.linalg.norm(v)))
        best = None
        limit = 2 * radius + 4
        for i, a, u in tips:
            for j, b, v in tips:
                if j <= i:
                    continue
                gap = b[-1] - a[-1]
                length = np.linalg.norm(gap)
                if length >= limit or min(u @ gap, -v @ gap) < 0.8 * length:
                    continue
                bridge = np.linspace(a[-1], b[-1], int(np.ceil(length)) + 1)
                x, y = bridge.round().astype(int).T
                if density[y, x].min() >= 0.08:
                    best = i, j, np.vstack((a, bridge[1:-1], b[::-1]))
                    limit = length
        if best is None:
            return
        i, j, paths_i = best
        paths[i] = paths_i
        paths.pop(j)


def _curve(path: np.ndarray) -> np.ndarray:
    """Sample a uniform cubic B-spline with periodic loops or clamped ends."""
    if len(path) == 2:
        return np.linspace(*path, 7)
    if len(path) == 1:
        return path.copy()
    closed = np.array_equal(path[0], path[-1])
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    n = max(6 if closed else 2, round(distance[-1] / 3.6))
    knots = np.linspace(0, distance[-1], n + 1)
    ctrl = np.column_stack([np.interp(knots, distance, axis) for axis in path.T])
    if closed:
        ctrl = np.vstack((ctrl[-2], ctrl, ctrl[1]))
    else:
        ctrl = np.vstack((2 * ctrl[0] - ctrl[1], ctrl, 2 * ctrl[-1] - ctrl[-2]))
    t = np.linspace(0, 1, 17)[:, None]
    basis = np.hstack(((1-t)**3, 3*t**3 - 6*t**2 + 4,
                       -3*t**3 + 3*t**2 + 3*t + 1, t**3)) / 6
    segments = np.stack([ctrl[k:k+n] for k in range(4)], axis=1)
    return (basis @ segments).reshape(-1, 2)


def paint_ink(
    mask: np.ndarray, density: np.ndarray, radius: float, *,
    prune_spurs: bool = False, target_height: int | None = None,
) -> np.ndarray:
    """Sweep a round nib at 4x resolution, easing pressure near free tips."""
    paths = _trace(mask, prune_spurs)
    _repair(paths, density, radius)
    ends = Counter(tuple(p[k]) for p in paths for k in (0, -1))
    h, w = mask.shape
    curves = [_curve(path) for path in paths]
    if target_height is not None and curves:
        # Thinning and curve fitting shorten different letters by different
        # amounts. Fit the finished centerlines, leaving room for the nib.
        low = min(curve[:, 1].min() for curve in curves)
        high = max(curve[:, 1].max() for curve in curves)
        if high > low:
            span = max(1.0, target_height - 2 * radius)
            h = max(h, target_height + 8)
            for curve in curves:
                curve[:, 1] = (curve[:, 1] - low) * (span / (high - low)) + (h - 1 - span) / 2

    scale = 4
    canvas = Image.new("L", (w * scale, h * scale))
    draw = ImageDraw.Draw(canvas)
    for path, curve in zip(paths, curves):
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
        pressure = np.ones_like(arc)
        for k, d in ((0, arc), (-1, arc[-1] - arc)):
            if ends[tuple(path[k])] == 1:
                pressure -= 0.14 * np.exp(-d / 3)
        centers = (curve + 0.5) * scale - 0.5
        r = np.maximum(0.5, radius * pressure * scale - 0.5)[:, None]
        boxes = np.hstack((centers - r, centers + r)).round().astype(int)
        for box in boxes.tolist():
            draw.ellipse(box, fill=255)
    return np.asarray(canvas.resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32) / 255
