from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import pygame

WIDTH, HEIGHT = 1080, 1920
VIDEO_SCALE = 4 / 3
FPS = 30
VIDEO_FOLDER = "video"
INTRO_SECONDS = 4.0
LOOP_SECONDS = 11.0
BACKGROUND = (5, 5, 5)
SEED = 7
PAPER_TIMES = (0.00, 0.42)
TULIP_TIMES = (0.14, 0.88)
SPRAY_TIMES = (0.26, 0.92)
RIBBON_TIMES = (0.62, 0.97)
BLOOM_TIMES = (0.52, 1.00)
ENTRY_DISTANCE = 8.5
ENTRY_FLIGHT = 0.52
ENTRY_DIP = 0.09
TULIPS = (
    (0.05, -1.05),
    (-1.00, -0.85),
    (0.98, -0.72),
    (-1.60, -0.15),
    (1.55, -0.15),
    (-0.52, -0.20),
    (0.55, -0.15),
    (-1.12, 0.62),
    (1.08, 0.66),
    (0.08, 0.62),
    (-0.45, 1.25),
    (0.62, 1.30),
)
TULIP_HEIGHT = 1.24
TULIP_WIDTH = 1.16
DEW_PER_PETAL = 3
LEAF_COUNT = 20
SPRAY_COUNT = 40
BLOSSOMS_PER_SPRAY = 11
TURN_ANGLE = 23.0
SWAY = 0.05
BREATH = 0.22
CAMERA_TILT = 20.0
CAMERA_DISTANCE = 17.0
VIEW_WIDTH = 5.7
CENTER_HEIGHT = -0.55
SUN_SHADOW = 0.30
SUN_DRIFT = 0.9
DUST_COUNT = 70
DUST_SIZE = 24
RAY_LIGHT = 0.30
GROW_GLOW = 0.95
PETAL_COUNT = 190
FALLING_PETALS = 30
PETAL_SIZE = (0.17, 0.30)
VORTEX_TURNS = 1.6
VORTEX_ARMS = 3
VORTEX_FLIGHT = 0.52
CHAR_SIZE = 9
LINE_HEIGHT = 0.95
BOLD = True
CELL_FILL = 0.56
BRIGHTNESS = 1.55
OUTLINE = 0.52
OCCLUSION = 0.62
TRANSLUCENCY = 0.42
PETAL_PINK, PETAL_DEEP, PETAL_PALE = (246, 112, 146), (206, 30, 86), (255, 230, 226)
PETAL_BASE = (244, 226, 170)
STEM_COLOR = (112, 150, 70)
LEAF_LIGHT, LEAF_DARK = (116, 160, 66), (22, 56, 26)
TWIG_COLOR = (116, 136, 60)
BLOSSOM_COLORS = ((255, 246, 224), (255, 246, 224), (236, 150, 168), (188, 196, 134))
PAPER_LIGHT, PAPER_DARK = (250, 228, 196), (150, 108, 76)
RIBBON_LIGHT, RIBBON_DARK = (255, 176, 180), (176, 78, 92)
SUN_COLOR, SHADE_COLOR = (255, 232, 198), (228, 184, 170)
DUST_COLOR = (255, 206, 130)
RAY_COLOR, GLOW_COLOR = (255, 176, 104), (255, 214, 140)
ANTHER_COLOR, PISTIL_COLOR = (92, 62, 40), (222, 218, 132)
USERNAME = "diamondart.dev"
HUD_SIZE = 25
HUD_MARGIN = 56
HUD_COLOR = (190, 190, 190)
HUD_DIM = (130, 130, 130)
FONT_NAMES = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"
EMPTY_M, TULIP_M, STEM_M, LEAF_M, BLOSSOM_M, PAPER_M, RIBBON_M, PETAL_M = range(8)
TOKENS = (
    (" ", " ", " "),
    ("(;)", "tulip()", "tulip{}bloom()"),
    ("|;", "stem|", "stem()"),
    (";,", "leaf;", "leaf()"),
    (r"\*", r"\*o", r"@\*"),
    (":;", "wrap=", "paper[]="),
    ("=-", "bow()", "ribbon[]"),
    ("~", "petal", "petal"),
)
TAU = math.tau
VISIBILITY_VIEWS = 20
INTRO_VIEWS = 30
KNOT = np.array([0.0, -2.30, 0.0])
KEY_LIGHT = np.array([-0.62, 0.55, 0.56]) / np.linalg.norm([-0.62, 0.55, 0.56])


def rgb(color) -> np.ndarray:
    return np.array(color, dtype=np.float32)


def normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def smoothstep(lo, hi, x):
    x = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


def flower_frame(axis: np.ndarray, spin: float) -> np.ndarray:
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[1]) > 0.9 else np.array([0.0, 1.0, 0.0])
    side = normalize(np.cross(ref, axis))
    other = np.cross(side, axis)
    c, s = math.cos(spin), math.sin(spin)
    return np.stack([c * side + s * other, axis, c * other - s * side])


def bezier(points, n: int) -> np.ndarray:
    p = np.asarray(points, float)
    t = np.linspace(0, 1, n)[:, None]
    return (
        (1 - t) ** 3 * p[0]
        + 3 * t * (1 - t) ** 2 * p[1]
        + 3 * t**2 * (1 - t) * p[2]
        + t**3 * p[3]
    )


def resample(path: np.ndarray, n: int) -> np.ndarray:
    old = np.linspace(0, 1, len(path))
    return np.stack([np.interp(np.linspace(0, 1, n), old, path[:, k]) for k in range(3)], axis=1)


def path_length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def sheet_normals(grid: np.ndarray) -> np.ndarray:
    return normalize(np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1)))


def tube(path: np.ndarray, radius, spacing: float):
    n = max(3, int(path_length(path) / spacing))
    center = resample(path, n)
    profile = np.atleast_1d(radius)
    r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(profile)), profile)
    m = max(6, int(TAU * r.max() / spacing))
    tangent = normalize(np.gradient(center, axis=0))
    side = normalize(np.cross(tangent, [0.31, 0.22, 0.92]))
    up = np.cross(side, tangent)
    a = np.linspace(0, TAU, m, endpoint=False)[None, :, None]
    nrm = side[:, None] * np.cos(a) + up[:, None] * np.sin(a)
    return center[:, None] + nrm * r[:, None, None], nrm


def surface_grid(x, y, z) -> np.ndarray:
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def box_blur(field: np.ndarray, radius: int, axis: int) -> np.ndarray:
    widths = [(radius + 1, radius) if k == axis else (0, 0) for k in range(2)]
    total = np.cumsum(np.pad(field, widths, mode="edge"), axis=axis, dtype=np.float64)
    size, span = field.shape[axis], 2 * radius + 1
    return (np.take(total, np.arange(span, span + size), axis) - np.take(total, np.arange(size), axis)) / span


def dome_height(x: float, z: float) -> float:
    return 1.55 - 0.24 * x * x - 0.62 * z


class Bouquet:
    def __init__(self, spacing: float):
        self.spacing = spacing
        self.rng = np.random.default_rng(SEED)
        self.grain = np.random.default_rng(SEED + 2)
        self.parts: list[tuple[np.ndarray, ...]] = []
        self.kinds: list[int] = []
        self.delays: list[float] = []
        self.headings: list[np.ndarray] = []
        self._paper()
        self._ribbon()
        for k, (x, z) in enumerate(TULIPS):
            self._tulip(k, np.array([x, dome_height(x, z), z]))
        for k in range(LEAF_COUNT):
            self._leaf(k)
        for k in range(SPRAY_COUNT):
            self._spray(k)
        fields = (np.concatenate(f) for f in zip(*self.parts))
        (
            self.offset,
            self.local,
            self.opening,
            self.nrm,
            self.nrm_open,
            self.color,
            self.material,
            self.item,
            self.arrive,
        ) = fields
        self.kind, self.delay = np.array(self.kinds), np.array(self.delays)
        self.heading = np.array(self.headings)
        self.phase = self.rng.uniform(0, TAU, len(self.kind))
        self.bend = np.where(
            np.isin(self.material, (TULIP_M, STEM_M, LEAF_M, BLOSSOM_M)),
            np.clip(self.offset[:, 1] / 4.0, 0, 1.3) ** 2,
            0.0,
        ).astype(np.float32)

    def _item(self, kind: int, delay: float = 0.0, end=(0.0, 1.0, 0.0)) -> None:
        self.headings.append(normalize(np.array(end, float)))
        self.kinds.append(kind)
        self.delays.append(delay)

    def _add(self, offset, local, nrm, color, material, opened=None, nrm_open=None, arrive=0.0, keep=None):
        nrm = np.asarray(nrm, np.float32).reshape(-1, 3)
        n = len(nrm)
        full = [
            np.broadcast_to((np.zeros(3) + a).reshape(-1, 3).astype(np.float32), (n, 3))
            for a in (offset, local, color)
        ]
        opening = (
            full[1] * 0
            if opened is None
            else np.asarray(opened, np.float32).reshape(-1, 3) - full[1]
        )
        nrm_open = nrm if nrm_open is None else np.asarray(nrm_open, np.float32).reshape(-1, 3)
        arrive = np.broadcast_to(np.asarray(arrive, np.float32).ravel(), n)
        part = (
            full[0],
            full[1],
            opening,
            nrm,
            nrm_open,
            full[2],
            np.full(n, material, np.int8),
            np.full(n, len(self.kinds) - 1),
            arrive,
        )
        self.parts.append(part if keep is None else tuple(f[keep.ravel()] for f in part))

    def _paper(self) -> None:
        self._item(PAPER_M)
        for layer, (corners, turn) in enumerate(((5, 0.5), (7, 0.1))):
            a = np.linspace(-math.pi, math.pi, int(TAU * 2.6 / self.spacing), endpoint=False)[None]
            s = np.linspace(0, 1, int(5.8 / self.spacing))[:, None]
            side = np.abs(a) / math.pi
            wedge = np.abs(((a / TAU * corners + turn) % 1.0) * 2 - 1)
            limit = 0.35 + 0.50 * smoothstep(0.0, 0.55, side) + 0.10 * smoothstep(0.5, 1.0, side)
            q = s * (limit + 0.12 * wedge * smoothstep(0.05, 0.3, side) - 0.05 * layer)
            fold = np.sin(a * 9 + 1.4 * layer) + 0.5 * np.sin(a * 16 + 2.0)
            lip = smoothstep(0.80, 1.0, s) * (1.0 - smoothstep(0.35, 0.75, side))
            r = 0.30 + 2.35 * q**0.80 + 0.10 * layer * smoothstep(0.1, 0.5, q) + 0.14 * lip
            r = r + 0.055 * fold * smoothstep(0.0, 0.2, q) * (1 - 0.6 * q)
            y = 5.0 * q - 0.16 * lip**2
            grid = surface_grid(r * np.sin(a), y, r * np.cos(a))
            tone = 0.66 + 0.16 * fold * (1 - 0.6 * q) + 0.10 * s - 0.35 * np.exp(-((q / 0.07) ** 2))
            color = mix(rgb(PAPER_DARK), rgb(PAPER_LIGHT), np.clip(tone, 0, 1))
            color = mix(color, rgb((255, 244, 216)), 0.8 * smoothstep(0.975, 0.99, s))
            hidden = (layer == 1) & (side > 0.62) & (s < 0.80) & np.ones(y.shape, bool)
            self._add(grid, 0, sheet_normals(grid), color, PAPER_M, arrive=0.15 + 0.85 * q, keep=~hidden)
        a = np.linspace(0, TAU, int(TAU * 1.4 / self.spacing), endpoint=False)[None]
        s = np.linspace(0, 1, int(2.5 / self.spacing))[:, None]
        fold = np.sin(a * 7) + 0.5 * np.sin(a * 12 + 1.0)
        r = (0.30 + 0.72 * np.sin(math.pi / 2 * s**0.8)) * (1 + 0.10 * fold * (1 - 0.4 * s))
        grid = surface_grid(r * np.sin(a), -1.75 * s + 0.05 * fold * s, r * np.cos(a))
        color = mix(rgb(PAPER_DARK), rgb(PAPER_LIGHT), np.clip(0.55 + 0.26 * fold + 0.15 * s, 0, 1))
        self._add(
            grid,
            0,
            sheet_normals(grid),
            color,
            PAPER_M,
            arrive=0.45 * s * np.ones_like(a),
            keep=(np.cos(a) > -0.55) & (s >= 0),
        )

    def _ribbon(self) -> None:
        self._item(RIBBON_M)
        a = np.linspace(0, TAU, int(TAU * 0.5 / self.spacing), endpoint=False)[None]
        h = np.linspace(-1, 1, max(6, int(0.30 / self.spacing)))[:, None]
        band = surface_grid(0.40 * np.sin(a), 0.13 * h * np.ones_like(a), 0.40 * np.cos(a))
        tone = 0.6 + 0.3 * np.cos(h * 7) * np.ones_like(a)
        self._add(
            0,
            band,
            sheet_normals(band),
            mix(rgb(RIBBON_DARK), rgb(RIBBON_LIGHT), tone),
            RIBBON_M,
            arrive=0.30 * np.abs(((a - math.pi) % TAU) / math.pi - 1.0) * np.ones_like(h),
        )
        front = np.array([0.0, 0.02, 0.46])
        for sign in (-1, 1):
            loop = bezier(
                [(0, 0, 0), (sign * 1.25, 0.95, 0.20), (sign * 1.75, -0.70, 0.34), (0, 0, 0.10)],
                80,
            )
            tail = bezier(
                [(0, 0, 0.05), (sign * 0.35, -0.50, 0.42), (sign * 0.50, -1.15, 0.75), (sign * 1.05, -2.05, 0.80)],
                60,
            )
            # بقية الدالة _ribbon وبقية الكلاس لم تظهر في مخرجات التصفح