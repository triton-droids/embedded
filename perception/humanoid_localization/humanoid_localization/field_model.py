"""Soccer field geometry from a dimension file: lines, typed landmarks, likelihood field. No ROS.

Field frame: origin at the centre mark, +x towards the opponent goal, +y left, z up.
Landmark classes follow td-perception: 1 goalpost, 3 L-, 4 T-, 5 X-intersection,
6 penalty mark.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import math
from pathlib import Path

import numpy as np

GOALPOST, L_CROSS, T_CROSS, X_CROSS, PENALTY_MARK = 1, 3, 4, 5, 6
LANDMARK_CLASSES = (GOALPOST, L_CROSS, T_CROSS, X_CROSS, PENALTY_MARK)


@dataclass(frozen=True)
class FieldDimensions:
    name: str = 'kidsize'
    length: float = 9.0
    width: float = 6.0
    goal_width: float = 2.6
    goal_post_diameter: float = 0.10
    goal_area_length: float = 1.0
    goal_area_width: float = 3.0
    penalty_area_length: float = 2.0
    penalty_area_width: float = 5.0
    penalty_mark_distance: float = 1.5
    centre_circle_radius: float = 0.75
    line_width: float = 0.05
    border_strip_width: float = 1.0

    @classmethod
    def from_dict(cls, values: dict) -> 'FieldDimensions':
        known = {f.name for f in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f'Unknown field dimensions: {sorted(unknown)}')
        return cls(**values)


def load_dimensions(path) -> FieldDimensions:
    import yaml
    return FieldDimensions.from_dict(yaml.safe_load(Path(path).read_text()))


def config_path(name: str) -> Path:
    """Installed (or source tree) path of config/field_<name>.yaml; a path is returned as is."""
    if name.endswith('.yaml'):
        return Path(name)
    candidates = [Path(__file__).resolve().parent.parent / 'config' / f'field_{name}.yaml']
    try:
        from ament_index_python.packages import get_package_share_directory
        candidates.insert(0, Path(get_package_share_directory('humanoid_localization')) / 'config' / f'field_{name}.yaml')
    except Exception:  # noqa: BLE001 - no ament index outside a ROS environment.
        pass
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f'No field config {name!r} in {[str(c) for c in candidates]}')


class FieldModel:
    """Lines (segments + centre circle), landmarks by class, precomputed line distance grid."""

    def __init__(self, dims: FieldDimensions, grid_resolution: float = 0.05):
        self.dims = dims
        d = dims
        hl, hw = d.length / 2, d.width / 2
        self.half_length, self.half_width = hl, hw
        segs = [((-hl, -hw), (hl, -hw)), ((-hl, hw), (hl, hw)),     # touch lines
                ((-hl, -hw), (-hl, hw)), ((hl, -hw), (hl, hw)),     # goal lines
                ((0.0, -hw), (0.0, hw))]                            # halfway line
        marks = {c: [] for c in LANDMARK_CLASSES}
        for sx in (-1.0, 1.0):
            gx = sx * hl
            for sy in (-1.0, 1.0):
                marks[L_CROSS].append((gx, sy * hw))                 # corners
            for depth, width in ((d.goal_area_length, d.goal_area_width),
                                 (d.penalty_area_length, d.penalty_area_width)):
                ix, w2 = gx - sx * depth, width / 2
                segs += [((gx, -w2), (ix, -w2)), ((gx, w2), (ix, w2)), ((ix, -w2), (ix, w2))]
                for sy in (-1.0, 1.0):
                    marks[T_CROSS].append((gx, sy * w2))
                    marks[L_CROSS].append((ix, sy * w2))
            marks[PENALTY_MARK].append((gx - sx * d.penalty_mark_distance, 0.0))
            post_y = d.goal_width / 2 + d.goal_post_diameter / 2
            for sy in (-1.0, 1.0):
                marks[GOALPOST].append((gx, sy * post_y))
        marks[T_CROSS] += [(0.0, -hw), (0.0, hw)]
        marks[X_CROSS] += [(0.0, -d.centre_circle_radius), (0.0, d.centre_circle_radius)]
        self.segments = np.asarray(segs, dtype=float)          # (S, 2, 2)
        self.landmarks = {c: np.asarray(v, dtype=float).reshape(-1, 2) for c, v in marks.items()}
        self._build_grid(grid_resolution)

    # -- line distance -------------------------------------------------------
    def line_distance(self, points: np.ndarray) -> np.ndarray:
        """Exact distance from each (..., 2) point to the nearest field line (centre lines)."""
        p = np.asarray(points, dtype=float)
        flat = p.reshape(-1, 2)
        a, b = self.segments[:, 0], self.segments[:, 1]
        ab = b - a
        t = np.clip(((flat[:, None, :] - a) * ab).sum(-1) / (ab * ab).sum(-1), 0.0, 1.0)
        nearest = a + t[..., None] * ab
        seg = np.linalg.norm(flat[:, None, :] - nearest, axis=-1).min(axis=1)
        circle = np.abs(np.linalg.norm(flat, axis=1) - self.dims.centre_circle_radius)
        return np.minimum(seg, circle).reshape(p.shape[:-1])

    def _build_grid(self, res: float):
        margin = self.dims.border_strip_width + 0.5
        self.grid_origin = np.array([-self.half_length - margin, -self.half_width - margin])
        self.grid_res = res
        nx = int(math.ceil((self.half_length + margin) * 2 / res)) + 1
        ny = int(math.ceil((self.half_width + margin) * 2 / res)) + 1
        xs = self.grid_origin[0] + res * np.arange(nx)
        ys = self.grid_origin[1] + res * np.arange(ny)
        gx, gy = np.meshgrid(xs, ys, indexing='ij')
        pts = np.stack([gx, gy], axis=-1).reshape(-1, 2)
        dist = np.concatenate([self.line_distance(chunk) for chunk in np.array_split(pts, max(1, len(pts) // 4096))])
        self.grid = dist.reshape(nx, ny).astype(np.float32)

    def line_distance_lookup(self, points: np.ndarray) -> np.ndarray:
        """Nearest-cell lookup in the precomputed distance grid (outside the grid: clamped)."""
        idx = np.rint((np.asarray(points) - self.grid_origin) / self.grid_res).astype(np.int64)
        ix = np.clip(idx[..., 0], 0, self.grid.shape[0] - 1)
        iy = np.clip(idx[..., 1], 0, self.grid.shape[1] - 1)
        return self.grid[ix, iy]

    def all_landmarks(self):
        """(class, x, y) for every landmark."""
        return [(c, float(x), float(y)) for c, pts in self.landmarks.items() for x, y in pts]

    def inside(self, xy, margin: float = 0.0) -> np.ndarray:
        xy = np.asarray(xy)
        return ((np.abs(xy[..., 0]) <= self.half_length + margin)
                & (np.abs(xy[..., 1]) <= self.half_width + margin))


def load_field(name_or_path: str = 'kidsize', grid_resolution: float = 0.05) -> FieldModel:
    return FieldModel(load_dimensions(config_path(name_or_path)), grid_resolution)
