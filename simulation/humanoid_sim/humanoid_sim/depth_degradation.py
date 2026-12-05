"""Deterministic passive-stereo depth degradation for simulated D435 data."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DepthDegradationSettings:
    model: str = 'ideal'
    baseline_m: float = 0.050
    disparity_noise_px: float = 0.08
    low_texture_disparity_noise_px: float = 0.25
    texture_threshold: float = 12.0
    hole_prob: float = 0.65
    edge_grad_m: float = 0.10
    edge_fly_prob: float = 0.50
    min_z_m: float = 0.28
    max_z_m: float = 6.0
    speckle_drop_prob: float = 0.02
    seed: int = 0


class DepthDegrader:
    """Apply an ideal or passive D435-like degradation to a depth image."""

    def __init__(self, settings: DepthDegradationSettings, fx_px: float) -> None:
        if settings.model not in ('ideal', 'd435_passive'):
            raise ValueError("depth model must be 'ideal' or 'd435_passive'")
        if fx_px <= 0.0 or settings.baseline_m <= 0.0:
            raise ValueError('fx_px and baseline_m must be positive')
        self.s = settings
        self.fx_px = float(fx_px)

    @staticmethod
    def _texture_strength(rgb: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        image = np.asarray(rgb)
        if image.shape[:2] != shape:
            raise ValueError('rgb and depth dimensions must match')
        if image.ndim == 3:
            if image.shape[2] < 3:
                raise ValueError('rgb must have at least three channels')
            grey = cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2GRAY)
        elif image.ndim == 2:
            grey = image
        else:
            raise ValueError('rgb must be a grayscale or RGB image')
        grey = np.asarray(grey, dtype=np.float32)
        gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(gx, gy)
        return cv2.boxFilter(magnitude, cv2.CV_32F, (7, 7), normalize=True,
                             borderType=cv2.BORDER_REFLECT)

    def apply(self, depth_m: np.ndarray, rgb: np.ndarray | None = None,
              frame_idx: int = 0) -> np.ndarray:
        if self.s.model == 'ideal':
            return depth_m
        source = np.asarray(depth_m)
        if source.ndim != 2:
            raise ValueError('depth_m must be a two-dimensional image')
        depth = source.astype(np.float32, copy=True)
        rng = np.random.default_rng(self.s.seed + int(frame_idx))
        valid = np.isfinite(depth) & (depth >= self.s.min_z_m) & (depth <= self.s.max_z_m)
        depth[~valid] = 0.0

        if rgb is None:
            sigma_d = np.full(depth.shape, self.s.disparity_noise_px, np.float32)
            low_texture = np.zeros(depth.shape, dtype=bool)
        else:
            texture = self._texture_strength(rgb, depth.shape)
            threshold = max(float(self.s.texture_threshold), np.finfo(np.float32).eps)
            strength = np.clip(texture / threshold, 0.0, 1.0)
            sigma_d = (self.s.low_texture_disparity_noise_px
                       + (self.s.disparity_noise_px - self.s.low_texture_disparity_noise_px)
                       * strength).astype(np.float32)
            low_texture = texture < self.s.texture_threshold

        active = depth > 0.0
        if np.any(active):
            disparity = np.zeros_like(depth)
            disparity[active] = self.fx_px * self.s.baseline_m / depth[active]
            disparity[active] += rng.normal(0.0, sigma_d[active]).astype(np.float32)
            depth[active] = self.fx_px * self.s.baseline_m / np.maximum(disparity[active], 1e-3)

        finite_depth = np.where(depth > 0.0, depth, np.nan)
        horizontal = np.zeros_like(depth, dtype=bool)
        vertical = np.zeros_like(depth, dtype=bool)
        if depth.shape[1] > 1:
            horizontal[:, 1:] = np.abs(np.diff(finite_depth, axis=1)) > self.s.edge_grad_m
        if depth.shape[0] > 1:
            vertical[1:, :] = np.abs(np.diff(finite_depth, axis=0)) > self.s.edge_grad_m
        edge = horizontal | vertical
        if np.any(edge) and self.s.edge_fly_prob > 0.0:
            band = cv2.dilate(edge.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            fly = band & (depth > 0.0) & (rng.random(depth.shape) < self.s.edge_fly_prob)
            near = cv2.erode(depth, np.ones((3, 3), np.uint8))
            far = cv2.dilate(depth, np.ones((3, 3), np.uint8))
            blend = rng.random(depth.shape).astype(np.float32)
            mixed = near * blend + far * (1.0 - blend)
            depth[fly] = mixed[fly]

        if self.s.hole_prob > 0.0:
            depth[low_texture & (rng.random(depth.shape) < self.s.hole_prob)] = 0.0
        if self.s.speckle_drop_prob > 0.0:
            depth[rng.random(depth.shape) < self.s.speckle_drop_prob] = 0.0
        blind_cols = min(depth.shape[1] // 8, int(round(
            self.fx_px * self.s.baseline_m / max(1.0, self.s.min_z_m) * 0.15)))
        if blind_cols > 0:
            depth[:, :blind_cols] = 0.0
        depth[(depth < self.s.min_z_m) | (depth > self.s.max_z_m) | ~np.isfinite(depth)] = 0.0
        return depth.astype(np.float32, copy=False)
