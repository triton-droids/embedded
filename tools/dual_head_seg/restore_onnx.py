#!/usr/bin/env python3
"""Restore a trainable Ultralytics YOLO11n ``DetectionModel`` from ``td-perception-vio.onnx``.

Vendored from ``triton-droids/td_perception/scripts/finetune_small_ball.py`` (``restore()``).

Why the model is built this way: ``td-perception-vio.onnx`` was fine-tuned from a COCO
YOLO11n and **kept COCO's 80-channel intermediate ``cv3`` width**; only the final 1x1
conv of every ``cv3`` branch was replaced (80 -> 7). Building ``DetectionModel(nc=7)``
would shrink the intermediate width to ``max(c3, min(nc, 100)) = 64`` and the ONNX
initializers would not fit. So we build the 80-class graph, swap ``cv3[i][-1]``, fuse
BN (the ONNX holds fused Conv weights/biases with Ultralytics' module names), load
every initializer with ``strict=True`` and finally assert FP32 parity with ONNX Runtime
on a real (or deterministic textured) image.

Usage::

    restore_onnx.py --onnx humanoid_universal/perception/humanoid_ball_chase/assets/td-perception-vio.onnx \
        [--verify-image frame.jpg] [--save-pt restored.pt]
"""
from __future__ import annotations

import argparse
import ast
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

try:
    from .dataset import preprocess_bgr
except ImportError:  # executed as a script / imported with tools/dual_head_seg on sys.path
    from dataset import preprocess_bgr

NAMES = ['ball', 'goalpost', 'robot', 'L-Intersection', 'T-Intersection', 'X-Intersection', 'penalty-mark']
ULTRALYTICS_VERSION = '8.4.192'
BOX_RTOL, BOX_ATOL = 1e-4, 1e-2
CLS_ATOL = 1e-4

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ONNX = REPO_ROOT / 'humanoid_universal' / 'perception' / 'humanoid_ball_chase' / 'assets' / 'td-perception-vio.onnx'


class ParityError(AssertionError):
    """Raised when the restored PyTorch model disagrees with ONNX Runtime."""


# --------------------------------------------------------------------------------------
# ONNX helpers (no torch)
# --------------------------------------------------------------------------------------
def read_onnx_names(onnx_model) -> Optional[List[str]]:
    """Return class names from Ultralytics ``names`` metadata (``"{0: 'ball', ...}"``)."""
    for prop in onnx_model.metadata_props:
        if prop.key == 'names':
            names = ast.literal_eval(prop.value)
            if isinstance(names, dict):
                return [names[k] for k in sorted(names)]
            return list(names)
    return None


def synthetic_field_scene(width: int = 640, height: int = 480, seed: int = 0) -> np.ndarray:
    """Deterministic textured BGR soccer scene (turf texture, lines, ball, robot, wall).

    Used as the parity fallback when no real frame is supplied - it exercises every
    activation range far better than zeros or white noise.
    """
    import cv2

    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), dtype=np.float32)
    horizon = int(height * 0.35)
    # wall / background gradient with some structure
    grad = np.linspace(170, 110, horizon, dtype=np.float32)[:, None, None]
    img[:horizon] = grad * np.array([1.0, 0.95, 0.9], dtype=np.float32)
    for x in range(0, width, 90):
        img[:horizon, x:x + 6] *= 0.7
    # turf: green with mowing stripes + fine texture
    yy, xx = np.mgrid[horizon:height, 0:width].astype(np.float32)
    stripes = 12.0 * np.sign(np.sin(xx / 45.0 + yy / 200.0))
    turf = np.stack([40 + 0 * xx, 120 + stripes, 45 + 0 * xx], axis=-1)
    img[horizon:] = turf + rng.normal(0.0, 10.0, turf.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    white = (235, 235, 235)
    cv2.line(img, (0, horizon + 40), (width - 1, horizon + 25), white, 4, cv2.LINE_AA)
    cv2.line(img, (width // 2, horizon + 30), (width // 2 - 40, height - 1), white, 5, cv2.LINE_AA)
    cv2.ellipse(img, (width // 2 - 20, int(height * 0.7)), (150, 50), 0, 0, 360, white, 4, cv2.LINE_AA)
    # ball: white with dark patches
    bc = (int(width * 0.7), int(height * 0.78))
    cv2.circle(img, bc, 22, (245, 245, 245), -1, cv2.LINE_AA)
    for dx, dy in ((0, 0), (-12, -9), (11, -8), (-9, 11), (10, 11)):
        cv2.circle(img, (bc[0] + dx, bc[1] + dy), 5, (30, 30, 30), -1, cv2.LINE_AA)
    # robot-ish dark body with legs
    cv2.rectangle(img, (90, horizon - 60), (150, horizon + 60), (40, 40, 50), -1)
    cv2.rectangle(img, (95, horizon + 60), (112, horizon + 150), (35, 35, 35), -1)
    cv2.rectangle(img, (128, horizon + 60), (145, horizon + 150), (35, 35, 35), -1)
    return img


def load_verify_input(verify_image: Union[None, str, Path, np.ndarray]) -> np.ndarray:
    """Return float32 [1, 3, 640, 640] preprocessed exactly like the deployment path."""
    if verify_image is None:
        bgr = synthetic_field_scene()
    elif isinstance(verify_image, np.ndarray):
        bgr = verify_image
    else:
        import cv2

        bgr = cv2.imread(str(verify_image), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f'cannot read verify image {verify_image}')
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError(f'verify image must be HxWx3 uint8 BGR, got {bgr.dtype} {bgr.shape}')
    return preprocess_bgr(bgr)


def ort_run(onnx_path: Union[str, Path], x: np.ndarray, output_index: int = 0) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    inp = sess.get_inputs()[0]
    return sess.run(None, {inp.name: x})[output_index]


def assert_det_parity(reference: np.ndarray, candidate: np.ndarray, label: str = 'output0') -> Dict[str, float]:
    """Spec tolerances: box ``[:, :4]`` rtol=1e-4/atol=1e-2, cls ``[:, 4:]`` atol=1e-4."""
    if reference.shape != candidate.shape:
        raise ParityError(f'{label}: shape {candidate.shape} != reference {reference.shape}')
    stats = {
        'box_max_abs': float(np.max(np.abs(reference[:, :4] - candidate[:, :4]))),
        'cls_max_abs': float(np.max(np.abs(reference[:, 4:] - candidate[:, 4:]))),
    }
    try:
        np.testing.assert_allclose(candidate[:, :4], reference[:, :4], rtol=BOX_RTOL, atol=BOX_ATOL)
        np.testing.assert_allclose(candidate[:, 4:], reference[:, 4:], rtol=0.0, atol=CLS_ATOL)
    except AssertionError as exc:
        raise ParityError(f'{label} parity failed ({stats}): {exc}') from exc
    return stats


# --------------------------------------------------------------------------------------
# Restoration (torch + ultralytics)
# --------------------------------------------------------------------------------------
def restore_yolo11n_from_onnx(onnx_path: Union[str, Path] = DEFAULT_ONNX,
                              verify_image: Union[None, str, Path, np.ndarray] = None,
                              verbose: bool = True):
    """Rebuild the fused Ultralytics ``DetectionModel`` and verify ORT FP32 parity.

    Returns the model in ``eval()`` mode on CPU (``float32``), Detect ``export=False``.
    Raises :class:`ParityError` if the restored model disagrees with ``onnx_path``.
    """
    import onnx
    import torch
    import ultralytics
    from onnx import numpy_helper
    from ultralytics.nn.tasks import DetectionModel

    if ultralytics.__version__ != ULTRALYTICS_VERSION:
        warnings.warn(f'ultralytics {ultralytics.__version__} != pinned {ULTRALYTICS_VERSION}; '
                      'relying on the mandatory parity check below', stacklevel=2)

    onnx_path = Path(onnx_path)
    onnx_model = onnx.load(str(onnx_path))
    names = read_onnx_names(onnx_model)
    if names is not None and names != NAMES:
        raise ValueError(f'{onnx_path}: names metadata {names} != expected {NAMES}')
    if names is None:
        warnings.warn(f'{onnx_path} has no names metadata; assuming {NAMES}', stacklevel=2)

    # COCO-width graph (nc=80 -> intermediate cv3 width 80), then swap the final 1x1 only.
    model = DetectionModel('yolo11n.yaml', verbose=False)
    head = model.model[-1]
    for branch in head.cv3:
        branch[-1] = torch.nn.Conv2d(branch[-1].in_channels, len(NAMES), 1)
    model.yaml['nc'] = head.nc = len(NAMES)
    head.no = head.nc + 4 * head.reg_max
    model.names = dict(enumerate(NAMES))
    model.fuse(verbose=False)

    state_keys = set(model.state_dict().keys())
    weights = {}
    for init in onnx_model.graph.initializer:
        if init.name in state_keys:
            weights[init.name] = torch.from_numpy(numpy_helper.to_array(init).copy())
    missing = sorted(state_keys - set(weights))
    if missing:
        raise KeyError(f'{len(missing)} state_dict tensors missing from ONNX initializers, e.g. {missing[:5]}')
    model.load_state_dict(weights, strict=True)
    model.float().eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Mandatory parity check against ONNX Runtime FP32.
    x = load_verify_input(verify_image)
    reference = ort_run(onnx_path, x, 0)
    with torch.no_grad():
        out = model(torch.from_numpy(x))
    if isinstance(out, (tuple, list)):
        out = out[0]
    stats = assert_det_parity(reference, out.numpy(), label=f'restore({onnx_path.name})')
    if verbose:
        print(f'[restore_onnx] {onnx_path.name}: loaded {len(weights)} tensors, parity OK {stats}')
    return model


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Restore YOLO11n from td-perception-vio.onnx + parity check.')
    ap.add_argument('--onnx', default=str(DEFAULT_ONNX))
    ap.add_argument('--verify-image', default=None, help='real BGR frame for the parity check')
    ap.add_argument('--save-pt', default=None, help='optionally torch.save the fused model')
    args = ap.parse_args(argv)
    model = restore_yolo11n_from_onnx(args.onnx, args.verify_image)
    if args.save_pt:
        import torch

        torch.save({'model': model, 'names': NAMES, 'source_onnx': str(args.onnx)}, args.save_pt)
        print(f'saved {args.save_pt}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
