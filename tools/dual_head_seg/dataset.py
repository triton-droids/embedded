"""Canonical field/line segmentation dataset + deployment-exact letterbox.

Dataset layout (one split per root)::

    <root>/images/<stem>.{jpg,jpeg,png}   BGR/RGB photo (read with cv2 -> BGR)
    <root>/masks/<stem>.png               uint8 single channel: 0=bg, 1=field, 2=line, 255=ignore

The letterbox reproduces ``YoloDetector::letterbox`` (detection_postprocess.cpp)
integer arithmetic exactly::

    scale     = min(float(640) / cols, float(640) / rows)        # float32
    resized_w = int(float(cols) * scale)                          # float32 multiply, truncate
    pad_left  = (640 - resized_w) // 2 ; pad_right = rest         # odd pad -> extra px right/bottom

Image pad value is 114 (BGR), mask pad value is 255 (= ``ignore_index``) so the
letterbox border never contributes to the loss.

Everything except :class:`DualHeadSegDataset` is pure numpy/cv2 and importable
without ``torch``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:  # torch is optional: the numpy/cv2 transforms must import without it.
    import torch
    from torch.utils.data import Dataset as _TorchDataset

    HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised on torch-less hosts
    torch = None
    _TorchDataset = object
    HAS_TORCH = False

IGNORE_INDEX = 255
IMAGE_PAD_VALUE = 114
VALID_MASK_VALUES = (0, 1, 2, IGNORE_INDEX)
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp')


# --------------------------------------------------------------------------------------
# Letterbox (deployment-exact)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LetterboxInfo:
    scale: float
    resized_w: int
    resized_h: int
    pad_left: int
    pad_right: int
    pad_top: int
    pad_bottom: int
    input_w: int
    input_h: int


def compute_letterbox(orig_w: int, orig_h: int, input_w: int = 640, input_h: int = 640) -> LetterboxInfo:
    """Return the exact ``YoloDetector::letterbox`` geometry (float32 scale, truncation)."""
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f'invalid image size {orig_w}x{orig_h}')
    f32 = np.float32
    scale = min(f32(input_w) / f32(orig_w), f32(input_h) / f32(orig_h))
    scale = f32(scale)
    resized_w = int(f32(orig_w) * scale)
    resized_h = int(f32(orig_h) * scale)
    rem_w = input_w - resized_w
    rem_h = input_h - resized_h
    pad_left = rem_w // 2
    pad_top = rem_h // 2
    return LetterboxInfo(
        scale=float(scale),
        resized_w=resized_w,
        resized_h=resized_h,
        pad_left=pad_left,
        pad_right=rem_w - pad_left,
        pad_top=pad_top,
        pad_bottom=rem_h - pad_top,
        input_w=input_w,
        input_h=input_h,
    )


def letterbox_image(image: np.ndarray, input_w: int = 640, input_h: int = 640,
                    pad_value: int = IMAGE_PAD_VALUE) -> Tuple[np.ndarray, LetterboxInfo]:
    """Letterbox a HxWx3 uint8 image (bilinear resize, constant ``pad_value`` border)."""
    h, w = image.shape[:2]
    info = compute_letterbox(w, h, input_w, input_h)
    resized = cv2.resize(image, (info.resized_w, info.resized_h), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, info.pad_top, info.pad_bottom, info.pad_left, info.pad_right,
                                cv2.BORDER_CONSTANT, value=(pad_value, pad_value, pad_value))
    return padded, info


def letterbox_mask(mask: np.ndarray, info: LetterboxInfo, pad_value: int = IGNORE_INDEX) -> np.ndarray:
    """Letterbox a HxW uint8 label mask with nearest resize and ``ignore`` padding."""
    if mask.ndim != 2:
        raise ValueError(f'mask must be single channel HxW, got shape {mask.shape}')
    resized = cv2.resize(mask, (info.resized_w, info.resized_h), interpolation=cv2.INTER_NEAREST)
    return cv2.copyMakeBorder(resized, info.pad_top, info.pad_bottom, info.pad_left, info.pad_right,
                              cv2.BORDER_CONSTANT, value=pad_value)


def bgr_to_input_tensor(letterboxed_bgr: np.ndarray) -> np.ndarray:
    """Match ``cv::dnn::blobFromImage(img, 1/255, swapRB=true)``: float32 [3, H, W] RGB."""
    rgb = letterboxed_bgr[:, :, ::-1].astype(np.float32) * np.float32(1.0 / 255.0)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def preprocess_bgr(image_bgr: np.ndarray, input_w: int = 640, input_h: int = 640) -> np.ndarray:
    """Deployment preprocessing: letterbox + RGB + /255 + NCHW -> float32 [1, 3, H, W]."""
    padded, _ = letterbox_image(image_bgr, input_w, input_h)
    return bgr_to_input_tensor(padded)[None]


def validate_mask(mask: np.ndarray) -> None:
    if mask.dtype != np.uint8 or mask.ndim != 2:
        raise ValueError(f'mask must be uint8 HxW, got {mask.dtype} {mask.shape}')
    bad = np.setdiff1d(np.unique(mask), np.asarray(VALID_MASK_VALUES, dtype=np.uint8))
    if bad.size:
        raise ValueError(f'mask contains labels outside {VALID_MASK_VALUES}: {bad.tolist()}')


# --------------------------------------------------------------------------------------
# Augmentations (operate on raw-resolution BGR image + mask unless noted)
# --------------------------------------------------------------------------------------
def jitter_exposure(image: np.ndarray, rng: np.random.Generator, gain_range=(0.6, 1.4),
                    bias_range=(-25.0, 25.0), gamma_range=(0.7, 1.4), glare_prob=0.3) -> np.ndarray:
    """Exposure / brightness / gamma jitter plus an optional additive glare blob."""
    img = image.astype(np.float32)
    img = img * rng.uniform(*gain_range) + rng.uniform(*bias_range)
    img = np.clip(img, 0.0, 255.0)
    gamma = rng.uniform(*gamma_range)
    img = 255.0 * np.power(img / 255.0, gamma)
    if rng.random() < glare_prob:
        h, w = img.shape[:2]
        cx, cy = rng.uniform(0, w), rng.uniform(0, h * 0.6)
        sigma = rng.uniform(0.08, 0.3) * max(h, w)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))
        img = img + rng.uniform(60.0, 160.0) * blob[:, :, None]
    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def random_vertical_bars(image: np.ndarray, mask: np.ndarray, rng: np.random.Generator,
                         max_bars: int = 2, width_frac=(0.03, 0.12)) -> Tuple[np.ndarray, np.ndarray]:
    """Occlude with 1..max_bars vertical bars rising from the bottom edge (robot legs).

    Occluded pixels are labelled background (0): a robot leg is not turf / line.
    """
    img = image.copy()
    msk = mask.copy()
    h, w = img.shape[:2]
    for _ in range(int(rng.integers(1, max_bars + 1))):
        bw = max(2, int(round(rng.uniform(*width_frac) * w)))
        x0 = int(rng.integers(0, max(1, w - bw)))
        top = int(rng.uniform(0.2, 0.8) * h)
        shade = rng.uniform(15.0, 90.0)
        color = np.clip(np.array([shade, shade, shade]) + rng.normal(0.0, 8.0, 3), 0, 255)
        img[top:, x0:x0 + bw] = color.astype(np.uint8)
        msk[top:, x0:x0 + bw] = 0
    return img, msk


def horizontal_flip(image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Left/right mirror. (Vertical flips are deliberately NOT offered: the horizon
    prior - field below, background above - is part of what the head must learn.)"""
    return np.ascontiguousarray(image[:, ::-1]), np.ascontiguousarray(mask[:, ::-1])


def random_rotate_scale(image: np.ndarray, mask: np.ndarray, rng: np.random.Generator,
                        max_deg: float = 10.0, scale_range=(0.9, 1.1)) -> Tuple[np.ndarray, np.ndarray]:
    """Mild rotation (+-max_deg) and isotropic scale about the image centre.

    Newly exposed image border is filled with 114 and the mask border with 255
    (ignore), exactly like the letterbox pad.
    """
    h, w = image.shape[:2]
    angle = rng.uniform(-max_deg, max_deg)
    scale = rng.uniform(*scale_range)
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    img = cv2.warpAffine(image, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(IMAGE_PAD_VALUE,) * 3)
    msk = cv2.warpAffine(mask, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=IGNORE_INDEX)
    return img, msk


@dataclass
class AugmentConfig:
    exposure_prob: float = 0.8
    occlusion_prob: float = 0.35
    hflip_prob: float = 0.5
    affine_prob: float = 0.5
    max_rotation_deg: float = 10.0
    scale_range: Tuple[float, float] = (0.9, 1.1)


def prepare_sample(image_bgr: np.ndarray, mask: np.ndarray, *, input_size: int = 640,
                   augment: Optional[AugmentConfig] = None,
                   rng: Optional[np.random.Generator] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Return (float32 [3, S, S] RGB/255 input, uint8 [S, S] mask) ready for training."""
    if image_bgr.shape[:2] != mask.shape[:2]:
        raise ValueError(f'image {image_bgr.shape[:2]} and mask {mask.shape[:2]} sizes differ')
    if augment is not None:
        rng = rng if rng is not None else np.random.default_rng()
        if rng.random() < augment.exposure_prob:
            image_bgr = jitter_exposure(image_bgr, rng)
        if rng.random() < augment.occlusion_prob:
            image_bgr, mask = random_vertical_bars(image_bgr, mask, rng)
        if rng.random() < augment.hflip_prob:
            image_bgr, mask = horizontal_flip(image_bgr, mask)
    padded, info = letterbox_image(image_bgr, input_size, input_size)
    padded_mask = letterbox_mask(mask, info)
    if augment is not None and rng.random() < augment.affine_prob:
        padded, padded_mask = random_rotate_scale(padded, padded_mask, rng, augment.max_rotation_deg,
                                                  augment.scale_range)
    return bgr_to_input_tensor(padded), padded_mask


# --------------------------------------------------------------------------------------
# File discovery
# --------------------------------------------------------------------------------------
def find_pairs(root) -> List[Tuple[Path, Path]]:
    """Pair ``root/images/<stem>.*`` with ``root/masks/<stem>.png`` (sorted, deterministic)."""
    root = Path(root)
    img_dir, mask_dir = root / 'images', root / 'masks'
    if not img_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(f'expected {img_dir} and {mask_dir}')
    pairs = []
    for img in sorted(img_dir.iterdir()):
        if img.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        mask = mask_dir / f'{img.stem}.png'
        if mask.is_file():
            pairs.append((img, mask))
    if not pairs:
        raise FileNotFoundError(f'no image/mask pairs under {root}')
    return pairs


def split_pairs(pairs: Sequence[Tuple[Path, Path]], val_fraction: float, seed: int = 0):
    """Deterministic shuffled train/val split."""
    idx = np.random.default_rng(seed).permutation(len(pairs))
    n_val = int(math.ceil(len(pairs) * val_fraction)) if val_fraction > 0 else 0
    n_val = min(n_val, len(pairs) - 1) if len(pairs) > 1 else 0
    val = [pairs[i] for i in sorted(idx[:n_val])]
    train = [pairs[i] for i in sorted(idx[n_val:])]
    return train, val


def load_pair(image_path, mask_path) -> Tuple[np.ndarray, np.ndarray]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f'cannot read image {image_path}')
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise IOError(f'cannot read mask {mask_path}')
    if mask.ndim == 3:
        raise ValueError(f'{mask_path}: canonical masks are single-channel; run convert_masks.py first')
    validate_mask(mask)
    return image, mask


class DualHeadSegDataset(_TorchDataset):
    """Paired image/mask dataset yielding ``(float32 [3,S,S], int64 [S,S])`` tensors.

    Subclasses ``torch.utils.data.Dataset`` when torch is installed; on torch-less hosts
    ``__getitem__`` returns numpy arrays instead.
    """

    def __init__(self, pairs: Sequence[Tuple[Path, Path]], *, input_size: int = 640,
                 augment: Optional[AugmentConfig] = None, seed: Optional[int] = None):
        self.pairs = list(pairs)
        self.input_size = input_size
        self.augment = augment
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    @classmethod
    def from_root(cls, root, **kwargs) -> 'DualHeadSegDataset':
        return cls(find_pairs(root), **kwargs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        image, mask = load_pair(*self.pairs[index])
        rng = self._rng
        if self.augment is not None and HAS_TORCH:
            # Distinct, reproducible streams per DataLoader worker.
            info = torch.utils.data.get_worker_info()
            if info is not None:
                rng = np.random.default_rng([info.seed % (2 ** 32), index])
        x, y = prepare_sample(image, mask, input_size=self.input_size, augment=self.augment, rng=rng)
        if HAS_TORCH:
            return torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))
        return x, y
