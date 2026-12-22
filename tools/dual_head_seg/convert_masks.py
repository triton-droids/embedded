#!/usr/bin/env python3
"""Convert third-party segmentation labels into canonical dual-head masks.

Canonical mask: single-channel ``uint8`` PNG, ``0=bg, 1=field, 2=line, 255=ignore``.

Two sources are supported:

1. **RGB colour-coded masks** (e.g. Bit-Bots YOEO exports) via :func:`convert_rgb_mask`
   with :data:`YOEO_DEFAULT_PALETTE` or a custom JSON palette.
2. **TORSO-21 / COCO JSON** polygon or RLE annotations via :func:`convert_torso21_coco`.

.. warning::
   :data:`YOEO_DEFAULT_PALETTE` encodes the common ``black=bg / green=field /
   white=line`` convention. Inspect a few of your source masks (``np.unique`` over the
   colour triples) and pass ``--palette-json`` if your export uses different colours;
   unmatched colours become ``255`` (ignore) so they can never silently train as bg.

CLI::

    convert_masks.py rgb  --in-dir SRC_MASKS --out-dir OUT/masks [--palette-json p.json] [--bgr]
    convert_masks.py coco --coco-json ann.json --out-dir OUT/masks [--category-map-json m.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple, Union

import cv2
import numpy as np

BG, FIELD, LINE, IGNORE = 0, 1, 2, 255
CLASS_NAME_TO_ID = {'bg': BG, 'background': BG, 'field': FIELD, 'line': LINE, 'lines': LINE,
                    'ignore': IGNORE}

#: RGB -> class. Black/unlabelled = bg, green = field, white = line.
YOEO_DEFAULT_PALETTE: Dict[Tuple[int, int, int], int] = {
    (0, 0, 0): BG,
    (0, 255, 0): FIELD,
    (255, 255, 255): LINE,
}

# COCO category-name keywords (lower-cased substring match after normalising '_'/'-').
FIELD_KEYWORDS = ('field', 'turf', 'grass', 'pitch', 'carpet')
LINE_KEYWORDS = ('line', 'marking', 'circle', 'penalty area', 'goal area')

Palette = Mapping[Tuple[int, int, int], int]


# --------------------------------------------------------------------------------------
# RGB palette masks
# --------------------------------------------------------------------------------------
def _parse_color(key: Union[str, Iterable[int]]) -> Tuple[int, int, int]:
    if isinstance(key, str):
        s = key.strip()
        if s.startswith('#') and len(s) == 7:
            return tuple(int(s[i:i + 2], 16) for i in (1, 3, 5))  # type: ignore[return-value]
        parts = [p for p in s.replace('(', '').replace(')', '').replace(' ', '').split(',') if p]
        if len(parts) == 3:
            return tuple(int(p) for p in parts)  # type: ignore[return-value]
        if len(parts) == 1:  # grayscale value
            v = int(parts[0])
            return (v, v, v)
        raise ValueError(f'cannot parse colour {key!r}')
    vals = tuple(int(v) for v in key)
    if len(vals) != 3:
        raise ValueError(f'colour must have 3 components: {key!r}')
    return vals  # type: ignore[return-value]


def _parse_class(value: Union[int, str]) -> int:
    if isinstance(value, str):
        if value.lower() not in CLASS_NAME_TO_ID:
            raise ValueError(f'unknown class name {value!r}; use one of {sorted(CLASS_NAME_TO_ID)}')
        return CLASS_NAME_TO_ID[value.lower()]
    cls = int(value)
    if cls not in (BG, FIELD, LINE, IGNORE):
        raise ValueError(f'class id {cls} not in (0, 1, 2, 255)')
    return cls


def load_palette_json(path) -> Dict[Tuple[int, int, int], int]:
    """Load a custom palette.

    Accepted forms::

        {"#00ff00": "field", "255,255,255": 2, "0,0,0": "bg"}
        {"palette": [{"rgb": [0, 255, 0], "class": "field"}, ...]}
    """
    data = json.loads(Path(path).read_text())
    palette: Dict[Tuple[int, int, int], int] = {}
    if isinstance(data, dict) and 'palette' in data:
        for entry in data['palette']:
            palette[_parse_color(entry['rgb'])] = _parse_class(entry['class'])
    elif isinstance(data, dict):
        for key, value in data.items():
            palette[_parse_color(key)] = _parse_class(value)
    else:
        raise ValueError('palette JSON must be an object')
    if not palette:
        raise ValueError(f'empty palette in {path}')
    return palette


def convert_rgb_mask(rgb_or_bgr_img: np.ndarray, palette: Optional[Palette] = None, *,
                     is_bgr: bool = False, unknown_value: int = IGNORE, tolerance: int = 0) -> np.ndarray:
    """Map an HxWx3 colour mask (or HxW grayscale) to canonical class ids.

    ``tolerance`` is the max per-channel absolute difference accepted (0 = exact match);
    pixels matching no palette entry become ``unknown_value`` (default 255 / ignore).
    """
    palette = YOEO_DEFAULT_PALETTE if palette is None else palette
    img = np.asarray(rgb_or_bgr_img)
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError(f'expected HxWx3 colour mask, got {img.shape}')
    img = img[:, :, :3]
    if is_bgr:
        img = img[:, :, ::-1]
    img = img.astype(np.int16)
    out = np.full(img.shape[:2], unknown_value, dtype=np.uint8)
    assigned = np.zeros(img.shape[:2], dtype=bool)
    for color, cls in palette.items():
        diff = np.abs(img - np.asarray(color, dtype=np.int16)[None, None, :]).max(axis=2)
        hit = (diff <= tolerance) & ~assigned
        out[hit] = _parse_class(cls)
        assigned |= hit
    return out


# --------------------------------------------------------------------------------------
# COCO / TORSO-21
# --------------------------------------------------------------------------------------
def decode_coco_rle(rle: Mapping, height: int, width: int) -> np.ndarray:
    """Decode COCO RLE (uncompressed ``counts`` list or compressed string) to HxW uint8."""
    counts = rle['counts']
    h, w = int(rle.get('size', (height, width))[0]), int(rle.get('size', (height, width))[1])
    if isinstance(counts, (bytes, str)):
        s = counts.decode('ascii') if isinstance(counts, bytes) else counts
        cnts: List[int] = []
        p = 0
        while p < len(s):
            x, k, more = 0, 0, True
            while more:
                c = ord(s[p]) - 48
                x |= (c & 0x1F) << (5 * k)
                more = bool(c & 0x20)
                p += 1
                k += 1
                if not more and (c & 0x10):
                    x |= -1 << (5 * k)
            if len(cnts) > 2:
                x += cnts[-2]
            cnts.append(x)
    else:
        cnts = [int(c) for c in counts]
    flat = np.zeros(h * w, dtype=np.uint8)
    pos, val = 0, 0
    for c in cnts:
        if val:
            flat[pos:pos + c] = 1
        pos += c
        val ^= 1
    return flat.reshape((w, h)).T.copy()  # COCO RLE is column-major


def rasterize_annotation(segmentation, height: int, width: int) -> np.ndarray:
    """Rasterize one COCO ``segmentation`` (polygon list or RLE) to a boolean HxW mask."""
    canvas = np.zeros((height, width), dtype=np.uint8)
    if isinstance(segmentation, list):
        polys = []
        for poly in segmentation:
            pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
            if len(pts) >= 3:
                polys.append(np.round(pts).astype(np.int32))
        if polys:
            cv2.fillPoly(canvas, polys, 1)
    elif isinstance(segmentation, dict):
        canvas = decode_coco_rle(segmentation, height, width)
    return canvas.astype(bool)


def default_category_class(name: str) -> int:
    n = name.lower().replace('_', ' ').replace('-', ' ')
    if any(k in n for k in LINE_KEYWORDS):
        return LINE
    if any(k in n for k in FIELD_KEYWORDS):
        return FIELD
    return BG


def build_category_classes(categories: Iterable[Mapping], category_map: Optional[Mapping] = None) -> Dict[int, int]:
    """Map COCO category id -> canonical class. ``category_map`` keys may be ids or names."""
    out: Dict[int, int] = {}
    category_map = category_map or {}
    for cat in categories:
        cid, name = int(cat['id']), str(cat.get('name', ''))
        if cid in category_map:
            out[cid] = _parse_class(category_map[cid])
        elif str(cid) in category_map:
            out[cid] = _parse_class(category_map[str(cid)])
        elif name in category_map:
            out[cid] = _parse_class(category_map[name])
        else:
            out[cid] = default_category_class(name)
    return out


def coco_image_mask(image_info: Mapping, annotations: Iterable[Mapping], cat_classes: Mapping[int, int],
                    occluders_on_top: bool = True) -> np.ndarray:
    """Compose one canonical mask. Draw order: field -> line -> (optional) bg occluders.

    Lines are painted after the turf so a line pixel inside a field polygon is ``2``;
    segmented non-field objects (robots, people) are painted last as ``0`` when
    ``occluders_on_top``. Annotations without a ``segmentation`` (bbox-only) are skipped.
    """
    h, w = int(image_info['height']), int(image_info['width'])
    mask = np.zeros((h, w), dtype=np.uint8)
    layers = {FIELD: [], LINE: [], BG: [], IGNORE: []}
    for ann in annotations:
        seg = ann.get('segmentation')
        if not seg:
            continue
        cls = cat_classes.get(int(ann['category_id']), BG)
        layers[cls].append(seg)
    order = [FIELD, LINE] + ([BG] if occluders_on_top else []) + [IGNORE]
    for cls in order:
        for seg in layers[cls]:
            mask[rasterize_annotation(seg, h, w)] = cls
    return mask


def convert_torso21_coco(coco_json_path, out_mask_dir, category_map: Optional[Mapping] = None,
                         occluders_on_top: bool = True) -> List[Path]:
    """Rasterize every image in a COCO JSON into ``out_mask_dir/<image stem>.png``."""
    data = json.loads(Path(coco_json_path).read_text())
    cat_classes = build_category_classes(data.get('categories', []), category_map)
    by_image: Dict[int, List[Mapping]] = {}
    for ann in data.get('annotations', []):
        by_image.setdefault(int(ann['image_id']), []).append(ann)
    out_dir = Path(out_mask_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for info in data.get('images', []):
        mask = coco_image_mask(info, by_image.get(int(info['id']), []), cat_classes, occluders_on_top)
        out = out_dir / f"{Path(info['file_name']).stem}.png"
        if not cv2.imwrite(str(out), mask):
            raise IOError(f'failed to write {out}')
        written.append(out)
    return written


def convert_rgb_dir(in_dir, out_dir, palette: Optional[Palette] = None, *, is_bgr: bool = False,
                    tolerance: int = 0) -> List[Path]:
    """Convert every ``*.png`` colour mask in ``in_dir``.

    cv2 reads pixels as BGR; they are flipped to RGB unless ``is_bgr`` says the palette
    itself is written as BGR triples."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    written = []
    for src in sorted(Path(in_dir).glob('*.png')):
        raw = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise IOError(f'cannot read {src}')
        if raw.ndim == 3:
            raw = raw[:, :, :3]
            if not is_bgr:
                raw = raw[:, :, ::-1]  # cv2 BGR -> RGB to match an RGB palette
        mask = convert_rgb_mask(raw, palette, is_bgr=False, tolerance=tolerance)
        out = out_path / src.name
        if not cv2.imwrite(str(out), mask):
            raise IOError(f'failed to write {out}')
        written.append(out)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    rgb = sub.add_parser('rgb', help='colour-coded PNG masks -> canonical')
    rgb.add_argument('--in-dir', required=True)
    rgb.add_argument('--out-dir', required=True)
    rgb.add_argument('--palette-json', default=None)
    rgb.add_argument('--bgr', action='store_true', help='palette colours are BGR triples')
    rgb.add_argument('--tolerance', type=int, default=0)
    coco = sub.add_parser('coco', help='TORSO-21 / COCO JSON polygons -> canonical')
    coco.add_argument('--coco-json', required=True)
    coco.add_argument('--out-dir', required=True)
    coco.add_argument('--category-map-json', default=None,
                      help='JSON {"<category name or id>": "field"|"line"|"bg"|"ignore"|0|1|2|255}')
    coco.add_argument('--no-occluders-on-top', action='store_true')
    args = ap.parse_args(argv)
    if args.mode == 'rgb':
        palette = load_palette_json(args.palette_json) if args.palette_json else None
        out = convert_rgb_dir(args.in_dir, args.out_dir, palette, is_bgr=args.bgr, tolerance=args.tolerance)
    else:
        cmap = json.loads(Path(args.category_map_json).read_text()) if args.category_map_json else None
        out = convert_torso21_coco(args.coco_json, args.out_dir, cmap,
                                   occluders_on_top=not args.no_occluders_on_top)
    print(f'wrote {len(out)} masks to {args.out_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
