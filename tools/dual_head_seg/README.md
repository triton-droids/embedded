# `tools/dual_head_seg` — YOLO11n Detect + P2-FPN field/line segmentation

Implements Work Package 2B of
[`docs/superpowers/specs/2026-12-21-yolo11n-dual-head-seg-design.md`](../../docs/superpowers/specs/2026-12-21-yolo11n-dual-head-seg-design.md)
(Sections 2, 5.1, 5.4, 6.2).

| File | Role | Needs |
|---|---|---|
| `restore_onnx.py` | Rebuild the fused Ultralytics `DetectionModel` from `td-perception-vio.onnx` + **mandatory** ORT FP32 parity | torch, ultralytics==8.4.192, onnx, onnxruntime |
| `model.py` | `P2FPNSegHead`, `YOLO11nDualHead` (`forward_seg_only`, `forward`, `freeze_detection`) | torch |
| `convert_masks.py` | RGB palette masks / TORSO-21 COCO JSON → canonical masks | numpy, cv2 |
| `dataset.py` | Deployment-exact letterbox + augmentations + `DualHeadSegDataset` | numpy, cv2 (torch optional) |
| `train.py` | v1 Stage-1: frozen detector, train seg head only | torch, ultralytics |
| `export_onnx.py` | production / `--smoke-dummy-cpu` / `--smoke-dummy-trt` export | onnx (+ torch for real exports) |

```bash
python3 -m pip install -r tools/dual_head_seg/requirements.txt
```

## Output contract

```
images  float32 [1, 3, 640, 640]  (RGB, /255, letterbox pad 114)
output0 float32 [1, 11, 8400]     identical to td-perception-vio.onnx (box xywh + 7 sigmoid scores)
output1 float32 [1, 3, 160, 160]  softmax over {0: bg, 1: field, 2: line}, stride 4
```

## Canonical dataset

```
<root>/images/<stem>.jpg|png
<root>/masks/<stem>.png        uint8, 0=bg 1=field 2=line 255=ignore
```

Conversion:

```bash
# Colour-coded masks (default palette: black=bg, green=field, white=line; unknown colours -> 255)
python3 tools/dual_head_seg/convert_masks.py rgb --in-dir SRC/masks_rgb --out-dir DATA/masks [--palette-json pal.json]
# TORSO-21 / COCO polygons or RLE (field drawn first, lines on top, segmented robots/people last as bg)
python3 tools/dual_head_seg/convert_masks.py coco --coco-json ann.json --out-dir DATA/masks [--category-map-json map.json]
```

> **Check the palette before converting.** The default palette is the common
> black/green/white convention, not a verified copy of any particular YOEO export. Run
> `np.unique(img.reshape(-1, 3), axis=0)` over a few source masks and supply
> `--palette-json` (`{"#00ff00": "field", "255,255,255": "line", "0,0,0": "bg"}`) if
> they differ. Unknown colours become `255` (ignore), so mistakes show up as missing
> labels, never as wrong labels.

## Training (Stage-1)

```bash
python3 tools/dual_head_seg/train.py --data DATA --val-fraction 0.1 --epochs 40 --batch 16 \
    --device cuda:0 --out runs/dual_head_seg [--verify-image real_frame.jpg]
```

* The detector is restored from `humanoid_universal/perception/humanoid_ball_chase/assets/td-perception-vio.onnx`
  (or `--pt`), frozen (`requires_grad_(False)` + `eval()`; `dual.train()` never flips it back).
* Loss: weighted CE `[0.5, 1.0, 5.0]` + soft Dice, both at 640×640 after bilinear upsampling
  of the stride-4 logits, `ignore_index=255` (letterbox pad, rotation border, unknown colours).
* Per-epoch validation logs `iou_bg / iou_field / iou_line / miou`; `best_seg_head.pt` holds the
  best mIoU checkpoint (`last_seg_head.pt` and `history.json` are written too).

## Export

```bash
# Production (mandatory output0 parity vs td-perception-vio.onnx; optional uint8 + GPU flip wrap)
python3 tools/dual_head_seg/export_onnx.py --seg-head runs/dual_head_seg/best_seg_head.pt \
    --out td-perception-vio-seg.onnx --u8-out td-perception-vio-seg-u8-rot180.onnx --rotate-180

# OpenCV 4.6 DNN smoke model for CPU ctest (pure onnx + numpy, no torch)
python3 tools/dual_head_seg/export_onnx.py --smoke-dummy-cpu --out smoke_cpu.onnx

# Jetson latency smoke: real dual head, untrained seg head
python3 tools/dual_head_seg/export_onnx.py --smoke-dummy-trt --out smoke_trt.onnx \
    --u8-out smoke_trt_u8_rot180.onnx --rotate-180
# on the Jetson (stop the live stack first; single sequential build):
#   trtexec --onnx=smoke_trt_u8_rot180.onnx --fp16 --saveEngine=smoke_trt.engine
```

Parity tolerances (FP32, ONNX Runtime): box `[:, :4]` `rtol=1e-4, atol=1e-2`; class scores
`[:, 4:]` `atol=1e-4`. Both `restore_yolo11n_from_onnx` and every real export raise on violation.
Pass a real camera frame via `--verify-image`; the fallback is a deterministic textured
synthetic field scene (never zeros/noise).

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -v tools/dual_head_seg/tests/test_dual_head_seg.py
```

Mask conversion, letterbox, augmentation and smoke-ONNX / `make_u8_input_onnx.py --rotate-180`
tests always run (onnx-dependent ones skip if `onnx` is missing). Seg head / loss / freeze tests
need torch; the restore parity test additionally needs ultralytics + onnxruntime.
