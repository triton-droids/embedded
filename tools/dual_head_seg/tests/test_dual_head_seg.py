"""Tests for tools/dual_head_seg.

Always-on: convert_masks, dataset letterbox/augmentations, --smoke-dummy-cpu ONNX and
make_u8_input_onnx.py --rotate-180 dual-output preservation (onnx checks skip cleanly
when ``onnx`` is not installed).

Gated: torch (seg head, loss, freeze semantics) and torch+ultralytics+onnxruntime
(restore_yolo11n_from_onnx parity against td-perception-vio.onnx).

Run: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -v tools/dual_head_seg/tests/test_dual_head_seg.py
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')

PKG_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_DIR.parents[1]
VIO_ONNX = REPO_ROOT / 'humanoid_universal' / 'perception' / 'humanoid_ball_chase' / 'assets' / 'td-perception-vio.onnx'
MAKE_U8 = REPO_ROOT / 'scripts' / 'make_u8_input_onnx.py'
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

import convert_masks as cm  # noqa: E402
import dataset as ds  # noqa: E402
import export_onnx as ex  # noqa: E402


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


HAS_ONNX = _has('onnx')
HAS_ORT = _has('onnxruntime')
HAS_TORCH = _has('torch')
HAS_ULTRA = _has('ultralytics')
needs_onnx = pytest.mark.skipif(not HAS_ONNX, reason='onnx not installed')
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason='torch not installed')


# ======================================================================================
# convert_masks.py
# ======================================================================================
def test_rgb_palette_default_and_unknown_is_ignore():
    rgb = np.zeros((4, 5, 3), np.uint8)
    rgb[1] = (0, 255, 0)
    rgb[2] = (255, 255, 255)
    rgb[3, :2] = (255, 0, 0)  # not in palette
    out = cm.convert_rgb_mask(rgb)
    assert out.dtype == np.uint8 and out.shape == (4, 5)
    assert (out[0] == 0).all() and (out[1] == 1).all() and (out[2] == 2).all()
    assert (out[3, :2] == 255).all() and (out[3, 2:] == 0).all()
    # Same mask given as BGR must decode identically.
    np.testing.assert_array_equal(cm.convert_rgb_mask(rgb[:, :, ::-1], is_bgr=True), out)


def test_rgb_palette_custom_json(tmp_path):
    pal = tmp_path / 'palette.json'
    pal.write_text(json.dumps({'#808080': 'field', '10,20,30': 2, '0,0,0': 'bg', '255,0,0': 'ignore'}))
    palette = cm.load_palette_json(pal)
    rgb = np.array([[[128, 128, 128], [10, 20, 30], [0, 0, 0], [255, 0, 0], [11, 21, 29]]], np.uint8)
    np.testing.assert_array_equal(cm.convert_rgb_mask(rgb, palette)[0], [1, 2, 0, 255, 255])
    np.testing.assert_array_equal(cm.convert_rgb_mask(rgb, palette, tolerance=1)[0], [1, 2, 0, 255, 2])
    pal2 = tmp_path / 'palette2.json'
    pal2.write_text(json.dumps({'palette': [{'rgb': [1, 2, 3], 'class': 'line'}]}))
    assert cm.load_palette_json(pal2) == {(1, 2, 3): 2}


def _rle_encode_compressed(cnts):
    """Reference COCO compressed-RLE string encoder (pycocotools rleToString)."""
    out = []
    for i, x in enumerate(cnts):
        if i > 2:
            x -= cnts[i - 2]
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            out.append(chr(c + 48))
    return ''.join(out)


def _rle_counts(mask):
    flat = mask.T.reshape(-1)  # column-major
    counts, cur, run = [], 0, 0
    for v in flat:
        if v != cur:
            counts.append(run)
            run, cur = 0, v
        run += 1
    counts.append(run)
    return counts


def test_torso21_coco_lines_on_top_of_field(tmp_path):
    h, w = 60, 80
    occluder = np.zeros((h, w), np.uint8)
    occluder[5:15, 60:70] = 1
    coco = {
        'images': [{'id': 7, 'file_name': 'frames/img_0007.jpg', 'height': h, 'width': w},
                   {'id': 8, 'file_name': 'empty.jpg', 'height': h, 'width': w}],
        'categories': [{'id': 1, 'name': 'field_area'}, {'id': 2, 'name': 'field lines'},
                       {'id': 3, 'name': 'robot'}, {'id': 4, 'name': 'custom_blob'}],
        'annotations': [
            # line BEFORE field in the file: rasterization order must still put line on top
            {'id': 1, 'image_id': 7, 'category_id': 2, 'segmentation': [[10, 40, 70, 40, 70, 43, 10, 43]]},
            {'id': 2, 'image_id': 7, 'category_id': 1, 'segmentation': [[0, 20, 79, 20, 79, 59, 0, 59]]},
            {'id': 3, 'image_id': 7, 'category_id': 3, 'segmentation': [[30, 38, 40, 38, 40, 59, 30, 59]]},
            {'id': 4, 'image_id': 7, 'category_id': 3, 'bbox': [0, 0, 79, 59]},  # bbox only -> skipped
            {'id': 5, 'image_id': 7, 'category_id': 4,
             'segmentation': {'size': [h, w], 'counts': _rle_encode_compressed(_rle_counts(occluder))}},
        ],
    }
    path = tmp_path / 'ann.json'
    path.write_text(json.dumps(coco))
    written = cm.convert_torso21_coco(path, tmp_path / 'masks', category_map={'custom_blob': 'ignore'})
    assert [p.name for p in written] == ['img_0007.png', 'empty.png']
    mask = cv2.imread(str(written[0]), cv2.IMREAD_UNCHANGED)
    assert mask.dtype == np.uint8 and mask.shape == (h, w)
    assert mask[30, 5] == 1           # turf
    assert mask[41, 20] == 2          # line drawn over turf
    assert mask[41, 35] == 0          # robot occludes line
    assert mask[50, 35] == 0          # robot occludes turf
    assert mask[5, 5] == 0            # sky / off-field
    assert (mask[5:15, 60:70] == 255).all()  # compressed RLE -> ignore via category_map
    assert set(np.unique(mask)) <= {0, 1, 2, 255}
    assert (cv2.imread(str(written[1]), cv2.IMREAD_UNCHANGED) == 0).all()


def test_coco_rle_uncompressed_roundtrip():
    m = np.zeros((7, 9), np.uint8)
    m[2:5, 3:8] = 1
    out = cm.decode_coco_rle({'size': [7, 9], 'counts': _rle_counts(m)}, 7, 9)
    np.testing.assert_array_equal(out, m)
    out2 = cm.decode_coco_rle({'size': [7, 9], 'counts': _rle_encode_compressed(_rle_counts(m))}, 7, 9)
    np.testing.assert_array_equal(out2, m)


# ======================================================================================
# dataset.py
# ======================================================================================
def test_letterbox_1280x720_pads_114_and_255():
    img = np.full((720, 1280, 3), 200, np.uint8)
    mask = np.ones((720, 1280), np.uint8)
    padded, info = ds.letterbox_image(img)
    assert (info.resized_w, info.resized_h) == (640, 360)
    assert (info.pad_left, info.pad_right, info.pad_top, info.pad_bottom) == (0, 0, 140, 140)
    assert padded.shape == (640, 640, 3)
    assert (padded[:140] == 114).all() and (padded[500:] == 114).all()
    assert (padded[140:500] == 200).all()
    m = ds.letterbox_mask(mask, info)
    assert m.shape == (640, 640)
    assert (m[:140] == 255).all() and (m[500:] == 255).all() and (m[140:500] == 1).all()


def test_letterbox_booster_k1_544x488_matches_cpp_float32():
    info = ds.compute_letterbox(544, 488)
    f32 = np.float32
    scale = min(f32(640) / f32(544), f32(640) / f32(488))
    assert info.resized_w == int(f32(544) * scale)
    assert info.resized_h == int(f32(488) * scale) == 574
    assert info.pad_top == 33 and info.pad_bottom == 33
    assert info.pad_left + info.resized_w + info.pad_right == 640


def test_letterbox_odd_padding_goes_right_bottom():
    info = ds.compute_letterbox(640, 397)
    assert info.resized_h == 397
    assert (info.pad_top, info.pad_bottom) == (121, 122)


def test_horizontal_flip_only_never_vertical():
    assert not any('vflip' in f or 'vertical_flip' in f for f in vars(ds.AugmentConfig()))
    h, w = 120, 160
    img = np.zeros((h, w, 3), np.uint8)
    img[:, : w // 2] = 255
    mask = np.zeros((h, w), np.uint8)
    mask[h // 2:] = 1  # field below the horizon
    fi, fm = ds.horizontal_flip(img, mask)
    np.testing.assert_array_equal(fi, img[:, ::-1])
    np.testing.assert_array_equal(fm, mask[:, ::-1])
    cfg = ds.AugmentConfig(exposure_prob=1.0, occlusion_prob=0.0, hflip_prob=0.5, affine_prob=0.0)
    for seed in range(20):
        _, m = ds.prepare_sample(img, mask, augment=cfg, rng=np.random.default_rng(seed))
        info = ds.compute_letterbox(w, h)
        top = m[info.pad_top: info.pad_top + info.resized_h // 2 - 2]
        bottom = m[info.pad_top + info.resized_h // 2 + 2: info.pad_top + info.resized_h]
        assert (top == 0).all() and (bottom == 1).all()


def test_vertical_bar_occlusion_from_bottom():
    h, w = 100, 200
    img = np.full((h, w, 3), 128, np.uint8)
    mask = np.ones((h, w), np.uint8)
    oi, om = ds.random_vertical_bars(img, mask, np.random.default_rng(3))
    changed = om == 0
    assert changed.any()
    cols = np.where(changed.any(axis=0))[0]
    for c in cols:
        rows = np.where(changed[:, c])[0]
        assert rows.max() == h - 1  # bars reach the bottom edge (legs)
        assert np.array_equal(rows, np.arange(rows.min(), h))  # contiguous
    assert (oi[~changed] == 128).all()
    assert (oi[changed] != 128).any()


def test_prepare_sample_output_contract():
    img = np.random.default_rng(0).integers(0, 255, (488, 544, 3), dtype=np.uint8)
    mask = np.zeros((488, 544), np.uint8)
    x, m = ds.prepare_sample(img, mask, augment=ds.AugmentConfig(), rng=np.random.default_rng(1))
    assert x.shape == (3, 640, 640) and x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0
    assert m.shape == (640, 640) and m.dtype == np.uint8
    assert set(np.unique(m)) <= {0, 255}
    # No-augment path is exactly letterbox + BGR->RGB + /255.
    x0, _ = ds.prepare_sample(img, mask)
    padded, _ = ds.letterbox_image(img)
    np.testing.assert_allclose(x0[0], padded[:, :, 2] / 255.0, atol=1e-6)


def test_dataset_from_root(tmp_path):
    (tmp_path / 'images').mkdir()
    (tmp_path / 'masks').mkdir()
    for i in range(3):
        cv2.imwrite(str(tmp_path / 'images' / f'f{i}.jpg'), np.full((72, 128, 3), 90, np.uint8))
        cv2.imwrite(str(tmp_path / 'masks' / f'f{i}.png'), np.full((72, 128), 1, np.uint8))
    cv2.imwrite(str(tmp_path / 'images' / 'orphan.jpg'), np.zeros((8, 8, 3), np.uint8))
    pairs = ds.find_pairs(tmp_path)
    assert [p[0].stem for p in pairs] == ['f0', 'f1', 'f2']
    train, val = ds.split_pairs(pairs, 0.3, seed=0)
    assert len(train) == 2 and len(val) == 1
    x, y = ds.DualHeadSegDataset(pairs)[0]
    assert tuple(x.shape) == (3, 640, 640) and tuple(y.shape) == (640, 640)
    cv2.imwrite(str(tmp_path / 'masks' / 'f0.png'), np.full((72, 128), 7, np.uint8))
    with pytest.raises(ValueError):
        ds.load_pair(*pairs[0])


# ======================================================================================
# export_onnx.py --smoke-dummy-cpu + make_u8_input_onnx.py --rotate-180
# ======================================================================================
def _output_shapes(model):
    return {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in model.graph.output}


EXPECTED_OUTPUTS = {'output0': [1, 11, 8400], 'output1': [1, 3, 160, 160]}


def _scene_bgr():
    img = np.zeros((480, 640, 3), np.uint8)
    img[:120] = (60, 60, 60)            # gray background
    img[120:] = (0, 200, 0)             # green turf
    img[300:308] = (255, 255, 255)      # white line
    img[400:480, 300:400] = (0, 0, 255)  # pure red block (BGR) -> ball score
    return img


@needs_onnx
def test_smoke_dummy_cpu_onnx(tmp_path):
    import onnx

    assert ex.DET_NAMES == ['ball', 'goalpost', 'robot', 'L-Intersection', 'T-Intersection',
                            'X-Intersection', 'penalty-mark']
    out = tmp_path / 'smoke_cpu.onnx'
    assert ex.main(['--smoke-dummy-cpu', '--out', str(out)]) == 0
    model = onnx.load(str(out))
    onnx.checker.check_model(model)
    assert _output_shapes(model) == EXPECTED_OUTPUTS
    assert {n.op_type for n in model.graph.node} <= {'Conv', 'Reshape', 'Concat', 'Softmax'}
    assert model.opset_import[0].version == ex.SMOKE_OPSET
    if not HAS_ORT:
        pytest.skip('onnxruntime not installed: structural checks passed')
    import onnxruntime as ort

    x = ds.preprocess_bgr(_scene_bgr())
    det, seg = ort.InferenceSession(str(out), providers=['CPUExecutionProvider']).run(None, {'images': x})
    assert det.shape == (1, 11, 8400) and seg.shape == (1, 3, 160, 160)
    np.testing.assert_allclose(seg.sum(axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(det[0, :4, 0], [320, 400, 40, 40], atol=1e-4)
    assert det[0, 4].max() > 0.9 and (det[0, 5:] == 0).all()
    labels = seg[0].argmax(axis=0)
    # 480 -> 640 letterbox: scale 1.0, pad_top 80 -> mask row = (y + 80) / 4
    assert labels[(60 + 80) // 4, 10] == 0     # background
    assert labels[(200 + 80) // 4, 10] == 1    # field
    assert labels[(304 + 80) // 4, 10] == 2    # line


@needs_onnx
def test_make_u8_rotate180_preserves_dual_outputs(tmp_path):
    import onnx

    src = ex.export_smoke_cpu(tmp_path / 'smoke_cpu.onnx')
    dst = tmp_path / 'smoke_cpu_u8_rot180.onnx'
    subprocess.run([sys.executable, str(MAKE_U8), str(src), str(dst), '--rotate-180'], check=True,
                   capture_output=True)
    model = onnx.load(str(dst))
    onnx.checker.check_model(model)
    assert _output_shapes(model) == EXPECTED_OUTPUTS
    inp = model.graph.input[0]
    assert inp.name == 'images_bgr_u8'
    assert inp.type.tensor_type.elem_type == onnx.TensorProto.UINT8
    assert [d.dim_value for d in inp.type.tensor_type.shape.dim] == [1, 640, 640, 3]
    assert any(n.name == 'pre_rot180' for n in model.graph.node)
    ex.check_output_shapes(dst)
    if not HAS_ORT:
        pytest.skip('onnxruntime not installed: structural checks passed')
    import onnxruntime as ort

    padded, _ = ds.letterbox_image(_scene_bgr())
    rot_out = ort.InferenceSession(str(dst), providers=['CPUExecutionProvider']).run(
        None, {'images_bgr_u8': padded[None]})
    ref_out = ort.InferenceSession(str(src), providers=['CPUExecutionProvider']).run(
        None, {'images': ds.bgr_to_input_tensor(np.ascontiguousarray(padded[::-1, ::-1]))[None]})
    for a, b in zip(rot_out, ref_out):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-4)


# ======================================================================================
# torch-gated: seg head, loss, freeze semantics
# ======================================================================================
if HAS_TORCH:
    import torch
    import torch.nn as nn

    class _Layer(nn.Module):
        def __init__(self, i, f, c_in, c_out, stride):
            super().__init__()
            self.i, self.f = i, f
            self.conv = nn.Conv2d(c_in, c_out, 3, stride, 1)
            self.bn = nn.BatchNorm2d(c_out)
            self.drop = nn.Dropout(0.5)

        def forward(self, x):
            return self.drop(torch.relu(self.bn(self.conv(x))))

    class _FakeDetect(nn.Module):
        def __init__(self, f):
            super().__init__()
            self.i, self.f = 6, f
            self.export = False
            self.proj = nn.ModuleList(nn.Conv2d(c, 11, 1) for c in (64, 128, 256))

        def forward(self, xs):
            out = torch.cat([p(x).flatten(2) for p, x in zip(self.proj, xs)], dim=2)
            return out if self.export else (out, xs)

    class _FakeDet(nn.Module):
        """Mimics Ultralytics DetectionModel layer bookkeeping (``.model``, ``.f``, ``.i``, ``.save``)."""

        def __init__(self):
            super().__init__()
            self.model = nn.ModuleList([
                _Layer(0, -1, 3, 16, 2), _Layer(1, -1, 16, 32, 2), _Layer(2, -1, 32, 64, 1),
                _Layer(3, -1, 64, 64, 2), _Layer(4, -1, 64, 128, 2), _Layer(5, -1, 128, 256, 2),
                _FakeDetect([3, 4, 5]),
            ])
            self.save = [2, 3, 4]


@needs_torch
def test_p2fpn_seg_head_shapes_and_params():
    import model as mdl

    head = mdl.P2FPNSegHead()
    b = 2
    out = head(torch.randn(b, 64, 160, 160), torch.randn(b, 64, 80, 80), torch.randn(b, 128, 40, 40),
               torch.randn(b, 256, 20, 20))
    assert tuple(out.shape) == (b, 3, 160, 160)
    n_params = sum(p.numel() for p in head.parameters())
    assert 30_000 < n_params < 150_000
    dw = head.refine[0][0]
    assert dw.groups == 32 and dw.kernel_size == (3, 3)


@needs_torch
def test_seg_loss_at_640_ignores_255():
    import train as tr

    torch.manual_seed(0)
    logits = torch.randn(1, 3, 160, 160, requires_grad=True)
    target = torch.full((1, 640, 640), 255, dtype=torch.long)
    target[0, :, 320:] = 1
    target[0, 400, 320:] = 2  # 1-px thin line, only visible at 640 resolution
    out = tr.seg_loss(logits, target)
    assert torch.isfinite(out['loss']) and out['loss'] > 0
    # Logits far inside the ignored region (cols < 40 at stride 4 -> < 160 px) don't matter.
    perturbed = logits.detach().clone()
    perturbed[..., :40] += 50.0 * torch.randn_like(perturbed[..., :40])
    torch.testing.assert_close(tr.seg_loss(perturbed, target)['loss'], out['loss'].detach())
    out['loss'].backward()
    assert logits.grad[..., :38].abs().max() == 0
    # The thin line actually contributes: removing it changes the loss.
    no_line = target.clone()
    no_line[0, 400, 320:] = 1
    assert not torch.isclose(tr.seg_loss(logits.detach(), no_line)['loss'], out['loss'].detach())
    # All-ignore batch: finite zero loss, no NaN.
    all_ign = tr.seg_loss(logits, torch.full((1, 640, 640), 255, dtype=torch.long))
    assert float(all_ign['loss']) == 0.0
    # Perfect prediction -> dice ~ 0 and IoU 1.
    perfect = torch.zeros(1, 3, 160, 160)
    perfect[:, 1] = 30.0
    tgt = torch.ones(1, 640, 640, dtype=torch.long)
    assert float(tr.seg_loss(perfect, tgt)['dice']) < 1e-3
    conf = tr.update_confusion(torch.zeros(3, 3, dtype=torch.int64), perfect, tgt)
    iou = tr.iou_from_confusion(conf)
    assert iou[1] == pytest.approx(1.0) and np.isnan(iou[0])


@needs_torch
def test_dual_head_freeze_keeps_detector_in_eval():
    import model as mdl

    det = _FakeDet()
    dual = mdl.YOLO11nDualHead(det)
    assert dual.feat_indices == (3, 4, 5) and dual.p2_index == 2
    assert dual.seg_head.config['c2'] == 64 and dual.seg_head.config['c5'] == 256
    dual.freeze_detection()
    dual.train()
    assert dual.training and dual.seg_head.training
    assert not det.training and all(not m.training for m in det.modules())
    assert not any(p.requires_grad for p in det.parameters())
    assert all(p.requires_grad for p in dual.seg_head.parameters())

    x = torch.rand(2, 3, 128, 128)
    a = dual.forward_seg_only(x)
    b = dual.forward_seg_only(x)
    assert tuple(a.shape) == (2, 3, 32, 32)
    a.sum().backward()
    assert all(p.grad is None for p in det.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in dual.seg_head.parameters())
    dual.eval()
    torch.testing.assert_close(dual.forward_seg_only(x), dual.forward_seg_only(x))
    del b

    det.model[-1].export = True
    det_out, seg = dual(x)
    assert tuple(det_out.shape) == (2, 11, 16 * 16 + 8 * 8 + 4 * 4)
    torch.testing.assert_close(seg.sum(dim=1), torch.ones(2, 32, 32))
    det.model[-1].export = False
    det_out2, _ = dual(x)  # tuple-returning Detect is unwrapped
    torch.testing.assert_close(det_out2, det_out)


# ======================================================================================
# torch + ultralytics + onnxruntime gated: real restore parity
# ======================================================================================
needs_restore = pytest.mark.skipif(
    not (HAS_TORCH and HAS_ULTRA and HAS_ORT and HAS_ONNX and VIO_ONNX.is_file()),
    reason='needs torch + ultralytics + onnx + onnxruntime + td-perception-vio.onnx')


@needs_restore
def test_restore_yolo11n_from_onnx_parity():
    import model as mdl
    import restore_onnx as ro

    det = ro.restore_yolo11n_from_onnx(VIO_ONNX)  # raises ParityError on mismatch
    head = det.model[-1]
    assert head.nc == 7 and head.no == 7 + 4 * head.reg_max
    assert all(branch[-1].out_channels == 7 and branch[-1].in_channels == 80 for branch in head.cv3)
    assert det.names == dict(enumerate(ro.NAMES))

    dual = mdl.YOLO11nDualHead(det).freeze_detection().eval()
    assert dual.feat_indices == (16, 19, 22)
    assert dual.seg_head.config == dict(c2=64, c3=64, c4=128, c5=256, fpn_dim=64, out_dim=32, num_classes=3)
    mdl.set_detect_export(det, True)
    x = ro.load_verify_input(None)
    with torch.no_grad():
        det_out, seg = dual(torch.from_numpy(x))
    assert tuple(det_out.shape) == (1, 11, 8400) and tuple(seg.shape) == (1, 3, 160, 160)
    ro.assert_det_parity(ro.ort_run(VIO_ONNX, x, 0), det_out.numpy(), label='dual.output0')
    mdl.set_detect_export(det, False)

    # The gate really bites: a 1e-3 class-score drift must be rejected (cls atol = 1e-4).
    drift = np.float32(1e-3) * (np.arange(11) >= 4)[None, :, None].astype(np.float32)
    with pytest.raises(ro.ParityError):
        ro.assert_det_parity(det_out.numpy(), det_out.numpy() + drift)
