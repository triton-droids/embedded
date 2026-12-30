#!/usr/bin/env python3
"""Export dual-head ONNX models (``output0 [1,11,8400]`` + ``output1 [1,3,160,160]``).

Modes::

    # production: restored td-perception-vio + trained seg head, mandatory output0 parity
    export_onnx.py --seg-head runs/seg/best_seg_head.pt --out dual.onnx \
        [--onnx td-perception-vio.onnx] [--u8-out dual-u8-rot180.onnx --rotate-180]

    # CPU smoke: tiny Conv-only model for OpenCV 4.6 DNN ctest (needs only onnx + numpy)
    export_onnx.py --smoke-dummy-cpu --out smoke_cpu.onnx

    # TRT smoke: real YOLO11nDualHead with an untrained seg head for trtexec --fp16 latency
    export_onnx.py --smoke-dummy-trt --out smoke_trt.onnx [--u8-out smoke_trt_u8_rot.onnx --rotate-180]
"""
from __future__ import annotations

import argparse
import inspect
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MAKE_U8_SCRIPT = REPO_ROOT / 'scripts' / 'make_u8_input_onnx.py'
DEFAULT_ONNX = REPO_ROOT / 'humanoid_universal' / 'perception' / 'humanoid_ball_chase' / 'assets' / 'td-perception-vio.onnx'

# Must equal restore_onnx.NAMES (duplicated so the smoke path never imports torch).
DET_NAMES = ['ball', 'goalpost', 'robot', 'L-Intersection', 'T-Intersection', 'X-Intersection', 'penalty-mark']
INPUT_SIZE = 640
DET_CHANNELS = 11  # 4 box + 7 classes
NUM_ANCHORS = 8400  # 80*80 + 40*40 + 20*20
SEG_CLASSES = 3
SEG_STRIDE = 4
SMOKE_OPSET = 13  # OpenCV 4.6 DNN-friendly
EXPORT_OPSET = 17


# --------------------------------------------------------------------------------------
# --smoke-dummy-cpu (pure onnx.helper + numpy, no torch)
# --------------------------------------------------------------------------------------
def build_smoke_cpu_model(box=(320.0, 400.0, 40.0, 40.0)):
    """Conv-only dual-output model mirroring ``dual_head_smoke_onnx.hpp`` semantics.

    ``images [1,3,640,640]`` (RGB/255) ->
      * three ``Conv(k=s)`` at strides 8/16/32 -> Reshape -> Concat -> ``output0 [1,11,8400]``
        (box channels = fixed ``box`` bias, class-0 score = mean(R-G-B), other classes 0)
      * ``Conv(k=4,s=4)`` -> Softmax(axis=1) -> ``output1 [1,3,160,160]``
        (green -> field, white -> line, else background)
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    inits, nodes, det_parts = [], [], []
    for stride in (8, 16, 32):
        w = np.zeros((DET_CHANNELS, 3, stride, stride), dtype=np.float32)
        b = np.zeros(DET_CHANNELS, dtype=np.float32)
        b[:4] = box
        cell = 1.0 / (stride * stride)
        for c, sign in enumerate((1.0, -1.0, -1.0)):  # R, G, B
            w[4, c] = sign * cell
        n = (INPUT_SIZE // stride) ** 2
        inits += [numpy_helper.from_array(w, f'det_w_s{stride}'),
                  numpy_helper.from_array(b, f'det_b_s{stride}'),
                  numpy_helper.from_array(np.array([1, DET_CHANNELS, n], dtype=np.int64), f'det_shape_s{stride}')]
        nodes += [helper.make_node('Conv', ['images', f'det_w_s{stride}', f'det_b_s{stride}'], [f'det_conv_s{stride}'],
                                   kernel_shape=[stride, stride], strides=[stride, stride], name=f'det_conv_s{stride}'),
                  helper.make_node('Reshape', [f'det_conv_s{stride}', f'det_shape_s{stride}'], [f'det_flat_s{stride}'],
                                   name=f'det_flat_s{stride}')]
        det_parts.append(f'det_flat_s{stride}')
    nodes.append(helper.make_node('Concat', det_parts, ['output0'], axis=2, name='det_concat'))

    k = SEG_STRIDE
    seg_w = np.zeros((SEG_CLASSES, 3, k, k), dtype=np.float32)
    seg_b = np.array([2.0, 0.0, -24.0], dtype=np.float32)
    cell = 10.0 / (k * k)
    for c, sign in enumerate((-1.0, 1.0, -1.0)):
        seg_w[1, c] = sign * cell  # field = 10 * (G - R - B)
        seg_w[2, c] = cell         # line  = 10 * (R + G + B) - 24
    inits += [numpy_helper.from_array(seg_w, 'seg_w'), numpy_helper.from_array(seg_b, 'seg_b')]
    nodes += [helper.make_node('Conv', ['images', 'seg_w', 'seg_b'], ['seg_logits'], kernel_shape=[k, k],
                               strides=[k, k], name='seg_conv'),
              helper.make_node('Softmax', ['seg_logits'], ['output1'], axis=1, name='seg_softmax')]

    seg_hw = INPUT_SIZE // SEG_STRIDE
    graph = helper.make_graph(
        nodes, 'dual_head_smoke_cpu',
        [helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 3, INPUT_SIZE, INPUT_SIZE])],
        [helper.make_tensor_value_info('output0', TensorProto.FLOAT, [1, DET_CHANNELS, NUM_ANCHORS]),
         helper.make_tensor_value_info('output1', TensorProto.FLOAT, [1, SEG_CLASSES, seg_hw, seg_hw])],
        initializer=inits)
    model = helper.make_model(graph, producer_name='humanoid_dual_head_smoke',
                              opset_imports=[helper.make_opsetid('', SMOKE_OPSET)])
    model.ir_version = 7
    _set_metadata(model, smoke='cpu')
    onnx.checker.check_model(model)
    return model


def export_smoke_cpu(out_path) -> Path:
    import onnx

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build_smoke_cpu_model(), str(out_path))
    print(f'[export_onnx] smoke-dummy-cpu -> {out_path}')
    return out_path


# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------
def _set_metadata(model, **extra) -> None:
    """Ultralytics-style ``names`` metadata plus segmentation contract keys."""
    props = {'names': str(dict(enumerate(DET_NAMES))), 'seg_names': str({0: 'bg', 1: 'field', 2: 'line'}),
             'seg_stride': str(SEG_STRIDE), 'imgsz': str([INPUT_SIZE, INPUT_SIZE])}
    props.update({k: str(v) for k, v in extra.items()})
    existing = {p.key: p for p in model.metadata_props}
    for key, value in props.items():
        if key in existing:
            existing[key].value = value
        else:
            entry = model.metadata_props.add()
            entry.key, entry.value = key, value


def wrap_u8(src, dst, rotate_180: bool) -> Path:
    """Run ``scripts/make_u8_input_onnx.py`` (uint8 BGR input, optional GPU 180-degree flip)."""
    cmd = [sys.executable, str(MAKE_U8_SCRIPT), str(src), str(dst)]
    if rotate_180:
        cmd.append('--rotate-180')
    subprocess.run(cmd, check=True)
    return Path(dst)


def check_output_shapes(onnx_path) -> None:
    import onnx

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    shapes = {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in model.graph.output}
    expected = {'output0': [1, DET_CHANNELS, NUM_ANCHORS],
                'output1': [1, SEG_CLASSES, INPUT_SIZE // SEG_STRIDE, INPUT_SIZE // SEG_STRIDE]}
    if shapes != expected:
        raise RuntimeError(f'{onnx_path}: outputs {shapes} != {expected}')


# --------------------------------------------------------------------------------------
# Real dual-head export (torch + ultralytics)
# --------------------------------------------------------------------------------------
def _import_local():
    try:
        from . import model as model_mod
        from . import restore_onnx as restore_mod
    except ImportError:
        import model as model_mod
        import restore_onnx as restore_mod
    return model_mod, restore_mod


def load_seg_head(path):
    import torch

    model_mod, _ = _import_local()
    ckpt = torch.load(str(path), map_location='cpu', weights_only=False)
    state = ckpt['seg_head'] if isinstance(ckpt, dict) and 'seg_head' in ckpt else ckpt
    cfg = ckpt.get('seg_head_config', {}) if isinstance(ckpt, dict) else {}
    head = model_mod.P2FPNSegHead(**cfg)
    head.load_state_dict(state, strict=True)
    return head


def export_dual_head(out_path, *, onnx_src=DEFAULT_ONNX, seg_head_path: Optional[str] = None,
                     verify_image=None, seed: int = 0, smoke: Optional[str] = None) -> Path:
    """Export ``YOLO11nDualHead`` to static opset-17 ONNX and check output0 parity vs ``onnx_src``."""
    import torch

    model_mod, restore_mod = _import_local()
    det = restore_mod.restore_yolo11n_from_onnx(onnx_src, verify_image)
    if seg_head_path is not None:
        seg_head = load_seg_head(seg_head_path)
    else:
        torch.manual_seed(seed)
        seg_head = None  # randomly initialised (smoke-dummy-trt)
    dual = model_mod.YOLO11nDualHead(det, seg_head).freeze_detection()
    dual.eval()
    model_mod.set_detect_export(det, True)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.from_numpy(restore_mod.load_verify_input(verify_image))
    kwargs = dict(opset_version=EXPORT_OPSET, input_names=['images'], output_names=['output0', 'output1'],
                  do_constant_folding=True)
    if 'dynamo' in inspect.signature(torch.onnx.export).parameters:
        kwargs['dynamo'] = False  # TorchScript exporter: same path Ultralytics 8.4 uses
    with torch.no_grad():
        torch.onnx.export(dual, (dummy,), str(out_path), **kwargs)

    import onnx

    model = onnx.load(str(out_path))
    _set_metadata(model, **({'smoke': smoke} if smoke else {}), source_onnx=Path(onnx_src).name)
    onnx.save(model, str(out_path))
    check_output_shapes(out_path)

    # Mandatory output0 parity vs the source detector (ORT FP32, same real/textured input).
    x = dummy.numpy()
    reference = restore_mod.ort_run(onnx_src, x, 0)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_path), providers=['CPUExecutionProvider'])
    det_out, seg_out = sess.run(['output0', 'output1'], {'images': x})
    stats = restore_mod.assert_det_parity(reference, det_out, label=f'export({out_path.name}).output0')
    sums = seg_out.sum(axis=1)
    if not np.allclose(sums, 1.0, atol=1e-4):
        raise RuntimeError(f'output1 is not a softmax over dim=1 (sum range {sums.min()}..{sums.max()})')
    print(f'[export_onnx] {out_path}: output0 parity OK {stats}; output1 {list(seg_out.shape)}')
    return out_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--smoke-dummy-cpu', action='store_true', help='tiny Conv-only ONNX (no torch needed)')
    mode.add_argument('--smoke-dummy-trt', action='store_true', help='real dual head, untrained seg head')
    ap.add_argument('--out', required=True, help='output ONNX (float32 images [1,3,640,640])')
    ap.add_argument('--onnx', default=str(DEFAULT_ONNX), help='source td-perception-vio.onnx')
    ap.add_argument('--seg-head', default=None, help='trained seg head checkpoint (production mode)')
    ap.add_argument('--verify-image', default=None, help='real BGR frame for parity checks')
    ap.add_argument('--u8-out', default=None, help='also write a uint8-BGR-input wrapper via make_u8_input_onnx.py')
    ap.add_argument('--rotate-180', action='store_true', help='fuse GPU 180-degree flip into the --u8-out wrapper')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    if args.rotate_180 and not args.u8_out:
        ap.error('--rotate-180 requires --u8-out')

    if args.smoke_dummy_cpu:
        out = export_smoke_cpu(args.out)
    elif args.smoke_dummy_trt:
        out = export_dual_head(args.out, onnx_src=args.onnx, verify_image=args.verify_image, seed=args.seed,
                               smoke='trt')
    else:
        if not args.seg_head:
            ap.error('production export needs --seg-head (or pass --smoke-dummy-cpu / --smoke-dummy-trt)')
        out = export_dual_head(args.out, onnx_src=args.onnx, seg_head_path=args.seg_head,
                               verify_image=args.verify_image)
    if args.u8_out:
        wrap_u8(out, args.u8_out, args.rotate_180)
        check_output_shapes(args.u8_out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
