#!/usr/bin/env python3
"""Prepend GPU preprocessing to a YOLO ONNX so TensorRT takes letterboxed BGR uint8 directly.

The new input is uint8 [1, H, W, 3] (OpenCV BGR, HWC). The added nodes reproduce
cv::dnn::blobFromImage(image, 1/255, swapRB=true): Cast -> Transpose to NCHW ->
Gather channels (B,G,R) -> (R,G,B) -> Mul 1/255.

With ``--rotate-180``, an additional GPU ``Slice`` (step -1 on H and W axes) is
fused into the preprocessing graph so upside-down cameras require zero CPU
``cv::rotate`` before TensorRT inference. Accepts either raw ``float32 [1,3,H,W]``
or already-wrapped ``uint8 [1,H,W,3]`` ONNX models.

Usage:
    make_u8_input_onnx.py IN.onnx OUT.onnx [--rotate-180]
"""
import argparse

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _add_rot180_slice(graph, in_name: str, out_name: str, h: int, w: int):
    graph.initializer.extend([
        numpy_helper.from_array(np.array([h - 1, w - 1], dtype=np.int64), 'pre_rot180_starts'),
        numpy_helper.from_array(np.array([-h - 1, -w - 1], dtype=np.int64), 'pre_rot180_ends'),
        numpy_helper.from_array(np.array([1, 2], dtype=np.int64), 'pre_rot180_axes'),
        numpy_helper.from_array(np.array([-1, -1], dtype=np.int64), 'pre_rot180_steps'),
    ])
    return helper.make_node(
        'Slice',
        [in_name, 'pre_rot180_starts', 'pre_rot180_ends', 'pre_rot180_axes', 'pre_rot180_steps'],
        [out_name],
        name='pre_rot180',
    )


def convert(src: str, dst: str, *, rotate_180: bool = False):
    model = onnx.load(src)
    graph = model.graph
    if len(graph.input) != 1:
        raise SystemExit('expected exactly one model input')
    old = graph.input[0]
    dims = [d.dim_value for d in old.type.tensor_type.shape.dim]
    elem_type = old.type.tensor_type.elem_type

    if elem_type == TensorProto.UINT8:
        if len(dims) != 4 or dims[0] != 1 or dims[3] != 3 or 0 in dims:
            raise SystemExit(f'expected static [1,H,W,3] uint8 input, got {dims}')
        _, h, w, _ = dims
        if not rotate_180:
            onnx.checker.check_model(model)
            onnx.save(model, dst)
            print(f'{dst}: already uint8 [1,{h},{w},3] (unchanged)')
            return
        if any(n.name == 'pre_rot180' for n in graph.node):
            raise SystemExit('model already contains pre_rot180 node')
        # Place Slice AFTER Cast (on FLOAT32 [1,H,W,3]) because TensorRT's ONNX
        # Slice importer rejects UINT8 inputs and fuses Cast+Slice+Transpose in Myelin.
        cast_idx = next((i for i, n in enumerate(graph.node) if n.op_type == 'Cast'), None)
        if cast_idx is None:
            raise SystemExit('expected a Cast node after uint8 input')
        cast_out = graph.node[cast_idx].output[0]
        flipped_name = 'pre_rot180_out'
        for node in graph.node[cast_idx + 1:]:
            for idx, inp in enumerate(node.input):
                if inp == cast_out:
                    node.input[idx] = flipped_name
        rot_node = _add_rot180_slice(graph, cast_out, flipped_name, h, w)
        nodes = list(graph.node[:cast_idx + 1]) + [rot_node] + list(graph.node[cast_idx + 1:])
        del graph.node[:]
        graph.node.extend(nodes)
        onnx.checker.check_model(model)
        onnx.save(model, dst)
        print(f'{dst}: input {old.name} uint8 [1,{h},{w},3] + GPU rotate_180')
        return

    if len(dims) != 4 or dims[0] != 1 or dims[1] != 3 or 0 in dims:
        raise SystemExit(f'expected static [1,3,H,W] input, got {dims}')
    if elem_type != TensorProto.FLOAT:
        raise SystemExit('expected a float32 or uint8 input')
    _, _, h, w = dims
    name = old.name
    graph.initializer.extend([
        numpy_helper.from_array(np.array([2, 1, 0], dtype=np.int64), 'pre_bgr_to_rgb'),
        numpy_helper.from_array(np.array(1.0 / 255.0, dtype=np.float32), 'pre_scale'),
    ])
    pre = [
        helper.make_node('Cast', ['images_bgr_u8'], ['pre_f32'], to=TensorProto.FLOAT, name='pre_cast'),
    ]
    trans_in = 'pre_f32'
    if rotate_180:
        pre.append(_add_rot180_slice(graph, 'pre_f32', 'pre_rot180_out', h, w))
        trans_in = 'pre_rot180_out'
    pre.extend([
        helper.make_node('Transpose', [trans_in], ['pre_nchw'], perm=[0, 3, 1, 2], name='pre_nchw'),
        helper.make_node('Gather', ['pre_nchw', 'pre_bgr_to_rgb'], ['pre_rgb'], axis=1, name='pre_rgb'),
        helper.make_node('Mul', ['pre_rgb', 'pre_scale'], [name], name='pre_scale'),
    ])
    nodes = pre + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    graph.input.remove(old)
    graph.input.insert(0, helper.make_tensor_value_info('images_bgr_u8', TensorProto.UINT8, [1, h, w, 3]))
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    tag = ' + GPU rotate_180' if rotate_180 else ''
    print(f'{dst}: input images_bgr_u8 uint8 [1,{h},{w},3]{tag} -> {name} float32 [1,3,{h},{w}]')


def main():
    parser = argparse.ArgumentParser(description='Prepend uint8 BGR (+ optional 180-deg flip) GPU preprocessing.')
    parser.add_argument('src', help='Input ONNX path')
    parser.add_argument('dst', help='Output ONNX path')
    parser.add_argument('--rotate-180', action='store_true', help='Fuse 180-degree H/W flip into GPU graph')
    args = parser.parse_args()
    convert(args.src, args.dst, rotate_180=args.rotate_180)


if __name__ == '__main__':
    main()
