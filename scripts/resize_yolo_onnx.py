#!/usr/bin/env python3
"""Change the input size of a 640x640 YOLO11n ONNX export, without its .pt.

The weights stay as they are: only the shapes, anchor points and strides the
export fixed for 640x640 are replaced. Height and width are multiples of 32.

    python3 scripts/resize_yolo_onnx.py in.onnx out-448x544.onnx 448 544
"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper


def resize(model, h, w):
    if h % 32 or w % 32 or min(h, w) < 64:
        raise ValueError('height and width must be multiples of 32')
    graph, tensors = model.graph, {}
    for init in graph.initializer:
        tensors[init.name] = init
    for node in graph.node:
        if node.op_type == 'Constant':
            tensors[node.output[0]] = node.attribute[0].t
    grids = [(h // s, w // s, s) for s in (8, 16, 32)]
    n = sum(rows * cols for rows, cols, _ in grids)
    points = np.concatenate([
        np.stack(np.meshgrid(np.arange(cols) + 0.5, np.arange(rows) + 0.5)).reshape(2, -1)
        for rows, cols, _ in grids], 1).astype(np.float32)
    strides = np.concatenate([np.full(rows * cols, s, np.float32) for rows, cols, s in grids])
    shapes = {(1, 2, 128, 400): (1, 2, 128, h * w // 1024), (1, 128, 20, 20): (1, 128, h // 32, w // 32),
              (1, 4, 16, 8400): (1, 4, 16, n), (1, 4, 8400): (1, 4, n)}
    changed = 0
    for tensor in tensors.values():
        value = numpy_helper.to_array(tensor)
        if value.shape == (1, 2, 8400):
            new = points[None]
        elif value.shape == (1, 8400):
            new = strides[None]
        elif value.dtype == np.int64 and value.ndim == 1 and tuple(value.tolist()) in shapes:
            new = np.array(shapes[tuple(value.tolist())], np.int64)
        else:
            continue
        tensor.CopyFrom(numpy_helper.from_array(new, tensor.name))
        changed += 1
    if changed != 8:
        raise ValueError(f'not the expected 640x640 YOLO11n export: {changed} of 8 constants found')
    dims = graph.input[0].type.tensor_type.shape.dim
    dims[2].dim_value, dims[3].dim_value = h, w
    graph.output[0].type.tensor_type.shape.dim[2].dim_value = n
    del graph.value_info[:]
    for prop in model.metadata_props:
        if prop.key == 'imgsz':
            prop.value = str([h, w])
    onnx.checker.check_model(model)
    return model


if __name__ == '__main__':
    source, target, height, width = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    onnx.save(resize(onnx.load(source), height, width), target)
