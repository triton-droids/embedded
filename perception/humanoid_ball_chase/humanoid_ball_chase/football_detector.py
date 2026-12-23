"""YOLO11 football inference using the newer td_perception_camera model.

Only class 0 (ball) can supply a target. RGB-D frames and pixel outputs use the
same optical convention as humanoid_vision. No scene ground truth is consumed.

device='cpu' runs the ONNX with ONNX Runtime on one CPU thread. There the input
need not be 640x640 (scripts/resize_yolo_onnx.py), and with near_model_path a
second, smaller network searches only around the last ball; the whole image is
searched once a second, and at once when the ball is not found there.
device='gpu' runs <model>-fp16.engine next to the ONNX with TensorRT
(scripts/build_ball_chase_engines.sh builds it on the target Jetson). The
engine must have been built from this exact ONNX (SHA-256 in its .json record).
Pre- and post-processing are identical for both devices.
"""
import ast
import ctypes
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def engine_path(onnx_path):
    onnx_path = Path(onnx_path)
    return onnx_path.with_name(onnx_path.stem + '-fp16.engine')


def _import_tensorrt():
    """JetPack installs TensorRT's Python binding for the system interpreter only."""
    try:
        import tensorrt
        return tensorrt
    except ImportError:
        pass
    version = f'python{sys.version_info.major}.{sys.version_info.minor}'
    for root in (f'/usr/lib/{version}/dist-packages', '/usr/lib/python3/dist-packages'):
        init = Path(root) / 'tensorrt' / '__init__.py'
        if init.exists():
            spec = importlib.util.spec_from_file_location('tensorrt', init,
                                                          submodule_search_locations=[str(init.parent)])
            module = importlib.util.module_from_spec(spec)
            sys.modules['tensorrt'] = module
            spec.loader.exec_module(module)
            return module
    raise ImportError('TensorRT Python binding not found; install python3-libnvinfer (JetPack)')


class _CudaRuntime:
    """The few CUDA runtime calls needed, via ctypes (no pycuda/cuda-python on JetPack)."""

    H2D, D2H = 1, 2
    SCHEDULE_BLOCKING_SYNC = 0x04   # cudaDeviceScheduleBlockingSync
    CAPTURE_THREAD_LOCAL = 1        # cudaStreamCaptureModeThreadLocal

    def __init__(self):
        for name in ('libcudart.so', 'libcudart.so.12', '/usr/local/cuda/lib64/libcudart.so'):
            try:
                self.lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        else:
            raise OSError('libcudart not found')
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaMallocHost.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                             ctypes.c_int, ctypes.c_void_p]
        self.lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.lib.cudaSetDeviceFlags.argtypes = [ctypes.c_uint]
        self.lib.cudaGetErrorString.restype = ctypes.c_char_p
        self.blocking_sync = self._request_blocking_sync()

    def _request_blocking_sync(self):
        """Make cudaStreamSynchronize sleep instead of spinning on a CPU core.

        With one CUDA context and six cores the default (auto) scheduling spins,
        so the inference thread held a core for the whole GPU run (about 10% of
        a core at 30 Hz on the Jetson, evaluation/bt_jetson round 7). Only takes
        effect before this process creates its CUDA context; otherwise the
        default stays. HUMANOID_CUDA_BLOCKING_SYNC=0 keeps the default.
        """
        if os.environ.get('HUMANOID_CUDA_BLOCKING_SYNC', '1') == '0':
            return False
        return self.lib.cudaSetDeviceFlags(self.SCHEDULE_BLOCKING_SYNC) == 0

    def check(self, code, what):
        if code != 0:
            raise RuntimeError(f'{what} failed: {self.lib.cudaGetErrorString(code).decode()}')

    def device(self, nbytes):
        p = ctypes.c_void_p()
        self.check(self.lib.cudaMalloc(ctypes.byref(p), nbytes), 'cudaMalloc')
        return p

    def pinned(self, shape):
        p = ctypes.c_void_p()
        nbytes = int(np.prod(shape)) * 4
        self.check(self.lib.cudaMallocHost(ctypes.byref(p), nbytes), 'cudaMallocHost')
        array = np.ctypeslib.as_array(ctypes.cast(p, ctypes.POINTER(ctypes.c_float)), shape=tuple(shape))
        return p, array

    def stream(self):
        s = ctypes.c_void_p()
        self.check(self.lib.cudaStreamCreate(ctypes.byref(s)), 'cudaStreamCreate')
        return s

    def copy(self, dst, src, nbytes, kind, stream):
        self.check(self.lib.cudaMemcpyAsync(dst, src, nbytes, kind, stream), 'cudaMemcpyAsync')

    def sync(self, stream):
        self.check(self.lib.cudaStreamSynchronize(stream), 'cudaStreamSynchronize')

    def capture_graph(self, stream, enqueue):
        """Record what enqueue() puts on stream into an executable CUDA graph.

        Returns the graph exec handle, or None when this CUDA runtime cannot
        (the caller then keeps launching kernels one by one)."""
        lib = self.lib
        try:
            lib.cudaStreamBeginCapture.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.cudaStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            lib.cudaGraphInstantiate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                                                 ctypes.c_ulonglong]
            lib.cudaGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            lib.cudaGraphDestroy.argtypes = [ctypes.c_void_p]
        except AttributeError:
            return None
        graph, graph_exec = ctypes.c_void_p(), ctypes.c_void_p()
        if lib.cudaStreamBeginCapture(stream, self.CAPTURE_THREAD_LOCAL) != 0:
            return None
        ok = False
        try:
            ok = bool(enqueue())
        finally:
            ended = lib.cudaStreamEndCapture(stream, ctypes.byref(graph)) == 0
        if not (ok and ended and graph.value):
            return None
        status = lib.cudaGraphInstantiate(ctypes.byref(graph_exec), graph, 0)
        lib.cudaGraphDestroy(graph)
        return graph_exec if status == 0 else None

    def launch_graph(self, graph_exec, stream):
        self.check(self.lib.cudaGraphLaunch(graph_exec, stream), 'cudaGraphLaunch')


class _TensorRTRunner:
    """One FP16 engine, float32 I/O, pinned host buffers, one stream. Not thread-safe."""

    def __init__(self, engine_file, onnx_file, input_shape, output_shape):
        record = Path(str(engine_file) + '.json')
        if not Path(engine_file).exists() or not record.exists():
            raise FileNotFoundError(
                f'No TensorRT engine {engine_file}; build it on this device with '
                f'scripts/build_ball_chase_engines.sh {Path(onnx_file).stem}')
        sha = hashlib.sha256(Path(onnx_file).read_bytes()).hexdigest()
        if json.loads(record.read_text()).get('onnx_sha256') != sha:
            raise ValueError(f'{engine_file} was built from a different ONNX; rebuild it with '
                             f'scripts/build_ball_chase_engines.sh {Path(onnx_file).stem}')
        trt = _import_tensorrt()
        self.cuda = _CudaRuntime()   # before TensorRT creates the CUDA context (blocking sync)
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_file).read_bytes())
        if self.engine is None:
            raise RuntimeError(f'Could not deserialize {engine_file} (other device or TensorRT version?)')
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError('Expected one input and one output tensor')
        self.input_name, self.output_name = inputs[0], outputs[0]
        for name, shape in ((self.input_name, input_shape), (self.output_name, output_shape)):
            if list(self.engine.get_tensor_shape(name)) != list(shape):
                raise ValueError(f'Engine tensor {name} shape {list(self.engine.get_tensor_shape(name))} != ONNX {shape}')
            if self.engine.get_tensor_dtype(name) != trt.DataType.FLOAT:
                raise ValueError(f'Engine tensor {name} is not float32')
        self.in_bytes = int(np.prod(input_shape)) * 4
        self.out_bytes = int(np.prod(output_shape)) * 4
        self.d_in, self.d_out = self.cuda.device(self.in_bytes), self.cuda.device(self.out_bytes)
        self.h_in_ptr, self.h_in = self.cuda.pinned(input_shape)
        self.h_out_ptr, self.h_out = self.cuda.pinned(output_shape)
        self.stream = self.cuda.stream()
        self.context.set_tensor_address(self.input_name, self.d_in.value)
        self.context.set_tensor_address(self.output_name, self.d_out.value)
        self.graph = None
        if os.environ.get('HUMANOID_TRT_CUDA_GRAPH', '1') != '0':
            self.graph = self._capture_graph()

    def _capture_graph(self):
        """Replay the engine as one CUDA graph instead of launching its kernels one
        by one. execute_async_v3 costs ~4 ms of CPU per frame on the Jetson (one
        launch per layer), the graph launch a small fraction of that. Shapes and
        buffer addresses are fixed, so one capture stays valid. Any failure keeps
        the plain path; HUMANOID_TRT_CUDA_GRAPH=0 disables the graph."""
        try:
            # TensorRT needs one ordinary enqueue (lazy set-up) before a capture.
            if not self.context.execute_async_v3(self.stream.value):
                return None
            self.cuda.sync(self.stream)
            return self.cuda.capture_graph(self.stream, lambda: self.context.execute_async_v3(self.stream.value))
        except Exception:
            return None

    def run(self, tensor):
        np.copyto(self.h_in, tensor)
        return self._execute()

    def run_image(self, image):
        """Run on one HxWx3 uint8 image of the input size: x / 255 in float32,
        written in NCHW order straight into the pinned input buffer (one pass,
        no full-size temporaries; same values as the float32 tensor path)."""
        for plane, out in zip(cv2.split(image), self.h_in[0]):   # contiguous planes: ~3x faster
            np.divide(plane, np.float32(255), out=out, dtype=np.float32)
        return self._execute()

    def _execute(self, use_graph=True):
        self.cuda.copy(self.d_in, self.h_in_ptr, self.in_bytes, _CudaRuntime.H2D, self.stream)
        if use_graph and self.graph is not None:
            self.cuda.launch_graph(self.graph, self.stream)
        elif not self.context.execute_async_v3(self.stream.value):
            raise RuntimeError('TensorRT execution failed')
        self.cuda.copy(self.h_out_ptr, self.d_out, self.out_bytes, _CudaRuntime.D2H, self.stream)
        self.cuda.sync(self.stream)
        return self.h_out.copy()


class FootballDetector:
    # Searching near the last ball (near_model_path, CPU only): how old that ball may be, how
    # often the whole image is searched all the same, and its largest width in the crop.
    NEAR_MAX_AGE_S = 1.0
    FULL_EVERY_S = 1.0
    NEAR_MAX_BOX = 0.5

    def __init__(self, model_path=None, confidence=0.30, device='cpu',
                 mono_size_cfg=None, ball_radius_m=None, near_model_path=None,
                 clock=time.monotonic):
        cv2.setNumThreads(1)
        from .assets import assets_directory
        if not 0.0 < confidence <= 1.0:
            raise ValueError('confidence must be in (0, 1]')
        path=Path(model_path or 'td-perception.onnx')
        if path.name == str(path):  # a bare file name is a bundled model
            path=assets_directory()/path
        if device not in ('cpu', 'gpu', 'auto'):
            raise ValueError("device must be 'cpu', 'gpu', or 'auto'")
        import onnxruntime as ort
        options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        model_input=self.session.get_inputs()[0]
        shape=model_input.shape
        if (len(shape) != 4 or shape[:2] != [1,3] or any(not isinstance(n, int) or n % 32 for n in shape[2:])
                or (device == 'gpu' and shape[2:] != [640,640])):
            raise ValueError('Expected a YOLO11 RGB input of 640x640 or, on the CPU, multiples of 32')
        self.input_hw=tuple(shape[2:])
        names=ast.literal_eval(self.session.get_modelmeta().custom_metadata_map['names'])
        if names.get(0)!='ball':raise ValueError('Model class 0 is not ball')
        self.input_name=model_input.name
        self.device=device
        self.engine_path=None
        self.fallback_reason=None
        if device == 'gpu':
            self.engine_path=engine_path(path)
            self._runner=_TensorRTRunner(self.engine_path, path, model_input.shape,
                                         self.session.get_outputs()[0].shape)
            self.session=None   # metadata only; inference runs in TensorRT
        elif device == 'auto':
            candidate=engine_path(path)
            try:
                self._runner=_TensorRTRunner(candidate, path, model_input.shape,
                                             self.session.get_outputs()[0].shape)
                self.device='gpu'
                self.engine_path=candidate
                self.session=None
            except Exception as exc:
                self.device='cpu'
                self.engine_path=None
                self.fallback_reason=f'{type(exc).__name__}: {exc}'
        self._near_session=None
        if near_model_path and self.device == 'cpu':
            near=Path(near_model_path)
            if near.name == str(near):
                near=assets_directory()/near
            self._near_session=ort.InferenceSession(str(near),sess_options=options,providers=['CPUExecutionProvider'])
            self._near_hw=tuple(self._near_session.get_inputs()[0].shape[2:])
        self._clock=clock
        self._last_box=None   # (time, u, v, bw, bh) of the last ball
        self._full_at=-math.inf
        self.last_search='full'
        self.confidence=float(confidence)
        self.last_confidence=0.0
        self.last_partial=False
        self.last_depth_source='stereo'
        self.last_depth_is_center=False
        self.last_depth_sigma_m=None
        self._mono_cfg=mono_size_cfg
        self._ball_radius_m=ball_radius_m
        self._scale_calibrator=None
        if mono_size_cfg is not None and getattr(mono_size_cfg, 'auto_calibrate_scale', False):
            from .depth_projection import OnlineBoxScaleCalibrator
            self._scale_calibrator=OnlineBoxScaleCalibrator(initial_scale=mono_size_cfg.box_scale)

    def _infer(self, tensor):
        if self.device == 'gpu':
            return self._runner.run(tensor)
        return self.session.run(None,{self.input_name:tensor})[0]

    def _infer_image(self, image):
        """Inference on the letterboxed uint8 image of the input size."""
        if self.device == 'gpu':
            return self._runner.run_image(image)
        tensor=np.ascontiguousarray(image.transpose(2,0,1)[None],dtype=np.float32)/255
        return self._infer(tensor)

    def _detect_near(self, rgb):
        """Boxes around the last ball, or None: search the whole image.

        The crop is enlarged as the whole image is: unscaled, the K1 model scored a near ball 0.42
        instead of 0.92, below a loop of cable.
        """
        now = self._clock()
        if (self._near_session is None or self._last_box is None
                or now - self._last_box[0] > self.NEAR_MAX_AGE_S
                or now - self._full_at >= self.FULL_EVERY_S):
            return None
        _, u, v, bw, bh = self._last_box
        h, w = rgb.shape[:2]
        scale = min(self.input_hw[1] / w, self.input_hw[0] / h)
        ch, cw = min(round(self._near_hw[0] / scale), h), min(round(self._near_hw[1] / scale), w)
        if bw > self.NEAR_MAX_BOX * cw or bh > self.NEAR_MAX_BOX * ch:
            return None
        x0 = min(max(round(u - cw / 2), 0), w - cw)
        y0 = min(max(round(v - ch / 2), 0), h - ch)
        boxes = []
        for sc, cu, cv, bw, bh in self._detect_boxes(rgb[y0:y0 + ch, x0:x0 + cw], self._near_session, self._near_hw):
            # Cut by the crop, not by the image: its size and centre are wrong.
            if ((x0 > 0 and cu - bw / 2 < 2) or (x0 + cw < w and cu + bw / 2 > cw - 2)
                    or (y0 > 0 and cv - bh / 2 < 2) or (y0 + ch < h and cv + bh / 2 > ch - 2)):
                continue
            boxes.append((sc, cu + x0, cv + y0, bw, bh))
        return boxes or None

    def _detect_boxes(self, image_bgr_or_rgb, session=None, input_hw=None):
        h, w = image_bgr_or_rgb.shape[:2]
        ih, iw = input_hw or self.input_hw
        scale = min(iw / w, ih / h)
        nw, nh = round(w * scale), round(h * scale)
        left, top = (iw - nw) // 2, (ih - nh) // 2
        image = np.full((ih, iw, 3), 114, np.uint8)
        image[top:top + nh, left:left + nw] = (
            image_bgr_or_rgb if (nh, nw) == (h, w) else cv2.resize(image_bgr_or_rgb, (nw, nh)))
        if session is None:
            prediction = self._infer_image(image)[0].T
        else:
            tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32) / 255
            prediction = session.run(None, {session.get_inputs()[0].name: tensor})[0][0].T
        scores = prediction[:, 4:]
        keep = (scores.argmax(axis=1) == 0) & (scores[:, 0] >= self.confidence)
        rows = prediction[keep]
        conf = scores[keep, 0]
        if not len(rows):
            return []
        boxes = []
        for cx, cy, bw, bh in rows[:, :4]:
            boxes.append([
                (float(cx - bw / 2) - left) / scale,
                (float(cy - bh / 2) - top) / scale,
                float(bw) / scale,
                float(bh) / scale,
            ])
        selected = cv2.dnn.NMSBoxes(boxes, conf.tolist(), self.confidence, .45)
        out = []
        for idx in np.asarray(selected).reshape(-1):
            x, y, bw, bh = boxes[int(idx)]
            out.append((float(conf[int(idx)]), x + bw / 2.0, y + bh / 2.0, bw, bh))
        return out

    def detect(self, rgb, depth_m, k, depth_cal=None, roi_hint_uv=None,
               roi_zoom_enable=False, roi_zoom_scale=2.0, mono_size_cfg=None):
        self.last_confidence = 0.0
        self.last_partial = False
        self.last_depth_source = 'stereo'
        self.last_depth_is_center = False
        self.last_depth_sigma_m = None
        h, w = rgb.shape[:2]
        active_mono = mono_size_cfg if mono_size_cfg is not None else self._mono_cfg
        if depth_cal is None and (depth_m is None or depth_m.shape != (h, w)) and not (active_mono is not None and active_mono.enabled):
            return None
        from .roi_zoom import DetectionBox, compute_roi_window, crop_box_to_image, merge_detections_nms
        found = self._detect_near(rgb)
        self.last_search = 'near' if found else 'full'
        if not found:
            self._full_at = self._clock()
            found = self._detect_boxes(rgb)
        if found:
            self._last_box = (self._clock(), *found[0][1:])
        else:
            self._last_box = None
        global_boxes = [
            DetectionBox(class_id='0', score=sc, u=cu, v=cv, bw=bw, bh=bh)
            for sc, cu, cv, bw, bh in found
        ]
        roi_boxes = []
        if roi_zoom_enable and w >= 160 and h >= 120:
            roi = compute_roi_window(w, h, prior_uv=roi_hint_uv, zoom_scale=roi_zoom_scale)
            crop = rgb[roi.y:roi.y + roi.height, roi.x:roi.x + roi.width]
            for sc, uc, vc, bwc, bhc in self._detect_boxes(crop):
                u_f, v_f, bw_f, bh_f = crop_box_to_image(uc, vc, bwc, bhc, roi, w, h)
                roi_boxes.append(DetectionBox(class_id='0', score=sc, u=u_f, v=v_f, bw=bw_f, bh=bh_f))
        merged = merge_detections_nms(global_boxes, roi_boxes, iou_threshold=0.45) if roi_boxes else global_boxes
        if not merged:
            return None
        mat = np.asarray(k).reshape(3, 3)
        if not np.isfinite(mat).all() or min(mat[0, 0], mat[1, 1]) <= 0:
            return None
        for det in merged:
            if active_mono is not None and active_mono.enabled:
                from .depth_projection import point_from_color_box_fused
                fused_out = point_from_color_box_fused(
                    det.u, det.v, det.bw, det.bh, depth_m, mat, w, h,
                    depth_cal=depth_cal,
                    mono_cfg=active_mono,
                    calibrator=self._scale_calibrator,
                    ball_radius_m=self._ball_radius_m,
                )
                if fused_out is None:
                    continue
                point, fusion = fused_out
                partial, _, _ = box_truncation_info(det.u, det.v, det.bw, det.bh, w, h)
                self.last_confidence = float(det.score)
                self.last_partial = bool(partial)
                self.last_depth_source = fusion.source
                self.last_depth_is_center = bool(fusion.is_center)
                self.last_depth_sigma_m = float(fusion.sigma_m)
                return point
            point = point_from_box(det.u, det.v, det.bw, det.bh, depth_m, mat, depth_cal=depth_cal)
            if point is None:
                continue
            partial, _, _ = box_truncation_info(det.u, det.v, det.bw, det.bh, w, h)
            self.last_confidence = float(det.score)
            self.last_partial = bool(partial)
            self.last_depth_source = 'stereo'
            self.last_depth_is_center = False
            self.last_depth_sigma_m = None
            return point
        return None


def box_truncation_info(u, v, bw, bh, width, height, margin_px=4.0, aspect_tol=0.28):
    """Detect border-truncated or occluded boxes and recover geometric center ray for single-edge clips.

    Returns ``(is_partial, u_ray, v_ray)``.  When a circular ball is clipped on exactly one image
    border (e.g. bottom edge near the feet), the unclipped orthogonal box span approximates its true
    diameter and shifts the projection ray back toward the occluded center.
    """
    u, v, bw, bh = float(u), float(v), float(bw), float(bh)
    u_ray, v_ray = u, v
    if not np.isfinite([u, v, bw, bh]).all() or bw <= 0.0 or bh <= 0.0:
        return True, u_ray, v_ray
    left, right = u - 0.5 * bw, u + 0.5 * bw
    top, bottom = v - 0.5 * bh, v + 0.5 * bh
    touch_left = left <= margin_px
    touch_right = right >= width - margin_px
    touch_top = top <= margin_px
    touch_bottom = bottom >= height - margin_px
    aspect_bad = (min(bw, bh) / max(bw, bh)) < (1.0 - aspect_tol)
    is_partial = touch_left or touch_right or touch_top or touch_bottom or aspect_bad

    # Single-edge border clip: reconstruct true center along the clipped axis from the unclipped span.
    if touch_bottom and not (touch_top or touch_left or touch_right) and bw > bh * 1.1:
        v_ray = top + 0.5 * bw
    elif touch_top and not (touch_bottom or touch_left or touch_right) and bw > bh * 1.1:
        v_ray = bottom - 0.5 * bw
    elif touch_left and not (touch_right or touch_top or touch_bottom) and bh > bw * 1.1:
        u_ray = right - 0.5 * bh
    elif touch_right and not (touch_left or touch_top or touch_bottom) and bh > bw * 1.1:
        u_ray = left + 0.5 * bh
    return is_partial, float(u_ray), float(v_ray)


def point_from_box(u, v, bw, bh, depth_m, k, depth_cal=None, mono_size_cfg=None,
                   image_size=None, calibrator=None, ball_radius_m=None):
    """(u, v, x, y, z) in camera optical axes from a box center and depth image.

    When ``mono_size_cfg`` (a ``MonocularDepthConfig`` with ``enabled=True``) is
    provided, fuses stereo depth with known-diameter apparent pixel size beyond
    ``stereo_fuse_min_m`` and falls back to monocular size on stereo dropouts or
    beyond ``stereo_max_m``.

    When ``depth_cal`` (a ``DepthColorCalibration``) is provided and unaligned,
    projects native depth pixels locally into the color box ROI instead of
    assuming pixel-aligned depth. Otherwise uses the median of valid depth
    (0.1-10 m) in a window of 20 % of the smaller box side around the center.
    """
    if mono_size_cfg is not None and mono_size_cfg.enabled:
        from .depth_projection import point_from_color_box_fused
        if image_size is not None:
            w, h = int(image_size[0]), int(image_size[1])
        elif depth_cal is not None:
            w, h = int(depth_cal.color_width), int(depth_cal.color_height)
        else:
            h, w = depth_m.shape[:2]
        fused_out = point_from_color_box_fused(
            u, v, bw, bh, depth_m, k, w, h,
            depth_cal=depth_cal,
            mono_cfg=mono_size_cfg,
            calibrator=calibrator,
            ball_radius_m=ball_radius_m,
        )
        return None if fused_out is None else fused_out[0]
    if depth_cal is not None and not depth_cal.is_aligned:
        from .depth_projection import point_from_color_box_native_depth
        return point_from_color_box_native_depth(u, v, bw, bh, depth_m, depth_cal)
    h, w = depth_m.shape
    if not (0 <= u < w and 0 <= v < h):
        return None
    mat = np.asarray(k, dtype=float).reshape(3, 3)
    if not np.isfinite(mat).all() or min(mat[0, 0], mat[1, 1]) <= 0:
        return None
    radius = max(1, int(min(bw, bh) * .20))
    x0, x1 = max(0, int(u) - radius), min(w, int(u) + radius + 1)
    y0, y1 = max(0, int(v) - radius), min(h, int(v) + radius + 1)
    samples = depth_m[y0:y1, x0:x1]
    samples = samples[np.isfinite(samples) & (samples > .1) & (samples < 10)]
    if len(samples) < 5:
        return None
    z = float(np.median(samples))
    _, u_ray, v_ray = box_truncation_info(u, v, bw, bh, w, h)
    return float(u), float(v), (u_ray - mat[0, 2]) * z / mat[0, 0], (v_ray - mat[1, 2]) * z / mat[1, 1], z
