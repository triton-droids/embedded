"""YOLO11n dual-head (Detect + P2-FPN field/line segmentation) training & export tools.

See docs/superpowers/specs/2026-12-21-yolo11n-dual-head-seg-design.md (Section 5.4).

Modules are written so that both ``python -m tools.dual_head_seg.<module>`` (from the
repository root) and ``python tools/dual_head_seg/<module>.py`` work. The pure
numpy/cv2/onnx parts (``dataset``, ``convert_masks``, ``export_onnx --smoke-dummy-cpu``)
never import ``torch`` at module import time.
"""

SEG_CLASS_NAMES = ('bg', 'field', 'line')
IGNORE_INDEX = 255
