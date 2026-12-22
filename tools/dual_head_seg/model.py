"""YOLO11n dual-head model: frozen Ultralytics detector + lightweight P2-FPN seg head.

Spec Section 5.1::

    P3/P4/P5 --1x1 lateral (-> fpn_dim)--> bilinear up to P3 (80x80) --> sum
             --3x3 Conv-BN-SiLU (fpn_dim -> out_dim) @ 80x80 --> bilinear x2 (160x160)
    P2       --1x1 lateral (c2 -> out_dim) @ 160x160 --------------------> sum
             --depthwise-separable 3x3 Conv-BN-SiLU (out_dim) @ 160x160
             --1x1 classifier (out_dim -> num_classes) @ 160x160         = seg logits

Every resize uses ``mode='bilinear', align_corners=False`` (TensorRT / ORT ``Resize``
``half_pixel`` semantics, identical across exporters).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SEG_NUM_CLASSES = 3
P2_LAYER_INDEX = 2  # YOLO11 backbone layer 2: C3k2, stride 4 (160x160 @ 640 input), 64 ch for 'n'


def _upsample(x: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    return F.interpolate(x, size=(int(size[0]), int(size[1])), mode='bilinear', align_corners=False)


class ConvBNSiLU(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, k: int = 3, groups: int = 1):
        super().__init__(
            nn.Conv2d(c_in, c_out, k, 1, k // 2, groups=groups, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )


class P2FPNSegHead(nn.Module):
    """True stride-4 P2-skip FPN semantic head (~50k params for YOLO11n widths)."""

    def __init__(self, c2: int = 64, c3: int = 64, c4: int = 128, c5: int = 256,
                 fpn_dim: int = 64, out_dim: int = 32, num_classes: int = SEG_NUM_CLASSES):
        super().__init__()
        self.config = dict(c2=c2, c3=c3, c4=c4, c5=c5, fpn_dim=fpn_dim, out_dim=out_dim,
                           num_classes=num_classes)
        self.lat3 = nn.Conv2d(c3, fpn_dim, 1)
        self.lat4 = nn.Conv2d(c4, fpn_dim, 1)
        self.lat5 = nn.Conv2d(c5, fpn_dim, 1)
        self.fpn_out = ConvBNSiLU(fpn_dim, out_dim, 3)
        self.lat2 = nn.Conv2d(c2, out_dim, 1)
        self.refine = nn.Sequential(
            ConvBNSiLU(out_dim, out_dim, 3, groups=out_dim),  # depthwise 3x3
            ConvBNSiLU(out_dim, out_dim, 1),                  # pointwise 1x1
        )
        self.classifier = nn.Conv2d(out_dim, num_classes, 1)

    def forward(self, p2: torch.Tensor, p3: torch.Tensor, p4: torch.Tensor, p5: torch.Tensor) -> torch.Tensor:
        size3 = p3.shape[-2:]
        x = self.lat3(p3) + _upsample(self.lat4(p4), size3) + _upsample(self.lat5(p5), size3)
        x = self.fpn_out(x)
        x = _upsample(x, p2.shape[-2:]) + self.lat2(p2)
        x = self.refine(x)
        return self.classifier(x)


class YOLO11nDualHead(nn.Module):
    """Wrap an Ultralytics ``DetectionModel`` (fused, restored) with a P2-FPN seg head.

    * ``forward_seg_only(x)`` - Stage-1 training: trunk under ``no_grad``, Detect never run,
      returns raw ``seg_logits [B, 3, H/4, W/4]``.
    * ``forward(x)``          - eval/export: ``(det_out [B, 4+nc, A], softmax(seg_logits))``.
    """

    def __init__(self, det_model: nn.Module, seg_head: Optional[P2FPNSegHead] = None,
                 p2_index: int = P2_LAYER_INDEX, num_classes: int = SEG_NUM_CLASSES):
        super().__init__()
        self.det_model = det_model
        layers = det_model.model
        head = layers[-1]
        if not isinstance(head.f, (list, tuple)) or len(head.f) != 3:
            raise ValueError(f'expected a 3-scale Detect head, got f={head.f!r}')
        self.feat_indices: Tuple[int, int, int] = tuple(int(i) for i in head.f)  # (P3, P4, P5)
        self.p2_index = int(p2_index)
        if not 0 <= self.p2_index < len(layers) - 1:
            raise ValueError(f'p2_index {p2_index} out of range')
        self._keep = set(self.feat_indices) | {self.p2_index} | set(getattr(det_model, 'save', []))
        self._det_frozen = False
        if seg_head is None:
            c2, c3, c4, c5 = self.infer_channels()
            seg_head = P2FPNSegHead(c2=c2, c3=c3, c4=c4, c5=c5, num_classes=num_classes)
        self.seg_head = seg_head

    # ----------------------------------------------------------------- trunk / taps
    @property
    def detect(self) -> nn.Module:
        return self.det_model.model[-1]

    def _run_trunk(self, x: torch.Tensor) -> List[Optional[torch.Tensor]]:
        """Replicates ``BaseModel._predict_once`` for every layer except Detect."""
        y: List[Optional[torch.Tensor]] = []
        for m in self.det_model.model[:-1]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self._keep else None)
        return y

    def _taps(self, y) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        return y[self.p2_index], [y[i] for i in self.feat_indices]

    @torch.no_grad()
    def infer_channels(self, size: int = 64) -> Tuple[int, int, int, int]:
        p = next(self.det_model.parameters())
        was_training = self.det_model.training
        self.det_model.eval()
        y = self._run_trunk(torch.zeros(1, 3, size, size, device=p.device, dtype=p.dtype))
        self.det_model.train(was_training and not self._det_frozen)
        p2, (p3, p4, p5) = self._taps(y)
        return p2.shape[1], p3.shape[1], p4.shape[1], p5.shape[1]

    # ----------------------------------------------------------------- freezing
    def freeze_detection(self) -> 'YOLO11nDualHead':
        self.det_model.requires_grad_(False)
        self.det_model.eval()
        self._det_frozen = True
        return self

    def train(self, mode: bool = True) -> 'YOLO11nDualHead':
        super().train(mode)
        if self._det_frozen:
            self.det_model.eval()  # frozen detector never re-enters train mode
        return self

    # ----------------------------------------------------------------- forwards
    def forward_seg_only(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            p2, (p3, p4, p5) = self._taps(self._run_trunk(x))
        return self.seg_head(p2, p3, p4, p5)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y = self._run_trunk(x)
        p2, feats = self._taps(y)
        det = self.detect(feats)
        if isinstance(det, (tuple, list)):  # non-export Detect returns (y, raw_feats)
            det = det[0]
        seg = F.softmax(self.seg_head(p2, *feats), dim=1)
        return det, seg


def set_detect_export(det_model: nn.Module, export: bool = True) -> None:
    """Put the Ultralytics Detect head into static ONNX-export mode (single tensor output)."""
    head = det_model.model[-1]
    head.export = export
    if hasattr(head, 'format'):
        head.format = 'onnx' if export else None
    if hasattr(head, 'dynamic'):
        head.dynamic = False
