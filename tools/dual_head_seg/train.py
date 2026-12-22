#!/usr/bin/env python3
"""v1 Stage-1 training: frozen td-perception-vio detector, train only ``P2FPNSegHead``.

Loss = weighted CE (``[0.5, 1.0, 5.0]``, ``ignore_index=255``) + soft Dice (ignore pixels
excluded), both evaluated at the full **640x640** label resolution after bilinearly
upsampling the stride-4 logits, so 1-2 px lines are never erased by label downsampling.

Example::

    python tools/dual_head_seg/train.py --data datasets/field_seg --val-fraction 0.1 \
        --epochs 40 --batch 16 --device cuda:0 --out runs/dual_head_seg

``--train-root`` / ``--val-root`` may be used instead of ``--data`` for explicit splits.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

try:
    from . import dataset as ds
    from .model import YOLO11nDualHead
    from .restore_onnx import DEFAULT_ONNX, restore_yolo11n_from_onnx
except ImportError:
    import dataset as ds
    from model import YOLO11nDualHead
    from restore_onnx import DEFAULT_ONNX, restore_yolo11n_from_onnx

SEG_CLASS_NAMES = ('bg', 'field', 'line')
IGNORE_INDEX = 255
DEFAULT_CE_WEIGHTS = (0.5, 1.0, 5.0)
LOSS_SIZE = (640, 640)


# --------------------------------------------------------------------------------------
# Loss & metrics
# --------------------------------------------------------------------------------------
def upsample_logits(logits: torch.Tensor, size: Sequence[int] = LOSS_SIZE) -> torch.Tensor:
    return F.interpolate(logits, size=(int(size[0]), int(size[1])), mode='bilinear', align_corners=False)


def soft_dice_loss(logits_full: torch.Tensor, target: torch.Tensor, ignore_index: int = IGNORE_INDEX,
                   eps: float = 1.0) -> torch.Tensor:
    """Multi-class soft Dice over valid (``target != ignore_index``) pixels only."""
    num_classes = logits_full.shape[1]
    valid = (target != ignore_index)
    probs = logits_full.softmax(dim=1) * valid.unsqueeze(1)
    onehot = F.one_hot(torch.where(valid, target, torch.zeros_like(target)), num_classes)
    onehot = onehot.permute(0, 3, 1, 2).to(probs.dtype) * valid.unsqueeze(1)
    dims = (0, 2, 3)
    inter = (probs * onehot).sum(dims)
    denom = probs.sum(dims) + onehot.sum(dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def seg_loss(logits: torch.Tensor, target: torch.Tensor, ce_weights: Sequence[float] = DEFAULT_CE_WEIGHTS,
             dice_weight: float = 1.0, ignore_index: int = IGNORE_INDEX) -> Dict[str, torch.Tensor]:
    """Weighted CE + soft Dice at ``target``'s resolution (640x640). Returns a dict with ``loss``."""
    full = upsample_logits(logits, target.shape[-2:])
    if not bool((target != ignore_index).any()):
        zero = full.sum() * 0.0  # keeps the graph alive, avoids CE NaN on all-ignore batches
        return {'loss': zero, 'ce': zero.detach(), 'dice': zero.detach()}
    weight = torch.as_tensor(ce_weights, dtype=full.dtype, device=full.device)
    ce = F.cross_entropy(full, target, weight=weight, ignore_index=ignore_index)
    dice = soft_dice_loss(full, target, ignore_index)
    return {'loss': ce + dice_weight * dice, 'ce': ce.detach(), 'dice': dice.detach()}


def update_confusion(confusion: torch.Tensor, logits: torch.Tensor, target: torch.Tensor,
                     ignore_index: int = IGNORE_INDEX) -> torch.Tensor:
    n = confusion.shape[0]
    pred = upsample_logits(logits, target.shape[-2:]).argmax(dim=1)
    valid = target != ignore_index
    idx = target[valid] * n + pred[valid]
    confusion += torch.bincount(idx, minlength=n * n).reshape(n, n).to(confusion.device)
    return confusion


def iou_from_confusion(confusion: torch.Tensor) -> np.ndarray:
    c = confusion.double().cpu().numpy()
    tp = np.diag(c)
    denom = c.sum(0) + c.sum(1) - tp
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(denom > 0, tp / denom, np.nan)


# --------------------------------------------------------------------------------------
# Model construction
# --------------------------------------------------------------------------------------
def load_detector(onnx_path: Optional[str], pt_path: Optional[str], verify_image: Optional[str]):
    if pt_path:
        from ultralytics import YOLO

        det = YOLO(pt_path).model.float().fuse(verbose=False).eval()
        for p in det.parameters():
            p.requires_grad_(False)
        return det
    return restore_yolo11n_from_onnx(onnx_path or DEFAULT_ONNX, verify_image)


def build_model(args) -> YOLO11nDualHead:
    det = load_detector(args.onnx, args.pt, args.verify_image)
    return YOLO11nDualHead(det).freeze_detection()


@torch.no_grad()
def evaluate(model: YOLO11nDualHead, loader, device, ce_weights, dice_weight) -> Dict[str, float]:
    model.eval()
    confusion = torch.zeros(3, 3, dtype=torch.int64, device=device)
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model.forward_seg_only(x)
        total += float(seg_loss(logits, y, ce_weights, dice_weight)['loss']) * x.shape[0]
        n += x.shape[0]
        update_confusion(confusion, logits, y)
    iou = iou_from_confusion(confusion)
    out = {f'iou_{name}': float(v) for name, v in zip(SEG_CLASS_NAMES, iou)}
    out['miou'] = float(np.nanmean(iou)) if not np.all(np.isnan(iou)) else float('nan')
    out['val_loss'] = total / max(n, 1)
    return out


def save_checkpoint(path: Path, model: YOLO11nDualHead, epoch: int, metrics: Dict[str, float], args) -> None:
    torch.save({
        'seg_head': model.seg_head.state_dict(),
        'seg_head_config': model.seg_head.config,
        'class_names': list(SEG_CLASS_NAMES),
        'epoch': epoch,
        'metrics': metrics,
        'source_onnx': str(args.onnx) if not args.pt else None,
        'source_pt': args.pt,
    }, str(path))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=None, help='root with images/ + masks/ (split by --val-fraction)')
    ap.add_argument('--train-root', default=None)
    ap.add_argument('--val-root', default=None)
    ap.add_argument('--val-fraction', type=float, default=0.1)
    ap.add_argument('--onnx', default=str(DEFAULT_ONNX), help='td-perception-vio.onnx to restore')
    ap.add_argument('--pt', default=None, help='use an Ultralytics .pt detector instead of --onnx')
    ap.add_argument('--verify-image', default=None, help='real frame for the restore parity check')
    ap.add_argument('--out', default='runs/dual_head_seg')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--warmup-epochs', type=float, default=1.0)
    ap.add_argument('--ce-weights', type=float, nargs=3, default=list(DEFAULT_CE_WEIGHTS))
    ap.add_argument('--dice-weight', type=float, default=1.0)
    ap.add_argument('--no-augment', action='store_true')
    ap.add_argument('--amp', action='store_true', help='CUDA autocast for the seg head')
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.train_root:
        train_pairs = ds.find_pairs(args.train_root)
        val_pairs = ds.find_pairs(args.val_root) if args.val_root else []
    elif args.data:
        train_pairs, val_pairs = ds.split_pairs(ds.find_pairs(args.data), args.val_fraction, args.seed)
    else:
        ap.error('pass --data or --train-root')
    print(f'[train] {len(train_pairs)} train / {len(val_pairs)} val pairs')

    device = torch.device(args.device)
    model = build_model(args).to(device)
    model.train()  # seg head -> train; frozen detector stays in eval()
    params = [p for p in model.seg_head.parameters() if p.requires_grad]
    assert not any(p.requires_grad for p in model.det_model.parameters()), 'detector must be frozen'
    print(f'[train] trainable seg-head params: {sum(p.numel() for p in params):,}')

    augment = None if args.no_augment else ds.AugmentConfig()
    train_set = ds.DualHeadSegDataset(train_pairs, augment=augment, seed=args.seed)
    loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                         pin_memory=device.type == 'cuda', drop_last=len(train_set) > args.batch,
                                         persistent_workers=args.workers > 0)
    val_loader = None
    if val_pairs:
        val_loader = torch.utils.data.DataLoader(ds.DualHeadSegDataset(val_pairs), batch_size=args.batch,
                                                 shuffle=False, num_workers=args.workers,
                                                 pin_memory=device.type == 'cuda')

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(loader))
    warmup = int(args.warmup_epochs * len(loader))

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = args.amp and device.type == 'cuda'
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    else:  # torch < 2.3
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running, steps = time.time(), 0.0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model.forward_seg_only(x)
            losses = seg_loss(logits.float(), y, args.ce_weights, args.dice_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(losses['loss']).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += float(losses['loss'])
            steps += 1
        metrics = {'epoch': epoch, 'train_loss': running / max(steps, 1), 'lr': opt.param_groups[0]['lr'],
                   'time_s': time.time() - t0}
        if val_loader is not None:
            metrics.update(evaluate(model, val_loader, device, args.ce_weights, args.dice_weight))
            score = metrics['miou']
        else:
            score = -metrics['train_loss']
        history.append(metrics)
        print('[train] ' + ' '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}'
                                    for k, v in metrics.items()))
        save_checkpoint(out_dir / 'last_seg_head.pt', model, epoch, metrics, args)
        if not math.isnan(score) and score > best:
            best = score
            save_checkpoint(out_dir / 'best_seg_head.pt', model, epoch, metrics, args)
            print(f'[train] new best ({score:.4f}) -> {out_dir / "best_seg_head.pt"}')
        (out_dir / 'history.json').write_text(json.dumps(history, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
