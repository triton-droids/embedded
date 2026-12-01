"""Build a NumPy-only phase-binned absolute joint-pose reference from walk_demo episodes.

Only active clocks and commands inside the inclusive forward-speed range contribute.
Every bin needs at least 20 ticks; q_std is the population standard deviation.
"""
import argparse
from pathlib import Path

import numpy as np


def _fill_sparse_bins(q_ref, q_std, pop_idx):
    """Fill sparse/empty bins by circular linear interpolation across neighboring populated bins."""
    bins = len(q_ref)
    for b in range(bins):
        if b in pop_idx:
            continue
        l_dist = min((b - p) % bins for p in pop_idx)
        r_dist = min((p - b) % bins for p in pop_idx)
        lb, rb = (b - l_dist) % bins, (b + r_dist) % bins
        w = l_dist / (l_dist + r_dist)
        q_ref[b] = (1.0 - w) * q_ref[lb] + w * q_ref[rb]
        q_std[b] = (1.0 - w) * q_std[lb] + w * q_std[rb]


def build_reference(data, bins=50, vx=(0.04, 0.12), out=None, *, min_count=20,
                    fill_sparse=False, stride=None, auto_stride=False):
    """Pool compatible episodes, returning (and optionally saving) the reference arrays."""
    if bins < 1 or not np.isfinite(vx).all() or len(vx) != 2 or vx[0] > vx[1]:
        raise ValueError('require bins >= 1 and a finite ordered vx range')
    if min_count < 1:
        raise ValueError('require min_count >= 1')
    if stride is not None and (not np.isfinite(stride) or stride <= 0):
        raise ValueError('require positive finite stride')
    paths = sorted({p.resolve() for directory in data for p in Path(directory).glob('*.npz')
                    if out is None or p.resolve() != Path(out).resolve()})
    if not paths:
        raise ValueError('no episode npz files found')
    meta, poses, indices, speeds = None, [], [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as ep:
            current = {key: ep[key].copy() for key in ('q_nominal', 'joint_names', 'period', 'stance')}
            if current['q_nominal'].shape != (18,) or current['joint_names'].shape != (18,):
                raise ValueError(f'{path}: expected 18 joints')
            if meta is None:
                meta = current
            elif any(not np.array_equal(meta[key], current[key]) for key in meta):
                raise ValueError(f'{path}: incompatible episode metadata')
            frame, cmd = ep['frame'], ep['command']
            if frame.ndim != 2 or frame.shape[1] != 42 or cmd.shape != (len(frame), 5):
                raise ValueError(f'{path}: expected frame (ticks, 42), command (ticks, 5)')
            keep = (np.abs(cmd[:, 3:5]).sum(axis=1) > 0.5) & (cmd[:, 0] >= vx[0]) & (cmd[:, 0] <= vx[1])
            phase = (np.arctan2(cmd[keep, 3].astype(float), cmd[keep, 4].astype(float)) / (2 * np.pi)) % 1
            q = frame[keep, 6:24].astype(float) + current['q_nominal']
            if not np.isfinite(q).all() or not np.isfinite(phase).all():
                raise ValueError(f'{path}: nonfinite selected data')
            poses.append(q)
            indices.append(np.floor(phase * bins).astype(int) % bins)
            speeds.append(cmd[keep, 0].astype(float))
    q, idx = np.concatenate(poses), np.concatenate(indices)
    count = np.bincount(idx, minlength=bins)
    if fill_sparse:
        pop_idx = set(np.flatnonzero(count >= min_count).tolist())
        if not pop_idx:
            raise ValueError(f'need at least one bin with >= {min_count} ticks; count={count.tolist()}')
        q_ref = np.zeros((bins, 18), dtype=float)
        q_std = np.zeros((bins, 18), dtype=float)
        for b in pop_idx:
            q_ref[b] = q[idx == b].mean(axis=0)
            q_std[b] = q[idx == b].std(axis=0)
        _fill_sparse_bins(q_ref, q_std, pop_idx)
    else:
        if np.any(count < min_count):
            raise ValueError(f'each bin needs >= {min_count} ticks; count={count.tolist()}')
        q_ref = np.stack([q[idx == b].mean(axis=0) for b in range(bins)])
        q_std = np.stack([q[idx == b].std(axis=0) for b in range(bins)])
    result = dict(phase=(np.arange(bins) + 0.5) / bins, q_ref=q_ref, q_std=q_std,
                  count=count, **meta, vx_range=np.asarray(vx, dtype=float))
    if stride is not None:
        result['stride'] = np.float64(stride)
    elif auto_stride:
        mean_vx = float(np.concatenate(speeds).mean())
        est = mean_vx * float(meta['period'])
        if not np.isfinite(est) or est <= 0:
            raise ValueError(f'auto_stride requires positive mean vx * period, got {est}')
        result['stride'] = np.float64(est)
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, action='append', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bins', type=int, default=50)
    parser.add_argument('--vx', type=float, nargs=2, default=(0.04, 0.12))
    parser.add_argument('--min-count', type=int, default=20)
    parser.add_argument('--fill-sparse', action='store_true')
    parser.add_argument('--stride', type=float, default=None)
    parser.add_argument('--auto-stride', action='store_true')
    args = parser.parse_args()
    try:
        ref = build_reference(args.data, args.bins, args.vx, args.out,
                              min_count=args.min_count, fill_sparse=args.fill_sparse,
                              stride=args.stride, auto_stride=args.auto_stride)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(f"bins={args.bins} total_ticks={ref['count'].sum()}"
          + (f" stride={float(ref['stride']):.4f}" if 'stride' in ref else ''))
    for name, span in zip(ref['joint_names'], np.ptp(ref['q_ref'], axis=0)):
        if 'shoulder' not in name and 'elbow' not in name:
            print(f'{name}: range={span:.6f} rad')


if __name__ == '__main__':
    main()
