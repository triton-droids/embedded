#!/usr/bin/env python3
"""Top-down view of a field_trial.sh run: truth, VIO alone and field_localizer, on the field.

  PYTHONPATH=humanoid_universal/perception/humanoid_localization python3 render_topdown.py RUN_DIR [OUT.mp4] [--speed 4] [--title T]

Reads RUN_DIR/field_errors.csv (field frame) and RUN_DIR/vio_errors.csv (sim world,
converted with the scene:=field placement: centre mark at world (0, 2), field +x
along world +y). Writes OUT.mp4 (default RUN_DIR/topdown.mp4) and RUN_DIR/errors.png.
"""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
import numpy as np  # noqa: E402

from humanoid_localization.field_model import load_field  # noqa: E402

FIELD_ORIGIN_WORLD = np.array([0.0, 2.0])
FIELD_X_AXIS_WORLD = math.pi / 2


def world_to_field(xy):
    c, s = math.cos(-FIELD_X_AXIS_WORLD), math.sin(-FIELD_X_AXIS_WORLD)
    d = np.asarray(xy) - FIELD_ORIGIN_WORLD
    return np.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]], axis=1)


def load(path):
    a = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    return a[:, 0], a[:, 1:3], a[:, 3:5], a[:, 5], a[:, 6]


def draw_field(ax, field):
    for (a, b) in field.segments:
        ax.plot([a[0], b[0]], [a[1], b[1]], color='white', lw=1.2, zorder=1)
    t = np.linspace(0, 2 * np.pi, 100)
    r = field.dims.centre_circle_radius
    ax.plot(r * np.cos(t), r * np.sin(t), color='white', lw=1.2, zorder=1)
    for x, y in field.landmarks[1]:
        ax.plot(x, y, 'o', color='white', ms=4, zorder=2)
    m = field.dims.border_strip_width
    ax.set_xlim(-field.half_length - m, field.half_length + m)
    ax.set_ylim(-field.half_width - m, field.half_width + m)
    ax.set_facecolor('#2e7d32')
    ax.set_aspect('equal')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('out', nargs='?')
    ap.add_argument('--speed', type=float, default=4.0)
    ap.add_argument('--fps', type=int, default=15)
    ap.add_argument('--title', default='')
    ap.add_argument('--field', default='kidsize')
    args = ap.parse_args()
    run = Path(args.run)
    out = Path(args.out) if args.out else run / 'topdown.mp4'
    field = load_field(args.field)
    tf, est_f, truth_f, err_f, yaw_f = load(run / 'field_errors.csv')
    tv, est_w, truth_w, err_v, yaw_v = load(run / 'vio_errors.csv')
    est_v = world_to_field(est_w)
    t0 = min(tf[0], tv[0])

    # Static error plot.
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    a1.plot(tv - t0, err_v, label='VIO only', color='#e67e22')
    a1.plot(tf - t0, err_f, label='field_localizer', color='#2980b9')
    a1.set_ylabel('position error (m)')
    a1.legend()
    a1.grid(alpha=0.3)
    a2.plot(tv - t0, np.degrees(np.abs(yaw_v)), color='#e67e22')
    a2.plot(tf - t0, np.degrees(np.abs(yaw_f)), color='#2980b9')
    a2.set_ylabel('|yaw error| (deg)')
    a2.set_xlabel('simulated time (s)')
    a2.grid(alpha=0.3)
    if args.title:
        a1.set_title(args.title)
    fig.tight_layout()
    fig.savefig(run / 'errors.png', dpi=110)
    plt.close(fig)

    # Animation.
    fig, ax = plt.subplots(figsize=(9, 6.6))
    draw_field(ax, field)
    lt, = ax.plot([], [], color='white', lw=2.0, label='truth', zorder=3)
    lv, = ax.plot([], [], color='#e67e22', lw=1.5, label='VIO only', zorder=4)
    lf, = ax.plot([], [], color='#4fc3f7', lw=1.5, label='field_localizer', zorder=5)
    pt, = ax.plot([], [], 'o', color='white', ms=6, zorder=6)
    pf, = ax.plot([], [], 'o', color='#4fc3f7', ms=5, zorder=7)
    ax.legend(loc='upper right', fontsize=8)
    text = ax.text(0.01, 0.99, '', transform=ax.transAxes, va='top', color='white', fontsize=9, family='monospace')
    ax.set_title(args.title or run.name)
    t_end = max(tf[-1], tv[-1])
    frames = np.arange(t0, t_end, args.speed / args.fps)
    writer = FFMpegWriter(fps=args.fps, bitrate=2400)
    with writer.saving(fig, str(out), dpi=100):
        for t in frames:
            i = np.searchsorted(tf, t)
            j = np.searchsorted(tv, t)
            if i == 0 or j == 0:
                continue
            lt.set_data(truth_f[:i, 0], truth_f[:i, 1])
            lf.set_data(est_f[:i, 0], est_f[:i, 1])
            lv.set_data(est_v[:j, 0], est_v[:j, 1])
            pt.set_data([truth_f[i - 1, 0]], [truth_f[i - 1, 1]])
            pf.set_data([est_f[i - 1, 0]], [est_f[i - 1, 1]])
            text.set_text(f't {t - t0:6.1f} s   error: field {err_f[i - 1]:.2f} m   VIO {err_v[j - 1]:.2f} m')
            writer.grab_frame()
    plt.close(fig)
    print(out, run / 'errors.png')


if __name__ == '__main__':
    main()
