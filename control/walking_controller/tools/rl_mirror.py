"""Left-right mirror maps for the full-body RL observation and action (rl_env.TaskEnv layout).

The mirror plane is the base frame's y-z plane: the model faces +y with left_* on -x. A mirrored vector flips its
x component, a mirrored angular velocity (pseudovector) keeps x and flips y and z. Joints swap left_* <-> right_*;
the hip roll joints (hip2) also change sign, every other partner pair has axes that mirror onto each other
(checked against the model's joint axes and by forward kinematics in test/test_rl_mirror.py). q_nominal is
mirror-symmetric, so joint_pos - q_nominal mirrors like the joint positions.

Observation: history frames of [ang_body(3), gravity_body(3), joint_pos - q_nominal(nj), joint_vel(nj)], the previous
action (nj), then the walk command [v_forward, v_left, wz, sin, cos]: v_left and wz flip, and the gait clock moves
half a period (left and right swap their stance), which negates sin and cos.

A map is (index, sign): mirrored[k] = sign[k] * x[index[k]].
"""
import numpy as np


def partner(name):
    if name.startswith('left_'):
        return 'right_' + name[5:]
    if name.startswith('right_'):
        return 'left_' + name[6:]
    return name


def joint_map(names):
    names = list(names)
    index = np.array([names.index(partner(n)) for n in names])
    sign = np.array([-1.0 if 'hip2' in n else 1.0 for n in names])
    return index, sign


def obs_map(names, history, command_dim):
    if command_dim not in (0, 5):
        raise ValueError(f'no mirror rule for command_dim {command_dim}')
    j_idx, j_sign = joint_map(names)
    nj = len(j_idx)
    frame_idx = [np.arange(6), 6 + j_idx, 6 + nj + j_idx]
    frame_sign = [np.array([1, -1, -1, -1, 1, 1], float), j_sign, j_sign]
    fi, fs = np.concatenate(frame_idx), np.concatenate(frame_sign)
    width = 6 + 2 * nj
    idx = [fi + h * width for h in range(history)] + [history * width + j_idx]
    sign = [fs] * history + [j_sign]
    if command_dim:
        base = history * width + nj
        idx.append(base + np.arange(5))
        sign.append(np.array([1, -1, -1, -1, -1], float))
    return np.concatenate(idx), np.concatenate(sign)


def apply(x, mapping):
    index, sign = mapping
    return x[..., index] * sign
