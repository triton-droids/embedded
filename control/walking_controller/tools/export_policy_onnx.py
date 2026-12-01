"""Export a GetUpPolicy .npz (including --symmetric mirror policies) to ONNX without PyTorch."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _mlp_nodes(nodes, prefix, x_name, layers, mean_name, std_name):
    import onnx.helper as oh

    sub_out = f'{prefix}_sub'
    norm_out = f'{prefix}_norm'
    nodes.append(oh.make_node('Sub', [x_name, mean_name], [sub_out]))
    nodes.append(oh.make_node('Div', [sub_out, std_name], [norm_out]))
    cur = norm_out
    for i in range(layers):
        mm_out = f'{prefix}_mm_{i}'
        add_out = f'{prefix}_add_{i}'
        nodes.append(oh.make_node('MatMul', [cur, f'w{i}_T'], [mm_out]))
        nodes.append(oh.make_node('Add', [mm_out, f'b{i}'], [add_out]))
        if i < layers - 1:
            elu_out = f'{prefix}_elu_{i}'
            nodes.append(oh.make_node('Elu', [add_out], [elu_out], alpha=1.0))
            cur = elu_out
        else:
            cur = add_out
    return cur


def export_npz_to_onnx(npz_path: Path, onnx_path: Path) -> Path:
    """Convert a GetUpPolicy .npz checkpoint into a self-contained normalised ONNX model."""
    import onnx
    from onnx import TensorProto, helper as oh, numpy_helper as nh

    z = np.load(npz_path)
    mean = np.asarray(z['obs_mean'], dtype=np.float32)
    std = np.asarray(z['obs_std'], dtype=np.float32)
    layers = int(z['layers'])
    obs_dim = len(mean)
    act_dim = len(np.asarray(z['q_nominal']))

    inits = [
        nh.from_array(mean[None, :], 'obs_mean'),
        nh.from_array(std[None, :], 'obs_std'),
    ]
    for i in range(layers):
        inits.append(nh.from_array(np.asarray(z[f'w{i}'], dtype=np.float32).T.copy(), f'w{i}_T'))
        inits.append(nh.from_array(np.asarray(z[f'b{i}'], dtype=np.float32).copy(), f'b{i}'))

    nodes = []
    out_p = _mlp_nodes(nodes, 'p', 'obs', layers, 'obs_mean', 'obs_std')
    if 'mirror_obs_index' in z.files:
        inits += [
            nh.from_array(np.asarray(z['mirror_obs_index'], dtype=np.int64), 'moi'),
            nh.from_array(np.asarray(z['mirror_obs_sign'], dtype=np.float32)[None, :], 'mos'),
            nh.from_array(np.asarray(z['mirror_act_index'], dtype=np.int64), 'mai'),
            nh.from_array(np.asarray(z['mirror_act_sign'], dtype=np.float32)[None, :], 'mas'),
            nh.from_array(np.array([0.5], dtype=np.float32), 'half'),
        ]
        nodes.append(oh.make_node('Gather', ['obs', 'moi'], ['obs_g'], axis=1))
        nodes.append(oh.make_node('Mul', ['obs_g', 'mos'], ['obs_m']))
        out_m = _mlp_nodes(nodes, 'm', 'obs_m', layers, 'obs_mean', 'obs_std')
        nodes.append(oh.make_node('Gather', [out_m, 'mai'], ['out_mg'], axis=1))
        nodes.append(oh.make_node('Mul', ['out_mg', 'mas'], ['out_m_back']))
        nodes.append(oh.make_node('Add', [out_p, 'out_m_back'], ['out_sum']))
        nodes.append(oh.make_node('Mul', ['out_sum', 'half'], ['actions']))
    else:
        nodes.append(oh.make_node('Identity', [out_p], ['actions']))

    graph = oh.make_graph(
        nodes, 'getup_policy',
        [oh.make_tensor_value_info('obs', TensorProto.FLOAT, [1, obs_dim])],
        [oh.make_tensor_value_info('actions', TensorProto.FLOAT, [1, act_dim])],
        initializer=inits,
    )
    model = oh.make_model(graph, opset_imports=[oh.make_opsetid('', 17)], ir_version=8)
    history = int(z['history'])
    time_input = bool(z['time_input']) if 'time_input' in z.files else False
    command_dim = int(z['command_dim']) if 'command_dim' in z.files else 0
    task = str(z['task']) if 'task' in z.files else 'getup'
    scale = float(z['scale'])
    q_nom = np.asarray(z['q_nominal'], dtype=np.float32)
    joint_names = [str(n) for n in z['joint_names']]
    csv = lambda v: ','.join(f'{float(x):.6g}' for x in v)  # noqa: E731
    meta = {
        'observation_names': (
            f'history{history}(base_ang_vel,gravity,joint_pos,joint_vel),actions'
            + (',elapsed_s/10' if time_input else '')
            + (',command' if command_dim else '')
        ),
        'command_dim': str(command_dim),
        'task': task,
        'joint_names': ','.join(joint_names),
        'default_joint_pos': csv(q_nom),
        'action_scale': csv([scale] * len(q_nom)),
        'control_dt': '0.02',
        'kind': 'getup_student',
    }
    for k, v in meta.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = k, v
    onnx.checker.check_model(model)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(onnx_path))
    return onnx_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    export_npz_to_onnx(args.policy, args.out)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
