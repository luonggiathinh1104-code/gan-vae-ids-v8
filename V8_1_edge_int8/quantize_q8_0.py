# -*- coding: utf-8 -*-
"""Weight-only 8-bit block-wise PTQ (Q8_0, W8A32, block_size=16; int8 weights + fp32 block scales, fp32 matmul).

Usage:
    python quantize_q8_0.py
    python quantize_q8_0.py --in-dir runtime/models/fp32 --out-dir runtime/models/int8_ptq_mixed --block-size 16
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def quantize_weight_q8_0(w: np.ndarray, block_size: int):
    """Symmetric block-wise int8 quantization [-127, 127] with fp32 per-block scale."""
    flat = w.astype(np.float32, copy=False).reshape(-1)
    n = int(flat.size)
    rem = n % block_size
    pad = (block_size - rem) if rem else 0
    if pad:
        flat = np.pad(flat, (0, pad), mode='constant', constant_values=0.0)
    blocks = flat.reshape(-1, block_size)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    scales = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    q8 = np.clip(np.round(blocks / scales), -127, 127).astype(np.int8)
    return q8, scales, n


def convert_model_to_q8_0(src_path: Path, dst_path: Path, block_size: int = 16) -> int:
    """Convert all 2D float32 initializers in src_path to Q8_0 block-wise dequantized nodes."""
    model = onnx.load(str(src_path))
    graph = model.graph
    new_inits = []
    deq_nodes = []
    replaced = {}

    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.ndim == 2 and arr.dtype == np.float32:
            q8, scales, n_orig = quantize_weight_q8_0(arr, block_size)
            q8_name = f'{init.name}_q8'
            sc_name = f'{init.name}_q8s'
            sh_name = f'{init.name}_orig_shape'
            q8f_name = f'{init.name}_q8f'
            q8m_name = f'{init.name}_q8m'
            deq_name = f'{init.name}_deq'

            new_inits.append(numpy_helper.from_array(q8, name=q8_name))
            new_inits.append(numpy_helper.from_array(scales, name=sc_name))
            new_inits.append(numpy_helper.from_array(np.asarray(arr.shape, dtype=np.int64), name=sh_name))

            deq_nodes.append(helper.make_node('Cast', [q8_name], [q8f_name], name=f'Cast_{init.name}', to=TensorProto.FLOAT))
            deq_nodes.append(helper.make_node('Mul', [q8f_name, sc_name], [q8m_name], name=f'Mul_{init.name}'))

            if int(q8.size) == n_orig:
                deq_nodes.append(helper.make_node('Reshape', [q8m_name, sh_name], [deq_name], name=f'Reshape_{init.name}'))
            else:
                flat_sh = f'{init.name}_flat_shape'
                slice_out = f'{init.name}_q8slice'
                starts_n, ends_n = f'{init.name}_s0', f'{init.name}_e0'
                new_inits.append(numpy_helper.from_array(np.asarray([-1], dtype=np.int64), name=flat_sh))
                new_inits.append(numpy_helper.from_array(np.asarray([0], dtype=np.int64), name=starts_n))
                new_inits.append(numpy_helper.from_array(np.asarray([n_orig], dtype=np.int64), name=ends_n))
                deq_nodes.append(helper.make_node('Reshape', [q8m_name, flat_sh], [f'{init.name}_q8flat'], name=f'Flat_{init.name}'))
                deq_nodes.append(helper.make_node('Slice', [f'{init.name}_q8flat', starts_n, ends_n], [slice_out], name=f'Slice_{init.name}'))
                deq_nodes.append(helper.make_node('Reshape', [slice_out, sh_name], [deq_name], name=f'Reshape_{init.name}'))
            replaced[init.name] = deq_name
        else:
            new_inits.append(init)

    orig_nodes = list(graph.node)
    for node in orig_nodes:
        for i, inp in enumerate(node.input):
            if inp in replaced:
                node.input[i] = replaced[inp]

    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    del graph.node[:]
    graph.node.extend(deq_nodes + orig_nodes)

    onnx.checker.check_model(model)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_path))
    return dst_path.stat().st_size


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--in-dir', type=Path, default=here / 'runtime' / 'models' / 'fp32')
    p.add_argument('--out-dir', type=Path, default=here / 'runtime' / 'models' / 'int8_ptq_mixed')
    p.add_argument('--block-size', type=int, default=16)
    args = p.parse_args()

    fp32_files = sorted(args.in_dir.glob('*.onnx'))
    if not fp32_files:
        raise SystemExit(f'No ONNX files found in {args.in_dir}')

    total_in = 0
    total_out = 0
    for src in fp32_files:
        dst = args.out_dir / src.name
        sz_in = src.stat().st_size
        sz_out = convert_model_to_q8_0(src, dst, block_size=args.block_size)
        total_in += sz_in
        total_out += sz_out
        print(f'[Q8_0] {src.name}: {sz_in:,} B -> {sz_out:,} B ({sz_in/max(1,sz_out):.2f}x)')
    print(f'[Q8_0 TOTAL] {total_in:,} B -> {total_out:,} B ({total_out/1024.0:.2f} KB, {total_in/max(1,total_out):.2f}x)')


if __name__ == '__main__':
    main()
