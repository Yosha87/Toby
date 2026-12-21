"""Builds the files the Lab serves from the Toby 2 weights (Yosha87/Toby repository).

  python3 convertir.py PATH/Toby toby2_b.pt OUTPUT_DIR

Steps:
  1. toby2.py onnx: toby2_b.body.onnx (fp32) and toby2_b.heads.onnx;
  2. body: Gemm -> MatMul + Add (MatMulNBits only quantizes MatMul);
  3. body: 8-bit weight quantization in blocks of 32, symmetric (onnxruntime MatMulNBits) -> toby2_b.body.b8.onnx;
  4. body: variable batch size (first dimension of the Reshapes, inputs and outputs) -> toby2_b.body.b8lot.onnx;
  5. level head: nets/toby2_level.pt -> toby2_level.f16.bin (flat tensors, in the order of ORDRE_NIVEAU, float16).
Versions used for the published files: torch 2.15.0, onnx 1.23.2, onnxruntime 1.29.0."""
import hashlib, os, subprocess, sys
import numpy as np
import onnx
from onnx import helper, numpy_helper

ORDRE_NIVEAU = ['w.weight', 'w.bias', 'u.0.weight', 'u.0.bias', 'u.1.weight', 'u.1.bias', 'u.3.weight', 'u.3.bias', 'v.0.weight', 'v.0.bias',
                'v.2.weight', 'v.2.bias', 'cx.0.weight', 'cx.0.bias', 'cx.1.weight', 'cx.1.bias', 'lm.0.weight', 'lm.0.bias', 'lm.2.weight',
                'lm.2.bias', 'v2.0.weight', 'v2.0.bias']


def gemm_en_matmul(m):
    g = m.graph
    init = {t.name: t for t in g.initializer}
    nouveaux = []
    for n in list(g.node):
        if n.op_type != 'Gemm' or n.input[1] not in init:
            nouveaux.append(n)
            continue
        a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
        assert a.get('transA', 0) == 0 and a.get('alpha', 1.0) == 1.0 and a.get('beta', 1.0) == 1.0, a
        W = numpy_helper.to_array(init[n.input[1]])
        if a.get('transB', 0):
            W = W.T
        wn = n.input[1] + '_mm'
        g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(W), wn))
        out_mm = n.output[0] + '_mm' if len(n.input) > 2 else n.output[0]
        nouveaux.append(helper.make_node('MatMul', [n.input[0], wn], [out_mm], name=n.name + '_mm'))
        if len(n.input) > 2:
            nouveaux.append(helper.make_node('Add', [out_mm, n.input[2]], [n.output[0]], name=n.name + '_add'))
    del g.node[:]
    g.node.extend(nouveaux)
    utilises = {i for n in g.node for i in n.input}
    garde = [t for t in g.initializer if t.name in utilises]
    del g.initializer[:]
    g.initializer.extend(garde)
    return m


def quantifier_b8(m, dst):
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer, DefaultWeightOnlyQuantConfig
    cfg = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, bits=8)
    q = MatMulNBitsQuantizer(m, algo_config=cfg)
    q.process()
    q.model.save_model_to_file(dst, use_external_data_format=False)


def lot_variable(src, dst):
    m = onnx.load(src)
    cons = {n.output[0]: n for n in m.graph.node if n.op_type == 'Constant'}
    for name in {n.input[1] for n in m.graph.node if n.op_type == 'Reshape'}:
        a = cons[name].attribute[0]
        v = numpy_helper.to_array(a.t).copy()
        assert v[0] == 1, (name, v)
        v[0] = 0 if -1 in v[1:] else -1
        a.t.CopyFrom(numpy_helper.from_array(v.astype(np.int64), a.t.name))
    for io in list(m.graph.input) + list(m.graph.output):
        io.type.tensor_type.shape.dim[0].dim_param = 'B'
    del m.graph.value_info[:]
    onnx.save(m, dst)


def niveau(pt, dst):
    import torch
    st = torch.load(pt, map_location='cpu', weights_only=False)['state']
    assert set(ORDRE_NIVEAU) == set(st)
    np.concatenate([st[k].float().numpy().ravel() for k in ORDRE_NIVEAU]).astype(np.float16).tofile(dst)


def sha(f):
    h = hashlib.sha256()
    with open(f, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


if __name__ == '__main__':
    toby, pt, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(pt))[0]
    subprocess.run([sys.executable, os.path.join(toby, 'toby2.py'), 'onnx', pt, '--out', out], check=True, cwd=toby)
    corps, tetes = os.path.join(out, stem + '.body.onnx'), os.path.join(out, stem + '.heads.onnx')
    b8, b8lot = os.path.join(out, 'toby2_b.body.b8.onnx'), os.path.join(out, 'toby2_b.body.b8lot.onnx')
    quantifier_b8(gemm_en_matmul(onnx.load(corps)), b8)
    lot_variable(b8, b8lot)
    niv = os.path.join(out, 'toby2_level.f16.bin')
    niveau(os.path.join(toby, 'nets', 'toby2_level.pt'), niv)
    for f in (tetes, b8lot, niv):
        print(sha(f), os.path.getsize(f), os.path.basename(f))
