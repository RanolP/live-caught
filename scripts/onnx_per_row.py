"""Rewrites a dynamically quantized ONNX encoder so that a batch gives each row what the original gives that row alone.

`DynamicQuantizeLinear` takes one range over the whole batch, so a window's output depends on its neighbours. Here each
row has its own range. The integer ops become float ops on the same integers, because WebGPU has no integer convolution:
every node then runs on the GPU. Used by export_onnx.py for `_singing_uint8_batch.onnx`.
"""
from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# float32 has no fraction bits at 1.5 * 2^23, so adding and subtracting this rounds half to even, as Round does.
# onnxruntime-web 1.31.1 has no WebGPU kernel for Round; each one would copy its tensor to the CPU and back.
ROUNDER = 12582912.0


def per_row(model: onnx.ModelProto) -> onnx.ModelProto:
    g = model.graph
    weights = {i.name: i for i in g.initializer}
    out: list[onnx.NodeProto] = []

    def const(name: str, value) -> str:
        g.initializer.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def add(op: str, inputs: list[str], output: str, **attrs) -> str:
        out.append(helper.make_node(op, inputs, [output], name=f"per_row/{output}", **attrs))
        return output

    zero, top = const("per_row/0", np.float32(0)), const("per_row/255", np.float32(255))
    tiny, rounder = const("per_row/tiny", np.float32(1e-30)), const("per_row/rounder", np.float32(ROUNDER))

    def rounded(x: str, output: str) -> str:
        return add("Sub", [add("Add", [x, rounder], f"{output}/up"), rounder], output)

    integer_ops = ("ConvInteger", "MatMulInteger")
    rank = {n.input[0]: len(weights[n.input[1]].dims) for n in g.node if n.op_type in integer_ops}
    renamed: dict[str, str] = {}  # outputs of the int32 -> float casts, which are no longer needed
    float_weights: set[str] = set()
    for n in g.node:
        inputs = [renamed.get(k, k) for k in n.input]
        if n.op_type == "DynamicQuantizeLinear":
            x, (q, scale, zero_point) = inputs[0], n.output
            axes = const(f"{q}/axes", np.arange(1, rank[q], dtype=np.int64))
            hi = add("Max", [add("ReduceMax", [x, axes], f"{q}/max", keepdims=1), zero], f"{q}/hi")
            lo = add("Min", [add("ReduceMin", [x, axes], f"{q}/min", keepdims=1), zero], f"{q}/lo")
            add("Max", [add("Div", [add("Sub", [hi, lo], f"{q}/span"), top], f"{q}/step"), tiny], scale)
            offset = add("Div", [add("Neg", [lo], f"{q}/-lo"), scale], f"{q}/offset")
            rounded(add("Clip", [offset, zero, top], f"{q}/offset_clipped"), zero_point)
            level = rounded(add("Div", [x, scale], f"{q}/scaled"), f"{q}/level")
            add("Clip", [add("Add", [level, zero_point], f"{q}/shifted"), zero, top], q)
            add("Sub", [q, zero_point], f"{q}/centred")
        elif n.op_type in integer_ops:
            weight, weight_zero = n.input[1], numpy_helper.to_array(weights[n.input[3]])
            assert weight_zero.size == 1, f"{n.name}: per-channel weights are not supported"
            as_float = f"{weight}/float"
            if as_float not in float_weights:
                float_weights.add(as_float)
                cast = add("Cast", [weight], f"{as_float}/cast", to=TensorProto.FLOAT)
                add("Sub", [cast, const(f"{as_float}/zero", np.float32(weight_zero.reshape(-1)[0]))], as_float)
            attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            add("Conv" if n.op_type == "ConvInteger" else "MatMul", [f"{n.input[0]}/centred", as_float], n.output[0], **attrs)
        elif n.op_type == "Cast" and n.input[0].endswith("output_quantized"):
            renamed[n.output[0]] = inputs[0]
        else:
            copy = onnx.NodeProto()
            copy.CopyFrom(n)
            copy.input[:] = inputs
            out.append(copy)

    used = {k for n in out for k in n.input}
    kept = [i for i in g.initializer if i.name in used]
    for i in kept:  # a one-element [1] weight scale would add a dimension to the per-row scale it multiplies
        if i.name.endswith("_scale"):
            i.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(i).reshape(()), i.name))
    del g.node[:], g.initializer[:], g.value_info[:]
    g.node.extend(out)
    g.initializer.extend(kept)
    onnx.checker.check_model(model)
    return model
