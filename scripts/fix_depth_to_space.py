#!/usr/bin/env python3
"""Replace a static DepthToSpace op with Reshape -> Transpose -> Reshape.

This documents the LivePortrait generator workaround used when an IREE path
produced correct tensor ranges but a tiled/colorful image layout artifact.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnx_graphsurgeon as gs


def fix_depth_to_space(input_path: Path, output_path: Path, channels: int, height: int, width: int) -> None:
    graph = gs.import_onnx(onnx.load(str(input_path)))
    nodes = [node for node in graph.nodes if node.op == "DepthToSpace"]
    if not nodes:
        onnx.save(gs.export_onnx(graph), str(output_path))
        return
    d2s = nodes[0]
    blocksize = int(d2s.attrs.get("blocksize", 2))
    source = d2s.inputs[0]
    old_output = d2s.outputs[0]

    r1_shape = gs.Constant("d2s_fix_reshape1_shape", np.array([1, channels, blocksize, blocksize, height, width], dtype=np.int64))
    r1_out = gs.Variable("d2s_fix_reshape1_out", dtype=source.dtype)
    r1 = gs.Node("Reshape", "d2s_fix_reshape1", inputs=[source, r1_shape], outputs=[r1_out])

    tr_out = gs.Variable("d2s_fix_transpose_out", dtype=source.dtype)
    tr = gs.Node("Transpose", "d2s_fix_transpose", inputs=[r1_out], outputs=[tr_out], attrs={"perm": [0, 1, 4, 2, 5, 3]})

    r2_shape = gs.Constant("d2s_fix_reshape2_shape", np.array([1, channels, height * blocksize, width * blocksize], dtype=np.int64))
    r2_out = gs.Variable("d2s_fix_reshape2_out", dtype=source.dtype)
    r2 = gs.Node("Reshape", "d2s_fix_reshape2", inputs=[tr_out, r2_shape], outputs=[r2_out])

    for consumer in old_output.outputs:
        for index, value in enumerate(consumer.inputs):
            if value.name == old_output.name:
                consumer.inputs[index] = r2_out
    graph.nodes.extend([r1, tr, r2])
    d2s.outputs.clear()
    graph.cleanup().toposort()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(gs.export_onnx(graph), str(output_path))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    args = parser.parse_args()
    fix_depth_to_space(args.input, args.output, args.channels, args.height, args.width)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
