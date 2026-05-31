# Troubleshooting Notes

## Layout Artifacts Can Be Graph Lowering Bugs

The LivePortrait generator produced correct-looking tensor ranges but bad image
layout. Replacing `DepthToSpace` with explicit `Reshape -> Transpose -> Reshape`
fixed the output in the local experiment.

## Keep CPU Fallbacks

If a small model hits importer/lowering issues, route only that model back to
CPU ONNX Runtime. Do not block the whole port on one low-cost graph.

## Compare Per Model

For each routed model, compare CPU ORT and IREE on the exact preprocessed input:

- shape
- dtype
- min/max
- mean/std
- mean absolute error
- application-level output quality

## Do Not Publish Artifacts

Model weights, generated ONNX files, MLIR, VMFBs, frames, and videos have size
and licensing concerns. Publish scripts and notes; regenerate artifacts locally.
