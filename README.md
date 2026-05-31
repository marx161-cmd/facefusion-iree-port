# FaceFusion IREE Port Notes

Source-only notes, templates, and small adapters for routing selected
FaceFusion ONNX model calls through IREE VMFBs.

This is not a drop-in accelerated FaceFusion build. It documents the working
method: preserve FaceFusion orchestration and preprocessing, route selected
heavy model sessions to IREE, keep CPU fallback for awkward or small models,
and isolate video phases so failures are easy to resume.

## What Is Included

- ONNX Runtime-shaped IREE session router.
- LivePortrait `DepthToSpace` graph patch script.
- Phase-runner skeleton for extract/analyze/swap/enhance/upscale/assemble.
- ComfyUI node skeleton that shells out to the runner.
- Compile command template.
- Status and troubleshooting notes.

## What Is Not Included

- No model weights.
- No generated ONNX, MLIR, or VMFB artifacts.
- No rendered frames or videos.
- No private paths, logs, run caches, or venvs.

## Porting Pattern

1. Let FaceFusion keep its model discovery, preprocessing, masks, blending, and
   output handling.
2. Wrap the session factory so known model filenames return IREE-backed
   sessions.
3. Compile static VMFBs for stable model shapes.
4. Keep CPU ONNX Runtime fallback for unsupported models.
5. Split full-video work into phases:
   - extract frames
   - analyze faces
   - swap
   - optional expression restore
   - optional face enhance
   - optional upscale
   - assemble video
6. Log each phase as JSONL so interrupted runs can be diagnosed and resumed.

## Local Experiment Summary

The local pipeline routed heavy FaceFusion pieces through IREE, including face
swap, parser/enhancer paths, LivePortrait components after graph surgery, and
Real-ESRGAN tiling. XSeg occlusion stayed on CPU ONNX Runtime because the graph
hit importer/lowering issues and was not the main throughput bottleneck.

## Repository Layout

```text
src/facefusion_iree_port/session_router.py
scripts/fix_depth_to_space.py
scripts/compile_model.template.sh
scripts/run_phase_pipeline_skeleton.py
templates/comfyui_node_skeleton.py
docs/status.md
docs/troubleshooting.md
```

## License

MIT for the code in this repository. See [NOTICE.md](NOTICE.md) for upstream
credit and expectations.
