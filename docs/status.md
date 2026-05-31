# Status Snapshot

The local experiment built a phase-oriented FaceFusion lane with selected ONNX
sessions replaced by IREE VMFB calls.

## IREE Routed In The Local Experiment

- Face swapper
- Face parser / enhancer pieces
- ArcFace / RetinaFace style analysis pieces
- LivePortrait components after a `DepthToSpace` graph workaround
- Real-ESRGAN tiled upscale path

## CPU Fallback Kept

- XSeg occlusion stayed on CPU ONNX Runtime after ConvTranspose legalization
  issues.
- Some alternate detector/landmarker parity paths were left for later.

## Key Lesson

The valuable structure was not a monolithic replacement. It was a router plus
phase isolation: route stable heavy model calls to IREE, keep app glue and
fallbacks intact, and make each video phase restartable.
