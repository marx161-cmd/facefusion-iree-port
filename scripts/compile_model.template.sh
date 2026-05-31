#!/usr/bin/env bash
set -euo pipefail

: "${IREE_IMPORT_ONNX:=iree-import-onnx}"
: "${IREE_COMPILE:=iree-compile}"
: "${IREE_TARGET:=gfx1200}"
: "${BACKEND:=rocm}"

MODEL_ONNX="${1:?usage: $0 model.onnx output.vmfb}"
OUTPUT_VMFB="${2:?usage: $0 model.onnx output.vmfb}"
WORK_DIR="${WORK_DIR:-build/iree}"

mkdir -p "$WORK_DIR" "$(dirname "$OUTPUT_VMFB")"
MLIR="$WORK_DIR/$(basename "$MODEL_ONNX" .onnx).mlirbc"

"$IREE_IMPORT_ONNX" "$MODEL_ONNX" -o "$MLIR"
"$IREE_COMPILE" "$MLIR" \
  --iree-hal-target-backends="$BACKEND" \
  --iree-rocm-target="$IREE_TARGET" \
  -o "$OUTPUT_VMFB"
