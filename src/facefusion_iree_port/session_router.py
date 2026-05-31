"""ONNX Runtime-shaped IREE adapter for selected FaceFusion ONNX models."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import iree.runtime as ireert
import numpy as np


@dataclass(frozen=True)
class InputInfo:
    name: str


@dataclass(frozen=True)
class ModelSpec:
    vmfb: Path
    function: str
    inputs: tuple[str, ...]


def default_model_specs(vmfb_dir: Path) -> dict[str, ModelSpec]:
    return {
        "retinaface_10g.onnx": ModelSpec(vmfb_dir / "retinaface_10g_640_rocm.vmfb", "torch-jit-export", ("input",)),
        "arcface_w600k_r50.onnx": ModelSpec(vmfb_dir / "arcface_w600k_r50_b1_rocm.vmfb", "torch-jit-export", ("input",)),
        "inswapper_128_fp16.onnx": ModelSpec(vmfb_dir / "inswapper_128_fp16_rocm.vmfb", "torch_jit", ("target", "source")),
        "bisenet_resnet_34.onnx": ModelSpec(vmfb_dir / "bisenet_resnet_34_b1_rocm.vmfb", "main_graph", ("input",)),
        "gfpgan_1.4.onnx": ModelSpec(vmfb_dir / "gfpgan_1.4_rocm.vmfb", "torch_jit", ("input",)),
        "gpen_bfr_1024.onnx": ModelSpec(vmfb_dir / "gpen_bfr_1024_rocm.vmfb", "main_graph", ("input",)),
        "real_esrgan_x4_fp16.onnx": ModelSpec(vmfb_dir / "real_esrgan_x4_fp16_tile512_rocm.vmfb", "torch_jit", ("input",)),
        "fan_68_5.onnx": ModelSpec(vmfb_dir / "fan_68_5_rocm.vmfb", "main_graph", ("input",)),
        "live_portrait_feature_extractor.onnx": ModelSpec(vmfb_dir / "live_portrait_feature_extractor_rocm.vmfb", "main_graph", ("input",)),
        "live_portrait_motion_extractor.onnx": ModelSpec(vmfb_dir / "live_portrait_motion_extractor_rocm.vmfb", "main_graph", ("input",)),
        "live_portrait_generator.onnx": ModelSpec(vmfb_dir / "live_portrait_generator_d2s_fixed_rocm.vmfb", "main_graph", ("feature_volume", "source", "target")),
        "live_portrait_eye_retargeter.onnx": ModelSpec(vmfb_dir / "live_portrait_eye_retargeter_rocm.vmfb", "torch_jit", ("input",)),
        "live_portrait_lip_retargeter.onnx": ModelSpec(vmfb_dir / "live_portrait_lip_retargeter_rocm.vmfb", "torch_jit", ("input",)),
        "live_portrait_stitcher.onnx": ModelSpec(vmfb_dir / "live_portrait_stitcher_rocm.vmfb", "torch_jit", ("target", "source")),
    }


class IreeInferenceSession:
    """Small subset of `onnxruntime.InferenceSession` used by FaceFusion."""

    def __init__(self, model_path: str | Path, specs: dict[str, ModelSpec], device: str = "hip") -> None:
        self.model_path = Path(model_path)
        self.model_name = self.model_path.name
        self.spec = specs[self.model_name]
        if not self.spec.vmfb.exists():
            raise FileNotFoundError(self.spec.vmfb)
        self.config = ireert.Config(device)
        self.context = ireert.SystemContext(config=self.config)
        module = ireert.VmModule.from_flatbuffer(
            self.context.instance,
            self.spec.vmfb.read_bytes(),
            warn_if_copy=False,
        )
        self.context.add_vm_module(module)
        self.callable = self.context.modules.module[self.spec.function]

    def get_inputs(self) -> list[InputInfo]:
        return [InputInfo(name) for name in self.spec.inputs]

    def run(self, output_names: Any, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        del output_names
        inputs = [np.asarray(input_feed[name], dtype=np.float32) for name in self.spec.inputs]
        output = self.callable(*inputs)
        if not isinstance(output, tuple):
            output = (output,)
        return [item.to_host() if hasattr(item, "to_host") else np.asarray(item) for item in output]


def create_iree_or_original_session(
    original_factory: Any,
    model_path: str | Path,
    specs: dict[str, ModelSpec],
    cpu_only_models: set[str] | None = None,
    device: str = "hip",
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Factory wrapper: use IREE for registered paths, otherwise original."""
    model_name = Path(model_path).name
    cpu_only_models = cpu_only_models or set()
    if model_name in cpu_only_models:
        return original_factory(model_path, *args, **kwargs)
    if model_name.startswith("live_portrait_") and os.environ.get("IREE_LIVE_PORTRAIT_BACKEND") == "cpu":
        return original_factory(model_path, *args, **kwargs)
    if model_name in specs:
        return IreeInferenceSession(model_path, specs=specs, device=device)
    return original_factory(model_path, *args, **kwargs)
