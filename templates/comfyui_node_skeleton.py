from __future__ import annotations

import json
import subprocess
from pathlib import Path


class IREEFaceFusionRun:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_image_path": ("STRING", {"default": ""}),
                "target_video_path": ("STRING", {"default": ""}),
                "output_path": ("STRING", {"default": ""}),
                "runner_path": ("STRING", {"default": "/path/to/run_phase_pipeline_skeleton.py"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("output_path", "status")
    FUNCTION = "run"
    CATEGORY = "IREE/FaceFusion"
    OUTPUT_NODE = True

    def run(self, source_image_path, target_video_path, output_path, runner_path):
        output = Path(output_path)
        work_dir = output.with_suffix("").parent / (output.stem + "_work")
        command = [
            "python",
            runner_path,
            "--source",
            source_image_path,
            "--target",
            target_video_path,
            "--output",
            output_path,
            "--work-dir",
            str(work_dir),
            "--phase-runner",
            "/path/to/facefusion_phase_runner",
        ]
        process = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if process.returncode != 0:
            raise RuntimeError(process.stdout[-4000:])
        last = {}
        for line in process.stdout.splitlines():
            try:
                last = json.loads(line)
            except json.JSONDecodeError:
                pass
        return (output_path, json.dumps(last, sort_keys=True))


NODE_CLASS_MAPPINGS = {"IREEFaceFusionRun": IREEFaceFusionRun}
NODE_DISPLAY_NAME_MAPPINGS = {"IREEFaceFusionRun": "IREE FaceFusion Run"}
