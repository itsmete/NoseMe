"""The fake pipeline: no GPU, no models. It copies an invented demo head and plays the stages on a timer."""

import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from math import ceil
from pathlib import Path

from noseme_api.pipeline.base import REQUIRED, SLOTS, STAGES, Inputs, PhotoRejectedError
from noseme_ml.qc.messages import make_warning  # DECISION: imported, not copied; it loads only pydantic types
from noseme_ml.types import QCPhoto, QCReport

MAKE_DEMO = Path(__file__).resolve().parents[4] / "mock" / "make_demo.py"
DEMO_HEAD = MAKE_DEMO.parents[1] / "outputs" / "demo" / "head.glb"  # the invented head make_demo.py writes
MAX_PAUSE_S = 0.5  # the longest wait between two on_progress calls; the contract allows 1 s


class FakePipeline:
    name = "fake"

    def __init__(self, cache_dir: Path, seconds: float, demo_head: Path = DEMO_HEAD):
        self.cache_dir, self.seconds, self.demo_head, self._built = cache_dir, seconds, demo_head, False

    def warmup(self) -> None:
        """Nothing to load."""

    def fill_demo(self, demo_dir: Path) -> None:
        """Copy the mock head in as head.glb. CASE: never a hero.png, so the 404 path stays testable."""
        target = demo_dir / "head.glb"
        if target.exists() or not self.demo_head.is_file():  # CASE: make_demo was not run, or a head is there
            return
        demo_dir.mkdir(parents=True, exist_ok=True)
        temp = demo_dir / ".head.glb.tmp"  # DECISION: a temp name, then os.replace, so no half file is served
        shutil.copyfile(self.demo_head, temp)
        os.replace(temp, target)

    def check_photos(self, inputs: Inputs) -> dict:
        photos = [QCPhoto(view=slot, face_found=True) for slot in SLOTS if inputs.get(slot)]
        extras = inputs.get("extras") or []
        photos += [QCPhoto(view="extra", extra_index=i, face_found=True) for i in range(len(extras))]
        gaps = [make_warning("missing_photo", slot) for slot in REQUIRED if not inputs.get(slot)]
        return QCReport.build(photos, gaps).model_dump()

    def reconstruct(self, inputs: Inputs, out_dir: Path, on_progress: Callable[[str, float], None]) -> None:
        qc = self.check_photos(inputs)
        if not qc["ok"]:  # CASE: a required slot is empty
            raise PhotoRejectedError(qc)
        if not self._built:  # CASE: the first job of a process makes the head (about 1 s) before stage one
            self._build_cache()
        pause = self.seconds / len(STAGES)
        steps = max(1, ceil(pause / MAX_PAUSE_S))  # CASE: 0 seconds gives one step and no sleep
        for stage in STAGES:
            if stage == "export":
                shutil.copytree(self.cache_dir, out_dir, dirs_exist_ok=True)
            for step in range(steps + 1):
                on_progress(stage, step / steps)  # CASE: a cancel raises here and goes up unchanged
                if step < steps and pause:
                    time.sleep(pause / steps)

    def _build_cache(self) -> None:
        """make_demo writes the head and the JSON files; trimesh makes the OBJ, MTL and PNG from the GLB.

        DECISION: once per process, into an empty folder, so a changed make_demo never leaves a stale cache.
        """
        import trimesh  # here, so building the pipeline stays cheap
        from trimesh.exchange.obj import export_obj

        shutil.rmtree(self.cache_dir, ignore_errors=True)
        subprocess.run([sys.executable, str(MAKE_DEMO), str(self.cache_dir)], check=True, capture_output=True)
        mesh = trimesh.load(self.cache_dir / "head.glb", force="mesh")
        mesh.visual.material.name = "texture"  # names the MTL material and the file `texture.png`
        obj, files = export_obj(mesh, include_texture=True, return_texture=True, mtl_name="head.mtl")
        (self.cache_dir / "head.obj").write_text(obj, "utf-8")
        for name, data in files.items():  # head.mtl and texture.png
            (self.cache_dir / name).write_bytes(data)
        self._built = True
