"""Environment report for the ML stack.

    uv run python -m noseme_ml.doctor [--require-gpu]

Prints the torch, CUDA and GPU facts, runs two small GPU kernels, checks the vision libraries and lists
every model file under ``assets/`` as OK or MISSING with the place to get it.

Exit code: 0 for a healthy environment, even when assets are missing (the doctor only reports them).
1 when torch or a vision library cannot be imported, when a visible GPU fails its kernels, or when
``--require-gpu`` is given and torch cannot see a CUDA GPU.

Set ``NOSEME_ASSETS`` to use an assets folder other than ``<repo>/assets`` (for example one shared by
several worktrees).
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import os
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
FETCH = "run scripts/fetch_assets.sh"
SMIRK = "https://github.com/georgeretsi/smirk/tree/c7de404c4389f073906a6db1adabf62efcea3f35/assets"


@dataclass(frozen=True)
class Asset:
    rel: str
    where: str


ASSETS = (
    Asset("flame/flame2023_Open.pkl", "by hand: log in at https://flame.is.tue.mpg.de/, FLAME 2023 Open"),
    Asset("flame/FLAME_masks.pkl", f"{FETCH} ({SMIRK}/FLAME_masks)"),
    Asset("flame/head_template.obj", f"{FETCH} ({SMIRK})"),
    Asset("flame/mediapipe_landmark_embedding.npz", f"{FETCH} ({SMIRK}/mediapipe_landmark_embedding)"),
    Asset(
        "flame/mediapipe_dense_embedding.npz",
        "build it: uv run python scripts/build_mediapipe_embedding.py (after FLAME)",
    ),
    Asset(
        "mediapipe/face_landmarker.task",
        f"{FETCH} (https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task)",
    ),
    Asset(
        "mediapipe/selfie_multiclass_256x256.tflite",
        f"{FETCH} (https://storage.googleapis.com/mediapipe-models/image_segmenter/"
        "selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite)",
    ),
    Asset(
        "face_parsing/resnet34_v2.pt",
        f"{FETCH} (https://github.com/yakhyo/face-parsing/releases/download/weights/resnet34_v2.pt)",
    ),
)

# The face shape from SMIRK (DECISIONS row 32), used by default when they are here (``shape_mode``). Without
# them the pipeline uses the landmark fit's shape.
SMIRK_ASSETS = (
    Asset(
        "smirk/weights/SMIRK_em1.pt",
        "by hand: the Google Drive link in the README of https://github.com/georgeretsi/smirk",
    ),
    Asset("flame/FLAME2020/generic_model.pkl", "by hand: log in at https://flame.is.tue.mpg.de/, FLAME 2020"),
)

# VGGT's refinement of SMIRK's head (DECISIONS row 33), used by default when they and SMIRK's are here.
# Without them SMIRK's head is used as it is.
VGGT_ASSETS = (
    Asset(
        "vggt/weights/model.safetensors",
        "by hand: https://huggingface.co/facebook/VGGT-1B (model.safetensors)",
    ),
    Asset(
        "vggt/repo/vggt/models/vggt.py",
        "git clone https://github.com/facebookresearch/vggt <assets>/vggt/repo",
    ),
)


SHAPE_ENV = "NOSEME_SHAPE"
SHAPES = ("fit", "smirk", "vggt")


def assets_dir() -> Path:
    return Path(os.environ.get("NOSEME_ASSETS") or REPO_ROOT / "assets")


def _installed(name: str) -> bool:
    try:
        md.version(name)
    except md.PackageNotFoundError:
        return False
    return True


def smirk_ready(root: Path) -> bool:
    """SMIRK's files are in ``root`` and timm is installed or in ``smirk/pylib`` (``check_smirk``)."""
    files = all((root / asset.rel).is_file() for asset in SMIRK_ASSETS)
    return files and (_installed("timm") or (root / "smirk" / "pylib").is_dir())


def vggt_ready(root: Path) -> bool:
    """VGGT's files are in ``root`` and einops is installed or in ``vggt/pylib`` (``check_vggt``)."""
    files = all((root / asset.rel).is_file() for asset in VGGT_ASSETS)
    return files and (_installed("einops") or (root / "vggt" / "pylib" / "einops").is_dir())


def shape_mode() -> str:
    """Where the face shape comes from: ``fit`` (the landmark fit), ``smirk`` or ``vggt`` (SMIRK's head
    refined by VGGT's points). ``NOSEME_SHAPE`` decides when it is set (another value means ``fit``). Unset,
    it is the best one whose files are here: ``vggt``, else ``smirk``, else ``fit``. Whatever then fails to
    load falls back the same way, in the log, never as an error (``fit.smirk``, ``fit.vggt``)."""
    asked = os.environ.get(SHAPE_ENV, "").strip().lower()
    if asked:
        return asked if asked in SHAPES else "fit"
    root = assets_dir()
    if not smirk_ready(root):
        return "fit"
    return "vggt" if vggt_ready(root) else "smirk"


def shape_said() -> str:
    """``shape_mode`` and why, for the log and the doctor."""
    asked = os.environ.get(SHAPE_ENV, "").strip()
    why = f"{SHAPE_ENV}={asked}" if asked else f"{SHAPE_ENV} unset, the best whose files are here"
    return f"{shape_mode()} ({why})"


def human_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")


def line(label: str, value: object) -> None:
    print(f"{label:<22}{value}")


def check_torch(require_gpu: bool) -> tuple[bool, str]:
    """Print torch facts and run the GPU kernels. Returns (torch_ok, gpu), gpu is none, ok or broken."""
    try:
        import torch
    except ImportError as err:
        line("torch", f"FAIL not installed ({err}). Run: uv sync --extra cu130")
        return False, "none"

    line("torch", torch.__version__)
    line("CUDA (torch build)", torch.version.cuda or "none (CPU wheel)")
    if not torch.cuda.is_available():
        level = "FAIL" if require_gpu else "WARN"
        line("GPU", f"{level} torch cannot see a CUDA GPU")
        return True, "none"

    major, minor = torch.cuda.get_device_capability(0)
    arch_list = torch.cuda.get_arch_list()
    line("GPU", torch.cuda.get_device_name(0))
    line("compute capability", f"sm_{major}{minor}")
    line("arch list", " ".join(arch_list))
    free, total = torch.cuda.mem_get_info(0)
    line("GPU memory", f"{free / 2**30:.1f} GiB free of {total / 2**30:.1f} GiB")
    if f"sm_{major}{minor}" not in arch_list:
        line("arch check", f"WARN sm_{major}{minor} is not in the arch list (PTX fallback only)")

    gpu_ok = True
    try:
        gen = torch.Generator().manual_seed(0)
        a = torch.randn(256, 256, generator=gen)
        b = torch.randn(256, 256, generator=gen)
        got = (a.cuda() @ b.cuda()).cpu()
        err = ((got - a @ b).abs().max() / (a @ b).abs().max()).item()
        line("matmul 256x256", f"{'OK' if err < 1e-3 else 'FAIL'} (relative error {err:.1e})")
        gpu_ok &= err < 1e-3

        index = torch.randint(0, 10, (1000,), generator=gen)
        ones = torch.ones(1000)
        got = torch.zeros(10, device="cuda").scatter_add(0, index.cuda(), ones.cuda()).cpu()
        same = torch.equal(got, torch.bincount(index, minlength=10).float())
        line("scatter_add", "OK" if same else "FAIL (differs from bincount)")
        gpu_ok &= same
    except Exception as err:  # noqa: BLE001 - the doctor reports any kernel failure
        line("GPU kernels", f"FAIL {type(err).__name__}: {err}")
        gpu_ok = False
    return True, "ok" if gpu_ok else "broken"


def check_vision() -> bool:
    ok = True
    try:
        import cv2

        line("cv2", cv2.__version__)
        blender = hasattr(cv2.detail, "MultiBandBlender")
        line("MultiBandBlender", "OK" if blender else "WARN missing in this OpenCV build")
    except ImportError as err:
        line("cv2", f"FAIL {err}")
        ok = False
    try:
        import mediapipe
        from mediapipe.tasks.python import vision  # noqa: F401 - checks that the Tasks API exists

        line("mediapipe", f"{mediapipe.__version__} (Tasks API OK)")
    except ImportError as err:
        line("mediapipe", f"FAIL {err}")
        ok = False
    opencv = sorted(
        {d.metadata["Name"] for d in md.distributions() if d.metadata["Name"].lower().startswith("opencv")}
    )
    flag = "OK" if opencv == ["opencv-contrib-python"] else "WARN expected only opencv-contrib-python"
    line("OpenCV packages", f"{', '.join(opencv) or 'none'} ({flag})")
    return ok


def check_assets() -> int:
    root = assets_dir()
    print(f"\nAssets in {root}")
    missing = 0
    for asset in ASSETS:
        path = root / asset.rel
        if path.is_file():
            print(f"  OK       {asset.rel} ({human_size(path.stat().st_size)})")
        else:
            missing += 1
            print(f"  MISSING  {asset.rel}\n           get it: {asset.where}")
    print(f"{len(ASSETS) - missing} of {len(ASSETS)} assets present")
    check_smirk(root)
    check_vggt(root)
    print()
    line("Face shape", shape_said())
    return missing


def check_smirk(root: Path) -> bool:
    """List what SMIRK's face shape needs. Nothing here is required, so nothing counts as missing."""
    print("\nFace shape from SMIRK (used when ready, unless NOSEME_SHAPE=fit)")
    ready = True
    for asset in SMIRK_ASSETS:
        path = root / asset.rel
        if path.is_file():
            print(f"  OK       {asset.rel} ({human_size(path.stat().st_size)})")
        else:
            ready = False
            print(f"  absent   {asset.rel}\n           get it: {asset.where}")
    pylib = root / "smirk" / "pylib"
    try:
        print(f"  OK       timm {md.version('timm')}")
    except md.PackageNotFoundError:
        if pylib.is_dir():
            print(f"  OK       timm, not installed: read from {pylib}")
        else:
            ready = False
            print(
                "  absent   timm\n           get it: uv pip install --no-deps --target <assets>/smirk/pylib "
                "timm==0.9.16 huggingface_hub safetensors pyyaml"
            )
    print("SMIRK shape: ready" if ready else "SMIRK shape: not available, the landmark fit is used")
    return ready


def check_vggt(root: Path) -> bool:
    """List what VGGT's refinement of SMIRK's head needs besides SMIRK. Not required either."""
    print("\nVGGT, refines SMIRK's head (used when it and SMIRK are ready, unless NOSEME_SHAPE=fit or smirk)")
    ready = True
    for asset in VGGT_ASSETS:
        path = root / asset.rel
        if path.is_file():
            print(f"  OK       {asset.rel} ({human_size(path.stat().st_size)})")
        else:
            ready = False
            print(f"  absent   {asset.rel}\n           get it: {asset.where}")
    pylib = root / "vggt" / "pylib"
    try:
        print(f"  OK       einops {md.version('einops')}")
    except md.PackageNotFoundError:
        if (pylib / "einops").is_dir():
            print(f"  OK       einops, not installed: read from {pylib}")
        else:
            ready = False
            how = "uv pip install --no-deps --target <assets>/vggt/pylib einops"
            print(f"  absent   einops\n           get it: {how}")
    print("VGGT points: ready" if ready else "VGGT points: not available, SMIRK's head is used as it is")
    return ready


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m noseme_ml.doctor", description=__doc__.split("\n")[0])
    parser.add_argument("--require-gpu", action="store_true", help="exit 1 unless torch runs on a CUDA GPU")
    args = parser.parse_args(argv)

    import noseme_ml

    line("noseme_ml", noseme_ml.__version__)
    line("python", sys.version.split()[0])
    torch_ok, gpu = check_torch(args.require_gpu)
    vision_ok = check_vision()
    check_assets()

    gpu_fine = gpu == "ok" or (gpu == "none" and not args.require_gpu)
    healthy = torch_ok and vision_ok and gpu_fine
    print("\nResult:", "OK" if healthy else "FAIL")
    return 0 if healthy else 1


if __name__ == "__main__":
    sys.exit(main())
