"""The doctor must be safe on a CPU-only machine (CI) and report assets without needing them."""

import pytest

from noseme_ml import doctor

# FLAME needs a login, and the dense embedding is built from it, so a fresh fetch has neither.
NEEDS_FLAME = {"flame/flame2023_Open.pkl", "flame/mediapipe_dense_embedding.npz"}


@pytest.fixture
def empty_assets(tmp_path, monkeypatch):
    monkeypatch.setenv("NOSEME_ASSETS", str(tmp_path))
    return tmp_path


def test_missing_assets_are_reported_but_exit_code_stays_zero(empty_assets, capsys, monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    code = doctor.main([])
    out = capsys.readouterr().out
    assert code == 0
    assert out.count("MISSING") == len(doctor.ASSETS)
    assert f"0 of {len(doctor.ASSETS)} assets present" in out


def test_present_asset_is_listed_as_ok_with_its_size(empty_assets, capsys, monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    (empty_assets / "flame").mkdir()
    (empty_assets / "flame" / "head_template.obj").write_bytes(b"x" * 2048)
    doctor.main([])
    out = capsys.readouterr().out
    assert "OK       flame/head_template.obj (2.0 KB)" in out
    assert f"1 of {len(doctor.ASSETS)} assets present" in out


def test_require_gpu_fails_when_torch_sees_no_cuda_device(empty_assets, capsys, monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    assert doctor.main(["--require-gpu"]) == 1
    assert "torch cannot see a CUDA GPU" in capsys.readouterr().out


def test_vision_stack_is_importable_and_opencv_is_the_contrib_build(empty_assets, capsys, monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    doctor.main([])
    out = capsys.readouterr().out
    assert "mediapipe" in out and "(Tasks API OK)" in out
    assert "opencv-contrib-python (OK)" in out


def test_human_size_uses_binary_units():
    assert doctor.human_size(512) == "512 B"
    assert doctor.human_size(95865753) == "91.4 MB"


def test_a_missing_dense_embedding_says_how_to_build_it(empty_assets, capsys, monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    doctor.main([])
    out = capsys.readouterr().out
    assert "flame/mediapipe_dense_embedding.npz" in out
    assert "scripts/build_mediapipe_embedding.py (after FLAME)" in out


@pytest.mark.assets
def test_every_asset_that_needs_no_login_is_present():
    root = doctor.assets_dir()
    no_login = [a.rel for a in doctor.ASSETS if a.rel not in NEEDS_FLAME]
    assert [rel for rel in no_login if not (root / rel).is_file()] == []


@pytest.mark.gpu
def test_require_gpu_passes_on_the_real_gpu(empty_assets, capsys):
    assert doctor.main(["--require-gpu"]) == 0
    out = capsys.readouterr().out
    assert "scatter_add" in out and "FAIL" not in out


def test_the_smirk_files_are_listed_as_optional_and_never_count_as_missing(empty_assets, capsys, monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.delenv("NOSEME_SHAPE", raising=False)
    (empty_assets / "flame" / "FLAME2020").mkdir(parents=True)
    (empty_assets / "flame" / "FLAME2020" / "generic_model.pkl").write_bytes(b"x" * 1024)

    assert doctor.main([]) == 0

    out = capsys.readouterr().out
    assert "Optional, for NOSEME_SHAPE=smirk (not set: the landmark fit is used)" in out
    assert "absent   smirk/weights/SMIRK_em1.pt" in out
    assert "OK       flame/FLAME2020/generic_model.pkl (1.0 KB)" in out
    assert "SMIRK shape: not available, the landmark fit is used" in out
    assert out.count("MISSING") == len(doctor.ASSETS)  # the required ones only


def test_the_doctor_says_smirk_is_ready_when_its_files_and_timm_are_there(empty_assets, capsys, monkeypatch):
    monkeypatch.setenv("NOSEME_SHAPE", "smirk")
    for asset in doctor.SMIRK_ASSETS:
        (empty_assets / asset.rel).parent.mkdir(parents=True, exist_ok=True)
        (empty_assets / asset.rel).write_bytes(b"x")
    (empty_assets / "smirk" / "pylib").mkdir()  # where timm is read from when it is not installed

    assert doctor.check_smirk(empty_assets) is True

    out = capsys.readouterr().out
    assert "Optional, for NOSEME_SHAPE=smirk (set)" in out and "SMIRK shape: ready" in out


def test_the_vggt_files_are_listed_as_optional_and_ready_with_einops_read_from_the_pylib_folder(
    empty_assets, capsys, monkeypatch
):
    monkeypatch.setenv("NOSEME_SHAPE", "vggt")
    monkeypatch.setattr(
        doctor.md, "version", lambda name: (_ for _ in ()).throw(doctor.md.PackageNotFoundError())
    )

    assert doctor.check_vggt(empty_assets) is False
    out = capsys.readouterr().out
    assert "Optional, for NOSEME_SHAPE=vggt (set; it needs SMIRK's files too)" in out
    assert "absent   vggt/weights/model.safetensors" in out and "absent   einops" in out
    assert "VGGT points: not available, SMIRK's head is used as it is" in out

    for asset in doctor.VGGT_ASSETS:
        (empty_assets / asset.rel).parent.mkdir(parents=True, exist_ok=True)
        (empty_assets / asset.rel).write_bytes(b"x")
    (empty_assets / "vggt" / "pylib" / "einops").mkdir(parents=True)

    assert doctor.check_vggt(empty_assets) is True
    out = capsys.readouterr().out
    assert "einops, not installed: read from" in out and "VGGT points: ready" in out
    doctor.check_smirk(empty_assets)
    assert (
        "Optional, for NOSEME_SHAPE=smirk (set)" in capsys.readouterr().out
    )  # vggt starts from SMIRK's head
