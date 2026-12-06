"""``reconstruct``: the stage runner of docs/ML_INTERFACE.md section 2.

A stage is a function of the job. It may be a generator that yields its progress (a number between 0 and 1)
now and then: the runner reports 0 before and 1 after every stage, and each yield in between.
Any exception of a stage that is not a ``PhotoRejected`` or ``ReconstructionError`` becomes a
``ReconstructionError(stage, ...)``. ``on_progress`` is called outside that guard, so whatever it raises
(the API cancels a job that way) reaches the caller unchanged. A stage that can run longer than a second
must yield at least once a second.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from noseme_ml.pipeline.fit import SHAPE_FROM_FIT, fit_given_head, fit_head, place_views, smirk_head
from noseme_ml.pipeline.messages import FIT_PHOTO_UNUSABLE, STAGE_FAILED, STAGES
from noseme_ml.pipeline.models import Models, get_models
from noseme_ml.pipeline.report import write_report
from noseme_ml.types import CaptureSet, PhotoRejected, ReconstructionError, ReconstructionResult

SKIN_GREY = (190, 172, 163)  # the flat texture when there is nothing to bake from (a stand-in fit)
FLAT_SIZE = 256


@dataclass
class Job:
    capture: CaptureSet
    out_dir: Path
    models: Models | None = None  # loaded by the qc stage, so a load failure is a qc error
    analysis: Any = None  # qc.CaptureAnalysis
    observations: list = field(default_factory=list)  # fit.ViewObservation of each photo with a face
    # The view of each observation: a slot's name, ``extra_<i>`` for ``capture.extras[i]``, or
    # ``video_<n>`` for frame n of the video.
    views: list = field(default_factory=list)
    images: dict = field(default_factory=dict)  # view -> the decoded photo (H, W, 3), for the texture
    # (view, observation, blur score) of extras and frames: posed after the fit, where the views are picked
    waiting: list = field(default_factory=list)
    inputs: list = field(default_factory=list)  # one record per photo looked at, for report.json
    # Extras in which no face was found, by view: (width, height) and the EXIF focal length. One of them
    # may be a photo from below, which no landmark model reads: _fit looks for its camera without them.
    faceless: dict = field(default_factory=dict)
    unmarked: set = field(default_factory=set)  # the views posed without landmarks (theirs are not used)
    fit: Any = None  # pipeline.fit.HeadFit, or #7's FitResult
    shape_source: str = SHAPE_FROM_FIT  # where the face shape came from: report.json versions.shape
    texture: np.ndarray | None = None
    vertices_mm: np.ndarray | None = None  # the head as exported: the fit (hair is laid on it, in shell)
    tools: list = field(default_factory=list)  # the nose tools of tools.json, built on that head
    shell: tuple | None = (
        None  # the mesh as exported when there is hair: the head plus its locks (texture.locks)
    )
    ms: dict = field(default_factory=dict)  # milliseconds per stage


def _qc(job: Job) -> None:
    from noseme_ml.qc import analyze_capture

    job.models = get_models()  # a no-op after warmup; a cold start takes a few seconds
    job.analysis = analyze_capture(job.capture, detector=job.models.detector)
    if not job.analysis.report.ok:
        raise PhotoRejected(job.analysis.report)


def _landmarks(job: Job):
    # QC's inspection of each file is cached, so the face is not detected twice. The cache holds no pixels
    # (a 12 MP photo is 36 MB), so the photo is decoded once more for the texture.
    from noseme_ml.fit.observation import ViewObservation
    from noseme_ml.io import load_image
    from noseme_ml.qc import SETTINGS
    from noseme_ml.qc.check import inspect_photo

    azimuth = dict(SETTINGS.expected_yaw)  # the angle of each slot
    measured = {photo.view: photo.yaw_deg for photo in job.analysis.report.photos}  # QC's yaw, if it had one
    photos = [(view, path) for view, path in job.analysis.capture.photos().items() if path is not None]
    extras = list(zip(job.analysis.capture.extras, job.analysis.extras, strict=True))
    steps = len(photos) + len(extras) + bool(job.capture.video)
    shown = []  # the head transform of every photo in use: a video frame must show another view

    def angles(metrics):  # QC's quick estimate, kept for the report
        return metrics and (metrics.yaw_deg, metrics.pitch_deg, metrics.roll_deg)

    for i, (view, path) in enumerate(photos):
        if i:  # the runner has reported 0 already
            yield i / steps
        seen = inspect_photo(path, job.models.detector)
        job.images[view] = load_image(path).rgb
        found = seen.detection is not None and seen.detection.found  # no face was already a QC warning
        job.inputs.append({"source": view, "view": view if found else None, "qc": angles(seen.metrics)})
        if found:
            hints = (measured.get(view), azimuth[view])  # measured yaw first, the slot's angle second
            landmarks = seen.detection.landmarks.copy()  # the cached array is read-only; torch wants its own
            job.observations.append(ViewObservation(landmarks, seen.size, seen.focal_35mm, *hints))
            job.views.append(view)
            shown.append(seen.detection.transform)
    for i, (path, extra) in enumerate(extras):  # placed by the angle QC measured, whatever the list order
        yield (len(photos) + i) / steps
        seen, name = extra.found, None if extra.reason else f"extra_{i}"
        faceless = extra.reason == "no_face" and seen.size is not None and job.models.segmenter is not None
        name = f"extra_{i}" if faceless else name
        record = {"source": "extra", "extra_index": i, "view": name, "qc": angles(seen.metrics)}
        job.inputs.append(record | {"reason": extra.reason})
        if faceless:
            job.images[name] = load_image(path).rgb
            job.faceless[name] = (seen.size, seen.focal_35mm)
            job.waiting.append((name, None, 0.0))
        elif name:
            job.images[name] = load_image(path).rgb
            landmarks = seen.detection.landmarks.copy()
            hint = seen.metrics.yaw_deg
            view = ViewObservation(landmarks, seen.size, seen.focal_35mm, hint)
            job.waiting.append((name, view, seen.metrics.blur_score))
            shown.append(seen.detection.transform)
    if job.capture.video:
        from noseme_ml.pipeline.video import pick_frames

        frames = pick_frames(job.capture.video, job.models.detector, shown)
        while True:
            try:
                yield (steps - 1 + next(frames)) / steps
            except StopIteration as done:
                frames = done.value
                break
        for frame in frames:
            name = None if frame.reason else f"video_{frame.index}"
            record = {"source": "video", "frame": frame.index, "time_s": round(frame.time_s, 2)}
            job.inputs.append(record | {"view": name, "qc": angles(frame.metrics), "reason": frame.reason})
            if name:  # a frame has no EXIF: the fit's focal length of a phone's main camera stands in
                job.images[name] = frame.rgb
                seen = ViewObservation(frame.detection.landmarks, frame.size, None, frame.metrics.yaw_deg)
                job.waiting.append((name, seen, frame.metrics.blur_score))


def _fit(job: Job):
    from noseme_ml.fit.observation import FitError
    from noseme_ml.qc.messages import VIEW_LABEL

    head = None  # SMIRK's head from the front photo: only with NOSEME_SHAPE=smirk and SMIRK on this machine
    if "front" in job.views and "front" in job.images:
        head = smirk_head(job.images["front"], job.observations[job.views.index("front")].landmarks_px)
    try:
        if head is None:
            job.fit = fit_head(job.observations, job.models)
        else:
            from noseme_ml.fit.smirk import VERSION

            job.fit, job.shape_source = fit_given_head(job.observations, head), VERSION
    except FitError as error:  # the real fit says which photo is no face: the user retakes that one
        label = VIEW_LABEL[job.views[error.view]]
        raise ReconstructionError(
            "fit", FIT_PHOTO_UNUSABLE.format(view=label[0].upper() + label[1:])
        ) from error
    # The slot photos made the head. Each extra now gets its camera on that head, from its own landmarks
    # (fit/place.py says why it has no part in the shape). One that no pose explains is left out, and of
    # the rest at most 12 are used, spread over the angles (pipeline/pick.py).
    from noseme_ml.landmarks.pose import camera_angles
    from noseme_ml.pipeline.pick import pick_views

    cameras = list(getattr(job.fit, "cameras", ()))
    placed = [None] * len(job.waiting)
    if cameras and job.waiting:
        with_face = [seen for _, seen, _ in job.waiting if seen is not None]
        found = iter(place_views(job.fit, with_face) if with_face else [])
        placed = [None if seen is None else next(found) for _, seen, _ in job.waiting]
        yield 0.5
        placed = yield from _believed(job, cameras, placed)
    posed = [(*view, camera) for view, camera in zip(job.waiting, placed, strict=True) if camera is not None]
    angles = [camera_angles(camera.rotation)[:2] for *_, camera in posed]
    taken = [camera_angles(camera.rotation)[:2] for camera in cameras]
    picked = sorted(pick_views(angles, [blur for _, _, blur, _ in posed], taken))  # in the inputs' order
    for name, seen, _, camera in (posed[i] for i in picked):
        job.views.append(name)
        job.observations.append(seen)
        cameras.append(camera)
    covered = {view[0] for view in posed} - set(job.views)  # posed, and another view shows the same
    for record in job.inputs:
        if record["view"] in covered:
            record["reason"] = "duplicate"
    for name, _, _ in job.waiting:
        if name not in job.views:
            del job.images[name]
    if picked:
        job.fit = replace(job.fit, cameras=cameras)


def _believed(job: Job, cameras: list, placed: list):
    """``placed`` with only the cameras their photos bear out (texture/views.py). A generator, like a
    stage. Landmarks found on a throat or a collar pose the head anywhere, and such a photo must reach
    neither the nose's outline, nor the hair, nor the texture. A photo whose landmarks gave no camera that
    holds, or that had no face to find, may be one from below: its camera is then looked for without
    landmarks. ``None``: left out."""
    if job.models.flame is None:  # a stand-in fit: its cameras are not real ones
        return placed
    from noseme_ml.texture.views import Trusted

    photos = [job.images[view] for view in job.views]
    trusted = Trusted(job.fit.vertices_mm, job.models.mesh.flame_faces, photos, cameras)
    believed = []
    for i, ((name, seen, _), camera) in enumerate(zip(job.waiting, placed, strict=True)):
        if camera is None or not trusted.fits(job.images[name], camera):
            yield 0.5 + 0.5 * i / len(placed)  # the search takes about a second
            camera = _from_below(job, trusted, name, seen)
        believed.append(camera)
    return believed


def below_the_jaw(vertices_mm: np.ndarray, masks: dict) -> np.ndarray:
    """(V,) bool: the neck and everything else under the jaw. With the head tipped back it is not where
    the head model, whose neck is straight, has it."""
    low = vertices_mm[:, 1] < vertices_mm[masks["face"], 1].min() - 10.0
    return masks["neck"] | masks["boundary"] | low


def _from_below(job: Job, trusted, name: str, seen):
    """The camera of a photo from below, found without landmarks, or ``None``."""
    from noseme_ml.fit.camera import focal_px
    from noseme_ml.fit.init import azimuth_of
    from noseme_ml.fit.result import ViewCamera
    from noseme_ml.texture.views import pose_from_below

    models = job.models
    if models.segmenter is None or not models.masks:
        return None
    size, focal_35mm = (seen.image_size, seen.focal_35mm) if seen is not None else job.faceless[name]
    focal = focal_px(focal_35mm, *size) * getattr(job.fit, "focal_factor", 1.0)
    masks = {k: np.asarray(v.cpu() if hasattr(v, "cpu") else v) for k, v in models.masks.items()}
    image = job.images[name]
    below = below_the_jaw(job.fit.vertices_mm, masks)
    found = pose_from_below(trusted, below, image, models.segmenter.classes(image), focal)
    if found is None:
        return None
    rotation, translation, _ = found
    job.unmarked.add(name)
    center = (size[0] / 2, size[1] / 2)
    azimuth = azimuth_of(rotation, translation)
    return ViewCamera(rotation, translation, focal, center, tuple(size), azimuth, float("nan"))


def _nose(job: Job):
    if job.models.flame is None or not getattr(job.fit, "cameras", ()):  # a stand-in fit: nothing to refine
        return
    from dataclasses import replace

    from noseme_ml.nose.stage import refine_head

    head = yield from refine_head(job.fit, job.observations, job.models, job.views, job.images)
    job.fit = replace(job.fit, vertices_mm=head)


def _texture(job: Job):
    cameras = getattr(job.fit, "cameras", ())
    if job.models.texels is None or not cameras:  # nothing to project with: flat skin
        job.texture = np.full((FLAT_SIZE, FLAT_SIZE, 3), SKIN_GREY, dtype=np.uint8)
        return
    import torch
    import trimesh

    from noseme_ml.export.mesh import vertex_normals
    from noseme_ml.texture.bake import TextureBaker, under_chin
    from noseme_ml.texture.hair import beard_zone, grow_hair, hair_thickness, hair_zone
    from noseme_ml.texture.locks import hair_locks, lock_shade

    models, vertices = job.models, job.fit.vertices_mm
    surface, thickness, shown = vertices, None, []  # the hair's outer surface: there the photos are read
    mesh, steps = models.mesh, len(cameras) + 2
    classes = {view: None for view in job.views}  # what each photo shows: background, hair, skin, clothes
    if models.segmenter is not None:
        classes = {view: models.segmenter.classes(job.images[view]) for view in job.views}
    yield 1 / steps
    masks = {k: np.asarray(v.cpu() if hasattr(v, "cpu") else v) for k, v in models.masks.items()}
    regions = {}
    if masks:
        eyeballs, ears = (
            masks["left_eyeball"] | masks["right_eyeball"],
            masks["left_ear"] | masks["right_ear"],
        )
        scalp = hair_zone(vertices, masks["scalp"], ears)
        named = {"scalp": scalp, "eyes": masks["eye_region"] | eyeballs, "eyeballs": eyeballs, "ears": ears}
        flat = trimesh.Trimesh(vertices, mesh.flame_faces, process=False).vertex_normals
        zone = beard_zone(vertices, mesh.flame_faces, masks)
        named["beard"] = under_chin(vertices, np.asarray(flat), masks["neck"], zone)
        # A photo from below has the head tipped back: it shows the chin's underside, but the neck is not
        # where the head model has it.
        named["bent"] = below_the_jaw(vertices, masks) & ~named["beard"]
        regions = {name: mesh.split(mask.astype(float)) for name, mask in named.items()}
        if models.segmenter is not None:
            # The hair goes by the photos that landmarks posed: from below the hair hardly shows, and the
            # outline of a bent neck is not the head model's.
            fitted = zip(job.views, cameras, strict=True)
            shown = [(classes[view], camera) for view, camera in fitted if view not in job.unmarked]
            thickness = hair_thickness(vertices, mesh.flame_faces, scalp, shown)
            surface = grow_hair(vertices, mesh.flame_faces, thickness, shown)
    job.vertices_mm = vertices  # the head never moves: the hair is laid on it
    device = "cuda" if torch.cuda.is_available() else "cpu"
    points, normals = mesh.split(surface), vertex_normals(surface, mesh)
    baker = TextureBaker(
        models.texels, mesh, points, normals, device, regions=regions, anchors=_anchors(mesh)
    )
    # A view without landmarks (one posed without them, or in tests) bakes without the eye openings and
    # irises, and is not shifted by them.
    marked = zip(job.views, job.observations, strict=False)
    landmarks = {v: seen.landmarks_px for v, seen in marked if seen is not None and v not in job.unmarked}
    for i, (view, camera) in enumerate(zip(job.views, cameras, strict=True)):  # the front photo comes first
        yield (i + 1) / steps
        photo = job.images[view]
        baker.add(
            photo,
            camera.rotation,
            camera.translation,
            camera.focal_px,
            camera.center_px,
            classes[view],
            landmarks.get(view),
            "bent" if view in job.unmarked and "bent" in regions else None,
        )
    yield (steps - 1) / steps

    def layers(hair: torch.Tensor) -> torch.Tensor:
        """The hair as locks on the head, now that the texture says where the hair is; and their shade."""
        size = models.texels.size
        image = torch.ones(size * size, device=hair.device)
        image[torch.as_tensor(models.texels.index, dtype=torch.long, device=hair.device)] = hair
        # A few texels in from the hair's edge: there the texture is hair for sure, not half skin.
        margin = max(1, size // 512)
        image = -torch.nn.functional.max_pool2d(-image.view(1, 1, size, size), 2 * margin + 1, 1, margin)
        image = image[0, 0].cpu().numpy()
        locks = hair_locks(mesh, vertices, surface, thickness, scalp, image, shown)
        if locks is None:
            return torch.ones_like(hair)
        job.shell = locks.shell
        return lock_shade(locks, models.texels, hair)

    job.texture = baker.finish(layers if thickness is not None else None)


_EMBEDDINGS: dict = {}  # the landmark embedding file, read once


def _anchors(mesh) -> tuple | None:
    """Where the MediaPipe landmarks sit on the head, for the bake: (numbers, FLAME corners, weights).
    ``None`` without the embedding file (tests with stand-in models)."""
    from noseme_ml.doctor import assets_dir
    from noseme_ml.embedding import Embedding

    path = assets_dir() / "flame" / "mediapipe_dense_embedding.npz"
    if path not in _EMBEDDINGS:
        _EMBEDDINGS[path] = Embedding.load(path) if path.is_file() else None
    embedding = _EMBEDDINGS[path]
    if embedding is None:
        return None
    return embedding.landmark_indices, mesh.flame_faces[embedding.face_idx], embedding.bary


def _tools(job: Job) -> None:
    from noseme_ml.tools.build import build_tools

    vertices = job.vertices_mm if job.vertices_mm is not None else job.fit.vertices_mm
    job.tools = build_tools(vertices, job.models.mesh.flame_faces, job.models.mesh)


def _export(job: Job):
    from noseme_ml.export import write_json_files, write_mesh_files

    vertices = job.vertices_mm if job.vertices_mm is not None else job.fit.vertices_mm
    write_mesh_files(job.out_dir, job.models.mesh, vertices, job.texture, job.shell)
    yield 0.5
    count = len(job.shell[0]) if job.shell is not None else None  # the hair's extra vertices count too
    write_json_files(job.out_dir, job.models.mesh, vertices, job.tools, count)


STAGE_FUNCTIONS = dict(
    zip(STAGES, (_qc, _landmarks, _fit, _nose, _texture, _tools, _export), strict=True),
)


def _guarded(stage: str, call: Callable[[], Any]) -> Any:
    try:
        return call()
    except (PhotoRejected, ReconstructionError):
        raise
    except Exception as error:
        raise ReconstructionError(stage, STAGE_FAILED[stage]) from error


def reconstruct(
    capture: CaptureSet, out_dir: str | Path, on_progress: Callable[[str, float], None] | None = None
) -> ReconstructionResult:
    """Write the output folder of docs/ML_INTERFACE.md section 3 into ``out_dir``.

    Raises ``PhotoRejected`` when QC finds an error, ``ReconstructionError(stage, message)`` for anything else
    that goes wrong, and whatever ``on_progress`` raises. The qc stage loads the models if ``warmup`` did not.
    """
    notify = on_progress or (lambda stage, fraction: None)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    job = Job(capture, out_dir)
    for name, stage in STAGE_FUNCTIONS.items():
        notify(name, 0.0)
        start = time.perf_counter()
        steps = stage and _guarded(name, lambda stage=stage: stage(job))
        while steps and (fraction := _guarded(name, lambda steps=steps: next(steps, None))) is not None:
            notify(name, fraction)
        job.ms[name] = (time.perf_counter() - start) * 1000
        notify(name, 1.0)
    _guarded("export", lambda: write_report(job))  # last: it holds the time of every stage
    return ReconstructionResult(out_dir, sorted(p.name for p in out_dir.iterdir()), dict(job.ms))
