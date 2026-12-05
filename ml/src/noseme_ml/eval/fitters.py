"""The fitters the harness can score, behind one adapter: ``make_fit(name, world)`` gives ``(name, FitFn)``.

A ``FitFn`` takes the photos (``ViewObservation`` list) and returns the head in mm in the contract head frame
(an array, or a ``Head`` that also says its scale). Swapping the fitter is changing ``fitter_class`` and
``real_fit``; the harness and the CLI do not know which one runs.
"""

from __future__ import annotations

from noseme_ml.eval.harness import FitFn, Head, World

NAMES = ("auto", "mean", "fitter")


def fitter_class():
    """#7's ``noseme_ml.fit.Fitter`` (never edited from here), or ``None`` if it is not on master."""
    try:
        from noseme_ml.fit import Fitter
    except ImportError:
        return None
    return Fitter


def real_fit(device: str | None = None) -> FitFn | None:
    cls = fitter_class()
    if cls is None:
        return None
    fitter = cls.load(device)

    def fit(views):
        result = fitter.fit(views)
        return Head(result.vertices_mm, result.scale)

    return fit


def make_fit(name: str, world: World, device: str | None = None) -> tuple[str, FitFn]:
    """The fit function for ``name`` and the name it really is: ``auto`` is ``fitter`` when there is one.

    ``mean`` is the baseline: the FLAME mean head (shape 0, neutral), whatever the photos show.
    """
    if name not in NAMES:
        raise ValueError(f"unknown fitter {name!r}, choose from {NAMES}")
    if name in ("auto", "fitter") and (fit := real_fit(device)) is not None:
        return "fitter", fit
    if name == "fitter":
        raise LookupError("noseme_ml.fit.Fitter is not on master yet")
    head = world.mean_head
    return "mean", lambda views: head


def release() -> None:
    """Give the GPU back: drop the models the Fitter loaded, if it was used."""
    if (cls := fitter_class()) is not None:
        cls.unload()
