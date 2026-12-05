"""QC warning codes: default severity and Turkish text, exactly as in ``docs/ML_INTERFACE.md`` section 8.

A test compares this table with the table in the document, so the two cannot drift apart.
"""

from __future__ import annotations

from noseme_ml.types import QCView, QCWarning, Severity, View, WarningCode

# code: (severity, text). Placeholders in braces are filled from the warning's ``params``.
TABLE: dict[WarningCode, tuple[Severity, str]] = {
    "missing_photo": ("error", "Zorunlu fotoğraf eksik: {view}."),
    "unsupported_file": ("error", "Bu dosya açılamadı. JPEG, PNG ya da HEIC yükleyin."),
    "no_face": ("error", "Bu fotoğrafta yüz bulunamadı."),
    "wrong_pose": (
        "error",
        "Bu fotoğraftaki baş açısı {measured}°. Bu alan için yaklaşık {expected}° gerekli.",
    ),
    "multiple_faces": ("warning", "Fotoğrafta birden fazla yüz var. En büyük yüz kullanıldı."),
    "swapped_sides": ("info", "Sağ ve sol çapraz fotoğraflar yer değiştirmiş. Düzelttik."),
    "blurry": ("warning", "Fotoğraf bulanık. Daha net bir fotoğraf sonucu iyileştirir."),
    "too_dark": ("warning", "Fotoğraf çok karanlık. Daha aydınlık bir yerde çekin."),
    "too_bright": ("warning", "Fotoğraf çok parlak. Doğrudan ışıktan kaçının."),
    "uneven_light": ("warning", "Işık yüzün bir tarafında çok güçlü. Eşit ışık kullanın."),
    "face_too_small": ("warning", "Yüz kadrajda küçük. Telefonu biraz yaklaştırın."),
    "low_resolution": ("warning", "Fotoğraf çözünürlüğü düşük."),
    "not_neutral": ("warning", "Yüz ifadesi nötr değil. Ağız kapalı, rahat bir ifade kullanın."),
    "glasses": ("warning", "Gözlük var gibi görünüyor. Gözlüksüz çekin."),
    "forehead_covered": ("warning", "Alın saçla kapalı olabilir. Saçı geri alın."),
    "video_unusable": ("info", "Video kullanılamadı. Model yalnız fotoğraflardan üretildi."),
    "extra_no_face": ("warning", "Bu ek fotoğrafta yüz ya da baş açısı bulunamadı. Fotoğraf kullanılmadı."),
    "extra_duplicate": ("warning", "Bu ek fotoğraf başka bir fotoğrafla neredeyse aynı. Kullanılmadı."),
}

# What the user reads for {view} in ``missing_photo``.
VIEW_LABEL: dict[View, str] = {
    "front": "ön",
    "right45": "sağ çapraz (45°)",
    "left45": "sol çapraz (45°)",
    "right90": "sağ profil",
    "left90": "sol profil",
}


def make_warning(
    code: WarningCode,
    view: QCView | None = None,
    severity: Severity | None = None,
    extra_index: int | None = None,
    **params: str | float | int,
) -> QCWarning:
    """A warning with the table's text. ``severity`` overrides the default; ``params`` go to text and JSON."""
    default, text = TABLE[code]
    shown = dict(params)
    if code == "missing_photo":
        shown["view"] = VIEW_LABEL[view]  # type: ignore[index]
    return QCWarning(
        code=code,
        severity=severity or default,
        view=view,
        extra_index=extra_index,
        message=text.format(**shown),
        params=params or None,
    )
