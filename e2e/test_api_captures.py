"""docs/API.md 3.1 health and limits, 3.2 capture and its upload errors."""

import importlib.util

import pytest
from conftest import check_error, check_schema, ok, picture
from PIL import Image

SLOTS = ("front", "right45", "left45", "right90", "left90", "video")
MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom\x00\x00\x00\x08mdat"  # invented ISO media headers
MOV = b"\x00\x00\x00\x14ftypqt  \x00\x00\x00\x00qt  \x00\x00\x00\x08mdat"
HEIF = importlib.util.find_spec("pillow_heif")
if HEIF:
    importlib.import_module("pillow_heif").register_heif_opener()
EXIF = Image.Exif()
EXIF[0x0112] = 6  # Orientation: turn 90 degrees to view
NO_HEIC = pytest.mark.skipif(not HEIF, reason="Pillow cannot write HEIC without pillow_heif")
UNSUPPORTED_PHOTO = "Bu dosya açılamadı. JPEG, PNG ya da HEIC yükleyin."  # docs/API.md 4.1
UNSUPPORTED_VIDEO = "Bu video açılamadı. MP4 ya da MOV yükleyin."
TOO_LARGE = "Dosya çok büyük. En fazla {max_mb} MB yükleyebilirsiniz."


def test_health_limits_and_a_new_capture(api):
    health, limits = ok(api.http.get("/healthz")), ok(api.http.get("/api/v1/limits"))
    check_schema(health, "api_health")
    check_schema(limits, "api_limits")
    assert health["pipeline"] == "fake" and limits["photo"]["max_bytes"] == 20 * 2**20  # the default
    capture = api.capture()
    check_schema(capture, "api_capture")
    assert capture["inputs"] == dict.fromkeys(SLOTS) and not (
        capture["qc"] or capture["extras"] or capture["ready"] or capture["job_id"]
    )
    assert ok(api.http.get(f"/api/v1/captures/{capture['id']}")) == capture


@pytest.mark.parametrize(
    ("slot", "data", "stored"),
    [
        *((s, picture(), "image/jpeg") for s in SLOTS[:5]),
        ("front", picture("PNG"), "image/png"),
        ("front", picture(exif=EXIF.tobytes()), "image/jpeg"),
        ("video", MP4, "video/mp4"),
        ("video", MOV, "video/quicktime"),
        pytest.param("front", HEIF and picture("HEIF"), "image/heic", marks=NO_HEIC),
    ],
    ids=[*SLOTS[:5], "png", "exif-rotated", "mp4", "mov", "heic"],
)
def test_upload_is_stored_with_the_type_of_its_first_bytes_not_its_name(api, slot, data, stored):
    capture = ok(api.put(api.capture()["id"], slot, data, name="named.jpg"))
    check_schema(capture, "api_capture")
    assert (capture["inputs"][slot]["type"], capture["inputs"][slot]["bytes"]) == (stored, len(data))


@pytest.mark.parametrize(
    ("slot", "data"),
    [("front", bytes(range(256)) * 8), ("front", picture("GIF")), ("front", MP4), ("video", picture())],
    ids=["random-bytes", "gif", "video-in-photo-slot", "jpeg-in-video-slot"],
)
def test_a_wrong_file_type_is_unsupported_whatever_its_name(api, slot, data):
    cid = api.capture()["id"]
    name = "a.mp4" if slot == "video" else "a.jpg"
    message = check_error(api.put(cid, slot, data, name=name), 415, "unsupported_file")["message"]
    assert message == (UNSUPPORTED_VIDEO if slot == "video" else UNSUPPORTED_PHOTO)  # docs/API.md 4.1
    assert ok(api.http.get(f"/api/v1/captures/{cid}"))["inputs"][slot] is None


def test_replace_a_slot_then_delete_one_so_a_view_is_missing(api):
    cid, png = api.ready_capture()["id"], picture("PNG", size=(80, 60))
    replaced = ok(api.put(cid, "front", png))["inputs"]["front"]
    assert (replaced["type"], replaced["bytes"]) == ("image/png", len(png))
    after = ok(api.http.delete(f"/api/v1/captures/{cid}/inputs/left45"))
    check_schema(after, "api_capture")
    assert after["inputs"]["left45"] is None and after["ready"] is False
    missing = [
        (w["severity"], w.get("view")) for w in after["qc"]["warnings"] if w["code"] == "missing_photo"
    ]
    assert missing == [("error", "left45")]
    check_error(api.http.post(f"/api/v1/captures/{cid}/jobs"), 409, "not_ready")


def post_extra(api, cid, data):
    return api.http.post(f"/api/v1/captures/{cid}/extras", files={"file": ("x.jpg", data, "image/jpeg")})


def extra_places(capture):
    return sorted(p["extra_index"] for p in capture["qc"]["photos"] if p["view"] == "extra")


def test_extras_come_with_an_id_and_a_qc_entry_and_leave_by_id_without_blocking_the_job(api):
    cid = api.ready_capture()["id"]
    answers = [post_extra(api, cid, picture(fmt, seed=i)) for i, fmt in enumerate(("JPEG", "PNG", "JPEG"))]
    bodies = [ok(a, 201) for a in answers]
    for body in bodies:
        check_schema(body, "api_capture")
    ids = [x["id"] for x in bodies[-1]["extras"]]
    assert [a.headers["location"] for a in answers] == [f"/api/v1/captures/{cid}/extras/{i}" for i in ids]
    assert [x["type"] for x in bodies[-1]["extras"]] == ["image/jpeg", "image/png", "image/jpeg"]
    assert (extra_places(bodies[-1]), bodies[-1]["ready"]) == ([0, 1, 2], True)
    after = ok(api.http.delete(f"/api/v1/captures/{cid}/extras/{ids[1]}"))
    check_schema(after, "api_capture")
    assert ([x["id"] for x in after["extras"]], extra_places(after)) == ([ids[0], ids[2]], [0, 1])
    check_error(api.http.delete(f"/api/v1/captures/{cid}/extras/{ids[1]}"), 404, "not_found")
    assert api.wait_job(api.start_job(cid)["id"])[-1]["status"] == "done"
    assert api.http.delete(f"/api/v1/captures/{cid}").status_code == 204
    check_error(post_extra(api, cid, picture()), 404, "not_found")


@pytest.mark.parametrize("data", [MP4, picture("GIF")], ids=["video", "gif"])
def test_an_extra_that_is_not_a_photo_is_unsupported_and_not_kept(api, data):
    cid = api.capture()["id"]
    assert check_error(post_extra(api, cid, data), 415, "unsupported_file")["message"] == UNSUPPORTED_PHOTO
    assert ok(api.http.get(f"/api/v1/captures/{cid}"))["extras"] == []


@pytest.fixture(scope="module")
def small(start_api):
    return start_api(NOSEME_PHOTO_MAX_MB="1", NOSEME_VIDEO_MAX_MB="1", NOSEME_JOB_TIMEOUT_S="30")


def test_limits_follow_the_settings(small):
    limits = ok(small.http.get("/api/v1/limits"))
    assert [limits["photo"]["max_bytes"], limits["video"]["max_bytes"], limits["job_timeout_s"]] == [
        2**20
    ] * 2 + [30]


@pytest.mark.xfail(reason="#194: Windows unlinks an open .part file -> 500 instead of 413", strict=False)
@pytest.mark.parametrize(("slot", "head"), [("front", picture()), ("video", MP4)], ids=["photo", "video"])
def test_a_file_over_the_limit_is_too_large(small, slot, head):
    response = small.put(small.capture()["id"], slot, head + bytes(2**20 + 1 - len(head)))
    error = check_error(response, 413, "file_too_large")
    assert (error["params"]["max_mb"], error["message"]) == (1, TOO_LARGE.format(max_mb=1))


def test_an_extra_over_the_photo_limit_is_too_large_at_the_door(small):
    cid = small.capture()["id"]
    head = picture()  # 1 MB plus the 64 KB the door allows for the multipart wrapping, plus one byte
    response = post_extra(small, cid, head + bytes(2**20 + 2**16 + 1 - len(head)))
    error = check_error(response, 413, "file_too_large")
    assert (error["params"]["max_mb"], ok(small.http.get(f"/api/v1/captures/{cid}"))["extras"]) == (1, [])
