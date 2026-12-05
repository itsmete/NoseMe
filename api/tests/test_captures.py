import io
import logging

import pytest

from noseme_api.errors import ApiError
from noseme_api.guard import OVERHEAD
from noseme_api.pipeline.base import SLOTS
from noseme_api.routes.captures import receive
from noseme_api.store import REQUIRED

MB = 1024 * 1024
JPEG = b"\xff\xd8\xff\xe0"
PNG = b"\x89PNG\r\n\x1a\n"
MP4 = b"\x00\x00\x00\x18ftypmp42"
PHOTO_TEXT = "Bu dosya açılamadı. JPEG, PNG ya da HEIC yükleyin."
VIDEO_TEXT = "Bu video açılamadı. MP4 ya da MOV yükleyin."


class StubPipeline:
    """Shaped like the interface of the card. `blurry` makes the report not ok, whatever is filled.
    `extras` keeps the file names of the extras the last QC got, in the order it got them."""

    name, blurry, extras = "fake", False, None

    def warmup(self):
        pass

    def check_photos(self, inputs):
        assert list(inputs) == [*SLOTS, "extras"]
        warnings = [{"code": "missing_photo", "severity": "error", "view": s, "message": f"Eksik: {s}."}
                    for s in REQUIRED if inputs[s] is None]  # fmt: skip
        if self.blurry:
            warnings.append({"code": "blurry", "severity": "error", "view": "front", "message": "Bulanık."})
        photos = [{"view": s, "face_found": True} for s in SLOTS if inputs[s]]
        self.extras = [path.name for path in inputs["extras"]]
        photos += [{"view": "extra", "extra_index": i, "face_found": True} for i in range(len(self.extras))]
        return {"version": "1.0", "ok": not warnings, "photos": photos, "warnings": warnings}


@pytest.fixture(autouse=True)
def pipeline(client):
    client.app.state.pipeline = StubPipeline()
    return client.app.state.pipeline


@pytest.fixture
def capture_id(client):
    return client.post("/api/v1/captures").json()["id"]


def limit(client, **limits):  # the store is made on first use, so this works before the first request
    client.app.state.settings = client.app.state.settings.model_copy(update=limits)


def put(client, capture_id, slot, data=JPEG, name="photo.jpg", mime="image/jpeg"):
    return client.put(f"/api/v1/captures/{capture_id}/inputs/{slot}", files={"file": (name, data, mime)})


def post_extra(client, capture_id, data=JPEG):
    return client.post(f"/api/v1/captures/{capture_id}/extras", files={"file": ("x.jpg", data, "image/jpeg")})


def files_of(client, capture_id):
    folder = client.app.state.settings.data_dir / "captures" / capture_id / "inputs"
    return sorted(p.name for p in folder.iterdir())


def test_create_answers_201_with_an_empty_capture_and_get_answers_the_same(client, check_schema):
    r = client.post("/api/v1/captures")
    body = r.json()
    assert r.status_code == 201 and len(body["id"]) == 22 and set(body["inputs"].values()) == {None}
    assert (body["qc"], body["ready"], body["job_id"]) == (None, False, None)
    check_schema("api_capture", body)
    assert client.get(f"/api/v1/captures/{body['id']}").json() == body


def test_put_takes_the_type_from_the_bytes_not_the_name_or_browser(client, capture_id, check_schema, caplog):
    with caplog.at_level(logging.DEBUG):
        r = put(client, capture_id, "front", JPEG + b"abc", "alice-face.png", "image/png")
    assert r.status_code == 200
    check_schema("api_capture", r.json())
    assert (r.json()["inputs"]["front"]["type"], r.json()["inputs"]["front"]["bytes"]) == ("image/jpeg", 7)
    assert [w["view"] for w in r.json()["qc"]["warnings"]] == ["right45", "left45"]  # the empty slots
    assert files_of(client, capture_id) == ["front.jpg"] and "alice" not in caplog.text


@pytest.mark.parametrize(
    ("slot", "data", "text"),
    [("front", b"just some text", PHOTO_TEXT), ("front", b"", PHOTO_TEXT), ("right90", MP4, PHOTO_TEXT),
     ("video", JPEG, VIDEO_TEXT), ("video", b"", VIDEO_TEXT)],
    ids=["text", "empty file", "video in photo slot", "photo in video slot", "empty video"],
)  # fmt: skip
def test_a_wrong_type_is_415_with_the_photo_or_video_text(client, capture_id, check_schema, slot, data, text):
    r = put(client, capture_id, slot, data, "x.jpg", "image/jpeg")
    error = r.json()["error"]
    assert (r.status_code, error["code"], error["message"]) == (415, "unsupported_file", text)
    check_schema("api_error", r.json())
    assert files_of(client, capture_id) == []


@pytest.mark.parametrize(
    ("slot", "head", "size", "status"),
    [
        ("front", JPEG, MB, 200),
        ("front", JPEG, MB + 1, 413),
        ("video", MP4, MB + 1, 200),
        ("video", MP4, 2 * MB + 1, 413),
    ],
    ids=["photo at limit", "photo one byte over", "video over photo limit", "video over its limit"],
)
def test_the_limit_is_per_kind_and_a_file_over_it_is_413_and_not_kept(
    client, capture_id, check_schema, slot, head, size, status
):
    limit(client, photo_max_mb=1, video_max_mb=2)
    r = put(client, capture_id, slot, head.ljust(size, b"\0"))
    assert r.status_code == status
    if status == 413:
        assert r.json()["error"]["params"] == {"max_mb": 1 if slot == "front" else 2}
        check_schema("api_error", r.json())
        assert files_of(client, capture_id) == []


def test_reading_stops_at_the_limit_instead_of_taking_the_whole_upload(tmp_path):
    class Endless(io.RawIOBase):
        reads = 0

        def read(self, size=-1):
            self.reads += 1
            return (JPEG + b"\0" * MB)[:size]

    source = Endless()
    with pytest.raises(ApiError) as error:
        receive(source, "front", 3, tmp_path)
    # 3 MB fit; the 4th read goes over, and nothing is read after it
    assert (error.value.code, source.reads, list(tmp_path.iterdir())) == ("file_too_large", 4, [])


def test_put_again_replaces_the_file_and_removing_a_slot_deletes_it(client, capture_id, check_schema):
    put(client, capture_id, "front", JPEG)
    r = put(client, capture_id, "front", PNG + b"x")
    assert (r.json()["inputs"]["front"]["type"], files_of(client, capture_id)) == ("image/png", ["front.png"])
    r = client.delete(f"/api/v1/captures/{capture_id}/inputs/front")
    check_schema("api_capture", r.json())
    assert (r.status_code, r.json()["inputs"]["front"], files_of(client, capture_id)) == (200, None, [])
    assert [w["view"] for w in r.json()["qc"]["warnings"]] == ["front", "right45", "left45"]  # QC ran again
    assert client.delete(f"/api/v1/captures/{capture_id}/inputs/video").status_code == 200  # empty slot


@pytest.mark.parametrize(("blurry", "ready"), [(False, True), (True, False)], ids=["ok", "error"])
def test_ready_needs_the_three_required_photos_and_an_ok_report(client, capture_id, pipeline, blurry, ready):
    pipeline.blurry = blurry
    heic = b"\x00\x00\x00\x18ftypheic"
    answers = [put(client, capture_id, slot, data).json() for slot, data in
               [("front", JPEG), ("right45", PNG), ("left45", heic)]]  # fmt: skip
    assert [a["ready"] for a in answers] == [False, False, ready]
    assert answers[-1]["inputs"]["left45"]["type"] == "image/heic"


def test_an_extra_answers_201_with_its_location_and_qc_gets_the_extras_in_the_order_they_came(
    client, capture_id, check_schema, pipeline
):
    answers = [post_extra(client, capture_id, data) for data in (JPEG, PNG + b"x")]
    body = answers[-1].json()
    check_schema("api_capture", body)
    ids = [x["id"] for x in body["extras"]]
    url = f"/api/v1/captures/{capture_id}/extras/"
    assert [a.status_code for a in answers] == [201, 201] and len(set(ids)) == 2
    assert [a.headers["Location"] for a in answers] == [url + i for i in ids]
    assert [(x["type"], x["bytes"]) for x in body["extras"]] == [("image/jpeg", 4), ("image/png", 9)]
    assert pipeline.extras == [f"{ids[0]}.jpg", f"{ids[1]}.png"]
    assert files_of(client, capture_id) == sorted(pipeline.extras)
    assert [p["extra_index"] for p in body["qc"]["photos"]] == [0, 1] and body["ready"] is False


def test_removing_an_extra_by_id_moves_the_later_ones_up_and_runs_qc_again(
    client, capture_id, check_schema, pipeline
):
    ids = [post_extra(client, capture_id).headers["Location"].rsplit("/", 1)[1] for _ in range(3)]
    r = client.delete(f"/api/v1/captures/{capture_id}/extras/{ids[0]}")
    check_schema("api_capture", r.json())
    assert (r.status_code, [x["id"] for x in r.json()["extras"]]) == (200, ids[1:])
    assert pipeline.extras == [f"{i}.jpg" for i in ids[1:]]  # QC ran again: extra_index 0 is ids[1] now
    assert files_of(client, capture_id) == sorted(pipeline.extras)
    again = client.delete(f"/api/v1/captures/{capture_id}/extras/{ids[0]}")
    assert (again.status_code, again.json()["error"]["code"]) == (404, "not_found")


@pytest.mark.parametrize("extra_id", ["A" * 22, "short", "front", "..%2Ffront.jpg"])
def test_an_extra_id_that_is_not_in_the_capture_is_404_and_touches_no_file(
    client, capture_id, check_schema, extra_id
):
    put(client, capture_id, "front")
    r = client.delete(f"/api/v1/captures/{capture_id}/extras/{extra_id}")
    assert (r.status_code, r.json()["error"]["code"]) == (404, "not_found")
    assert files_of(client, capture_id) == ["front.jpg"]
    check_schema("api_error", r.json())


@pytest.mark.parametrize(
    ("data", "status", "text"),
    [(MP4, 415, PHOTO_TEXT), (b"", 415, PHOTO_TEXT),
     (JPEG.ljust(MB + OVERHEAD + 1, b"\0"), 413, "Dosya çok büyük. En fazla 1 MB yükleyebilirsiniz.")],
    ids=["video", "empty", "over the photo limit at the door"],
)  # fmt: skip
def test_an_extra_is_a_photo_within_the_photo_limit_or_it_is_refused_and_not_kept(
    client, capture_id, check_schema, data, status, text
):
    limit(client, photo_max_mb=1, video_max_mb=2)  # under the video limit, over the photo one
    r = post_extra(client, capture_id, data)
    check_schema("api_error", r.json())
    assert (r.status_code, r.json()["error"]["message"]) == (status, text)
    assert files_of(client, capture_id) == []
    assert client.get(f"/api/v1/captures/{capture_id}").json()["extras"] == []
    assert post_extra(client, "A" * 22).status_code == 404  # and an unknown capture


def test_a_missing_pipeline_is_500_and_no_file_is_left(client, capture_id):  # the case before slice C merges
    del client.app.state.pipeline
    assert put(client, capture_id, "front").status_code == 500
    assert files_of(client, capture_id) == []


@pytest.mark.parametrize("method", ["put", "delete"])
def test_a_slot_that_does_not_exist_is_422_with_the_field(client, capture_id, check_schema, method):
    url = f"/api/v1/captures/{capture_id}/inputs/profile"
    r = client.request(method, url, files={"file": ("a.jpg", JPEG)})
    error = r.json()["error"]
    assert (r.status_code, error["code"], error["params"]) == (422, "invalid_request", {"field": "slot"})
    check_schema("api_error", r.json())


def test_an_upload_without_the_file_field_is_422(client, capture_id):
    r = client.put(f"/api/v1/captures/{capture_id}/inputs/front", files={"photo": ("a.jpg", JPEG)})
    assert (r.status_code, r.json()["error"]["params"]) == (422, {"field": "file"})


@pytest.mark.parametrize("method", ["get", "put", "delete"])
@pytest.mark.parametrize("capture", ["A" * 22, "short"])
def test_an_unknown_capture_is_404(client, check_schema, method, capture):
    url = f"/api/v1/captures/{capture}" + ("" if method == "get" else "/inputs/front")
    r = client.request(method, url, files={"file": ("a.jpg", JPEG)} if method == "put" else None)
    assert (r.status_code, r.json()["error"]["code"]) == (404, "not_found")
    check_schema("api_error", r.json())


def test_a_full_store_answers_429_queue_full_with_retry_after(client, check_schema):
    limit(client, captures_max=2)
    assert [client.post("/api/v1/captures").status_code for _ in range(2)] == [201, 201]
    r = client.post("/api/v1/captures")
    assert (r.status_code, r.json()["error"]["code"], r.headers["Retry-After"]) == (429, "queue_full", "30")
    check_schema("api_error", r.json())
