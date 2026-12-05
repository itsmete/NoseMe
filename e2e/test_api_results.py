"""docs/API.md 3.4 files, 3.5 export, and the not_found and invalid_request errors of section 4."""

import io
import json
import re
import zipfile

import pytest
from conftest import SCHEMAS, check_error, check_schema, ok

JSON = {f"{n}.json": "application/json" for n in ("tools", "landmarks", "views", "report")}
TYPES = {"head.glb": "model/gltf-binary", "head.obj": "text/plain", "head.mtl": "text/plain", **JSON}
TYPES["texture.png"] = "image/png"
ZIPS = {"glb": {"head.glb", "changes.json"}, "obj": {"head.obj", "head.mtl", "texture.png", "changes.json"}}
NO_ID = "A" * 22
UNKNOWN = "GET /captures/{0}|PUT /captures/{0}/inputs/front|DELETE /captures/{0}/inputs/front|GET /jobs/{0}"
UNKNOWN += "|POST /captures/{0}/jobs|GET /jobs/{0}/files/head.glb|POST /jobs/{0}/export|DELETE /captures/{0}"


@pytest.fixture(scope="module")
def job(api):
    return api.done_job()


@pytest.fixture(scope="module")
def tools(api, job):
    return ok(api.http.get(job["files"]["tools.json"]))["tools"]


def export(api, job_id, *items, fmt="glb"):
    changes = {"version": "1.0", "model": "head.glb", "tools_version": "1.0", "changes": list(items)}
    changes["created_at"] = "2026-12-06T12:41:00+03:00"
    return api.http.post(f"/api/v1/jobs/{job_id}/export", json={"format": fmt, "changes": changes})


@pytest.mark.parametrize("name", TYPES)
def test_each_file_has_its_content_type_and_no_store(api, job, name):
    response = api.http.get(job["files"][name])
    assert response.status_code == 200 and "no-store" in response.headers["Cache-Control"]
    assert response.headers["Content-Type"].split(";")[0] == TYPES[name]
    if name in JSON:
        check_schema(response.json(), name.removesuffix(".json"))
    assert name != "head.mtl" or "texture.png" in response.text


@pytest.mark.parametrize("fmt", ZIPS)
def test_export_zip_holds_the_model_and_the_changes(api, job, tools, fmt):
    tool = tools[0]
    response = export(api, job["id"], {"id": tool["id"], "value": tool["max"], "unit": tool["unit"]}, fmt=fmt)
    assert response.status_code == 200, response.text
    assert response.headers["Content-Type"] == "application/zip"
    assert re.search(r'filename="?noseme-\d{8}-\d{6}\.zip"?$', response.headers["Content-Disposition"])
    with zipfile.ZipFile(io.BytesIO(response.content)) as zipped:
        assert set(zipped.namelist()) == ZIPS[fmt]
        check_schema(json.loads(zipped.read("changes.json")), "changes")


@pytest.mark.parametrize("bad", "id_not_in_tools id_not_in_schema wrong_unit over_max under_min".split())
def test_export_rejects_invalid_changes(api, job, tools, bad):
    tool, ids = tools[0], SCHEMAS["changes"]["properties"]["changes"]["items"]["properties"]["id"]["enum"]
    unused = sorted(set(ids) - {t["id"] for t in tools}) + [""]
    if bad == "id_not_in_tools" and not unused[0]:
        pytest.skip("this tools.json has every tool id of the schema")
    item = {"id": tool["id"], "value": tool["min"], "unit": tool["unit"]} | {
        "id_not_in_tools": {"id": unused[0]},
        "id_not_in_schema": {"id": "not_a_tool"},
        "wrong_unit": {"unit": "percent" if tool["unit"] != "percent" else "mm"},
        "over_max": {"value": tool["max"] + 1},
        "under_min": {"value": tool["min"] - 1},
    }[bad]
    check_error(export(api, job["id"], item), 422, "invalid_changes")


def test_files_and_export_answer_job_not_done_before_done(api):
    job = api.start_job(api.ready_capture()["id"])
    check_error(api.http.get(f"/api/v1/jobs/{job['id']}/files/head.glb"), 409, "job_not_done")
    check_error(export(api, job["id"]), 409, "job_not_done")
    api.wait_job(job["id"])


@pytest.mark.parametrize("line", UNKNOWN.format(NO_ID).split("|"))
def test_unknown_ids_and_file_names_are_not_found(api, job, line):
    method, path = line.split()
    files = {"file": ("x.jpg", b"\xff\xd8\xff", "image/jpeg")} if method == "PUT" else None
    response = (
        export(api, NO_ID) if "export" in path else api.http.request(method, "/api/v1" + path, files=files)
    )
    check_error(response, 404, "not_found")
    check_error(api.http.get(f"/api/v1/jobs/{job['id']}/files/secret.txt"), 404, "not_found")


@pytest.mark.parametrize("slot", ["back", "video2"])
def test_an_invalid_slot_is_an_invalid_request(api, slot):
    check_error(api.put(api.capture()["id"], slot, b"\xff\xd8\xff"), 422, "invalid_request")
