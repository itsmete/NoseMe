"""CORS for development and the web app at `/` (docs/API.md sections 1 and 5)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from noseme_api.app import create_app
from noseme_api.settings import Settings

ALLOWED, OTHER = "http://allowed.test", "http://other.test"
NOT_FOUND = {
    "error": {
        "code": "not_found",
        "message": "Kayıt bulunamadı. Silinmiş ya da süresi dolmuş olabilir.",
        "params": {},
    }
}


def build(tmp_path, **settings) -> TestClient:
    """A fake-pipeline app that is not started (these tests need no worker)."""
    app = create_app(Settings(pipeline="fake", data_dir=tmp_path / "data", **settings))
    app.state.pipeline.demo_head = tmp_path / "no-demo-head.glb"  # tests never read the repo's outputs/
    return TestClient(app)


def preflight(client, origin):
    headers = {
        "Origin": origin,
        "Access-Control-Request-Method": "PUT",
        "Access-Control-Request-Headers": "x-any",
    }
    return client.options("/api/v1/captures", headers=headers)


@pytest.fixture
def cors(tmp_path) -> TestClient:
    return build(tmp_path, cors_origins=(ALLOWED, "http://second.test"))


@pytest.fixture
def web(tmp_path) -> Path:
    """An invented web app: a page and one script."""
    (tmp_path / "web" / "assets").mkdir(parents=True)
    (tmp_path / "web" / "index.html").write_text("<h1>invented page</h1>", "utf-8")
    (tmp_path / "web" / "assets" / "app.js").write_text("console.log(1);", "utf-8")
    return tmp_path / "web"


def test_without_cors_origins_no_answer_has_a_cors_header(tmp_path):
    client = build(tmp_path)
    answers = [client.get("/healthz", headers={"Origin": ALLOWED}), preflight(client, ALLOWED)]
    assert not [name for answer in answers for name in answer.headers if name.startswith("access-control")]


def test_a_preflight_from_an_allowed_origin_gets_the_origin_the_four_methods_and_no_credentials(cors):
    answer = preflight(cors, ALLOWED)
    assert answer.status_code == 200
    assert answer.headers["access-control-allow-origin"] == ALLOWED  # that origin, not "*"
    assert answer.headers["access-control-allow-methods"] == "GET, POST, PUT, DELETE"
    assert answer.headers["access-control-allow-headers"] == "x-any"  # any request header: it echoes the ask
    assert "access-control-allow-credentials" not in answer.headers


def test_a_preflight_from_another_origin_gets_no_allow_origin(cors):
    assert "access-control-allow-origin" not in preflight(cors, OTHER).headers


def test_a_json_error_carries_the_cors_header_and_exposes_the_three_headers(cors, check_schema):
    answer = cors.get("/api/v1/nope", headers={"Origin": ALLOWED})
    assert (answer.status_code, answer.json()) == (404, NOT_FOUND)
    check_schema("api_error", answer.json())
    assert answer.headers["access-control-allow-origin"] == ALLOWED
    exposed = {name.strip() for name in answer.headers["access-control-expose-headers"].split(",")}
    assert exposed == {"Content-Disposition", "Retry-After", "Location"}


def test_the_page_its_script_and_the_json_routes_answer_from_one_address(tmp_path, web, check_schema):
    client = build(tmp_path, web_dist=web)
    page, script = client.get("/"), client.get("/assets/app.js")
    assert (page.status_code, page.text) == (200, "<h1>invented page</h1>")
    assert page.headers["content-type"].startswith("text/html")
    assert (script.status_code, script.text) == (200, "console.log(1);")
    health, limits = client.get("/healthz"), client.get("/api/v1/limits")
    assert (health.json()["status"], limits.json()["poll_ms"]) == ("ok", 500)  # the routes keep their answers
    check_schema("api_health", health.json())
    check_schema("api_limits", limits.json())


@pytest.mark.parametrize(("method", "path"), [("GET", "/api/v1/nope"), ("GET", "/missing.js"), ("POST", "/")])
def test_with_the_web_app_an_unknown_path_or_method_is_still_the_json_404(
    tmp_path, web, check_schema, method, path
):
    answer = build(tmp_path, web_dist=web).request(method, path)
    assert (answer.status_code, answer.json()) == (404, NOT_FOUND)  # never a page
    check_schema("api_error", answer.json())


def test_a_404_html_in_the_web_app_never_answers_an_unknown_path(tmp_path, web, check_schema):
    (web / "404.html").write_text("<h1>invented not found page</h1>", "utf-8")
    client = build(tmp_path, web_dist=web)
    for path in ("/api/v1/nope", "/missing.js"):
        answer = client.get(path)
        assert (answer.status_code, answer.json()) == (404, NOT_FOUND)  # the JSON, not that page
        check_schema("api_error", answer.json())
    assert client.get("/").text == "<h1>invented page</h1>"  # the page of the web app is still served


@pytest.mark.parametrize("path", ["/cek", "/fotograflar", "/model", "/duzenle", "/fotograflar/"])
def test_each_screen_address_answers_with_the_page_of_the_web_app(tmp_path, web, path):
    answer = build(tmp_path, web_dist=web).get(path)
    assert (answer.status_code, answer.text) == (200, "<h1>invented page</h1>")
    assert answer.headers["content-type"].startswith("text/html")


def test_without_a_web_dist_folder_the_root_is_the_json_404(tmp_path):
    answer = build(tmp_path, web_dist=tmp_path / "not-built").get("/")
    assert (answer.status_code, answer.json()) == (404, NOT_FOUND)


def test_a_relative_web_dist_is_relative_to_the_folder_the_server_starts_in(tmp_path, web, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert build(tmp_path, web_dist=Path("web")).get("/").status_code == 200
