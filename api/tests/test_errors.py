import re
from pathlib import Path

import pytest

from noseme_api.errors import ERRORS, UNSUPPORTED_VIDEO, ApiError

API_DOC = Path(__file__).resolve().parents[2] / "docs" / "API.md"


def get_raising(client, error: Exception):
    """GET a new route whose handler raises `error`."""

    def raise_it():
        raise error

    client.app.get(f"/raise-{id(error)}")(raise_it)
    return client.get(f"/raise-{id(error)}")


def test_error_table_has_the_status_and_exact_text_of_every_row_of_section_4_1():
    section = API_DOC.read_text("utf-8").split("### 4.1")[1].split("### 4.2")[0]
    rows = re.findall(r"^\| (\d{3}) \| `(\w+)` \| (.+) \|$", section, re.M)
    assert {code for _, code, _ in rows} == set(ERRORS)
    for status, code, cell in rows:
        assert ERRORS[code][0] == int(status)
        assert f"`{ERRORS[code][1]}`" in cell  # the doc puts the text in backticks
    assert any(f"`{UNSUPPORTED_VIDEO}`" in cell for _, _, cell in rows)


@pytest.mark.parametrize(("method", "path"), [("GET", "/api/v1/nothing-here"), ("POST", "/healthz")])
def test_unknown_path_or_wrong_method_answers_404_not_found(client, check_schema, method, path):
    response = client.request(method, path)
    assert response.status_code == 404
    message = "Kayıt bulunamadı. Silinmiş ya da süresi dolmuş olabilir."
    assert response.json() == {"error": {"code": "not_found", "message": message, "params": {}}}
    check_schema("api_error", response.json())


def test_bad_query_value_answers_422_invalid_request_naming_the_field(client, check_schema):
    def needs_number(n: int):
        return n

    client.app.get("/needs-number")(needs_number)
    response = client.get("/needs-number?n=abc")
    assert response.status_code == 422
    error = response.json()["error"]
    assert error == {"code": "invalid_request", "message": "İstek geçersiz.", "params": {"field": "n"}}
    check_schema("api_error", response.json())


def test_uncaught_exception_answers_500_internal_without_a_traceback(client, check_schema):
    response = get_raising(client, RuntimeError("secret detail"))
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal"
    assert "secret detail" not in response.text and "Traceback" not in response.text
    check_schema("api_error", response.json())


def test_api_error_puts_its_params_into_the_message_and_the_answer(client, check_schema):
    response = get_raising(client, ApiError("file_too_large", {"max_mb": 20}))
    assert response.status_code == 413
    assert response.json()["error"] == {
        "code": "file_too_large",
        "message": "Dosya çok büyük. En fazla 20 MB yükleyebilirsiniz.",
        "params": {"max_mb": 20},
    }
    check_schema("api_error", response.json())


def test_api_error_can_replace_the_message_and_send_headers(client, check_schema):
    error = ApiError("queue_full", headers={"Retry-After": "10"})
    assert (get_raising(client, error).headers["retry-after"]) == "10"
    video = ApiError("unsupported_file", message=UNSUPPORTED_VIDEO)
    assert video.message == "Bu video açılamadı. MP4 ya da MOV yükleyin."
