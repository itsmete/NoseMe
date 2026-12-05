"""Error answers of docs/API.md section 4: one table of codes and texts, one exception, four handlers."""

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

# docs/API.md section 4.1: code -> (HTTP status, Turkish message). A message may hold {params}.
ERRORS = {
    "not_found": (404, "Kayıt bulunamadı. Silinmiş ya da süresi dolmuş olabilir."),
    "not_ready": (409, "Önce üç zorunlu fotoğrafı yükleyin ve hataları düzeltin."),
    "job_active": (409, "Bu fotoğraflar için model zaten hazırlanıyor."),
    "job_not_done": (409, "Model henüz hazır değil."),
    "file_too_large": (413, "Dosya çok büyük. En fazla {max_mb} MB yükleyebilirsiniz."),
    "unsupported_file": (415, "Bu dosya açılamadı. JPEG, PNG ya da HEIC yükleyin."),
    "invalid_request": (422, "İstek geçersiz."),
    "invalid_changes": (422, "Değişiklik listesi geçersiz."),
    "queue_full": (429, "Sistem şu an dolu. Biraz sonra tekrar deneyin."),
    "internal": (500, "Beklenmeyen bir hata oluştu. Lütfen tekrar deneyin."),
}
# CASE: the one code with two texts. For the video slot, pass this as `message=`.
UNSUPPORTED_VIDEO = "Bu video açılamadı. MP4 ya da MOV yükleyin."


class ApiError(Exception):
    """`raise ApiError("job_active", {"job_id": id})`. DECISION: the status comes from ERRORS."""

    def __init__(self, code: str, params: dict | None = None, *, message: str | None = None, headers=None):
        self.status, template = ERRORS[code]
        self.code, self.params, self.headers = code, params or {}, headers  # headers: for example Retry-After
        self.message = message or template.format(**self.params)
        super().__init__(code)


def _answer(error: ApiError) -> JSONResponse:
    body = {"error": {"code": error.code, "message": error.message, "params": error.params}}
    return JSONResponse(body, error.status, error.headers)


# Public: a middleware (guard.py) builds its own answer; the handlers below do not see its errors.
answer = _answer


def _invalid_request(request, exc: RequestValidationError) -> JSONResponse:
    loc = exc.errors()[0]["loc"]  # for example ("path", "slot"), or ("body",)
    return _answer(ApiError("invalid_request", {"field": ".".join(str(part) for part in loc[1:] or loc)}))


def _http_error(request, exc: HTTPException) -> JSONResponse:
    # CASE: an unknown path (404) or a wrong method (405) is not_found. Any other HTTP error is a bad request.
    return _answer(ApiError("not_found" if exc.status_code in (404, 405) else "invalid_request"))


def add_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ApiError, lambda request, exc: _answer(exc))
    app.add_exception_handler(RequestValidationError, _invalid_request)
    app.add_exception_handler(HTTPException, _http_error)
    # No traceback in the body; the server log has it.
    app.add_exception_handler(Exception, lambda request, exc: _answer(ApiError("internal")))
