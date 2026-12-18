import hashlib
import json
import os
import pickle
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.model import LIMIT, valid


def load_release():
    run_id = os.getenv("RELEASE_ID") or Path("state/current").read_text().strip()
    folder = Path("state/releases") / run_id
    info = json.loads((folder / "version.json").read_text())
    data = (folder / "model.pkl").read_bytes()
    if info["run_id"] != run_id or hashlib.sha256(data).hexdigest() != info["sha256"]:
        raise RuntimeError("Повреждена версия модели")
    return pickle.loads(data), info


@asynccontextmanager
async def lifespan(app):
    app.state.model, app.state.info = load_release()
    yield


app = FastAPI(
    title="Заявки в веломастерскую",
    description="По тексту заявки сервис предлагает проверить колесо (wheel), тормоза (brake) или трансмиссию (drive).",
    lifespan=lifespan,
)


class Ticket(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=LIMIT, examples=["Слетает цепь"])

    @field_validator("text")
    @classmethod
    def check_text(cls, text):
        if not valid(text):
            raise ValueError("Нет букв")
        return text


class Prediction(BaseModel):
    label: Literal["wheel", "brake", "drive"]
    version: str = Field(description="ID запуска MLflow")
    request_id: str


@app.middleware("http")
async def log_request(request: Request, call_next):
    start = perf_counter()
    request.state.id = uuid4().hex
    try:
        response = await call_next(request)
    except Exception:
        response = JSONResponse({"detail": "Ошибка обработки запроса"}, status_code=500)
    response.headers["X-Request-ID"] = request.state.id
    route = request.scope.get("route")
    print(json.dumps({
        "time": datetime.now(timezone.utc).isoformat(),
        "request_id": request.state.id,
        "route": route.path if route else "unknown",
        "status": response.status_code,
        "version": app.state.info["run_id"],
        "elapsed_ms": round((perf_counter() - start) * 1000, 3),
        "inference_ms": getattr(request.state, "inference_ms", None),
        "chars": getattr(request.state, "chars", None),
        "result": getattr(request.state, "label", None),
    }), flush=True)
    return response


@app.exception_handler(RequestValidationError)
async def invalid_ticket(request, exc):
    return JSONResponse(
        {"detail": f"Нужно одно поле text с буквами, до {LIMIT} символов"},
        status_code=422,
    )


@app.get("/health", summary="Проверить доступность сервиса")
def health():
    return {"status": "ok"}


@app.get("/version", summary="Посмотреть версию модели")
def version():
    info = app.state.info
    return {k: info[k] for k in ("variant", "run_id", "registry_version", "commit")}


@app.post(
    "/predict",
    summary="Определить категорию заявки",
    responses={
        422: {"description": "Нужна строка text с буквами длиной до 300 символов"},
        500: {"description": "Не удалось обработать заявку"},
    },
)
def predict(ticket: Ticket, request: Request) -> Prediction:
    request.state.chars = len(ticket.text)
    start = perf_counter()
    label = app.state.model.predict([ticket.text])[0]
    request.state.inference_ms = round((perf_counter() - start) * 1000, 3)
    request.state.label = label
    return Prediction(label=label, request_id=request.state.id, version=app.state.info["run_id"])
