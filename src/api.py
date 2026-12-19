"""Web-сервис скоринга риска полиса ОСАГО. Инференс — только через ONNX Runtime (src/inference.py).

    uvicorn src.api:app --host 0.0.0.0 --port 8000

Эндпоинты:
    GET  /                — web-интерфейс (web/index.html)
    GET  /health          — состояние сервиса и модели
    GET  /api/meta        — справочники формы, допустимые диапазоны, сведения о модели
    POST /predict         — один полис (JSON) → прогноз с объяснением
    POST /predict/batch   — список полисов (JSON, до 1000)
    POST /predict/csv     — CSV-файл с полисами (до 1000 строк)
    GET  /api/template.csv — шаблон CSV
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src import __version__
from src.inference import (CAT_FEATURES, FEATURES, NUM_FEATURES, VALID_RANGES, FrequencyModel, explain,
                           validate_policy)

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
WEB_DIR = Path(os.getenv("WEB_DIR", Path(__file__).resolve().parent.parent / "web"))
MAX_BATCH = 1000

# Журнал запросов: только технические поля (эндпоинт, статус, время, риск-скор). Значения признаков
# полиса не пишутся — даже обезличенные, чтобы журнал нельзя было сопоставить с клиентом.
log = logging.getLogger("scoring.api")
if not log.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(h)
log.setLevel(os.getenv("LOG_LEVEL", "INFO"))

RU = {"DrivAge": "Возраст водителя", "BonusMalus": "Бонус-малус", "VehPower": "Мощность автомобиля",
      "VehAge": "Возраст автомобиля", "Density": "Плотность населения", "Area": "Зона", "VehBrand": "Марка",
      "VehGas": "Топливо", "Region": "Регион"}

REGION_NAMES = {"R11": "Иль-де-Франс", "R21": "Шампань — Арденны", "R22": "Пикардия", "R23": "Верхняя Нормандия",
                "R24": "Центр", "R25": "Нижняя Нормандия", "R26": "Бургундия", "R31": "Нор — Па-де-Кале",
                "R41": "Лотарингия", "R42": "Эльзас", "R43": "Франш-Конте", "R52": "Земли Луары",
                "R53": "Бретань", "R54": "Пуату — Шаранта", "R72": "Аквитания", "R73": "Юг — Пиренеи",
                "R74": "Лимузен", "R82": "Рона — Альпы", "R83": "Овернь", "R91": "Лангедок — Руссильон",
                "R93": "Прованс — Альпы — Лазурный берег", "R94": "Корсика"}
AREA_NAMES = {"A": "A — сельская местность", "B": "B", "C": "C", "D": "D", "E": "E",
              "F": "F — центр крупного города"}
GAS_NAMES = {"Regular": "бензин", "Diesel": "дизель"}

EXAMPLES = [
    {"title": "Опытный водитель", "policy": {"DrivAge": 45, "BonusMalus": 50, "VehPower": 6, "VehAge": 2,
     "Density": 800, "Area": "C", "VehBrand": "B12", "VehGas": "Diesel", "Region": "R24"}},
    {"title": "Молодой, первый полис", "policy": {"DrivAge": 20, "BonusMalus": 100, "VehPower": 7, "VehAge": 10,
     "Density": 5000, "Area": "E", "VehBrand": "B1", "VehGas": "Regular", "Region": "R11"}},
    {"title": "72 года, свежая авария (BM 62)", "policy": {"DrivAge": 72, "BonusMalus": 62, "VehPower": 6,
     "VehAge": 12, "Density": 1000, "Area": "C", "VehBrand": "B2", "VehGas": "Regular", "Region": "R82"}},
]

state: dict[str, Any] = {"model": None, "error": None, "started": time.time()}


def load_model() -> None:
    try:
        state["model"] = FrequencyModel(MODEL_DIR)
        state["error"] = None
        log.info("модель загружена: %s", MODEL_DIR / "model.onnx")
    except Exception as exc:  # noqa: BLE001 — сервис должен подняться и честно сообщить о проблеме в /health
        state["model"], state["error"] = None, f"{type(exc).__name__}: {exc}"
        log.error("модель не загружена: %s", state["error"])


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    log.info("интерфейс: http://localhost:8000  ·  документация API: http://localhost:8000/docs")
    yield


app = FastAPI(title="Скоринг риска в автостраховании", version=__version__, lifespan=lifespan,
              description="Частота страховых случаев и чистая премия полиса ОСАГО. "
                          "Модель: тарифная формула + нейросетевая поправка (CANN с PLE), ONNX Runtime.")
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


# --------------------------------------------------------------------------- схемы

class Policy(BaseModel):
    """Параметры полиса. Диапазоны совпадают с src.inference.VALID_RANGES."""
    DrivAge: float = Field(..., ge=18, le=100, description="возраст водителя, лет", examples=[45])
    BonusMalus: float = Field(..., ge=50, le=350, description="коэффициент бонус-малус (100 — первый полис, "
                                                              "50 — лучший)", examples=[50])
    VehPower: float = Field(..., ge=1, le=30, description="класс мощности автомобиля", examples=[6])
    VehAge: float = Field(..., ge=0, le=100, description="возраст автомобиля, лет", examples=[2])
    Density: float = Field(..., ge=1, le=100000, description="плотность населения, чел./км²", examples=[800])
    Area: str = Field(..., description="зона A–F", examples=["C"])
    VehBrand: str = Field(..., description="код марки B1–B14", examples=["B12"])
    VehGas: str = Field(..., description="Regular (бензин) или Diesel", examples=["Diesel"])
    Region: str = Field(..., description="код региона Франции R11–R94", examples=["R24"])


class Batch(BaseModel):
    policies: list[Policy] = Field(..., min_length=1, max_length=MAX_BATCH)


# --------------------------------------------------------------------------- ошибки и журнал

def _field_message(err: dict) -> str:
    loc = [str(x) for x in err.get("loc", []) if x not in ("body", "policies")]
    field = next((x for x in reversed(loc) if x in RU), None)
    row = next((x for x in loc if x.isdigit()), None)
    prefix = (f"полис {int(row) + 1}: " if row is not None else "")
    t = err.get("type", "")
    if t == "json_invalid":
        return "тело запроса — некорректный JSON"
    if field is None:
        if t == "missing":
            return prefix + "не передано тело запроса"
        return prefix + err.get("msg", "ошибка во входных данных")
    name = RU[field]
    if t == "missing":
        return f"{prefix}{name}: поле не заполнено"
    if field in VALID_RANGES:
        lo, hi = VALID_RANGES[field]
        if t in ("float_parsing", "float_type", "finite_number"):
            return f"{prefix}{name}: нужно число"
        return f"{prefix}{name}: допустимо от {lo:g} до {hi:g}"
    return f"{prefix}{name}: {err.get('msg', 'неверное значение')}"


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    errors = list(dict.fromkeys(_field_message(e) for e in exc.errors()))
    log.info("запрос %s %s → 422 (%d ошибок)", request.method, request.url.path, len(errors))
    return JSONResponse(status_code=422, content={"detail": "Ошибка во входных данных", "errors": errors})


@app.middleware("http")
async def access_log(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    if request.url.path not in ("/health",) and not request.url.path.startswith("/static"):
        log.info("%s %s → %d за %.1f мс", request.method, request.url.path, response.status_code,
                 (time.perf_counter() - t0) * 1000)
    return response


def _model() -> FrequencyModel:
    if state["model"] is None:
        raise HTTPException(status_code=503, detail=f"Модель не загружена: {state['error']}")
    return state["model"]


def _check_categories(fm: FrequencyModel, policies: list[dict]) -> None:
    errors = []
    for i, p in enumerate(policies):
        for e in validate_policy(p, fm.encoder.cat_vocab):
            field = e.split(" ")[0]
            text = e.replace(field, RU.get(field, field), 1) if field in RU else e
            errors.append((f"полис {i + 1}: " if len(policies) > 1 else "") + text)
    if errors:
        raise HTTPException(status_code=422, detail={"detail": "Ошибка во входных данных", "errors": errors})


@app.exception_handler(HTTPException)
async def http_handler(_: Request, exc: HTTPException):
    content = exc.detail if isinstance(exc.detail, dict) else {"detail": exc.detail}
    return JSONResponse(status_code=exc.status_code, content=content)


# --------------------------------------------------------------------------- ответ

def _n(x: float, d: int) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def _years(n: int) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} год"
    return f"{n} года" if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else f"{n} лет"


def _text(p: dict, r: dict) -> list[str]:
    """Объяснение прогноза обычным языком."""
    lines = [f"Ожидается {_n(r['freq'], 3)} страхового случая в год — в среднем один за "
             f"{_years(max(1, round(1 / r['freq'])))}. Вероятность пройти год без аварий — {r['p_claims']['0'] * 100:.0f} %."]
    top = sorted(r["formula_factors"].items(), key=lambda kv: abs(kv[1] - 1), reverse=True)[:3]
    top = [f"{RU[k].lower()} ×{_n(v, 2)}" for k, v in top if abs(v - 1) > 0.05]
    if top:
        lines.append("Сильнее всего на тарифную формулу влияют: " + ", ".join(top) + ".")
    c = r["correction"]
    if c >= 1.5:
        lines.append(f"Нейросеть повысила прогноз формулы в {_n(c, 1)} раза: такое сочетание признаков формула "
                     "недооценивает (на тестовой выборке такие поправки подтверждались фактом).")
    elif c <= 0.7:
        lines.append(f"Нейросеть снизила прогноз формулы в {_n(1 / c, 1)} раза: по данным такие полисы "
                     "аварийнее формулы оказываются реже.")
    else:
        lines.append(f"Поправка нейросети небольшая (×{_n(c, 2)}): формула описывает этот полис хорошо.")
    if p["BonusMalus"] > 100:
        lines.append("Бонус-малус выше 100 означает аварии в прошлом — это главный фактор риска.")
    return lines


def _result(p: dict, r: dict, ms: float, full: bool = True) -> dict:
    res = {
        "frequency": round(r["freq"], 5),
        "frequency_formula": round(r["glm_freq"], 5),
        "nn_correction": round(r["correction"], 4),
        "risk_score": r["risk_score"],
        "risk_level": r["risk_level"],
        "premium": {"estimate": round(r["premium"]), "low": round(r["premium_low"]), "high": round(r["premium_high"]),
                    "mean_claim": round(r["mean_claim"]), "currency": "EUR"},
    }
    if full:
        res.update({
            "members_frequency": [round(v, 5) for v in r["members"]],
            "claims_probability": {k: round(v, 4) for k, v in r["p_claims"].items()},
            "formula": {"base": round(r["formula_base"], 5),
                        "factors": [{"feature": k, "name": RU[k], "multiplier": round(v, 4)}
                                    for k, v in r["formula_factors"].items()]},
            "explanation": _text(p, r),
        })
    return res


def _model_info(fm: FrequencyModel, ms: float) -> dict:
    return {"version": __version__, "name": "CANN с PLE, ансамбль 3 сетей", "runtime": "ONNX Runtime (CPU)",
            "inference_ms": round(ms, 2)}


def _score(fm: FrequencyModel, policies: list[dict], full: bool) -> tuple[list[dict], float]:
    t0 = time.perf_counter()
    rs = explain(fm, policies)
    ms = (time.perf_counter() - t0) * 1000
    return [_result(p, r, ms, full) for p, r in zip(policies, rs)], ms


# --------------------------------------------------------------------------- эндпоинты

@app.get("/", include_in_schema=False)
def index():
    page = WEB_DIR / "index.html"
    if not page.exists():
        return PlainTextResponse("Интерфейс не найден; API: /docs", status_code=404)
    return FileResponse(page)


@app.get("/health")
def health() -> dict[str, object]:
    """Состояние сервиса."""
    fm = state["model"]
    return {"status": "ok" if fm is not None else "degraded", "version": __version__,
            "model_loaded": fm is not None, "model_file": str(MODEL_DIR / "model.onnx"),
            "error": state["error"], "uptime_s": round(time.time() - state["started"], 1)}


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    """Справочники для формы, диапазоны и паспорт модели."""
    fm = _model()
    card = json.loads((MODEL_DIR / "model_card.json").read_text(encoding="utf-8"))
    vocab = fm.encoder.cat_vocab
    names = {"Area": AREA_NAMES, "VehGas": GAS_NAMES, "Region": REGION_NAMES}
    return {
        "version": __version__,
        "ranges": {k: {"min": lo, "max": hi, "name": RU[k]} for k, (lo, hi) in VALID_RANGES.items()},
        "categories": {c: [{"value": v, "label": (f"{v} — {names[c][v]}" if c == "Region" else names.get(c, {}).get(v, v))}
                           for v in sorted(vocab[c], key=lambda s: (len(s), s))] for c in CAT_FEATURES},
        "examples": EXAMPLES,
        "model": {"architecture": card["architecture"], "n_parameters": card["n_parameters"],
                  "onnx_kb": round(card["sizes_kb"]["model_onnx_kb"]),
                  "test": card["metrics"]["test"], "limitations": card["limitations"]},
    }


@app.post("/predict")
def predict(policy: Policy) -> dict[str, Any]:
    """Прогноз для одного полиса с объяснением."""
    fm = _model()
    p = policy.model_dump()
    _check_categories(fm, [p])
    (res,), ms = _score(fm, [p], full=True)
    log.info("predict: риск-скор %d, %.2f мс", res["risk_score"], ms)
    return {"id": uuid.uuid4().hex[:8], "result": res, "model": _model_info(fm, ms)}


@app.post("/predict/batch")
def predict_batch(batch: Batch) -> dict[str, Any]:
    """Прогноз для списка полисов (до 1000)."""
    fm = _model()
    policies = [p.model_dump() for p in batch.policies]
    _check_categories(fm, policies)
    res, ms = _score(fm, policies, full=False)
    log.info("predict/batch: %d полисов, %.2f мс", len(res), ms)
    return {"n": len(res), "results": res, "model": _model_info(fm, ms)}


@app.post("/predict/csv")
async def predict_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    """CSV с колонками DrivAge, BonusMalus, VehPower, VehAge, Density, Area, VehBrand, VehGas, Region."""
    fm = _model()
    raw = await file.read()
    if not raw.strip():
        raise HTTPException(status_code=422, detail={"detail": "Пустой файл", "errors": ["файл не содержит данных"]})
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1251", errors="replace")
    dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;\t") if text.strip() else csv.excel
    rows = list(csv.DictReader(io.StringIO(text), dialect=dialect))
    if not rows:
        raise HTTPException(status_code=422, detail={"detail": "В файле нет строк с полисами",
                                                     "errors": ["нужна строка заголовка и хотя бы одна строка данных"]})
    missing = [c for c in FEATURES if c not in rows[0]]
    if missing:
        raise HTTPException(status_code=422, detail={"detail": "Не хватает колонок",
                                                     "errors": [f"нет колонки {c}" for c in missing]})
    if len(rows) > MAX_BATCH:
        raise HTTPException(status_code=422, detail={"detail": "Слишком много строк",
                                                     "errors": [f"не больше {MAX_BATCH} полисов за раз"]})
    errors, policies = [], []
    for i, row in enumerate(rows):
        p = {c: (row[c].strip() if isinstance(row[c], str) else row[c]) for c in FEATURES}
        for e in validate_policy(p, fm.encoder.cat_vocab):
            field = e.split(" ")[0]
            errors.append(f"строка {i + 2}: " + (e.replace(field, RU[field], 1) if field in RU else e))
        if not errors:
            policies.append({**p, **{c: float(p[c]) for c in NUM_FEATURES}})
    if errors:
        raise HTTPException(status_code=422, detail={"detail": "Ошибки в файле", "errors": errors[:20]})
    res, ms = _score(fm, policies, full=False)
    log.info("predict/csv: %d полисов, %.2f мс", len(res), ms)
    return {"n": len(res), "results": [{**p, **r} for p, r in zip(policies, res)], "model": _model_info(fm, ms)}


@app.get("/api/template.csv", include_in_schema=False)
def template() -> PlainTextResponse:
    lines = [",".join(FEATURES)] + [",".join(str(e["policy"][c]) for c in FEATURES) for e in EXAMPLES]
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=policies_template.csv"})
