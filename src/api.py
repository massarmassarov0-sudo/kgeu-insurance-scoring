"""Web-сервис скоринга риска полиса ОСАГО. Инференс — только через ONNX Runtime (src/inference.py).

    uvicorn src.api:app --host 0.0.0.0 --port 8000

Эндпоинты:
    GET  /                 — web-интерфейс для сотрудника (web/index.html)
    GET  /health           — состояние сервиса и моделей
    GET  /api/meta         — справочники формы, диапазоны, готовые случаи, список моделей
    POST /predict?model=…  — один полис (JSON) → прогноз с объяснением; model = cann (по умолчанию), mlp, glm
    POST /predict/batch    — список полисов (JSON, до 1000), итоговая модель
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src import __version__
import numpy as np

from src.inference import (CAT_FEATURES, MODELS, PORTFOLIO_FREQ, REFERENCE_POLICY, VALID_RANGES, Scorer, bm_note,
                           risk_band, validate_policy)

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

# Готовые случаи для показа. «fact» — реальный полис из test: что произошло на самом деле.
EXAMPLES = [
    {"title": "Опытный водитель", "hint": "максимальная скидка, низкий риск",
     "policy": {"DrivAge": 45, "BonusMalus": 50, "VehPower": 6, "VehAge": 2, "Density": 800, "Area": "C",
                "VehBrand": "B12", "VehGas": "Diesel", "Region": "R24"}},
    {"title": "Молодой, первый полис", "hint": "20 лет, BM 100, Париж",
     "policy": {"DrivAge": 20, "BonusMalus": 100, "VehPower": 7, "VehAge": 10, "Density": 5000, "Area": "E",
                "VehBrand": "B1", "VehGas": "Regular", "Region": "R11"}},
    {"title": "Молодой без аварий", "hint": "19 лет, BM 90: сеть снижает формулу",
     "policy": {"DrivAge": 19, "BonusMalus": 90, "VehPower": 4, "VehAge": 10, "Density": 575, "Area": "D",
                "VehBrand": "B4", "VehGas": "Regular", "Region": "R31"}},
    {"title": "Пожилой после аварии", "hint": "72 года, BM 62: сеть повышает формулу",
     "policy": {"DrivAge": 72, "BonusMalus": 62, "VehPower": 6, "VehAge": 12, "Density": 1000, "Area": "C",
                "VehBrand": "B2", "VehGas": "Regular", "Region": "R82"}},
    {"title": "Аварийный водитель", "hint": "BM 150: несколько аварий",
     "policy": {"DrivAge": 40, "BonusMalus": 150, "VehPower": 6, "VehAge": 6, "Density": 400, "Area": "C",
                "VehBrand": "B1", "VehGas": "Regular", "Region": "R24"}},
    {"title": "Промах модели", "hint": "реальный полис из test: 3 аварии за полгода",
     "policy": {"DrivAge": 64, "BonusMalus": 50, "VehPower": 6, "VehAge": 10, "Density": 206, "Area": "C",
                "VehBrand": "B2", "VehGas": "Diesel", "Region": "R82"},
     "fact": {"exposure": 0.48, "claims": 3}},
    {"title": "Мало данных", "hint": "75 лет, BM 100: редкое сочетание",
     "policy": {"DrivAge": 75, "BonusMalus": 100, "VehPower": 5, "VehAge": 8, "Density": 300, "Area": "C",
                "VehBrand": "B1", "VehGas": "Regular", "Region": "R24"}},
]

# Случаи для вкладки «Формула vs CANN»: где сеть лучше формулы, где они равны и где обе ненадёжны.
COMPARE_CASES = [
    {"title": "Пожилой после аварии", "hint": "72 года, BM 62",
     "policy": {"DrivAge": 72, "BonusMalus": 62, "VehPower": 6, "VehAge": 12, "Density": 1000, "Area": "C",
                "VehBrand": "B2", "VehGas": "Regular", "Region": "R82"},
     "why": "BM 62 = 50 × 1,25: водитель с максимальной скидкой недавно попал в аварию. Формула видит BM как "
            "плавную степень и считает 62 почти лучшим значением. Сеть через PLE заметила, что значения вне "
            "безаварийной лестницы — признак свежей аварии, а у пожилых это особенно опасно."},
    {"title": "Зрелый водитель после аварии", "hint": "58 лет, BM 58",
     "policy": {"DrivAge": 58, "BonusMalus": 58, "VehPower": 7, "VehAge": 8, "Density": 600, "Area": "C",
                "VehBrand": "B1", "VehGas": "Diesel", "Region": "R24"},
     "why": "Та же история: BM 58 нет на безаварийной лестнице (…→60→57→…). Формула занижает риск всей группы "
            "51–70 лет с BM 51–70 почти на 40 %, сеть — на 12 %."},
    {"title": "Молодой, 2 года без аварий", "hint": "19 лет, BM 90",
     "policy": {"DrivAge": 19, "BonusMalus": 90, "VehPower": 4, "VehAge": 10, "Density": 575, "Area": "D",
                "VehBrand": "B4", "VehGas": "Regular", "Region": "R31"},
     "why": "Формула умножает «молодой» на «BM 90» независимо и сильно завышает риск. Сеть учитывает сочетание: "
            "молодой водитель, который уже два года ездит без аварий, аварийнее среднего ненамного."},
    {"title": "Молодой новичок", "hint": "20 лет, BM 100",
     "policy": {"DrivAge": 20, "BonusMalus": 100, "VehPower": 7, "VehAge": 10, "Density": 5000, "Area": "E",
                "VehBrand": "B1", "VehGas": "Regular", "Region": "R11"},
     "why": "Эффект BM зависит от возраста: у молодых разница между BM 100 и BM 50 больше (×3,8–4,8), чем у "
            "зрелых (×3,4). У формулы она одна для всех (×4,25), сеть это взаимодействие учитывает."},
    {"title": "Типичный опытный водитель", "hint": "45 лет, BM 50: модели согласны",
     "policy": {"DrivAge": 45, "BonusMalus": 50, "VehPower": 6, "VehAge": 2, "Density": 800, "Area": "C",
                "VehBrand": "B12", "VehGas": "Diesel", "Region": "R24"},
     "why": "Для обычных полисов формула и сеть дают почти одно и то же: поправка ≈ ×1. Выигрыш CANN — "
            "в нестандартных сочетаниях, а не во всех полисах."},
    {"title": "Мало данных", "hint": "40 лет, BM 150: обеим верить осторожно",
     "policy": {"DrivAge": 40, "BonusMalus": 150, "VehPower": 6, "VehAge": 6, "Density": 400, "Area": "C",
                "VehBrand": "B1", "VehGas": "Regular", "Region": "R24"},
     "why": "Полисов с BM выше 125 в данных очень мало, проверить по факту, кто прав, нельзя. Обе модели "
            "продолжают общий тренд «больше BM — больше риск»; такой полис нужно смотреть вручную."},
]

RISK_SCORE_DEFINITION = ("Риск-скор — место полиса на шкале портфеля: у стольких процентов полисов прогноз ниже. "
                         "Шкала — прогнозы итоговой модели для 101 730 полисов validation.")

state: dict[str, Any] = {"scorer": None, "error": None, "started": time.time()}


def load_model() -> None:
    try:
        state["scorer"] = Scorer(MODEL_DIR)
        state["error"] = None
        log.info("модели загружены: %s", ", ".join(state["scorer"].available))
    except Exception as exc:  # noqa: BLE001 — сервис должен подняться и честно сообщить о проблеме в /health
        state["scorer"], state["error"] = None, f"{type(exc).__name__}: {exc}"
        log.error("модель не загружена: %s", state["error"])


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    log.info("интерфейс: http://localhost:8000  ·  документация API: http://localhost:8000/docs")
    yield


app = FastAPI(title="Скоринг риска в автостраховании", version=__version__, lifespan=lifespan,
              description="Частота страховых случаев и чистая премия полиса ОСАГО с объяснением прогноза. "
                          "Модели: тарифная формула, MLP, CANN с PLE (итоговая); ONNX Runtime.")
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


def _scorer() -> Scorer:
    if state["scorer"] is None:
        raise HTTPException(status_code=503, detail=f"Модель не загружена: {state['error']}")
    return state["scorer"]


def _check_categories(sc: Scorer, policies: list[dict]) -> None:
    errors = []
    for i, p in enumerate(policies):
        for e in validate_policy(p, sc.encoder.cat_vocab):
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


def _years(n: float) -> str:
    n = int(round(n))
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} год"
    return f"{n} года" if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else f"{n} лет"


def _x(r: float) -> str:
    """Множитель для людей: ×2,3 или ×0,85."""
    return "×" + (_n(r, 1) if r >= 1.95 else _n(r, 2))


def _value(p: dict, g: str) -> tuple[str, str]:
    """Значение признака и короткая подсказка, что оно значит для риска."""
    if g == "BonusMalus":
        return f"BM {p['BonusMalus']:g}", bm_note(p["BonusMalus"])
    if g == "DrivAge":
        a = p["DrivAge"]
        note = ("молодой водитель" if a <= 20 else "небольшой стаж" if a <= 25 else "пожилой водитель" if a >= 71 else "")
        return _years(a), note
    if g == "VehPower":
        return f"класс {p['VehPower']:g}", "мощный автомобиль" if p["VehPower"] >= 9 else ""
    if g == "VehAge":
        a = p["VehAge"]
        return ("новая" if a == 0 else _years(a)), ("старый автомобиль" if a >= 11 else "")
    if g == "Density":
        d = p["Density"]
        note = "крупный город" if d >= 5000 else "сельская местность" if d < 100 else ""
        return f"{d:,.0f}".replace(",", " ") + f" чел./км², зона {p['Area']}", note
    if g == "VehGas":
        return GAS_NAMES.get(p["VehGas"], p["VehGas"]), ""
    if g == "Region":
        return f"{p['Region']} {REGION_NAMES.get(p['Region'], '')}".strip(), ""
    return str(p[g]), ""


def _claims(n: int) -> str:
    w = "авария" if n % 10 == 1 and n % 100 != 11 else ("аварии" if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14)
                                                        else "аварий")
    return f"{n} {w}"


FACTOR_NAMES = {**RU, "Density": "Плотность и зона", "VehAge": "Возраст автомобиля", "VehPower": "Мощность"}


def _result(p: dict, r: dict, sc: Scorer) -> dict:
    """Ответ для сотрудника: итог, место на шкале портфеля, причины, надёжность, сравнение моделей."""
    lam = r["freq"]
    factors = []
    for e in r["effects"]:
        value, note = _value(p, e["feature"])
        factors.append({"feature": e["feature"], "name": FACTOR_NAMES[e["feature"]], "value": value, "note": note,
                        "ratio": round(e["ratio"], 4),
                        "effect": "↑" if e["ratio"] >= 1.05 else "↓" if e["ratio"] <= 1 / 1.05 else "="})
    up = [f for f in factors if f["effect"] == "↑"][:2]
    down = [f for f in factors if f["effect"] == "↓"][:1]
    vt = r["vs_typical"]
    head = (f"в {_n(vt, 1)} раза выше" if vt >= 1.1 else f"в {_n(1 / vt, 1)} раза ниже" if vt <= 0.9 else "на уровне")
    summary = f"Прогноз {head} типичного полиса"
    reasons = [f"{f['value']} {_x(f['ratio'])}" for f in up] + [f"{f['value']} {_x(f['ratio'])}" for f in down]
    if reasons:
        summary += ": " + ", ".join(reasons)
    summary += "."

    notes = []
    if r["model"] == "cann":
        c = r["correction"]
        same = [d for d in r["correction_drivers"] if np.log(d["ratio"]) * np.log(c) > 0]   # в ту же сторону
        d = same[0] if same else None
        why = (f", в основном из-за признака «{FACTOR_NAMES[d['feature']].lower()}» ({_x(d['ratio'])})"
               if d and abs(np.log(d["ratio"])) > np.log(1.1) else "")
        if c >= 1.2 or c <= 0.83:
            notes.append(f"Формула даёт {_n(r['formula_freq'], 3)}, нейросеть {'повысила' if c > 1 else 'снизила'} "
                         f"прогноз в {_n(max(c, 1 / c), 1)} раза{why}.")
        else:
            notes.append("Поправка нейросети небольшая: формула описывает этот полис хорошо.")
    sup = r.get("support")
    if sup and sup["level"] == "низкая":
        notes.append(f"Похожих полисов (возраст {sup['age']}, BM {sup['bm']}) в данных мало: {_n(sup['exposure'], 0)} "
                     f"полис-лет и {_claims(sup['claims'])} в тестовой выборке. Прогноз ненадёжен — нужна ручная проверка.")
    allf = {r["model"]: lam, **r["others"]}
    if max(allf.values()) / min(allf.values()) >= 2:
        lo, hi = min(allf, key=allf.get), max(allf, key=allf.get)
        each = ", ".join(f"{MODELS[k]['short']} {_n(allf[k], 3)}" for k in MODELS if k in allf)
        notes.append(f"Модели расходятся в {_n(allf[hi] / allf[lo], 1)} раза ({each}). Опираться на CANN: "
                     "на тестовой выборке она точнее всех и её сильные поправки подтверждались фактом.")

    res = {
        "frequency": round(lam, 5),
        "one_in_years": round(1 / lam, 1),
        "risk": {"score": r["risk_score"], "level": r["risk_level"], "vs_portfolio": round(r["vs_portfolio"], 3),
                 "portfolio_frequency": PORTFOLIO_FREQ, "definition": RISK_SCORE_DEFINITION},
        "premium": {"estimate": round(r["premium"]), "mean_claim": round(r["mean_claim"]), "currency": "EUR",
                    "low": round(r.get("premium_low", r["premium"])), "high": round(r.get("premium_high", r["premium"]))},
        "claims_probability": {k: round(v, 4) for k, v in r["p_claims"].items()},
        "typical": {"frequency": round(r["typical_freq"], 5), "ratio": round(vt, 3)},
        "summary": summary,
        "factors": factors,
        "notes": notes,
        "compare": {k: round(v, 5) for k, v in allf.items()},
        "reliability": ({"level": sup["level"], "segment": f"возраст {sup['age']}, BM {sup['bm']}",
                         "exposure": sup["exposure"], "claims": sup["claims"],
                         "expected_glm": sup.get("mu_glm"), "expected_cann": sup.get("mu_cann")} if sup else None),
    }
    if "members" in r:
        res["members_frequency"] = [round(v, 5) for v in r["members"]]
    if r["model"] == "cann":
        res["cann"] = {"formula": round(r["formula_freq"], 5), "correction": round(r["correction"], 4)}
    return res


def _model_info(sc: Scorer, key: str, ms: float) -> dict:
    m = MODELS[key]
    return {"key": key, "name": m["name"], "about": m["about"], "test": sc.web_meta["test_metrics"].get(key),
            "version": __version__, "runtime": "ONNX Runtime (CPU)" if key != "glm" else "numpy (формула)",
            "inference_ms": round(ms, 2)}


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
    sc = state["scorer"]
    return {"status": "ok" if sc is not None else "degraded", "version": __version__,
            "model_loaded": sc is not None, "models": sc.available if sc else [],
            "model_file": str(MODEL_DIR / "model.onnx"), "error": state["error"],
            "uptime_s": round(time.time() - state["started"], 1)}


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    """Справочники для формы, диапазоны, готовые случаи и список моделей."""
    sc = _scorer()
    vocab = sc.encoder.cat_vocab
    names = {"Area": AREA_NAMES, "VehGas": GAS_NAMES, "Region": REGION_NAMES}
    return {
        "version": __version__,
        "ranges": {k: {"min": lo, "max": hi, "name": RU[k]} for k, (lo, hi) in VALID_RANGES.items()},
        "categories": {c: [{"value": v, "label": (f"{v} — {names[c][v]}" if c == "Region" else names.get(c, {}).get(v, v))}
                           for v in sorted(vocab[c], key=lambda s: (len(s), s))] for c in CAT_FEATURES},
        "examples": EXAMPLES,
        "models": [{"key": k, **MODELS[k], "test": sc.web_meta["test_metrics"].get(k)} for k in sc.available],
        "typical_policy": REFERENCE_POLICY,
        "risk_score_definition": RISK_SCORE_DEFINITION,
        "compare_cases": COMPARE_CASES,
        "evidence": {k: sc.web_meta.get(k) for k in ("test_metrics", "bootstrap_vs_glm", "groups")},
    }


@app.post("/predict")
def predict(policy: Policy, model: str = Query("cann", description="cann (итоговая), mlp или glm")) -> dict[str, Any]:
    """Прогноз для одного полиса с объяснением по выбранной модели."""
    sc = _scorer()
    if model not in sc.available:
        raise HTTPException(status_code=422, detail={"detail": "Неизвестная модель",
                                                     "errors": [f"модель: допустимо {', '.join(sc.available)}"]})
    p = policy.model_dump()
    _check_categories(sc, [p])
    r = sc.explain(p, model)
    res = _result(p, r, sc)
    log.info("predict[%s]: риск-скор %d, %.2f мс", model, res["risk"]["score"], r["inference_ms"])
    return {"id": uuid.uuid4().hex[:8], "result": res, "model": _model_info(sc, model, r["inference_ms"])}


@app.post("/predict/batch")
def predict_batch(batch: Batch) -> dict[str, Any]:
    """Прогноз итоговой модели для списка полисов (до 1000), без объяснений."""
    sc = _scorer()
    policies = [p.model_dump() for p in batch.policies]
    _check_categories(sc, policies)
    t0 = time.perf_counter()
    f = sc.frequency("cann", policies)["freq"]
    ms = (time.perf_counter() - t0) * 1000
    results = [{"frequency": round(float(x), 5), "risk_score": sc.percentile(float(x)),
                "risk_level": risk_band(float(x) / PORTFOLIO_FREQ)} for x in f]
    log.info("predict/batch: %d полисов, %.2f мс", len(results), ms)
    return {"n": len(results), "results": results, "model": _model_info(sc, "cann", ms)}
