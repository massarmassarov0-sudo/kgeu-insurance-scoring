from pathlib import Path

import pytest

from src.economics import CALC, compute, load_params, sensitivity

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def values():
    return {k: float(v["value"]) for k, v in load_params(ROOT / "configs" / "economics.yaml").items()}


def test_every_parameter_has_source_and_date(values):
    params = load_params(ROOT / "configs" / "economics.yaml")
    assert all(p["source"] and "date" in p for p in params.values())


def test_tco_counts_capex_once(values):
    r = compute(values)        # при сроке службы 3 года 3·OPEX = CAPEX + 3·(OPEX − амортизация)
    assert r["TCO_local"] == pytest.approx(r["CAPEX_local"] + 3 * (r["OPEX_local"] - r["amort"]))
    assert r["Cinf_local"] == pytest.approx(r["OPEX_local"] / values["Q_year"])


def test_cost_per_inference_falls_with_load(values):
    rows = [r for r in sensitivity(values) if r["parameter"] == "Нагрузка"]
    assert rows[0]["Cinf_local"] > rows[1]["Cinf_local"] > rows[2]["Cinf_local"]


def test_formula_names_are_unique_and_excel_stores_values(values):
    from openpyxl import load_workbook
    names = [c[1] for c in CALC]
    assert len(names) == len(set(names))
    path, r = ROOT / "reports" / "economics.xlsx", compute(values)
    formulas, stored = load_workbook(path), load_workbook(path, data_only=True)
    for row, (_, key, *_rest) in enumerate(CALC, 2):
        assert str(formulas["Расчёт"].cell(row, 3).value).startswith("=")
        assert stored["Расчёт"].cell(row, 3).value == pytest.approx(r[key])
