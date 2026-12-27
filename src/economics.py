"""Экономика внедрения скоринга (раздел 5 методички): CAPEX, OPEX, TCO, себестоимость инференса,
сравнение вариантов, точка безубыточности, эффект и чувствительность.

    python -m src.economics [--config configs/economics.yaml]

Параметры с источниками и датами — configs/economics.yaml. Каждая расчётная величина задана одной формулой,
которая и вычисляется здесь, и записывается в Excel как живая формула через именованные ячейки:
reports/economics.xlsx можно менять (например, тариф или нагрузку) — всё пересчитается.
TCO своего сервера = 3 · OPEX, где CAPEX входит через амортизацию CAPEX / T_life: при сроке службы 3 года это
ровно CAPEX (= CAPEX + 3·(OPEX − амортизация)); при 2 годах учитывается замена, при 5 — остаточная стоимость.
Так CAPEX не попадает в TCO дважды (как было бы в «CAPEX + 3·OPEX» при амортизации внутри OPEX).
Выход: reports/economics.xlsx, reports/economics_summary.csv, reports/economics_sensitivity.csv,
reports/figures/economics_tco.png, reports/figures/economics_sensitivity.png.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import yaml

# (блок, имя, подпись, единица, формула). Формула — общая для Python и Excel: имена, + − * /, MAX(…).
CALC = [
    ("Нагрузка", "Q_day", "Расчётов в день", "шт./день", "Q_year/365"),
    ("Нагрузка", "core_rps", "Пропускная способность одного ядра CPU", "расчётов/с", "1000/latency_p95_ms"),
    ("Нагрузка", "peak_util", "Загрузка одного ядра в пик", "доля", "peak_rps/core_rps"),

    ("CAPEX", "CAPEX_local", "CAPEX: свой сервер (мини-ПК; лицензии — open source, 0 руб.)", "руб.", "hw_price"),

    ("OPEX: свой сервер", "amort", "Амортизация", "руб./год", "CAPEX_local/life_years"),
    ("OPEX: свой сервер", "el_cost", "Электроэнергия", "руб./год", "hw_power_kw*hours_year*el_tariff"),
    ("OPEX: свой сервер", "maint", "Обслуживание и ремонт", "руб./год", "maint_share*CAPEX_local"),
    ("OPEX: свой сервер", "staff", "Сопровождение (ML-инженер)", "руб./год", "fte*salary_ml*12*(1+k_soc)"),
    ("OPEX: свой сервер", "train_year", "Переобучение (облачная ВМ с T4)", "руб./год",
     "retrains_year*train_gpu_hours*gpu_hour_price"),
    ("OPEX: свой сервер", "OPEX_local", "Итого OPEX: свой сервер", "руб./год",
     "amort+el_cost+maint+staff+train_year"),

    ("OPEX: облачная ВМ", "vm_year", "Аренда ВМ Yandex Cloud (2 × 50 % vCPU, 4 ГБ, SSD 20 ГБ, IP)", "руб./год",
     "hours_year*(vm_vcpu*vm_vcpu_price+vm_ram_gb*vm_ram_price+vm_disk_gb*vm_disk_price+vm_ip_price)"),
    ("OPEX: облачная ВМ", "OPEX_vm", "Итого OPEX: облачная ВМ", "руб./год", "vm_year+staff+train_year"),

    ("OPEX: serverless", "fn_gbh_year", "Объём выполнения функций", "ГБ·ч/год", "Q_year*fn_mem_gb*fn_dur_s/3600"),
    ("OPEX: serverless", "fn_year", "Cloud Functions (сверх бесплатного объёма)", "руб./год",
     "12*(fn_gbh_price*MAX(0,fn_gbh_year/12-fn_free_gbh)+fn_call_price*MAX(0,Q_year/1000000/12-fn_free_calls_m))"),
    ("OPEX: serverless", "OPEX_fn", "Итого OPEX: serverless", "руб./год", "fn_year+staff+train_year"),

    ("TCO и себестоимость", "TCO_local", "TCO за 3 года: свой сервер = 3·OPEX (CAPEX — через амортизацию)", "руб.",
     "3*OPEX_local"),
    ("TCO и себестоимость", "TCO_vm", "TCO за 3 года: облачная ВМ", "руб.", "3*OPEX_vm"),
    ("TCO и себестоимость", "TCO_fn", "TCO за 3 года: serverless", "руб.", "3*OPEX_fn"),
    ("TCO и себестоимость", "C_train", "Себестоимость одного обучения", "руб.", "train_gpu_hours*gpu_hour_price"),
    ("TCO и себестоимость", "Cinf_local", "Себестоимость инференса: свой сервер", "руб./расчёт", "OPEX_local/Q_year"),
    ("TCO и себестоимость", "Cinf_vm", "Себестоимость инференса: облачная ВМ", "руб./расчёт", "OPEX_vm/Q_year"),
    ("TCO и себестоимость", "Cinf_fn", "Себестоимость инференса: serverless", "руб./расчёт", "OPEX_fn/Q_year"),
    ("TCO и себестоимость", "Cinf_local_hw", "в т. ч. только оборудование и электричество (свой сервер)",
     "руб./расчёт", "(amort+el_cost+maint)/Q_year"),

    ("Сравнение с ручным расчётом", "c_manual", "Стоимость ручного расчёта одного полиса", "руб./расчёт",
     "salary_uw*(1+k_soc)/(work_hours_month*60)*uw_minutes"),
    ("Сравнение с ручным расчётом", "manual_year", "Ручной расчёт: затраты в год", "руб./год", "c_manual*Q_year"),
    ("Сравнение с ручным расчётом", "c_var_local", "Переменные затраты своего сервера (электричество на расчёт)",
     "руб./расчёт", "hw_power_kw*el_tariff*latency_p95_ms/1000/3600"),
    ("Сравнение с ручным расчётом", "Q_breakeven", "Точка безубыточности Q* = OPEX / (c_ручн − c_перем)",
     "расчётов/год", "OPEX_local/(c_manual-c_var_local)"),

    ("Эффект: точность тарифа", "under_cost_glm", "Цена недооценки на полисо-год: формула", "руб./полисо-год",
     "under_glm/test_exposure*mean_claim_eur*eur_rub"),
    ("Эффект: точность тарифа", "under_cost_cann", "Цена недооценки на полисо-год: CANN", "руб./полисо-год",
     "under_cann/test_exposure*mean_claim_eur*eur_rub"),
    ("Эффект: точность тарифа", "mis_rub_glm", "Неверно распределённая премия в портфеле: формула", "руб./год",
     "mis_glm/test_exposure*portfolio_py*mean_claim_eur*eur_rub"),
    ("Эффект: точность тарифа", "mis_rub_cann", "Неверно распределённая премия в портфеле: CANN", "руб./год",
     "mis_cann/test_exposure*portfolio_py*mean_claim_eur*eur_rub"),
    ("Эффект: точность тарифа", "dProfit", "ΔProfit: снижение потерь от антиотбора", "руб./год",
     "k_adverse*(mis_rub_glm-mis_rub_cann)"),
    ("Эффект: точность тарифа", "payback_years", "Окупаемость = CAPEX / (ΔProfit − OPEX)", "лет",
     "CAPEX_local/(dProfit-OPEX_local)"),
    ("Эффект: точность тарифа", "payback_months", "Окупаемость в месяцах", "мес.", "12*payback_years"),
    ("Эффект: точность тарифа", "ROI_3y", "ROI за 3 года = (3·ΔProfit − TCO) / TCO", "доля",
     "(3*dProfit-TCO_local)/TCO_local"),
]

SENSITIVITY = [  # (параметр, подпись, множители)
    ("Q_year", "Нагрузка", [0.5, 1, 2]),
    ("el_tariff", "Тариф на электроэнергию", [0.7, 1, 1.3]),
    ("salary_ml", "Стоимость сопровождения", [0.7, 1, 1.3]),
    ("cloud", "Цены облака (ВМ, функции, GPU)", [0.7, 1, 1.3]),
    ("life_years", "Срок службы оборудования", [2 / 3, 1, 5 / 3]),
    ("k_adverse", "Доля ошибки, переходящая в потери", [0.5, 1, 2]),
]
CLOUD_KEYS = ["vm_vcpu_price", "vm_ram_price", "vm_disk_price", "vm_ip_price", "fn_gbh_price", "fn_call_price",
              "gpu_hour_price"]
OUT_KEYS = ["TCO_local", "TCO_vm", "TCO_fn", "Cinf_local", "Cinf_vm", "Cinf_fn", "ROI_3y"]


def load_params(path: Path) -> dict[str, dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def compute(values: dict[str, float]) -> dict[str, float]:
    env = dict(values)
    for _, name, _, _, formula in CALC:
        env[name] = eval(formula, {"__builtins__": {}, "MAX": max}, env)  # noqa: S307 — формулы из этого файла
    return env


def sensitivity(values: dict[str, float]) -> list[dict]:
    rows = []
    for key, label, mults in SENSITIVITY:
        for m in mults:
            v = dict(values)
            for k in (CLOUD_KEYS if key == "cloud" else [key]):
                v[k] = values[k] * m
            r = compute(v)
            years = round(v["life_years"])
            shown = (f"{years} года" if years in (2, 3, 4) else f"{years} лет") if key == "life_years" \
                else f"×{m:g}".replace(".", ",")
            rows.append({"parameter": label, "change": shown, **{k: r[k] for k in OUT_KEYS}})
    return rows


# --------------------------------------------------------------------------- Excel

def write_excel(params: dict[str, dict], res: dict[str, float], sens: list[dict], path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.workbook.defined_name import DefinedName

    wb = Workbook()
    head = PatternFill("solid", fgColor="DCE6F0")
    bold, thin = Font(bold=True), Side(style="thin", color="B8C2CC")
    wrap = Alignment(wrap_text=True, vertical="top")

    def define(name: str, sheet: str, cell: str) -> None:
        dn = DefinedName(name, attr_text=f"'{sheet}'!${cell[0]}${cell[1:]}")
        wb.defined_names[name] = dn

    def header(ws, cols, widths):
        ws.append(cols)
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w
            c = ws.cell(row=1, column=i)
            c.fill, c.font, c.alignment = head, bold, wrap
        ws.freeze_panes = "A2"

    ws = wb.active
    ws.title = "Параметры"
    header(ws, ["Код", "Параметр", "Значение", "Единица", "Источник", "Дата"], [16, 52, 13, 18, 70, 12])
    for i, (key, p) in enumerate(params.items(), start=2):
        ws.append([key, p["name"], p["value"], p["unit"], p["source"], str(p["date"])])
        define(key, "Параметры", f"C{i}")
        for col in range(1, 7):
            ws.cell(row=i, column=col).alignment = wrap
        ws.cell(row=i, column=3).fill = PatternFill("solid", fgColor="FFF7D6")

    ws = wb.create_sheet("Расчёт")
    header(ws, ["Блок", "Показатель", "Значение", "Единица", "Формула", "Код"], [26, 60, 16, 16, 70, 16])
    row = 2
    for block, name, label, unit, formula in CALC:
        ws.append([block, label, "=" + formula, unit, formula, name])
        define(name, "Расчёт", f"C{row}")
        c = ws.cell(row=row, column=3)
        c.number_format = "0.0%" if unit == "доля" else ("#,##0.00" if abs(res[name]) < 100 else "#,##0")
        for col in range(1, 7):
            ws.cell(row=row, column=col).alignment = wrap
        if name.startswith(("OPEX_", "TCO_", "Cinf_", "dProfit", "Q_breakeven", "ROI")):
            for col in range(1, 7):
                ws.cell(row=row, column=col).font = bold
        row += 1

    ws = wb.create_sheet("Сравнение")
    header(ws, ["Показатель", "Свой сервер", "Облачная ВМ", "Serverless", "Ручной расчёт"], [42, 16, 16, 16, 16])
    table = [("CAPEX, руб.", "=CAPEX_local", 0, 0, 0),
             ("OPEX, руб./год", "=OPEX_local", "=OPEX_vm", "=OPEX_fn", "=manual_year"),
             ("в т. ч. инфраструктура, руб./год", "=amort+el_cost+maint", "=vm_year", "=fn_year", 0),
             ("в т. ч. сопровождение и переобучение, руб./год", "=staff+train_year", "=staff+train_year",
              "=staff+train_year", 0),
             ("TCO за 3 года, руб.", "=TCO_local", "=TCO_vm", "=TCO_fn", "=3*manual_year"),
             ("Себестоимость расчёта, руб.", "=Cinf_local", "=Cinf_vm", "=Cinf_fn", "=c_manual")]
    for r in table:
        ws.append(list(r))
    for rr in range(2, 2 + len(table)):
        for cc in range(2, 6):
            ws.cell(row=rr, column=cc).number_format = "#,##0.00" if rr == 1 + len(table) else "#,##0"

    ws = wb.create_sheet("Чувствительность")
    cols = ["Параметр", "Изменение", "TCO свой сервер", "TCO облачная ВМ", "TCO serverless",
            "Себест. свой сервер", "Себест. ВМ", "Себест. serverless", "ROI 3 года"]
    header(ws, cols, [34, 12, 16, 16, 16, 14, 14, 14, 12])
    for r in sens:
        ws.append([r["parameter"], r["change"], *[round(r[k], 4) for k in OUT_KEYS]])
    for rr in range(2, 2 + len(sens)):
        for cc in range(3, 6):
            ws.cell(row=rr, column=cc).number_format = "#,##0"
        for cc in range(6, 9):
            ws.cell(row=rr, column=cc).number_format = "#,##0.00"
        ws.cell(row=rr, column=9).number_format = "0%"
    ws.append([])
    ws.append(["Значения посчитаны src/economics.py по тем же формулам, что на листе «Расчёт» (меняется один параметр)."])

    for sh in wb.worksheets:
        for r in sh.iter_rows():
            for c in r:
                c.border = Border(top=thin, bottom=thin, left=thin, right=thin) if c.value is not None else Border()
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


# --------------------------------------------------------------------------- графики

def store_values(path: Path, names: dict[str, float]) -> int:
    """Дописывает к формулам их значения: openpyxl сохраняет формулы без результата, и без пересчёта
    (просмотр на телефоне, защищённый режим Excel) ячейки были бы пустыми. Сами формулы не меняются."""
    import re
    import zipfile
    from html import unescape

    count = 0

    def fill(m: re.Match) -> str:
        nonlocal count
        count += 1
        value = eval(unescape(m.group(1)), {"__builtins__": {}, "MAX": max}, names)  # noqa: S307 — формулы из CALC
        return f"<f>{m.group(1)}</f><v>{value!r}</v>"

    with zipfile.ZipFile(path) as z:
        parts = [(i, z.read(i)) for i in z.infolist()]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for info, data in parts:
            if info.filename.startswith("xl/worksheets/sheet"):
                data = re.sub(r"<f>([^<]*)</f><v\s*(?:/>|></v>)", fill, data.decode("utf-8")).encode("utf-8")
            z.writestr(info, data)
    return count


def plots(res: dict[str, float], sens: list[dict], fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    names = ["Свой сервер", "Облачная ВМ", "Serverless"]
    infra = [3 * (res["amort"] + res["el_cost"] + res["maint"]), 3 * res["vm_year"], 3 * res["fn_year"]]
    people = [3 * (res["staff"] + res["train_year"])] * 3
    ax.bar(names, people, color="#9fb7cc", label="сопровождение и переобучение")
    ax.bar(names, infra, bottom=people, color="#1f5f8b", label="оборудование / аренда / электричество")
    for i, (a, b) in enumerate(zip(people, infra)):
        ax.text(i, a + b, f"{(a + b) / 1e6:.2f}".replace(".", ",") + " млн руб.", ha="center", va="bottom", fontsize=10)
    ax.set_title(f"TCO за 3 года при {res['Q_year']:,.0f} расчётов в год".replace(",", " "))
    ax.legend(loc="lower right", fontsize=9)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:.1f}".replace(".", ",")))
    ax.set_ylabel("TCO за 3 года, млн руб.")
    ax.set_ylim(0, max(a + b for a, b in zip(people, infra)) * 1.15)
    fig.tight_layout()
    fig.savefig(fig_dir / "economics_tco.png", dpi=150)
    plt.close(fig)

    base = res["Cinf_local"]
    labels, lo, hi = [], [], []
    for key, label, mults in SENSITIVITY:
        if key == "k_adverse":
            continue
        vals = [r["Cinf_local"] for r in sens if r["parameter"] == label]
        changes = [r["change"] for r in sens if r["parameter"] == label]
        labels.append(f"{label} ({changes[0]} / {changes[-1]})")
        lo.append(vals[0] - base)
        hi.append(vals[-1] - base)
    order = sorted(range(len(labels)), key=lambda i: max(abs(lo[i]), abs(hi[i])))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    y = range(len(order))
    ax.barh(y, [lo[i] for i in order], color="#5dade2", label="параметр уменьшен")
    ax.barh(y, [hi[i] for i in order], color="#c0392b", alpha=.8, label="параметр увеличен")
    ax.set_yticks(list(y), [labels[i] for i in order], fontsize=9)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("изменение себестоимости расчёта, руб. (база " + f"{base:.2f}".replace(".", ",") + " руб.)")
    ax.set_title("Чувствительность себестоимости инференса (свой сервер)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "economics_sensitivity.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/economics.yaml")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()
    params = load_params(Path(a.config))
    values = {k: float(v["value"]) for k, v in params.items()}
    res = compute(values)
    sens = sensitivity(values)
    rep = Path(a.reports)
    with (rep / "economics_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["block", "key", "name", "value", "unit"])
        for block, name, label, unit, _ in CALC:
            w.writerow([block, name, label, res[name], unit])
    with (rep / "economics_sensitivity.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["parameter", "change", *OUT_KEYS])
        w.writeheader()
        w.writerows(sens)
    write_excel(params, res, sens, rep / "economics.xlsx")
    store_values(rep / "economics.xlsx", {**{k: float(v["value"]) for k, v in params.items()}, **res})
    plots(res, sens, rep / "figures")
    for block, name, label, unit, _ in CALC:
        print(f"{block:28s} {label:70s} {res[name]:>14,.2f} {unit}")


if __name__ == "__main__":
    main()
