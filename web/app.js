// Интерфейс сотрудника: параметры полиса → POST /predict?model=… Всё считает сервер (ONNX Runtime).
const $ = s => document.querySelector(s);
const fmt = (v, d = 3) => Number(v).toLocaleString("ru-RU", { minimumFractionDigits: d, maximumFractionDigits: d });
const money = v => Number(v).toLocaleString("ru-RU") + " €";
const times = r => fmt(r, r >= 1.95 ? 1 : 2);
const NUM = ["DrivAge", "BonusMalus", "VehPower", "VehAge", "Density"];
const CAT = ["Area", "VehBrand", "VehGas", "Region"];
let META = null, MODE = "single", EXAMPLE = null;
const cases = () => MODE === "compare" ? META.compare_cases : META.examples;
const plural = (n, one, few, many) => n % 10 === 1 && n % 100 !== 11 ? one
  : [2, 3, 4].includes(n % 10) && ![12, 13, 14].includes(n % 100) ? few : many;

// ---------------------------------------------------------------- запуск
async function init() {
  try {
    const r = await fetch("/api/meta");
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    META = await r.json();
  } catch (e) { showErrors([`сервис недоступен: ${e.message}`]); return; }

  for (const c of CAT) {
    document.querySelector(`select[name=${c}]`).innerHTML =
      META.categories[c].map(o => `<option value="${o.value}">${o.label}</option>`).join("");
  }
  for (const [k, r] of Object.entries(META.ranges)) {
    const inp = document.querySelector(`input[name=${k}]`);
    inp.min = r.min; inp.max = r.max; inp.placeholder = `${r.min}–${r.max}`;
  }
  $("#model").innerHTML = META.models.map(m =>
    `<option value="${m.key}">${m.name}${m.test ? ` (точность D² ${fmt(m.test.d2 * 100, 1)} %)` : ""}</option>`).join("");
  $("#model").value = "cann";
  $("#model").addEventListener("change", () => $("#form").requestSubmit());
  $("#example").addEventListener("change", () => {
    const i = $("#example").value;
    if (i === "") return;
    EXAMPLE = cases()[i]; fill(EXAMPLE.policy); $("#form").requestSubmit();
  });
  $("#form").addEventListener("input", ev => {
    if (ev.target.closest(".fields")) { EXAMPLE = null; $("#example").value = ""; }
  });
  document.querySelectorAll(".tab").forEach(t => t.addEventListener("click", () => setMode(t.dataset.mode, 0)));

  const q = new URLSearchParams(location.search);   // ?tab=compare&case=2, ?case=4&model=glm
  if (META.models.some(m => m.key === q.get("model"))) $("#model").value = q.get("model");
  setMode(q.get("tab") === "compare" ? "compare" : "single", Number(q.get("case") || 1) - 1);
}

function setMode(mode, i) {
  MODE = mode;
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.dataset.mode === mode));
  $("#model-pick").hidden = mode === "compare";
  $("#single").hidden = true; $("#compare").hidden = true;
  $("#example").innerHTML = `<option value="">— свой полис —</option>` +
    cases().map((e, k) => `<option value="${k}">${e.title} — ${e.hint}</option>`).join("");
  EXAMPLE = cases()[i] || cases()[0];
  $("#example").value = cases().indexOf(EXAMPLE);
  fill(EXAMPLE.policy);
  $("#form").requestSubmit();
}

function fill(p) {
  for (const [k, v] of Object.entries(p)) { const el = document.querySelector(`#form [name=${k}]`); if (el) el.value = v; }
}

// ---------------------------------------------------------------- проверка ввода (сервер проверяет ещё раз)
function readForm() {
  const policy = {}, errors = [];
  document.querySelectorAll("#form .bad").forEach(x => x.classList.remove("bad"));
  for (const k of NUM) {
    const el = document.querySelector(`#form [name=${k}]`), raw = el.value.trim(), r = META.ranges[k];
    if (raw === "") { errors.push(`${r.name}: поле не заполнено`); el.classList.add("bad"); continue; }
    const v = Number(raw.replace(",", "."));
    if (!Number.isFinite(v)) { errors.push(`${r.name}: нужно число`); el.classList.add("bad"); continue; }
    if (v < r.min || v > r.max) { errors.push(`${r.name}: допустимо от ${r.min} до ${r.max}`); el.classList.add("bad"); }
    policy[k] = v;
  }
  for (const k of CAT) policy[k] = document.querySelector(`#form [name=${k}]`).value;
  return { policy, errors };
}

function showErrors(list) {
  $("#errors").hidden = !list.length;
  $("#errors").innerHTML = list.length ? `<b>Проверьте данные:</b><ul>${list.map(e => `<li>${e}</li>`).join("")}</ul>` : "";
}

$("#form").addEventListener("submit", async ev => {
  ev.preventDefault();
  if (!META) return;
  const { policy, errors } = readForm();
  showErrors(errors);
  if (errors.length) return;
  const call = async model => {
    const r = await fetch(`/predict?model=${model}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(policy) });
    const data = await r.json();
    if (!r.ok) throw Object.assign(new Error(), { errors: data.errors || [data.detail || "ошибка сервера"] });
    return data;
  };
  $("#submit").disabled = true;
  try {
    if (MODE === "compare") {
      const [glm, cann] = await Promise.all([call("glm"), call("cann")]);
      renderCompare(glm.result, cann.result);
    } else {
      renderSingle((await call($("#model").value)).result, $("#model").value);
    }
  } catch (e) {
    showErrors(e.errors || ["сервис не отвечает: " + e.message]);
  } finally { $("#submit").disabled = false; }
});

// ---------------------------------------------------------------- вкладка «Оценка полиса»
function level(el, lvl) { el.textContent = lvl; el.className = `level lvl-${lvl}`; }

function renderSingle(r, model) {
  $("#single").hidden = false;
  level($("#level"), r.risk.level);
  const k = r.risk.vs_portfolio;
  $("#freq").textContent = `${fmt(r.frequency)} аварии в год — ` +
    (k >= 1.1 ? `в ${fmt(k, 1)} раза выше среднего` : k < 0.9 ? `в ${fmt(1 / k, 1)} раза ниже среднего` : "примерно как в среднем");
  $("#rank").textContent = `выше, чем у ${r.risk.score} % полисов портфеля`;
  $("#premium").textContent = money(r.premium.estimate);

  const top = r.factors.filter(f => f.ratio >= 1.1 || f.ratio <= 1 / 1.1).slice(0, 3);
  $("#reasons").innerHTML = top.map(f => {
    const up = f.ratio > 1;
    return `<div class="r"><span>${f.name}: ${f.value}${f.note ? ` <small>— ${f.note}</small>` : ""}</span>
      <b class="${up ? "up" : "down"}">${up ? "повышает" : "снижает"} ×${times(f.ratio)}</b></div>`;
  }).join("") || `<div class="r"><span>Все признаки близки к обычному полису (45 лет, BM 50).</span></div>`;

  $("#chain").hidden = model !== "cann";
  if (r.cann) $("#chain").textContent = `Как считала CANN: формула ${fmt(r.cann.formula)} × поправка сети ×${times(r.cann.correction)} = ${fmt(r.frequency)}`;

  const fact = EXAMPLE && EXAMPLE.fact;
  $("#fact").hidden = !fact;
  if (fact) {
    const mu = r.frequency * fact.exposure;
    $("#fact").innerHTML = `<b>Реальный полис из тестовой выборки:</b> за ${fmt(fact.exposure, 2)} года было
      ${fact.claims} ${plural(fact.claims, "авария", "аварии", "аварий")}, модель ждала ${fmt(mu, 2)}.
      Модель оценивает средний риск похожих водителей, а такая серия аварий — случайность.`;
  }
  const low = r.reliability && r.reliability.level === "низкая";
  $("#warning").hidden = !low;
  if (low) $("#warning").textContent = `Похожих полисов в данных мало (${r.reliability.segment}) — прогноз проверить вручную.`;
}

// ---------------------------------------------------------------- вкладка «Формула vs CANN»
function side(r, name) {
  return `<div class="name">${name}</div>
    <div class="big">${fmt(r.frequency)}</div><div class="line muted">аварии в год</div>
    <div class="level lvl-${r.risk.level}">${r.risk.level}</div>
    <div class="line">премия <b>${money(r.premium.estimate)}</b> в год</div>`;
}

const bar = (cls, name, v, max) =>
  `<div class="check ${cls}"><span>${name}</span><div class="bar"><i style="width:${v / max * 100}%"></i></div><span class="v">${fmt(v, 0)}</span></div>`;

function renderCompare(g, c) {
  $("#compare").hidden = false;
  $("#side-glm").innerHTML = side(g, "Тарифная формула");
  $("#side-cann").innerHTML = side(c, "CANN (наша модель)");
  const k = c.frequency / g.frequency;
  $("#why-head").textContent = k >= 1.15 ? `CANN выше формулы в ${times(k)} раза`
    : k <= 0.87 ? `CANN ниже формулы в ${times(1 / k)} раза` : "Модели согласны";
  $("#why").textContent = EXAMPLE ? EXAMPLE.why : "Свой полис: сравните причины на вкладке «Оценка полиса».";

  const rel = c.reliability;
  if (rel && rel.expected_glm != null && rel.claims >= 5) {
    const max = Math.max(rel.claims, rel.expected_glm, rel.expected_cann);
    $("#check").innerHTML = `<p class="line"><b>Проверка по факту:</b> у похожих водителей в тестовой выборке
      (${rel.segment}) было ${rel.claims} ${plural(rel.claims, "авария", "аварии", "аварий")}. Сколько ждали модели:</p>`
      + bar("fact", "факт", rel.claims, max) + bar("glm", "формула", rel.expected_glm, max) + bar("cann", "CANN", rel.expected_cann, max);
  } else {
    $("#check").innerHTML = `<p class="line muted">Похожих полисов в тестовой выборке слишком мало — проверить по факту нельзя.</p>`;
  }
  renderGroups();
}

function renderGroups() {
  const ev = META.evidence;
  if (!ev || !ev.groups) return;
  const pick = ["Все полисы test", "Сеть подняла формулу в 1,5–2,5 раза", "Сеть снизила формулу (поправка < ×0,7)", "Водители 71+, BM 51–70"];
  const rows = ev.groups.filter(x => pick.includes(x.name));
  $("#groups").innerHTML = `<tr><th>Группа полисов</th><th>Было аварий</th><th>Ждала формула</th><th>Ждала CANN</th></tr>` +
    rows.map(x => {
      const best = Math.abs(x.cann - x.claims) < Math.abs(x.glm - x.claims) ? "cann" : "glm";
      return `<tr><td>${x.name.replace(" test", "")}</td><td>${x.claims}</td>
        <td class="${best === "glm" ? "best" : ""}">${x.glm}</td><td class="${best === "cann" ? "best" : ""}">${x.cann}</td></tr>`;
    }).join("");
  const t = ev.test_metrics, b = ev.bootstrap_vs_glm;
  $("#overall").textContent = `Точность (D²): формула ${fmt(t.glm.d2 * 100, 1)} %, CANN ${fmt(t.cann.d2 * 100, 1)} %.`
    + (b ? ` CANN точнее в ${fmt(b.share_cann_better * 100, 0)} % из 1000 bootstrap-перевыборок.` : "");
}

init();
