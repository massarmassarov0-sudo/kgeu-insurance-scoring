// Интерфейс сотрудника: параметры полиса → POST /predict?model=… Всё считает сервер (ONNX Runtime).
const $ = (s, el = document) => el.querySelector(s);
const fmt = (v, d = 3) => Number(v).toLocaleString("ru-RU", { minimumFractionDigits: d, maximumFractionDigits: d });
const money = v => Number(v).toLocaleString("ru-RU") + " €";
const mult = r => "×" + fmt(r, r >= 1.95 ? 1 : 2);
const NUM = ["DrivAge", "BonusMalus", "VehPower", "VehAge", "Density"];
const CAT = ["Area", "VehBrand", "VehGas", "Region"];
let META = null, MODEL = "cann", EXAMPLE = null, MODE = "single";
const cases = () => MODE === "compare" ? META.compare_cases : META.examples;

const plural = (n, one, few, many) => n % 10 === 1 && n % 100 !== 11 ? one
  : [2, 3, 4].includes(n % 10) && ![12, 13, 14].includes(n % 100) ? few : many;
const years = v => { const n = Math.round(v); return `${n} ${plural(n, "год", "года", "лет")}`; };

// ---------------------------------------------------------------- справочники и готовые случаи
async function init() {
  try {
    const r = await fetch("/api/meta");
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    META = await r.json();
  } catch (e) {
    showErrors([`сервис недоступен: ${e.message}`]);
    return;
  }
  for (const c of CAT) {
    $(`select[name=${c}]`).innerHTML = META.categories[c].map(o => `<option value="${o.value}">${o.label}</option>`).join("");
  }
  for (const [k, r] of Object.entries(META.ranges)) {
    const inp = $(`input[name=${k}]`);
    inp.min = r.min; inp.max = r.max; inp.placeholder = `${r.min}–${r.max}`;
  }
  $("#models").innerHTML = META.models.map(m => `<button type="button" data-k="${m.key}" title="${m.about}">
      ${m.name}<small>${m.test ? `точность на test: D² ${fmt(m.test.d2 * 100, 1)} %` : ""}</small></button>`).join("");
  $("#models").addEventListener("click", ev => {
    const b = ev.target.closest("button"); if (!b) return;
    MODEL = b.dataset.k; markActive(); $("#form").requestSubmit();
  });
  $("#examples").addEventListener("click", ev => {
    const b = ev.target.closest("button"); if (!b) return;
    EXAMPLE = cases()[b.dataset.i]; fill(EXAMPLE.policy); markActive(); $("#form").requestSubmit();
  });
  document.querySelectorAll(".tab").forEach(t => t.addEventListener("click", () => setMode(t.dataset.mode, 0)));
  renderEvidence();
  $("#form").addEventListener("input", () => { EXAMPLE = null; markActive(); });
  $("#score-info").dataset.tip = META.risk_score_definition;
  const q = new URLSearchParams(location.search);   // ?case=4&model=glm или ?tab=compare&case=2 — сразу открыть случай
  if (META.models.some(x => x.key === q.get("model"))) MODEL = q.get("model");
  setMode(q.get("tab") === "compare" ? "compare" : "single", Number(q.get("case") || 1) - 1);
}

function setMode(mode, caseIndex) {
  MODE = mode;
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.dataset.mode === mode));
  $("#models-row").hidden = mode === "compare";
  $("#result").hidden = true; $("#cmp").hidden = true;
  $("#examples").innerHTML = cases().map((e, i) =>
    `<button type="button" data-i="${i}" class="${e.fact ? "miss" : ""}">${e.title}<small>${e.hint}</small></button>`).join("");
  EXAMPLE = cases()[caseIndex] || cases()[0];
  fill(EXAMPLE.policy); markActive();
  $("#form").requestSubmit();
}

function markActive() {
  document.querySelectorAll("#models button").forEach(b => b.classList.toggle("active", b.dataset.k === MODEL));
  document.querySelectorAll("#examples button").forEach(b =>
    b.classList.toggle("active", EXAMPLE !== null && cases()[b.dataset.i] === EXAMPLE));
}

function fill(p) {
  for (const [k, v] of Object.entries(p)) { const el = $(`[name=${k}]`, $("#form")); if (el) el.value = v; }
}

// ---------------------------------------------------------------- проверка в браузере (сервер проверяет ещё раз)
function readForm() {
  const f = $("#form"), policy = {}, errors = [];
  f.querySelectorAll(".bad").forEach(x => x.classList.remove("bad"));
  for (const k of NUM) {
    const el = $(`[name=${k}]`, f), raw = el.value.trim(), r = META.ranges[k];
    if (raw === "") { errors.push(`${r.name}: поле не заполнено`); el.classList.add("bad"); continue; }
    const v = Number(raw.replace(",", "."));
    if (!Number.isFinite(v)) { errors.push(`${r.name}: нужно число`); el.classList.add("bad"); continue; }
    if (v < r.min || v > r.max) { errors.push(`${r.name}: допустимо от ${r.min} до ${r.max}`); el.classList.add("bad"); }
    policy[k] = v;
  }
  for (const k of CAT) policy[k] = $(`[name=${k}]`, f).value;
  return { policy, errors };
}

function showErrors(list) {
  const box = $("#errors");
  box.hidden = !list.length;
  box.innerHTML = list.length ? `<b>Проверьте данные:</b><ul>${list.map(e => `<li>${e}</li>`).join("")}</ul>` : "";
}

$("#form").addEventListener("submit", async ev => {
  ev.preventDefault();
  if (!META) return;
  const { policy, errors } = readForm();
  showErrors(errors);
  if (errors.length) return;
  const btn = $("#submit"); btn.disabled = true;
  const call = async model => {
    const r = await fetch(`/predict?model=${model}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(policy) });
    const data = await r.json();
    if (!r.ok) throw Object.assign(new Error("bad input"), { errors: data.errors || [data.detail || "ошибка сервера"] });
    return data;
  };
  try {
    if (MODE === "compare") {
      const [glm, cann] = await Promise.all([call("glm"), call("cann")]);
      renderCompare(glm, cann);
    } else {
      render(await call(MODEL));
    }
  } catch (e) {
    if (e.errors) { showErrors(e.errors); return; }
    showErrors(["сервис не отвечает: " + e.message]);
  } finally { btn.disabled = false; }
});

// ---------------------------------------------------------------- результат
function poissonAtLeast(mu, k) {
  let p = 0, term = Math.exp(-mu);
  for (let i = 0; i < k; i++) { p += term; term *= mu / (i + 1); }
  return Math.max(0, 1 - p);
}

function renderFact(r) {
  const box = $("#fact");
  if (!EXAMPLE || !EXAMPLE.fact) { box.hidden = true; return; }
  const { exposure, claims } = EXAMPLE.fact, mu = r.frequency * exposure;
  const p = poissonAtLeast(mu, claims) * 100;
  box.hidden = false;
  box.innerHTML = `<b>Реальный полис из тестовой выборки.</b> За ${fmt(exposure, 2)} года произошло
    <b>${claims} ${plural(claims, "авария", "аварии", "аварий")}</b>, модель ожидала ${fmt(mu, 3)}
    (вероятность ${claims} и больше — ${p < 0.01 ? "меньше 0,01" : fmt(p, 2)} %).
    Модель оценивает средний риск похожих полисов, а не исход конкретного водителя: по признакам это обычный
    водитель с максимальной скидкой. Для таких полисов в целом прогноз точный (факт/прогноз ≈ 1,0), а единичные
    промахи неизбежны — авария случайна.`;
}

function render(data) {
  const r = data.result, m = data.model;
  $("#result").hidden = false;
  renderFact(r);

  const p0 = r.claims_probability["0"] * 100;
  $("#k-freq").innerHTML = `${fmt(r.frequency)} <small>в год</small>`;
  $("#k-freq-sub").textContent = `≈ одна авария за ${years(r.one_in_years)} · год без аварий: ${fmt(p0, 0)} %`;

  const s = r.risk;
  $("#k-score").textContent = s.score;
  $("#k-level").textContent = s.level;
  $("#k-level").className = `pill lvl-${s.level}`;
  $("#k-gauge").style.left = `calc(${s.score}% - 1px)`;
  $("#k-score-sub").textContent = `у ${s.score} % полисов портфеля прогноз ниже · ${mult(s.vs_portfolio)} к средней частоте ${fmt(s.portfolio_frequency, 3)}`;

  const pr = r.premium;
  $("#k-prem").innerHTML = `${money(pr.estimate)} <small>в год</small>`;
  $("#k-prem-sub").textContent = (pr.high > pr.low ? `разброс трёх сетей ${money(pr.low)} – ${money(pr.high)} · ` : "")
    + `частота × средний убыток ${money(pr.mean_claim)}`;

  // почему
  $("#summary").textContent = r.summary;
  const shown = r.factors.filter(f => f.effect !== "=");
  const flat = r.factors.filter(f => f.effect === "=");
  const maxLog = Math.max(Math.log(4), ...shown.map(f => Math.abs(Math.log(f.ratio))));
  $("#factors").innerHTML = shown.map(f => {
    const w = Math.min(50, Math.abs(Math.log(f.ratio)) / maxLog * 50), cls = f.ratio >= 1 ? "up" : "down";
    return `<div class="f"><div class="f-name">${f.name}: ${f.value}${f.note ? `<small>${f.note}</small>` : ""}</div>
      <div class="f-bar"><span class="${cls}" style="width:${w}%"></span></div>
      <div class="f-x ${cls}">${mult(f.ratio)}</div></div>`;
  }).join("") || `<p class="foot">Все признаки как у типичного полиса.</p>`;
  const t = META.typical_policy;
  $("#factors-foot").innerHTML = (flat.length ? `Почти не влияют: ${flat.map(f => f.name.toLowerCase()).join(", ")}. ` : "")
    + `Множитель — во сколько раз вырос бы прогноз из-за этого признака по сравнению с типичным полисом
       (${t.DrivAge} лет, BM ${t.BonusMalus}, бензин, ${t.VehBrand}, ${t.Region}: ${fmt(r.typical.frequency)}).`
    + (m.key === "glm" ? " У формулы множители перемножаются точно." : " У нейросети признаки взаимодействуют, произведение приблизительное.");

  // сравнение моделей
  const max = Math.max(...Object.values(r.compare));
  $("#compare").innerHTML = META.models.filter(x => x.key in r.compare).map(x =>
    `<div class="m ${x.key === m.key ? "cur" : ""}"><span>${x.short}</span>
      <div class="bar"><span style="width:${r.compare[x.key] / max * 100}%"></span></div>
      <span class="v">${fmt(r.compare[x.key])}</span></div>`).join("");
  const chain = $("#chain");
  chain.hidden = !r.cann;
  if (r.cann) chain.innerHTML = `Формула <b>${fmt(r.cann.formula)}</b> × поправка сети <b>${mult(r.cann.correction)}</b> = <b>${fmt(r.frequency)}</b>`;
  $("#notes").innerHTML = r.notes.map(n => `<li class="${/ненадёжен|расходятся/.test(n) ? "warn" : ""}">${n}</li>`).join("");
  const rel = r.reliability;
  $("#reliability").textContent = rel ? `Надёжность: ${rel.level} — в группе «${rel.segment}» ${fmt(rel.exposure, 0)} полис-лет в тестовой выборке.` : "";

  $("#meta").textContent = `${m.name} · ${m.about} · ${m.runtime}, ${fmt(m.inference_ms, 1)} мс · версия ${m.version}`;
}

// ---------------------------------------------------------------- вкладка «Формула vs CANN»
function side(data, title) {
  const r = data.result, m = data.model;
  const top = r.factors.filter(f => f.effect !== "=").slice(0, 4);
  return `<h2>${title}<small>D² на test ${fmt(m.test.d2 * 100, 1)} %</small></h2>
    <div class="big">${fmt(r.frequency)} <small>аварии в год · одна за ${years(r.one_in_years)}</small></div>
    <div class="line">риск-скор <b>${r.risk.score}</b> <span class="pill lvl-${r.risk.level}">${r.risk.level}</span>
      · премия <b>${money(r.premium.estimate)}</b> в год</div>
    <ul>${top.map(f => `<li><span>${f.name}: ${f.value}</span><b class="${f.ratio >= 1 ? "up" : "down"}">${mult(f.ratio)}</b></li>`).join("")
      || "<li><span>все признаки как у типичного полиса</span></li>"}</ul>`;
}

function bars(fact, glm, cann) {
  const max = Math.max(fact, glm, cann, 1e-9);
  const row = (cls, name, v) => `<div class="${cls}"><span>${name}</span><div class="bar"><span style="width:${v / max * 100}%"></span></div><span class="v">${fmt(v, 0)}</span></div>`;
  return `<div class="gbars">${row("r-fact", "факт", fact)}${row("r-glm", "формула", glm)}${row("r-cann", "CANN", cann)}</div>`;
}

function winner(fact, glm, cann) {
  const eg = Math.abs(glm - fact), ec = Math.abs(cann - fact);
  if (Math.abs(eg - ec) <= Math.max(2, 0.03 * fact)) return `<span class="win tie">обе близко</span>`;
  return ec < eg ? `<span class="win cann">ближе CANN</span>` : `<span class="win glm">ближе формула</span>`;
}

const pct = (v, fact) => {
  const d = (v / fact - 1) * 100;
  return Math.abs(d) < 5 ? "почти точно" : `${d > 0 ? "завысила" : "занизила"} на ${fmt(Math.abs(d), 0)} %`;
};

function renderCompare(glm, cann) {
  const g = glm.result, c = cann.result;
  $("#cmp").hidden = false;
  $("#cmp-glm").innerHTML = side(glm, "Тарифная формула (GLM)");
  $("#cmp-cann").innerHTML = side(cann, "CANN — итоговая модель");
  const k = c.frequency / g.frequency;
  $("#v-head").textContent = (k >= 1.15 ? `CANN выше формулы в ${fmt(k, 1)} раза`
    : k <= 0.87 ? `CANN ниже формулы в ${fmt(1 / k, 1)} раза` : "Модели почти согласны")
    + ` · формула ${fmt(c.cann.formula)} × поправка сети ${mult(c.cann.correction)}`;
  $("#v-why").textContent = EXAMPLE && EXAMPLE.why ? EXAMPLE.why
    : (c.notes[0] || "Свой полис: причины — в списках множителей выше.");
  const rel = c.reliability;
  if (rel && rel.expected_glm != null) {
    const low = rel.claims < 5;
    $("#v-fact").innerHTML = `<p><b>Проверка по факту.</b> В тестовой выборке в группе «${rel.segment}» —
      ${fmt(rel.exposure, 0)} полис-лет, было <b>${rel.claims}</b> ${plural(rel.claims, "авария", "аварии", "аварий")}.
      Формула ожидала ${fmt(rel.expected_glm, 0)} (${pct(rel.expected_glm, rel.claims || 1)}),
      CANN — ${fmt(rel.expected_cann, 0)} (${pct(rel.expected_cann, rel.claims || 1)}).
      ${low ? "Аварий слишком мало, чтобы судить, кто прав." : ""}</p>
      <div class="groups"><div class="g"><div>${rel.segment}</div>${bars(rel.claims, rel.expected_glm, rel.expected_cann)}
      ${low ? `<span class="win tie">мало данных</span>` : winner(rel.claims, rel.expected_glm, rel.expected_cann)}</div></div>`;
  } else {
    $("#v-fact").innerHTML = "";
  }
}

function renderEvidence() {
  const ev = META.evidence;
  if (!ev || !ev.test_metrics || !ev.test_metrics.glm) return;
  const t = ev.test_metrics, b = ev.bootstrap_vs_glm;
  $("#ev-stats").innerHTML = `
    <div class="ev-stat"><div class="n"><span>${fmt(t.glm.d2 * 100, 1)} %</span> → ${fmt(t.cann.d2 * 100, 1)} %</div>
      <div class="t">D²: какую долю разброса аварий объясняет модель (формула → CANN)</div></div>
    <div class="ev-stat"><div class="n"><span>${fmt(t.glm.gini, 3)}</span> → ${fmt(t.cann.gini, 3)}</div>
      <div class="t">Gini: насколько хорошо модель отделяет рискованных от безопасных</div></div>
    <div class="ev-stat"><div class="n">${b ? fmt(b.share_cann_better * 100, 0) + " %" : "—"}</div>
      <div class="t">bootstrap: в стольких из 1000 перевыборок test CANN точнее формулы</div></div>`;
  $("#ev-groups").innerHTML = (ev.groups || []).map(x => `<div class="g">
      <div>${x.name}<small>${x.policies.toLocaleString("ru-RU")} полисов · формула: ${pct(x.glm, x.claims)}, CANN: ${pct(x.cann, x.claims)}</small></div>
      ${bars(x.claims, x.glm, x.cann)}${winner(x.claims, x.glm, x.cann)}</div>`).join("");
}

init();
