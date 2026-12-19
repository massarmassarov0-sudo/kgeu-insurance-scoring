// Интерфейс скоринга: форма → POST /predict, файл → POST /predict/csv. Всё считает сервер (ONNX Runtime).
const $ = (s, el = document) => el.querySelector(s);
const fmt = (v, d = 3) => Number(v).toLocaleString("ru-RU", { minimumFractionDigits: d, maximumFractionDigits: d });
const money = v => Number(v).toLocaleString("ru-RU") + " €";
const NUM = ["DrivAge", "BonusMalus", "VehPower", "VehAge", "Density"];
const CAT = ["Area", "VehBrand", "VehGas", "Region"];
const LEVEL_COLOR = { "низкий": "#2e8b57", "средний": "#c9a227", "повышенный": "#d9822b", "высокий": "#c0392b" };
let META = null;
const yearsWord = n => n % 10 === 1 && n % 100 !== 11 ? `${n} год`
  : [2, 3, 4].includes(n % 10) && ![12, 13, 14].includes(n % 100) ? `${n} года` : `${n} лет`;

// ---------------------------------------------------------------- вкладки
document.querySelectorAll(".tab").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach(x => x.classList.toggle("active", x === b));
  document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + b.dataset.tab));
}));

// ---------------------------------------------------------------- справочники
async function init() {
  try {
    const r = await fetch("/api/meta");
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    META = await r.json();
  } catch (e) {
    $("#result").innerHTML = `<div class="errors">Сервис недоступен: ${e.message}</div>`;
    return;
  }
  for (const c of CAT) {
    const sel = $(`select[name=${c}]`);
    sel.innerHTML = META.categories[c].map(o => `<option value="${o.value}">${o.label}</option>`).join("");
  }
  for (const [k, r] of Object.entries(META.ranges)) {
    const inp = $(`input[name=${k}]`);
    inp.min = r.min; inp.max = r.max; inp.placeholder = `${r.min}–${r.max}`;
  }
  $("#examples").innerHTML = META.examples.map((e, i) => `<button type="button" data-i="${i}">${e.title}</button>`).join("");
  $("#examples").addEventListener("click", ev => {
    const i = ev.target.dataset.i; if (i === undefined) return;
    fill(META.examples[i].policy); $("#form").requestSubmit();
  });
  fill(META.examples[0].policy);
  renderAbout();
  $("#form").requestSubmit();   // сразу показать пример расчёта
  $("#footer").textContent = `Версия модели ${META.version} · ${META.model.architecture} · ONNX ${META.model.onnx_kb} КБ`;
}

function label(feature, value) {
  const opts = META.categories[feature];
  const o = opts && opts.find(x => x.value === value);
  return o ? o.label : value;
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

function showErrors(box, list) {
  box.hidden = !list.length;
  box.innerHTML = list.length ? `<b>Проверьте данные:</b><ul>${list.map(e => `<li>${e}</li>`).join("")}</ul>` : "";
}

// ---------------------------------------------------------------- один полис
$("#form").addEventListener("submit", async ev => {
  ev.preventDefault();
  if (!META) return;
  const { policy, errors } = readForm();
  showErrors($("#errors"), errors);
  if (errors.length) return;
  const btn = $("#submit"); btn.disabled = true; btn.textContent = "Считаю…";
  try {
    const r = await fetch("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(policy) });
    const data = await r.json();
    if (!r.ok) { showErrors($("#errors"), data.errors || [data.detail || "ошибка сервера"]); return; }
    renderResult(policy, data);
  } catch (e) {
    showErrors($("#errors"), ["сервис не отвечает: " + e.message]);
  } finally { btn.disabled = false; btn.textContent = "Рассчитать"; }
});

function renderResult(p, data) {
  const r = data.result, m = data.model, prob = r.claims_probability;
  const years = 1 / r.frequency;
  const corr = r.nn_correction;
  const corrCls = corr >= 1.05 ? "up" : corr <= 0.95 ? "down" : "";
  const factors = r.formula.factors.filter(f => Math.abs(f.multiplier - 1) > 0.005)
    .sort((a, b) => Math.abs(Math.log(b.multiplier)) - Math.abs(Math.log(a.multiplier)));
  const maxP = Math.max(prob["0"], prob["1"], prob["2+"]);
  const el = $("#result");
  el.classList.remove("empty");
  el.innerHTML = `
    <h2>Результат</h2>
    <div class="kpis">
      <div class="kpi"><div class="label">Ожидаемая частота</div>
        <div class="value">${fmt(r.frequency)}</div>
        <div class="note">страховых случаев в год · в среднем один за ${yearsWord(Math.max(1, Math.round(years)))}</div></div>
      <div class="kpi"><div class="label">Риск-скор</div>
        <div class="value">${r.risk_score} <span class="pill" style="background:${LEVEL_COLOR[r.risk_level]}">${r.risk_level}</span></div>
        <div class="gauge"><i style="left:calc(${r.risk_score}% - 1px)"></i></div>
        <div class="note">рискованнее ${r.risk_score} % полисов портфеля</div></div>
      <div class="kpi"><div class="label">Чистая премия в год</div>
        <div class="value">${money(r.premium.estimate)}</div>
        <div class="note">диапазон ${money(r.premium.low)} – ${money(r.premium.high)} · средний убыток ${money(r.premium.mean_claim)}</div></div>
    </div>

    <h3>Как получен прогноз</h3>
    <div class="chain">
      <div class="step">Тарифная формула<b>${fmt(r.frequency_formula)}</b></div><span class="op">×</span>
      <div class="step nn">Поправка нейросети<b class="${corrCls}">×${fmt(corr, 2)}</b></div><span class="op">=</span>
      <div class="step total">Итог CANN<b>${fmt(r.frequency)}</b></div>
    </div>
    <ul class="explain">${r.explanation.map(t => `<li>${t}</li>`).join("")}</ul>

    <h3>Множители тарифной формулы</h3>
    <table><thead><tr><th>Признак</th><th>Значение</th><th class="num">Множитель</th></tr></thead><tbody>
      <tr><td>База (эталон: 60 лет, BM 100, мощность 6, авто 5 лет, бензин, B1, R24, 1000 чел./км²)</td><td></td>
          <td class="num">${fmt(r.formula.base)}</td></tr>
      ${factors.map(f => `<tr><td>${f.name}</td><td>${label(f.feature, p[f.feature])}</td>
          <td class="num ${f.multiplier > 1 ? "up" : "down"}">×${fmt(f.multiplier, 2)}</td></tr>`).join("")}
      <tr><th>Тарифная формула</th><th></th><th class="num">${fmt(r.frequency_formula)}</th></tr>
    </tbody></table>

    <h3>Сколько аварий за год</h3>
    <table><tbody>${[["0", "ни одной"], ["1", "одна"], ["2+", "две и больше"]].map(([k, t]) =>
      `<tr><td style="width:140px">${t}</td><td><span class="bar" style="width:${(prob[k] / maxP) * 260}px"></span></td>
       <td class="num">${fmt(prob[k] * 100, 1)} %</td></tr>`).join("")}</tbody></table>

    <h3>Три сети ансамбля</h3>
    <p>${r.members_frequency.map(v => fmt(v)).join(" · ")} — итог равен их среднему; разброс задаёт диапазон премии.</p>

    <div class="meta">Модель ${m.name}, версия ${m.version} · ${m.runtime} · время инференса ${fmt(m.inference_ms, 2)} мс ·
      запрос ${data.id}<br>Прогноз — средний риск группы похожих полисов, а не предсказание аварии конкретного водителя.</div>`;
}

// ---------------------------------------------------------------- файл
$("#csv-form").addEventListener("submit", async ev => {
  ev.preventDefault();
  const file = $("#csv-file").files[0];
  if (!file) { showErrors($("#csv-errors"), ["выберите CSV-файл"]); return; }
  const fd = new FormData(); fd.append("file", file);
  showErrors($("#csv-errors"), []); $("#csv-result").textContent = "Считаю…";
  try {
    const r = await fetch("/predict/csv", { method: "POST", body: fd });
    const data = await r.json();
    if (!r.ok) { $("#csv-result").textContent = ""; showErrors($("#csv-errors"), data.errors || [data.detail]); return; }
    const avg = data.results.reduce((s, x) => s + x.premium.estimate, 0) / data.n;
    $("#csv-result").innerHTML = `<p><b>${data.n}</b> полисов за ${fmt(data.model.inference_ms, 1)} мс ·
      средняя премия ${money(Math.round(avg))}</p>
      <div class="scroll"><table><thead><tr><th>#</th><th>Возраст</th><th>BM</th><th>Регион</th>
        <th class="num">Формула</th><th class="num">Поправка</th><th class="num">Частота</th><th class="num">Риск-скор</th>
        <th class="num">Премия</th></tr></thead><tbody>
      ${data.results.map((x, i) => `<tr><td>${i + 1}</td><td>${x.DrivAge}</td><td>${x.BonusMalus}</td><td>${x.Region}</td>
        <td class="num">${fmt(x.frequency_formula)}</td><td class="num">×${fmt(x.nn_correction, 2)}</td>
        <td class="num">${fmt(x.frequency)}</td><td class="num">${x.risk_score}</td>
        <td class="num">${money(x.premium.estimate)}</td></tr>`).join("")}
      </tbody></table></div>`;
  } catch (e) { $("#csv-result").textContent = ""; showErrors($("#csv-errors"), ["сервис не отвечает: " + e.message]); }
});

// ---------------------------------------------------------------- о модели
function renderAbout() {
  const t = META.model.test;
  $("#about").innerHTML = `<h2>О модели</h2>
    <p><b>Архитектура:</b> ${META.model.architecture}. Параметров: ${META.model.n_parameters.toLocaleString("ru-RU")},
      файл ONNX ${META.model.onnx_kb} КБ.</p>
    <p>Прогноз = тарифная формула (обобщённая линейная модель Пуассона, как у актуариев) × поправка нейросети.
      Поправка стартует с нуля и учится только там, где формула ошибается, — поэтому прогноз всегда можно
      разложить на понятные множители.</p>
    <h3>Качество на тестовой выборке (101 384 полиса)</h3>
    <table><tbody>
      <tr><td>Пуассоновская девиация (меньше — лучше)</td><td class="num">${fmt(t.poisson_deviance, 5)}</td></tr>
      <tr><td>D² — доля объяснённой девиации</td><td class="num">${fmt(t.d2 * 100, 2)} %</td></tr>
      <tr><td>Gini — качество ранжирования</td><td class="num">${fmt(t.gini, 3)}</td></tr>
      <tr><td>A/E — факт / прогноз</td><td class="num">${fmt(t.ae_ratio, 3)}</td></tr>
    </tbody></table>
    <h3>Ограничения</h3>
    <ul class="explain">${META.model.limitations.map(x => `<li>${x}</li>`).join("")}</ul>
    <p class="meta">Данные: freMTPL2 (французский портфель ОСАГО, CC0). Документация API: <a href="/docs">/docs</a>,
      состояние сервиса: <a href="/health">/health</a>.</p>`;
}

init();
