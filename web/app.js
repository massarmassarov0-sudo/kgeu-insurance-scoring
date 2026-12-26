// Интерфейс сотрудника: параметры полиса → POST /predict?model=… Все расчёты выполняет сервер.
const $ = s => document.querySelector(s);
const fmt = (v, d = 2) => Number(v).toLocaleString("ru-RU", { minimumFractionDigits: d, maximumFractionDigits: d });
const money = v => fmt(Math.round(v), 0) + " €";
const times = r => fmt(r, r >= 1.95 ? 1 : 2);
const cap = t => t.charAt(0).toUpperCase() + t.slice(1);
const low = t => t.charAt(0).toLowerCase() + t.slice(1);
const plural = (n, one, few, many) => n % 10 === 1 && n % 100 !== 11 ? one
  : [2, 3, 4].includes(n % 10) && ![12, 13, 14].includes(n % 100) ? few : many;
const crashes = n => `${n} ${plural(n, "авария", "аварии", "аварий")}`;
const NUM = ["DrivAge", "BonusMalus", "VehPower", "VehAge", "Density"];
const CAT = ["Area", "VehBrand", "VehGas", "Region"];
const LEVELS = ["низкий", "средний", "повышенный", "высокий"];
const TEXT = {
  single: ["Оценка полиса", "Введите данные: модель рассчитает, как часто ждать аварий и сколько компания выплатит."],
  compare: ["Сравнение моделей", "Один и тот же полис оценивают четыре модели: GLM, MLP, CatBoost и CANN."],
};
let META = null, MODE = "single", EXAMPLE = null, RUN = 0;

// ---------------------------------------------------------------- запуск
async function init() {
  try {
    const r = await fetch("/api/meta");
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    META = await r.json();
  } catch (e) { showErrors([`сервис недоступен (${e.message})`]); return; }

  for (const c of CAT) {
    field(c).innerHTML = META.categories[c].map(o => `<option value="${o.value}">${o.label}</option>`).join("");
  }
  for (const [k, r] of Object.entries(META.ranges)) Object.assign(field(k), { min: r.min, max: r.max, placeholder: `${r.min}–${r.max}` });

  $("#examples").innerHTML = META.examples.map((e, i) =>
    `<button type="button" class="chip" data-i="${i}" title="${e.hint}">${e.title}</button>`).join("");
  $("#examples").addEventListener("click", ev => {
    const b = ev.target.closest(".chip");
    if (b) { useExample(Number(b.dataset.i)); calculate(); }
  });
  $("#form").addEventListener("input", () => { EXAMPLE = null; markExample(); bmHint(); });
  $("#form").addEventListener("submit", ev => { ev.preventDefault(); calculate(); });
  document.querySelectorAll(".tab").forEach(t => t.addEventListener("click", () => { setMode(t.dataset.mode); calculate(); }));

  const q = new URLSearchParams(location.search);          // ?tab=compare&case=4
  setMode(q.get("tab") === "compare" ? "compare" : "single");
  useExample(Math.min(Math.max(Number(q.get("case")) || 1, 1), META.examples.length) - 1);
  calculate();
}

const field = name => document.querySelector(`#form [name=${name}]`);

function setMode(mode) {
  MODE = mode;
  document.querySelectorAll(".tab").forEach(t => {
    t.classList.toggle("active", t.dataset.mode === mode);
    t.setAttribute("aria-pressed", t.dataset.mode === mode);
  });
  [$("#title").textContent, $("#subtitle").textContent] = TEXT[mode];
  $("#submit").textContent = mode === "single" ? "Рассчитать риск" : "Сравнить модели";
  hideResults();
}

function hideResults() { $("#single").hidden = true; $("#compare").hidden = true; }

function useExample(i) {
  EXAMPLE = META.examples[i];
  for (const [k, v] of Object.entries(EXAMPLE.policy)) field(k).value = v;
  markExample(); bmHint();
}

function markExample() {
  document.querySelectorAll(".chip").forEach(c => c.classList.toggle("active", META.examples[c.dataset.i] === EXAMPLE));
}

function bmHint() {
  const v = Number(field("BonusMalus").value);
  $("#bm-hint").textContent = !v ? "" : v === 100 ? "новичок" : v > 100 ? "были аварии" : v === 50 ? "лучший" : "скидка";
}

// ---------------------------------------------------------------- проверка ввода (сервер проверяет ещё раз)
function readForm() {
  const policy = {}, errors = [];
  document.querySelectorAll("#form .bad").forEach(x => x.classList.remove("bad"));
  for (const k of NUM) {
    const el = field(k), raw = el.value.trim(), r = META.ranges[k], v = Number(raw.replace(",", "."));
    const err = raw === "" || !Number.isFinite(v) ? "введите число" : v < r.min || v > r.max ? `допустимо от ${r.min} до ${r.max}` : "";
    if (err) { errors.push(`${r.name}: ${err}`); el.classList.add("bad"); }
    policy[k] = v;
  }
  for (const k of CAT) policy[k] = field(k).value;
  return { policy, errors };
}

function showErrors(list) {
  $("#errors").hidden = !list.length;
  $("#errors").textContent = list.map(cap).join(". ");
}

async function calculate() {
  if (!META) return;
  const { policy, errors } = readForm();
  showErrors(errors);
  if (errors.length) { hideResults(); return; }
  const run = ++RUN, mode = MODE;                          // ответ на устаревший запрос не показываем
  const call = async model => {
    const r = await fetch(`/predict?model=${model}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(policy) });
    const data = await r.json();
    if (!r.ok) throw Object.assign(new Error(), { errors: data.errors || [data.detail || "ошибка сервера"] });
    return data.result;
  };
  $("#submit").disabled = true;
  try {
    const keys = mode === "single" ? ["cann"] : META.models.map(m => m.key);
    const res = await Promise.all(keys.map(call));
    if (run !== RUN) return;
    if (mode === "single") renderSingle(res[0]);
    else renderCompare(Object.fromEntries(keys.map((k, i) => [k, res[i]])));
  } catch (e) {
    if (run === RUN) { hideResults(); showErrors(e.errors || [`сервис не отвечает (${e.message})`]); }
  } finally { if (run === RUN) $("#submit").disabled = false; }
}

// ---------------------------------------------------------------- шкалы
// Шкала риска: четыре равные зоны, границы — ×0,9, ×1,5 и ×3 к средней частоте (как risk_band на сервере)
function riskPosition(rel) {
  const edges = [0, 0.9, 1.5, 3, 9];
  const i = Math.min(edges.findIndex((e, k) => k && rel < e) - 1 + (rel >= 9 ? 5 : 0), 3);
  return Math.min(Math.max((i + (rel - edges[i]) / (edges[i + 1] - edges[i])) * 25, 2), 98);
}

const riskTrack = r => `<div class="track zones">${LEVELS.map(l => `<i class="${l === r.risk.level ? "on" : ""}"></i>`).join("")}
  <span class="dot" style="left:${riskPosition(r.risk.vs_portfolio)}%"></span></div>`;

const freqMax = list => { const m = Math.max(...list); return m <= 0.48 ? 0.5 : m <= 0.96 ? 1 : Math.ceil(m * 1.1); };

const freqTrack = (r, max) => `<div class="track"><span class="fill" style="width:${r.frequency / max * 100}%"></span>
  <span class="avg" style="left:${r.risk.portfolio_frequency / max * 100}%" title="средняя частота"></span></div>`;

function versusAverage(k) {
  return k >= 1.1 ? `в ${fmt(k, 1)} раза выше среднего` : k < 0.9 ? `в ${fmt(1 / k, 1)} раза ниже среднего` : "около среднего";
}

function everyYears(f) {
  const y = 1 / f;
  if (y < 1) return "чаще одной аварии в год";
  if (y < 5) return `примерно одна за ${fmt(y, 1)} года`;
  const n = Math.round(y);
  return `примерно одна за ${n} ${plural(n, "год", "года", "лет")}`;
}

// ---------------------------------------------------------------- вкладка «Оценка полиса»
function renderSingle(r) {
  $("#single").hidden = false;
  const max = freqMax([r.frequency]), avg = r.risk.portfolio_frequency;
  $("#meters").className = `panel meters lvl-${r.risk.level}`;
  $("#meters").innerHTML = `
    <div>
      <div class="m-head"><div><div class="m-name">Аварий в год</div><div class="m-value">${fmt(r.frequency)}</div></div>
        <div class="m-side">${everyYears(r.frequency)}</div></div>
      ${freqTrack(r, max)}
      <div class="scale"><span>0</span><span style="left:${Math.max(avg / max * 100, 9)}%">среднее ${fmt(avg)}</span><span class="end">${fmt(max, 1)}</span></div>
    </div>
    <div>
      <div class="m-head"><div><div class="m-name">Уровень риска</div><div class="m-value level">${cap(r.risk.level)}</div></div>
        <div class="m-side"><b>${versusAverage(r.risk.vs_portfolio)}</b><br>выше, чем у ${r.risk.score} % полисов</div></div>
      ${riskTrack(r)}
      <div class="scale four">${LEVELS.map(l => `<span class="${l === r.risk.level ? "on" : ""}">${l}</span>`).join("")}</div>
    </div>`;

  $("#price").innerHTML = `<div class="m-name">Ожидаемые выплаты по полису</div>
    <div class="sum">${money(r.premium.estimate)} <small>в год</small></div>
    <div class="month">≈ ${money(r.premium.estimate / 12)} в месяц</div>
    <p>Столько компания в среднем заплатит за аварии этого водителя. Цена полиса для клиента будет выше: в неё входят ещё расходы и прибыль компании.</p>`;

  const notes = [], fact = EXAMPLE && EXAMPLE.fact;
  if (fact) notes.push(`<b>Это реальный полис из тестовой выборки.</b> За ${fmt(fact.exposure)} года у водителя было ${crashes(fact.claims)},
    а модель ждала ${fmt(r.frequency * fact.exposure)}. Модель оценивает средний риск похожих водителей и не может предсказать такую серию у одного человека.`);
  if (r.reliability && r.reliability.level === "низкая") {
    notes.push(`<b>Похожих полисов в данных мало</b> (${r.reliability.segment}). Такой полис лучше проверить вручную.`);
  }
  $("#notes").innerHTML = notes.map(n => `<div class="note">${n}</div>`).join("");
  renderChain(r);
  renderFactors(r);
}

// «9 лет без аварий» рядом с «риск выше» непонятно без точки отсчёта: сравниваем с лучшим бонус-малусом 50
const noteFor = (f, up) => up && f.feature === "BonusMalus" && /без аварий$/.test(f.note || "")
  ? `${f.note}, до лучшего значения 50 нужно 13` : f.note;

function renderChain(r) {
  const c = r.cann.correction, d = r.cann.driver;
  const note = d && noteFor(d, c > 1);
  const reason = d ? ` Главная причина — ${low(d.name)}: ${d.value}${note ? ` (${note})` : ""}.` : "";
  const say = c >= 1.1 ? `Нейросеть считает, что формула занижает риск, и подняла его в ${times(c)} раза.${reason}`
    : c <= 1 / 1.1 ? `Нейросеть считает, что формула завышает риск, и снизила его в ${times(1 / c)} раза.${reason}`
    : "Нейросеть почти согласна с формулой: для такого полиса она работает хорошо.";
  $("#chain").innerHTML = `<div class="chain">
      <div class="step"><span>Тарифная формула</span><b>${fmt(r.cann.formula, 3)}</b></div><div class="op">×</div>
      <div class="step net"><span>Поправка нейросети</span><b>${times(c)}</b></div><div class="op">=</div>
      <div class="step"><span>Аварий в год</span><b>${fmt(r.frequency, 3)}</b></div>
    </div><p class="say">${say}</p>`;
}

const strong = (r, n) => r.factors.filter(f => f.ratio >= 1.1 || f.ratio <= 1 / 1.1).slice(0, n);
const effect = f => f.ratio > 1 ? `выше в ${times(f.ratio)} раза` : `ниже в ${times(1 / f.ratio)} раза`;

function renderFactors(r) {
  const top = strong(r, 4), max = Math.max(Math.log(3), ...top.map(f => Math.abs(Math.log(f.ratio))));
  const t = META.typical_policy;
  $("#factors").innerHTML = `<div class="f-head"><h3>Что повлияло, по оценке нейросети</h3>
      <span>меняем по одному признаку на типичный: ${t.DrivAge} лет, бонус-малус ${t.BonusMalus}</span></div>` +
    (top.map(f => `<div class="factor ${f.ratio > 1 ? "up" : "down"}">
      <div class="n">${f.name}: ${f.value}${f.note ? `<small>${cap(noteFor(f, f.ratio > 1))}</small>` : ""}</div>
      <div class="bar"><i style="width:${Math.abs(Math.log(f.ratio)) / max * 100}%"></i></div>
      <div class="t">риск ${effect(f)}</div></div>`).join("")
      || `<div class="factor"><div class="n">Полис почти не отличается от типичного</div></div>`);
}

// ---------------------------------------------------------------- вкладка «Сравнение моделей»
// Причины показываем только там, где их раскрывает сама модель: у формулы — коэффициенты признаков,
// у CANN — разложение «формула × поправка». MLP и CatBoost выдают одно число.
function explanation(key, r) {
  const row = (name, v) => `<li><span>${name}</span><b>${v}</b></li>`;
  if (key === "glm") {
    return `<h3>Коэффициенты к типичному полису</h3><ul>${strong(r, 3).map(f => row(`${f.name}: ${f.value}`, `×${times(f.ratio)}`)).join("")
      || row("Все признаки близки к типичным", "×1")}</ul>`;
  }
  if (key === "cann") {
    return `<h3>Из чего сложился ответ</h3><ul>${row("Тарифная формула", fmt(r.cann.formula, 3))}
      ${row("Поправка нейросети", `×${times(r.cann.correction)}`)}</ul>`;
  }
  return `<h3>Объяснение</h3><p class="none">Нет: модель выдаёт только итоговое число.</p>`;
}

function plan(m, r, max) {
  const ours = m.key === "cann";
  const specs = [...m.specs, ["D² на тесте", `${fmt(m.test.d2 * 100, 1)} %`], ["Gini на тесте", fmt(m.test.gini, 3)]];
  return `<article class="plan lvl-${r.risk.level} ${ours ? "ours" : ""}">
    <h2>${m.name}${ours ? `<span class="ours-tag">Итоговая</span>` : ""}<small>${m.kind}</small></h2>
    <p class="about">${m.about}</p>
    <div><div class="num">${fmt(r.frequency)}<small>аварий в год</small></div>${freqTrack(r, max)}</div>
    <div class="risk"><div><span>Риск</span><b>${r.risk.level}</b></div>${riskTrack(r)}
      <div class="pay"><span>Выплаты в год</span><span>${money(r.premium.estimate)}</span></div></div>
    <div class="explain">${explanation(m.key, r)}</div>
    <dl class="specs">${specs.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("")}</dl>
  </article>`;
}

function renderCompare(res) {
  $("#compare").hidden = false;
  const max = freqMax(Object.values(res).map(r => r.frequency));
  $("#plans").innerHTML = META.models.map(m => plan(m, res[m.key], max)).join("");

  const k = res.cann.frequency / res.glm.frequency, d = res.cann.cann.driver;
  const head = k >= 1.15 ? `CANN оценила риск в ${times(k)} раза выше формулы`
    : k <= 0.87 ? `CANN оценила риск в ${times(1 / k)} раза ниже формулы` : "CANN и формула почти согласны";
  const why = EXAMPLE ? EXAMPLE.why : d && (k >= 1.15 || k <= 0.87) ? `Больше всего на поправку повлиял признак «${low(d.name)}»: ${d.value}${d.note ? ` (${noteFor(d, k > 1)})` : ""}.`
    : "Для этого полиса формула работает хорошо, поправка нейросети небольшая.";
  const rel = res.cann.reliability;
  const fact = rel && rel.claims >= 5 && rel.expected_glm != null
    ? `<div class="fact"><b>Проверка по факту.</b> Сколько аварий было у похожих водителей из тестовой выборки (${rel.segment}) и сколько ждали модели:
        <dl><div class="real"><dt>Было на самом деле</dt><dd>${rel.claims}</dd></div>
        <div><dt>Ждала формула</dt><dd>${fmt(rel.expected_glm, 0)}</dd></div>
        <div><dt>Ждал CatBoost</dt><dd>${fmt(rel.expected_catboost, 0)}</dd></div>
        <div><dt>Ждала CANN</dt><dd>${fmt(rel.expected_cann, 0)}</dd></div></dl></div>`
    : `<div class="fact">Похожих водителей в тестовой выборке слишком мало, проверить по факту нельзя.</div>`;
  $("#verdict").innerHTML = `<h2>${head}</h2><p>${why}</p>${fact}`;
}

init();
