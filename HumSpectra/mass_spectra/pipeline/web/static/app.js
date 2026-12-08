"use strict";

/* ------------------------------------------------------------------ *
 *  HumSpectra web: a small client for the local pipeline service.
 *  Pages are real URLs; the same shell is served for each of them.
 * ------------------------------------------------------------------ */

const $ = (id) => document.getElementById(id);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

const STATUS_LABELS = {
  queued: "в очереди",
  running: "идёт",
  done: "готово",
  error: "ошибка",
  cancelled: "отменено",
};

const QUALITY_LABELS = {
  good: "хорошее",
  "reduced mass accuracy": "пониженная точность",
  poor: "плохое",
  blank: "бланк",
};

const CLASSIC_RECIPES = [
  "classic_2026", "recommended_2026", "classic_nomcal_2026",
  "classic_tmds_2026", "classic_tmds_auto_2026",
];
const DRAFT_KEY = "humspectra.web.pipeline.v1";
const THEME_KEY = "humspectra.theme";

const state = {
  route: null,
  jobId: null,
  scanned: [],
  selected: new Set(),
  scanRoot: "",
  blank: "",
  recipe: "classic_2026",
  pipelineActive: false,
  pipelineMeta: null,
  pipelineDraft: null,
  pipelineApplied: null,
  kind: null,
  stepIndex: 0,
  schemeToken: 0,
  jobs: [],
  jobsStamp: "",
  jobsBusy: false,
  jobsFailed: false,
  currentJob: null,
  resultsFor: null,
  runLoading: false,
  config: null,
  settings: null,
  fieldSeq: 0,
};

/* ------------------------------------------------------------------ *
 *  Utilities
 * ------------------------------------------------------------------ */

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

function plural(n, forms) {
  const k = Math.abs(n) % 100;
  const d = k % 10;
  if (k > 10 && k < 20) return forms[2];
  if (d === 1) return forms[0];
  if (d >= 2 && d <= 4) return forms[1];
  return forms[2];
}

function sampleStem(path) {
  const base = String(path ?? "").split(/[\\/]/).pop() || "";
  return base.replace(/\.[^.]+$/, "");
}

function cloneJson(value) {
  return JSON.parse(JSON.stringify(value));
}

function pad2(n) {
  return String(n).padStart(2, "0");
}

function formatDate(iso) {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return new Intl.DateTimeFormat("ru-RU", { dateStyle: "short", timeStyle: "short" }).format(date);
}

function formatDuration(start, end) {
  if (!start || !end) return "—";
  const seconds = Math.max(0, Math.round((new Date(end) - new Date(start)) / 1000));
  if (!Number.isFinite(seconds)) return "—";
  if (seconds < 60) return `${seconds} с`;
  const minutes = Math.floor(seconds / 60);
  return `${minutes} мин ${seconds % 60} с`;
}

function formatBytes(size) {
  const n = Number(size);
  if (!Number.isFinite(n) || n <= 0) return "—";
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(1).replace(".", ",")} ГБ`;
  if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(1).replace(".", ",")} МБ`;
  if (n >= 1024) return `${Math.round(n / 1024)} КБ`;
  return `${n} Б`;
}

function formatNumber(n) {
  if (!Number.isFinite(n)) return String(n);
  if (Number.isInteger(n)) return n.toLocaleString("ru-RU");
  if (n !== 0 && Math.abs(n) < 1e-4) return n.toExponential(2).replace(".", ",");
  return n.toLocaleString("ru-RU", { maximumSignificantDigits: 6 });
}

function statusLabel(status) {
  return STATUS_LABELS[status] || status || "—";
}

function qualityLabel(value) {
  return QUALITY_LABELS[value] || value || "—";
}

function statusPill(status) {
  const cls = ["queued", "running", "done", "error", "cancelled"].includes(status) ? status : "queued";
  return `<span class="status-pill ${cls}" title="статус API: ${esc(status)}">${esc(statusLabel(status))}</span>`;
}

function showError(message) {
  $("error-text").textContent = message || "";
  $("error").classList.toggle("hidden", !message);
}

function setStatus(id, text, kind) {
  const el = $(id);
  if (!el) return;
  el.textContent = text || "";
  el.className = "status" + (kind ? ` ${kind}` : "");
}

function setNotice(el, text, kind) {
  if (!el) return;
  el.textContent = text || "";
  el.className = "notice" + (kind ? ` ${kind}` : "");
  el.classList.toggle("hidden", !text);
}

async function api(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const text = await response.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch (_) {
    data = text;
  }
  if (!response.ok) {
    const detail = data && typeof data === "object" ? data.detail : null;
    const message = typeof detail === "string" ? detail
      : detail ? JSON.stringify(detail) : (text || `${response.status} ${response.statusText}`);
    throw new Error(message);
  }
  return data;
}

function setBusy(button, busy) {
  if (button) button.disabled = busy;
}

/* ------------------------------------------------------------------ *
 *  Theme
 * ------------------------------------------------------------------ */

function currentTheme() {
  const attribute = document.documentElement.dataset.theme;
  if (attribute === "dark" || attribute === "light") return attribute;
  return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
    ? "dark" : "light";
}

function applyTheme(theme, persist = false) {
  const next = theme === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = next;
  const button = $("theme-toggle");
  if (button) {
    const dark = next === "dark";
    button.setAttribute("aria-pressed", dark ? "true" : "false");
    button.setAttribute("aria-label", "Тёмная тема");
    button.title = dark ? "Включить светлую тему" : "Включить тёмную тему";
  }
  if (persist) {
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch (_) {
      /* приватный режим — выбор проживёт до перезагрузки */
    }
  }
}

function wireTheme() {
  applyTheme(currentTheme());
  const button = $("theme-toggle");
  if (button) {
    button.addEventListener("click", () => {
      applyTheme(currentTheme() === "dark" ? "light" : "dark", true);
    });
  }
  const media = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  if (!media) return;
  const followSystem = (event) => {
    let stored = null;
    try {
      stored = localStorage.getItem(THEME_KEY);
    } catch (_) {
      /* нет доступа — считаем, что выбора нет */
    }
    if (stored === "light" || stored === "dark") return;
    applyTheme(event.matches ? "dark" : "light");
  };
  if (media.addEventListener) media.addEventListener("change", followSystem);
  else if (media.addListener) media.addListener(followSystem);
}

/* ------------------------------------------------------------------ *
 *  Routing
 * ------------------------------------------------------------------ */

const PAGE_TITLES = {
  data: "Данные",
  process: "Обработка",
  pipeline: "Конструктор pipeline",
  runs: "Запуски",
  run: "Запуск",
  settings: "Настройки",
};

function parseRoute() {
  const path = location.pathname.replace(/\/+$/, "") || "/";
  if (path === "/") return { name: "data" };
  if (path === "/process") return { name: "process" };
  if (path === "/pipeline") {
    const step = Number(new URLSearchParams(location.search).get("step"));
    return { name: "pipeline", step: Number.isFinite(step) && step > 0 ? step - 1 : 0 };
  }
  if (path === "/runs") return { name: "runs" };
  const run = /^\/runs\/([^/]+)$/.exec(path);
  if (run) return { name: "run", jobId: decodeURIComponent(run[1]) };
  if (path === "/settings") return { name: "settings" };
  return { name: "data", unknown: true };
}

function navigate(path, { replace = false, focus = true } = {}) {
  if (path === `${location.pathname}${location.search}`) return;
  history[replace ? "replaceState" : "pushState"](null, "", path);
  renderRoute({ focus });
}

function renderRoute({ focus = false } = {}) {
  const previous = state.route;
  const route = parseRoute();
  state.route = route.name;
  state.jobId = route.name === "run" ? route.jobId : state.jobId;
  if (route.name !== "pipeline") disarmReset();

  $$("[data-page]").forEach((page) => {
    page.hidden = page.dataset.page !== route.name;
  });
  $$(".tabs a[data-nav]").forEach((link) => {
    const active = link.dataset.nav === route.name
      || (route.name === "run" && link.dataset.nav === "runs");
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  document.title = `HumSpectra · ${PAGE_TITLES[route.name] || "FT-ICR MS"}`;

  if (route.unknown) history.replaceState(null, "", "/");
  window.scrollTo(0, 0);

  if (route.name === "run" && route.jobId) {
    loadRun(route.jobId);
  } else if (route.name === "process") {
    syncRecipeUi();
    enterProcess();
  } else if (route.name === "pipeline") {
    enterPipeline(previous, route.step);
  } else if (route.name === "runs") {
    refreshJobs(true);
  } else if (route.name === "settings") {
    enterSettings();
  } else {
    refreshSelectionUi();
  }

  if (focus) {
    const heading = document.querySelector(`[data-page="${route.name}"] h1`);
    if (heading) {
      heading.setAttribute("tabindex", "-1");
      heading.focus({ preventScroll: true });
    }
  }
}

function wireRouting() {
  document.addEventListener("click", (event) => {
    if (event.defaultPrevented || event.button !== 0
        || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const link = event.target.closest("a[data-route]");
    if (!link) return;
    const href = link.getAttribute("href");
    if (!href || href.startsWith("#") || link.target) return;
    event.preventDefault();
    navigate(href);
  });
  window.addEventListener("popstate", () => renderRoute({ focus: true }));
}

/* ------------------------------------------------------------------ *
 *  Config, settings, roots
 * ------------------------------------------------------------------ */

async function loadConfig() {
  try {
    const config = await api("/api/config");
    state.config = config;
    const roots = $("roots");
    if (roots) {
      roots.innerHTML = "";
      (config.roots || []).forEach((root) => {
        const li = document.createElement("li");
        li.textContent = root;
        roots.appendChild(li);
      });
      if (!(config.roots || []).length) {
        const li = document.createElement("li");
        li.textContent = "Нет доступных папок — запустите web с --root";
        roots.appendChild(li);
      }
    }
    if ($("settings-workdir")) $("settings-workdir").textContent = config.work_dir || "—";
    if ($("path") && !$("path").value.trim() && (config.roots || []).length) {
      $("path").value = config.roots[0];
    }
    return config;
  } catch (error) {
    showError(`Не удалось прочитать настройки сервера: ${error.message}`);
    return null;
  }
}

function renderSettings(settings) {
  const msconvert = settings.msconvert || {};
  const status = $("msconvert-status");
  if (!status) return;
  status.className = "status";
  if (msconvert.found) {
    status.textContent = `найден: ${msconvert.path}`
      + (msconvert.version ? ` · ProteoWizard ${msconvert.version}` : "");
    status.classList.add("ok");
    status.title = msconvert.source ? `источник: ${msconvert.source}` : "";
  } else if (settings.server_default) {
    status.textContent = `автопоиск не нашёл; сервер запущен с ${settings.server_default}`;
    status.title = "";
  } else {
    status.textContent = "не найден — укажите путь к msconvert.exe";
    status.classList.add("bad");
    status.title = "";
  }
  $("msconvert-path").value = msconvert.saved || "";
  $("msconvert-hint").textContent = "Пусто — автопоиск в PATH и стандартных каталогах ProteoWizard. "
    + `Настройки: ${settings.settings_path || "—"}`;
}

async function loadSettings() {
  try {
    const settings = await api("/api/settings");
    state.settings = settings;
    renderSettings(settings);
    return settings;
  } catch (error) {
    showError(`Не удалось прочитать настройки msconvert: ${error.message}`);
    return null;
  }
}

async function saveMsconvert(value) {
  setStatus("settings-status", "сохраняю…");
  setBusy($("msconvert-save"), true);
  try {
    showError("");
    const settings = await api("/api/settings", {
      method: "PUT",
      body: JSON.stringify({ msconvert: value }),
    });
    state.settings = settings;
    renderSettings(settings);
    setStatus("settings-status", "сохранено", "ok");
  } catch (error) {
    setStatus("settings-status", `не сохранено: ${error.message}`, "bad");
  } finally {
    setBusy($("msconvert-save"), false);
  }
}

function enterSettings() {
  if (!state.config) loadConfig();
  if (!state.settings) loadSettings();
}

/* ------------------------------------------------------------------ *
 *  Data page: scan and select
 * ------------------------------------------------------------------ */

function kindLabel(item) {
  if (item.is_table) return `таблица${item.format ? ` · ${item.format}` : ""}`;
  if (item.kind === "directory") return "Bruker .d";
  return `спектр${item.format ? ` · ${item.format}` : ""}`;
}

function relativeFolder(item) {
  let path = String(item.path || "");
  if (state.scanRoot && path.startsWith(state.scanRoot)) {
    path = path.slice(state.scanRoot.length).replace(/^[\\/]+/, "");
  }
  const parts = path.split(/[\\/]/).filter(Boolean);
  return parts.slice(0, -1).join(" / ") || "—";
}

function selectedPaths() {
  return state.scanned.filter((item) => state.selected.has(item.path)).map((item) => item.path);
}

async function scan() {
  const pathInput = $("path");
  const path = pathInput.value.trim();
  if (!path) {
    setStatus("data-status", "Укажите папку или файл.", "bad");
    pathInput.focus();
    return;
  }
  showError("");
  setStatus("data-status", "Сканирую…");
  setBusy($("scan"), true);
  try {
    const data = await api("/api/scan", {
      method: "POST",
      body: JSON.stringify({ path }),
    });
    const previous = new Set(state.selected);
    state.scanned = data.inputs || [];
    state.scanRoot = data.path || "";
    state.selected = new Set();
    state.scanned.forEach((item) => {
      if (!previous.size || previous.has(item.path)) state.selected.add(item.path);
    });
    $("files-wrap").classList.remove("hidden");
    renderFiles();
    setStatus("data-status", state.scanned.length
      ? `Найдено: ${state.scanned.length} ${plural(state.scanned.length, ["объект", "объекта", "объектов"])}.`
      : "В папке нет mzML, .d или таблиц пиков.");
  } catch (error) {
    setStatus("data-status", `Не удалось прочитать папку: ${error.message}`, "bad");
  } finally {
    setBusy($("scan"), false);
  }
}

function renderFiles() {
  const body = $("files");
  body.innerHTML = "";
  state.scanned.forEach((item) => {
    const row = document.createElement("tr");

    const checkCell = document.createElement("td");
    checkCell.className = "col-check";
    const check = document.createElement("input");
    check.type = "checkbox";
    check.checked = state.selected.has(item.path);
    check.setAttribute("aria-label", `Выбрать ${item.name}`);
    check.addEventListener("change", () => {
      if (check.checked) state.selected.add(item.path);
      else state.selected.delete(item.path);
      refreshSelectionUi();
    });
    checkCell.appendChild(check);
    row.appendChild(checkCell);

    const nameCell = document.createElement("td");
    const name = document.createElement("span");
    name.className = "sample-name";
    name.textContent = item.name;
    name.title = item.path;
    nameCell.appendChild(name);
    row.appendChild(nameCell);

    const folderCell = document.createElement("td");
    folderCell.className = "col-folder";
    folderCell.textContent = relativeFolder(item);
    folderCell.title = item.path;
    row.appendChild(folderCell);

    const kindCell = document.createElement("td");
    kindCell.className = "col-kind";
    kindCell.textContent = kindLabel(item);
    row.appendChild(kindCell);

    const sizeCell = document.createElement("td");
    sizeCell.className = "num";
    sizeCell.textContent = formatBytes(item.size);
    row.appendChild(sizeCell);

    body.appendChild(row);
  });
  const folders = new Set(state.scanned.map(relativeFolder));
  const showFolders = folders.size > 1;
  $$(".files-table .col-folder").forEach((cell) => {
    cell.classList.toggle("hidden", !showFolders);
  });
  refreshSelectionUi();
}

function refreshSelectionUi() {
  const total = state.scanned.length;
  const chosen = selectedPaths().length;
  if ($("files-count")) {
    $("files-count").textContent = total
      ? `Выбрано ${chosen} из ${total}. Невыбранные пробы не попадут в запуск.`
      : "Ничего не найдено.";
  }
  if ($("select-all")) $("select-all").disabled = !total || chosen === total;

  const blank = $("blank");
  if (blank) {
    const current = state.blank;
    blank.innerHTML = '<option value="">— нет —</option>';
    state.scanned.forEach((item) => {
      const option = document.createElement("option");
      option.value = item.path;
      option.textContent = item.name + (item.blank ? " (похоже на бланк)" : "");
      blank.appendChild(option);
    });
    if (current && state.scanned.some((item) => item.path === current)) {
      blank.value = current;
    } else {
      blank.value = "";
      state.blank = "";
    }
  }
  updateRunSummary();
  updateGroupsWarning();
}

/* ------------------------------------------------------------------ *
 *  Processing page: recipe, preset, groups, scheme
 * ------------------------------------------------------------------ */

function isClassicRecipe() {
  return CLASSIC_RECIPES.includes($("recipe").value);
}

function blankAllowed() {
  return isClassicRecipe() && $("recipe").value !== "classic_nomcal_2026";
}

function isNomRecipe() {
  return $("recipe").value.startsWith("nomspectra");
}

function syncRecipeUi() {
  const classic = isClassicRecipe();
  const nom = isNomRecipe();
  const blankOk = blankAllowed();
  $("blank").disabled = !blankOk;
  if (!blankOk && state.blank) {
    state.blank = "";
    $("blank").value = "";
  }
  if ($("blank-hint")) {
    const recipe = $("recipe").value;
    $("blank-hint").classList.toggle("hidden", blankOk && recipe !== "classic_nomcal_2026");
    $("blank-hint").textContent = classic && recipe === "classic_nomcal_2026"
      ? "classic_nomcal_2026 не использует бланк: NOM-калибровка не опирается на reference_offset."
      : "Бланк учитывается только в classic-схемах для mzML/.d.";
  }
  ["group-a", "group-b"].forEach((id) => { $(id).disabled = nom; });
  $("sn").disabled = !classic || state.pipelineActive;
  ["calib-sn", "max-shift", "tol-min", "tol-max"].forEach((id) => {
    $(id).disabled = nom || state.pipelineActive;
  });
  $("job-msconvert").disabled = !classic || state.pipelineActive;
  $("recipe").disabled = state.pipelineActive;
  updatePresetHint();
  updateGroupsWarning();
  updateRunSummary();
}

function updatePresetHint() {
  const hint = $("preset-hint");
  if (!hint) return;
  if (state.pipelineActive) {
    hint.textContent = "Активен свой pipeline: значения пресета не участвуют в расчёте. "
      + "Параметры задаются в конструкторе.";
  } else if (isNomRecipe()) {
    hint.textContent = "Для NOMspectra-схем пресет не используется: все параметры "
      + "задаются в конструкторе.";
  } else if (isClassicRecipe()) {
    hint.textContent = "Значения пресета подставляются в выбранную схему и служат "
      + "начальными значениями для конструктора. После применения своего pipeline "
      + "они не используются.";
  } else {
    hint.textContent = "Значения пресета подставляются в выбранную схему (для таблицы "
      + "пиков SN не нужен — пики уже извлечены) и служат начальными значениями для "
      + "конструктора. В режиме своего pipeline не используются.";
  }
}

function collectParams() {
  const params = {};
  const add = (id, key) => {
    const raw = $(id).value.trim();
    if (raw === "") return;
    const value = Number(raw);
    if (Number.isFinite(value)) params[key] = value;
  };
  add("sn", "sn");
  add("calib-sn", "calib_sn");
  add("max-shift", "max_shift_ppm");
  add("tol-min", "tol_min");
  add("tol-max", "tol_max");
  add("charge-max", "charge_max");
  return params;
}

function groupsError() {
  for (const [id, label] of [["group-a", "Группа A"], ["group-b", "Группа B"]]) {
    const value = $(id).value.trim();
    if (!value) continue;
    try {
      new RegExp(value);
    } catch (error) {
      return `${label}: некорректное регулярное выражение — ${error.message}`;
    }
  }
  return "";
}

function groupMatches() {
  const regexA = $("group-a").value.trim();
  const regexB = $("group-b").value.trim();
  const names = selectedPaths().map(sampleStem);
  const result = { names, ga: [], gb: [], other: [] };
  const a = regexA ? new RegExp(regexA) : null;
  const b = regexB ? new RegExp(regexB) : null;
  names.forEach((name) => {
    if (a && a.test(name)) result.ga.push(name);
    else if (b && b.test(name)) result.gb.push(name);
    else result.other.push(name);
  });
  return result;
}

function updateGroupsWarning() {
  const box = $("groups-warning");
  if (!box) return;
  const a = $("group-a").value.trim();
  const b = $("group-b").value.trim();
  if (isNomRecipe() || (!a && !b)) {
    box.classList.add("hidden");
    return;
  }
  const error = groupsError();
  if (error) {
    setNotice(box, error, "bad");
    return;
  }
  const stats = groupMatches();
  if (!stats.names.length) {
    setNotice(box, "Нет выбранных проб — группы пока не с чем сопоставить.", "bad");
    return;
  }
  const problems = [];
  if (!a || !b) {
    problems.push("заполните оба выражения — при одном статистика не строится");
  } else {
    if (!stats.ga.length) problems.push("группа A не совпала ни с одной пробой");
    if (!stats.gb.length) problems.push("группа B не совпала ни с одной пробой");
    if (stats.ga.length === 1) problems.push("в группе A одна проба — для Манна–Уитни нужно ≥ 2");
    if (stats.gb.length === 1) problems.push("в группе B одна проба — для Манна–Уитни нужно ≥ 2");
  }
  if (problems.length) {
    setNotice(box, `${problems.join("; ")}.`, "bad");
    return;
  }
  const tail = stats.other.length
    ? ` Вне групп ${stats.other.length} ${plural(stats.other.length, ["проба", "пробы", "проб"])}`
      + ` (${stats.other.slice(0, 5).join(", ")}${stats.other.length > 5 ? "…" : ""}) — в статистику не попадут.`
    : "";
  setNotice(box,
    `A: ${stats.ga.length} ${plural(stats.ga.length, ["проба", "пробы", "проб"])} · `
    + `B: ${stats.gb.length} ${plural(stats.gb.length, ["проба", "пробы", "проб"])} — `
    + `statistics.csv будет построен.${tail}`, "ok");
}

function updateRunSummary() {
  const count = selectedPaths().length;
  if ($("run-count")) $("run-count").textContent = String(count);
  if ($("run-blank")) {
    $("run-blank").textContent = state.blank ? sampleStem(state.blank) : "—";
  }
  if ($("run-scheme")) {
    $("run-scheme").textContent = state.pipelineActive ? "свой pipeline" : state.recipe;
  }
  if ($("start")) $("start").disabled = count === 0;
  if ($("run-hint")) {
    $("run-hint").classList.toggle("hidden", count > 0);
    if (!count) {
      $("run-hint").innerHTML = 'Выберите пробы на странице <a href="/" data-route>«Данные»</a>.';
    }
  }
}

function showStartError(message) {
  const box = $("start-error");
  if (!box) return;
  box.textContent = message || "";
  box.classList.toggle("hidden", !message);
}

async function enterProcess() {
  showStartError("");
  setStatus("start-status", "");
  updateRunSummary();
  await loadScheme();
}

/* ------------------------------------------------------------------ *
 *  Pipeline scheme
 * ------------------------------------------------------------------ */

function draftPayload() {
  return (state.pipelineDraft || []).map((step) => ({
    stage: step.stage,
    algorithm: step.algorithm,
    params: step.params,
  }));
}

function appliedPayload() {
  return (state.pipelineApplied || []).map((step) => ({
    stage: step.stage,
    algorithm: step.algorithm,
    params: step.params,
  }));
}

function savePipelineState() {
  try {
    sessionStorage.setItem(DRAFT_KEY, JSON.stringify({
      recipe: state.recipe,
      active: state.pipelineActive,
      applied: state.pipelineActive ? state.pipelineApplied : null,
    }));
  } catch (_) {
    /* приватный режим — состояние проживёт только до перезагрузки */
  }
}

function restorePipelineState() {
  try {
    const raw = sessionStorage.getItem(DRAFT_KEY);
    if (!raw) return;
    const data = JSON.parse(raw);
    if (typeof data.recipe === "string" && data.recipe) state.recipe = data.recipe;
    const applied = data.applied || data.draft;
    if (data.active && Array.isArray(applied) && applied.length) {
      state.pipelineActive = true;
      state.pipelineApplied = cloneJson(applied);
      state.pipelineDraft = cloneJson(applied);
    }
  } catch (_) {
    /* повреждённое состояние — начинаем со схемы по умолчанию */
  }
}

async function loadScheme() {
  const token = ++state.schemeToken;
  const body = { recipe: state.recipe, params: collectParams() };
  if (state.pipelineActive && state.pipelineApplied) body.steps = appliedPayload();
  if ($("pipeline-mode")) $("pipeline-mode").textContent = "Стадии загружаются…";
  try {
    const data = await api("/api/pipeline", {
      method: "POST",
      body: JSON.stringify(body),
    });
    if (token !== state.schemeToken) return null;
    state.pipelineMeta = data.steps;
    state.pipelineDraft = data.steps.map((step) => ({
      stage: step.stage,
      algorithm: step.algorithm,
      params: cloneJson(step.params),
    }));
    state.kind = data.kind;
    updateSchemeMeta();
    renderSchemeRail();
    renderPipelinePage();
    if ($("pipeline-apply")) $("pipeline-apply").disabled = false;
    return data;
  } catch (error) {
    if (token !== state.schemeToken) return null;
    state.pipelineMeta = null;
    state.pipelineDraft = null;
    if ($("pipeline-apply")) $("pipeline-apply").disabled = true;
    if ($("pipeline-mode")) $("pipeline-mode").textContent = "не удалось загрузить стадии";
    if ($("scheme-rail")) {
      $("scheme-rail").innerHTML = '<li class="rail-loading">Стадии недоступны — откройте конструктор и повторите.</li>';
    }
    if ($("step-title")) $("step-title").textContent = "Стадии недоступны";
    if ($("step-desc")) $("step-desc").textContent = error.message;
    if ($("pipeline-status")) $("pipeline-status").textContent = "стадии недоступны";
    if (state.route === "process") showStartError(`Схема не загрузилась: ${error.message}`);
    return null;
  }
}

function updateSchemeMeta() {
  const count = state.pipelineMeta ? state.pipelineMeta.length : 0;
  const base = state.pipelineActive ? `основа ${state.recipe}` : state.recipe;
  if ($("pipeline-mode")) {
    $("pipeline-mode").textContent = count
      ? `${count} ${plural(count, ["стадия", "стадии", "стадий"])} · ${base}`
      : "стадии недоступны";
  }
  ["pipeline-badge", "pipeline-badge-page"].forEach((id) => {
    $(id)?.classList.toggle("hidden", !state.pipelineActive);
  });
  if ($("pipeline-source")) $("pipeline-source").textContent = state.recipe;
  if ($("run-scheme")) $("run-scheme").textContent = state.pipelineActive ? "свой pipeline" : state.recipe;
}

function stepLink(index, { compact = false } = {}) {
  const meta = state.pipelineMeta[index];
  const link = document.createElement("a");
  link.href = `/pipeline?step=${index + 1}`;
  link.dataset.route = "";
  link.dataset.step = String(index);
  link.innerHTML = `<span class="rail-num">${pad2(index + 1)}</span>`
    + `<span class="rail-body"><span class="rail-title">${esc(meta.title)}</span>`
    + (compact ? "" : `<span class="rail-alg">${esc(meta.algorithm)}</span>`)
    + "</span>";
  if (compact) link.title = `${meta.title} · ${meta.algorithm}`;
  link.addEventListener("click", (event) => {
    event.preventDefault();
    if (state.route === "pipeline") setStep(index, { replace: true, focus: true });
    else navigate(`/pipeline?step=${index + 1}`);
  });
  if (!compact && state.route === "pipeline" && index === state.stepIndex) {
    link.setAttribute("aria-current", "step");
  }
  return link;
}

function renderSchemeRail() {
  const rail = $("scheme-rail");
  if (!rail) return;
  rail.innerHTML = "";
  if (!state.pipelineMeta) {
    const li = document.createElement("li");
    li.className = "rail-loading";
    li.textContent = "Стадии загружаются…";
    rail.appendChild(li);
    return;
  }
  state.pipelineMeta.forEach((_, index) => {
    const li = document.createElement("li");
    li.appendChild(stepLink(index, { compact: true }));
    rail.appendChild(li);
  });
}

/* ------------------------------------------------------------------ *
 *  Constructor page
 * ------------------------------------------------------------------ */

async function enterPipeline(previous, stepIndex) {
  if (previous !== "pipeline" || !state.pipelineMeta) {
    const loaded = await loadScheme();
    if (!loaded) return;
  }
  if (state.route !== "pipeline") return;
  const index = state.pipelineMeta
    ? Math.min(Math.max(0, Number(stepIndex) || 0), state.pipelineMeta.length - 1)
    : 0;
  setStep(index, { replace: true, focus: false });
}

function setStep(index, { replace = false, focus = false } = {}) {
  if (!state.pipelineMeta) return;
  state.stepIndex = Math.max(0, Math.min(state.pipelineMeta.length - 1, index));
  if (replace) {
    const url = `/pipeline?step=${state.stepIndex + 1}`;
    if (`${location.pathname}${location.search}` !== url) history.replaceState(null, "", url);
  }
  renderPipelinePage();
  if (focus) {
    const title = $("step-title");
    title.setAttribute("tabindex", "-1");
    title.focus({ preventScroll: true });
  }
}

function renderPipelinePage() {
  const meta = state.pipelineMeta;
  const draft = state.pipelineDraft;
  if (!meta || !draft) return;

  const rail = $("pipeline-steps");
  rail.innerHTML = "";
  meta.forEach((_, index) => {
    const li = document.createElement("li");
    li.appendChild(stepLink(index));
    rail.appendChild(li);
  });

  const picker = $("step-picker");
  picker.innerHTML = "";
  meta.forEach((step, index) => {
    const option = document.createElement("option");
    option.value = String(index);
    option.textContent = `${pad2(index + 1)}. ${step.title}`;
    picker.appendChild(option);
  });
  picker.value = String(state.stepIndex);

  const step = meta[state.stepIndex];
  const stepDraft = draft[state.stepIndex];
  const option = step.options.find((item) => item.id === stepDraft.algorithm) || step.options[0];
  if (!option) return;

  $("step-index").textContent = `Стадия ${pad2(state.stepIndex + 1)} из ${pad2(meta.length)}`;
  $("step-title").textContent = step.title;
  $("step-desc").textContent = option.description || step.description || "";

  const algo = $("step-algo");
  algo.innerHTML = "";
  if (step.options.length > 1) {
    const field = document.createElement("div");
    field.className = "param-field";
    const label = document.createElement("label");
    label.className = "param-label";
    label.htmlFor = "step-algorithm";
    label.textContent = "Алгоритм";
    const select = document.createElement("select");
    select.id = "step-algorithm";
    step.options.forEach((choice) => {
      const opt = document.createElement("option");
      opt.value = choice.id;
      opt.textContent = choice.id;
      select.appendChild(opt);
    });
    select.value = stepDraft.algorithm;
    select.addEventListener("change", () => {
      const chosen = step.options.find((item) => item.id === select.value);
      stepDraft.algorithm = select.value;
      stepDraft.params = schemaDefault(chosen.params_schema, chosen.params_schema);
      renderPipelinePage();
    });
    field.append(label, select);
    algo.appendChild(field);
  } else {
    const line = document.createElement("p");
    line.className = "editor-algo-line";
    line.innerHTML = `<span class="param-label">Алгоритм</span> <code>${esc(stepDraft.algorithm)}</code>`;
    algo.appendChild(line);
  }

  const paramsBox = $("step-params");
  paramsBox.innerHTML = "";
  state.fieldSeq = 0;
  renderParams(paramsBox, option.params_schema, stepDraft.params,
    STEP_PARAM_KEYS[`${stepDraft.stage}.${stepDraft.algorithm}`]);

  $("step-reset").onclick = () => {
    stepDraft.params = schemaDefault(option.params_schema, option.params_schema);
    renderPipelinePage();
    setStatus("pipeline-status", "параметры стадии вернулись к значениям схемы");
  };

  $("pipeline-status").textContent = state.pipelineActive
    ? "свой pipeline применён к следующему запуску"
    : `на основе ${state.recipe}`;
}

function showPipelineError(message) {
  const box = $("pipeline-error");
  box.textContent = message || "";
  box.classList.toggle("hidden", !message);
}

async function applyPipeline() {
  const button = $("pipeline-apply");
  state.schemeToken += 1;
  setBusy(button, true);
  showPipelineError("");
  setStatus("pipeline-status", "проверяю…");
  try {
    const data = await api("/api/pipeline", {
      method: "POST",
      body: JSON.stringify({
        recipe: state.recipe,
        params: collectParams(),
        steps: draftPayload(),
      }),
    });
    state.pipelineMeta = data.steps;
    state.pipelineDraft = data.steps.map((step) => ({
      stage: step.stage,
      algorithm: step.algorithm,
      params: cloneJson(step.params),
    }));
    state.pipelineActive = true;
    state.pipelineApplied = data.steps.map((step) => ({
      stage: step.stage,
      algorithm: step.algorithm,
      params: cloneJson(step.params),
    }));
    state.kind = data.kind;
    updateSchemeMeta();
    renderSchemeRail();
    savePipelineState();
    setStatus("pipeline-status", "применено — запуски пойдут по этой схеме");
    navigate("/process");
  } catch (error) {
    showPipelineError(`Схема не применена: ${error.message}`);
    setStatus("pipeline-status", "не применено");
  } finally {
    setBusy(button, false);
  }
}

let resetArmed = false;
let resetTimer = null;

function disarmReset() {
  resetArmed = false;
  clearTimeout(resetTimer);
  const button = $("pipeline-reset");
  if (button) button.textContent = "Сбросить к схеме";
}

async function resetPipeline() {
  const button = $("pipeline-reset");
  if (state.pipelineActive && !resetArmed) {
    resetArmed = true;
    button.textContent = "Сбросить точно?";
    resetTimer = setTimeout(disarmReset, 4000);
    return;
  }
  disarmReset();
  state.pipelineActive = false;
  state.pipelineApplied = null;
  state.pipelineMeta = null;
  state.pipelineDraft = null;
  state.stepIndex = 0;
  savePipelineState();
  if ($("pipeline-status")) $("pipeline-status").textContent = "восстанавливаю схему…";
  const loaded = await loadScheme();
  if (!loaded) return;
  setStatus("pipeline-status", `восстановлена схема ${state.recipe}`);
  navigate("/process");
}

/* ------------------------------------------------------------------ *
 *  Parameter schema rendering
 * ------------------------------------------------------------------ */

const PARAM_LABELS = {
  sn: "SN пиков", noise_window: "Окно шума, Да", window: "Окно, Да", min_points: "Мин. точек",
  calib_sn: "Калибровочный SN", n_strong: "Сильных пиков", max_shift_ppm: "Макс. сдвиг, ppm",
  max_slope_ppm_per_100da: "Наклон, ppm/100 Да", periodic: "Периодика",
  period_range: "Диапазон периода", tolerances: "Допуски", min_calibrants: "Мин. калибрантов",
  sigma_k: "σ, k", tol_min: "Окно мин, ppm", tol_max: "Окно макс, ppm", tol_ppm: "Окно, ppm (фикс.)",
  ppm: "Изотопы, ppm", ratio_min: "Отн. мин.", ratio_max: "Отн. макс.", visible_sn: "Видимый SN",
  fatty_acids: "Жирные кислоты C", hc_range: "H/C диапазон", oc_max: "O/C макс.", o_min: "O мин.",
  remove_blank: "Убирать бланк", remove_contaminants: "Убирать загрязнители",
  remove_polyether: "Убирать полиэфиры", elements: "Элементы (JSON)", sign: "Знак иона",
  ms_level: "MS уровень", use_pyopenms: "pyopenms", exe: "msconvert.exe",
  ms_levels: "MS уровни", extra_filters: "Доп. фильтры", timeout_s: "Таймаут, с",
  overwrite: "Перезаписывать", max_delta_da: "Макс. Δm, Да", max_neighbors: "Соседей",
  strong_sn: "SN сильных", tol_mda: "Допуск, мДа", tol_rel: "Допуск отн.",
  bin_width_da: "Ширина бина, Да", min_pairs: "Мин. пар", min_bin_pairs: "Мин. пар в бине",
  min_recurrence: "Мин. повтор.", fit: "Модель", fragment_set: "Набор фрагментов",
  custom_diffs: "Свои разности (JSON)", fragments_file: "Файл фрагментов",
  load_a: "Load a", load_b: "Load b", load_ref: "Load ref", load_ppm: "Load, ppm",
  sigma_bins: "Бины σ", use_sigma_curve: "σ(m)", cho_min: "Мин. CHO",
  hough: "Hough/LOWESS", composite: "Composite", mass_diff: "Mass diff",
  window_ppm: "Окно, ppm", bin_ppm: "Бин, ppm", select_ppm: "Отбор, ppm", min_common: "Мин. общих",
  sep: "Разделитель", sheet: "Лист Excel", engine: "Движок Excel",
  auto_mapper: "Авто-маппинг колонок", mapper: "Маппинг колонок (JSON)",
  intens_min: "Интенсивность от", intens_max: "Интенсивность до",
  mass_min: "m/z от", mass_max: "m/z до", use_columns: "Колонки noise/SN",
  noise_quantile: "Квантиль шума", noise_floor: "Порог шума",
  take_columns: "Только колонки", ignore_columns: "Игнорировать колонки",
  take_only_mz: "Только m/z", assign_mark: "Метка assign", name: "Имя",
  mol_class: "Схема классов", add_ai: "AI / CAI", add_cram: "CRAM",
  add_kendrick: "Кендрик (Ke, KMD)", add_class: "Классы (NOM)", add_brutto: "Брутто (NOM)",
  force: "Порог шума, ×", intensity: "Порог интенсивности", quantile: "Квантиль",
  brutto_dict: "Элементы (JSON)", rel_error: "Отн. ошибка, ppm", abs_error: "Абс. ошибка, Да",
  charge_max: "Макс. заряд", intensity_min: "Интенсивность от", intensity_max: "Интенсивность до",
  remove: "Удалять", metrics: "Метрики", func: "Агрегат", how_average: "Усреднение",
  olim: "Диапазон O", method: "Метод", mode: "Знак / режим", quart: "Квантиль",
  etalon: "Эталон", reassign: "Переприписать", assign_params: "Параметры приписывания",
  p: "Порог интенсивности", wide: "Ширина окна", c13_filter: "Фильтр ¹³C",
  other: "Другой спектр", error: "Ошибка, Да", max_num: "Макс. число",
  tmds_brutto_dict: "Элементы TMDS (JSON)", reuse_tmds: "Переиспользовать TMDS",
  op: "Операция", figures: "Рисунки", out_dir: "Папка", dpi: "DPI", x: "Ось X", y: "Ось Y",
  write_csv: "CSV", write_json: "JSON", write_assigned_csv: "Приписанные (CSV)",
  basename: "Имя файла",
};

const STEP_PARAM_KEYS = {
  "cleanup.contaminants": ["remove_contaminants", "fatty_acids"],
  "cleanup.polyether": ["remove_polyether"],
  "cleanup.blank": ["remove_blank"],
  "cleanup.filters": ["hc_range", "oc_max", "o_min"],
};

function schemaAt(schema, root) {
  if (!schema) return {};
  if (schema.$ref) {
    const name = schema.$ref.split("/").pop();
    return (root && root.$defs && root.$defs[name]) || {};
  }
  return schema;
}

function nonNullSchemas(schema, root) {
  return (schema.anyOf || [])
    .map((item) => schemaAt(item, root))
    .filter((item) => item.type !== "null");
}

function schemaDefault(schema, root) {
  const s = schemaAt(schema, root);
  if (Object.prototype.hasOwnProperty.call(s, "default")) return cloneJson(s.default);
  if (s.anyOf) {
    const variants = nonNullSchemas(s, root);
    return variants.length ? schemaDefault(variants[0], root) : null;
  }
  if (s.type === "object") {
    if (s.properties) {
      const out = {};
      Object.entries(s.properties).forEach(([key, sub]) => {
        out[key] = schemaDefault(sub, root);
      });
      return out;
    }
    return {};
  }
  if (s.type === "array") {
    if (s.prefixItems) return s.prefixItems.map((sub) => schemaDefault(sub, root));
    return [];
  }
  if (s.type === "boolean") return false;
  if (s.type === "integer" || s.type === "number") return 0;
  if (s.type === "string") return "";
  return null;
}

function nextFieldId() {
  state.fieldSeq += 1;
  return `pf-${state.fieldSeq}`;
}

function makeField(parent, title, description, { wide = false } = {}) {
  const wrap = document.createElement("div");
  wrap.className = `param-field${wide ? " wide" : ""}`;
  const label = document.createElement("label");
  label.className = "param-label";
  const id = nextFieldId();
  label.htmlFor = id;
  label.textContent = title;
  wrap.appendChild(label);
  let hint = null;
  if (description) {
    hint = document.createElement("p");
    hint.className = "param-hint";
    hint.id = `${id}-hint`;
    hint.textContent = description;
    wrap.appendChild(hint);
  }
  parent.appendChild(wrap);
  return {
    wrap,
    id,
    hintId: hint ? hint.id : null,
    add(control) {
      control.id = id;
      wrap.insertBefore(control, hint);
      if (hint) control.setAttribute("aria-describedby", hint.id);
      return control;
    },
  };
}

function jsonArea(value, onChange, field) {
  const area = document.createElement("textarea");
  area.className = "json";
  area.value = JSON.stringify(value ?? {}, null, 1);
  const error = document.createElement("p");
  error.className = "param-hint field-error hidden";
  error.textContent = "Некорректный JSON — проверьте скобки и кавычки.";
  field.wrap.appendChild(error);
  area.addEventListener("change", () => {
    try {
      onChange(JSON.parse(area.value));
      area.classList.remove("invalid");
      area.removeAttribute("aria-invalid");
      area.title = "";
      error.classList.add("hidden");
    } catch (_) {
      area.classList.add("invalid");
      area.setAttribute("aria-invalid", "true");
      area.title = "Некорректный JSON";
      error.classList.remove("hidden");
    }
  });
  return field.add(area);
}

function primitiveControl(schema, root, value, onChange, nullable, field) {
  const s = schemaAt(schema, root);
  if (Array.isArray(s.enum)) {
    const select = document.createElement("select");
    s.enum.forEach((item) => {
      const option = document.createElement("option");
      option.value = String(item);
      option.textContent = String(item);
      select.appendChild(option);
    });
    select.value = String(value);
    select.addEventListener("change", () => onChange(select.value));
    return field.add(select);
  }
  if (s.type === "boolean") {
    if (nullable) {
      const select = document.createElement("select");
      [["", "авто"], ["true", "да"], ["false", "нет"]].forEach(([key, label]) => {
        const option = document.createElement("option");
        option.value = key;
        option.textContent = label;
        select.appendChild(option);
      });
      select.value = value === true ? "true" : value === false ? "false" : "";
      select.addEventListener("change", () => {
        onChange(select.value === "" ? null : select.value === "true");
      });
      return field.add(select);
    }
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = !!value;
    checkbox.addEventListener("change", () => onChange(checkbox.checked));
    return field.add(checkbox);
  }
  if (s.type === "number" || s.type === "integer") {
    const input = document.createElement("input");
    input.type = "number";
    input.step = s.type === "integer" ? "1" : "any";
    if (typeof s.minimum === "number") input.min = s.minimum;
    if (typeof s.exclusiveMinimum === "number") input.min = s.exclusiveMinimum;
    if (typeof s.maximum === "number") input.max = s.maximum;
    input.value = value ?? "";
    input.addEventListener("input", () => {
      if (input.value === "") {
        if (nullable) onChange(null);
        return;
      }
      const number = Number(input.value);
      if (Number.isFinite(number) && (s.type !== "integer" || Number.isInteger(number))) {
        onChange(number);
        input.classList.remove("invalid");
        input.removeAttribute("aria-invalid");
      } else {
        input.classList.add("invalid");
        input.setAttribute("aria-invalid", "true");
      }
    });
    return field.add(input);
  }
  const input = document.createElement("input");
  input.type = "text";
  input.value = value ?? "";
  input.addEventListener("input", () => {
    onChange(input.value === "" && nullable ? null : input.value);
  });
  return field.add(input);
}

function arrayControl(schema, root, value, onChange, field) {
  const s = schemaAt(schema, root);
  if (Array.isArray(s.prefixItems)) {
    const row = document.createElement("div");
    row.className = "array-row";
    const current = Array.isArray(value) ? value.slice() : [];
    s.prefixItems.forEach((sub, index) => {
      const control = primitiveControl(sub, root, current[index], (item) => {
        current[index] = item;
        onChange(current.slice());
      }, false, { add: (element) => element });
      row.appendChild(control);
    });
    field.add(row);
    row.removeAttribute("id");
    const controls = [...row.querySelectorAll("input, select, textarea")];
    const base = field.wrap.querySelector(".param-label")?.textContent || "значение";
    controls.forEach((element, index) => {
      if (index > 0) element.setAttribute("aria-label", `${base}, значение ${index + 1}`);
    });
    const first = controls[0];
    if (first) {
      first.id = field.id;
      if (field.hintId) first.setAttribute("aria-describedby", field.hintId);
    }
    return;
  }
  const item = s.items ? schemaAt(s.items, root) : null;
  if (item && ["number", "integer", "string"].includes(item.type)) {
    const input = document.createElement("input");
    input.type = "text";
    input.value = Array.isArray(value) ? value.join(", ") : "";
    input.addEventListener("input", () => {
      const parts = input.value.split(",").map((part) => part.trim()).filter(Boolean);
      const parsed = parts.map((part) => (item.type === "string" ? part : Number(part)));
      if (parsed.every((entry) => item.type === "string" || Number.isFinite(entry))) {
        onChange(parsed);
        input.classList.remove("invalid");
        input.removeAttribute("aria-invalid");
      } else {
        input.classList.add("invalid");
        input.setAttribute("aria-invalid", "true");
      }
    });
    return field.add(input);
  }
  return jsonArea(value, onChange, field);
}

function renderField(key, rawSchema, root, values, parent) {
  const schema = schemaAt(rawSchema, root);
  const title = PARAM_LABELS[key] || schema.title || key;
  const description = schema.description || (rawSchema && rawSchema.description);
  let value = values[key];
  if (value === undefined) {
    value = schemaDefault(rawSchema, root);
    values[key] = value;
  }

  if (schema.anyOf) {
    const variants = nonNullSchemas(schema, root);
    const raw = (schema.anyOf || []).find((item) => schemaAt(item, root).type !== "null");
    const field = makeField(parent, title, description);
    if (variants.length === 1 && raw
        && ["number", "integer", "string", "boolean"].includes(variants[0].type)) {
      primitiveControl(raw, root, value, (next) => { values[key] = next; }, true, field);
      return;
    }
    jsonArea(value, (next) => { values[key] = next; }, field);
    return;
  }

  if (schema.type === "object") {
    if (schema.properties) {
      const fieldset = document.createElement("fieldset");
      fieldset.className = "param-field wide";
      const legend = document.createElement("legend");
      legend.textContent = title;
      fieldset.appendChild(legend);
      if (description) {
        const hint = document.createElement("p");
        hint.className = "param-hint";
        hint.textContent = description;
        fieldset.appendChild(hint);
      }
      if (!values[key] || typeof values[key] !== "object" || Array.isArray(values[key])) {
        values[key] = {};
      }
      const nested = document.createElement("div");
      nested.className = "param-grid nested";
      Object.entries(schema.properties).forEach(([childKey, childSchema]) => {
        renderField(childKey, childSchema, root, values[key], nested);
      });
      fieldset.appendChild(nested);
      parent.appendChild(fieldset);
      return;
    }
    jsonArea(value, (next) => { values[key] = next; }, makeField(parent, title, description));
    return;
  }

  const field = makeField(parent, title, description);
  if (schema.type === "array") {
    arrayControl(rawSchema, root, value, (next) => { values[key] = next; }, field);
    return;
  }
  primitiveControl(rawSchema, root, value, (next) => { values[key] = next; }, false, field);
}

function renderParams(container, schema, values, keys) {
  const s = schemaAt(schema, schema);
  const entries = Object.entries(s.properties || {})
    .filter(([key]) => !keys || keys.includes(key));
  if (!entries.length) {
    const empty = document.createElement("p");
    empty.className = "param-hint";
    empty.textContent = "У этой стадии нет параметров.";
    container.appendChild(empty);
    return;
  }
  entries.forEach(([key, sub]) => renderField(key, sub, schema, values, container));
}

/* ------------------------------------------------------------------ *
 *  Runs list
 * ------------------------------------------------------------------ */

async function refreshJobs(force = false) {
  if (state.jobsBusy) return;
  state.jobsBusy = true;
  try {
    const jobs = await api("/api/jobs");
    state.jobs = jobs;
    state.jobsFailed = false;
    updateNavCount(jobs);
    const stamp = JSON.stringify(jobs);
    if (force || stamp !== state.jobsStamp) {
      state.jobsStamp = stamp;
      if (state.route === "runs") renderJobs();
      if (state.route === "run") updateRunFromPoll();
    }
    if (state.route === "runs") setStatus("runs-status", "");
  } catch (error) {
    if (!state.jobsFailed) {
      state.jobsFailed = true;
      if (state.route === "runs") {
        setStatus("runs-status", `Список не обновился: ${error.message}`, "bad");
      } else if (state.route === "run") {
        setRunLive(`Список не обновился: ${error.message}`);
      } else {
        showError(`Не удалось получить список запусков: ${error.message}`);
      }
    }
  } finally {
    state.jobsBusy = false;
  }
}

function updateNavCount(jobs) {
  const active = jobs.filter((job) => job.status === "queued" || job.status === "running").length;
  const count = $("nav-runs-count");
  count.textContent = active ? String(active) : "";
  count.classList.toggle("hidden", !active);
  if (active) count.setAttribute("aria-label", `активных запусков: ${active}`);
  else count.removeAttribute("aria-label");
}

function renderJobs() {
  const wrap = $("runs-table-wrap");
  const empty = $("runs-empty");
  if (!state.jobs.length) {
    wrap.classList.add("hidden");
    empty.classList.remove("hidden");
    return;
  }
  wrap.classList.remove("hidden");
  empty.classList.add("hidden");
  const active = document.activeElement;
  const focusedHref = active && active.closest("#jobs") && active.getAttribute("href");
  $("jobs").innerHTML = state.jobs.map((job) => {
    const progress = Math.max(0, Math.min(100, Number(job.progress) || 0));
    const label = job.pipeline ? "свой pipeline" : job.recipe;
    const open = `<a class="btn btn-small" href="/runs/${encodeURIComponent(job.job_id)}" data-route>Открыть</a>`;
    return `<tr>
      <td><a class="run-code" href="/runs/${encodeURIComponent(job.job_id)}" data-route><code>${esc(job.job_id)}</code></a></td>
      <td>${esc(label)}</td>
      <td>${statusPill(job.status)}</td>
      <td><progress max="100" value="${progress}"></progress> <span>${progress}%</span></td>
      <td class="col-created">${esc(formatDate(job.created))}</td>
      <td class="num">${job.summary?.n_spectra ?? ""}</td>
      <td class="run-open">${open}</td>
    </tr>`;
  }).join("");
  if (focusedHref) {
    const again = [...$("jobs").querySelectorAll("a[href]")]
      .find((link) => link.getAttribute("href") === focusedHref);
    if (again) again.focus({ preventScroll: true });
  }
}

/* ------------------------------------------------------------------ *
 *  Run page
 * ------------------------------------------------------------------ */

function setRunLive(text) {
  if ($("run-live")) $("run-live").textContent = text || "";
}

function showRunError(message) {
  const box = $("run-error");
  if (!box) return;
  box.textContent = message || "";
  box.classList.toggle("hidden", !message);
}

function detailItem(label, valueHtml, wide = false) {
  return `<div class="summary-item${wide ? " wide" : ""}"><dt>${esc(label)}</dt><dd>${valueHtml}</dd></div>`;
}

async function loadRun(jobId) {
  state.jobId = jobId;
  state.currentJob = null;
  state.resultsFor = null;
  if ($("run-crumb")) $("run-crumb").textContent = jobId;
  if ($("result-id")) $("result-id").textContent = jobId;
  if ($("run-meta")) $("run-meta").textContent = "Загружаю запуск…";
  setRunLive("");
  showRunError("");
  $("download").classList.add("hidden");
  $("download").removeAttribute("href");
  $("download-note").classList.remove("hidden");
  $("result-card").classList.add("hidden");
  try {
    const job = await api(`/api/jobs/${encodeURIComponent(jobId)}`);
    if (state.jobId !== jobId) return;
    state.currentJob = job;
    renderRunHead(job);
    if (job.status === "done" || job.status === "error") {
      await loadRunResults(job);
    } else {
      $("result-card").classList.remove("hidden");
      $("qc-block").classList.add("hidden");
      $("stats-block").classList.add("hidden");
      setRunLive(`${statusLabel(job.status)} · ${job.progress || 0}% · страница обновляется сама`);
      $("download").classList.add("hidden");
      $("download-note").classList.remove("hidden");
    }
  } catch (error) {
    showRunError(`Запуск не найден или сервер недоступен: ${error.message}`);
    if ($("run-meta")) $("run-meta").textContent = "—";
  }
}

function renderRunHead(job) {
  const scheme = job.pipeline ? "свой pipeline" : job.recipe;
  if ($("run-meta")) {
    $("run-meta").textContent = `${scheme} · создан ${formatDate(job.created)}`
      + (job.summary?.n_spectra ? ` · ${job.summary.n_spectra} `
        + plural(job.summary.n_spectra, ["проба", "пробы", "проб"]) : "");
  }
  renderSummary(job);
}

function renderSummary(job) {
  const quality = job.summary?.quality || {};
  const qualityText = Object.entries(quality)
    .filter(([, count]) => count > 0)
    .map(([key, count]) => `${qualityLabel(key)} ${count}`)
    .join(" · ") || "";
  const items = [
    ["Статус", statusPill(job.status)],
    ["Схема", esc(job.pipeline ? "свой pipeline" : job.recipe)],
    ["Проб", esc(job.summary?.n_spectra ?? "—")],
    ["Создан", esc(formatDate(job.created))],
    ["Длительность", esc(formatDuration(job.created, job.finished))],
    ["Качество", esc(qualityText || "—")],
    ["Папка", `<code>${esc(job.out_dir || "—")}</code>`, true],
  ];
  $("summary").innerHTML = items.map(([label, value, wide]) => detailItem(label, value, wide)).join("");
}

async function loadRunResults(job) {
  if (state.runLoading) return;
  state.runLoading = true;
  try {
    const data = await api(`/api/jobs/${encodeURIComponent(job.job_id)}/results`);
    if (state.jobId !== job.job_id) return;
    state.resultsFor = job.job_id;
    renderRunHead(job);
    renderResults(job, data);
  } catch (error) {
    showRunError(`Результаты не загрузились: ${error.message}`);
  } finally {
    state.runLoading = false;
  }
}

function renderResults(job, data) {
  $("result-card").classList.remove("hidden");
  $("qc-block").classList.remove("hidden");
  $("stats-block").classList.remove("hidden");
  const finished = job.status === "done" || job.status === "error";
  $("download").classList.toggle("hidden", !finished);
  $("download-note").classList.toggle("hidden", finished);
  if (finished) $("download").href = `/api/jobs/${encodeURIComponent(job.job_id)}/download`;

  const qcRows = data.qc || [];
  const statRows = data.statistics || [];
  renderTable($("qc"), $("qc-note"), qcRows, [
    "sample", "group", "quality", "final_formulas", "assigned", "iso13C",
    "calib_n", "calib_rms_ppm", "sigma_strong_ppm", "assign_tol_ppm",
  ]);
  if (!qcRows.length) {
    $("qc-note").textContent = job.status === "error"
      ? "QC не построен: обработка остановилась."
      : "QC пуст: файл summary_qc.csv не найден.";
  }
  renderTable($("stats"), $("stats-note"), statRows, null);

  if (!statRows.length) {
    $("stats-note").innerHTML = "Статистика не рассчитана: нужны две группы проб, "
      + 'по ≥ 2 пробы в каждой. Задайте их в разделе <a href="/process" data-route>«Сравнение групп»</a>.';
  }

  if (job.status === "error") {
    const firstLine = String(job.error || "").split("\n")[0];
    showRunError(`Обработка остановлена: ${firstLine}`);
    const box = $("run-error");
    if (job.error) {
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = "Технические подробности";
      const pre = document.createElement("pre");
      pre.textContent = job.error;
      details.append(summary, pre);
      box.appendChild(details);
    }
    setRunLive("");
  } else {
    setRunLive("");
  }
}

function updateRunFromPoll() {
  if (!state.jobId) return;
  const job = state.jobs.find((item) => item.job_id === state.jobId);
  if (!job) return;
  if (state.currentJob) {
    state.currentJob = job;
    renderSummary(job);
  }
  if (job.status === "done" || job.status === "error") {
    setRunLive("");
    if (state.resultsFor !== job.job_id && !state.runLoading) {
      loadRunResults(job);
    }
  } else {
    $("result-card").classList.remove("hidden");
    $("qc-block").classList.add("hidden");
    $("stats-block").classList.add("hidden");
    setRunLive(`${statusLabel(job.status)} · ${job.progress || 0}% · страница обновляется сама`);
  }
}

/* ------------------------------------------------------------------ *
 *  Results tables
 * ------------------------------------------------------------------ */

const COLUMN_LABELS = {
  sample: "образец",
  group: "группа",
  file: "файл",
  quality: "качество",
  final_formulas: "формулы",
  assigned: "приписано",
  iso13C: "¹³C",
  calib_n: "калибрантов",
  calib_rms_ppm: "RMS, ppm",
  sigma_strong_ppm: "σ сильных, ppm",
  assign_tol_ppm: "окно, ppm",
  scans: "сканов",
  points: "точек",
  peaks: "пиков",
};

function columnsFor(rows, preferred) {
  const keys = Object.keys(rows[0] || {});
  if (preferred) return preferred.filter((key) => keys.includes(key));
  return keys;
}

function isNumericColumn(rows, key) {
  return rows.every((row) => row[key] === null || row[key] === undefined
    || typeof row[key] === "number");
}

function formatCell(value, key) {
  if (value === null || value === undefined || value === "") return "";
  if (key === "quality") return qualityLabel(value);
  if (typeof value === "number") return formatNumber(value);
  return String(value);
}

function renderTable(table, note, rows, preferred) {
  if (!rows.length) {
    table.innerHTML = "";
    note.textContent = "Нет строк.";
    return;
  }
  const columns = columnsFor(rows, preferred);
  const numeric = new Set(columns.filter((key) => isNumericColumn(rows, key)));
  const shown = rows.slice(0, 300);
  const head = `<thead><tr>${columns.map((key) => {
    const label = COLUMN_LABELS[key] || key;
    return `<th${numeric.has(key) ? ' class="num"' : ""}>${esc(label)}</th>`;
  }).join("")}</tr></thead>`;
  const body = shown.map((row) => `<tr>${columns.map((key) => {
    const raw = row[key];
    const text = formatCell(raw, key);
    const full = raw === null || raw === undefined ? "" : String(raw);
    const title = full && full !== text ? ` title="${esc(full)}"` : "";
    return `<td${numeric.has(key) ? ' class="num"' : ""}${title}>${esc(text)}</td>`;
  }).join("")}</tr>`).join("");
  table.innerHTML = `${head}<tbody>${body}</tbody>`;
  note.textContent = rows.length > shown.length
    ? `Показаны первые ${shown.length} из ${rows.length} строк.`
    : `${rows.length} ${plural(rows.length, ["строка", "строки", "строк"])}.`;
}

/* ------------------------------------------------------------------ *
 *  Directory browser
 * ------------------------------------------------------------------ */

let browsePath = null;
let browseParent = null;

function setBrowseStatus(text) {
  $("browser-status").textContent = text || "";
}

function dirRow(item, kind) {
  const row = document.createElement("button");
  row.type = "button";
  row.className = "dir";
  const name = document.createElement("span");
  name.className = "name";
  name.textContent = item.name;
  row.appendChild(name);
  const tagText = kind || (item.is_dot_d ? ".d" : "");
  if (tagText) {
    const tag = document.createElement("span");
    tag.className = "badge";
    tag.textContent = tagText;
    row.appendChild(tag);
  }
  row.addEventListener("click", () => {
    loadDir(item.path).catch((error) => setBrowseStatus(error.message));
  });
  return row;
}

function renderBrowser(data) {
  browsePath = data.path || null;
  browseParent = data.parent || null;
  const rootsBox = $("browser-roots");
  rootsBox.innerHTML = "";
  (data.roots || []).forEach((root) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "crumb";
    button.textContent = root;
    button.title = root;
    button.addEventListener("click", () => {
      loadDir(root).catch((error) => setBrowseStatus(error.message));
    });
    rootsBox.appendChild(button);
  });
  $("browser-crumbs").textContent = data.path || "Выберите корень";
  const list = $("browser-list");
  list.innerHTML = "";
  if (!data.path) {
    if (!(data.roots || []).length) {
      const empty = document.createElement("div");
      empty.className = "dir muted";
      empty.textContent = "Нет доступных корней — запустите web с --root";
      list.appendChild(empty);
    } else {
      (data.roots || []).forEach((root) => {
        list.appendChild(dirRow({ name: root, path: root }, "корень"));
      });
    }
  } else if (!(data.dirs || []).length) {
    const empty = document.createElement("div");
    empty.className = "dir muted";
    empty.textContent = "подпапок нет";
    list.appendChild(empty);
  } else {
    data.dirs.forEach((item) => list.appendChild(dirRow(item)));
  }
  $("browser-up").disabled = !browseParent;
  $("browser-choose").disabled = !browsePath;
  setBrowseStatus(data.path
    ? `подпапок: ${(data.dirs || []).length}`
    : `корней: ${(data.roots || []).length}`);
}

async function loadDir(path) {
  const query = path ? `?path=${encodeURIComponent(path)}` : "";
  renderBrowser(await api(`/api/browse${query}`));
}

async function openBrowser() {
  showError("");
  const dialog = $("browser");
  if (!dialog.open) dialog.showModal();
  renderBrowser({ path: null, parent: null, roots: [], dirs: [] });
  setBrowseStatus("загрузка…");
  const start = $("path").value.trim();
  try {
    if (start) {
      try {
        await loadDir(start);
      } catch (_) {
        await loadDir(null);
        setBrowseStatus("стартовая папка недоступна — выберите корень");
      }
    } else {
      await loadDir(null);
    }
  } catch (error) {
    setBrowseStatus(error.message);
  }
}

/* ------------------------------------------------------------------ *
 *  Start job
 * ------------------------------------------------------------------ */

async function startJob() {
  showError("");
  showStartError("");
  setStatus("start-status", "");
  const inputs = selectedPaths();
  if (!inputs.length) {
    showStartError("Выберите хотя бы одну пробу на странице «Данные».");
    return;
  }
  const groupProblem = groupsError();
  if (groupProblem) {
    showStartError(groupProblem);
    return;
  }
  const classic = isClassicRecipe();
  const nom = isNomRecipe();
  const params = state.pipelineActive || nom ? null : collectParams();
  const a = $("group-a").value.trim();
  const b = $("group-b").value.trim();
  const groups = !nom && a && b ? { A: a, B: b } : null;

  const button = $("start");
  setBusy(button, true);
  setStatus("start-status", "создаю запуск…");
  try {
    const job = await api("/api/jobs", {
      method: "POST",
      body: JSON.stringify({
        inputs,
        blank: blankAllowed() ? (state.blank || null) : null,
        recipe: state.recipe,
        groups,
        params,
        msconvert: classic && !state.pipelineActive
          ? ($("job-msconvert").value.trim() || null)
          : null,
        pipeline: state.pipelineActive && state.pipelineApplied
          ? appliedPayload()
          : null,
      }),
    });
    await refreshJobs(true);
    navigate(`/runs/${job.job_id}`);
  } catch (error) {
    showStartError(`Запуск не создан: ${error.message}`);
    setStatus("start-status", "");
  } finally {
    setBusy(button, false);
  }
}

/* ------------------------------------------------------------------ *
 *  Wiring and boot
 * ------------------------------------------------------------------ */

function wireEvents() {
  $("data-form").addEventListener("submit", (event) => {
    event.preventDefault();
    scan();
  });
  $("browse").addEventListener("click", openBrowser);
  $("select-all").addEventListener("click", () => {
    state.scanned.forEach((item) => state.selected.add(item.path));
    renderFiles();
  });
  $("blank").addEventListener("change", () => {
    state.blank = $("blank").value;
    updateRunSummary();
  });
  $("recipe").addEventListener("change", async () => {
    if (state.pipelineActive) return;
    state.recipe = $("recipe").value;
    savePipelineState();
    syncRecipeUi();
    await loadScheme();
  });
  ["group-a", "group-b"].forEach((id) => {
    $(id).addEventListener("input", updateGroupsWarning);
  });
  $("pipeline-edit").addEventListener("click", () => navigate("/pipeline"));
  $("pipeline-apply").addEventListener("click", applyPipeline);
  $("pipeline-reset").addEventListener("click", resetPipeline);
  $("step-picker").addEventListener("change", () => {
    setStep(Number($("step-picker").value), { focus: true });
  });
  $("start").addEventListener("click", startJob);

  $("browser-close").addEventListener("click", () => $("browser").close());
  $("browser").addEventListener("close", () => {
    $("browse").focus({ preventScroll: true });
  });
  $("browser").addEventListener("click", (event) => {
    if (event.target === $("browser")) $("browser").close();
  });
  $("browser-up").addEventListener("click", () => {
    if (browseParent) loadDir(browseParent).catch((error) => setBrowseStatus(error.message));
  });
  $("browser-choose").addEventListener("click", () => {
    if (!browsePath) return;
    $("path").value = browsePath;
    $("browser").close();
    scan();
  });

  $("msconvert-save").addEventListener("click", () => {
    saveMsconvert($("msconvert-path").value.trim() || null);
  });
  $("msconvert-clear").addEventListener("click", () => {
    $("msconvert-path").value = "";
    saveMsconvert(null);
  });
  $("msconvert-refresh").addEventListener("click", loadSettings);
  $("error-close").addEventListener("click", () => showError(""));

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) refreshJobs();
  });
}

function boot() {
  wireTheme();
  wireRouting();
  wireEvents();
  restorePipelineState();
  const known = [...$("recipe").options].map((option) => option.value);
  if (!known.includes(state.recipe)) state.recipe = "classic_2026";
  $("recipe").value = state.recipe;
  syncRecipeUi();
  loadConfig();
  loadSettings();
  renderRoute();
  refreshJobs();
  setInterval(() => {
    if (!document.hidden) refreshJobs();
  }, 4000);
}

boot();
