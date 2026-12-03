const $ = (id) => document.getElementById(id);
let scanned = [];
let selectedJob = null;
let browsePath = null;
let browseParent = null;
let pipelineActive = false;
let pipelineDraft = null;
let pipelineMeta = null;

function esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function showError(msg) {
  const el = $("error");
  el.textContent = msg;
  el.classList.toggle("hidden", !msg);
}

async function api(url, opts = {}) {
  const r = await fetch(url, {headers: {"Content-Type": "application/json"}, ...opts});
  const text = await r.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch (_) { data = text; }
  if (!r.ok) throw new Error(typeof data === "object" && data?.detail ? data.detail : text);
  return data;
}

async function loadConfig() {
  try {
    const c = await api("/api/config");
    $("roots").textContent = "Корни: " + c.roots.join(" · ");
    $("path").value = c.roots[0] || "";
  } catch (e) { showError(e.message); }
}

function renderSettings(s) {
  const m = s.msconvert || {};
  const status = $("msconvert-status");
  if (m.found) {
    status.textContent = `найден: ${m.path}` + (m.version ? ` · ProteoWizard ${m.version}` : "");
    status.className = "muted ok";
    status.title = m.source ? `источник: ${m.source}` : "";
  } else if (s.server_default) {
    status.textContent = `автопоиск не нашёл; сервер запущен с ${s.server_default}`;
    status.className = "muted";
    status.title = "";
  } else {
    status.textContent = "не найден — укажите путь к msconvert.exe";
    status.className = "muted bad";
    status.title = "";
  }
  $("msconvert-path").value = m.saved || "";
  $("msconvert-hint").textContent = `Настройки: ${s.settings_path}`;
}

async function loadSettings() {
  try { renderSettings(await api("/api/settings")); }
  catch (e) { showError(e.message); }
}

async function saveMsconvert(value) {
  try {
    showError("");
    renderSettings(await api("/api/settings", {
      method: "PUT", body: JSON.stringify({msconvert: value})
    }));
  } catch (e) { showError(e.message); }
}

function closeBrowser() {
  $("browser").classList.add("hidden");
  if ($("pipeline-modal").classList.contains("hidden")) {
    document.body.classList.remove("modal-open");
  }
}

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
  row.onclick = () => loadDir(item.path).catch(e => showError(e.message));
  return row;
}

function renderBrowser(data) {
  browsePath = data.path || null;
  browseParent = data.parent || null;
  const rootsBox = $("browser-roots");
  rootsBox.innerHTML = "";
  (data.roots || []).forEach(root => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "crumb";
    button.textContent = root;
    button.title = root;
    button.onclick = () => loadDir(root).catch(e => showError(e.message));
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
      (data.roots || []).forEach(root => list.appendChild(dirRow({name: root, path: root}, "корень")));
    }
  } else if (!(data.dirs || []).length) {
    const empty = document.createElement("div");
    empty.className = "dir muted";
    empty.textContent = "подпапок нет";
    list.appendChild(empty);
  } else {
    data.dirs.forEach(item => list.appendChild(dirRow(item)));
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
  $("browser").classList.remove("hidden");
  document.body.classList.add("modal-open");
  renderBrowser({path: null, parent: null, roots: [], dirs: []});
  setBrowseStatus("загрузка…");
  const start = $("path").value.trim();
  try {
    if (start) {
      try {
        await loadDir(start);
      } catch (e) {
        await loadDir(null);
        setBrowseStatus("стартовая папка недоступна — выберите корень");
      }
    } else {
      await loadDir(null);
    }
  } catch (e) {
    showError(e.message);
    closeBrowser();
  }
  $("browser-close").focus();
}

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
};

const STEP_PARAM_KEYS = {
  "cleanup.contaminants": ["remove_contaminants", "fatty_acids"],
  "cleanup.polyether": ["remove_polyether"],
  "cleanup.blank": ["remove_blank"],
  "cleanup.filters": ["hc_range", "oc_max", "o_min"],
};

function cloneJson(value) {
  return JSON.parse(JSON.stringify(value));
}

function schemaAt(schema, root) {
  if (!schema) return {};
  if (schema.$ref) {
    const name = schema.$ref.split("/").pop();
    return (root && root.$defs && root.$defs[name]) || {};
  }
  return schema;
}

function nonNullSchemas(schema, root) {
  return (schema.anyOf || []).map(item => schemaAt(item, root)).filter(item => item.type !== "null");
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
      Object.entries(s.properties).forEach(([key, sub]) => { out[key] = schemaDefault(sub, root); });
      return out;
    }
    return {};
  }
  if (s.type === "array") {
    if (s.prefixItems) return s.prefixItems.map(sub => schemaDefault(sub, root));
    return [];
  }
  if (s.type === "boolean") return false;
  if (s.type === "integer" || s.type === "number") return 0;
  if (s.type === "string") return "";
  return null;
}

function fieldBox(title) {
  const box = document.createElement("div");
  box.className = "param-field";
  const label = document.createElement("span");
  label.textContent = title;
  box.appendChild(label);
  return box;
}

function jsonArea(value, onChange) {
  const area = document.createElement("textarea");
  area.className = "json";
  area.value = JSON.stringify(value ?? {}, null, 1);
  area.onchange = () => {
    try {
      onChange(JSON.parse(area.value));
      area.classList.remove("invalid");
      area.title = "";
    } catch (e) {
      area.classList.add("invalid");
      area.title = "Некорректный JSON";
    }
  };
  return area;
}

function primitiveControl(schema, root, value, onChange, nullable) {
  const s = schemaAt(schema, root);
  if (Array.isArray(s.enum)) {
    const select = document.createElement("select");
    s.enum.forEach(item => {
      const option = document.createElement("option");
      option.value = String(item);
      option.textContent = String(item);
      select.appendChild(option);
    });
    select.value = String(value);
    select.onchange = () => onChange(select.value);
    return select;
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
      select.onchange = () => onChange(select.value === "" ? null : select.value === "true");
      return select;
    }
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = !!value;
    checkbox.onchange = () => onChange(checkbox.checked);
    return checkbox;
  }
  if (s.type === "number" || s.type === "integer") {
    const input = document.createElement("input");
    input.type = "number";
    input.step = s.type === "integer" ? "1" : "any";
    if (typeof s.minimum === "number") input.min = s.minimum;
    if (typeof s.exclusiveMinimum === "number") input.min = s.exclusiveMinimum;
    if (typeof s.maximum === "number") input.max = s.maximum;
    input.value = value ?? "";
    input.oninput = () => {
      if (input.value === "") {
        if (nullable) onChange(null);
        return;
      }
      const number = Number(input.value);
      if (Number.isFinite(number) && (s.type !== "integer" || Number.isInteger(number))) {
        onChange(number);
        input.classList.remove("invalid");
      } else {
        input.classList.add("invalid");
      }
    };
    return input;
  }
  const input = document.createElement("input");
  input.type = "text";
  input.value = value ?? "";
  input.oninput = () => onChange(input.value === "" && nullable ? null : input.value);
  return input;
}

function arrayControl(schema, root, value, onChange) {
  const s = schemaAt(schema, root);
  if (Array.isArray(s.prefixItems)) {
    const row = document.createElement("div");
    row.className = "array-row";
    let current = Array.isArray(value) ? value.slice() : [];
    s.prefixItems.forEach((sub, index) => {
      const control = primitiveControl(sub, root, current[index], item => {
        current[index] = item;
        onChange(current.slice());
      }, false);
      row.appendChild(control);
    });
    return row;
  }
  const item = s.items ? schemaAt(s.items, root) : null;
  if (item && ["number", "integer", "string"].includes(item.type)) {
    const input = document.createElement("input");
    input.type = "text";
    input.value = Array.isArray(value) ? value.join(", ") : "";
    input.oninput = () => {
      const parts = input.value.split(",").map(x => x.trim()).filter(Boolean);
      const parsed = parts.map(x => item.type === "string" ? x : Number(x));
      if (parsed.every(x => item.type === "string" || Number.isFinite(x))) {
        onChange(parsed);
        input.classList.remove("invalid");
      } else {
        input.classList.add("invalid");
      }
    };
    return input;
  }
  return jsonArea(value, onChange);
}

function renderField(key, rawSchema, root, values) {
  const schema = schemaAt(rawSchema, root);
  const box = fieldBox(PARAM_LABELS[key] || schema.title || key);
  let value = values[key];
  if (value === undefined) {
    value = schemaDefault(rawSchema, root);
    values[key] = value;
  }
  if (Array.isArray(schema.anyOf)) {
    const variants = nonNullSchemas(schema, root);
    const raw = (schema.anyOf || []).find(item => schemaAt(item, root).type !== "null");
    if (variants.length === 1 && raw && ["number", "integer", "string", "boolean"].includes(variants[0].type)) {
      box.appendChild(primitiveControl(raw, root, value, next => { values[key] = next; }, true));
      return box;
    }
    box.appendChild(jsonArea(value, next => { values[key] = next; }));
    return box;
  }
  if (schema.type === "object") {
    if (schema.properties) {
      box.classList.add("wide");
      if (!values[key] || typeof values[key] !== "object" || Array.isArray(values[key])) {
        values[key] = {};
      }
      const nested = document.createElement("div");
      nested.className = "param-grid nested";
      Object.entries(schema.properties).forEach(([childKey, childSchema]) => {
        nested.appendChild(renderField(childKey, childSchema, root, values[key]));
      });
      box.appendChild(nested);
      return box;
    }
    box.classList.add("wide");
    box.appendChild(jsonArea(value, next => { values[key] = next; }));
    return box;
  }
  if (schema.type === "array") {
    box.appendChild(arrayControl(rawSchema, root, value, next => { values[key] = next; }));
    return box;
  }
  box.appendChild(primitiveControl(rawSchema, root, value, next => { values[key] = next; }, false));
  return box;
}

function renderParams(container, schema, values, keys) {
  const s = schemaAt(schema, schema);
  const entries = Object.entries(s.properties || {})
    .filter(([key]) => !keys || keys.includes(key));
  if (!entries.length) {
    const empty = document.createElement("span");
    empty.className = "muted";
    empty.textContent = "без параметров";
    container.appendChild(empty);
    return;
  }
  entries.forEach(([key, sub]) => {
    container.appendChild(renderField(key, sub, schema, values));
  });
}

function renderPipeline() {
  const box = $("pipeline-steps");
  const opened = [...box.querySelectorAll("details")].map(item => item.open);
  box.innerHTML = "";
  pipelineMeta.forEach((meta, index) => {
    const draft = pipelineDraft[index];
    const option = meta.options.find(item => item.id === draft.algorithm) || meta.options[0];
    const details = document.createElement("details");
    details.className = "step";
    details.open = !!opened[index];
    const summary = document.createElement("summary");
    const title = document.createElement("span");
    title.className = "step-title";
    title.textContent = `${index + 1}. ${meta.title}`;
    summary.appendChild(title);
    if (meta.options.length > 1) {
      const select = document.createElement("select");
      meta.options.forEach(item => {
        const opt = document.createElement("option");
        opt.value = item.id;
        opt.textContent = item.id;
        select.appendChild(opt);
      });
      select.value = draft.algorithm;
      select.onclick = event => event.stopPropagation();
      select.onchange = () => {
        const chosen = meta.options.find(item => item.id === select.value);
        draft.algorithm = select.value;
        draft.params = schemaDefault(chosen.params_schema, chosen.params_schema);
        renderPipeline();
      };
      summary.appendChild(select);
    } else {
      const code = document.createElement("code");
      code.textContent = draft.algorithm;
      summary.appendChild(code);
    }
    details.appendChild(summary);
    const body = document.createElement("div");
    body.className = "step-body";
    if (option.description) {
      const description = document.createElement("p");
      description.className = "muted";
      description.textContent = option.description;
      body.appendChild(description);
    }
    const grid = document.createElement("div");
    grid.className = "param-grid";
    renderParams(grid, option.params_schema, draft.params,
      STEP_PARAM_KEYS[`${draft.stage}.${draft.algorithm}`]);
    body.appendChild(grid);
    details.appendChild(body);
    box.appendChild(details);
  });
}

function collectDraftSteps() {
  return pipelineDraft.map(step => ({stage: step.stage, algorithm: step.algorithm,
                                     params: step.params}));
}

function pipelineBody(steps) {
  const body = {recipe: $("recipe").value, params: collectParams()};
  if (steps) body.steps = steps;
  return body;
}

function setPipelineMode(active) {
  pipelineActive = active;
  $("pipeline-badge").classList.toggle("hidden", !active);
  $("recipe").disabled = active;
  ["sn", "calib-sn", "max-shift", "tol-min", "tol-max"].forEach(id => {
    $(id).disabled = active;
  });
  $("pipeline-mode").textContent = active ? "параметры задаются в конструкторе" : "";
}

function closePipeline() {
  $("pipeline-modal").classList.add("hidden");
  if ($("browser").classList.contains("hidden")) {
    document.body.classList.remove("modal-open");
  }
}

function showPipelineError(message) {
  const box = $("pipeline-error");
  box.textContent = message || "";
  box.classList.toggle("hidden", !message);
}

async function openPipeline() {
  showError("");
  showPipelineError("");
  $("pipeline-modal").classList.remove("hidden");
  document.body.classList.add("modal-open");
  $("pipeline-status").textContent = "загрузка…";
  $("pipeline-steps").innerHTML = "";
  const steps = pipelineActive && pipelineDraft ? collectDraftSteps() : null;
  try {
    const data = await api("/api/pipeline", {
      method: "POST", body: JSON.stringify(pipelineBody(steps))
    });
    pipelineMeta = data.steps;
    pipelineDraft = data.steps.map(step => ({
      stage: step.stage, algorithm: step.algorithm, params: cloneJson(step.params)
    }));
    renderPipeline();
    $("pipeline-status").textContent = pipelineActive
      ? "свой pipeline" : `на основе ${data.recipe}`;
  } catch (e) {
    showError(e.message);
    closePipeline();
  }
  $("pipeline-close").focus();
}

async function applyPipeline() {
  $("pipeline-status").textContent = "проверка…";
  showPipelineError("");
  try {
    const data = await api("/api/pipeline", {
      method: "POST", body: JSON.stringify(pipelineBody(collectDraftSteps()))
    });
    pipelineMeta = data.steps;
    pipelineDraft = data.steps.map(step => ({
      stage: step.stage, algorithm: step.algorithm, params: cloneJson(step.params)
    }));
    setPipelineMode(true);
    closePipeline();
    showError("");
  } catch (e) {
    showPipelineError(e.message);
    $("pipeline-status").textContent = "ошибка — проверьте параметры";
  }
}

function resetPipeline() {
  pipelineDraft = null;
  pipelineMeta = null;
  setPipelineMode(false);
  closePipeline();
}

async function scan() {
  showError("");
  const path = $("path").value.trim();
  if (!path) return;
  try {
    const data = await api("/api/scan", {method: "POST", body: JSON.stringify({path})});
    scanned = data.inputs || [];
    renderFiles();
    $("files-wrap").classList.remove("hidden");
  } catch (e) { showError(e.message); }
}

function renderFiles() {
  const tb = $("files");
  tb.innerHTML = "";
  scanned.forEach((f, i) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td><input type="checkbox" data-i="${i}" checked></td>
      <td>${esc(f.name)}</td><td>${esc(f.kind)}</td>
      <td>${(f.size / 1024 / 1024).toFixed(1)} MB</td><td class="muted">${esc(f.path)}</td>`;
    tb.appendChild(tr);
  });
  const blank = $("blank");
  blank.innerHTML = '<option value="">— нет —</option>';
  scanned.forEach((f, i) => {
    const o = document.createElement("option");
    o.value = f.path;
    o.textContent = f.name + (f.blank ? " (похоже на бланк)" : "");
    o.selected = !!f.blank;
    blank.appendChild(o);
  });
}

function selectedPaths() {
  return [...document.querySelectorAll("#files input[type=checkbox]:checked")]
    .map(cb => scanned[Number(cb.dataset.i)]?.path).filter(Boolean);
}

function collectParams() {
  const params = {};
  const add = (id, key) => {
    const v = $(id).value.trim();
    if (v !== "") params[key] = Number(v);
  };
  add("sn", "sn"); add("calib-sn", "calib_sn"); add("max-shift", "max_shift_ppm");
  add("tol-min", "tol_min"); add("tol-max", "tol_max");
  return params;
}

async function startJob() {
  showError("");
  const inputs = selectedPaths();
  if (!inputs.length) return showError("Выберите хотя бы один спектр.");
  const params = collectParams();
  const a = $("group-a").value.trim(), b = $("group-b").value.trim();
  const groups = a && b ? {"A": a, "B": b} : null;
  $("start").disabled = true;
  $("start-status").textContent = "Запуск…";
  try {
    const job = await api("/api/jobs", {method: "POST", body: JSON.stringify({
      inputs, blank: $("blank").value || null, recipe: $("recipe").value,
      groups, params, msconvert: $("job-msconvert").value.trim() || null,
      pipeline: pipelineActive && pipelineDraft ? collectDraftSteps() : null
    })});
    $("start-status").textContent = "Job " + job.job_id;
    selectedJob = job.job_id;
    await refreshJobs();
  } catch (e) {
    showError(e.message);
    $("start-status").textContent = "";
  } finally { $("start").disabled = false; }
}

async function refreshJobs() {
  try {
    const jobs = await api("/api/jobs");
    const tb = $("jobs");
    tb.innerHTML = "";
    if (!jobs.length) {
      tb.innerHTML = '<tr><td colspan="6" class="muted">пока пусто</td></tr>';
      return;
    }
    jobs.forEach(j => {
      const tr = document.createElement("tr");
      const cls = j.status === "running" ? "running" : (j.status === "done" ? "done" : (j.status === "error" ? "error" : ""));
      const label = j.pipeline ? "custom" : j.recipe;
      tr.innerHTML = `<td><code>${esc(j.job_id)}</code></td>
        <td><span class="badge ${cls}">${esc(j.status)}</span></td>
        <td><progress max="100" value="${j.progress}"></progress> ${j.progress}%</td>
        <td>${esc(label)}</td><td class="muted">${esc(j.created)}</td>
        <td>${j.summary?.n_spectra ?? ""}</td>`;
      tr.onclick = () => showResults(j.job_id);
      tb.appendChild(tr);
    });
  } catch (e) { showError(e.message); }
}

function tableHtml(rows, cols) {
  if (!rows || !rows.length) return '<tr><td class="muted">нет данных</td></tr>';
  const head = `<thead><tr>${cols.map(c => `<th>${esc(c)}</th>`).join("")}</tr></thead>`;
  const body = rows.slice(0, 300).map(r =>
    `<tr>${cols.map(c => `<td>${esc(r[c])}</td>`).join("")}</tr>`).join("");
  return head + `<tbody>${body}</tbody>`;
}

async function showResults(id) {
  selectedJob = id;
  showError("");
  try {
    const r = await api(`/api/jobs/${id}/results`);
    $("result-card").classList.remove("hidden");
    $("result-id").textContent = "· " + id;
    $("download").href = `/api/jobs/${id}/download`;
    const j = r.job || {};
    $("summary").innerHTML = `<p><b>Статус:</b> ${esc(j.status)} · <b>Pipeline:</b> ${esc(j.pipeline ? "custom" : j.recipe)} ·
      <b>Спектров:</b> ${esc(j.summary?.n_spectra ?? "—")} · <b>Папка:</b> <code>${esc(j.out_dir)}</code></p>`;
    const qcCols = ["sample", "quality", "final_formulas", "assigned", "iso13C",
                    "calib_n", "calib_rms_ppm", "sigma_strong_ppm", "assign_tol_ppm"];
    $("qc").innerHTML = tableHtml(r.qc, qcCols);
    $("stats").innerHTML = r.statistics?.length
      ? tableHtml(r.statistics, Object.keys(r.statistics[0]))
      : '<tr><td class="muted">статистика не рассчитана (нужны две группы)</td></tr>';
  } catch (e) { showError(e.message); }
}

$("scan").onclick = scan;
$("start").onclick = startJob;
$("browse").onclick = openBrowser;
$("browser-close").onclick = closeBrowser;
$("browser-up").onclick = () => {
  if (browseParent) loadDir(browseParent).catch(e => showError(e.message));
};
$("browser-choose").onclick = () => {
  if (!browsePath) return;
  $("path").value = browsePath;
  closeBrowser();
  scan();
};
$("browser").addEventListener("click", e => {
  if (e.target === $("browser")) closeBrowser();
});
$("pipeline-edit").onclick = openPipeline;
$("pipeline-close").onclick = closePipeline;
$("pipeline-reset").onclick = resetPipeline;
$("pipeline-apply").onclick = applyPipeline;
$("pipeline-modal").addEventListener("click", e => {
  if (e.target === $("pipeline-modal")) closePipeline();
});
document.addEventListener("keydown", e => {
  if (e.key !== "Escape") return;
  if (!$("pipeline-modal").classList.contains("hidden")) closePipeline();
  else if (!$("browser").classList.contains("hidden")) closeBrowser();
});
$("msconvert-save").onclick = () => saveMsconvert($("msconvert-path").value.trim() || null);
$("msconvert-clear").onclick = () => { $("msconvert-path").value = ""; saveMsconvert(null); };
$("msconvert-refresh").onclick = loadSettings;
$("select-all").onclick = () => {
  document.querySelectorAll("#files input[type=checkbox]").forEach(cb => cb.checked = true);
};
$("path").addEventListener("keydown", e => { if (e.key === "Enter") scan(); });

loadConfig();
loadSettings();
refreshJobs();
setInterval(refreshJobs, 3000);
