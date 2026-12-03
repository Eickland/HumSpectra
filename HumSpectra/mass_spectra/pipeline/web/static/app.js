const $ = (id) => document.getElementById(id);
let scanned = [];
let selectedJob = null;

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

async function startJob() {
  showError("");
  const inputs = selectedPaths();
  if (!inputs.length) return showError("Выберите хотя бы один спектр.");
  const params = {};
  const add = (id, key) => {
    const v = $(id).value.trim();
    if (v !== "") params[key] = Number(v);
  };
  add("sn", "sn"); add("calib-sn", "calib_sn"); add("max-shift", "max_shift_ppm");
  add("tol-min", "tol_min"); add("tol-max", "tol_max");
  const a = $("group-a").value.trim(), b = $("group-b").value.trim();
  const groups = a && b ? {"A": a, "B": b} : null;
  $("start").disabled = true;
  $("start-status").textContent = "Запуск…";
  try {
    const job = await api("/api/jobs", {method: "POST", body: JSON.stringify({
      inputs, blank: $("blank").value || null, recipe: $("recipe").value,
      groups, params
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
      tr.innerHTML = `<td><code>${esc(j.job_id)}</code></td>
        <td><span class="badge ${cls}">${esc(j.status)}</span></td>
        <td><progress max="100" value="${j.progress}"></progress> ${j.progress}%</td>
        <td>${esc(j.recipe)}</td><td class="muted">${esc(j.created)}</td>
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
    $("summary").innerHTML = `<p><b>Статус:</b> ${esc(j.status)} · <b>Рецепт:</b> ${esc(j.recipe)} ·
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
$("select-all").onclick = () => {
  document.querySelectorAll("#files input[type=checkbox]").forEach(cb => cb.checked = true);
};
$("path").addEventListener("keydown", e => { if (e.key === "Enter") scan(); });

loadConfig();
refreshJobs();
setInterval(refreshJobs, 3000);
