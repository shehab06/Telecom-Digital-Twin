/* Shared by Pipeline Studio and the read-only viewer. */
const experimentResults = (() => {
  const root = document.getElementById("experiment-results");
  root.innerHTML = `
    <div class="studio-bar">
      <label>Experiment<select id="p2-study"></select></label>
      <label>Table<select id="p2-dataset"></select></label>
      <label>Filter rows<input id="p2-filter" type="search" placeholder="Profile, seed, EARFCN…"></label>
      <button id="p2-refresh">Refresh</button>
    </div>
    <div class="modal-sub" id="p2-summary" role="status"></div>
    <div class="btn-row" id="p2-downloads"></div>
    <div class="p2-scroll"><table class="mini" id="p2-table"></table></div>
    <details id="p2-figure"><summary>Experiment overview</summary><img alt="Primary result chart"></details>`;
  const el = id => document.getElementById("p2-" + id);
  const labels = {profile:"Profile", setting:"Setting", subset:"Split", seed:"Seed", earfcn:"EARFCN",
    samples_per_tx:"Rays", max_depth:"Depth", mae:"MAE (dB)", rmse:"RMSE (dB)", bias:"Bias (dB)",
    support:"Support %", seconds:"Time (s)", decision:"Decision", status:"Status", device_peak_mib:"GPU MiB"};
  const words = key => key.replaceAll("_", " ").replace(/^./, s => s.toUpperCase());
  const missing = v => v == null || !String(v).trim() || /^(nan|null|[-+]?inf(inity)?)$/i.test(v);
  const numeric = v => !missing(v) && Number.isFinite(Number(v));
  let studies = [], rows = [], sortKey, descending, ticket = 0;
  function compare(a, b) {
    const x = a[sortKey], y = b[sortKey];
    if (missing(x) || missing(y)) return Number(missing(x)) - Number(missing(y));
    const cmp = numeric(x) && numeric(y) ? x-y : x.localeCompare(y, undefined, {numeric:true});
    return descending ? -cmp : cmp;
  }
  function render() {
    const table = el("table");
    table.replaceChildren();
    if (!rows.length) return;
    const keys = [...new Set([...Object.keys(labels), ...Object.keys(rows[0])])]
      .filter(k => rows.some(row => !missing(row[k])));
    const head = table.createTHead().insertRow();
    for (const k of keys) {
      const th = document.createElement("th"), btn = document.createElement("button");
      const label = k === "status" && keys.includes("profile") ? "Execution" : labels[k] || words(k);
      btn.textContent = label + (sortKey === k ? (descending ? " ↓" : " ↑") : "");
      btn.onclick = () => {
        descending = sortKey === k && !descending;
        sortKey = k;
        render();
      };
      th.append(btn);
      head.append(th);
    }
    const query = el("filter").value.toLowerCase().trim();
    const visible = rows.filter(row => Object.values(row).some(v => v.toLowerCase().includes(query)));
    if (sortKey) visible.sort(compare);
    table.createCaption().textContent = visible.length + " of " + rows.length + " rows";
    const body = table.createTBody();
    for (const row of visible) {
      const tr = body.insertRow();
      for (const k of keys) {
        const v = row[k], cell = tr.insertCell();
        cell.textContent = missing(v) ? "—" : numeric(v) && !Number.isInteger(+v)
          ? Number(v).toFixed(row.parameter ? 5 : 2) : v;
        cell.title = v;
      }
    }
  }
  async function get(params) {
    const res = await fetch("/api/phase2?" + new URLSearchParams(params), {cache:"no-store"});
    if (!res.ok) throw new Error("Report unavailable. Refresh after the experiment finishes.");
    return res.json();
  }
  async function load(changeStudy) {
    const id = ++ticket;
    const study = el("study").value, entry = studies.find(s => s.key === study);
    const figure = el("figure");
    figure.hidden = true;
    el("downloads").replaceChildren();
    rows = [];
    sortKey = null;
    el("filter").value = "";
    render();
    if (changeStudy) el("dataset").replaceChildren(...(entry?.tables || []).map(k => new Option(words(k), k)));
    if (!entry) {
      el("summary").textContent = "No completed reports yet.";
      return;
    }
    const table = el("dataset").value;
    el("summary").textContent = "Loading…";
    try {
      const data = await get({study, table});
      if (id !== ticket) return;
      rows = data.rows;
      const url = file => "/api/phase2/file?" + new URLSearchParams({study, file});
      el("summary").textContent = entry.context;
      for (const [name, file] of [["Download table", table+".csv"], ["Report", "report.md"],
                                 ["Plot", "plots/overview.png"], ["Settings", "configs/settings.json"],
                                 ["Configuration", "configs/source.yaml"]]) {
        const link = document.createElement("a");
        link.href = url(file);
        link.download = file.split("/").pop();
        link.textContent = name;
        el("downloads").append(link);
      }
      figure.hidden = false;
      figure.querySelector("img").src = url("plots/overview.png");
      render();
    } catch (err) { if (id === ticket) el("summary").textContent = err.message; }
  }
  async function open() {
    const id = ++ticket;
    try {
      const index = await get({});
      if (id !== ticket) return;
      studies = index.studies;
      const previous = el("study").value;
      el("study").replaceChildren(...studies.map(s =>
        new Option(s.title + (s.modified ? " · " + new Date(s.modified*1000).toLocaleString() : " · Archive"), s.key)));
      if (studies.some(s => s.key === previous)) el("study").value = previous;
      await load(true);
    } catch (err) { if (id === ticket) el("summary").textContent = err.message; }
  }
  el("refresh").onclick = open;
  el("study").onchange = () => load(true);
  el("dataset").onchange = () => load(false);
  el("filter").oninput = render;
  return {open};
})();
