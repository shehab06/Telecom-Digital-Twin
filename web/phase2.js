/* The four experiment workflows share the pipeline job queue. */
const phase2Studio = (() => {
  const el = id => document.getElementById("p2-" + id);
  const show = (node, visible) => node.classList.toggle("hidden", !visible);
  const numeric = ["batch", "panel", "minutes", "side", "rho", "cost"];
  const help = {
    validation: "Check spatial and buffered road partitions using the prepared scanner data. CPU only.",
    calibration: "Fit transmitters on training rows and inspect bias for hypothetical extra losses of 0–4 dB.",
    scattering: "Vary building and ground scattering independently on a small transmitter panel.",
    gradient: "Compare automatic and numerical derivatives on one transmitter and sweep ground thickness.",
    sweep: "Evaluate selected solver profiles on all transmitters. Fit rows only.",
    search: "Screen solver profiles and compare the shortlist against reference A. Results remain exploratory."
  };
  let current, runs = [], timer, generation = 0;
  async function api(url, body) {
    const res = await fetch(url, body ? {method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify(body)} : {});
    if (!res.ok) throw new Error(await parseErrorMessage(res));
    return res.json();
  }
  function mode() {
    const stage = el("stage").value;
    return stage === "solver" ? el("method").value : stage === "materials" ? el("material").value : stage;
  }
  function settings() {
    const stage = el("stage").value;
    const sweep = mode() === "sweep", custom = sweep && el("set").value === "custom";
    const data = {source:el("source").value, stage, sweep, gradient:mode() === "gradient",
      full:stage === "solver" && el("set").value === "full",
      profiles:custom ? Array.from(el("profiles").selectedOptions, o => o.value) : []};
    for (const key of numeric) if (!el(key).disabled) data[key] = Number(el(key).value);
    return data;
  }
  function configure(preferred = el("source").value) {
    const stage = el("stage").value, task = mode();
    const available = runs.filter(r => stage === "validation" ? r.audit_ready : r.phase2_ready);
    el("source").replaceChildren(...available.map(r => new Option(r.run_name,r.run_name)));
    if (available.some(r => r.run_name === preferred)) el("source").value = preferred;
    el("help").textContent = help[task] + (task === "validation" ? "" :
      " Uses the saved snapshot. The budget starts after fitting and applies between profiles.");
    for (const label of el("controls").querySelectorAll("[data-stages]")) {
      const options = label.dataset.stages.split(" ");
      const enabled = options.includes(stage) || options.includes(task);
      show(label, enabled);
      label.querySelector("input,select").disabled = !enabled;
    }
    el("set").querySelector('[value="custom"]').disabled = task !== "sweep";
    if (task !== "sweep" && el("set").value === "custom") el("set").value = "standard";
    const custom = task === "sweep" && el("set").value === "custom";
    show(el("pick"), custom);
    el("profiles").required = custom;
    el("profiles").disabled = !custom;
    el("start").disabled = !available.length || !current || current.status === "running";
    if (!available.length) el("help").textContent += " No compatible prepared run found.";
  }
  function restore(opts) {
    el("stage").value = opts.stage;
    el("method").value = opts.sweep ? "sweep" : "search";
    el("material").value = opts.gradient ? "gradient" : "scattering";
    for (const key of numeric) if (opts[key] != null) el(key).value = opts[key];
    el("set").value = opts.profiles?.length ? "custom" : opts.full ? "full" : "standard";
    for (const o of el("profiles").options) o.selected = !!opts.profiles?.includes(o.value);
    configure(opts.source);
  }
  function display(job) {
    current = job;
    const busy = job.status === "running", own = !!job.phase2;
    el("controls").disabled = busy;
    el("start").disabled = busy || !el("source").value;
    el("stop").disabled = !busy || !own || job.error === "Stopping job...";
    show(el("pause"), busy && own && ["solver","materials"].includes(job.phase2.stage) && !job.phase2.gradient);
    el("pause").disabled = !!job.error;
    $("btn-pipe-run").disabled = busy;
    show(el("resume"), own && ["paused","cancelled","error"].includes(job.status));
    el("status").textContent = own ? job.run_name + " · " + job.phase2.stage + " · " + job.status +
      (job.error ? " · " + job.error : "") : busy ? "Pipeline busy · " + job.current_stage :
      "Completed studies appear in Results.";
    show(el("log"), own);
    el("log").textContent = own ? job.log_tail.join("\n") : "";
    el("log").scrollTop = el("log").scrollHeight;
  }
  async function poll(id) {
    if (id !== generation) return;
    try {
      const job = await api("/api/area_job_status");
      if (id !== generation) return;
      display(job);
      if (job.status !== "running") return;
    } catch (err) { el("status").textContent = err.message; }
    if (id === generation) timer = setTimeout(() => poll(id), 2200);
  }
  function close() { generation++; clearTimeout(timer); }
  async function launch(opts) {
    close();
    const id = generation;
    el("start").disabled = el("resume").disabled = true;
    try {
      const job = await api("/api/phase2", opts);
      if (id !== generation) return;
      display(job);
      poll(id);
    } catch (err) {
      el("start").disabled = false;
      el("status").textContent = err.message;
    } finally { el("resume").disabled = false; }
  }
  function tab(name) {
    if (name !== "phase2") {
      close();
    } else if (current) {
      close();
      poll(generation);
    }
    for (const [key, body] of Object.entries({standard:"studio-standard-body", phase2:"p2-body", reports:"experiment-results"})) {
      show($(body), name === key);
      $("studio-" + key).classList.toggle("active", name === key);
    }
    if (name === "reports") experimentResults.open();
  }
  for (const name of ["standard","phase2","reports"]) $("studio-" + name).onclick = () => tab(name);
  el("form").onsubmit = e => { e.preventDefault(); launch(settings()); };
  el("resume").onclick = () => { restore(current.phase2); launch(current.phase2); };
  el("stop").onclick = () => api("/api/cancel_job", {}).then(display).catch(e => showToast(e.message));
  el("pause").onclick = () => api("/api/phase2/pause", {}).then(display).catch(e => showToast(e.message));
  for (const k of ["stage","set","method","material"]) el(k).onchange = () => configure();
  async function open(data) {
    close();
    current = null;
    runs = data.runs;
    const id = generation;
    if (!$("experiment-results").classList.contains("hidden")) experimentResults.open();
    try {
      const [index, job] = await Promise.all([api("/api/phase2"), api("/api/area_job_status")]);
      if (id !== generation) return;
      if (!el("profiles").length) for (const [name,p] of Object.entries(index.profiles)) {
        const flags = ["los","specular_reflection","diffuse_reflection","refraction","diffraction","edge_diffraction"];
        const o = new Option(name + " · " + p.samples_per_tx/1e6 + "M · depth " + p.max_depth, name);
        o.title = flags.filter(k => p[k]).join(", ");
        el("profiles").add(o);
      }
      const saved = index.saved || [];
      show(el("saved-label"), saved.length > 0);
      el("saved").replaceChildren(new Option("Choose a study…", ""),
        ...saved.map((s, i) => new Option(s.options.source + " · " + s.options.stage + " · " + s.key.slice(-6), i)));
      el("saved").onchange = () => {
        if (el("saved").value) restore(saved[el("saved").value].options);
        el("saved").value = "";
      };
      if (job.phase2 && job.status === "running") restore(job.phase2);
      else configure(el("source").value || data.active_run);
      display(job);
      if (job.status === "running") poll(id);
    } catch (err) { el("status").textContent = err.message; }
  }
  return {open,close};
})();
