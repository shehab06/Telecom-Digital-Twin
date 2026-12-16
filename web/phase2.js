/* Phase 2 uses the pipeline job queue and the prepared run's saved snapshot. */
const phase2Studio = (() => {
  const el = id => document.getElementById("p2-" + id);
  const show = (node, visible) => node.classList.toggle("hidden", !visible);
  const numeric = ["batch", "panel", "minutes", "trials", "side", "rho", "cost"];
  const help = {
    fit: "Fit on training rows only and compare additional losses of 0–4 dB.",
    pilot: "Compare depths 5 and 3 at 500k rays across all carriers.",
    sensitivity: "Vary building and ground scattering one at a time across eight settings.",
    factorial: "Run each selected profile at its native ray count on all transmitters.",
    matrix: "Check ranking at three ray counts, screen distinct profiles and validate the shortlist.",
    tpe: "Use Optuna to search solver settings after the ranking checks. Validate against A.",
    gradient: "Compare automatic and numerical derivatives on one fit transmitter and sweep ground thickness."
  };
  let timer, current, report, sortKey, descending, generation = 0, reading = 0;
  let follow = false;
  async function api(url, body) {
    const res = await fetch(url, body ? {method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify(body)} : {});
    if (!res.ok) throw new Error(await parseErrorMessage(res));
    return res.json();
  }
  function settings() {
    const stage = el("stage").value;
    const custom = stage === "factorial" && el("set").value === "custom";
    const data = {source:el("source").value, stage,
      full:["factorial","matrix"].includes(stage) && el("set").value === "full",
      profiles:custom ? Array.from(el("profiles").selectedOptions, o => o.value) : []};
    for (const key of numeric) if (!el(key).disabled) data[key] = Number(el(key).value);
    return data;
  }
  function configure() {
    const stage = el("stage").value;
    el("help").textContent = help[stage];
    for (const label of el("controls").querySelectorAll("[data-stages]")) {
      const enabled = label.dataset.stages.split(" ").includes(stage);
      show(label, enabled);
      label.querySelector("input,select").disabled = !enabled;
    }
    el("set").querySelector('[value="custom"]').disabled = stage !== "factorial";
    if (stage !== "factorial" && el("set").value === "custom") el("set").value = "standard";
    const pick = stage === "factorial" && el("set").value === "custom";
    show(el("pick"), pick);
    el("profiles").required = pick;
  }
  function restore(opts) {
    el("source").value = opts.source;
    el("stage").value = opts.stage;
    for (const key of numeric) if (opts[key] != null) el(key).value = opts[key];
    el("set").value = opts.profiles?.length ? "custom" : opts.full ? "full" : "standard";
    for (const o of el("profiles").options) o.selected = !!opts.profiles?.includes(o.value);
    configure();
  }
  function table(rows, columns) {
    const target = el("table");
    target.replaceChildren();
    if (!rows.length) return;
    const keys = Object.keys(columns).filter(k => rows.some(row => row[k] != null && row[k] !== ""));
    const head = target.createTHead().insertRow();
    for (const k of keys) {
      const th = document.createElement("th"), btn = document.createElement("button");
      btn.textContent = columns[k] + (sortKey === k ? (descending ? " ↓" : " ↑") : "");
      btn.onclick = () => {
        descending = sortKey === k ? !descending : false;
        sortKey = k;
        table(rows, columns);
      };
      th.append(btn);
      head.append(th);
    }
    const body = target.createTBody();
    const ordered = [...rows];
    if (keys.includes(sortKey)) ordered.sort((a,b) => {
      const x = a[sortKey], y = b[sortKey];
      const cmp = isFinite(x) && isFinite(y) ? x-y : String(x).localeCompare(String(y));
      return descending ? -cmp : cmp;
    });
    for (const row of ordered) {
      const tr = body.insertRow();
      for (const k of keys) {
        const v = row[k], td = tr.insertCell();
        td.textContent = v == null || v === "" ? "—" : isFinite(v) && !Number.isInteger(+v)
          ? Number(v).toFixed(row.parameter ? 5 : 2) : v;
      }
    }
  }
  function render(data) {
    report = data;
    const entry = data.studies.find(s => s.key === data.key);
    show(el("apply"), !!data.yaml);
    show(el("restore"), !!entry?.settings.stage);
    el("study").replaceChildren(...data.studies.map(s =>
      new Option(s.stage + " · " + new Date(s.modified*1000).toLocaleString() + " · " + s.key.slice(-6), s.key)));
    el("study").value = data.key || "";
    const notes = [];
    if (data.gradient) {
      const g = data.gradient, rows = [];
      notes.push("Cell " + g.cell + " · " + g.observations + " observations");
      for (const [mode, item] of Object.entries(g.modes)) {
        for (const row of item.rows || []) rows.push({...row, mode, large:row.fd[0], small:row.fd[1]});
        for (const row of item.sweep || []) rows.push({...row, mode});
        if (item.reason) notes.push(mode + " unavailable: " + item.reason);
      }
      table(rows, {mode:"Mode",material:"Material",parameter:"Parameter",stage:"Loss",status:"Status",
        ad:"AD",large:"FD 0.01",small:"FD 0.005",thickness_m:"Slab (m)",full_loss:"Full loss"});
    } else {
      const rows = data.rows;
      if (!entry) notes.push("No results yet. Start with the pilot.");
      else if (entry.stage === "fit") notes.push("Training diagnostics · Hypothetical additional loss");
      else {
        const count = rows.filter(r => r.status === "OK").length;
        const opt = entry.settings;
        const total = {pilot:2,sensitivity:8,factorial:opt.profiles?.length || (opt.full ? 188 : 56)}[entry.stage];
        notes.push(count + (total ? " / " + total : "") + " evaluations complete · " +
          rows.filter(r => r.status === "FAILED").length + " failed");
      }
      if (data.rank) notes.push("Rank correlation " + Object.entries(data.rank).map(([n,v]) =>
        (+n/1000) + "k " + (v?.toFixed(2) ?? "—")).join(" · "));
      if (data.decision) notes.push(data.decision.validated_advantage ?
        "Provisional solver " + data.decision.profile : "Reference A retained");
      table(rows, {profile:"Profile",status:"Status",subset:"Split",earfcn:"EARFCN",extra_loss_db:"Loss (dB)",
        building_scattering_coefficient:"Building S",ground_scattering_coefficient:"Ground S",
        mae:"MAE (dB)",rmse:"RMSE",bias:"Bias",r:"R",support:"Support %",seconds:"Time (s)",
        device_peak_mib:"GPU MiB",seed:"Seed",tx:"TX",samples_per_tx:"Rays",max_depth:"Depth",
        loss:"Objective",retries:"Retries",fixed_n:"Fixed rows",retained:"Retained",error:"Error"});
    }
    el("summary").textContent = notes.join(" · ");
  }
  async function refresh(reset=false) {
    const ticket = ++reading;
    const source = el("source").value;
    if (!source) return render({studies:[],rows:[]});
    const params = new URLSearchParams({source, study:reset ? "" : el("study").value});
    const data = await api("/api/phase2?" + params);
    if (ticket !== reading) return;
    if (follow && current?.phase2?.source === source) {
      const match = data.studies.find(s => s.stage === current.phase2.stage);
      if (match && data.key !== match.key) {
        const selected = await api("/api/phase2?" + new URLSearchParams({source,study:match.key}));
        if (ticket === reading) render(selected);
        return;
      }
    }
    render(data);
  }
  function display(job) {
    current = job;
    const busy = job.status === "running", own = !!job.phase2;
    el("controls").disabled = busy;
    el("start").disabled = busy || !el("source").value;
    el("restore").disabled = busy;
    el("stop").disabled = !busy || !own;
    show(el("pause"), busy && own && !["fit","gradient"].includes(job.phase2.stage));
    el("pause").disabled = !!job.error;
    $("btn-pipe-run").disabled = busy;
    show(el("resume"), own && ["paused","cancelled","error"].includes(job.status));
    el("status").textContent = own ? job.run_name + " · " + job.phase2.stage + " · " + job.status +
      (job.error ? " · " + job.error : "") : busy ? "Pipeline busy · " + job.current_stage :
      el("source").value ? "Ready" : "Prepare data and build a scene in a named run first.";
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
      if (job.phase2) await refresh(follow);
      if (job.status !== "running") return;
    } catch (err) { el("status").textContent = err.message; }
    if (id === generation) timer = setTimeout(() => poll(id), 2200);
  }
  function close() { generation++; reading++; clearTimeout(timer); }
  async function launch(opts) {
    close();
    el("start").disabled = true;
    el("resume").disabled = true;
    try {
      const job = await api("/api/phase2", opts);
      follow = true;
      display(job);
      poll(generation);
    } catch (err) {
      el("start").disabled = false;
      el("status").textContent = err.message;
    } finally { el("resume").disabled = false; }
  }
  function tab(active) {
    show(el("body"), active);
    show($("studio-standard-body"), !active);
    $("studio-standard").classList.toggle("active", !active);
    $("studio-phase2").classList.toggle("active", active);
  }
  $("studio-standard").onclick = () => tab(false);
  $("studio-phase2").onclick = () => { tab(true); if (current) { close(); poll(generation); } };
  el("form").onsubmit = e => { e.preventDefault(); launch(settings()); };
  el("resume").onclick = () => { restore(current.phase2); launch(current.phase2); };
  el("stop").onclick = () => api("/api/cancel_job", {}).then(display).catch(e => showToast(e.message));
  el("pause").onclick = () => api("/api/phase2/pause", {}).then(display).catch(e => showToast(e.message));
  el("stage").onchange = el("set").onchange = configure;
  el("study").onchange = el("refresh").onclick = () => {
    follow = false; refresh().catch(e => showToast(e.message));
  };
  el("source").onchange = () => {
    follow = false; render({studies:[],rows:[]}); refresh(true).catch(e => showToast(e.message));
  };
  el("restore").onclick = () => restore(report.studies.find(s => s.key === report.key).settings);
  el("apply").onclick = () => {
    fillStudioFormFromConfig(report.config);
    $("cfg-yaml-text").value = report.yaml;
    $("cfg-save-name").value = "phase2_" + report.key.split("/")[1] + ".yaml";
    $("pipe-run-name").value = "phase2_" + report.key.split("/")[1];
    setStudioTab("yaml");
    tab(false);
  };
  async function open(data) {
    close();
    current = null;
    const id = generation;
    try {
      const [index, job] = await Promise.all([api("/api/phase2"), api("/api/area_job_status")]);
      if (id !== generation) return;
      const runs = data.runs.filter(r => r.run_name !== "default" && r.has_custom_scene);
      const preferred = job.phase2?.source || el("source").value || data.active_run;
      el("source").replaceChildren(...runs.map(r => new Option(r.run_name,r.run_name)));
      if (runs.some(r => r.run_name === preferred)) el("source").value = preferred;
      if (!el("profiles").length) for (const [name,p] of Object.entries(index.profiles)) {
        const flags = ["los","specular_reflection","diffuse_reflection","refraction","diffraction","edge_diffraction"];
        const text = name + " · " + p.samples_per_tx/1e6 + "M · depth " + p.max_depth;
        const o = new Option(text, name);
        o.title = flags.filter(k => p[k]).join(", ");
        el("profiles").add(o);
      }
      follow = !!job.phase2 && job.status === "running";
      if (follow) restore(job.phase2);
      configure();
      display(job);
      await refresh(true);
      if (id === generation && job.status === "running") poll(id);
    } catch (err) { el("status").textContent = err.message; }
  }
  return {open,close};
})();
