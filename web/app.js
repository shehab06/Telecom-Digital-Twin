/* Interactive 3D WebGL Digital Twin + Dynamic Multi-Band What-If Client */

const state = {
  appState: null,
  geometry: null,
  viennaOverview: null,
  areaPollTimer: null,
  queuedEdits: [],
  selectedEnb: null,
  selectedAz: null,
  scene: null,
  camera: null,
  renderer: null,
  controls: null,
  terrainMesh: null,
  buildingsMesh: null,
  towerGroup: null,
  sectorGroup: null,
  pickables: [],
  raycaster: new THREE.Raycaster(),
  mouseDownPos: { x: 0, y: 0 },
  renderPaused: false,
  renderQueued: false,
};

function requestRender() {
  if (state.renderPaused || state.renderQueued || !state.renderer || !state.scene || !state.camera) {
    return;
  }
  state.renderQueued = true;
  requestAnimationFrame(() => {
    state.renderQueued = false;
    if (state.renderPaused || !state.renderer || !state.scene || !state.camera) {
      return;
    }
    state.controls.update();
    state.renderer.render(state.scene, state.camera);
  });
}

const texLoader = new THREE.TextureLoader();

function $(id) {
  return document.getElementById(id);
}

function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.add("show");
  setTimeout(() => el.classList.remove("show"), 4200);
}

function setLoading(active, subText = "Updating radio map") {
  $("loading-sub").textContent = subText;
  $("loading-mask").classList.toggle("active", active);
}

function b64ToFloat32(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

function b64ToUint32(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Uint32Array(bytes.buffer);
}

/* ---------------- Three.js Scene Setup ---------------- */

function initThree() {
  const container = $("canvas-container");
  const w = container.clientWidth || 800;
  const h = container.clientHeight || 600;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x070a10);

  const camera = new THREE.PerspectiveCamera(48, w / h, 5, 12000);
  camera.up.set(0, 0, 1);
  camera.position.set(0, -1650, 1350);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setSize(w, h);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  container.appendChild(renderer.domElement);

  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = false;
  controls.maxPolarAngle = Math.PI / 2 - 0.03;
  controls.target.set(0, 0, 0);
  controls.addEventListener("change", requestRender);

  scene.add(new THREE.AmbientLight(0xffffff, 0.78));
  const sun = new THREE.DirectionalLight(0xfff4e0, 0.9);
  sun.position.set(600, -900, 1600);
  scene.add(sun);

  const towerGroup = new THREE.Group();
  const sectorGroup = new THREE.Group();
  scene.add(towerGroup);
  scene.add(sectorGroup);

  state.scene = scene;
  state.camera = camera;
  state.renderer = renderer;
  state.controls = controls;
  state.towerGroup = towerGroup;
  state.sectorGroup = sectorGroup;

  window.addEventListener("resize", () => {
    const cw = container.clientWidth;
    const ch = container.clientHeight;
    if (cw > 0 && ch > 0) {
      camera.aspect = cw / ch;
      camera.updateProjectionMatrix();
      renderer.setSize(cw, ch);
      requestRender();
    }
  });

  renderer.domElement.addEventListener("pointerdown", (e) => {
    state.mouseDownPos = { x: e.clientX, y: e.clientY };
  });
  renderer.domElement.addEventListener("pointerup", (e) => {
    const dx = e.clientX - state.mouseDownPos.x;
    const dy = e.clientY - state.mouseDownPos.y;
    if (Math.hypot(dx, dy) < 5) {
      handleSceneClick(e);
    }
  });

  requestRender();
}

function buildGeometryMeshes(geomData) {
  if (state.terrainMesh) {
    state.scene.remove(state.terrainMesh);
    state.terrainMesh.geometry.dispose();
    if (state.terrainMesh.material.map) state.terrainMesh.material.map.dispose();
    state.terrainMesh.material.dispose();
    state.terrainMesh = null;
  }
  if (state.buildingsMesh) {
    state.scene.remove(state.buildingsMesh);
    state.buildingsMesh.geometry.dispose();
    state.buildingsMesh.material.dispose();
    state.buildingsMesh = null;
  }

  const { terrain, buildings } = geomData;
  const scale = Math.max(1.0, terrain.size_m / 2000.0);
  if (state.camera) {
    state.camera.far = Math.max(12000, terrain.size_m * 6);
    state.camera.updateProjectionMatrix();
    state.camera.position.set(0, -1650 * scale, 1350 * scale);
    state.controls.target.set(0, 0, 0);
    state.controls.update();
  }

  const zArr = b64ToFloat32(terrain.z_b64);

  const tGeo = new THREE.PlaneGeometry(
    terrain.size_m,
    terrain.size_m,
    terrain.nx - 1,
    terrain.ny - 1
  );
  const posAttr = tGeo.attributes.position;
  for (let i = 0; i < posAttr.count; i++) {
    posAttr.setZ(i, zArr[i]);
  }
  posAttr.needsUpdate = true;
  tGeo.computeVertexNormals();

  const tMat = new THREE.MeshLambertMaterial({
    color: 0xffffff,
    side: THREE.DoubleSide,
  });
  const tMesh = new THREE.Mesh(tGeo, tMat);
  state.scene.add(tMesh);
  state.terrainMesh = tMesh;

  const bPos = b64ToFloat32(buildings.positions_b64);
  const bIdx = b64ToUint32(buildings.indices_b64);
  const bGeo = new THREE.BufferGeometry();
  bGeo.setAttribute("position", new THREE.BufferAttribute(bPos, 3));
  bGeo.setIndex(new THREE.BufferAttribute(bIdx, 1));
  bGeo.computeVertexNormals();

  const bMat = new THREE.MeshStandardMaterial({
    color: 0x6c829e,
    roughness: 0.72,
    metalness: 0.08,
    transparent: true,
    opacity: parseFloat($("sl-bldg-opacity").value),
  });
  const bMesh = new THREE.Mesh(bGeo, bMat);
  state.scene.add(bMesh);
  state.buildingsMesh = bMesh;
  requestRender();
}

function clearGroup(grp) {
  while (grp.children.length > 0) {
    const child = grp.children[0];
    grp.remove(child);
    if (child.geometry) child.geometry.dispose();
    if (child.material) child.material.dispose();
  }
}

function rebuildNetworkActors() {
  if (!state.appState) return;
  clearGroup(state.towerGroup);
  clearGroup(state.sectorGroup);
  state.pickables = [];

  const { towers, cells } = state.appState;

  // 2 km interior towers
  towers
    .filter((t) => t.in_2km)
    .forEach((t) => {
      const isSelected = state.selectedEnb === t.enb_id;
      const mastGeo = new THREE.CylinderGeometry(3, 4.5, t.height_max_m, 8);
      const mastMat = new THREE.MeshStandardMaterial({
        color: isSelected ? 0x22c55e : 0xe879f9,
        metalness: 0.5,
        roughness: 0.3,
      });
      const mast = new THREE.Mesh(mastGeo, mastMat);
      mast.position.set(t.local_x, t.local_y, t.terrain_z + t.height_max_m / 2);
      mast.rotation.x = Math.PI / 2;
      mast.userData = { kind: "tower", enb_id: t.enb_id };
      state.towerGroup.add(mast);
      state.pickables.push(mast);

      const cap = new THREE.Mesh(
        new THREE.SphereGeometry(7.5, 14, 14),
        new THREE.MeshBasicMaterial({ color: isSelected ? 0x4ade80 : 0xfacc15 })
      );
      cap.position.set(t.local_x, t.local_y, t.terrain_z + t.height_max_m + 2);
      cap.userData = { kind: "tower", enb_id: t.enb_id };
      state.towerGroup.add(cap);
      state.pickables.push(cap);
    });

  // Deduplicate physical sectors inside 2 km for clean wedge display
  const secMap = new Map();
  cells
    .filter((c) => c.in_2km)
    .forEach((c) => {
      const key = `${c.enb_id}_${Math.round(c.base_azimuth_deg)}`;
      if (!secMap.has(key)) {
        secMap.set(key, {
          enb_id: c.enb_id,
          base_az: c.base_azimuth_deg,
          az: c.azimuth_deg,
          tilt: c.total_tilt_deg,
          x: c.local_x,
          y: c.local_y,
          z: c.tx_z_m,
          enabled: c.enabled,
          modified: c.modified,
        });
      } else {
        const entry = secMap.get(key);
        entry.enabled = entry.enabled || c.enabled;
        entry.modified = entry.modified || c.modified;
      }
    });

  const beamRad = (65 * Math.PI) / 180;
  const wedgeRadius = 85;
  secMap.forEach((s) => {
    const shape = new THREE.Shape();
    shape.moveTo(0, 0);
    shape.absarc(0, 0, wedgeRadius, -beamRad / 2, beamRad / 2, false);
    shape.lineTo(0, 0);

    const isSelected =
      state.selectedEnb === s.enb_id &&
      state.selectedAz !== null &&
      Math.abs(s.base_az - state.selectedAz) <= 1.0;

    let color = 0xff4081;
    let opacity = 0.52;
    if (!s.enabled) {
      color = 0x64748b;
      opacity = 0.25;
    } else if (isSelected) {
      color = 0x22c55e;
      opacity = 0.78;
    } else if (s.modified) {
      color = 0x00bcd4;
      opacity = 0.72;
    }

    const wedge = new THREE.Mesh(
      new THREE.ShapeGeometry(shape, 14),
      new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity,
        side: THREE.DoubleSide,
        depthWrite: false,
      })
    );
    wedge.position.set(s.x, s.y, s.z);
    // Compass azimuth -> CCW from +x, and positive pitch tilts +x downward (-z)
    wedge.rotation.order = "ZYX";
    wedge.rotation.set(0, (s.tilt * Math.PI) / 180, ((90 - s.az) * Math.PI) / 180);
    wedge.userData = { kind: "sector", enb_id: s.enb_id, base_az: s.base_az, cur_az: s.az };
    state.sectorGroup.add(wedge);
    state.pickables.push(wedge);
  });

  state.sectorGroup.visible = $("chk-sectors").checked;
  requestRender();
}

function handleSceneClick(event) {
  if (!state.pickables.length) return;
  const rect = state.renderer.domElement.getBoundingClientRect();
  const mouse = new THREE.Vector2(
    ((event.clientX - rect.left) / rect.width) * 2 - 1,
    -((event.clientY - rect.top) / rect.height) * 2 + 1
  );
  state.raycaster.setFromCamera(mouse, state.camera);
  const hits = state.raycaster.intersectObjects(state.pickables, false);
  if (!hits.length) return;

  const info = hits[0].object.userData;
  state.selectedEnb = info.enb_id;
  if (info.kind === "sector") {
    state.selectedAz = info.base_az;
    $("edit-scope").value = "sector";
  } else {
    state.selectedAz = null;
    $("edit-scope").value = "enb";
  }
  $("edit-enb").value = String(info.enb_id);
  refreshAzimuthDropdown();
  refreshScopeInputs();
  if (info.kind === "sector") {
    $("edit-azimuth").value = String(info.base_az);
  }
  $("selection-pill").textContent =
    info.kind === "sector"
      ? `Selected eNB ${info.enb_id} | Sector Az ${info.cur_az.toFixed(1)}°`
      : `Selected Tower eNB ${info.enb_id}`;
  rebuildNetworkActors();
}

/* ---------------- Heatmap & Legend ---------------- */

function updateLegend(metric, view) {
  const bar = $("legend-bar");
  const title = $("legend-title");
  const labels = $("legend-labels");

  if (view === "delta") {
    title.textContent = `Delta ${metric.toUpperCase()} (What-If − Baseline)`;
    bar.style.background = "linear-gradient(to right, #a50026, #f46d43, #ffffbf, #66bd63, #006837)";
    labels.innerHTML =
      metric === "rsrp"
        ? "<span>-8 dB</span><span>0 dB</span><span>+8 dB</span>"
        : "<span>-8 dB</span><span>0 dB</span><span>+8 dB</span>";
  } else if (metric === "sinr") {
    title.textContent = `Co-Channel SINR (${view === "whatif" ? "What-If" : "Baseline"})`;
    bar.style.background = "linear-gradient(to right, #3b4cc0, #9abbff, #dddcdc, #f4987a, #b40426)";
    labels.innerHTML = "<span>-5 dB</span><span>+10 dB</span><span>+25 dB</span>";
  } else {
    title.textContent = `RSRP (${view === "whatif" ? "What-If" : "Baseline"})`;
    bar.style.background =
      "linear-gradient(to right, #30123b, #4686fb, #1ae4b6, #a2fc3c, #faba39, #e4460a, #7a0403)";
    labels.innerHTML = "<span>-115 dBm</span><span>-85 dBm</span><span>-55 dBm</span>";
  }
}

function refreshHeatmap() {
  if (!state.terrainMesh) return;
  const metric = $("view-metric").value;
  const view = $("view-mode").value;
  const earfcn = $("view-earfcn").value;
  updateLegend(metric, view);

  const url = `/api/heatmap?metric=${metric}&view=${view}&earfcn=${earfcn}&t=${Date.now()}`;
  texLoader.load(url, (tex) => {
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    const oldMap = state.terrainMesh.material.map;
    state.terrainMesh.material.map = tex;
    state.terrainMesh.material.needsUpdate = true;
    if (oldMap) oldMap.dispose();
    requestRender();
  });
}

/* ---------------- UI Population & Telemetry ---------------- */

function populateSelectors(data) {
  const runSel = $("run-select");
  if (runSel && Array.isArray(data.available_runs)) {
    runSel.innerHTML = "";
    data.available_runs
      .filter((r) => r.has_baseline || r.has_calibrated || r.run_name === data.run_name)
      .forEach((r) => {
        const opt = document.createElement("option");
        opt.value = r.run_name;
        opt.textContent = `${r.run_name} (${r.eval_km}km)`;
        if (r.run_name === data.run_name) opt.selected = true;
        runSel.appendChild(opt);
      });
  }

  if (data.domain && $("kpi-title")) {
    $("kpi-title").textContent = `Outdoor ${data.domain.eval_km} km KPIs`;
  }

  const baseSel = $("base-source");
  baseSel.innerHTML = "";
  data.available_sources.forEach((s) => {
    const opt = document.createElement("option");
    opt.value = s;
    opt.textContent = s === "calibrated" ? "Mentor-Calibrated" : "Raw Baseline";
    if (s === data.base_source) opt.selected = true;
    baseSel.appendChild(opt);
  });

  const filterSel = $("edit-earfcn-filter");
  const viewSel = $("view-earfcn");
  const prevFilter = filterSel.value;
  const prevView = viewSel.value;
  filterSel.innerHTML = '<option value="all">All Carriers</option>';
  viewSel.innerHTML = '<option value="all">All Bands (Composite)</option>';
  data.earfcns.forEach((e) => {
    const label = `${e.earfcn} (${e.band_name} ${e.freq_mhz.toFixed(1)} MHz)`;
    const o1 = document.createElement("option");
    o1.value = String(e.earfcn);
    o1.textContent = label;
    filterSel.appendChild(o1);

    const o2 = document.createElement("option");
    o2.value = String(e.earfcn);
    o2.textContent = label;
    viewSel.appendChild(o2);
  });
  if ([...filterSel.options].some((o) => o.value === prevFilter)) filterSel.value = prevFilter;
  if ([...viewSel.options].some((o) => o.value === prevView)) viewSel.value = prevView;

  const enbSel = $("edit-enb");
  const prevEnb = enbSel.value;
  enbSel.innerHTML = "";
  data.towers.forEach((t) => {
    const opt = document.createElement("option");
    opt.value = String(t.enb_id);
    opt.textContent = `eNB ${t.enb_id}${t.in_2km ? " (Eval)" : " (Guard)"}`;
    enbSel.appendChild(opt);
  });
  if (prevEnb && [...enbSel.options].some((o) => o.value === prevEnb)) {
    enbSel.value = prevEnb;
  } else if (data.towers.some((t) => t.enb_id === 416)) {
    enbSel.value = "416";
  } else if (enbSel.options.length > 0) {
    enbSel.selectedIndex = 0;
  }

  const cellSel = $("edit-cell");
  cellSel.innerHTML = "";
  data.cells.forEach((c) => {
    const opt = document.createElement("option");
    opt.value = String(c.cell_id);
    opt.textContent = `CID ${c.cell_id} (eNB ${c.enb_id}, EARFCN ${c.earfcn}, Az ${c.base_azimuth_deg}°)`;
    cellSel.appendChild(opt);
  });

  refreshAzimuthDropdown();
  refreshScopeInputs();
}

function refreshAzimuthDropdown() {
  if (!state.appState) return;
  const enbId = parseInt($("edit-enb").value, 10);
  const azSel = $("edit-azimuth");
  const prev = azSel.value;
  const azs = [
    ...new Set(
      state.appState.cells
        .filter((c) => c.enb_id === enbId)
        .map((c) => c.base_azimuth_deg)
    ),
  ].sort((a, b) => a - b);

  azSel.innerHTML = "";
  azs.forEach((az) => {
    const opt = document.createElement("option");
    opt.value = String(az);
    opt.textContent = `${az.toFixed(1)}°`;
    azSel.appendChild(opt);
  });
  if (prev && [...azSel.options].some((o) => o.value === prev)) azSel.value = prev;
}

function refreshScopeInputs() {
  const scope = $("edit-scope").value;
  $("scope-enb-wrap").classList.toggle("hidden", !["sector", "enb"].includes(scope));
  $("scope-az-wrap").classList.toggle("hidden", scope !== "sector");
  $("scope-cell-wrap").classList.toggle("hidden", scope !== "cell");
  $("scope-zone-wrap").classList.toggle("hidden", scope !== "zone");
  $("edit-earfcn-filter").disabled = scope === "cell";
}

function renderTelemetry(data) {
  const fmtNum = (val, digits = 2, suffix = "") =>
    val === null || val === undefined || !Number.isFinite(val) ? "N/A" : `${val.toFixed(digits)}${suffix}`;

  const runPrefix = data.run_name && data.run_name !== "default" ? `[${data.run_name}] ` : "";
  if (data.validation_summary && data.validation_summary.tier1) {
    const t1 = data.validation_summary.tier1;
    $("val-badge").textContent = `${runPrefix}${data.base_source.toUpperCase()} | Tier-1 MAE ${fmtNum(t1.mae_db, 2, " dB")} | R=${fmtNum(t1.correlation, 3)}`;
  } else {
    $("val-badge").textContent = `${runPrefix}${data.base_source.toUpperCase()} (${data.cells.length} cells)`;
  }

  const execBanner = $("exec-banner");
  const warnEl = $("bounds-warning");
  if (data.execution) {
    const ex = data.execution;
    const isGpu = ex.mode === "selective_gpu_retrace";
    execBanner.className = `exec-banner ${isGpu ? "gpu" : "instant"}`;
    execBanner.innerHTML = isGpu
      ? `<b>Selective GPU Re-Trace:</b> ${ex.retrace_cells_count} cell(s) in ${ex.total_runtime_s.toFixed(2)}s`
      : `<b>Instant Recompute:</b> ${data.edit_report.modified_cells_count} modified cell(s) in ${(ex.total_runtime_s * 1000).toFixed(0)} ms`;

    const warns = data.edit_report.bounds_exceeded_warnings || [];
    if (warns.length > 0) {
      warnEl.classList.remove("hidden");
      warnEl.textContent = `${warns.length} cell(s) ${data.scenario.enforce_mentor_bounds ? "clipped to" : "exceeded"} mentor bounds (±2m, ±25°, ±2 dBm, ±2°).`;
    } else {
      warnEl.classList.add("hidden");
    }
  } else {
    execBanner.className = "exec-banner";
    execBanner.innerHTML = "Showing baseline network state. Queue edits and click <b>Run What-If</b>.";
    warnEl.classList.add("hidden");
  }

  // KPI cards
  const bs = data.baseline_stats;
  const ws = data.whatif_stats || bs;
  const ds = data.delta_stats || {};
  const cards = [
    ["Outdoor Hit %", fmtNum(ws.outdoor_hit_pct, 1, "%"), ds.outdoor_hit_pct, " pts"],
    ["Median RSRP", fmtNum(ws.rsrp_median_dbm, 2, " dBm"), ds.rsrp_median_dbm, " dB"],
    ["Mean RSRP", fmtNum(ws.rsrp_mean_dbm, 2, " dBm"), ds.rsrp_mean_dbm, " dB"],
    ["RSRP >= -95 dBm", fmtNum(ws.pct_rsrp_ge_neg95, 1, "%"), ds.pct_rsrp_ge_neg95, " pts"],
    ["Mean SINR", fmtNum(ws.sinr_mean_db, 2, " dB"), ds.sinr_mean_db, " dB"],
    ["SINR >= 10 dB", fmtNum(ws.pct_sinr_ge_10db, 1, "%"), ds.pct_sinr_ge_10db, " pts"],
  ];

  $("kpi-grid").innerHTML = cards
    .map(([label, val, dVal, unit]) => {
      let dHtml = '<div class="kpi-delta delta-neu">—</div>';
      if (dVal !== undefined && dVal !== null && Number.isFinite(dVal)) {
        const cls = dVal > 0.01 ? "delta-pos" : dVal < -0.01 ? "delta-neg" : "delta-neu";
        const sign = dVal >= 0 ? "+" : "";
        dHtml = `<div class="kpi-delta ${cls}">${sign}${dVal.toFixed(2)}${unit}</div>`;
      }
      return `<div class="kpi-box"><div class="kpi-label">${label}</div><div class="kpi-value">${val}</div>${dHtml}</div>`;
    })
    .join("");

  // Per-EARFCN table
  const earfcnTbody = $("earfcn-tbody");
  earfcnTbody.innerHTML = data.earfcns
    .map((e) => {
      const key = String(e.earfcn);
      const st = data.per_earfcn_deltas ? data.per_earfcn_deltas[key].whatif : data.per_earfcn_stats[key];
      const dl = data.per_earfcn_deltas ? data.per_earfcn_deltas[key].delta : null;
      const drStr =
        dl && Number.isFinite(dl.rsrp_median_dbm)
          ? ` (${dl.rsrp_median_dbm >= 0 ? "+" : ""}${dl.rsrp_median_dbm.toFixed(2)})`
          : "";
      const dsStr =
        dl && Number.isFinite(dl.sinr_mean_db)
          ? ` (${dl.sinr_mean_db >= 0 ? "+" : ""}${dl.sinr_mean_db.toFixed(2)})`
          : "";
      return `<tr>
        <td><b>${e.earfcn}</b> ${e.band_name}</td>
        <td>${fmtNum(st.rsrp_median_dbm, 1)}${drStr}</td>
        <td>${fmtNum(st.sinr_mean_db, 1)}${dsStr}</td>
        <td>${fmtNum(st.outdoor_hit_pct, 1, "%")}</td>
      </tr>`;
    })
    .join("");

  // Neighbor-cell impact table
  const nbTbody = $("neighbor-tbody");
  if (!data.neighbor_impact || data.neighbor_impact.length === 0) {
    nbTbody.innerHTML =
      '<tr><td colspan="4" style="text-align:center;color:var(--muted)">Run What-If to evaluate neighbor impact</td></tr>';
  } else {
    const sorted = [...data.neighbor_impact].sort(
      (a, b) => a.mean_delta_sinr_db - b.mean_delta_sinr_db
    );
    nbTbody.innerHTML = sorted
      .map((r) => {
        const tag = r.is_modified_enb
          ? '<span class="tag-mod">MOD</span>'
          : r.degradation_flag
          ? '<span class="tag-deg">DEGRADED</span>'
          : '<span style="color:var(--muted)">OK</span>';
        const clsS = r.mean_delta_sinr_db < -0.5 ? "delta-neg" : r.mean_delta_sinr_db > 0.2 ? "delta-pos" : "";
        return `<tr>
          <td>eNB ${r.enb_id}</td>
          <td>${r.mean_delta_rsrp_db >= 0 ? "+" : ""}${r.mean_delta_rsrp_db.toFixed(2)}</td>
          <td class="${clsS}">${r.mean_delta_sinr_db >= 0 ? "+" : ""}${r.mean_delta_sinr_db.toFixed(2)}</td>
          <td>${tag}</td>
        </tr>`;
      })
      .join("");
  }
}

/* ---------------- Edit Queue & API Actions ---------------- */

function renderQueuedEdits() {
  $("edits-count").textContent = String(state.queuedEdits.length);
  const list = $("edits-list");
  if (state.queuedEdits.length === 0) {
    list.innerHTML =
      '<div style="color:var(--muted);font-size:11.5px;">No edits queued yet. Click a tower/sector in 3D or compose an edit above.</div>';
    return;
  }

  list.innerHTML = state.queuedEdits
    .map((ed, idx) => {
      let target = ed.scope.toUpperCase();
      if (ed.scope === "sector") target = `eNB ${ed.enb_id} Az ${ed.azimuth_deg}°`;
      else if (ed.scope === "enb") target = `eNB ${ed.enb_id}`;
      else if (ed.scope === "cell") target = `Cell ${ed.cell_id}`;
      else if (ed.scope === "zone") target = `Zone ${ed.r_min_m}-${ed.r_max_m}m`;
      if (ed.earfcn) target += ` [EARFCN ${ed.earfcn}]`;

      const parts = [];
      if (ed.delta_rs_power_dbm) parts.push(`Pwr ${ed.delta_rs_power_dbm > 0 ? "+" : ""}${ed.delta_rs_power_dbm} dB`);
      if (ed.delta_electrical_tilt_deg) parts.push(`ET ${ed.delta_electrical_tilt_deg > 0 ? "+" : ""}${ed.delta_electrical_tilt_deg}°`);
      if (ed.delta_mechanical_tilt_deg) parts.push(`MT ${ed.delta_mechanical_tilt_deg > 0 ? "+" : ""}${ed.delta_mechanical_tilt_deg}°`);
      if (ed.delta_azimuth_deg) parts.push(`Az ${ed.delta_azimuth_deg > 0 ? "+" : ""}${ed.delta_azimuth_deg}°`);
      if (ed.delta_height_m) parts.push(`H ${ed.delta_height_m > 0 ? "+" : ""}${ed.delta_height_m}m`);
      if (ed.enabled !== undefined) parts.push(ed.enabled ? "ENABLE" : "DISABLE");

      return `<div class="edit-chip">
        <div><b>${target}</b><br/><span style="color:var(--muted)">${parts.join(", ")}</span></div>
        <button type="button" onclick="removeEdit(${idx})">×</button>
      </div>`;
    })
    .join("");
}

window.removeEdit = function (idx) {
  state.queuedEdits.splice(idx, 1);
  renderQueuedEdits();
};

function zeroSliders() {
  $("sl-power").value = 0;
  $("sl-etilt").value = 0;
  $("sl-mtilt").value = 0;
  $("sl-az").value = 0;
  $("sl-height").value = 0;
  $("edit-enabled").value = "keep";
  updateSliderLabels();
}

function updateSliderLabels() {
  const p = parseFloat($("sl-power").value);
  const et = parseFloat($("sl-etilt").value);
  const mt = parseFloat($("sl-mtilt").value);
  const az = parseFloat($("sl-az").value);
  const h = parseFloat($("sl-height").value);
  $("val-power").textContent = `${p >= 0 ? "+" : ""}${p.toFixed(1)} dB`;
  $("val-etilt").textContent = `${et >= 0 ? "+" : ""}${et.toFixed(1)}°`;
  $("val-mtilt").textContent = `${mt >= 0 ? "+" : ""}${mt.toFixed(1)}°`;
  $("val-az").textContent = `${az >= 0 ? "+" : ""}${az.toFixed(0)}°`;
  $("val-height").textContent = `${h >= 0 ? "+" : ""}${h.toFixed(1)} m`;
}

function addCurrentEdit() {
  const scope = $("edit-scope").value;
  const earfcnFilter = $("edit-earfcn-filter").value;
  const edit = { scope };

  if (scope === "sector") {
    edit.enb_id = parseInt($("edit-enb").value, 10);
    edit.azimuth_deg = parseFloat($("edit-azimuth").value);
    if (!Number.isFinite(edit.enb_id) || !Number.isFinite(edit.azimuth_deg)) {
      showToast("Select a valid Tower (eNB) and Sector Azimuth.");
      return;
    }
  } else if (scope === "enb") {
    edit.enb_id = parseInt($("edit-enb").value, 10);
    if (!Number.isFinite(edit.enb_id)) {
      showToast("Select a valid Tower (eNB).");
      return;
    }
  } else if (scope === "cell") {
    edit.cell_id = parseInt($("edit-cell").value, 10);
    if (!Number.isFinite(edit.cell_id)) {
      showToast("Select a valid Cell ID.");
      return;
    }
  } else if (scope === "earfcn") {
    if (earfcnFilter === "all") {
      showToast("Pick a specific EARFCN in EARFCN Filter for Carrier scope.");
      return;
    }
    edit.earfcn = parseInt(earfcnFilter, 10);
  } else if (scope === "zone") {
    edit.r_min_m = parseFloat($("zone-rmin").value) || 0;
    edit.r_max_m = parseFloat($("zone-rmax").value) || 2000;
  }

  if (scope !== "cell" && scope !== "earfcn" && earfcnFilter !== "all") {
    edit.earfcn = parseInt(earfcnFilter, 10);
  }

  const dp = parseFloat($("sl-power").value);
  const det = parseFloat($("sl-etilt").value);
  const dmt = parseFloat($("sl-mtilt").value);
  const daz = parseFloat($("sl-az").value);
  const dh = parseFloat($("sl-height").value);
  const en = $("edit-enabled").value;

  if (dp !== 0) edit.delta_rs_power_dbm = dp;
  if (det !== 0) edit.delta_electrical_tilt_deg = det;
  if (dmt !== 0) edit.delta_mechanical_tilt_deg = dmt;
  if (daz !== 0) edit.delta_azimuth_deg = daz;
  if (dh !== 0) edit.delta_height_m = dh;
  if (en === "true") edit.enabled = true;
  if (en === "false") edit.enabled = false;

  if (
    dp === 0 &&
    det === 0 &&
    dmt === 0 &&
    daz === 0 &&
    dh === 0 &&
    en === "keep"
  ) {
    showToast("Adjust at least one parameter or state before queuing.");
    return;
  }

  state.queuedEdits.push(edit);
  renderQueuedEdits();
  zeroSliders();
}

async function parseErrorMessage(resp) {
  const txt = await resp.text();
  try {
    const parsed = JSON.parse(txt);
    if (parsed && parsed.detail) return String(parsed.detail);
  } catch (_) {}
  return txt || `HTTP ${resp.status}`;
}

async function runWhatIf() {
  if (state.queuedEdits.length === 0) {
    showToast("Queue at least one edit first.");
    return;
  }
  const needsGpu = state.queuedEdits.some(
    (e) =>
      e.delta_electrical_tilt_deg ||
      e.delta_mechanical_tilt_deg ||
      e.delta_azimuth_deg ||
      e.delta_height_m
  );
  setLoading(
    true,
    needsGpu ? "Running selective Sionna RT GPU re-trace..." : "Recomputing multi-band KPIs..."
  );
  if (needsGpu) {
    state.renderPaused = true;
    await new Promise((r) => setTimeout(r, 80));
  }
  try {
    const resp = await fetch("/api/whatif", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: $("scenario-name").value.trim() || "custom_whatif",
        enforce_mentor_bounds: $("enforce-bounds").checked,
        edits: state.queuedEdits,
      }),
    });
    if (!resp.ok) throw new Error(await parseErrorMessage(resp));
    state.appState = await resp.json();
    if ($("view-mode").value === "baseline") {
      $("view-mode").value = "whatif";
    }
    renderTelemetry(state.appState);
    rebuildNetworkActors();
    refreshHeatmap();
  } catch (err) {
    showToast(`Error: ${err.message}`);
  } finally {
    state.renderPaused = false;
    setLoading(false);
    requestRender();
  }
}

async function resetScenario() {
  setLoading(true, "Resetting to baseline...");
  try {
    const resp = await fetch("/api/reset", { method: "POST" });
    state.appState = await resp.json();
    state.queuedEdits = [];
    renderQueuedEdits();
    $("view-mode").value = "baseline";
    renderTelemetry(state.appState);
    rebuildNetworkActors();
    refreshHeatmap();
  } finally {
    setLoading(false);
  }
}

async function exportScenario() {
  setLoading(true, "Exporting scenario files & PNGs...");
  try {
    const resp = await fetch("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: $("scenario-name").value.trim() || null }),
    });
    if (!resp.ok) throw new Error(await parseErrorMessage(resp));
    const data = await resp.json();
    showToast(`Exported ${data.files.length} files to ${data.export_dir}`);
  } catch (err) {
    showToast(`Export failed: ${err.message}`);
  } finally {
    setLoading(false);
  }
}

async function switchBaseModel() {
  const source = $("base-source").value;
  setLoading(true, `Loading ${source} model...`);
  try {
    const resp = await fetch("/api/switch_base", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source }),
    });
    state.appState = await resp.json();
    state.queuedEdits = [];
    renderQueuedEdits();
    $("view-mode").value = "baseline";
    populateSelectors(state.appState);
    renderTelemetry(state.appState);
    rebuildNetworkActors();
    refreshHeatmap();
  } finally {
    setLoading(false);
  }
}

/* ---------------- Bootstrap ---------------- */

function bindEvents() {
  ["sl-power", "sl-etilt", "sl-mtilt", "sl-az", "sl-height"].forEach((id) => {
    $(id).addEventListener("input", updateSliderLabels);
  });
  $("edit-scope").addEventListener("change", refreshScopeInputs);
  $("edit-enb").addEventListener("change", refreshAzimuthDropdown);
  $("btn-add-edit").addEventListener("click", addCurrentEdit);
  $("btn-clear-sliders").addEventListener("click", zeroSliders);
  $("btn-run-whatif").addEventListener("click", runWhatIf);
  $("btn-reset").addEventListener("click", resetScenario);
  $("btn-export").addEventListener("click", exportScenario);
  $("base-source").addEventListener("change", switchBaseModel);

  $("view-metric").addEventListener("change", refreshHeatmap);
  $("view-mode").addEventListener("change", refreshHeatmap);
  $("view-earfcn").addEventListener("change", refreshHeatmap);

  $("chk-buildings").addEventListener("change", () => {
    if (state.buildingsMesh) {
      state.buildingsMesh.visible = $("chk-buildings").checked;
      requestRender();
    }
  });
  $("sl-bldg-opacity").addEventListener("input", () => {
    if (state.buildingsMesh) {
      state.buildingsMesh.material.opacity = parseFloat($("sl-bldg-opacity").value);
      requestRender();
    }
  });
  $("chk-sectors").addEventListener("change", () => {
    if (state.sectorGroup) {
      state.sectorGroup.visible = $("chk-sectors").checked;
      requestRender();
    }
  });

  $("btn-cam-3d").addEventListener("click", () => {
    const scale = state.geometry ? Math.max(1.0, state.geometry.terrain.size_m / 2000.0) : 1.0;
    state.camera.position.set(0, -1650 * scale, 1350 * scale);
    state.controls.target.set(0, 0, 0);
    state.controls.update();
    requestRender();
  });
  $("btn-cam-2d").addEventListener("click", () => {
    const scale = state.geometry ? Math.max(1.0, state.geometry.terrain.size_m / 2000.0) : 1.0;
    state.camera.position.set(0, -10 * scale, 2550 * scale);
    state.controls.target.set(0, 0, 0);
    state.controls.update();
    requestRender();
  });

  $("run-select").addEventListener("change", () => switchRun($("run-select").value));
  $("btn-area-picker").addEventListener("click", openAreaModal);
  $("btn-area-close").addEventListener("click", closeAreaModal);
  $("area-preset").addEventListener("change", applyAreaPreset);
  ["area-run-name", "area-cx", "area-cy", "area-eval-km", "area-guard-margin", "area-cell-size", "area-run-cal"].forEach((id) => {
    $(id).addEventListener("input", () => {
      updateAreaEstimates();
      drawViennaMap();
    });
    $(id).addEventListener("change", () => {
      updateAreaEstimates();
      drawViennaMap();
    });
  });
  $("btn-copy-cli").addEventListener("click", () => {
    navigator.clipboard.writeText($("area-cli-preview").value).then(() => showToast("PowerShell command copied."));
  });
  $("btn-start-area-job").addEventListener("click", startAreaJob);
  $("btn-load-area-job").addEventListener("click", async () => {
    const rName = $("area-run-name").value.trim();
    closeAreaModal();
    await switchRun(rName);
  });

  const canvas = $("vienna-map-canvas");
  canvas.addEventListener("mousemove", handleViennaMapHover);
  canvas.addEventListener("click", handleViennaMapClick);
}

async function switchRun(runName) {
  setLoading(true, `Loading run '${runName}' 3D scene & cache...`);
  state.renderPaused = true;
  try {
    const resp = await fetch("/api/switch_run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_name: runName }),
    });
    if (!resp.ok) throw new Error(await parseErrorMessage(resp));
    state.appState = await resp.json();
    const geoResp = await fetch("/api/geometry");
    if (!geoResp.ok) throw new Error(await parseErrorMessage(geoResp));
    state.geometry = await geoResp.json();
    state.queuedEdits = [];
    renderQueuedEdits();
    $("view-mode").value = "baseline";
    buildGeometryMeshes(state.geometry);
    populateSelectors(state.appState);
    renderTelemetry(state.appState);
    rebuildNetworkActors();
    refreshHeatmap();
    showToast(`Switched to run '${state.appState.run_name}'`);
  } catch (err) {
    showToast(`Failed to switch run: ${err.message}`);
  } finally {
    state.renderPaused = false;
    setLoading(false);
    requestRender();
  }
}

/* ---------------- Interactive Vienna Area Picker ---------------- */

async function openAreaModal() {
  $("area-modal").classList.remove("hidden");
  if (!state.viennaOverview) {
    $("map-hover-info").textContent = "Loading city-wide Operator A overview...";
    try {
      const resp = await fetch("/api/vienna_overview");
      if (!resp.ok) throw new Error(await parseErrorMessage(resp));
      state.viennaOverview = await resp.json();
      const presetSel = $("area-preset");
      presetSel.innerHTML = '<option value="custom">Custom / Map Click</option>';
      state.viennaOverview.presets.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = p.name;
        presetSel.appendChild(opt);
      });
    } catch (err) {
      showToast(`Failed to load Vienna map: ${err.message}`);
      return;
    }
  }
  const dom = state.appState && state.appState.domain ? state.appState.domain : state.viennaOverview.active_domain;
  $("area-cx").value = Math.round(dom.center_x);
  $("area-cy").value = Math.round(dom.center_y);
  $("area-eval-km").value = String(Math.min(6.0, Math.max(1.0, dom.eval_km)));
  updateAreaEstimates();
  drawViennaMap();
}

function closeAreaModal() {
  $("area-modal").classList.add("hidden");
  if (state.areaPollTimer) {
    clearInterval(state.areaPollTimer);
    state.areaPollTimer = null;
  }
}

function applyAreaPreset() {
  if (!state.viennaOverview) return;
  const val = $("area-preset").value;
  if (val === "custom") return;
  const preset = state.viennaOverview.presets.find((p) => p.id === val);
  if (!preset) return;
  $("area-cx").value = Math.round(preset.x);
  $("area-cy").value = Math.round(preset.y);
  const ev = parseFloat($("area-eval-km").value) || 2.0;
  $("area-run-name").value = `${preset.id}_${String(ev).replace(".", "p")}km`;
  updateAreaEstimates();
  drawViennaMap();
}

function mapCoordsToCanvas(x, y, extent, w, h, pad = 28) {
  const usableW = w - 2 * pad;
  const usableH = h - 2 * pad;
  const spanX = extent.x_max - extent.x_min;
  const spanY = extent.y_max - extent.y_min;
  const scale = Math.min(usableW / spanX, usableH / spanY);
  const offX = pad + (usableW - spanX * scale) / 2;
  const offY = pad + (usableH - spanY * scale) / 2;
  return {
    px: offX + (x - extent.x_min) * scale,
    py: offY + (extent.y_max - y) * scale,
    scale,
    offX,
    offY,
  };
}

function canvasToMapCoords(px, py, extent, w, h, pad = 28) {
  const usableW = w - 2 * pad;
  const usableH = h - 2 * pad;
  const spanX = extent.x_max - extent.x_min;
  const spanY = extent.y_max - extent.y_min;
  const scale = Math.min(usableW / spanX, usableH / spanY);
  const offX = pad + (usableW - spanX * scale) / 2;
  const offY = pad + (usableH - spanY * scale) / 2;
  return {
    x: extent.x_min + (px - offX) / scale,
    y: extent.y_max - (py - offY) / scale,
  };
}

function getSelectedAreaParams() {
  const cx = parseFloat($("area-cx").value) || 622408;
  const cy = parseFloat($("area-cy").value) || 482129;
  const evalKm = parseFloat($("area-eval-km").value) || 2.0;
  const marginKm = parseFloat($("area-guard-margin").value) || 1.0;
  const guardKm = evalKm + 2.0 * marginKm;
  const cellSize = parseFloat($("area-cell-size").value) || 10.0;
  return { cx, cy, evalKm, marginKm, guardKm, cellSize };
}

function updateAreaEstimates() {
  const { cx, cy, evalKm, guardKm, cellSize } = getSelectedAreaParams();
  $("area-eval-val").textContent = `${evalKm.toFixed(1)} × ${evalKm.toFixed(1)} km`;

  const ov = state.viennaOverview;
  const runName = ($("area-run-name").value.trim() || "custom_area").replace(/[^A-Za-z0-9._-]/g, "_");
  const calFlag = $("area-run-cal").checked ? " -Calibrate" : "";
  $("area-cli-preview").value =
    `.\\run.ps1 -RunName "${runName}" -CenterX ${Math.round(cx)} -CenterY ${Math.round(cy)} -EvalKm ${evalKm} -GuardKm ${guardKm} -CellSizeM ${cellSize} -Prepare -BuildScene -Simulate -Validate${calFlag}`;

  if (!ov) return;
  const eh = evalKm * 500.0;
  const sh = guardKm * 500.0;
  let evalEnbs = 0;
  let simEnbs = 0;
  let simCells = 0;
  ov.towers.forEach((t) => {
    const inGuard = Math.abs(t.x - cx) <= sh && Math.abs(t.y - cy) <= sh;
    const inEval = Math.abs(t.x - cx) <= eh && Math.abs(t.y - cy) <= eh;
    if (inEval) evalEnbs += 1;
    if (inGuard) {
      simEnbs += 1;
      simCells += t.n_cells;
    }
  });

  // Approximate scanner samples inside eval box from histogram grid
  const sg = ov.scanner_grid;
  const ex = ov.extent;
  const cellW = (ex.x_max - ex.x_min) / sg.nx;
  const cellH = (ex.y_max - ex.y_min) / sg.ny;
  let estScan = 0;
  for (let r = 0; r < sg.ny; r++) {
    const gy = ex.y_min + (r + 0.5) * cellH;
    if (Math.abs(gy - cy) > eh) continue;
    for (let c = 0; c < sg.nx; c++) {
      const gx = ex.x_min + (c + 0.5) * cellW;
      if (Math.abs(gx - cx) <= eh) estScan += sg.counts[r * sg.nx + c];
    }
  }

  const gridSide = Math.round((evalKm * 1000.0) / cellSize);
  const gridPixels = gridSide * gridSide;
  const tb = ov.tif_bounds;
  const inBounds = cx - sh >= tb.x_min && cx + sh <= tb.x_max && cy - sh >= tb.y_min && cy + sh <= tb.y_max;
  const vramNote =
    gridPixels > 200000
      ? '<span style="color:var(--warn)">Tip: >200k grid cells — consider 15–20 m grid size on 4 GB GPU.</span>'
      : '<span style="color:var(--good)">VRAM OK for GTX 1650 Ti (adaptive batch sizing active).</span>';
  const boundsWarn = inBounds ? "" : '<div style="color:var(--bad)"><b>Warning:</b> Guard box exceeds GeoTIFF extent!</div>';

  $("area-estimate-box").innerHTML = `
    <div><b>Eval Window:</b> ${evalKm.toFixed(1)}×${evalKm.toFixed(1)} km | <b>Guard:</b> ${guardKm.toFixed(1)}×${guardKm.toFixed(1)} km | <b>Grid:</b> ${gridSide}×${gridSide} @ ${cellSize}m</div>
    <div><b>Operator A Sites:</b> ${evalEnbs} in eval / ${simEnbs} in guard (~${simCells} cells)</div>
    <div><b>Est. Scanner Logs:</b> ~${estScan.toLocaleString()} rows in eval box</div>
    <div>${vramNote}</div>
    ${boundsWarn}
  `;
}

function drawViennaMap(hoveredTower = null) {
  const ov = state.viennaOverview;
  if (!ov) return;
  const canvas = $("vienna-map-canvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const ex = ov.extent;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#070b12";
  ctx.fillRect(0, 0, w, h);

  // Scanner density heatmap
  const sg = ov.scanner_grid;
  const dxM = (ex.x_max - ex.x_min) / sg.nx;
  const dyM = (ex.y_max - ex.y_min) / sg.ny;
  let maxLog = 1.0;
  for (let i = 0; i < sg.counts.length; i++) {
    const lv = Math.log1p(sg.counts[i]);
    if (lv > maxLog) maxLog = lv;
  }
  for (let r = 0; r < sg.ny; r++) {
    const yTop = ex.y_min + (r + 1) * dyM;
    const yBot = ex.y_min + r * dyM;
    const p1 = mapCoordsToCanvas(ex.x_min, yTop, ex, w, h);
    const p2 = mapCoordsToCanvas(ex.x_min + dxM, yBot, ex, w, h);
    const cellW = Math.ceil(p2.px - p1.px);
    const cellH = Math.ceil(p2.py - p1.py);
    for (let c = 0; c < sg.nx; c++) {
      const cnt = sg.counts[r * sg.nx + c];
      if (cnt <= 0) continue;
      const t = Math.log1p(cnt) / maxLog;
      const px = p1.px + c * (p2.px - p1.px);
      ctx.fillStyle = `rgba(255, ${Math.round(90 + 130 * t)}, 40, ${(0.18 + 0.65 * t).toFixed(2)})`;
      ctx.fillRect(px, p1.py, cellW, cellH);
    }
  }

  // Selected guard + eval boxes
  const { cx, cy, evalKm, guardKm } = getSelectedAreaParams();
  const eh = evalKm * 500.0;
  const sh = guardKm * 500.0;

  const gTL = mapCoordsToCanvas(cx - sh, cy + sh, ex, w, h);
  const gBR = mapCoordsToCanvas(cx + sh, cy - sh, ex, w, h);
  ctx.save();
  ctx.setLineDash([6, 4]);
  ctx.strokeStyle = "#f59e0b";
  ctx.lineWidth = 1.8;
  ctx.fillStyle = "rgba(245, 158, 11, 0.06)";
  ctx.fillRect(gTL.px, gTL.py, gBR.px - gTL.px, gBR.py - gTL.py);
  ctx.strokeRect(gTL.px, gTL.py, gBR.px - gTL.px, gBR.py - gTL.py);
  ctx.restore();

  const eTL = mapCoordsToCanvas(cx - eh, cy + eh, ex, w, h);
  const eBR = mapCoordsToCanvas(cx + eh, cy - eh, ex, w, h);
  ctx.fillStyle = "rgba(0, 229, 255, 0.12)";
  ctx.strokeStyle = "#00e5ff";
  ctx.lineWidth = 2.2;
  ctx.fillRect(eTL.px, eTL.py, eBR.px - eTL.px, eBR.py - eTL.py);
  ctx.strokeRect(eTL.px, eTL.py, eBR.px - eTL.px, eBR.py - eTL.py);

  // Center crosshair
  const ctr = mapCoordsToCanvas(cx, cy, ex, w, h);
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(ctr.px - 7, ctr.py);
  ctx.lineTo(ctr.px + 7, ctr.py);
  ctx.moveTo(ctr.px, ctr.py - 7);
  ctx.lineTo(ctr.px, ctr.py + 7);
  ctx.stroke();

  // Operator A 63 eNB dots
  ov.towers.forEach((t) => {
    const p = mapCoordsToCanvas(t.x, t.y, ex, w, h);
    const isHov = hoveredTower && hoveredTower.enb_id === t.enb_id;
    const inEval = Math.abs(t.x - cx) <= eh && Math.abs(t.y - cy) <= eh;
    ctx.beginPath();
    ctx.arc(p.px, p.py, isHov ? 6.5 : inEval ? 4.5 : 3.5, 0, Math.PI * 2);
    ctx.fillStyle = isHov ? "#facc15" : inEval ? "#22c55e" : "#94a3b8";
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#0b0f17";
    ctx.stroke();

    if (isHov || inEval) {
      ctx.fillStyle = isHov ? "#fef08a" : "#e2e8f0";
      ctx.font = isHov ? "bold 11px Segoe UI" : "10px Segoe UI";
      ctx.fillText(`${t.enb_id}`, p.px + 6, p.py - 4);
    }
  });

  // North arrow
  ctx.fillStyle = "#94a3b8";
  ctx.font = "bold 12px Segoe UI";
  ctx.fillText("N ↑", w - 34, 22);
}

function findNearestTowerOnCanvas(evt) {
  const ov = state.viennaOverview;
  if (!ov) return null;
  const canvas = $("vienna-map-canvas");
  const rect = canvas.getBoundingClientRect();
  const px = ((evt.clientX - rect.left) / rect.width) * canvas.width;
  const py = ((evt.clientY - rect.top) / rect.height) * canvas.height;

  let best = null;
  let bestD = 12.0;
  ov.towers.forEach((t) => {
    const p = mapCoordsToCanvas(t.x, t.y, ov.extent, canvas.width, canvas.height);
    const d = Math.hypot(px - p.px, py - p.py);
    if (d < bestD) {
      bestD = d;
      best = t;
    }
  });
  const coords = canvasToMapCoords(px, py, ov.extent, canvas.width, canvas.height);
  return { tower: best, coords };
}

function handleViennaMapHover(evt) {
  const hit = findNearestTowerOnCanvas(evt);
  if (!hit) return;
  drawViennaMap(hit.tower);
  if (hit.tower) {
    $("map-hover-info").textContent =
      `eNB ${hit.tower.enb_id} (${hit.tower.n_cells} cells, EARFCNs ${hit.tower.earfcns.join(",")}) | ` +
      `X=${hit.tower.x.toFixed(0)}, Y=${hit.tower.y.toFixed(0)} — Click to center here`;
  } else {
    $("map-hover-info").textContent =
      `Map Cursor: X=${hit.coords.x.toFixed(0)} m, Y=${hit.coords.y.toFixed(0)} m (EPSG:31287) — Click to place center`;
  }
}

function handleViennaMapClick(evt) {
  const hit = findNearestTowerOnCanvas(evt);
  if (!hit) return;
  const ev = parseFloat($("area-eval-km").value) || 2.0;
  const kmTag = `${String(ev).replace(".", "p")}km`;
  if (hit.tower) {
    $("area-cx").value = Math.round(hit.tower.x);
    $("area-cy").value = Math.round(hit.tower.y);
    $("area-run-name").value = `enb${hit.tower.enb_id}_${kmTag}`;
  } else {
    $("area-cx").value = Math.round(hit.coords.x);
    $("area-cy").value = Math.round(hit.coords.y);
    $("area-run-name").value = `area_${Math.round(hit.coords.x)}_${Math.round(hit.coords.y)}_${kmTag}`;
  }
  $("area-preset").value = "custom";
  updateAreaEstimates();
  drawViennaMap(hit.tower);
}

async function startAreaJob() {
  const { cx, cy, evalKm, guardKm, cellSize } = getSelectedAreaParams();
  const runName = $("area-run-name").value.trim();
  if (!runName) {
    showToast("Enter a valid run name.");
    return;
  }
  $("btn-start-area-job").disabled = true;
  $("btn-load-area-job").classList.add("hidden");
  $("area-job-status").classList.remove("hidden");
  $("area-job-stage").textContent = "Submitting job...";
  $("area-job-log").textContent = "";

  try {
    const resp = await fetch("/api/run_area", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        run_name: runName,
        center_x: cx,
        center_y: cy,
        eval_km: evalKm,
        guard_km: guardKm,
        cell_size_m: cellSize,
        run_calibrate: $("area-run-cal").checked,
      }),
    });
    if (!resp.ok) throw new Error(await parseErrorMessage(resp));
    if (state.areaPollTimer) clearInterval(state.areaPollTimer);
    state.areaPollTimer = setInterval(pollAreaJob, 1200);
    await pollAreaJob();
  } catch (err) {
    $("btn-start-area-job").disabled = false;
    $("area-job-stage").textContent = `Error: ${err.message}`;
    showToast(`Failed to start area job: ${err.message}`);
  }
}

async function pollAreaJob() {
  try {
    const resp = await fetch("/api/area_job_status");
    if (!resp.ok) return;
    const job = await resp.json();
    $("area-job-log").textContent = (job.log_tail || []).join("\n");
    $("area-job-log").scrollTop = $("area-job-log").scrollHeight;

    if (job.status === "running") {
      $("area-job-stage").textContent =
        `Running step ${job.stage_index}/${job.stage_total}: ${job.current_stage}...`;
    } else if (job.status === "done") {
      clearInterval(state.areaPollTimer);
      state.areaPollTimer = null;
      $("btn-start-area-job").disabled = false;
      $("area-job-stage").textContent = `Completed '${job.run_name}'! Ready to load into 3D view.`;
      $("btn-load-area-job").classList.remove("hidden");
      showToast(`Area run '${job.run_name}' finished!`);
    } else if (job.status === "error") {
      clearInterval(state.areaPollTimer);
      state.areaPollTimer = null;
      $("btn-start-area-job").disabled = false;
      $("area-job-stage").textContent = `Failed: ${job.error}`;
    }
  } catch (_) {}
}

async function bootstrap() {
  initThree();
  bindEvents();
  updateSliderLabels();
  setLoading(true, "Loading 3D terrain, buildings & simulation cache...");
  try {
    const [stResp, geoResp] = await Promise.all([fetch("/api/state"), fetch("/api/geometry")]);
    state.appState = await stResp.json();
    state.geometry = await geoResp.json();
    buildGeometryMeshes(state.geometry);
    populateSelectors(state.appState);
    renderTelemetry(state.appState);
    rebuildNetworkActors();
    refreshHeatmap();
  } catch (err) {
    showToast(`Failed to initialize GUI: ${err.message}`);
  } finally {
    setLoading(false);
  }
}

window.addEventListener("DOMContentLoaded", bootstrap);
