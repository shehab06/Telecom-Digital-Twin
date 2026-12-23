/* Interactive 3D WebGL Digital Twin, Pipeline/Config Studio, Highlighted Selection, & 3-Way Delta UI */

const EARFCN_HEX = {
  6250: 0xffffff, // B20 801.0 MHz
  1700: 0xff1744, // B3 1855.0 MHz
  1871: 0xff9100, // B3 1872.1 MHz
  2850: 0x2979ff, // B7 2630.0 MHz
};

const COLOR_STORAGE_KEY = "vienna_twin_colors_v1";

const DEFAULT_COLORS = {
  cmapRsrp: "turbo",
  cmapSinr: "coolwarm",
  cmapDelta: "auto",
  vmin: "",
  vmax: "",
  buildings: "#6c829e",
  tower: "#e879f9",
  sector: "#ff4081",
  modified: "#00bcd4",
  selected: "#22c55e",
  selCell: "#facc15",
  bg: "#070a10",
  nan: "#161a22",
};

const COLOR_PRESETS = {
  midnight: { ...DEFAULT_COLORS },
  contrast: {
    cmapRsrp: "plasma",
    cmapSinr: "viridis",
    cmapDelta: "bwr",
    vmin: "",
    vmax: "",
    buildings: "#475569",
    tower: "#38bdf8",
    sector: "#f97316",
    modified: "#a855f7",
    selected: "#22c55e",
    selCell: "#fde047",
    bg: "#020617",
    nan: "#0f172a",
  },
  daylight: {
    cmapRsrp: "turbo",
    cmapSinr: "RdYlGn",
    cmapDelta: "RdBu_r",
    vmin: "",
    vmax: "",
    buildings: "#cbd5e1",
    tower: "#7c3aed",
    sector: "#db2777",
    modified: "#0284c7",
    selected: "#16a34a",
    selCell: "#f59e0b",
    bg: "#1e293b",
    nan: "#334155",
  },
  colorblind: {
    cmapRsrp: "cividis",
    cmapSinr: "viridis",
    cmapDelta: "PuOr",
    vmin: "",
    vmax: "",
    buildings: "#64748b",
    tower: "#38bdf8",
    sector: "#f59e0b",
    modified: "#a855f7",
    selected: "#ffffff",
    selCell: "#facc15",
    bg: "#070a10",
    nan: "#161a22",
  },
};

const CMAP_GRADIENTS = {
  turbo: "linear-gradient(to right, #30123b, #4686fb, #1ae4b6, #a2fc3c, #faba39, #e4460a, #7a0403)",
  viridis: "linear-gradient(to right, #440154, #3b528b, #21918c, #5ec962, #fde725)",
  plasma: "linear-gradient(to right, #0d0887, #7e03a8, #cc4778, #f89540, #f0f921)",
  inferno: "linear-gradient(to right, #000004, #57106e, #bc3754, #f98e09, #fcffa4)",
  magma: "linear-gradient(to right, #000004, #51127c, #b73779, #fb8861, #fcfdbf)",
  cividis: "linear-gradient(to right, #00204d, #414d6b, #7c7b78, #bcae6c, #ffea46)",
  jet: "linear-gradient(to right, #000080, #0080ff, #00ffff, #ffff00, #ff4000, #800000)",
  coolwarm: "linear-gradient(to right, #3b4cc0, #9abbff, #dddcdc, #f4987a, #b40426)",
  RdYlGn: "linear-gradient(to right, #a50026, #f46d43, #ffffbf, #66bd63, #006837)",
  RdBu_r: "linear-gradient(to right, #053061, #4393c3, #f7f7f7, #d6604d, #67001f)",
  RdBu: "linear-gradient(to right, #67001f, #d6604d, #f7f7f7, #4393c3, #053061)",
  bwr: "linear-gradient(to right, #0000ff, #8080ff, #ffffff, #ff8080, #ff0000)",
  PiYG: "linear-gradient(to right, #8e0152, #de77ae, #f7f7f7, #7fbc41, #276419)",
  PRGn: "linear-gradient(to right, #40004b, #9970ab, #f7f7f7, #5aae61, #00441b)",
  PuOr: "linear-gradient(to right, #7f3b08, #e08214, #f7f7f7, #8073ac, #2d004b)",
  Spectral: "linear-gradient(to right, #9e0142, #f46d43, #ffffbf, #66c2a5, #5e4fa2)",
};

function loadSavedColors() {
  try {
    const raw = localStorage.getItem(COLOR_STORAGE_KEY);
    if (raw) {
      return { ...DEFAULT_COLORS, ...JSON.parse(raw) };
    }
  } catch (_) {}
  return { ...DEFAULT_COLORS };
}

function hexToInt(hex, fallback = 0xffffff) {
  const clean = String(hex || "").replace("#", "");
  if (!/^[0-9a-fA-F]{6}$/.test(clean)) return fallback;
  return parseInt(clean, 16);
}

const state = {
  appState: null,
  geometry: null,
  viennaOverview: null,
  studioConfig: null,
  studioMode: "form",
  resultsData: null,
  resultsTab: "leaderboard",
  resultsSource: "calibrated",
  resultsPlot: "validation_dashboard.png",
  areaPollTimer: null,
  pipelinePollTimer: null,
  queuedEdits: [],
  selectedEnb: null,
  selectedAz: null,
  selectedCellId: null,
  colors: loadSavedColors(),
  camAnim: null,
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

function fmtNum(val, digits = 2, suffix = "") {
  return val === null || val === undefined || !Number.isFinite(val) ? "N/A" : `${val.toFixed(digits)}${suffix}`;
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

function sourceLabel(src) {
  if (src === "materials_joint") return "Joint PSO";
  if (src === "materials_joint_control") return "Joint TX · original materials";
  if (src?.startsWith("materials_")) return "Materials · " + src.slice(10).replaceAll("_", " ").toUpperCase();
  if (src === "measured") return "Measured";
  if (src === "whatif") return "What-If";
  if (src === "calibrated") return "Simulated (Calibrated)";
  if (src === "baseline") return "Simulated (Baseline)";
  return "Simulated (Active)";
}

/* ---------------- Three.js Scene Setup ---------------- */

function initThree() {
  const container = $("canvas-container");
  const w = container.clientWidth || 800;
  const h = container.clientHeight || 600;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(hexToInt(state.colors.bg, 0x070a10));

  const camera = new THREE.PerspectiveCamera(48, w / h, 5, 16000);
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
  controls.addEventListener("start", cancelCameraAnimation);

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
    state.camera.far = Math.max(16000, terrain.size_m * 6);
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
    color: hexToInt(state.colors.buildings, 0x6c829e),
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
  const scope = $("edit-scope").value;

  const colTower = hexToInt(state.colors.tower, 0xe879f9);
  const colSector = hexToInt(state.colors.sector, 0xff4081);
  const colModified = hexToInt(state.colors.modified, 0x00bcd4);
  const colSelected = hexToInt(state.colors.selected, 0x22c55e);
  const colSelCell = hexToInt(state.colors.selCell, 0xfacc15);

  // Render evaluation-window towers + selected tower even if in guard band
  towers
    .filter((t) => t.in_2km || state.selectedEnb === t.enb_id)
    .forEach((t) => {
      const isSelected = state.selectedEnb === t.enb_id;
      const rTop = isSelected ? 5.2 : 3.0;
      const rBot = isSelected ? 6.8 : 4.5;
      const mastGeo = new THREE.CylinderGeometry(rTop, rBot, t.height_max_m, 10);
      const mastMat = new THREE.MeshStandardMaterial({
        color: isSelected ? colSelected : colTower,
        emissive: isSelected ? colSelected : 0x000000,
        emissiveIntensity: isSelected ? 0.35 : 0.0,
        metalness: 0.45,
        roughness: 0.3,
      });
      const mast = new THREE.Mesh(mastGeo, mastMat);
      mast.position.set(t.local_x, t.local_y, t.terrain_z + t.height_max_m / 2);
      mast.rotation.x = Math.PI / 2;
      mast.userData = { kind: "tower", enb_id: t.enb_id };
      state.towerGroup.add(mast);
      state.pickables.push(mast);

      const cap = new THREE.Mesh(
        new THREE.SphereGeometry(isSelected ? 11.0 : 7.5, 16, 16),
        new THREE.MeshBasicMaterial({ color: isSelected ? colSelCell : 0xfde047 })
      );
      cap.position.set(t.local_x, t.local_y, t.terrain_z + t.height_max_m + 3);
      cap.userData = { kind: "tower", enb_id: t.enb_id };
      state.towerGroup.add(cap);
      state.pickables.push(cap);

      if (isSelected) {
        const innerRing = new THREE.Mesh(
          new THREE.RingGeometry(18, 28, 32),
          new THREE.MeshBasicMaterial({
            color: colSelected,
            side: THREE.DoubleSide,
            transparent: true,
            opacity: 0.9,
            depthWrite: false,
          })
        );
        innerRing.position.set(t.local_x, t.local_y, t.terrain_z + 2.5);
        state.towerGroup.add(innerRing);

        const outerRing = new THREE.Mesh(
          new THREE.RingGeometry(36, 44, 36),
          new THREE.MeshBasicMaterial({
            color: colSelCell,
            side: THREE.DoubleSide,
            transparent: true,
            opacity: 0.85,
            depthWrite: false,
          })
        );
        outerRing.position.set(t.local_x, t.local_y, t.terrain_z + 2.5);
        state.towerGroup.add(outerRing);
      }
    });

  // Group cells into physical sectors (interior + selected eNB)
  const secMap = new Map();
  cells
    .filter((c) => c.in_2km || state.selectedEnb === c.enb_id)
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
          cells: [c],
        });
      } else {
        const entry = secMap.get(key);
        entry.enabled = entry.enabled || c.enabled;
        entry.modified = entry.modified || c.modified;
        entry.cells.push(c);
      }
    });

  const beamRad = (65 * Math.PI) / 180;
  const wedgeRadius = 82;
  secMap.forEach((s) => {
    const shape = new THREE.Shape();
    shape.moveTo(0, 0);
    shape.absarc(0, 0, wedgeRadius, -beamRad / 2, beamRad / 2, false);
    shape.lineTo(0, 0);

    const hasSelCell = state.selectedCellId !== null && s.cells.some((c) => c.cell_id === state.selectedCellId);
    const isSecMatch =
      state.selectedEnb === s.enb_id &&
      (scope === "enb" || (state.selectedAz !== null && Math.abs(s.base_az - state.selectedAz) <= 1.0));
    const isHighlighted = isSecMatch || hasSelCell;

    let color = colSector;
    let opacity = 0.48;
    if (!s.enabled) {
      color = 0x64748b;
      opacity = 0.25;
    } else if (isHighlighted) {
      color = colSelected;
      opacity = 0.84;
    } else if (s.modified) {
      color = colModified;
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
    wedge.position.set(s.x, s.y, s.z + (isHighlighted ? 1.5 : 0));
    wedge.rotation.order = "ZYX";
    wedge.rotation.set(0, (s.tilt * Math.PI) / 180, ((90 - s.az) * Math.PI) / 180);
    wedge.userData = { kind: "sector", enb_id: s.enb_id, base_az: s.base_az, cur_az: s.az };
    state.sectorGroup.add(wedge);
    state.pickables.push(wedge);

    // Individual clickable cell carrier arcs outside the sector wedge
    const sortedCells = [...s.cells].sort((a, b) => a.earfcn - b.earfcn);
    sortedCells.forEach((c, idx) => {
      const isCellSel = state.selectedCellId === c.cell_id;
      const rIn = wedgeRadius + 8 + idx * 14;
      const rOut = rIn + (isCellSel ? 15 : 9);
      const arcGeo = new THREE.RingGeometry(rIn, rOut, 14, 1, -beamRad / 2, beamRad);
      const arcColor = isCellSel ? colSelCell : !c.enabled ? 0x64748b : (EARFCN_HEX[c.earfcn] || 0x38bdf8);
      const arcMat = new THREE.MeshBasicMaterial({
        color: arcColor,
        transparent: true,
        opacity: isCellSel ? 0.98 : isHighlighted ? 0.92 : 0.78,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const arc = new THREE.Mesh(arcGeo, arcMat);
      arc.position.set(s.x, s.y, c.tx_z_m + (isCellSel ? 3.0 : 0.5));
      arc.rotation.order = "ZYX";
      arc.rotation.set(0, (c.total_tilt_deg * Math.PI) / 180, ((90 - c.azimuth_deg) * Math.PI) / 180);
      arc.userData = {
        kind: "cell",
        cell_id: c.cell_id,
        enb_id: c.enb_id,
        base_az: c.base_azimuth_deg,
        earfcn: c.earfcn,
      };
      state.sectorGroup.add(arc);
      state.pickables.push(arc);
    });
  });

  state.sectorGroup.visible = $("chk-sectors").checked;
  requestRender();
}

function renderSelectionHud() {
  const pill = $("selection-pill");
  const tray = $("selection-cells");
  if (!state.appState || state.selectedEnb === null) {
    pill.textContent =
      "Click any tower, sector wedge, or carrier arc on the map to select & highlight. Drag: Rotate | Right-drag: Pan | Scroll: Zoom";
    tray.classList.add("hidden");
    tray.innerHTML = "";
    return;
  }

  const allCells = state.appState.cells;
  let matching = allCells.filter((c) => c.enb_id === state.selectedEnb);
  if (state.selectedAz !== null) {
    matching = matching.filter((c) => Math.abs(c.base_azimuth_deg - state.selectedAz) <= 1.0);
  }
  matching.sort((a, b) => a.base_azimuth_deg - b.base_azimuth_deg || a.earfcn - b.earfcn);

  if (state.selectedCellId !== null) {
    const cur = allCells.find((c) => c.cell_id === state.selectedCellId);
    if (cur) {
      pill.textContent =
        `Selected Cell ${cur.cell_id} (eNB ${cur.enb_id}, EARFCN ${cur.earfcn} ${cur.band_name}) | ` +
        `Az ${cur.azimuth_deg.toFixed(1)}° | ET ${cur.electrical_tilt_deg.toFixed(1)}° + MT ${cur.mechanical_tilt_deg.toFixed(1)}° | Pwr ${cur.rs_power_dbm.toFixed(1)} dBm`;
    }
  } else if (state.selectedAz !== null) {
    const curAz = matching[0] ? matching[0].azimuth_deg : state.selectedAz;
    pill.textContent = `Selected eNB ${state.selectedEnb} | Sector Az ${curAz.toFixed(1)}° (${matching.length} cells — click a cell arc or chip below for tilt edits)`;
  } else {
    pill.textContent = `Selected Tower eNB ${state.selectedEnb} (${matching.length} cells — click a sector or cell chip below)`;
  }

  if (matching.length > 0) {
    tray.classList.remove("hidden");
    tray.innerHTML = matching
      .map((c) => {
        const activeCls = state.selectedCellId === c.cell_id ? " active" : "";
        return `<button type="button" class="cell-chip${activeCls}" data-cell-id="${c.cell_id}">CID ${c.cell_id} · ${c.earfcn} (${c.band_name}) · Az ${c.azimuth_deg.toFixed(0)}° · ET ${c.electrical_tilt_deg.toFixed(1)}°</button>`;
      })
      .join("");
  } else {
    tray.classList.add("hidden");
    tray.innerHTML = "";
  }
}

function selectCellById(cid, switchScopeToCell = true, shouldZoom = true) {
  if (!state.appState) return;
  const c = state.appState.cells.find((x) => x.cell_id === cid);
  if (!c) return;

  state.selectedEnb = c.enb_id;
  state.selectedAz = c.base_azimuth_deg;
  state.selectedCellId = c.cell_id;

  if (switchScopeToCell) {
    $("edit-scope").value = "cell";
  }
  $("edit-enb").value = String(c.enb_id);
  refreshAzimuthDropdown();
  $("edit-azimuth").value = String(c.base_azimuth_deg);
  $("edit-cell").value = String(c.cell_id);

  refreshScopeInputs();
  rebuildNetworkActors();
  renderSelectionHud();
  if (shouldZoom) focusSelectedActor(true);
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
  if (info.kind === "cell") {
    selectCellById(info.cell_id, true, true);
    return;
  }

  state.selectedEnb = info.enb_id;
  state.selectedCellId = null;
  if (info.kind === "sector") {
    state.selectedAz = info.base_az;
    $("edit-scope").value = "sector";
  } else {
    state.selectedAz = null;
    $("edit-scope").value = "enb";
  }
  $("edit-enb").value = String(info.enb_id);
  refreshAzimuthDropdown();
  if (info.kind === "sector") {
    $("edit-azimuth").value = String(info.base_az);
  }
  refreshScopeInputs();
  rebuildNetworkActors();
  renderSelectionHud();
  focusSelectedActor(true);
}

function syncSelectionFromSidebar(shouldZoom = false) {
  if (!state.appState) return;
  const scope = $("edit-scope").value;

  if (scope === "cell") {
    const cid = parseInt($("edit-cell").value, 10);
    const c = state.appState.cells.find((x) => x.cell_id === cid);
    if (c) {
      state.selectedCellId = c.cell_id;
      state.selectedEnb = c.enb_id;
      state.selectedAz = c.base_azimuth_deg;
    }
  } else if (scope === "sector") {
    const enbId = parseInt($("edit-enb").value, 10);
    const az = parseFloat($("edit-azimuth").value);
    state.selectedEnb = Number.isFinite(enbId) ? enbId : null;
    state.selectedAz = Number.isFinite(az) ? az : null;
    state.selectedCellId = null;
  } else if (scope === "enb") {
    const enbId = parseInt($("edit-enb").value, 10);
    state.selectedEnb = Number.isFinite(enbId) ? enbId : null;
    state.selectedAz = null;
    state.selectedCellId = null;
  } else {
    state.selectedEnb = null;
    state.selectedAz = null;
    state.selectedCellId = null;
  }

  rebuildNetworkActors();
  renderSelectionHud();
  if (shouldZoom && (state.selectedCellId !== null || state.selectedEnb !== null)) {
    focusSelectedActor(true);
  }
}

function cancelCameraAnimation() {
  if (state.camAnim !== null) {
    cancelAnimationFrame(state.camAnim);
    state.camAnim = null;
  }
}

function animateCameraTo(targetVec, posVec, durationMs = 420) {
  if (!state.camera || !state.controls || !state.renderer || !state.scene) return;
  cancelCameraAnimation();
  const startTarget = state.controls.target.clone();
  const startPos = state.camera.position.clone();
  const t0 = performance.now();

  function step(now) {
    const u = Math.min(1.0, (now - t0) / Math.max(1, durationMs));
    const ease = 1.0 - Math.pow(1.0 - u, 3);
    state.controls.target.lerpVectors(startTarget, targetVec, ease);
    state.camera.position.lerpVectors(startPos, posVec, ease);
    state.controls.update();
    state.renderer.render(state.scene, state.camera);
    if (u < 1.0) {
      state.camAnim = requestAnimationFrame(step);
    } else {
      state.camAnim = null;
    }
  }
  state.camAnim = requestAnimationFrame(step);
}

function focusSelectedActor(animate = true) {
  if (!state.appState) return;
  let tx = null;
  let ty = null;
  let tz = 0;
  let distY = 340;
  let distZ = 340;

  if (state.selectedCellId !== null) {
    const c = state.appState.cells.find((x) => x.cell_id === state.selectedCellId);
    if (c) {
      tx = c.local_x;
      ty = c.local_y;
      tz = c.tx_z_m;
      distY = 250;
      distZ = 270;
    }
  } else if (state.selectedEnb !== null) {
    const t = state.appState.towers.find((x) => x.enb_id === state.selectedEnb);
    if (t) {
      tx = t.local_x;
      ty = t.local_y;
      tz = t.terrain_z + t.height_max_m;
      distY = state.selectedAz !== null ? 290 : 340;
      distZ = state.selectedAz !== null ? 300 : 340;
    }
  }

  if (tx === null) {
    showToast("Select a Tower, Sector, or Cell first.");
    return;
  }
  const targetVec = new THREE.Vector3(tx, ty, tz);
  const posVec = new THREE.Vector3(tx, ty - distY, tz + distZ);
  if (animate) {
    animateCameraTo(targetVec, posVec, 420);
  } else {
    cancelCameraAnimation();
    state.controls.target.copy(targetVec);
    state.camera.position.copy(posVec);
    state.controls.update();
    requestRender();
  }
}

/* ---------------- Color Customization & 3-Way Delta Heatmap ---------------- */

function saveColors() {
  try {
    localStorage.setItem(COLOR_STORAGE_KEY, JSON.stringify(state.colors));
  } catch (_) {}
}

function syncColorInputsFromState() {
  const c = state.colors;
  if ($("clr-cmap-rsrp")) $("clr-cmap-rsrp").value = c.cmapRsrp;
  if ($("clr-cmap-sinr")) $("clr-cmap-sinr").value = c.cmapSinr;
  if ($("clr-cmap-delta")) $("clr-cmap-delta").value = c.cmapDelta;
  if ($("clr-vmin")) $("clr-vmin").value = c.vmin;
  if ($("clr-vmax")) $("clr-vmax").value = c.vmax;
  if ($("clr-buildings")) $("clr-buildings").value = c.buildings;
  if ($("clr-tower")) $("clr-tower").value = c.tower;
  if ($("clr-sector")) $("clr-sector").value = c.sector;
  if ($("clr-modified")) $("clr-modified").value = c.modified;
  if ($("clr-selected")) $("clr-selected").value = c.selected;
  if ($("clr-sel-cell")) $("clr-sel-cell").value = c.selCell;
  if ($("clr-bg")) $("clr-bg").value = c.bg;
  if ($("clr-nan")) $("clr-nan").value = c.nan;
}

function applySceneColors() {
  if (state.scene) {
    state.scene.background = new THREE.Color(hexToInt(state.colors.bg, 0x070a10));
  }
  if (state.buildingsMesh && state.buildingsMesh.material) {
    state.buildingsMesh.material.color.setHex(hexToInt(state.colors.buildings, 0x6c829e));
  }
  rebuildNetworkActors();
  requestRender();
}

function applyColorPreset(presetKey) {
  const preset = COLOR_PRESETS[presetKey];
  if (!preset) return;
  state.colors = { ...DEFAULT_COLORS, ...preset };
  saveColors();
  syncColorInputsFromState();
  applySceneColors();
  refreshHeatmap();
}

function getActiveHeatmapStyle(metric, view) {
  const srcA = $("cmp-a").value;
  const srcB = $("cmp-b").value;
  const hasMeas = srcA === "measured" || srcB === "measured";

  let cmap;
  let defVmin;
  let defVmax;
  if (view === "delta") {
    cmap = state.colors.cmapDelta === "auto" ? (hasMeas ? "RdBu_r" : "RdYlGn") : state.colors.cmapDelta;
    defVmin = hasMeas ? -20.0 : -8.0;
    defVmax = hasMeas ? 20.0 : 8.0;
  } else if (metric === "sinr") {
    cmap = state.colors.cmapSinr || "coolwarm";
    defVmin = -5.0;
    defVmax = 25.0;
  } else {
    cmap = state.colors.cmapRsrp || "turbo";
    defVmin = -115.0;
    defVmax = -55.0;
  }

  const rawMin = parseFloat(state.colors.vmin);
  const rawMax = parseFloat(state.colors.vmax);
  const hasCustomMin = Number.isFinite(rawMin);
  const hasCustomMax = Number.isFinite(rawMax);
  const effMin = hasCustomMin ? rawMin : defVmin;
  const effMax = hasCustomMax ? rawMax : defVmax;
  const validCustom = effMax > effMin;
  return {
    cmap,
    vmin: validCustom ? effMin : defVmin,
    vmax: validCustom ? effMax : defVmax,
    useCustomMin: validCustom && hasCustomMin,
    useCustomMax: validCustom && hasCustomMax,
    nanColor: state.colors.nan || "#161a22",
    isSparse: view === "measured" || (view === "delta" && hasMeas),
  };
}

function getAvailableComparisonPool() {
  const avail = state.appState && Array.isArray(state.appState.available_sources)
    ? state.appState.available_sources
    : ["calibrated", "baseline"];
  return [...avail, "measured", "whatif"];
}

function syncAvailableComparisonSources(availSources) {
  const avail = Array.isArray(availSources) ? availSources : ["baseline"];
  const hasCal = avail.includes("calibrated");
  const hasBase = avail.includes("baseline");
  for (const id of ["cmp-a", "cmp-b", "tb-cmp-a", "tb-cmp-b"]) {
    const sel = $(id);
    const previous = sel.value;
    [...sel.options].filter(opt => opt.value.startsWith("materials_")).forEach(opt => opt.remove());
    for (const src of avail.filter(s => s.startsWith("materials_"))) {
      sel.add(new Option(sourceLabel(src), src));
    }
    if (avail.includes(previous)) sel.value = previous;
  }

  ["view-mode", "cmp-a", "cmp-b", "tb-cmp-a", "tb-cmp-b"].forEach((id) => {
    const sel = $(id);
    if (!sel) return;
    [...sel.options].forEach((opt) => {
      if (opt.value === "calibrated") opt.disabled = !hasCal;
      if (opt.value === "baseline") opt.disabled = !hasBase;
    });
  });

  document.querySelectorAll("[data-cmp-pair]").forEach((btn) => {
    const parts = btn.dataset.cmpPair.split(",");
    const needsCal = parts.includes("calibrated");
    const needsBase = parts.includes("baseline");
    btn.disabled = (needsCal && !hasCal) || (needsBase && !hasBase);
  });

  const pool = getAvailableComparisonPool();
  let curA = $("cmp-a").value;
  let curB = $("cmp-b").value;
  if (!pool.includes(curA)) curA = pool[0] || "measured";
  if (!pool.includes(curB) || curB === curA) curB = pool.find((x) => x !== curA) || "measured";
  syncComparisonPair("a", curA, curB);

  const vm = $("view-mode");
  if ((vm.value === "calibrated" && !hasCal) || (vm.value === "baseline" && !hasBase)) {
    vm.value = "simulated";
  }
}

function syncComparisonPair(changedSide, aVal, bVal) {
  const pool = getAvailableComparisonPool();
  let a = pool.includes(aVal) ? aVal : pool[0];
  let b = pool.includes(bVal) ? bVal : pool.find((x) => x !== a) || pool[1];
  if (a === b) {
    if (changedSide === "a") {
      b = pool.find((x) => x !== a) || b;
    } else {
      a = pool.find((x) => x !== b) || a;
    }
  }
  $("cmp-a").value = a;
  $("cmp-b").value = b;
  $("tb-cmp-a").value = a;
  $("tb-cmp-b").value = b;
  return { a, b };
}

function updateLegend(metric, view) {
  const bar = $("legend-bar");
  const title = $("legend-title");
  const labels = $("legend-labels");
  const st = getActiveHeatmapStyle(metric, view);

  bar.style.background = CMAP_GRADIENTS[st.cmap] || CMAP_GRADIENTS.turbo;
  const mid = 0.5 * (st.vmin + st.vmax);
  const unit = view === "delta" || metric === "sinr" ? "dB" : "dBm";
  const fmtTick = (v) => `${view === "delta" && v > 0 ? "+" : ""}${Number.isInteger(v) ? v : v.toFixed(1)}`;
  labels.innerHTML = `<span>${fmtTick(st.vmin)} ${unit}</span><span>${fmtTick(mid)} ${unit}</span><span>${fmtTick(st.vmax)} ${unit}</span>`;

  const layerLbl =
    view === "measured"
      ? metric === "sinr" ? "Measured CINR" : "Measured Scanner"
      : view === "whatif"
      ? "What-If"
      : view === "calibrated"
      ? "Simulated (Calibrated)"
      : view === "baseline"
      ? "Simulated (Baseline)"
      : sourceLabel(state.appState ? state.appState.base_source : "simulated");

  if (view === "delta") {
    const srcA = $("cmp-a").value;
    const srcB = $("cmp-b").value;
    const noWi = (srcA === "whatif" || srcB === "whatif") && !(state.appState && state.appState.execution);
    title.textContent = `Delta ${metric.toUpperCase()} (${sourceLabel(srcA)} − ${sourceLabel(srcB)})${noWi ? " · run What-If first" : ""}`;
  } else if (metric === "sinr") {
    title.textContent = `Co-Channel SINR (${layerLbl})`;
  } else {
    title.textContent = `RSRP (${layerLbl})`;
  }
}

function refreshHeatmap() {
  if (!state.terrainMesh) return;
  const metric = $("view-metric").value;
  const view = $("view-mode").value;
  const earfcn = $("view-earfcn").value;
  const srcA = $("cmp-a").value;
  const srcB = $("cmp-b").value;
  const st = getActiveHeatmapStyle(metric, view);

  $("toolbar-delta-pair").classList.toggle("hidden", view !== "delta");
  updateLegend(metric, view);

  let url = `/api/heatmap?metric=${encodeURIComponent(metric)}&view=${encodeURIComponent(view)}&earfcn=${encodeURIComponent(earfcn)}`;
  url += `&cmap=${encodeURIComponent(st.cmap)}&nan_color=${encodeURIComponent(st.nanColor)}`;
  if (st.useCustomMin) url += `&vmin=${encodeURIComponent(st.vmin)}`;
  if (st.useCustomMax) url += `&vmax=${encodeURIComponent(st.vmax)}`;
  if (view === "delta") {
    url += `&source_a=${encodeURIComponent(srcA)}&source_b=${encodeURIComponent(srcB)}`;
  }
  url += `&t=${Date.now()}`;

  texLoader.load(
    url,
    (tex) => {
      tex.minFilter = st.isSparse ? THREE.NearestFilter : THREE.LinearFilter;
      tex.magFilter = st.isSparse ? THREE.NearestFilter : THREE.LinearFilter;
      const oldMap = state.terrainMesh.material.map;
      state.terrainMesh.material.map = tex;
      state.terrainMesh.material.needsUpdate = true;
      if (oldMap) oldMap.dispose();
      requestRender();
    },
    undefined,
    () => {
      showToast("Failed to load heatmap layer.");
    }
  );
}

async function refreshComparison() {
  const srcA = $("cmp-a").value;
  const srcB = $("cmp-b").value;
  const metric = $("view-metric").value;
  const earfcn = $("view-earfcn").value;

  try {
    const resp = await fetch(
      `/api/compare?source_a=${srcA}&source_b=${srcB}&metric=${metric}&earfcn=${earfcn}`
    );
    if (!resp.ok) throw new Error(await parseErrorMessage(resp));
    const d = await resp.json();

    const unit = metric === "rsrp" ? "dBm" : "dB";
    const wiNote =
      !d.has_whatif && (srcA === "whatif" || srcB === "whatif")
        ? ' · <span style="color:var(--warn)">No What-If active (showing active base)</span>'
        : "";
    let valNote = "";
    if (d.validation_a && d.validation_b && Number.isFinite(d.validation_a.mae_db) && Number.isFinite(d.validation_b.mae_db)) {
      const dMae = d.validation_a.mae_db - d.validation_b.mae_db;
      const maeCls = dMae < -0.02 ? "delta-pos" : dMae > 0.02 ? "delta-neg" : "";
      valNote = ` · Tier-1 MAE: ${d.validation_a.mae_db.toFixed(2)} vs ${d.validation_b.mae_db.toFixed(2)} dB (<span class="${maeCls}">${dMae >= 0 ? "+" : ""}${dMae.toFixed(2)}</span>)`;
    }
    $("cmp-sub").innerHTML =
      `<b>${sourceLabel(srcA)} − ${sourceLabel(srcB)}</b> (${metric.toUpperCase()}): ` +
      `Med ${fmtNum(d.median_a, 1)} vs ${fmtNum(d.median_b, 1)} ${unit}${valNote}${wiNote}`;

    const cards = [
      ["Paired Pixels", d.paired_pixels ? d.paired_pixels.toLocaleString() : "0"],
      ["Mean Δ (Bias)", fmtNum(d.mean_delta_db, 2, " dB"), true],
      ["Median Δ", fmtNum(d.median_delta_db, 2, " dB"), true],
      ["MAE |A − B|", fmtNum(d.mae_db, 2, " dB")],
      ["RMSE", fmtNum(d.rmse_db, 2, " dB")],
      ["Corr R / ≤6 dB", `${fmtNum(d.correlation, 3)} / ${fmtNum(d.pct_within_6db, 0, "%")}`],
    ];
    $("cmp-grid").innerHTML = cards
      .map(([lbl, val, signed]) => {
        const cls =
          signed && val !== "N/A"
            ? parseFloat(val) > 0.05
              ? "delta-pos"
              : parseFloat(val) < -0.05
              ? "delta-neg"
              : ""
            : "";
        return `<div class="kpi-box"><div class="kpi-label">${lbl}</div><div class="kpi-value ${cls}">${val}</div></div>`;
      })
      .join("");
  } catch (err) {
    $("cmp-sub").textContent = `Comparison error: ${err.message}`;
  }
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
    opt.textContent = s === "calibrated" ? "Mentor-Calibrated" : s === "baseline" ? "Raw Baseline" : sourceLabel(s);
    if (s === data.base_source) opt.selected = true;
    baseSel.appendChild(opt);
  });
  syncAvailableComparisonSources(data.available_sources);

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
  const prevCell = cellSel.value;
  cellSel.innerHTML = "";
  data.cells.forEach((c) => {
    const opt = document.createElement("option");
    opt.value = String(c.cell_id);
    opt.textContent = `CID ${c.cell_id} (eNB ${c.enb_id}, ${c.earfcn} ${c.band_name}, Az ${c.base_azimuth_deg}°, ET ${c.electrical_tilt_deg}°)`;
    cellSel.appendChild(opt);
  });
  if (prevCell && [...cellSel.options].some((o) => o.value === prevCell)) {
    cellSel.value = prevCell;
  }

  refreshAzimuthDropdown();
  refreshScopeInputs();
  syncSelectionFromSidebar();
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

  // Scope rule enforcement: azimuth only per sector, tilt only per cell
  const isSector = scope === "sector";
  const isCell = scope === "cell";
  $("wrap-sl-etilt").classList.toggle("hidden", isSector);
  $("wrap-sl-mtilt").classList.toggle("hidden", isSector);
  $("wrap-sl-az").classList.toggle("hidden", isCell);
  $("wrap-sl-power").classList.toggle("hidden", isCell);
  $("wrap-sl-height").classList.toggle("hidden", isCell);
  if (isSector) {
    $("sl-etilt").value = 0;
    $("sl-mtilt").value = 0;
  }
  if (isCell) {
    $("sl-az").value = 0;
    $("sl-power").value = 0;
    $("sl-height").value = 0;
  }
  updateSliderLabels();

  const note = $("scope-rule-note");
  if (isSector) {
    note.classList.remove("hidden");
    note.textContent = "Sector scope: Azimuth changes allowed (tilt is per cell).";
  } else if (isCell) {
    note.classList.remove("hidden");
    note.textContent = "Cell scope: Electrical & Mechanical Tilt only (azimuth is per sector).";
  } else {
    note.classList.add("hidden");
  }
}

function renderTelemetry(data) {
  const runPrefix = data.run_name && data.run_name !== "default" ? `[${data.run_name}] ` : "";
  if (data.validation_summary && data.validation_summary.tier1) {
    const t1 = data.validation_summary.tier1;
    $("val-badge").textContent = `${runPrefix}${data.base_source.toUpperCase()} | Tier-1 MAE ${fmtNum(t1.mae_db, 2, " dB")} | R=${fmtNum(t1.correlation, 3)}`;
  } else {
    $("val-badge").textContent = `${runPrefix}${data.base_source.toUpperCase()} (${data.cells.length} cells)`;
  }
  renderSidebarValidationCard(data);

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

function renderSidebarValidationCard(data) {
  const sub = $("val-error-sub");
  const grid = $("val-error-grid");
  if (!sub || !grid) return;

  const vs = data.validation_summary;
  if (!vs || !vs.tier1) {
    sub.textContent = "No validation report generated for this model yet. Click Full Results or run Stage 4 (Validate).";
    grid.innerHTML = "";
    return;
  }

  const t1 = vs.tier1;
  const bt1 = vs.baseline_tier1;
  const ct1 = vs.calibrated_tier1;
  const t2 = vs.tier2_scanner_known;
  const srcName = sourceLabel(data.base_source);
  let impHtml = "";
  if (bt1 && ct1 && Number.isFinite(bt1.mae_db) && Number.isFinite(ct1.mae_db)) {
    const dMae = ct1.mae_db - bt1.mae_db;
    const cls = dMae <= -0.02 ? "delta-pos" : dMae >= 0.02 ? "delta-neg" : "";
    impHtml = ` · Base→Cal: ${bt1.mae_db.toFixed(2)} → ${ct1.mae_db.toFixed(2)} dB (<span class="${cls}">${dMae >= 0 ? "+" : ""}${dMae.toFixed(2)}</span>)`;
  }
  sub.innerHTML = `<b>${srcName}</b> (n=${t1.count ? t1.count.toLocaleString() : "—"})${impHtml}`;

  if (vs.joint_paired?.length) {
    const title = document.createElement("div");
    title.textContent = vs.joint_accepted ? "Joint PSO selected" : "Calibrated model retained";
    sub.appendChild(title);
    for (const row of vs.joint_paired) {
      const line = document.createElement("div");
      const label = row.comparison === "materials_only" ? "Materials only" : "Overall";
      line.textContent = `${label} · seed ${row.seed} · n=${row.n} · MAE ${fmtNum(row.before_mae, 2)} → ${fmtNum(row.after_mae, 2)} dB · RMSE ${fmtNum(row.before_rmse, 2)} → ${fmtNum(row.after_rmse, 2)} dB`;
      sub.appendChild(line);
    }
  }

  const cards = [
    ["RSRP MAE (T1)", fmtNum(t1.mae_db, 2, " dB")],
    ["RMSE / Bias", `${fmtNum(t1.rmse_db, 2)} / ${fmtSigned(t1.bias_db, 2, " dB")}`],
    ["Correlation R", fmtNum(t1.correlation, 3)],
    ["Within ±6 / ±10 dB", `${fmtNum(t1.pct_within_6db, 0, "%")} / ${fmtNum(t1.pct_within_10db, 0, "%")}`],
    ["P50 / P90 |Err|", `${fmtNum(t1.p50_abs_err_db, 1)} / ${fmtNum(t1.p90_abs_err_db, 1)} dB`],
    ["Tier-2 Scanner MAE", t2 ? fmtNum(t2.mae_db, 2, " dB") : "N/A"],
  ];
  grid.innerHTML = cards
    .map(([lbl, val]) => `<div class="kpi-box"><div class="kpi-label">${lbl}</div><div class="kpi-value">${val}</div></div>`)
    .join("");
}

/* ---------------- Edit Queue & API Actions ---------------- */

function renderQueuedEdits() {
  $("edits-count").textContent = String(state.queuedEdits.length);
  const list = $("edits-list");
  if (state.queuedEdits.length === 0) {
    list.innerHTML =
      '<div style="color:var(--muted);font-size:11.5px;">No edits queued yet. Click a tower/sector/cell on the map or compose an edit above.</div>';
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

  const dp = scope === "cell" ? 0 : parseFloat($("sl-power").value);
  const det = scope === "sector" ? 0 : parseFloat($("sl-etilt").value);
  const dmt = scope === "sector" ? 0 : parseFloat($("sl-mtilt").value);
  const daz = scope === "cell" ? 0 : parseFloat($("sl-az").value);
  const dh = scope === "cell" ? 0 : parseFloat($("sl-height").value);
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
    if (["simulated", "baseline", "calibrated", "measured"].includes($("view-mode").value)) {
      $("view-mode").value = "whatif";
    }
    syncComparisonPair("a", "whatif", state.appState.base_source || "calibrated");
    renderTelemetry(state.appState);
    rebuildNetworkActors();
    renderSelectionHud();
    refreshHeatmap();
    refreshComparison();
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
    $("view-mode").value = "simulated";
    renderTelemetry(state.appState);
    rebuildNetworkActors();
    renderSelectionHud();
    refreshHeatmap();
    refreshComparison();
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
    $("view-mode").value = "simulated";
    populateSelectors(state.appState);
    renderTelemetry(state.appState);
    rebuildNetworkActors();
    refreshHeatmap();
    refreshComparison();
  } finally {
    setLoading(false);
  }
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
    $("view-mode").value = "simulated";
    buildGeometryMeshes(state.geometry);
    populateSelectors(state.appState);
    renderTelemetry(state.appState);
    rebuildNetworkActors();
    refreshHeatmap();
    refreshComparison();
    showToast(`Switched to run '${state.appState.run_name}'`);
  } catch (err) {
    showToast(`Failed to switch run: ${err.message}`);
  } finally {
    state.renderPaused = false;
    setLoading(false);
    requestRender();
  }
}

/* ---------------- Pipeline & Config Studio ---------------- */

function fillStudioFormFromConfig(cfg) {
  state.studioConfig = JSON.parse(JSON.stringify(cfg));
  const d = cfg.domain || {};
  const s = cfg.scene || {};
  const r = cfg.rf || {};
  const rt = cfg.ray_tracing || {};
  const cb = cfg.calibration_bounds || {};
  const v = cfg.validation || {};

  $("cfg-cx").value = d.center_x ?? 622408;
  $("cfg-cy").value = d.center_y ?? 482129;
  $("cfg-eval-half").value = d.eval_half_m ?? 1000;
  $("cfg-sim-half").value = d.sim_half_m ?? 2000;
  $("cfg-cell-size").value = d.cell_size_m ?? 10;
  $("cfg-rx-h").value = d.rx_height_m ?? 1.5;

  $("cfg-bldg-mat").value = s.building_material || "concrete";
  $("cfg-bldg-scat").value = s.building_scattering_coefficient ?? 0.4;
  $("cfg-terrain-step").value = s.terrain_step_m ?? 10;
  $("cfg-gnd-mat").value = s.ground_material || "very_dry_ground";
  $("cfg-gnd-scat").value = s.ground_scattering_coefficient ?? 0.0;
  $("cfg-bldg-min-h").value = s.building_min_height_m ?? 2.5;
  $("cfg-tx-clear").value = s.tx_roof_clearance_m ?? 1.5;

  const activeEarfcns = new Set((r.earfcns || []).map((x) => Number(x)));
  document.querySelectorAll(".cfg-earfcn-chk").forEach((chk) => {
    chk.checked = activeEarfcns.has(Number(chk.value));
  });
  $("cfg-feeder").value = r.feeder_loss_db ?? 0.0;
  $("cfg-noise").value = r.noise_floor_dbm ?? -125.0;
  $("cfg-veh-loss").value = r.vehicle_loss_db ?? 5.0;

  $("cfg-samples").value = rt.samples_per_tx ?? 2000000;
  $("cfg-max-depth").value = rt.max_depth ?? 5;
  $("cfg-seed").value = rt.seed ?? 42;
  $("cfg-los").checked = rt.los !== false;
  $("cfg-spec").checked = rt.specular_reflection !== false;
  $("cfg-diff").checked = rt.diffuse_reflection !== false;
  $("cfg-diffr").checked = rt.diffraction !== false;
  $("cfg-edge-diffr").checked = rt.edge_diffraction !== false;
  $("cfg-refr").checked = Boolean(rt.refraction);

  $("cfg-bnd-h").value = cb.height_m ?? 2.0;
  $("cfg-bnd-az").value = cb.azimuth_deg ?? 25.0;
  $("cfg-bnd-pw").value = cb.rs_power_dbm ?? 2.0;
  $("cfg-bnd-et").value = cb.electrical_tilt_deg ?? 2.0;

  $("cfg-min-meas").value = v.min_measured_rsrp_dbm ?? -125.0;
  $("cfg-min-sim").value = v.min_simulated_rsrp_dbm ?? -135.0;
  $("cfg-excl-indoor").checked = v.exclude_indoor_gnss !== false;
}

function readStudioFormIntoConfig() {
  const cfg = JSON.parse(JSON.stringify(state.studioConfig || {}));
  cfg.domain = {
    ...(cfg.domain || {}),
    center_x: parseFloat($("cfg-cx").value),
    center_y: parseFloat($("cfg-cy").value),
    eval_half_m: parseFloat($("cfg-eval-half").value),
    sim_half_m: parseFloat($("cfg-sim-half").value),
    cell_size_m: parseFloat($("cfg-cell-size").value),
    rx_height_m: parseFloat($("cfg-rx-h").value),
  };
  cfg.scene = {
    ...(cfg.scene || {}),
    building_material: $("cfg-bldg-mat").value,
    building_scattering_coefficient: parseFloat($("cfg-bldg-scat").value),
    terrain_step_m: parseFloat($("cfg-terrain-step").value),
    ground_material: $("cfg-gnd-mat").value,
    ground_scattering_coefficient: parseFloat($("cfg-gnd-scat").value),
    building_min_height_m: parseFloat($("cfg-bldg-min-h").value),
    tx_roof_clearance_m: parseFloat($("cfg-tx-clear").value),
  };
  const earfcns = [...document.querySelectorAll(".cfg-earfcn-chk")]
    .filter((c) => c.checked)
    .map((c) => parseInt(c.value, 10));
  cfg.rf = {
    ...(cfg.rf || {}),
    earfcns,
    feeder_loss_db: parseFloat($("cfg-feeder").value),
    noise_floor_dbm: parseFloat($("cfg-noise").value),
    vehicle_loss_db: parseFloat($("cfg-veh-loss").value),
  };
  cfg.ray_tracing = {
    ...(cfg.ray_tracing || {}),
    samples_per_tx: parseInt($("cfg-samples").value, 10),
    max_depth: parseInt($("cfg-max-depth").value, 10),
    seed: parseInt($("cfg-seed").value, 10),
    los: $("cfg-los").checked,
    specular_reflection: $("cfg-spec").checked,
    diffuse_reflection: $("cfg-diff").checked,
    diffraction: $("cfg-diffr").checked,
    edge_diffraction: $("cfg-edge-diffr").checked,
    refraction: $("cfg-refr").checked,
  };
  cfg.calibration_bounds = {
    height_m: parseFloat($("cfg-bnd-h").value),
    azimuth_deg: parseFloat($("cfg-bnd-az").value),
    rs_power_dbm: parseFloat($("cfg-bnd-pw").value),
    electrical_tilt_deg: parseFloat($("cfg-bnd-et").value),
  };
  cfg.validation = {
    min_measured_rsrp_dbm: parseFloat($("cfg-min-meas").value),
    min_simulated_rsrp_dbm: parseFloat($("cfg-min-sim").value),
    exclude_indoor_gnss: $("cfg-excl-indoor").checked,
  };
  return cfg;
}

function renderStudioRunsTable(runs, activeRun) {
  $("runs-tbody").innerHTML = runs
    .map((r) => {
      const bMae = fmtNum(r.baseline_mae_db, 2);
      const cMae = fmtNum(r.calibrated_mae_db, 2);
      const isCur = r.run_name === activeRun;
      const canLoad = r.has_baseline || r.has_calibrated;
      const loadBtn = canLoad
        ? `<button type="button" class="mini-btn" data-act="load-run" data-run="${r.run_name}" ${isCur ? "disabled" : ""}>${isCur ? "Active" : "Load"}</button>`
        : '<span style="color:var(--muted)">No sim</span>';
      const delBtn =
        r.run_name !== "default" && !isCur
          ? `<button type="button" class="mini-btn danger" data-act="del-run" data-run="${r.run_name}">Del</button>`
          : "";
      return `<tr>
        <td><b>${r.run_name}</b></td>
        <td>${r.eval_km}/${r.sim_km}km</td>
        <td>${bMae} → ${cMae}</td>
        <td style="white-space:nowrap">
          ${loadBtn}
          <button type="button" class="mini-btn" data-act="use-cfg" data-run="${r.run_name}">Cfg</button>
          ${delBtn}
        </td>
      </tr>`;
    })
    .join("");
}

function setStudioTab(mode) {
  state.studioMode = mode;
  $("tab-cfg-form").classList.toggle("active", mode === "form");
  $("tab-cfg-yaml").classList.toggle("active", mode === "yaml");
  $("cfg-form-wrap").classList.toggle("hidden", mode !== "form");
  $("cfg-yaml-wrap").classList.toggle("hidden", mode !== "yaml");
}

function setPipelineStagePreset(stagesList) {
  const want = new Set(stagesList);
  document.querySelectorAll(".pipe-stage-chk").forEach((chk) => {
    chk.checked = want.has(chk.value);
  });
}

async function openPipelineModal() {
  $("pipeline-modal").classList.remove("hidden");
  try {
    const resp = await fetch("/api/configs");
    if (!resp.ok) throw new Error(await parseErrorMessage(resp));
    const data = await resp.json();

    const sel = $("cfg-source-select");
    sel.innerHTML = "";
    data.config_files.forEach((f) => {
      const opt = document.createElement("option");
      opt.value = `file:${f}`;
      opt.textContent = `config/${f}`;
      sel.appendChild(opt);
    });
    data.runs.forEach((r) => {
      const opt = document.createElement("option");
      opt.value = `run:${r.run_name}`;
      opt.textContent = `run snapshot: ${r.run_name}`;
      sel.appendChild(opt);
    });

    fillStudioFormFromConfig(data.active_config);
    $("cfg-yaml-text").value = data.active_yaml;
    $("pipe-run-name").value = data.active_run === "default" ? "exp_gui_run" : data.active_run;
    renderStudioRunsTable(data.runs, data.active_run);
    phase2Studio.open(data);
  } catch (err) {
    showToast(`Failed to open Pipeline Studio: ${err.message}`);
  }
}

function closePipelineModal() {
  phase2Studio.close();
  $("pipeline-modal").classList.add("hidden");
  if (state.pipelinePollTimer) {
    clearInterval(state.pipelinePollTimer);
    state.pipelinePollTimer = null;
  }
}

async function loadSelectedConfigInStudio(explicitVal = null) {
  const val = explicitVal || $("cfg-source-select").value;
  let url = "/api/config";
  if (val.startsWith("run:")) {
    url += `?run_name=${encodeURIComponent(val.slice(4))}`;
  } else if (val.startsWith("file:")) {
    url += `?filename=${encodeURIComponent(val.slice(5))}`;
  }
  try {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(await parseErrorMessage(resp));
    const data = await resp.json();
    fillStudioFormFromConfig(data.config);
    $("cfg-yaml-text").value = data.raw_yaml;
    showToast(`Loaded config: ${data.name}`);
  } catch (err) {
    showToast(`Failed to load config: ${err.message}`);
  }
}

async function saveConfigFromStudio() {
  const filename = $("cfg-save-name").value.trim();
  if (!filename) {
    showToast("Enter a filename (e.g. exp_brick.yaml).");
    return;
  }
  const payload =
    state.studioMode === "yaml"
      ? { filename, raw_yaml: $("cfg-yaml-text").value }
      : { filename, config: readStudioFormIntoConfig() };

  try {
    const resp = await fetch("/api/save_config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) throw new Error(await parseErrorMessage(resp));
    const data = await resp.json();
    fillStudioFormFromConfig(data.config);
    $("cfg-yaml-text").value = data.raw_yaml;
    showToast(`Saved config/${data.saved}`);
    await openPipelineModal();
  } catch (err) {
    showToast(`Save failed: ${err.message}`);
  }
}

async function runPipelineFromStudio() {
  const runName = $("pipe-run-name").value.trim() || "default";
  const stages = [...document.querySelectorAll(".pipe-stage-chk")]
    .filter((c) => c.checked)
    .map((c) => c.value);
  if (!stages.length) {
    showToast("Select at least one stage to run.");
    return;
  }

  const payload = {
    run_name: runName,
    stages,
    ...(state.studioMode === "yaml"
      ? { raw_yaml: $("cfg-yaml-text").value }
      : { config: readStudioFormIntoConfig() }),
  };

  $("btn-pipe-run").disabled = true;
  $("btn-pipe-cancel").disabled = false;
  $("btn-pipe-load").classList.add("hidden");
  $("pipe-job-status").classList.remove("hidden");
  $("pipe-job-stage").textContent = "Submitting pipeline job...";
  $("pipe-job-log").textContent = "";
  state.renderPaused = true;

  try {
    const resp = await fetch("/api/run_pipeline", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) throw new Error(await parseErrorMessage(resp));
    if (state.pipelinePollTimer) clearInterval(state.pipelinePollTimer);
    state.pipelinePollTimer = setInterval(pollPipelineJob, 1200);
    await pollPipelineJob();
  } catch (err) {
    state.renderPaused = false;
    requestRender();
    $("btn-pipe-run").disabled = false;
    $("btn-pipe-cancel").disabled = true;
    $("pipe-job-stage").textContent = `Error: ${err.message}`;
    showToast(`Pipeline error: ${err.message}`);
  }
}

async function pollPipelineJob() {
  try {
    const resp = await fetch("/api/area_job_status");
    if (!resp.ok) return;
    const job = await resp.json();
    $("pipe-job-log").textContent = (job.log_tail || []).join("\n");
    $("pipe-job-log").scrollTop = $("pipe-job-log").scrollHeight;

    if (job.status === "running") {
      $("pipe-job-stage").textContent =
        `Running step ${job.stage_index}/${job.stage_total}: ${job.current_stage}...`;
    } else if (job.status === "done") {
      clearInterval(state.pipelinePollTimer);
      state.pipelinePollTimer = null;
      state.renderPaused = false;
      requestRender();
      $("btn-pipe-run").disabled = false;
      $("btn-pipe-cancel").disabled = true;
      $("pipe-job-stage").textContent = `Completed run '${job.run_name}'!`;
      $("btn-pipe-load").classList.remove("hidden");
      showToast(`Pipeline run '${job.run_name}' finished!`);
      const cfgResp = await fetch("/api/configs");
      if (cfgResp.ok) {
        const cd = await cfgResp.json();
        renderStudioRunsTable(cd.runs, cd.active_run);
      }
    } else if (job.status === "error" || job.status === "cancelled") {
      clearInterval(state.pipelinePollTimer);
      state.pipelinePollTimer = null;
      state.renderPaused = false;
      requestRender();
      $("btn-pipe-run").disabled = false;
      $("btn-pipe-cancel").disabled = true;
      $("pipe-job-stage").textContent = `${job.status.toUpperCase()}: ${job.error || ""}`;
    }
  } catch (_) {}
}

/* ---------------- Run Results & Validation Dashboard ---------------- */

function fmtSamplesCompact(n) {
  if (!Number.isFinite(n) || n <= 0) return "—";
  if (n >= 1e6) return `${(n / 1e6).toFixed(n % 1e6 === 0 ? 0 : 1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}k`;
  return String(n);
}

function fmtSigned(val, digits = 2, suffix = "") {
  if (val === null || val === undefined || !Number.isFinite(val)) return "N/A";
  return `${val >= 0 ? "+" : ""}${val.toFixed(digits)}${suffix}`;
}

function setResultsTab(tabName) {
  state.resultsTab = tabName;
  ["leaderboard", "error", "kpis", "plots"].forEach((t) => {
    const btn = $(`res-tab-${t}`);
    const panel = $(`res-panel-${t}`);
    if (btn) btn.classList.toggle("active", t === tabName);
    if (panel) panel.classList.toggle("hidden", t !== tabName);
  });
}

function setResultsSource(src) {
  state.resultsSource = src;
  $("res-src-cal").classList.toggle("active", src === "calibrated");
  $("res-src-base").classList.toggle("active", src === "baseline");
  renderResultsErrorTab();
  renderResultsKpisTab();
  renderResultsPlotsTab();
}

function getSelectedResultValData() {
  if (!state.resultsData || !state.resultsData.selected_run) return null;
  const sel = state.resultsData.selected_run;
  return state.resultsSource === "calibrated" ? sel.calibrated_validation : sel.baseline_validation;
}

function renderResultsLeaderboard() {
  const tbody = $("res-leaderboard-tbody");
  if (!tbody || !state.resultsData) return;
  const runs = state.resultsData.runs || [];
  const activeSel = state.resultsData.selected_run ? state.resultsData.selected_run.run_name : "";

  const calMaes = runs
    .map((r) => (r.calibrated && Number.isFinite(r.calibrated.tier1_mae_db) ? r.calibrated.tier1_mae_db : Infinity))
    .filter((v) => Number.isFinite(v));
  const bestCalMae = calMaes.length ? Math.min(...calMaes) : Infinity;

  tbody.innerHTML = runs
    .map((r) => {
      const m = r.calibrated || r.baseline;
      const baseMae = r.baseline ? r.baseline.tier1_mae_db : null;
      const calMae = r.calibrated ? r.calibrated.tier1_mae_db : null;
      const cs = r.config_summary || {};
      const cfgTxt = `${fmtSamplesCompact(cs.samples_per_tx)} / d=${cs.max_depth ?? "—"} / ${cs.building_material || "concrete"}`;
      const calDelta =
        Number.isFinite(r.delta_mae_db)
          ? ` (<span class="${r.delta_mae_db <= 0 ? "delta-pos" : "delta-neg"}">${fmtSigned(r.delta_mae_db, 2)}</span>)`
          : "";
      const calCls = Number.isFinite(calMae) && Math.abs(calMae - bestCalMae) < 1e-6 ? "best-cell" : "";
      const isInspected = r.run_name === activeSel;
      const canLoad = r.has_baseline || r.has_calibrated;
      return `<tr>
        <td><b>${r.run_name}</b>${isInspected ? ' <span class="tag-mod">VIEW</span>' : ""}</td>
        <td>${r.eval_km}/${r.sim_km}km (${r.cell_size_m}m)</td>
        <td>${cfgTxt}</td>
        <td>${fmtNum(baseMae, 2, " dB")}</td>
        <td class="${calCls}">${fmtNum(calMae, 2, " dB")}${calDelta}</td>
        <td>${m ? fmtNum(m.tier1_rmse_db, 2, " dB") : "N/A"}</td>
        <td>${m ? fmtSigned(m.tier1_bias_db, 2, " dB") : "N/A"}</td>
        <td>${m ? fmtNum(m.tier1_corr, 3) : "N/A"}</td>
        <td>${m ? fmtNum(m.tier1_within_6db, 1, "%") : "N/A"}</td>
        <td>${m ? fmtNum(m.rsrp_median_dbm, 1, " dBm") : "N/A"}</td>
        <td>${m ? fmtNum(m.sinr_mean_db, 2, " dB") : "N/A"}</td>
        <td>${m ? fmtNum(m.pct_sinr_ge_10db, 1, "%") : "N/A"}</td>
        <td>
          <button type="button" class="mini-btn" data-res-act="inspect" data-run="${r.run_name}">Inspect</button>
          ${canLoad ? `<button type="button" class="mini-btn" data-res-act="load" data-run="${r.run_name}">Load 3D</button>` : ""}
        </td>
      </tr>`;
    })
    .join("");
}

function renderResultsErrorTab() {
  const kpiWrap = $("res-err-kpis");
  const earfcnBody = $("res-err-earfcn-tbody");
  const t2Body = $("res-err-tier2-tbody");
  const splitWrap = $("res-cal-split-wrap");
  const splitBody = $("res-cal-split-tbody");
  if (!kpiWrap || !state.resultsData || !state.resultsData.selected_run) return;

  const sel = state.resultsData.selected_run;
  const val = getSelectedResultValData();
  const baseVal = sel.baseline_validation;
  const calVal = sel.calibrated_validation;

  if (!val || !val.tier1_per_cell) {
    kpiWrap.innerHTML = `<div class="kpi-box" style="grid-column:1/-1"><div class="kpi-value">No ${sourceLabel(state.resultsSource)} validation metrics found for '${sel.run_name}'. Run Stage 4 (Validate) in Pipeline & Config.</div></div>`;
    earfcnBody.innerHTML = "";
    t2Body.innerHTML = "";
    splitWrap.classList.add("hidden");
    return;
  }

  const t1 = val.tier1_per_cell.overall;
  const m = t1.metrics || {};
  const bm = (baseVal && baseVal.tier1_per_cell && baseVal.tier1_per_cell.overall.metrics) || null;
  const isCal = state.resultsSource === "calibrated";

  const deltaLine = (calV, baseV, unit, lowerIsBetter = true) => {
    if (!isCal || !Number.isFinite(calV) || !Number.isFinite(baseV)) return "";
    const d = calV - baseV;
    const good = lowerIsBetter ? d < -0.02 : d > 0.02;
    const cls = good ? "delta-pos" : (lowerIsBetter ? d > 0.02 : d < -0.02) ? "delta-neg" : "delta-neu";
    return `<div class="kpi-delta ${cls}">vs Base: ${fmtSigned(d, 2, unit)}</div>`;
  };

  const errCards = [
    ["RSRP MAE (Tier-1)", fmtNum(m.mae_db, 2, " dB"), deltaLine(m.mae_db, bm && bm.mae_db, " dB", true)],
    ["RSRP RMSE", fmtNum(m.rmse_db, 2, " dB"), deltaLine(m.rmse_db, bm && bm.rmse_db, " dB", true)],
    ["Mean Bias (Sim − Meas)", fmtSigned(m.bias_db, 2, " dB"), `<div class="kpi-delta delta-neu">n = ${(m.count || 0).toLocaleString()}</div>`],
    ["Correlation R", fmtNum(m.correlation, 3), deltaLine(m.correlation, bm && bm.correlation, "", false)],
    ["Within ±6 dB", fmtNum(m.pct_within_6db, 1, "%"), deltaLine(m.pct_within_6db, bm && bm.pct_within_6db, " pts", false)],
    ["Within ±10 dB", fmtNum(m.pct_within_10db, 1, "%"), deltaLine(m.pct_within_10db, bm && bm.pct_within_10db, " pts", false)],
    ["P50 / P90 |Err|", `${fmtNum(m.p50_abs_err_db, 1)} / ${fmtNum(m.p90_abs_err_db, 1)} dB`, ""],
    ["Scanner Hit % (T1)", fmtNum(t1.sim_hit_pct, 1, "%"), `<div class="kpi-delta delta-neu">${(t1.matched_rows || 0).toLocaleString()} matched</div>`],
  ];
  kpiWrap.innerHTML = errCards
    .map(([lbl, valTxt, sub]) => `<div class="kpi-box"><div class="kpi-label">${lbl}</div><div class="kpi-value">${valTxt}</div>${sub}</div>`)
    .join("");

  const byE = val.tier1_per_cell.by_earfcn || {};
  earfcnBody.innerHTML = Object.keys(byE)
    .sort((a, b) => Number(a) - Number(b))
    .map((ch) => {
      const e = byE[ch];
      const em = e.metrics || {};
      return `<tr>
        <td><b>${e.earfcn}</b> (${e.band_name})</td>
        <td>${(e.matched_rows || 0).toLocaleString()}</td>
        <td>${fmtNum(e.sim_hit_pct, 1, "%")}</td>
        <td><b>${fmtNum(em.mae_db, 2, " dB")}</b></td>
        <td>${fmtNum(em.rmse_db, 2, " dB")}</td>
        <td>${fmtSigned(em.bias_db, 2, " dB")}</td>
        <td>${fmtNum(em.correlation, 3)}</td>
        <td>${fmtNum(em.pct_within_6db, 1, "%")}</td>
        <td>${fmtNum(em.p90_abs_err_db, 1, " dB")}</td>
      </tr>`;
    })
    .join("");

  const t2 = val.tier2_best_server || {};
  const t2Rows = [
    ["Scanner Known Cells", t2.scanner_known_cells],
    ["Scanner All Op-A", t2.scanner_all_opA],
    ["Phone Known Cells (5dB loss)", t2.phone_known_cells],
    ["Phone All Op-A", t2.phone_all_opA],
  ];
  t2Body.innerHTML = t2Rows
    .map(([lbl, entry]) => {
      if (!entry || !entry.metrics) return "";
      const tm = entry.metrics;
      return `<tr>
        <td><b>${lbl}</b></td>
        <td>${(tm.count || 0).toLocaleString()}</td>
        <td>${fmtNum(tm.mae_db, 2, " dB")}</td>
        <td>${fmtNum(tm.rmse_db, 2, " dB")}</td>
        <td>${fmtSigned(tm.bias_db, 2, " dB")}</td>
        <td>${fmtNum(tm.correlation, 3)}</td>
        <td>${fmtNum(tm.pct_within_6db, 1, "%")}</td>
      </tr>`;
    })
    .join("");

  const rep = sel.calibration_report;
  if (rep && rep.raw_baseline_split && rep.calibrated_split) {
    splitWrap.classList.remove("hidden");
    $("res-cal-split-title").textContent =
      `Calibration 70/30 Split (${rep.sectors_geometry_tuned}/${rep.sectors_active_ge30_train} sectors tuned, ${rep.cells_power_tuned} cells pwr-tuned)`;
    splitBody.innerHTML = ["train", "holdout"]
      .map((sp) => {
        const rm = rep.raw_baseline_split[sp] || {};
        const cm = rep.calibrated_split[sp] || {};
        const dM = Number.isFinite(cm.mae_db) && Number.isFinite(rm.mae_db) ? cm.mae_db - rm.mae_db : null;
        const dCls = Number.isFinite(dM) && dM <= 0 ? "delta-pos" : "delta-neg";
        return `<tr>
          <td><b>${sp.toUpperCase()}</b></td>
          <td>${fmtNum(rm.mae_db, 2, " dB")}</td>
          <td><b>${fmtNum(cm.mae_db, 2, " dB")}</b></td>
          <td class="${dCls}">${fmtSigned(dM, 2, " dB")}</td>
          <td>${fmtSigned(cm.bias_db, 2, " dB")}</td>
          <td>${fmtNum(cm.correlation, 3)}</td>
          <td>${fmtNum(cm.pct_within_6db, 1, "%")}</td>
        </tr>`;
      })
      .join("");
  } else {
    splitWrap.classList.add("hidden");
  }
}

function renderResultsKpisTab() {
  const kpiWrap = $("res-cov-kpis");
  const tbody = $("res-cov-earfcn-tbody");
  if (!kpiWrap || !state.resultsData || !state.resultsData.selected_run) return;

  const sel = state.resultsData.selected_run;
  const val = getSelectedResultValData();
  const baseVal = sel.baseline_validation;
  const isCal = state.resultsSource === "calibrated";

  if (!val || !val.outdoor_kpis || !val.outdoor_kpis.composite) {
    kpiWrap.innerHTML = `<div class="kpi-box" style="grid-column:1/-1"><div class="kpi-value">No ${sourceLabel(state.resultsSource)} outdoor KPIs found for '${sel.run_name}'.</div></div>`;
    tbody.innerHTML = "";
    return;
  }

  const c = val.outdoor_kpis.composite;
  const bc = (baseVal && baseVal.outdoor_kpis && baseVal.outdoor_kpis.composite) || null;
  const dStr = (cur, prev, unit, higherBetter = true) => {
    if (!isCal || !Number.isFinite(cur) || !Number.isFinite(prev)) return "";
    const d = cur - prev;
    const good = higherBetter ? d > 0.02 : d < -0.02;
    const cls = good ? "delta-pos" : (higherBetter ? d < -0.02 : d > 0.02) ? "delta-neg" : "delta-neu";
    return `<div class="kpi-delta ${cls}">vs Base: ${fmtSigned(d, 2, unit)}</div>`;
  };

  const covCards = [
    ["Outdoor Hit %", fmtNum(c.outdoor_hit_pct, 1, "%"), dStr(c.outdoor_hit_pct, bc && bc.outdoor_hit_pct, " pts", true)],
    ["RSRP Median", fmtNum(c.rsrp_median_dbm, 2, " dBm"), dStr(c.rsrp_median_dbm, bc && bc.rsrp_median_dbm, " dB", true)],
    ["RSRP Mean", fmtNum(c.rsrp_mean_dbm, 2, " dBm"), dStr(c.rsrp_mean_dbm, bc && bc.rsrp_mean_dbm, " dB", true)],
    ["RSRP >= -95 dBm", fmtNum(c.pct_rsrp_ge_neg95, 1, "%"), dStr(c.pct_rsrp_ge_neg95, bc && bc.pct_rsrp_ge_neg95, " pts", true)],
    ["SINR Mean", fmtNum(c.sinr_mean_db, 2, " dB"), dStr(c.sinr_mean_db, bc && bc.sinr_mean_db, " dB", true)],
    ["SINR Median", fmtNum(c.sinr_median_db, 2, " dB"), dStr(c.sinr_median_db, bc && bc.sinr_median_db, " dB", true)],
    ["SINR >= 10 dB", fmtNum(c.pct_sinr_ge_10db, 1, "%"), dStr(c.pct_sinr_ge_10db, bc && bc.pct_sinr_ge_10db, " pts", true)],
    ["Lit SINR < 0 dB", fmtNum(c.pct_lit_sinr_lt_0db, 1, "%"), dStr(c.pct_lit_sinr_lt_0db, bc && bc.pct_lit_sinr_lt_0db, " pts", false)],
  ];
  kpiWrap.innerHTML = covCards
    .map(([lbl, v, sub]) => `<div class="kpi-box"><div class="kpi-label">${lbl}</div><div class="kpi-value">${v}</div>${sub}</div>`)
    .join("");

  const perE = val.outdoor_kpis.per_earfcn || {};
  tbody.innerHTML = Object.keys(perE)
    .sort((a, b) => Number(a) - Number(b))
    .map((ch) => {
      const k = perE[ch];
      return `<tr>
        <td><b>${ch}</b></td>
        <td>${fmtNum(k.outdoor_hit_pct, 1, "%")}</td>
        <td>${fmtNum(k.rsrp_mean_dbm, 1, " dBm")}</td>
        <td><b>${fmtNum(k.rsrp_median_dbm, 1, " dBm")}</b></td>
        <td>${fmtNum(k.rsrp_p10_dbm, 1)} / ${fmtNum(k.rsrp_p90_dbm, 1)}</td>
        <td>${fmtNum(k.pct_rsrp_ge_neg95, 1, "%")}</td>
        <td><b>${fmtNum(k.sinr_mean_db, 2, " dB")}</b></td>
        <td>${fmtNum(k.sinr_median_db, 2, " dB")}</td>
        <td>${fmtNum(k.pct_sinr_ge_10db, 1, "%")}</td>
        <td>${fmtNum(k.pct_lit_sinr_lt_0db, 1, "%")}</td>
      </tr>`;
    })
    .join("");
}

function renderResultsPlotsTab() {
  const pillsEl = $("res-plot-pills");
  const img = $("res-plot-img");
  const empty = $("res-plot-empty");
  const openA = $("res-plot-open");
  if (!pillsEl || !state.resultsData || !state.resultsData.selected_run) return;

  const sel = state.resultsData.selected_run;
  const plots = state.resultsSource === "calibrated" ? (sel.calibrated_plots || []) : (sel.baseline_plots || []);
  if (plots.length === 0) {
    pillsEl.innerHTML = "";
    img.classList.add("hidden");
    openA.classList.add("hidden");
    empty.classList.remove("hidden");
    return;
  }

  if (!plots.includes(state.resultsPlot)) {
    state.resultsPlot = plots.includes("validation_dashboard.png") ? "validation_dashboard.png" : plots[0];
  }

  pillsEl.innerHTML = plots
    .map((fn) => {
      const activeCls = fn === state.resultsPlot ? " active" : "";
      return `<button type="button" class="tab-btn${activeCls}" data-plot-file="${fn}">${fn.replace(".png", "")}</button>`;
    })
    .join("");

  const plotUrl = `/api/results/plot?run_name=${encodeURIComponent(sel.run_name)}&source=${encodeURIComponent(state.resultsSource)}&filename=${encodeURIComponent(state.resultsPlot)}&t=${Date.now()}`;
  empty.classList.add("hidden");
  openA.classList.remove("hidden");
  openA.href = plotUrl;
  img.classList.remove("hidden");
  img.src = plotUrl;
}

function renderResultsAll() {
  if (!state.resultsData || !state.resultsData.selected_run) return;
  const sel = state.resultsData.selected_run;
  const runSel = $("res-run-select");
  if (runSel) {
    runSel.innerHTML = "";
    (state.resultsData.runs || []).forEach((r) => {
      const opt = document.createElement("option");
      opt.value = r.run_name;
      opt.textContent = `${r.run_name} (${r.eval_km}km)`;
      if (r.run_name === sel.run_name) opt.selected = true;
      runSel.appendChild(opt);
    });
  }

  const hasCal = Boolean(sel.calibrated_validation);
  const hasBase = Boolean(sel.baseline_validation);
  $("res-src-cal").disabled = !hasCal;
  $("res-src-base").disabled = !hasBase;
  if (state.resultsSource === "calibrated" && !hasCal && hasBase) {
    state.resultsSource = "baseline";
  } else if (state.resultsSource === "baseline" && !hasBase && hasCal) {
    state.resultsSource = "calibrated";
  }
  $("res-src-cal").classList.toggle("active", state.resultsSource === "calibrated");
  $("res-src-base").classList.toggle("active", state.resultsSource === "baseline");

  const cs = sel.config_summary || {};
  $("results-modal-sub").textContent =
    `Run '${sel.run_name}' (${sel.eval_km}/${sel.sim_km} km, ${sel.cell_size_m} m grid) | ` +
    `${fmtSamplesCompact(cs.samples_per_tx)} rays/TX | max_depth=${cs.max_depth ?? "—"} | ${cs.building_material || "concrete"}`;

  renderResultsLeaderboard();
  renderResultsErrorTab();
  renderResultsKpisTab();
  renderResultsPlotsTab();
}

async function fetchAndRenderResults(runName = null) {
  const url = runName ? `/api/results?run_name=${encodeURIComponent(runName)}` : "/api/results";
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(await parseErrorMessage(resp));
  state.resultsData = await resp.json();
  renderResultsAll();
}

async function openResultsModal(runName = null, initialTab = null) {
  $("results-modal").classList.remove("hidden");
  if (initialTab) setResultsTab(initialTab);
  try {
    await fetchAndRenderResults(runName);
  } catch (err) {
    showToast(`Failed to load run results: ${err.message}`);
  }
}

function closeResultsModal() {
  $("results-modal").classList.add("hidden");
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

  const ctr = mapCoordsToCanvas(cx, cy, ex, w, h);
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(ctr.px - 7, ctr.py);
  ctx.lineTo(ctr.px + 7, ctr.py);
  ctx.moveTo(ctr.px, ctr.py - 7);
  ctx.lineTo(ctr.px, ctr.py + 7);
  ctx.stroke();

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
  state.renderPaused = true;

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
    state.renderPaused = false;
    requestRender();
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
      state.renderPaused = false;
      requestRender();
      $("btn-start-area-job").disabled = false;
      $("area-job-stage").textContent = `Completed '${job.run_name}'! Ready to load into 3D view.`;
      $("btn-load-area-job").classList.remove("hidden");
      showToast(`Area run '${job.run_name}' finished!`);
    } else if (job.status === "error" || job.status === "cancelled") {
      clearInterval(state.areaPollTimer);
      state.areaPollTimer = null;
      state.renderPaused = false;
      requestRender();
      $("btn-start-area-job").disabled = false;
      $("area-job-stage").textContent = `${job.status.toUpperCase()}: ${job.error || ""}`;
    }
  } catch (_) {}
}

/* ---------------- Event Binding & Bootstrap ---------------- */

function bindEvents() {
  ["sl-power", "sl-etilt", "sl-mtilt", "sl-az", "sl-height"].forEach((id) => {
    $(id).addEventListener("input", updateSliderLabels);
  });

  $("edit-scope").addEventListener("change", () => {
    refreshScopeInputs();
    syncSelectionFromSidebar(true);
  });
  $("edit-enb").addEventListener("change", () => {
    refreshAzimuthDropdown();
    syncSelectionFromSidebar(true);
  });
  $("edit-azimuth").addEventListener("change", () => syncSelectionFromSidebar(true));
  $("edit-cell").addEventListener("change", () => syncSelectionFromSidebar(true));
  $("btn-focus-selected").addEventListener("click", () => focusSelectedActor(true));

  $("selection-cells").addEventListener("click", (evt) => {
    const btn = evt.target.closest("[data-cell-id]");
    if (!btn) return;
    selectCellById(parseInt(btn.dataset.cellId, 10), true, true);
  });

  $("btn-add-edit").addEventListener("click", addCurrentEdit);
  $("btn-clear-sliders").addEventListener("click", zeroSliders);
  $("btn-run-whatif").addEventListener("click", runWhatIf);
  $("btn-reset").addEventListener("click", resetScenario);
  $("btn-export").addEventListener("click", exportScenario);
  $("base-source").addEventListener("change", switchBaseModel);

  $("view-metric").addEventListener("change", () => {
    refreshHeatmap();
    refreshComparison();
  });
  $("view-mode").addEventListener("change", () => {
    refreshHeatmap();
    if ($("view-mode").value === "delta") {
      refreshComparison();
    }
  });
  $("view-earfcn").addEventListener("change", () => {
    refreshHeatmap();
    refreshComparison();
  });

  // 3-Way Delta comparison controls (sync sidebar <-> toolbar and display delta map)
  const onCmpChange = (side, aVal, bVal, forceDeltaView = true) => {
    syncComparisonPair(side, aVal, bVal);
    refreshComparison();
    if (forceDeltaView) {
      $("view-mode").value = "delta";
    }
    if ($("view-mode").value === "delta") refreshHeatmap();
  };
  $("cmp-a").addEventListener("change", () => onCmpChange("a", $("cmp-a").value, $("cmp-b").value, true));
  $("cmp-b").addEventListener("change", () => onCmpChange("b", $("cmp-a").value, $("cmp-b").value, true));
  $("tb-cmp-a").addEventListener("change", () => onCmpChange("a", $("tb-cmp-a").value, $("tb-cmp-b").value, true));
  $("tb-cmp-b").addEventListener("change", () => onCmpChange("b", $("tb-cmp-a").value, $("tb-cmp-b").value, true));
  $("btn-cmp-swap").addEventListener("click", () => {
    const curA = $("cmp-a").value;
    const curB = $("cmp-b").value;
    onCmpChange("a", curB, curA, true);
  });
  document.querySelectorAll("[data-cmp-pair]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const activeSrc = state.appState ? state.appState.base_source : "calibrated";
      const [rawA, rawB] = btn.dataset.cmpPair.split(",");
      const a = rawA === "active" ? activeSrc : rawA;
      const b = rawB === "active" ? activeSrc : rawB;
      onCmpChange("a", a, b, true);
    });
  });
  $("btn-cmp-map").addEventListener("click", () => {
    $("view-mode").value = "delta";
    refreshComparison();
    refreshHeatmap();
  });

  // Color & Palette Studio
  $("btn-color-panel").addEventListener("click", () => {
    $("color-popover").classList.toggle("hidden");
  });
  $("btn-color-close").addEventListener("click", () => {
    $("color-popover").classList.add("hidden");
  });
  document.querySelectorAll("[data-theme-preset]").forEach((btn) => {
    btn.addEventListener("click", () => applyColorPreset(btn.dataset.themePreset));
  });
  [
    ["clr-cmap-rsrp", "cmapRsrp", true],
    ["clr-cmap-sinr", "cmapSinr", true],
    ["clr-cmap-delta", "cmapDelta", true],
    ["clr-vmin", "vmin", true],
    ["clr-vmax", "vmax", true],
    ["clr-buildings", "buildings", false],
    ["clr-tower", "tower", false],
    ["clr-sector", "sector", false],
    ["clr-modified", "modified", false],
    ["clr-selected", "selected", false],
    ["clr-sel-cell", "selCell", false],
    ["clr-bg", "bg", false],
    ["clr-nan", "nan", true],
  ].forEach(([elId, key, isHeatmap]) => {
    const el = $(elId);
    if (!el) return;
    const handler = () => {
      state.colors[key] = el.value;
      saveColors();
      if (isHeatmap) {
        refreshHeatmap();
      } else {
        applySceneColors();
      }
    };
    el.addEventListener("input", handler);
    el.addEventListener("change", handler);
  });
  $("btn-clr-auto-scale").addEventListener("click", () => {
    state.colors.vmin = "";
    state.colors.vmax = "";
    $("clr-vmin").value = "";
    $("clr-vmax").value = "";
    saveColors();
    refreshHeatmap();
  });
  $("btn-color-reset").addEventListener("click", () => {
    applyColorPreset("midnight");
    showToast("Reset palette & 3D scene colors to defaults.");
  });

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
    cancelCameraAnimation();
    const scale = state.geometry ? Math.max(1.0, state.geometry.terrain.size_m / 2000.0) : 1.0;
    state.camera.position.set(0, -1650 * scale, 1350 * scale);
    state.controls.target.set(0, 0, 0);
    state.controls.update();
    requestRender();
  });
  $("btn-cam-2d").addEventListener("click", () => {
    cancelCameraAnimation();
    const scale = state.geometry ? Math.max(1.0, state.geometry.terrain.size_m / 2000.0) : 1.0;
    state.camera.position.set(0, -10 * scale, 2550 * scale);
    state.controls.target.set(0, 0, 0);
    state.controls.update();
    requestRender();
  });

  $("run-select").addEventListener("change", () => switchRun($("run-select").value));

  // Pipeline & Config Studio
  $("btn-pipeline-studio").addEventListener("click", openPipelineModal);
  $("btn-pipeline-close").addEventListener("click", closePipelineModal);
  $("btn-cfg-load").addEventListener("click", () => loadSelectedConfigInStudio());
  $("tab-cfg-form").addEventListener("click", () => setStudioTab("form"));
  $("tab-cfg-yaml").addEventListener("click", () => setStudioTab("yaml"));
  $("btn-cfg-save").addEventListener("click", saveConfigFromStudio);
  $("btn-preset-simval").addEventListener("click", () => setPipelineStagePreset(["simulate", "validate"]));
  $("btn-preset-simcal").addEventListener("click", () => setPipelineStagePreset(["simulate", "validate", "calibrate"]));
  $("btn-preset-rebuild").addEventListener("click", () => setPipelineStagePreset(["prepare", "build_scene", "simulate", "validate"]));
  $("btn-preset-full").addEventListener("click", () => setPipelineStagePreset(["prepare", "build_scene", "simulate", "validate", "calibrate", "test"]));
  $("btn-pipe-run").addEventListener("click", runPipelineFromStudio);
  $("btn-pipe-cancel").addEventListener("click", async () => {
    await fetch("/api/cancel_job", { method: "POST" });
  });
  $("btn-pipe-load").addEventListener("click", async () => {
    const rName = $("pipe-run-name").value.trim() || "default";
    closePipelineModal();
    await switchRun(rName);
  });
  $("runs-tbody").addEventListener("click", async (evt) => {
    const btn = evt.target.closest("[data-act]");
    if (!btn) return;
    const act = btn.dataset.act;
    const rName = btn.dataset.run;
    if (act === "load-run") {
      closePipelineModal();
      await switchRun(rName);
    } else if (act === "use-cfg") {
      await loadSelectedConfigInStudio(`run:${rName}`);
      $("pipe-run-name").value = rName;
    } else if (act === "del-run") {
      if (!confirm(`Delete saved run '${rName}'?`)) return;
      const resp = await fetch(`/api/runs/${encodeURIComponent(rName)}`, { method: "DELETE" });
      if (!resp.ok) {
        showToast(`Delete failed: ${await parseErrorMessage(resp)}`);
        return;
      }
      showToast(`Deleted run '${rName}'`);
      await openPipelineModal();
      const stResp = await fetch("/api/state");
      if (stResp.ok) {
        state.appState = await stResp.json();
        populateSelectors(state.appState);
      }
    }
  });

  // Run Results & Validation Dashboard
  $("btn-results-dashboard").addEventListener("click", () => openResultsModal());
  $("btn-open-results-inline").addEventListener("click", () => openResultsModal(null, "error"));
  $("btn-results-close").addEventListener("click", closeResultsModal);
  $("res-run-select").addEventListener("change", () => fetchAndRenderResults($("res-run-select").value));
  $("res-src-cal").addEventListener("click", () => setResultsSource("calibrated"));
  $("res-src-base").addEventListener("click", () => setResultsSource("baseline"));
  ["leaderboard", "error", "kpis", "plots"].forEach((t) => {
    $(`res-tab-${t}`).addEventListener("click", () => setResultsTab(t));
  });
  $("btn-res-load-run").addEventListener("click", async () => {
    const rName = $("res-run-select").value;
    closeResultsModal();
    await switchRun(rName);
  });
  $("res-leaderboard-tbody").addEventListener("click", async (evt) => {
    const btn = evt.target.closest("[data-res-act]");
    if (!btn) return;
    const act = btn.dataset.resAct;
    const rName = btn.dataset.run;
    if (act === "inspect") {
      await fetchAndRenderResults(rName);
      setResultsTab("error");
    } else if (act === "load") {
      closeResultsModal();
      await switchRun(rName);
    }
  });
  $("res-plot-pills").addEventListener("click", (evt) => {
    const btn = evt.target.closest("[data-plot-file]");
    if (!btn) return;
    state.resultsPlot = btn.dataset.plotFile;
    renderResultsPlotsTab();
  });

  // Vienna Area Picker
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

async function bootstrap() {
  initThree();
  bindEvents();
  syncColorInputsFromState();
  syncComparisonPair("a", "calibrated", "baseline");
  updateSliderLabels();
  setLoading(true, "Loading 3D terrain, buildings & simulation cache...");
  try {
    const [stResp, geoResp] = await Promise.all([fetch("/api/state"), fetch("/api/geometry")]);
    state.appState = await stResp.json();
    state.geometry = await geoResp.json();
    buildGeometryMeshes(state.geometry);
    populateSelectors(state.appState);
    renderTelemetry(state.appState);
    applySceneColors();
    refreshHeatmap();
    refreshComparison();
  } catch (err) {
    showToast(`Failed to initialize GUI: ${err.message}`);
  } finally {
    setLoading(false);
  }
}

window.addEventListener("DOMContentLoaded", bootstrap);
