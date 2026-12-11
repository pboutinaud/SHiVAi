/* SHiVAi interactive report: subject page.
 * Data come from data.js (window.SHIVA_SUBJECT, window.SHIVA_VOLUMES); NiiVue from niivue.umd.js.
 * Nothing is fetched: the page works from file:// and never sends images anywhere.
 * Exception: a report built with --link_images has relative links (window.SHIVA_LINKS) to the
 * images in the results folder instead, fetched from the same local server as the page. */
(function () {
  'use strict';
  const S = window.SHIVA_SUBJECT;
  const VOL = window.SHIVA_VOLUMES || {};
  const LINKS = window.SHIVA_LINKS || {};
  const NV = window.niivue;
  const $ = (id) => document.getElementById(id);
  const MAX_ROWS = 1000;
  const HL_COLOR = [255, 230, 0];

  const state = {
    space: null,          // 't1' or 'swi'
    marker: null,         // active table tab
    selected: null,       // {marker, label}
    sortKey: 'volume_mm3',
    sortDir: -1,
    visible: {},          // marker -> overlay shown
    opacity: 0.7,
    viewers: {},          // image key -> {nv, markerIdx}
    zoom: null,           // {nv, space, bgIdx, markerIdx, orig}
    rows: [],             // rows shown in the table
    removed: {},          // marker -> Set of cluster labels removed after review
    base: {},             // marker -> Int32Array, labels as in the file (file voxel order)
    labels: {},           // marker -> Int32Array, labels after the splits (shared by every view)
    geom: {},             // marker -> grid: dims, zooms, affine, RAS mapping
    splits: {},           // marker -> [{label, newLabel, mode, strokes: [{axis, value, idx}]}]
    baseRows: {},         // marker -> cluster rows as built (before splits)
    split: null,          // split in progress: {marker, label, mode, strokes, prev, result}
  };

  const markerKeys = Object.keys(S.markers);

  // ---------- review: removed clusters, remembered in this browser only ----------
  const STORE_KEY = `shiva_web_report:${S.results || ''}:${S.subject_id}:removed`;
  markerKeys.forEach((m) => { state.removed[m] = new Set(); });
  try {
    const saved = JSON.parse(localStorage.getItem(STORE_KEY) || '{}');
    Object.entries(saved).forEach(([m, labels]) => {
      if (state.removed[m]) labels.forEach((l) => state.removed[m].add(l));
    });
  } catch (err) { /* storage unavailable: start with nothing removed */ }
  function storeRemoved() {
    const out = {};
    markerKeys.forEach((m) => { if (state.removed[m].size) out[m] = [...state.removed[m]].sort((a, b) => a - b); });
    try {
      if (Object.keys(out).length) localStorage.setItem(STORE_KEY, JSON.stringify(out));
      else localStorage.removeItem(STORE_KEY);
    } catch (err) { /* not persisted */ }
  }
  // Splits are stored as the drawn voxels (run-length encoded) and recomputed on load.
  const SPLIT_KEY = `shiva_web_report:${S.results || ''}:${S.subject_id}:splits`;
  let storedSplits = {};
  try { storedSplits = JSON.parse(localStorage.getItem(SPLIT_KEY) || '{}'); } catch (err) { storedSplits = {}; }
  markerKeys.forEach((m) => {
    state.splits[m] = [];
    state.baseRows[m] = S.markers[m].clusters.map((r) => ({ ...r }));
  });
  function rle(idx) {
    const v = Array.from(new Set(idx)).sort((a, b) => a - b);
    const out = [];
    for (let i = 0; i < v.length;) {
      let j = i;
      while (j + 1 < v.length && v[j + 1] === v[j] + 1) j++;
      out.push(v[i], j - i + 1);
      i = j + 1;
    }
    return out;
  }
  function unrle(r) {
    const out = [];
    for (let i = 0; i < r.length; i += 2) for (let k = 0; k < r[i + 1]; k++) out.push(r[i] + k);
    return out;
  }
  function storeSplits() {
    const out = {};
    markerKeys.forEach((m) => {
      if (state.splits[m].length) {
        out[m] = state.splits[m].map((sp) => ({
          label: sp.label, newLabel: sp.newLabel, mode: sp.mode,
          strokes: sp.strokes.map((st) => ({ axis: st.axis, value: st.value, rle: rle(st.idx) })),
        }));
      }
    });
    try {
      if (Object.keys(out).length) localStorage.setItem(SPLIT_KEY, JSON.stringify(out));
      else localStorage.removeItem(SPLIT_KEY);
    } catch (err) { /* not persisted */ }
  }
  const spaceOf = (m) => S.markers[m].space;
  const fmt = (v, d = 1) => (v === undefined || v === null || v === '') ? '' : Number(v).toFixed(d);
  const hexToRgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  const spaceName = (sp) => (sp === 'swi' ? 'SWI crop' : 'T1 crop');

  // ---------- header ----------
  if (S.failed_qc && S.failed_qc.length) {
    $('qc-badge').hidden = false;
    $('qc-badge').title = `Outside the cohort range for: ${S.failed_qc.join(', ')} (results_summary/preproc_qc)`;
  }
  if (S.pdf_report) { $('pdf-link').href = S.pdf_report; $('pdf-link').hidden = false; }
  if (S.warnings && S.warnings.length) {
    $('warnings').textContent = S.warnings.join(' ');
    $('warnings').hidden = false;
  }
  const hasImages = S.has_images && !!NV && Object.keys(S.image_names).length > 0;
  if (!hasImages) document.body.classList.add('no-images');

  markerKeys.forEach((m) => { state.visible[m] = true; });
  const toggles = $('overlay-toggles');
  markerKeys.forEach((m) => {
    const info = S.markers[m];
    const lab = document.createElement('label');
    lab.className = 'check';
    lab.title = `${info.long} overlay`;
    lab.innerHTML = `<input type="checkbox" checked data-marker="${m}"> <span class="swatch" style="background:${info.color}"></span> ${info.name}`;
    lab.querySelector('input').addEventListener('change', (e) => {
      state.visible[m] = e.target.checked;
      applyOpacity();
    });
    toggles.appendChild(lab);
  });
  $('opacity').addEventListener('input', (e) => { state.opacity = parseFloat(e.target.value); applyOpacity(); });

  const spaces = Object.keys(S.spaces).sort((a, b) => (a === 't1' ? -1 : 1));
  if (spaces.length > 1) {
    spaces.forEach((sp) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.dataset.space = sp;
      b.textContent = spaceName(sp);
      b.title = sp === 'swi' ? 'SWI and microbleeds (SWI space)' : 'T1, FLAIR, PVS, WMH and lacunes (T1 space)';
      b.addEventListener('click', () => setSpace(sp));
      $('space-tabs').appendChild(b);
    });
  }

  // ---------- NiiVue helpers ----------
  function addColormaps(nv) {
    markerKeys.forEach((m) => {
      const [r, g, b] = hexToRgb(S.markers[m].color);
      nv.addColormap(`shiva_${m}`, { R: [0, r, r], G: [0, g, g], B: [0, b, b], A: [0, 255, 255], I: [0, 1, 255] });
      // highlight map (cal 0-3): 1 = other clusters (dim), 2 = selected cluster (yellow),
      // 3 = the part a split would separate (white)
      const [hr, hg, hb] = HL_COLOR;
      nv.addColormap(`shiva_hl_${m}`, {
        R: [0, r, r, hr, hr, 255, 255], G: [0, g, g, hg, hg, 255, 255], B: [0, b, b, hb, hb, 255, 255],
        A: [0, 120, 120, 255, 255, 255, 255], I: [0, 1, 120, 121, 210, 211, 255],
      });
    });
  }

  const hasVolume = (key) => Boolean(VOL[key] || LINKS[key]);
  const fetching = {};

  function toBase64(bytes) {
    let s = '';
    for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    return btoa(s);
  }

  // --link_images: fetch the file from the results folder once, then use it like an embedded one.
  async function ensureVolume(key) {
    if (VOL[key] || !LINKS[key]) return VOL[key] || null;
    if (!fetching[key]) {
      fetching[key] = fetch(LINKS[key]).then(async (res) => {
        if (!res.ok) throw new Error(`${decodeURIComponent(LINKS[key])}: HTTP ${res.status}`);
        VOL[key] = toBase64(new Uint8Array(await res.arrayBuffer()));
        return VOL[key];
      });
    }
    return fetching[key];
  }

  async function loadVolume(key, opts) {
    const b64 = await ensureVolume(key);
    if (!b64) return null;
    const gz = LINKS[key] ? /\.gz$/i.test(LINKS[key]) : true;
    return NV.NVImage.loadFromBase64({ base64: b64, name: `${key}.nii${gz ? '.gz' : ''}`, ...opts });
  }

  // Mouse: left click = crosshair, Shift+left or middle drag = pan, right drag = contrast,
  // Ctrl/Cmd + wheel (or a trackpad pinch) = zoom, wheel = slice
  const DRAG = { contrast: 1, pan: 3, crosshair: 8 };
  function makeNV(canvas, extra = {}) {
    const nv = new NV.Niivue({
      backColor: [0, 0, 0, 1], show3Dcrosshair: false, isColorbar: false, crosshairWidth: 1,
      crosshairColor: [0.25, 0.95, 0.45, 0.85], crosshairGap: 10, isResizeCanvas: true,
      isDragDropEnabled: false,
      dragMode: DRAG.contrast,
      ...extra,
    });
    nv.attachToCanvas(canvas);
    nv.opts.mouseEventConfig = { // not taken by the constructor
      leftButton: { primary: DRAG.crosshair, withShift: DRAG.pan, withCtrl: DRAG.crosshair },
      rightButton: DRAG.contrast,
      centerButton: DRAG.pan,
    };
    // NiiVue zooms on the wheel only in pan mode: switch to it for this one event
    canvas.parentElement.addEventListener('wheel', (e) => {
      if (!(e.ctrlKey || e.metaKey)) return;
      e.preventDefault();
      nv.opts.dragMode = DRAG.pan;
      setTimeout(() => { nv.opts.dragMode = DRAG.contrast; }, 0);
    }, { capture: true, passive: false });
    return nv;
  }

  const MAIN_LAYOUT = [
    { sliceType: 0, position: [0, 0, 1, 0.64] },     // axial, large
    { sliceType: 1, position: [0, 0.64, 0.5, 0.36] }, // coronal
    { sliceType: 2, position: [0.5, 0.64, 0.5, 0.36] }, // sagittal
  ];
  const ZOOM_LAYOUT = [
    { sliceType: 0, position: [0, 0, 1 / 3, 1] },
    { sliceType: 1, position: [1 / 3, 0, 1 / 3, 1] },
    { sliceType: 2, position: [2 / 3, 0, 1 / 3, 1] },
  ];

  // While splitting, the zoom view is larger: the drawing slice (axial) on the left, the other two on the right
  const SPLIT_ZOOM_LAYOUT = [
    { sliceType: 0, position: [0, 0, 2 / 3, 1] },
    { sliceType: 1, position: [2 / 3, 0, 1 / 3, 0.5] },
    { sliceType: 2, position: [2 / 3, 0.5, 1 / 3, 0.5] },
  ];

  // contrast of each background image as loaded, restored by Reset view (right-drag changes it)
  const initialContrast = new Map();
  function resetContrast(nv) {
    let changed = false;
    nv.volumes.forEach((vol) => {
      const c = initialContrast.get(vol);
      if (c && (vol.cal_min !== c[0] || vol.cal_max !== c[1])) { [vol.cal_min, vol.cal_max] = c; changed = true; }
    });
    if (changed) nv.updateGLVolume();
  }

  async function buildViewers() {
    const grid = $('viewer-grid');
    for (const sp of spaces) {
      for (const key of S.spaces[sp].images) {
        const box = document.createElement('div');
        box.className = 'viewer';
        box.dataset.space = sp;
        box.innerHTML = `<div class="vlabel">${S.image_names[key]}</div><canvas></canvas>`;
        grid.appendChild(box);
        const nv = makeNV(box.querySelector('canvas'));
        addColormaps(nv);
        const bg = await loadVolume(key, { colormap: 'gray' });
        nv.addVolume(bg);
        initialContrast.set(bg, [bg.cal_min, bg.cal_max]);
        const markerIdx = {};
        for (const m of S.spaces[sp].markers) {
          const lab = await loadVolume(`lab_${m}`, { colormap: `shiva_${m}`, cal_min: 0, cal_max: 1, trustCalMinMax: true, opacity: state.opacity });
          if (lab) { nv.addVolume(lab); markerIdx[m] = nv.volumes.length - 1; initMarker(m, lab); }
        }
        nv.setInterpolation(true);
        nv.setCustomLayout(MAIN_LAYOUT);
        nv.onLocationChange = (loc) => onLocation(sp, key, loc);
        state.viewers[key] = { nv, markerIdx, space: sp, box };
      }
      // keep panels of the same space in step (crosshair, zoom, pan)
      const group = Object.values(state.viewers).filter((v) => v.space === sp).map((v) => v.nv);
      group.forEach((nv) => {
        const others = group.filter((o) => o !== nv);
        if (others.length) nv.broadcastTo(others, { '2d': true, '3d': true });
      });
    }
  }

  async function buildZoom(sp) {
    if (state.zoom && state.zoom.space === sp) return;
    if (!state.zoom) {
      const nv = makeNV($('cv-zoom'), { crosshairColor: [0.25, 0.95, 0.45, 0.6], crosshairGap: 18, isOrientationTextVisible: false });
      addColormaps(nv);
      nv.setInterpolation(true);
      state.zoom = { nv };
    }
    const z = state.zoom;
    while (z.nv.volumes.length) z.nv.removeVolume(z.nv.volumes[z.nv.volumes.length - 1]);
    z.space = sp; z.bgIdx = {}; z.markerIdx = {};
    for (const key of S.spaces[sp].images) {
      const v = await loadVolume(key, { colormap: 'gray', opacity: 0 });
      z.nv.addVolume(v); z.bgIdx[key] = z.nv.volumes.length - 1;
      initialContrast.set(v, [v.cal_min, v.cal_max]);
    }
    for (const m of S.spaces[sp].markers) {
      const v = await loadVolume(`lab_${m}`, { colormap: `shiva_hl_${m}`, cal_min: 0, cal_max: 3, trustCalMinMax: true, opacity: 0 });
      if (!v) continue;
      z.nv.addVolume(v); z.markerIdx[m] = z.nv.volumes.length - 1;
    }
    z.nv.setCustomLayout(ZOOM_LAYOUT);
    const sel = $('zoom-bg');
    sel.innerHTML = S.spaces[sp].images.map((k) => `<option value="${k}">${S.image_names[k]}</option>`).join('');
  }

  function zoomBackground(key) {
    const z = state.zoom;
    if (!z) return;
    Object.entries(z.bgIdx).forEach(([k, i]) => { z.nv.volumes[i].opacity = (k === key ? 1 : 0); });
    // NiiVue draws the first volume as background: move the chosen one there
    const vol = z.nv.volumes[z.bgIdx[key]];
    z.nv.setVolume(vol, 0);
    z.bgIdx = {}; z.markerIdx = {};
    z.nv.volumes.forEach((v, i) => {
      const name = v.name.replace('.nii.gz', '');
      if (name.startsWith('lab_')) z.markerIdx[name.slice(4)] = i; else z.bgIdx[name] = i;
    });
    z.nv.updateGLVolume();
  }
  $('zoom-bg').addEventListener('change', (e) => zoomBackground(e.target.value));

  // Show the current labels (after splits) in the main viewers, without the removed clusters
  // (the zoom keeps showing the selected one, in yellow)
  function applyRemoval(m) {
    if (!hasImages || !state.labels[m]) return;
    const rem = state.removed[m];
    const lab = state.labels[m];
    Object.values(state.viewers).forEach((v) => {
      const i = v.markerIdx[m];
      if (i === undefined) return;
      const img = v.nv.volumes[i].img;
      for (let k = 0; k < lab.length; k++) img[k] = rem.has(lab[k]) ? 0 : lab[k];
      v.nv.updateGLVolume();
    });
    const z = state.zoom;
    if (z && z.marker === m && z.row) updateZoom(m, z.row, { keepView: true });
  }

  function setRemoved(m, label, removed) {
    if (removed) state.removed[m].add(label); else state.removed[m].delete(label);
    storeRemoved();
    applyRemoval(m);
    renderRows();
    updateReviewBar();
  }

  function updateReviewBar() {
    const m = state.marker;
    const n = m ? state.removed[m].size : 0;
    const ns = m ? state.splits[m].length : 0;
    const total = markerKeys.reduce((a, k) => a + state.removed[k].size + state.splits[k].length, 0);
    const name = m ? S.markers[m].name : '';
    const done = [n ? `${n} removed` : '', ns ? `${ns} split` : ''].filter(Boolean).join(', ');
    $('rm-count').textContent = done
      ? `${name}: ${done}` + (total > n + ns ? ' (more edits in other markers)' : '')
      : (total ? `No ${name} edit (edits in other markers)` : 'Tick clusters to remove them; Split divides the selected one');
    $('restore-all').hidden = n === 0;
    $('undo-split').hidden = ns === 0;
    const save = $('save-clean');
    save.disabled = !m || !hasVolume(`lab_${m}`);
    save.title = save.disabled
      ? 'No label map in this report (built with --no_images)'
      : `Download labelled_${m} (${name}) with the removed clusters set to 0 and the split parts under their new labels`;
    $('save-label').textContent = m ? `Save cleaned ${name}` : 'Save cleaned';
  }

  function applyOpacity() {
    Object.values(state.viewers).forEach(({ nv, markerIdx }) => {
      Object.entries(markerIdx).forEach(([m, i]) => nv.setOpacity(i, state.visible[m] ? state.opacity : 0));
    });
    // the zoomed view shows only the selected cluster's marker, with the same opacity and toggle
    const z = state.zoom;
    if (z && z.marker && z.markerIdx[z.marker] !== undefined) {
      z.nv.setOpacity(z.markerIdx[z.marker], state.visible[z.marker] ? state.opacity : 0);
    }
  }

  function setSpace(sp) {
    if (!hasImages) { state.space = sp; return Promise.resolve(); }
    state.space = sp;
    document.querySelectorAll('#space-tabs button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.space === sp)));
    Object.values(state.viewers).forEach((v) => { v.box.style.display = v.space === sp ? '' : 'none'; });
    requestAnimationFrame(() => Object.values(state.viewers).forEach((v) => { if (v.space === sp) v.nv.resizeListener(); }));
    return buildZoom(sp);
  }

  // The 2D views span NiiVue's volumeObject3D extents; the visible range is (extent - pan) / zoom,
  // so pan = centre - zoom * target puts the target in the middle of every tile.
  function extents(nv) {
    const o = nv.volumeObject3D || nv.volumes[0];
    const lo = o.extentsMin || nv.volumes[0].extentsMinOrtho;
    const hi = o.extentsMax || nv.volumes[0].extentsMaxOrtho;
    return { centre: [0, 1, 2].map((i) => (lo[i] + hi[i]) / 2), fov: Math.max(...[0, 1, 2].map((i) => hi[i] - lo[i])) };
  }

  // NiiVue places the crosshair in its RAS-reoriented voxel grid and draws the slices of that grid.
  // Going through millimetres (mm2frac) can round to a neighbouring voxel when the affine is oblique,
  // so a thin cluster can vanish from one plane. Convert the cluster's file voxel to that grid instead,
  // using the volume's own native-to-RAS mapping (img2RASstep: +/- the native stride of each axis).
  function voxToFrac(nv, vox) {
    const vol = nv.volumes[0];
    const d = vol.hdr.dims;
    const strides = [1, d[1], d[1] * d[2]];
    const ras = [0, 1, 2].map((j) => {
      const step = vol.img2RASstep[j];
      const a = strides.indexOf(Math.abs(step));
      return step > 0 ? vox[a] : d[a + 1] - 1 - vox[a];
    });
    return vol.convertVox2Frac(ras);
  }

  // Move the crosshair to a cluster voxel; returns its position in display millimetres.
  function moveTo(nv, vox) {
    const frac = voxToFrac(nv, vox);
    nv.scene.crosshairPos = [frac[0], frac[1], frac[2]];
    nv.drawScene();
    return Array.from(nv.frac2mm(nv.scene.crosshairPos)).slice(0, 3);
  }


  // ---------- labels, cluster geometry and splits ----------
  // NiiVue keeps each image in file voxel order (img) and knows its RAS-reoriented grid
  // (dimsRAS, img2RASstart/step), which is the grid of its drawing bitmap.
  function initMarker(m, vol) {
    if (state.base[m]) return;
    const h = vol.hdr;
    const slope = h.scl_slope;
    const scale = Number.isFinite(slope) && slope !== 0 && slope !== 1 ? slope : 1;
    const base = new Int32Array(vol.img.length);
    for (let k = 0; k < base.length; k++) base[k] = Math.round(vol.img[k] * scale);
    const zooms = [1, 2, 3].map((i) => Math.abs(h.pixDims[i]) || 1);
    state.base[m] = base;
    state.labels[m] = base.slice();
    state.geom[m] = {
      dims: [h.dims[1], h.dims[2], Math.max(1, h.dims[3])],
      zooms,
      voxvol: zooms[0] * zooms[1] * zooms[2],
      affine: h.affine.map((r) => Array.from(r)),
      step: Array.from(vol.img2RASstep),
      start: Array.from(vol.img2RASstart),
      dimsRAS: Array.from(vol.dimsRAS).slice(1, 4),
    };
  }

  function voxOf(g, k) {
    const [nx, ny] = g.dims;
    return [k % nx, Math.floor(k / nx) % ny, Math.floor(k / (nx * ny))];
  }
  // file voxel index -> RAS grid coordinates (as in voxToFrac)
  function rasOf(g, k) {
    const vox = voxOf(g, k);
    const strides = [1, g.dims[0], g.dims[0] * g.dims[1]];
    return [0, 1, 2].map((j) => {
      const st = g.step[j];
      const a = strides.indexOf(Math.abs(st));
      return st > 0 ? vox[a] : g.dims[a] - 1 - vox[a];
    });
  }
  // RAS grid coordinates -> file voxel index (NiiVue's own formula)
  function nativeOfRas(g, x, y, z) {
    return g.start[0] + x * g.step[0] + g.start[1] + y * g.step[1] + g.start[2] + z * g.step[2];
  }

  function clusterVoxels(m, label) {
    const lab = state.labels[m];
    const out = [];
    for (let k = 0; k < lab.length; k++) if (lab[k] === label) out.push(k);
    return out;
  }

  const r2 = (v) => Math.round(v * 100) / 100;
  // Same fields as the Python cluster table (clusters.py)
  function rowFor(m, label, idx, extra) {
    const g = state.geom[m];
    const A = g.affine;
    const mm = (v) => [0, 1, 2].map((r) => A[r][0] * v[0] + A[r][1] * v[1] + A[r][2] * v[2] + A[r][3]);
    const sum = [0, 0, 0];
    const lo = [Infinity, Infinity, Infinity];
    const hi = [-Infinity, -Infinity, -Infinity];
    idx.forEach((k) => {
      const v = voxOf(g, k);
      for (let i = 0; i < 3; i++) { sum[i] += v[i]; lo[i] = Math.min(lo[i], v[i]); hi[i] = Math.max(hi[i], v[i]); }
    });
    const n = idx.length;
    const c = sum.map((v) => v / n);
    let best = null;
    let bestD = Infinity;
    idx.forEach((k) => {
      const v = voxOf(g, k);
      const d = (v[0] - c[0]) ** 2 + (v[1] - c[1]) ** 2 + (v[2] - c[2]) ** 2;
      if (d < bestD) { bestD = d; best = v; }
    });
    return {
      label, voxels: n, volume_mm3: Math.round(n * g.voxvol * 1000) / 1000, region: extra.region || '',
      centroid_vox: c.map(r2), centroid_mm: mm(c).map(r2), peak_vox: best, peak_mm: mm(best).map(r2),
      bbox_vox: [lo, hi], extent_mm: [0, 1, 2].map((i) => r2((hi[i] - lo[i] + 1) * g.zooms[i])),
      split_from: extra.split_from,
    };
  }

  // Rebuild the cluster list of a marker: the rows as built, with each split cluster
  // recomputed and the separated parts added (they keep the region of the cluster they came from).
  function recomputeRows(m) {
    const rows = state.baseRows[m].map((r) => ({ ...r }));
    const splits = state.splits[m];
    if (splits.length && state.labels[m]) {
      const info = new Map(rows.map((r) => [r.label, { region: r.region }]));
      splits.forEach((sp) => {
        const parent = info.get(sp.label) || { region: '' };
        info.set(sp.label, { ...parent, changed: true });
        info.set(sp.newLabel, { region: parent.region, split_from: sp.label, changed: true });
      });
      const vox = new Map();
      info.forEach((v, l) => { if (v.changed) vox.set(l, []); });
      const lab = state.labels[m];
      for (let k = 0; k < lab.length; k++) {
        const l = lab[k];
        if (l) { const list = vox.get(l); if (list) list.push(k); }
      }
      const out = rows.filter((r) => !vox.has(r.label));
      vox.forEach((idx, l) => { if (idx.length) out.push(rowFor(m, l, idx, info.get(l))); });
      out.sort((a, b) => b.volume_mm3 - a.volume_mm3 || a.label - b.label);
      S.markers[m].clusters = out;
    } else {
      S.markers[m].clusters = rows;
    }
    const tab = document.querySelector(`#marker-tabs button[data-marker="${m}"] .count`);
    if (tab) tab.textContent = S.markers[m].clusters.length;
  }

  // Assign every voxel of a cluster to the nearer seed set, distances measured through the
  // cluster (26-connected breadth-first growth). Ties go to A. Returns owner (1 = A, 2 = B) and distance.
  function grow(g, vox, seedsA, seedsB) {
    const pos = new Map();
    vox.forEach((k, i) => pos.set(k, i));
    const owner = new Int8Array(vox.length);
    const dist = new Int32Array(vox.length);
    const queue = new Int32Array(vox.length);
    let head = 0;
    let tail = 0;
    [[seedsA, 1], [seedsB, 2]].forEach(([seeds, o]) => seeds.forEach((k) => {
      const i = pos.get(k);
      if (i !== undefined && !owner[i]) { owner[i] = o; queue[tail++] = i; }
    }));
    const [nx, ny, nz] = g.dims;
    const plane = nx * ny;
    while (head < tail) {
      const i = queue[head++];
      const [x, y, z] = voxOf(g, vox[i]);
      for (let dz = -1; dz <= 1; dz++) {
        if (z + dz < 0 || z + dz >= nz) continue;
        for (let dy = -1; dy <= 1; dy++) {
          if (y + dy < 0 || y + dy >= ny) continue;
          for (let dx = -1; dx <= 1; dx++) {
            if ((!dx && !dy && !dz) || x + dx < 0 || x + dx >= nx) continue;
            const j = pos.get(vox[i] + dx + dy * nx + dz * plane);
            if (j === undefined || owner[j]) continue;
            owner[j] = owner[i]; dist[j] = dist[i] + 1; queue[tail++] = j;
          }
        }
      }
    }
    return { owner, dist };
  }

  // Split a cluster with the drawn strokes. 'grow': the cluster voxels inside the drawing are seeds of
  // the part to separate, the cluster's other voxels on the drawn slices are seeds of the rest, and
  // every voxel goes to the nearer seeds through the cluster. 'cut': the drawing is extended straight
  // through all slices. Returns {a: voxels of the separated part, n: cluster size} or {error}.
  function splitCluster(m, label, strokes, mode) {
    const g = state.geom[m];
    const vox = clusterVoxels(m, label);
    if (vox.length < 2) return { error: `Cluster #${label} has a single voxel: nothing to split.` };
    let a;
    let note = '';
    if (mode === 'cut') {
      const masks = strokes.map((st) => {
        const o = [0, 1, 2].filter((i) => i !== st.axis);
        const set = new Set(st.idx.map((k) => { const r = rasOf(g, k); return r[o[0]] * 65536 + r[o[1]]; }));
        return { o, set };
      });
      a = vox.filter((k) => {
        const r = rasOf(g, k);
        return masks.some(({ o, set }) => set.has(r[o[0]] * 65536 + r[o[1]]));
      });
    } else {
      const drawn = new Set();
      strokes.forEach((st) => st.idx.forEach((k) => drawn.add(k)));
      const seedsA = vox.filter((k) => drawn.has(k));
      if (!seedsA.length) return { error: `The drawing does not touch cluster #${label}: circle part of it (yellow).` };
      let seedsB = vox.filter((k) => {
        if (drawn.has(k)) return false;
        const r = rasOf(g, k);
        return strokes.some((st) => r[st.axis] === st.value);
      });
      if (!seedsB.length) {
        // the drawing covers the whole cluster on its slice(s): grow the rest from the far end
        const { dist } = grow(g, vox, seedsA, []);
        const far = dist.reduce((mx, d) => Math.max(mx, d), 0);
        if (far < 2) return { error: 'The drawing covers the whole cluster.' };
        seedsB = vox.filter((k, i) => dist[i] === far);
        note = ' (the drawing covers the cluster on this slice: the rest grows from its far end)';
      }
      const { owner } = grow(g, vox, seedsA, seedsB);
      a = vox.filter((k, i) => owner[i] === 1);
    }
    if (!a.length) return { error: `The drawing does not touch cluster #${label}.` };
    if (a.length === vox.length) return { error: 'The drawing would take the whole cluster: circle only the part to separate.' };
    return { a, n: vox.length, note };
  }

  function maxLabel(m) {
    const lab = state.labels[m];
    let mx = 0;
    for (let k = 0; k < lab.length; k++) if (lab[k] > mx) mx = lab[k];
    return mx;
  }

  // Recompute the labels from the file and the list of splits (after undo, or on load)
  function replaySplits(m) {
    if (!state.base[m]) return;
    state.labels[m] = state.base[m].slice();
    state.splits[m] = state.splits[m].filter((sp) => {
      const res = splitCluster(m, sp.label, sp.strokes, sp.mode);
      if (res.error) { console.warn(`split of #${sp.label} not reapplied: ${res.error}`); return false; }
      const lab = state.labels[m];
      res.a.forEach((k) => { lab[k] = sp.newLabel; });
      return true;
    });
    recomputeRows(m);
  }

  // ---------- selection ----------
  async function selectCluster(marker, label, { scroll = true, fromViewer = false } = {}) {
    const row = S.markers[marker].clusters.find((c) => c.label === label);
    if (!row) return;
    if (state.split && (state.split.marker !== marker || state.split.label !== label)) endSplit();
    state.selected = { marker, label };
    updateSplitBar();
    if (state.marker !== marker) setMarkerTab(marker, false);
    renderRows();
    const tr = document.querySelector(`#cluster-rows tr[data-label="${label}"]`);
    if (tr && scroll) tr.scrollIntoView({ block: 'nearest' });
    const info = S.markers[marker];
    $('zoom-title').innerHTML = `<span class="swatch" style="background:${info.color}"></span> <b>${info.name} #${row.label}</b> · ${fmt(row.volume_mm3)} mm³${row.region ? ' · ' + escapeHtml(row.region) : ''}`;
    if (!hasImages) return;
    const sp = spaceOf(marker);
    if (state.space !== sp) await setSpace(sp);
    if (!fromViewer) Object.values(state.viewers).forEach((v) => { if (v.space === sp) moveTo(v.nv, row.peak_vox); });
    updateZoom(marker, row);
  }

  function updateZoom(marker, row, { keepView = false } = {}) {
    const z = state.zoom;
    if (!z) return;
    Object.entries(z.markerIdx).forEach(([m, i]) => {
      const vol = z.nv.volumes[i];
      if (m === marker) {
        const labels = state.labels[m];
        const img = vol.img;
        const lab = row.label;
        const rem = state.removed[m];
        for (let k = 0; k < labels.length; k++) {
          const o = labels[k];
          img[k] = o === 0 ? 0 : (o === lab ? 2 : (rem.has(o) ? 0 : 1));
        }
        const sp = state.split;
        if (sp && sp.result && sp.marker === m && sp.label === lab) sp.result.a.forEach((k) => { img[k] = 3; });
        vol.cal_min = 0; vol.cal_max = 3;
        vol.opacity = state.visible[m] ? state.opacity : 0;
      } else {
        vol.opacity = 0;
      }
    });
    z.marker = marker;
    z.row = row;
    const ref = S.markers[marker].ref;
    const bgKey = z.bgIdx[ref] !== undefined ? ref : Object.keys(z.bgIdx)[0];
    $('zoom-bg').value = bgKey;
    zoomBackground(bgKey);
    if (keepView) { z.nv.drawScene(); return; }
    const ext = Math.max(...row.extent_mm, 1);
    const { centre: c, fov } = extents(z.nv);
    const zoom = Math.min(8, Math.max(1.5, fov / Math.max(28, 3 * ext)));
    const mm = moveTo(z.nv, row.peak_vox);
    z.nv.scene.pan2Dxyzmm = [c[0] - zoom * mm[0], c[1] - zoom * mm[1], c[2] - zoom * mm[2], zoom];
    z.nv.drawScene();
  }

  function onLocation(sp, key, loc) {
    const parts = [];
    if (loc && loc.mm) parts.push(`mm ${Array.from(loc.mm).slice(0, 3).map((v) => v.toFixed(1)).join(', ')}`);
    if (loc && loc.vox) parts.push(`voxel ${Array.from(loc.vox).slice(0, 3).join(', ')}`);
    const v = state.viewers[key];
    const hits = [];
    if (loc && loc.values) {
      Object.entries(v.markerIdx).forEach(([m, i]) => {
        const val = loc.values[i] && Math.round(loc.values[i].value);
        if (val > 0) hits.push([m, val]);
      });
    }
    hits.forEach(([m, val]) => parts.push(`${S.markers[m].name} #${val}`));
    $('locbar').textContent = parts.join('   ·   ');
    if (hits.length) {
      const pick = hits.find(([m]) => m === state.marker) || hits[0];
      if (!state.selected || state.selected.marker !== pick[0] || state.selected.label !== pick[1]) {
        selectCluster(pick[0], pick[1], { fromViewer: true });
      }
    }
  }

  // ---------- table ----------
  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  function setMarkerTab(m, render = true) {
    state.marker = m;
    document.querySelectorAll('#marker-tabs button').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.marker === m)));
    const regions = [...new Set(S.markers[m].clusters.map((c) => c.region).filter(Boolean))].sort();
    const sel = $('f-region');
    sel.innerHTML = '<option value="">All</option>' + regions.map((r) => `<option>${escapeHtml(r)}</option>`).join('');
    sel.disabled = regions.length === 0;
    document.querySelector('.clusters').style.setProperty('--mc', S.markers[m].color);
    if (render) renderRows();
    updateReviewBar();
  }

  function renderRows() {
    const m = state.marker;
    if (!m) { $('cluster-rows').innerHTML = '<tr class="more"><td colspan="5">No clusters were segmented for this subject.</td></tr>'; return; }
    const all = S.markers[m].clusters;
    const region = $('f-region').value;
    const minVol = parseFloat($('f-minvol').value) || 0;
    let rows = all.filter((c) => (!region || c.region === region) && c.volume_mm3 >= minVol);
    const k = state.sortKey;
    const dir = state.sortDir;
    rows.sort((a, b) => {
      let x = a[k]; let y = b[k];
      if (k === 'peak_mm') { x = a.peak_mm[2]; y = b.peak_mm[2]; }
      if (typeof x === 'string') return dir * x.localeCompare(y);
      return dir * (x - y);
    });
    state.rows = rows;
    $('f-count').textContent = `${rows.length} of ${all.length} cluster${all.length === 1 ? '' : 's'}`;
    const sel = state.selected && state.selected.marker === m ? state.selected.label : null;
    const shown = rows.slice(0, MAX_ROWS);
    const rem = state.removed[m];
    let out = shown.map((c) => {
      const cls = [c.label === sel ? 'selected' : '', rem.has(c.label) ? 'removed' : ''].join(' ').trim();
      return `<tr data-label="${c.label}"${cls ? ` class="${cls}"` : ''}>`
      + `<td class="rm"><input type="checkbox" data-rm="${c.label}"${rem.has(c.label) ? ' checked' : ''} aria-label="Remove cluster ${c.label}" title="Remove this cluster from the cleaned map"></td>`
      + `<td class="num">${c.label}${c.split_from ? ` <span class="muted from" title="Split from cluster ${c.split_from}">&larr;${c.split_from}</span>` : ''}</td>`
      + `<td class="num">${fmt(c.volume_mm3)}</td>`
      + `<td class="region" title="${escapeHtml(c.region)}">${escapeHtml(c.region)}</td>`
      + `<td class="num">${c.peak_mm.map((v) => v.toFixed(0)).join(', ')}</td></tr>`;
    }).join('');
    if (rows.length > MAX_ROWS) out += `<tr class="more"><td colspan="5">${rows.length - MAX_ROWS} more: raise the minimum volume or pick a region.</td></tr>`;
    if (!rows.length) out = '<tr class="more"><td colspan="5">No clusters match.</td></tr>';
    $('cluster-rows').innerHTML = out;
    document.querySelectorAll('.clusters th[data-key]').forEach((th) => {
      th.setAttribute('aria-sort', th.dataset.key === k ? (dir > 0 ? 'ascending' : 'descending') : 'none');
    });
  }

  $('cluster-rows').addEventListener('change', (e) => {
    const box = e.target.closest('input[data-rm]');
    if (box) setRemoved(state.marker, parseInt(box.dataset.rm, 10), box.checked);
  });
  $('cluster-rows').addEventListener('click', (e) => {
    if (e.target.closest('input[data-rm], td.rm')) return; // the checkbox does not move the viewers
    const tr = e.target.closest('tr[data-label]');
    if (tr) selectCluster(state.marker, parseInt(tr.dataset.label, 10), { scroll: false });
  });
  document.querySelectorAll('.clusters th[data-key]').forEach((th) => th.addEventListener('click', () => {
    const k = th.dataset.key;
    if (state.sortKey === k) state.sortDir *= -1; else { state.sortKey = k; state.sortDir = (k === 'region' || k === 'label' ? 1 : -1); }
    renderRows();
  }));
  $('f-region').addEventListener('change', renderRows);
  $('f-minvol').addEventListener('input', renderRows);
  $('table-wrap').addEventListener('keydown', (e) => {
    if ((e.key === 'x' || e.key === 'Delete') && state.selected && state.selected.marker === state.marker) {
      e.preventDefault();
      const { marker, label } = state.selected;
      setRemoved(marker, label, !state.removed[marker].has(label));
      return;
    }
    if (!['ArrowDown', 'ArrowUp', 'j', 'k'].includes(e.key) || !state.rows.length) return;
    e.preventDefault();
    const cur = state.selected && state.selected.marker === state.marker
      ? state.rows.findIndex((r) => r.label === state.selected.label) : -1;
    const step = (e.key === 'ArrowDown' || e.key === 'j') ? 1 : -1;
    const next = Math.max(0, Math.min(Math.min(state.rows.length, MAX_ROWS) - 1, cur + step));
    selectCluster(state.marker, state.rows[next].label);
  });

  markerKeys.forEach((m) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.dataset.marker = m;
    b.setAttribute('role', 'tab');
    b.innerHTML = `<span class="swatch" style="background:${S.markers[m].color}"></span> ${S.markers[m].name} <span class="muted count">${S.markers[m].clusters.length}</span>`;
    b.title = S.markers[m].long;
    b.addEventListener('click', () => {
      setMarkerTab(m);
      if (hasImages && spaceOf(m) !== state.space) setSpace(spaceOf(m));
    });
    $('marker-tabs').appendChild(b);
  });

  $('radio').addEventListener('change', (e) => {
    const all = Object.values(state.viewers).map((v) => v.nv).concat(state.zoom ? [state.zoom.nv] : []);
    all.forEach((nv) => nv.setRadiologicalConvention(e.target.checked));
  });
  $('reset-view').addEventListener('click', () => {
    Object.values(state.viewers).forEach((v) => { resetContrast(v.nv); v.nv.scene.pan2Dxyzmm = [0, 0, 0, 1]; v.nv.drawScene(); });
    const z = state.zoom;
    if (z) {
      resetContrast(z.nv);
      if (z.row) updateZoom(z.marker, z.row); else z.nv.drawScene();
    }
  });


  // ---------- split a cluster by drawing on the zoomed view ----------
  function setSplitStatus(text) { $('split-status').textContent = text; }

  function updateSplitBar() {
    const sp = state.split;
    const sel = state.selected;
    const btn = $('split-btn');
    btn.hidden = Boolean(sp);
    btn.disabled = !hasImages || !sel || !state.labels[sel.marker];
    btn.title = btn.disabled ? 'Select a cluster to split it' : `Split ${S.markers[sel.marker].name} #${sel.label}: draw around the part to separate in the zoomed view`;
    $('split-tools').hidden = !sp;
    $('split-apply').disabled = !(sp && sp.result);
    document.querySelector('.zoom-canvas').classList.toggle('drawing', Boolean(sp));
    document.body.classList.toggle('splitting', Boolean(sp));
    if (!sp) setSplitStatus('');
  }

  function clearDrawing() {
    const nv = state.zoom && state.zoom.nv;
    if (nv && nv.drawBitmap) { nv.drawBitmap.fill(0); nv.refreshDrawing(true); }
  }

  function setPenShape() {
    const z = state.zoom;
    if (z) z.nv.opts.penType = Number($('split-shape').value) || 0;
    if (state.split) setSplitStatus(drawHint(state.split.label));
  }

  function drawHint(label) {
    return $('split-shape').value === '2'
      ? `Drag an ellipse over the part of #${label} to separate, on any slice of the zoomed view.`
      : `Draw around the part of #${label} to separate, on any slice of the zoomed view.`;
  }

  // The panels change size when a split starts or ends: re-centre the zoom on the cluster once they have
  function refitZoom(layout) {
    const z = state.zoom;
    if (!z) return;
    z.nv.setCustomLayout(layout);
    requestAnimationFrame(() => requestAnimationFrame(() => {
      if (z.row) updateZoom(z.marker, z.row, { keepView: false });
    }));
  }

  function startSplit() {
    const sel = state.selected;
    const z = state.zoom;
    if (!sel || !z || !state.labels[sel.marker]) return;
    state.split = { marker: sel.marker, label: sel.label, mode: $('split-mode').value, strokes: [], prev: null, result: null };
    z.nv.setDrawingEnabled(true);
    z.nv.setPenValue(1, true);
    setPenShape();
    z.nv.setDrawOpacity(0.3);
    clearDrawing();
    state.split.prev = new Uint8Array(z.nv.drawBitmap.length);
    z.nv.onDrawingChanged = (action) => { if (action === 'draw') onStroke(); };
    updateSplitBar();
    setSplitStatus(drawHint(sel.label));
    refitZoom(SPLIT_ZOOM_LAYOUT);
  }

  function endSplit() {
    const z = state.zoom;
    const sp = state.split;
    state.split = null;
    if (z) {
      z.nv.onDrawingChanged = () => {};
      clearDrawing();
      z.nv.setDrawingEnabled(false);
    }
    updateSplitBar();
    if (z && sp) refitZoom(ZOOM_LAYOUT);
  }

  // A stroke has been drawn (NiiVue fills the closed outline): keep its voxels and its plane
  function onStroke() {
    const sp = state.split;
    const nv = state.zoom.nv;
    const bm = nv.drawBitmap;
    const g = state.geom[sp.marker];
    const [nxR, nyR] = g.dimsRAS;
    const pts = [];
    for (let r = 0; r < bm.length; r++) if (bm[r] && !sp.prev[r]) pts.push(r);
    sp.prev.set(bm);
    if (!pts.length) return;
    const xyz = pts.map((r) => [r % nxR, Math.floor(r / nxR) % nyR, Math.floor(r / (nxR * nyR))]);
    const flat = [2, 1, 0].filter((ax) => xyz.every((c) => c[ax] === xyz[0][ax]));
    if (!flat.length) { setSplitStatus('Could not tell which slice was drawn on: draw again.'); return; }
    const axis = flat[0];
    sp.strokes.push({ axis, value: xyz[0][axis], idx: xyz.map(([x, y, z]) => nativeOfRas(g, x, y, z)) });
    previewSplit();
  }

  function previewSplit() {
    const sp = state.split;
    if (!sp) return;
    sp.mode = $('split-mode').value;
    if (!sp.strokes.length) {
      sp.result = null;
      setSplitStatus(drawHint(sp.label));
    } else {
      const res = splitCluster(sp.marker, sp.label, sp.strokes, sp.mode);
      sp.result = res.error ? null : res;
      if (res.error) {
        setSplitStatus(res.error);
      } else {
        const a = rowFor(sp.marker, 0, res.a, {});
        const inA = new Set(res.a);
        const b = rowFor(sp.marker, 0, clusterVoxels(sp.marker, sp.label).filter((k) => !inA.has(k)), {});
        const at = (r) => r.centroid_mm.map((v) => v.toFixed(0)).join(', ');
        setSplitStatus(`White: ${fmt(a.volume_mm3)} mm³, centre ${at(a)} · yellow: ${fmt(b.volume_mm3)} mm³, centre ${at(b)}`
          + `${res.note || ''}. Draw on other slices to refine, then Apply.`);
      }
    }
    const z = state.zoom;
    if (z && z.row) updateZoom(z.marker, z.row, { keepView: true });
    updateSplitBar();
  }

  function applySplit() {
    const sp = state.split;
    if (!sp || !sp.result) return;
    const m = sp.marker;
    const newLabel = maxLabel(m) + 1;
    const lab = state.labels[m];
    sp.result.a.forEach((k) => { lab[k] = newLabel; });
    state.splits[m].push({ label: sp.label, newLabel, mode: sp.mode, strokes: sp.strokes.map(({ axis, value, idx }) => ({ axis, value, idx })) });
    storeSplits();
    endSplit();
    recomputeRows(m);
    applyRemoval(m);
    updateReviewBar();
    selectCluster(m, newLabel);
  }

  function undoSplit(m) {
    const last = state.splits[m].pop();
    if (!last) return;
    state.removed[m].delete(last.newLabel);
    storeRemoved();
    storeSplits();
    replaySplits(m);
    applyRemoval(m);
    updateReviewBar();
    const sel = state.selected;
    if (sel && sel.marker === m && sel.label === last.newLabel) selectCluster(m, last.label);
    else renderRows();
  }

  $('split-btn').addEventListener('click', startSplit);
  $('split-cancel').addEventListener('click', endSplit);
  $('split-apply').addEventListener('click', applySplit);
  $('split-clear').addEventListener('click', () => {
    const sp = state.split;
    if (!sp) return;
    sp.strokes = [];
    clearDrawing();
    sp.prev.fill(0);
    previewSplit();
  });
  $('split-mode').addEventListener('change', previewSplit);
  $('split-shape').addEventListener('change', setPenShape);
  $('undo-split').addEventListener('click', () => undoSplit(state.marker));
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && state.split) endSplit();
  });

  // ---------- save the cleaned label map ----------
  async function gzipBytes(bytes, decompress) {
    const stream = new Blob([bytes]).stream().pipeThrough(decompress ? new DecompressionStream('gzip') : new CompressionStream('gzip'));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }

  // NIfTI datatype code -> [bytes per voxel, DataView getter, setter]
  const NIFTI_TYPES = {
    2: [1, 'getUint8', 'setUint8'], 256: [1, 'getInt8', 'setInt8'],
    4: [2, 'getInt16', 'setInt16'], 512: [2, 'getUint16', 'setUint16'],
    8: [4, 'getInt32', 'setInt32'], 768: [4, 'getUint32', 'setUint32'],
    16: [4, 'getFloat32', 'setFloat32'], 64: [8, 'getFloat64', 'setFloat64'],
  };

  // labelled_<marker> (the report's int16/int32 copy, or with --link_images the file itself):
  // same grid, affine, data type and labels, with the removed labels set to 0.
  async function cleanedNifti(m) {
    const raw = Uint8Array.from(atob(await ensureVolume(`lab_${m}`)), (ch) => ch.charCodeAt(0));
    const gz = raw[0] === 0x1f && raw[1] === 0x8b;
    const nii = gz ? await gzipBytes(raw, true) : raw;
    const dv = new DataView(nii.buffer, nii.byteOffset, nii.byteLength);
    const le = dv.getInt32(0, true) === 348;
    if (dv.getInt32(0, le) !== 348) throw new Error('not a NIfTI-1 file');
    const nvox = [1, 2, 3].reduce((a, i) => a * Math.max(1, dv.getInt16(40 + 2 * i, le)), 1);
    const datatype = dv.getInt16(70, le);
    const off = Math.round(dv.getFloat32(108, le));
    const slope = dv.getFloat32(112, le);
    const inter = dv.getFloat32(116, le);
    const scaled = Number.isFinite(slope) && slope !== 0 && (slope !== 1 || inter !== 0);
    if (scaled && inter !== 0) throw new Error('label map with an intensity offset (scl_inter) is not supported');
    const type = NIFTI_TYPES[datatype];
    if (!type) throw new Error(`unsupported NIfTI datatype ${datatype}`);
    const [size, get, set] = type;
    const rem = state.removed[m];
    const cur = state.labels[m] && state.labels[m].length === nvox ? state.labels[m] : null;
    const maxOf = { 2: 255, 256: 127, 4: 32767, 512: 65535 }[datatype];
    let n = 0;
    for (let k = 0; k < nvox; k++) {
      const p = off + size * k;
      const raw = dv[get](p, le);
      const v = scaled ? Math.round(raw * slope) : Math.round(raw);
      const target = cur ? cur[k] : v;
      const out = rem.has(target) ? 0 : target;
      if (out === v) continue;
      if (maxOf !== undefined && out > maxOf) throw new Error(`label ${out} does not fit in this file's data type`);
      dv[set](p, scaled ? out / slope : out, le);
      if (out === 0) n++;
    }
    // descrip (80 bytes at 148): what was done
    const ns = state.splits[m].length;
    const note = (`shiva_web_report: removed ${rem.size} cluster(s)` + (ns ? `, split ${ns}` : '') + ' after review').slice(0, 79);
    for (let i = 0; i < 80; i++) nii[148 + i] = i < note.length ? note.charCodeAt(i) : 0;
    return { bytes: gz ? await gzipBytes(nii, false) : nii, voxels: n, gz };
  }

  function fileStem() {
    return S.subject_id.replace(/[^A-Za-z0-9._-]+/g, '_');
  }

  $('save-clean').addEventListener('click', async () => {
    const m = state.marker;
    const btn = $('save-clean');
    btn.disabled = true;
    try {
      const { bytes, voxels, gz } = await cleanedNifti(m);
      const name = `${fileStem()}_labelled_${m}_cleaned.nii${gz ? '.gz' : ''}`;
      const url = URL.createObjectURL(new Blob([bytes], { type: 'application/gzip' }));
      const a = document.createElement('a');
      a.href = url; a.download = name;
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
      const ns = state.splits[m].length;
      $('rm-count').textContent = `Saved ${name} (${state.removed[m].size} clusters, ${voxels} voxels removed`
        + (ns ? `; ${ns} split${ns === 1 ? '' : 's'}` : '') + ')';
    } catch (err) {
      console.error(err);
      $('rm-count').textContent = `Could not save: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  });
  $('restore-all').addEventListener('click', () => {
    const m = state.marker;
    state.removed[m].clear();
    storeRemoved();
    applyRemoval(m);
    renderRows();
    updateReviewBar();
  });
  window.SHIVA_REPORT_API = { cleanedNifti, setRemoved, splitCluster, undoSplit, rasOf, nativeOfRas, rowFor,
    viewers: () => Object.values(state.viewers).map((v) => v.nv), zoomViewer: () => state.zoom && state.zoom.nv }; // for tests

  // ---------- start ----------
  async function start() {
    const first = markerKeys.find((m) => S.markers[m].clusters.length) || markerKeys[0];
    if (first) setMarkerTab(first); else renderRows();
    if (!hasImages) return;
    if (S.linked && location.protocol === 'file:') {
      throw new Error('this report reads the images from the results folder (built with --link_images), '
        + 'so it must be opened through a local web server, e.g. python -m http.server --bind 127.0.0.1, '
        + 'run in a folder that contains both the report and the results');
    }
    await buildViewers();
    markerKeys.forEach((m) => {
      (storedSplits[m] || []).forEach((sp) => state.splits[m].push({
        label: sp.label, newLabel: sp.newLabel, mode: sp.mode,
        strokes: sp.strokes.map((st) => ({ axis: st.axis, value: st.value, idx: unrle(st.rle) })),
      }));
      if (state.splits[m].length) replaySplits(m);
    });
    renderRows();
    updateReviewBar();
    await setSpace(first ? spaceOf(first) : spaces[0]);
    applyOpacity();
    markerKeys.forEach((m) => { if (state.removed[m].size || state.splits[m].length) applyRemoval(m); });
    if (first && S.markers[first].clusters.length) selectCluster(first, S.markers[first].clusters[0].label);
    window.SHIVA_REPORT_STATE = state; // for debugging and tests
  }
  start().catch((err) => {
    console.error(err);
    $('locbar').textContent = `Could not display the images: ${err.message}. The tables still work.`;
  });
})();
