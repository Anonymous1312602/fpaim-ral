/* Interactive reconstruction explorer: a rotatable mesh with a movable cutting
 * plane, plus 2D SDF slices sampled at the plane position.
 *
 * Data comes from assets/viewer/scenes.json (written by tools/export_viewer_assets.py).
 * No third-party requests: three.js is vendored in assets/vendor/.
 */
import {
  WebGLRenderer, Scene, PerspectiveCamera, Vector3, Plane, Mesh, MeshBasicMaterial,
  BufferGeometry, BufferAttribute, CanvasTexture, DoubleSide, LineSegments, LineLoop,
  LineBasicMaterial, SRGBColorSpace, LinearFilter,
  OrbitControls, GLTFLoader, PLYLoader, mergeGeometries,
} from '../vendor/three.bundle.min.js';

const root = document.getElementById('explorer-app');

/* ------------------------------------------------------------------ helpers */
const $ = id => document.getElementById(id);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const AXIS = ['x', 'y', 'z'];
const IN_PLANE = [[1, 2], [0, 2], [0, 1]];           // (horizontal, vertical) per slice axis
const ENDS = [['−X', '+X'], ['−Y', '+Y'], ['Bottom', 'Top']];

function whenNear(el, margin = '700px') {
  if (!('IntersectionObserver' in window)) return Promise.resolve();
  return new Promise(resolve => {
    const io = new IntersectionObserver(entries => {
      if (entries.some(e => e.isIntersecting)) { io.disconnect(); resolve(); }
    }, { rootMargin: margin });
    io.observe(el);
  });
}

/* ----------------------------------------------------------------- colormap */
const VIRIDIS = ['#440154', '#472d7b', '#3b528b', '#2c728e', '#21918c', '#28ae80', '#5ec962', '#addc30', '#fde725'];
const NEGATIVE = ['#cf3f78', '#e8799f', '#f5b3c8', '#fbdbe5'];   // 0 -> most negative
const UNKNOWN = [186, 190, 197];
const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));

function ramp(stops, t) {
  const f = clamp(t, 0, 1) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(f)), w = f - i;
  const a = hex(stops[i]), b = hex(stops[i + 1]);
  return a.map((v, c) => v + (b[c] - v) * w);
}

function buildLut(cmin, cmax, n = 1024) {
  const lut = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) {
    const d = cmin + (i / (n - 1)) * (cmax - cmin);
    const rgb = d >= 0 ? ramp(VIRIDIS, cmax > 0 ? d / cmax : 0) : ramp(NEGATIVE, cmin < 0 ? d / cmin : 0);
    lut.set(rgb.map(Math.round), i * 3);
  }
  return lut;
}

/* ------------------------------------------------------------- SDF volumes */
async function loadVolume(base, meta) {
  const img = new Image();
  img.src = base + meta.src;
  await img.decode();
  const c = document.createElement('canvas');
  c.width = img.naturalWidth; c.height = img.naturalHeight;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0);
  const px = ctx.getImageData(0, 0, c.width, c.height).data;
  const [nx, ny, nz] = meta.dims;
  const data = new Uint8Array(nx * ny * nz);
  for (let k = 0; k < nz; k++) {
    const ox = (k % meta.cols) * nx, oy = Math.floor(k / meta.cols) * ny;
    for (let j = 0; j < ny; j++) {
      let src = 4 * ((oy + j) * c.width + ox), dst = nx * (j + ny * k);
      for (let i = 0; i < nx; i++, src += 4) data[dst++] = px[src];
    }
  }
  return { data, dims: meta.dims, min: meta.min, max: meta.max, vmin: meta.vmin, vmax: meta.vmax };
}

/* Per-axis interpolation tables: for n output samples spanning [lo, hi] in world
 * coordinates, the two voxel indices and the weight of the second one. */
function axisTable(vol, a, lo, hi, n, flip) {
  const i0 = new Int32Array(n), i1 = new Int32Array(n), w = new Float32Array(n), ok = new Uint8Array(n);
  const N = vol.dims[a], span = vol.max[a] - vol.min[a];
  for (let p = 0; p < n; p++) {
    const s = (p + 0.5) / n, world = flip ? hi - s * (hi - lo) : lo + s * (hi - lo);
    const f = span > 0 ? ((world - vol.min[a]) / span) * (N - 1) : 0;
    ok[p] = f >= -0.5 && f <= N - 0.5 ? 1 : 0;
    const g = clamp(f, 0, N - 1), b = Math.min(N - 2, Math.floor(g));
    i0[p] = Math.max(0, b); i1[p] = Math.min(N - 1, b + 1); w[p] = g - b;
  }
  return { i0, i1, w, ok };
}

/* Draws one slice into `canvas` and returns the sampled distances (NaN = unknown). */
function renderSlice(canvas, vol, axis, pos, bounds, cm) {
  const [U, V] = IN_PLANE[axis];
  const du = bounds.max[U] - bounds.min[U], dv = bounds.max[V] - bounds.min[V];
  const LONG = 512;
  const W = Math.max(48, Math.round(LONG * du / Math.max(du, dv)));
  const H = Math.max(48, Math.round(LONG * dv / Math.max(du, dv)));
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(W, H), out = image.data;
  const values = new Float32Array(W * H).fill(NaN);

  if (vol) {
    const tu = axisTable(vol, U, bounds.min[U], bounds.max[U], W, false);
    const tv = axisTable(vol, V, bounds.min[V], bounds.max[V], H, true);   // row 0 = max
    const tc = axisTable(vol, axis, pos, pos, 1, false);
    const stride = [1, vol.dims[0], vol.dims[0] * vol.dims[1]];
    const sU = stride[U], sV = stride[V];
    const c0 = tc.i0[0] * stride[axis], c1 = tc.i1[0] * stride[axis], wc = tc.w[0];
    const { data, vmin, vmax } = vol, scale = (vmax - vmin) / 254;
    const lut = cm.lut, nl = lut.length / 3 - 1, crange = cm.max - cm.min;
    const pixel = du / W, line = pixel * 1.25, iso = cm.iso;

    for (let y = 0, o = 0, vi = 0; y < H; y++) {
      const v0 = tv.i0[y] * sV, v1 = tv.i1[y] * sV, wv = tv.w[y], rowOk = tv.ok[y] && tc.ok[0];
      for (let x = 0; x < W; x++, o += 4, vi++) {
        let r = UNKNOWN[0], g = UNKNOWN[1], b = UNKNOWN[2];
        if (rowOk && tu.ok[x]) {
          const u0 = tu.i0[x] * sU, u1 = tu.i1[x] * sU, wu = tu.w[x];
          let acc = 0, ws = 0, q, w;
          q = data[u0 + v0 + c0]; if (q) { w = (1 - wu) * (1 - wv) * (1 - wc); acc += w * q; ws += w; }
          q = data[u1 + v0 + c0]; if (q) { w = wu * (1 - wv) * (1 - wc); acc += w * q; ws += w; }
          q = data[u0 + v1 + c0]; if (q) { w = (1 - wu) * wv * (1 - wc); acc += w * q; ws += w; }
          q = data[u1 + v1 + c0]; if (q) { w = wu * wv * (1 - wc); acc += w * q; ws += w; }
          q = data[u0 + v0 + c1]; if (q) { w = (1 - wu) * (1 - wv) * wc; acc += w * q; ws += w; }
          q = data[u1 + v0 + c1]; if (q) { w = wu * (1 - wv) * wc; acc += w * q; ws += w; }
          q = data[u0 + v1 + c1]; if (q) { w = (1 - wu) * wv * wc; acc += w * q; ws += w; }
          q = data[u1 + v1 + c1]; if (q) { w = wu * wv * wc; acc += w * q; ws += w; }
          if (ws >= 0.5) {
            const d = vmin + (acc / ws - 1) * scale;
            values[vi] = d;
            const li = 3 * Math.round(clamp((d - cm.min) / crange, 0, 1) * nl);
            r = lut[li]; g = lut[li + 1]; b = lut[li + 2];
            // faint iso-distance lines, then the zero level set in white
            const m = Math.abs(d / iso - Math.round(d / iso)) * iso;
            if (m < pixel * 0.6) { r *= 0.86; g *= 0.86; b *= 0.86; }
            const ad = Math.abs(d);
            if (ad < line) { const a = 1 - ad / line; r += (255 - r) * a; g += (255 - g) * a; b += (255 - b) * a; }
          }
        }
        out[o] = r; out[o + 1] = g; out[o + 2] = b; out[o + 3] = 255;
      }
    }
  } else {
    for (let o = 0; o < out.length; o += 4) { out[o] = UNKNOWN[0]; out[o + 1] = UNKNOWN[1]; out[o + 2] = UNKNOWN[2]; out[o + 3] = 255; }
  }
  ctx.putImageData(image, 0, 0);
  return { values, W, H };
}

function drawColorbar(canvas, cm) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth || 320, h = 12;
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext('2d');
  const n = cm.lut.length / 3;
  for (let x = 0; x < canvas.width; x++) {
    const i = 3 * Math.round((x / (canvas.width - 1)) * (n - 1));
    ctx.fillStyle = `rgb(${cm.lut[i]},${cm.lut[i + 1]},${cm.lut[i + 2]})`;
    ctx.fillRect(x, 0, 1, canvas.height);
  }
  const zero = ((0 - cm.min) / (cm.max - cm.min)) * canvas.width;
  ctx.fillStyle = '#fff';
  ctx.fillRect(zero - dpr, 0, 2 * dpr, canvas.height);
}

/* ------------------------------------------------------------------ meshes */
const gltfLoader = new GLTFLoader(), plyLoader = new PLYLoader();

async function loadMesh(url) {
  let geometry;
  if (/\.ply$/i.test(url)) {
    geometry = await plyLoader.loadAsync(url);
  } else {
    const gltf = await gltfLoader.loadAsync(url);
    const parts = [];
    gltf.scene.updateMatrixWorld(true);
    gltf.scene.traverse(o => {
      if (!o.isMesh) return;
      const g = new BufferGeometry();
      g.setAttribute('position', o.geometry.getAttribute('position').clone());
      if (o.geometry.index) g.setIndex(o.geometry.index.clone());
      g.applyMatrix4(o.matrixWorld);
      parts.push(g);
    });
    if (!parts.length) throw new Error('no mesh in ' + url);
    geometry = parts.length === 1 ? parts[0] : mergeGeometries(parts.map(g => g.index ? g.toNonIndexed() : g));
  }
  geometry.deleteAttribute('normal');
  geometry.computeVertexNormals();
  // Colour by world-space normal, the same convention as the figures in the paper.
  const nrm = geometry.getAttribute('normal').array, col = new Float32Array(nrm.length);
  for (let i = 0; i < nrm.length; i++) col[i] = Math.pow(nrm[i] * 0.5 + 0.5, 2.2);   // sRGB -> linear
  geometry.setAttribute('color', new BufferAttribute(col, 3));
  return geometry;
}

/* --------------------------------------------------------------- 3D viewer */
class View3D {
  constructor(container, up) {
    this.container = container;
    this.renderer = new WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.localClippingEnabled = true;
    this.renderer.setClearColor(0x000000, 0);
    container.appendChild(this.renderer.domElement);

    this.scene = new Scene();
    this.camera = new PerspectiveCamera(38, 1, 0.01, 1000);
    this.camera.up.set(up === 'y' ? 0 : 0, up === 'y' ? 1 : 0, up === 'y' ? 0 : 1);
    this.up = up === 'y' ? 1 : 2;
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.enableZoom = false;            // enabled on click, so the page still scrolls
    this.controls.autoRotateSpeed = 1.4;
    const dom = this.renderer.domElement;
    dom.addEventListener('pointerdown', () => { this.controls.enableZoom = true; });
    dom.addEventListener('pointerleave', () => { this.controls.enableZoom = false; });

    this.clip = new Plane(new Vector3(0, 0, -1), 1e9);
    this.material = new MeshBasicMaterial({ vertexColors: true, side: DoubleSide, clippingPlanes: [this.clip] });
    this.mesh = null;
    this.cut = true; this.axis = 2; this.pos = 0;

    // textured slice plane + outline
    this.quad = new BufferGeometry();
    this.quad.setAttribute('position', new BufferAttribute(new Float32Array(12), 3));
    this.quad.setAttribute('uv', new BufferAttribute(new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]), 2));
    this.quad.setIndex([0, 1, 2, 0, 2, 3]);
    this.planeMat = new MeshBasicMaterial({ side: DoubleSide, transparent: true, opacity: 0.5, depthWrite: false });
    this.plane = new Mesh(this.quad, this.planeMat);
    this.plane.renderOrder = 2;
    const edge = new BufferGeometry();                       // same vertices, no index: a closed loop
    edge.setAttribute('position', this.quad.getAttribute('position'));
    this.outline = new LineLoop(edge, new LineBasicMaterial({ color: 0x2c3035 }));
    this.outline.frustumCulled = false;
    this.box = new LineSegments(new BufferGeometry(), new LineBasicMaterial({ color: 0xc3c8cf }));
    this.scene.add(this.plane, this.outline, this.box);

    this.visible = true;
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(e => { this.visible = e[0].isIntersecting; }).observe(container);
    }
    this.ready = true;
    new ResizeObserver(() => this.resize()).observe(container);
    this.resize();
    const tick = () => { requestAnimationFrame(tick); if (this.visible) this.render(); };
    tick();
  }

  resize() {
    const w = this.container.clientWidth, h = this.container.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.render();                                // setSize clears the canvas
  }

  setBounds(b) {
    this.bounds = b;
    const [x0, y0, z0] = b.min, [x1, y1, z1] = b.max;
    const c = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]];
    const e = [0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7];
    this.box.geometry.setAttribute('position', new BufferAttribute(new Float32Array(e.flatMap(i => c[i])), 3));
    this.resetView();
  }

  resetView() {
    const b = this.bounds; if (!b) return;
    const center = new Vector3((b.min[0] + b.max[0]) / 2, (b.min[1] + b.max[1]) / 2, (b.min[2] + b.max[2]) / 2);
    const radius = 0.5 * Math.hypot(b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2]);
    const dir = this.up === 2 ? new Vector3(-0.45, -0.8, 0.85) : new Vector3(-0.45, 0.85, 0.8);
    const dist = radius / Math.sin((this.camera.fov * Math.PI) / 360) * 0.9;
    this.camera.position.copy(center).addScaledVector(dir.normalize(), dist);
    this.camera.near = dist / 200; this.camera.far = dist * 20;
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(center);
    this.controls.minDistance = radius * 0.15; this.controls.maxDistance = dist * 4;
    this.controls.update();
  }

  setMesh(geometry) {
    if (this.mesh) { this.scene.remove(this.mesh); this.mesh = null; }
    if (geometry) { this.mesh = new Mesh(geometry, this.material); this.scene.add(this.mesh); }
  }

  setTexture(canvas) {
    if (!this.planeMat.map || this.planeMat.map.image !== canvas) {
      if (this.planeMat.map) this.planeMat.map.dispose();
      const t = new CanvasTexture(canvas);
      t.colorSpace = SRGBColorSpace; t.minFilter = LinearFilter; t.generateMipmaps = false;
      this.planeMat.map = t; this.planeMat.needsUpdate = true;
    } else {
      // a resized canvas needs a fresh GPU texture
      const t = this.planeMat.map;
      if (t.userData.w !== canvas.width || t.userData.h !== canvas.height) t.dispose();
      t.needsUpdate = true;
    }
    this.planeMat.map.userData = { w: canvas.width, h: canvas.height };
  }

  setPlane(axis, pos) {
    this.axis = axis; this.pos = pos;
    const b = this.bounds, [U, V] = IN_PLANE[axis], p = this.quad.getAttribute('position');
    const corner = (i, u, v) => { const q = [0, 0, 0]; q[axis] = pos; q[U] = u; q[V] = v; p.setXYZ(i, q[0], q[1], q[2]); };
    corner(0, b.min[U], b.min[V]); corner(1, b.max[U], b.min[V]);
    corner(2, b.max[U], b.max[V]); corner(3, b.min[U], b.max[V]);
    p.needsUpdate = true;
    this.quad.computeBoundingSphere();
  }

  render() {
    if (!this.ready) return;
    this.controls.update();
    // Remove whichever side of the plane faces the camera, so the cut is always visible.
    if (this.cut) {
      const side = this.camera.position.getComponent(this.axis) >= this.pos ? -1 : 1;
      this.clip.normal.set(0, 0, 0).setComponent(this.axis, side);
      this.clip.constant = -side * this.pos;
    } else {
      this.clip.normal.set(0, 0, -1); this.clip.constant = 1e9;
    }
    this.renderer.render(this.scene, this.camera);
  }
}

/* --------------------------------------------------------------------- app */
async function start() {
  const base = root.dataset.assets || 'assets/viewer/';
  const status = $('ex-status');
  const say = msg => { status.textContent = msg || ''; status.hidden = !msg; };

  await whenNear(root);
  let manifest;
  try {
    const res = await fetch(base + 'scenes.json');
    if (!res.ok) throw new Error(res.status);
    manifest = await res.json();
  } catch (err) {
    say('Interactive data could not be loaded.');
    return;
  }
  if (!manifest.scenes || !manifest.scenes.length) { say('No scenes available yet.'); return; }

  const cm = { min: manifest.colormap?.min ?? -1, max: manifest.colormap?.max ?? 2, iso: manifest.colormap?.iso ?? 0.5 };
  cm.lut = buildLut(cm.min, cm.max);
  $('ex-cmin').textContent = cm.min.toFixed(1);
  $('ex-cmax').textContent = cm.max.toFixed(1);
  const zeroTick = $('ex-czero');
  zeroTick.style.left = ((0 - cm.min) / (cm.max - cm.min)) * 100 + '%';
  drawColorbar($('ex-cbar'), cm);
  window.addEventListener('resize', () => drawColorbar($('ex-cbar'), cm));

  let view = null;
  try {
    view = new View3D($('ex-canvas'), manifest.up || 'z');
  } catch (err) {
    $('ex-canvas').classList.add('no-webgl');
    $('ex-canvas').textContent = '3D view needs WebGL, which is not available in this browser. The slices still work.';
  }

  const state = { scene: null, method: null, compare: null, axis: 2, t: 0.38, bounds: null };
  const volumes = new Map(), meshes = new Map();
  const getVolume = m => {
    if (!m || !m.sdf) return Promise.resolve(null);
    if (!volumes.has(m.sdf.src)) volumes.set(m.sdf.src, loadVolume(base, m.sdf).catch(() => null));
    return volumes.get(m.sdf.src);
  };
  const getMesh = m => {
    if (!m || !m.mesh) return Promise.resolve(null);
    if (!meshes.has(m.mesh)) meshes.set(m.mesh, loadMesh(base + m.mesh).catch(() => null));
    return meshes.get(m.mesh);
  };

  const canvasA = $('ex-a'), canvasB = $('ex-b'), panelB = $('ex-panel-b');
  const slider = $('ex-pos'), compareSel = $('ex-compare');
  let volA = null, volB = null, sliceA = null, sliceB = null, ticket = 0, queued = false;

  const position = () => state.bounds.min[state.axis] + state.t * (state.bounds.max[state.axis] - state.bounds.min[state.axis]);

  // Shown whenever either visible method is synthetic placeholder data.
  function flagPlaceholder() {
    const fake = m => !!m && (m.placeholder || manifest.placeholder);
    $('ex-placeholder').hidden = !(fake(state.method) || (fake(state.compare) && !panelB.hidden));
  }

  function draw() {
    queued = false;
    if (!state.bounds) return;
    const pos = position(), [U, V] = IN_PLANE[state.axis];
    sliceA = renderSlice(canvasA, volA, state.axis, pos, state.bounds, cm);
    if (!panelB.hidden) sliceB = renderSlice(canvasB, volB, state.axis, pos, state.bounds, cm);
    $('ex-pos-read').textContent = `${AXIS[state.axis]} = ${pos.toFixed(2)} m`;
    const axes = `${AXIS[U]} →  ${AXIS[V]} ↑`;
    $('ex-a-axes').textContent = axes; $('ex-b-axes').textContent = axes;
    if (view) { view.setPlane(state.axis, pos); view.setTexture(canvasA); }
  }
  const schedule = () => { if (!queued) { queued = true; requestAnimationFrame(draw); } };

  function chips(host, items, current, onPick) {
    host.replaceChildren(...items.map(item => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'chip'; b.textContent = item.label || item.id;
      b.setAttribute('role', 'radio');
      b.setAttribute('aria-checked', item.id === current ? 'true' : 'false');
      b.addEventListener('click', () => onPick(item.id));
      return b;
    }));
  }

  async function selectMethod(id) {
    const scene = state.scene, method = scene.methods.find(m => m.id === id) || scene.methods[0];
    state.method = method;
    chips($('ex-methods'), scene.methods, method.id, selectMethod);
    $('ex-a-label').textContent = method.label || method.id;
    $('ex-mesh-label').textContent = method.mesh ? `Mesh · ${method.label || method.id}` : 'No mesh for this method';
    flagPlaceholder();
    const mine = ++ticket;
    say('Loading…');
    const [vol, geometry] = await Promise.all([getVolume(method), getMesh(method)]);
    if (mine !== ticket) return;
    volA = vol;
    if (view) view.setMesh(geometry);
    say(method.mesh && !geometry ? 'Mesh could not be loaded.' : '');
    schedule();
  }

  async function selectCompare(id) {
    const method = state.scene.methods.find(m => m.id === id);
    state.compare = method || null;
    panelB.hidden = !method;
    root.classList.toggle('single', !method);
    flagPlaceholder();
    if (!method) { schedule(); return; }
    compareSel.value = method.id;
    const vol = await getVolume(method);
    if (state.compare !== method) return;
    volB = vol;
    schedule();
  }

  function selectScene(id) {
    const scene = manifest.scenes.find(s => s.id === id) || manifest.scenes[0];
    state.scene = scene;
    chips($('ex-scenes'), manifest.scenes, scene.id, selectScene);
    $('ex-scene-group').hidden = manifest.scenes.length < 2;
    // union of the SDF bounds of all methods in the scene
    const withSdf = scene.methods.filter(m => m.sdf);
    state.bounds = withSdf.length ? {
      min: [0, 1, 2].map(a => Math.min(...withSdf.map(m => m.sdf.min[a]))),
      max: [0, 1, 2].map(a => Math.max(...withSdf.map(m => m.sdf.max[a]))),
    } : { min: [-1, -1, -1], max: [1, 1, 1] };
    if (view) { view.setMesh(null); view.setBounds(state.bounds); }
    volA = volB = null;
    // free the GPU memory of meshes that belong to other scenes
    const keep = new Set(scene.methods.map(m => m.mesh));
    for (const [key, pending] of meshes) {
      if (!keep.has(key)) { meshes.delete(key); pending.then(g => g && g.dispose()); }
    }

    compareSel.replaceChildren(...scene.methods.map(m => new Option(m.label || m.id, m.id)));
    const ref = scene.methods.find(m => m.id === manifest.reference);
    const first = scene.methods.find(m => m.id === (scene.default || manifest.default))
      || scene.methods.find(m => m !== ref) || scene.methods[0];
    selectCompare(scene.methods.length > 1 ? (ref || scene.methods[scene.methods.length - 1]).id : null);
    selectMethod(first.id);
  }

  function setAxis(axis) {
    state.axis = axis;
    root.querySelectorAll('[data-axis]').forEach(b => {
      b.setAttribute('aria-checked', Number(b.dataset.axis) === axis ? 'true' : 'false');
    });
    $('ex-lo').textContent = ENDS[axis][0]; $('ex-hi').textContent = ENDS[axis][1];
    schedule();
  }

  /* controls */
  slider.value = Math.round(state.t * 1000);
  slider.addEventListener('input', () => { state.t = slider.value / 1000; schedule(); });
  root.querySelectorAll('[data-axis]').forEach(b => b.addEventListener('click', () => setAxis(Number(b.dataset.axis))));
  compareSel.addEventListener('change', () => selectCompare(compareSel.value));
  $('ex-cut').addEventListener('change', e => { if (view) view.cut = e.target.checked; });
  $('ex-tint').addEventListener('change', e => { if (view) view.planeMat.opacity = e.target.checked ? 0.5 : 0.08; });
  const rotate = $('ex-rotate');
  rotate.addEventListener('click', () => {
    if (!view) return;
    view.controls.autoRotate = !view.controls.autoRotate;
    rotate.setAttribute('aria-pressed', view.controls.autoRotate ? 'true' : 'false');
  });
  $('ex-reset').addEventListener('click', () => view && view.resetView());

  /* hover read-out on the slices */
  function hover(canvas, getSlice, out) {
    canvas.addEventListener('pointermove', e => {
      const s = getSlice(); if (!s) return;
      const r = canvas.getBoundingClientRect();
      const k = Math.min(r.width / s.W, r.height / s.H);          // object-fit: contain
      const x = Math.floor((e.clientX - r.left - (r.width - s.W * k) / 2) / k);
      const y = Math.floor((e.clientY - r.top - (r.height - s.H * k) / 2) / k);
      if (x < 0 || y < 0 || x >= s.W || y >= s.H) { out.textContent = ''; return; }
      const d = s.values[y * s.W + x];
      out.textContent = Number.isNaN(d) ? 'unknown' : `${d >= 0 ? '+' : '−'}${Math.abs(d).toFixed(2)} m`;
    });
    canvas.addEventListener('pointerleave', () => { out.textContent = ''; });
  }
  hover(canvasA, () => sliceA, $('ex-a-read'));
  hover(canvasB, () => sliceB, $('ex-b-read'));

  setAxis(2);
  selectScene(manifest.scenes[0].id);
}

if (root) start();
