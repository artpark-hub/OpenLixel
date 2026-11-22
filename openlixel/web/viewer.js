// OpenLixel web viewer: streamed point cloud (OGC 3D Tiles), Gaussian splat (SPZ via Spark),
// mesh (glTF) and scan path, with distance / height / point measurements.
// Scene frame: the map frame (x right, y forward, z up, metres). Data described by data/scene.json.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { TilesRenderer } from "3d-tiles-renderer";

const $ = (id) => document.getElementById(id);
const status = $("status");
const view = $("view");

const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: "high-performance" });
const MOBILE = window.matchMedia("(max-width: 640px)").matches || /Mobi|Android/i.test(navigator.userAgent);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, MOBILE ? 1.5 : 2));   // phones: fewer pixels to shade
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setClearColor(0x101317);
view.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.05, 5000);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.12;
controls.screenSpacePanning = true;

let S = null;            // scene.json
let sparkMod = null, splatClip = null;   // Spark module, SplatEdit hiding splats outside the clip box
let tiles = null, splat = null, mesh = null, traj = null;
let bboxCentre = new THREE.Vector3(), bboxSize = 10;

// ---------------------------------------------------------------- point material
// One shared shader for every tile: colour by RGB / intensity / height / class.
const pointMat = new THREE.ShaderMaterial({
  vertexColors: true,
  clipping: true,
  uniforms: {
    uSize: { value: 2.0 }, uMode: { value: 0 }, uZ: { value: new THREE.Vector2(0, 3) },
    uI: { value: new THREE.Vector2(0, 65535) },
  },
  vertexShader: /* glsl */ `
    uniform float uSize; uniform int uMode; uniform vec2 uZ; uniform vec2 uI;
    attribute float intensity; attribute float cls;
    varying vec3 vC;
    #include <clipping_planes_pars_vertex>
    vec3 turbo(float x) {            // polynomial fit of the Turbo colormap (Google, Apache-2.0)
      x = clamp(x, 0.0, 1.0);
      vec4 v4 = vec4(1.0, x, x * x, x * x * x); vec2 v2 = v4.zw * v4.z;
      return vec3(
        dot(v4, vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234)) + dot(v2, vec2(-152.94239396, 59.28637943)),
        dot(v4, vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333)) + dot(v2, vec2(4.27729857, 2.82956604)),
        dot(v4, vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771)) + dot(v2, vec2(-89.90310912, 27.34824973)));
    }
    vec3 classColour(float c) {      // ASPRS LAS classes
      if (c < 1.5) return vec3(0.62);
      if (c < 2.5) return vec3(0.70, 0.55, 0.33);
      if (c < 5.5) return vec3(0.35, 0.72, 0.35);
      if (c < 6.5) return vec3(0.93, 0.55, 0.22);
      if (c < 7.5) return vec3(0.95, 0.20, 0.20);
      if (c < 9.5) return vec3(0.25, 0.50, 0.95);
      return vec3(0.85, 0.80, 0.95);
    }
    void main() {
      vec4 wp = modelMatrix * vec4(position, 1.0);
      vec4 mvPosition = viewMatrix * wp;
      gl_Position = projectionMatrix * mvPosition;
      #include <clipping_planes_vertex>
      gl_PointSize = uSize;
      if (uMode == 0) vC = color;
      else if (uMode == 1) vC = vec3(pow(clamp((intensity - uI.x) / max(uI.y - uI.x, 1.0), 0.0, 1.0), 0.75));
      else if (uMode == 2) vC = turbo((wp.z - uZ.x) / max(uZ.y - uZ.x, 1e-3));
      else vC = classColour(cls);
    }`,
  fragmentShader: /* glsl */ `
    varying vec3 vC;
    #include <clipping_planes_pars_fragment>
    void main() {
      #include <clipping_planes_fragment>
      vec2 c = gl_PointCoord - 0.5;
      if (dot(c, c) > 0.25) discard;
      gl_FragColor = vec4(vC, 1.0);       // colours are sRGB already: written as-is
    }`,
});

function prepPoints(o) {
  const g = o.geometry;
  const bt = o.batchTable;
  for (const [key, name] of [["Intensity", "intensity"], ["Classification", "cls"]]) {
    let a = null;
    try { a = bt ? bt.getPropertyArray(key) : null; } catch (e) { a = null; }
    if (a && a.length === g.attributes.position.count) g.setAttribute(name, new THREE.BufferAttribute(Float32Array.from(a), 1));
  }
  if (o.material && o.material !== pointMat) o.material.dispose();
  o.material = pointMat;
}

// ---------------------------------------------------------------- layers
async function loadPointCloud(L) {
  tiles = new TilesRenderer(L.url);
  tiles.setCamera(camera);
  tiles.setResolutionFromRenderer(camera, renderer);
  if (MOBILE) $("c-detail").value = 6;               // phones: about half the points of the desktop default
  tiles.errorTarget = 48 / +$("c-detail").value;
  tiles.addEventListener("load-model", ({ scene: s }) => s.traverse((o) => { if (o.isPoints) prepPoints(o); }));
  scene.add(tiles.group);
  if (L.intensity_range) pointMat.uniforms.uI.value.set(L.intensity_range[0], L.intensity_range[1]);
  $("m-pc").textContent = fmtCount(L.points) + " pts";
}

async function loadSplat(L) {
  status.textContent = "loading Gaussian splat…";
  sparkMod = await import("@sparkjsdev/spark");
  const { SparkRenderer, SplatMesh } = sparkMod;
  scene.add(new SparkRenderer({ renderer }));
  // lod: Spark builds a level-of-detail tree in a worker and renders within a splat budget,
  // so large splats stay interactive (the file itself is still downloaded once)
  splat = new SplatMesh({ url: L.url, lod: true });
  splat.rotation.x = Math.PI / 2;           // SPZ is Right-Up-Back (y up) -> our z-up map frame
  scene.add(splat);
  await splat.initialized;
  updateClip();
  previewSplatEdits();
}

async function loadMesh(L) {
  status.textContent = "loading mesh…";
  const { GLTFLoader } = await import("three/addons/loaders/GLTFLoader.js");
  const gltf = await new GLTFLoader().loadAsync(L.url);
  mesh = gltf.scene;
  const c = new THREE.Color();
  mesh.traverse((o) => {
    if (!o.isMesh) return;
    const col = o.geometry.attributes.color;
    if (col) {      // scan colours are sRGB bytes; glTF vertex colours are read as linear
      const f = new Float32Array(col.count * 3);
      for (let i = 0; i < col.count; i++) {
        c.setRGB(col.getX(i), col.getY(i), col.getZ(i), THREE.SRGBColorSpace);
        f[3 * i] = c.r; f[3 * i + 1] = c.g; f[3 * i + 2] = c.b;
      }
      o.geometry.setAttribute("color", new THREE.BufferAttribute(f, 3));
    }
    o.material = new THREE.MeshBasicMaterial({ vertexColors: !!col, color: col ? 0xffffff : 0xb8c0cc, side: THREE.DoubleSide });
  });
  scene.add(mesh);
  updateClip();
}

function loadTrajectory(L) {
  const g = new THREE.BufferGeometry().setFromPoints(L.points.map((p) => new THREE.Vector3(p[0], p[1], p[2])));
  traj = new THREE.Line(g, new THREE.LineBasicMaterial({ color: 0xffb84f, transparent: true, opacity: 0.85 }));
  scene.add(traj);
  $("m-traj").textContent = L.length_m.toFixed(0) + " m";
}

// ---------------------------------------------------------------- camera helpers
function fit(top = false) {
  // portrait screens (phones) need to step back so the scene's width still fits
  const d = bboxSize * Math.max(1, 1.2 / camera.aspect);
  controls.target.copy(bboxCentre);
  if (top) camera.position.copy(bboxCentre).add(new THREE.Vector3(0, -0.001 * d, 1.25 * d));
  else camera.position.copy(bboxCentre).add(new THREE.Vector3(-0.45 * d, -0.75 * d, 0.55 * d));
  camera.near = Math.max(0.01, d / 5000);
  camera.far = d * 20;
  camera.updateProjectionMatrix();
  controls.update();
}

// ---------------------------------------------------------------- picking + measurement
const raycaster = new THREE.Raycaster();
function pick(ev) {
  const r = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  const dist = camera.position.distanceTo(controls.target);
  const pxWorld = (2 * dist * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))) / r.height;
  raycaster.params.Points.threshold = Math.max(0.003, pxWorld * 4);
  const objs = [];
  if (tiles) objs.push(tiles.group);
  if (mesh && mesh.visible) objs.push(mesh);
  const hits = raycaster.intersectObjects(objs, true);
  // nearest along the ray among points close to it (sorted by distance), skipping clipped ones
  for (const h of hits) if (insideClip(h.point)) return h.point.clone();
  return null;
}

const measures = new THREE.Group();
scene.add(measures);
const labels = [];
let tool = null, pending = null;
const markMat = new THREE.PointsMaterial({ color: 0xffb84f, size: 9, sizeAttenuation: false, depthTest: false });
const lineMat = new THREE.LineBasicMaterial({ color: 0xffb84f, depthTest: false });

function addMarker(p) {
  const m = new THREE.Points(new THREE.BufferGeometry().setFromPoints([p]), markMat);
  m.renderOrder = 10;
  measures.add(m);
}
function addLine(pts) {
  const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), lineMat);
  l.renderOrder = 10;
  measures.add(l);
}
function addLabel(p, text) {
  const el = document.createElement("div");
  el.className = "label";
  el.textContent = text;
  document.body.appendChild(el);
  labels.push({ el, p: p.clone() });
}
function geoText(p) {
  if (!S.georef) return "";
  const R = S.georef.R, t = S.georef.t;
  const e = R[0][0] * p.x + R[0][1] * p.y + R[0][2] * p.z + t[0];
  const n = R[1][0] * p.x + R[1][1] * p.y + R[1][2] * p.z + t[1];
  const h = R[2][0] * p.x + R[2][1] * p.y + R[2][2] * p.z + t[2];
  return `<br>EPSG:${S.georef.epsg}  E ${e.toFixed(3)}  N ${n.toFixed(3)}  H ${h.toFixed(3)}`;
}
function readout(html) {
  const r = $("readout");
  r.innerHTML = html;
  r.style.display = "block";
}
let poly = [], polyLine = null, lastPolygon = null;
function polyPreview() {
  if (polyLine) { polyLine.geometry.dispose(); measures.remove(polyLine); polyLine = null; }
  if (poly.length > 1) { polyLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints(poly), lineMat); polyLine.renderOrder = 10; measures.add(polyLine); }
}
function closePolygon() {
  if (poly.length < 3) return;
  // vector area (Newell) of the 3D polygon = surface area; plan area = its |z| component
  const n = new THREE.Vector3(), c = new THREE.Vector3();
  let per = 0;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length];
    n.x += (a.y - b.y) * (a.z + b.z); n.y += (a.z - b.z) * (a.x + b.x); n.z += (a.x - b.x) * (a.y + b.y);
    per += a.distanceTo(b); c.add(a);
  }
  const area = n.length() / 2, plan = Math.abs(n.z) / 2;
  c.multiplyScalar(1 / poly.length);
  if (polyLine) { polyLine.geometry.dispose(); measures.remove(polyLine); polyLine = null; }
  addLine([...poly, poly[0]]);
  if (tool === "volume") { requestVolume(poly.map((p) => p.toArray()), c); poly = []; return; }
  addLabel(c, `${area.toFixed(2)} m²`);
  lastPolygon = poly.map((p) => [+p.x.toFixed(3), +p.y.toFixed(3), +p.z.toFixed(3)]);
  readout(`<b>Area</b> ${area.toFixed(3)} m²<br>plan (horizontal) ${plan.toFixed(3)} m² · perimeter ${per.toFixed(2)} m · ${poly.length} corners`);
  poly = [];
}
async function requestVolume(corners, c) {
  readout(`<b>Volume</b> computing on the full-resolution map…`);
  try {
    const r = await fetch("api/volume", { method: "POST", headers: { "Content-Type": "application/json" },
                                          body: JSON.stringify({ polygon: corners, zrange: clip.on ? [clip.lo.z, clip.hi.z] : null }) });
    const v = await r.json();
    if (!r.ok) throw new Error(v.error || r.status);
    addLabel(c, `fill ${v.fill_m3.toFixed(2)} m³`);
    readout(`<b>Volume</b> fill ${v.fill_m3.toFixed(3)} m³ · cut ${v.cut_m3.toFixed(3)} m³<br>` +
            `above/below the plane through the corners${clip.on ? " · heights limited to the clip box" : ""} · plan area ${v.plan_area_m2.toFixed(2)} m² · ` +
            `${(v.coverage * 100).toFixed(0)}% of ${v.cell_m * 100} cm cells measured (${v.points.toLocaleString()} points)`);
  } catch (e) { readout(`<b>Volume</b> failed: ${e.message}`); }
}
function setTool(t) {
  if ((tool === "area" || tool === "volume") && poly.length >= 3) closePolygon();
  poly = []; polyPreview();
  tool = tool === t ? null : t;
  pending = null;
  for (const id of ["t-dist", "t-height", "t-point", "t-area", "t-vol"]) $(id).classList.toggle("on", tool && id === "t-" + tool);
  renderer.domElement.style.cursor = tool ? "crosshair" : "";
}
function onPick(p) {
  if (tool === "area" || tool === "volume") { poly.push(p); addMarker(p); polyPreview(); return; }
  if (tool === "point") {
    addMarker(p);
    addLabel(p, `z ${p.z.toFixed(3)}`);
    readout(`<b>Point</b><br>x ${p.x.toFixed(3)}  y ${p.y.toFixed(3)}  z ${p.z.toFixed(3)} m${geoText(p)}`);
    return;
  }
  if (!pending) { pending = p; addMarker(p); return; }
  const a = pending, b = p;
  pending = null;
  addMarker(b);
  const dz = b.z - a.z, dh = Math.hypot(b.x - a.x, b.y - a.y), d = a.distanceTo(b);
  if (tool === "dist") {
    addLine([a, b]);
    addLabel(a.clone().add(b).multiplyScalar(0.5), `${d.toFixed(3)} m`);
    readout(`<b>Distance</b> ${d.toFixed(3)} m<br>horizontal ${dh.toFixed(3)} m · vertical ${dz.toFixed(3)} m`);
  } else {
    const c = new THREE.Vector3(a.x, a.y, b.z);
    addLine([a, c, b]);
    addLabel(a.clone().add(c).multiplyScalar(0.5), `Δz ${dz.toFixed(3)} m`);
    readout(`<b>Height difference</b> ${dz.toFixed(3)} m<br>horizontal offset ${dh.toFixed(3)} m`);
  }
}
function clearMeasures() {
  for (const c of [...measures.children]) { c.geometry.dispose(); measures.remove(c); }
  for (const l of labels) l.el.remove();
  labels.length = 0;
  pending = null;
  poly = []; polyLine = null;
  $("readout").style.display = "none";
}

let down = null;
renderer.domElement.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener("pointerup", (e) => {
  if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
  if (!tool && !panoMode) { const i = nearestMarker(e); if (i >= 0) openPano(i); return; }
  if (!tool || panoMode) return;
  const p = pick(e);
  if (p) onPick(p);
  else status.textContent = "no surface under the cursor";
});
renderer.domElement.addEventListener("dblclick", (e) => {
  if (tool === "area" || tool === "volume") { closePolygon(); return; }
  const p = pick(e);
  if (!p) return;
  const off = camera.position.clone().sub(controls.target);
  controls.target.copy(p);
  camera.position.copy(p).add(off.multiplyScalar(0.6));
});
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { if (panoMode) { closePano(); return; } pending = null; poly = []; setTool(null); }
  if (panoMode && e.key === "ArrowRight") $("p-next").click();
  if (panoMode && e.key === "ArrowLeft") $("p-prev").click();
  if (e.key === "Enter" && (tool === "area" || tool === "volume")) closePolygon();
  if (e.key === "f") fit();
  if (e.key === "t") fit(true);
});

// ---------------------------------------------------------------- clip box
renderer.localClippingEnabled = true;
const clip = { on: false, lo: new THREE.Vector3(), hi: new THREE.Vector3() };
const clipPlanes = [0, 1, 2, 3, 4, 5].map(() => new THREE.Plane());
function insideClip(p) {
  if (!clip.on) return true;
  return p.x >= clip.lo.x && p.x <= clip.hi.x && p.y >= clip.lo.y && p.y <= clip.hi.y && p.z >= clip.lo.z && p.z <= clip.hi.z;
}
function updateClip() {
  const [lo, hi] = S.bbox;
  const f = (id, a, b) => a + (b - a) * (+$(id).value / 1000);
  clip.on = $("k-on").checked;
  $("k-ranges").style.display = clip.on ? "block" : "none";
  clip.lo.set(f("k-x0", lo[0], hi[0]), f("k-y0", lo[1], hi[1]), f("k-z0", lo[2], hi[2]));
  clip.hi.set(f("k-x1", lo[0], hi[0]), f("k-y1", lo[1], hi[1]), f("k-z1", lo[2], hi[2]));
  const L = clip.lo, H = clip.hi;   // keep points with n.p + d >= 0
  clipPlanes[0].set(new THREE.Vector3(1, 0, 0), -L.x); clipPlanes[1].set(new THREE.Vector3(-1, 0, 0), H.x);
  clipPlanes[2].set(new THREE.Vector3(0, 1, 0), -L.y); clipPlanes[3].set(new THREE.Vector3(0, -1, 0), H.y);
  clipPlanes[4].set(new THREE.Vector3(0, 0, 1), -L.z); clipPlanes[5].set(new THREE.Vector3(0, 0, -1), H.z);
  const planes = clip.on ? clipPlanes : [];
  pointMat.clippingPlanes = planes;
  if (mesh) mesh.traverse((o) => { if (o.isMesh) o.material.clippingPlanes = planes; });
  if (sparkMod && splat) {          // splats: a Spark SDF edit makes everything outside the box transparent
    if (!splatClip) {
      const { SplatEdit, SplatEditSdf, SplatEditSdfType, SplatEditRgbaBlendMode } = sparkMod;
      splatClip = new SplatEdit({ rgbaBlendMode: SplatEditRgbaBlendMode.MULTIPLY, softEdge: 0.0 });
      splatClip.box = new SplatEditSdf({ type: SplatEditSdfType.BOX, invert: true, opacity: 0 });
      splatClip.addSdf(splatClip.box);
      scene.add(splatClip);
    }
    splatClip.visible = clip.on;
    splatClip.box.position.copy(L).add(H).multiplyScalar(0.5);
    splatClip.box.scale.copy(H).sub(L).multiplyScalar(0.5);
    splatClip.box.updateMatrixWorld();
  }
  $("k-info").textContent = clip.on ? `height ${L.z.toFixed(2)} – ${H.z.toFixed(2)} m` +
    "" : "";
}
for (const id of ["k-on", "k-z0", "k-z1", "k-x0", "k-x1", "k-y0", "k-y1"]) $(id).addEventListener("input", updateClip);
$("k-reset").onclick = () => {
  for (const [id, v] of [["k-z0", 0], ["k-z1", 1000], ["k-x0", 0], ["k-x1", 1000], ["k-y0", 0], ["k-y1", 1000]]) $(id).value = v;
  updateClip();
};
$("k-plan").onclick = () => {
  // a 1.0-1.6 m slice above the floor (5th height percentile ~ floor) seen from the top: a floor plan
  const [lo, hi] = S.bbox, span = hi[2] - lo[2], floor = S.floor_z ?? lo[2];
  $("k-z0").value = Math.round(((floor + 1.0 - lo[2]) / span) * 1000);
  $("k-z1").value = Math.round(((floor + 1.6 - lo[2]) / span) * 1000);
  updateClip();
  fit(true);
};

// ---------------------------------------------------------------- editing (when served by `openlixel serve --edit`)
let edits = [];
const editBoxes = new THREE.Group();
scene.add(editBoxes);
const EDIT_COL = { delete: 0xff5a5a, keep: 0x5ad17a, classify: 0x5aa8ff };
let splatEditObjs = [];
function previewSplatEdits() {
  // box edits shown on the splat before they are applied (Spark SDF edits): delete = hide inside,
  // keep = hide outside. Polygons have no SDF equivalent: shown as outlines only.
  for (const o of splatEditObjs) scene.remove(o);
  splatEditObjs = [];
  if (!sparkMod || !splat) return;
  const { SplatEdit, SplatEditSdf, SplatEditSdfType, SplatEditRgbaBlendMode } = sparkMod;
  for (const e of edits) {
    if (!e.box || e.op === "classify") continue;
    const ed = new SplatEdit({ rgbaBlendMode: SplatEditRgbaBlendMode.MULTIPLY, softEdge: 0.0 });
    const b = new SplatEditSdf({ type: SplatEditSdfType.BOX, invert: e.op === "keep", opacity: 0 });
    const lo = new THREE.Vector3(...e.box[0]), hi = new THREE.Vector3(...e.box[1]);
    b.position.copy(lo).add(hi).multiplyScalar(0.5);
    b.scale.copy(hi).sub(lo).multiplyScalar(0.5);
    ed.addSdf(b);
    scene.add(ed);
    splatEditObjs.push(ed);
  }
}
function drawEdits() {
  previewSplatEdits();
  for (const c of [...editBoxes.children]) { c.geometry.dispose(); editBoxes.remove(c); }
  edits.forEach((e) => {
    if (e.polygon) {                 // draw the prism outline (at its z range, or around the clip-box floor)
      const z0 = e.zrange ? e.zrange[0] : (S.floor_z ?? S.bbox[0][2]), z1 = e.zrange ? e.zrange[1] : z0 + 3;
      const pts = [];
      for (const z of [z0, z1]) { e.polygon.forEach((c) => pts.push(new THREE.Vector3(c[0], c[1], z))); pts.push(new THREE.Vector3(e.polygon[0][0], e.polygon[0][1], z)); }
      const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: EDIT_COL[e.op] }));
      editBoxes.add(l);
    } else {
      const b = new THREE.Box3(new THREE.Vector3(...e.box[0]), new THREE.Vector3(...e.box[1]));
      editBoxes.add(new THREE.Box3Helper(b, EDIT_COL[e.op]));
    }
  });
  $("e-list").innerHTML = edits.length ? edits.map((e, i) =>
    `<div class="row"><span>${i + 1}. ${e.op}${e.op === "classify" ? " → class " + e.class : ""} ` +
    (e.polygon ? `(polygon, ${e.polygon.length} corners)` :
     `(${(e.box[1][0] - e.box[0][0]).toFixed(1)}×${(e.box[1][1] - e.box[0][1]).toFixed(1)}×${(e.box[1][2] - e.box[0][2]).toFixed(1)} m)`) + `</span>` +
    `<button data-i="${i}" class="e-rm">×</button></div>`).join("") : "no edits";
  document.querySelectorAll(".e-rm").forEach((b) => b.onclick = () => { edits.splice(+b.dataset.i, 1); drawEdits(); });
}
function addEdit(op) {
  let e;
  if ($("e-region").value === "poly") {
    if (!lastPolygon) { $("e-status").textContent = "draw a polygon with the Area tool first"; return; }
    e = { op, polygon: lastPolygon.map((c) => [c[0], c[1]]), layers: ["points", "splat", "mesh"] };
    if (clip.on) e.zrange = [+clip.lo.z.toFixed(3), +clip.hi.z.toFixed(3)];
  } else {
    if (!clip.on) { $("e-status").textContent = "turn on the clip box and size it around the region first"; return; }
    e = { op, box: [clip.lo.toArray().map((v) => +v.toFixed(3)), clip.hi.toArray().map((v) => +v.toFixed(3))],
          layers: ["points", "splat", "mesh"] };
  }
  if (op === "classify") e.class = +$("e-cls").value;
  edits.push(e);
  drawEdits();
  $("e-status").textContent = `${edits.length} edit(s) not applied yet`;
}
let pollTimer = null;
async function pollJob() {
  const s = await (await fetch("api/status")).json();
  $("e-status").textContent = `cluster job ${s.job || ""}: ${s.state}` + (s.log && s.log.length ? ` · ${s.log[s.log.length - 1].slice(0, 90)}` : "");
  if (s.state === "done") { clearInterval(pollTimer); $("e-status").textContent += " · reloading…"; setTimeout(() => location.reload(), 2500); }
  if (s.state === "failed") clearInterval(pollTimer);
}
async function applyEdits() {
  try {
    let r = await fetch("api/edits", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ edits }) });
    if (!r.ok) throw new Error((await r.json()).error);
    r = await fetch("api/apply", { method: "POST" });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error);
    $("e-status").textContent = `submitted ${j.job}`;
    clearInterval(pollTimer);
    pollTimer = setInterval(pollJob, 4000);
  } catch (e) { $("e-status").textContent = "failed: " + e.message; }
}
$("e-del").onclick = () => addEdit("delete");
$("e-keep").onclick = () => addEdit("keep");
$("e-classify").onclick = () => addEdit("classify");
$("e-apply").onclick = applyEdits;
async function connectServer() {
  try {
    const r = await fetch("api/info", { cache: "no-store" });
    if (!r.ok) return;
    const info = await r.json();
    if (info.volume) $("t-vol").style.display = "";
    if (info.edit) {
      $("sec-edit").style.display = "";
      edits = info.edits || [];
      drawEdits();
      if (info.job && (info.job.state === "queued" || info.job.state === "running")) pollTimer = setInterval(pollJob, 4000);
    }
  } catch (e) { /* static hosting: view-only */ }
}

// ---------------------------------------------------------------- 360 panoramas
let panoItems = [], panoMarkers = null, panoMode = null;
const panoMat = new THREE.ShaderMaterial({
  side: THREE.BackSide, depthWrite: false, depthTest: false,
  uniforms: { map: { value: null }, uC: { value: new THREE.Vector3() }, uYaw: { value: 0 } },
  vertexShader: `varying vec3 vW; void main() { vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz;
                 gl_Position = projectionMatrix * viewMatrix * w; }`,
  // exact equirectangular lookup in the panorama frame (z up, centre column = scanner heading, lon grows to the right)
  fragmentShader: `uniform sampler2D map; uniform vec3 uC; uniform float uYaw; varying vec3 vW;
    const float PI = 3.141592653589793;
    void main() {
      vec3 d = normalize(vW - uC);
      float c = cos(uYaw), s = sin(uYaw);
      vec3 p = vec3(c * d.x + s * d.y, -s * d.x + c * d.y, d.z);   // map -> panorama frame
      float lon = atan(-p.y, p.x), lat = asin(clamp(p.z, -1.0, 1.0));
      gl_FragColor = texture2D(map, vec2((lon + PI) / (2.0 * PI), (lat + PI / 2.0) / PI));
    }`,
});
const panoSphere = new THREE.Mesh(new THREE.SphereGeometry(1, 64, 32), panoMat);
panoSphere.renderOrder = 100;
panoSphere.frustumCulled = false;
panoSphere.visible = false;
scene.add(panoSphere);
const texLoader = new THREE.TextureLoader();

function loadPanoramas(L) {
  panoItems = L.items;
  const g = new THREE.BufferGeometry().setFromPoints(panoItems.map((it) => new THREE.Vector3(...it.p)));
  panoMarkers = new THREE.Points(g, new THREE.PointsMaterial({ color: 0x4fd1ff, size: 10, sizeAttenuation: false }));
  scene.add(panoMarkers);
  $("m-pano").textContent = panoItems.length;
}
function nearestMarker(ev, px = 14) {
  if (!panoMarkers || !panoMarkers.visible) return -1;
  let best = -1, bd = px;
  const r = renderer.domElement.getBoundingClientRect();
  panoItems.forEach((it, i) => {
    const v = new THREE.Vector3(...it.p).project(camera);
    if (v.z > 1) return;
    const d = Math.hypot((v.x + 1) / 2 * r.width - (ev.clientX - r.left), (1 - v.y) / 2 * r.height - (ev.clientY - r.top));
    if (d < bd) { bd = d; best = i; }
  });
  return best;
}
function openPano(i) {
  const it = panoItems[i];
  if (!panoMode) {
    panoMode = { cam: camera.position.clone(), tgt: controls.target.clone(), fov: camera.fov,
                 vis: [tiles && tiles.group.visible, splat && splat.visible, mesh && mesh.visible, traj && traj.visible] };
    for (const o of [tiles && tiles.group, splat, mesh, traj, panoMarkers, editBoxes, measures]) if (o) o.visible = false;
    controls.enableZoom = false; controls.enablePan = false; controls.rotateSpeed = -0.4;
  }
  panoMode.i = i;
  const c = new THREE.Vector3(...it.p);
  status.textContent = "loading 360° photo…";
  texLoader.load(it.url, (tex) => {
    tex.generateMipmaps = false; tex.minFilter = THREE.LinearFilter;          // no seam at the wrap-around
    if (panoMat.uniforms.map.value) panoMat.uniforms.map.value.dispose();
    panoMat.uniforms.map.value = tex;
  });
  panoMat.uniforms.uC.value.copy(c);
  panoMat.uniforms.uYaw.value = it.yaw;
  panoSphere.position.copy(c);
  panoSphere.visible = true;
  // keep the current viewing direction when stepping between photos
  const dir = controls.target.clone().sub(camera.position).normalize();
  if (!isFinite(dir.x) || dir.lengthSq() < 0.5) dir.set(Math.cos(it.yaw), Math.sin(it.yaw), 0);
  camera.position.copy(c);
  controls.target.copy(c).add(dir.multiplyScalar(0.01));
  camera.near = 0.001; camera.updateProjectionMatrix();
  controls.update();
  $("panobar").style.display = "flex";
  $("p-info").textContent = `${i + 1} / ${panoItems.length}`;
}
function closePano() {
  if (!panoMode) return;
  panoSphere.visible = false;
  const [a, b, c, d] = panoMode.vis;
  if (tiles) tiles.group.visible = !!a; if (splat) splat.visible = !!b; if (mesh) mesh.visible = !!c; if (traj) traj.visible = !!d;
  for (const o of [panoMarkers, editBoxes, measures]) if (o) o.visible = true;
  camera.position.copy(panoMode.cam); controls.target.copy(panoMode.tgt); camera.fov = panoMode.fov;
  controls.enableZoom = true; controls.enablePan = true; controls.rotateSpeed = 1;
  camera.near = Math.max(0.01, bboxSize / 5000); camera.updateProjectionMatrix();
  controls.update();
  panoMode = null;
  $("panobar").style.display = "none";
}
$("p-prev").onclick = () => panoMode && openPano((panoMode.i - 1 + panoItems.length) % panoItems.length);
$("p-next").onclick = () => panoMode && openPano((panoMode.i + 1) % panoItems.length);
$("p-exit").onclick = closePano;
$("l-pano").onchange = (e) => { if (panoMarkers) panoMarkers.visible = e.target.checked; };
renderer.domElement.addEventListener("wheel", (e) => {              // in 360 mode the wheel zooms the lens
  if (!panoMode) return;
  camera.fov = THREE.MathUtils.clamp(camera.fov + Math.sign(e.deltaY) * 4, 25, 100);
  camera.updateProjectionMatrix();
}, { passive: true });

// ---------------------------------------------------------------- UI wiring
function fmtCount(n) { return n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : n >= 1e3 ? (n / 1e3).toFixed(0) + "k" : String(n); }

$("c-mode").addEventListener("change", (e) => { pointMat.uniforms.uMode.value = +e.target.value; });
$("c-size").addEventListener("input", (e) => { pointMat.uniforms.uSize.value = +e.target.value * renderer.getPixelRatio(); });
$("c-detail").addEventListener("input", (e) => { if (tiles) tiles.errorTarget = 48 / +e.target.value; });
$("t-dist").onclick = () => setTool("dist");
$("t-height").onclick = () => setTool("height");
$("t-point").onclick = () => setTool("point");
$("t-area").onclick = () => setTool("area");
$("t-vol").onclick = () => setTool("volume");
$("t-clear").onclick = clearMeasures;
$("v-fit").onclick = () => fit();
$("v-top").onclick = () => fit(true);
$("toggle").onclick = () => $("side").classList.toggle("open");
$("v-link").onclick = async () => {
  // the current view + layers as a URL (works on any host the folder is published to)
  const f = (v) => v.toArray().map((x) => x.toFixed(2)).join(",");
  const q = new URLSearchParams();
  q.set("cam", f(camera.position) + "," + f(controls.target));
  for (const [k, id] of [["pc", "l-pc"], ["splat", "l-splat"], ["mesh", "l-mesh"], ["traj", "l-traj"]]) q.set(k, $(id).checked ? "1" : "0");
  q.set("color", $("c-mode").value);
  const url = location.origin + location.pathname + "?" + q.toString();
  history.replaceState(null, "", url);
  try { await navigator.clipboard.writeText(url); status.textContent = "link copied"; }
  catch (e) { status.textContent = url; }
};
$("l-pc").onchange = (e) => { if (tiles) tiles.group.visible = e.target.checked; };
$("l-traj").onchange = (e) => { if (traj) traj.visible = e.target.checked; };
$("l-splat").onchange = async (e) => {
  if (e.target.checked && !splat) {
    try { await loadSplat(S.layers.splat); } catch (err) { status.textContent = "splat failed: " + err; return; }
  }
  if (splat) splat.visible = e.target.checked;
};
$("l-mesh").onchange = async (e) => {
  if (e.target.checked && !mesh) {
    try { await loadMesh(S.layers.mesh); } catch (err) { status.textContent = "mesh failed: " + err; return; }
  }
  if (mesh) mesh.visible = e.target.checked;
};

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  if (tiles) tiles.setResolutionFromRenderer(camera, renderer);
});

// ---------------------------------------------------------------- start
async function main() {
  S = await (await fetch("data/scene.json")).json();
  document.title = S.name + " · OpenLixel";
  $("name").textContent = S.name;
  const [lo, hi] = S.view_bbox || S.bbox;
  bboxCentre.set((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
  bboxSize = Math.max(hi[0] - lo[0], hi[1] - lo[1], 1);
  // height ramp over the robust vertical range of the map
  pointMat.uniforms.uZ.value.set(lo[2], Math.min(hi[2], lo[2] + Math.max(3, (hi[2] - lo[2]) * 0.8)));
  const L = S.layers;
  const bits = [fmtCount(S.points) + " points"];
  if (L.trajectory) bits.push(L.trajectory.length_m.toFixed(0) + " m scan path");
  bits.push(S.georef ? "EPSG:" + S.georef.epsg : "local coordinates");
  $("sub").textContent = bits.join(" · ");
  if (L.pointcloud) {
    await loadPointCloud(L.pointcloud);
    if (!L.pointcloud.has_rgb) { $("c-mode").value = "1"; pointMat.uniforms.uMode.value = 1; }
  } else { $("row-pc").style.display = "none"; $("sec-pc").style.display = "none"; }
  if (L.splat) $("m-splat").textContent = fmtCount(L.splat.gaussians);
  else $("row-splat").style.display = "none";
  if (L.mesh) $("m-mesh").textContent = fmtCount(L.mesh.triangles) + " tris";
  else $("row-mesh").style.display = "none";
  if (L.trajectory) loadTrajectory(L.trajectory); else $("row-traj").style.display = "none";
  if (L.panoramas && L.panoramas.items.length) loadPanoramas(L.panoramas); else $("row-pano").style.display = "none";
  pointMat.uniforms.uSize.value = 2 * renderer.getPixelRatio();
  const q = new URLSearchParams(location.search);      // ?splat=1&mesh=1&pc=0 for links
  for (const [k, id] of [["splat", "l-splat"], ["mesh", "l-mesh"], ["pc", "l-pc"], ["traj", "l-traj"], ["pano", "l-pano"]]) {
    if (q.has(k) && $(id).closest(".row").style.display !== "none") {
      $(id).checked = q.get(k) !== "0";
      $(id).dispatchEvent(new Event("change"));
    }
  }
  fit(q.get("view") === "top");
  connectServer();
  if (q.has("p") && panoItems.length) openPano(Math.min(+q.get("p"), panoItems.length - 1));
  if (q.has("color")) { $("c-mode").value = q.get("color"); pointMat.uniforms.uMode.value = +q.get("color"); }
  const cam = (q.get("cam") || "").split(",").map(Number);
  if (cam.length === 6 && cam.every(Number.isFinite)) {
    camera.position.set(cam[0], cam[1], cam[2]);
    controls.target.set(cam[3], cam[4], cam[5]);
    controls.update();
  }
}

let frames = 0, tLast = performance.now(), fps = 0;
function countPoints() {
  let n = 0;
  if (tiles && tiles.group.visible) tiles.group.traverse((o) => { if (o.isPoints && o.visible) n += o.geometry.attributes.position.count; });
  return n;
}
renderer.setAnimationLoop(() => {
  controls.update();
  camera.updateMatrixWorld();
  if (tiles) tiles.update();
  renderer.render(scene, camera);
  for (const l of labels) {
    const v = l.p.clone().project(camera);
    const vis = v.z < 1 && Math.abs(v.x) < 1.2 && Math.abs(v.y) < 1.2;
    l.el.style.display = vis ? "block" : "none";
    if (vis) {
      l.el.style.left = ((v.x + 1) / 2) * window.innerWidth + "px";
      l.el.style.top = ((1 - v.y) / 2) * window.innerHeight + "px";
    }
  }
  frames++;
  const now = performance.now();
  if (now - tLast > 500) {
    fps = (frames * 1000) / (now - tLast);
    frames = 0; tLast = now;
    const loading = tiles ? tiles.stats.downloading + tiles.stats.parsing : 0;
    status.textContent = `${fmtCount(countPoints())} points shown · ${fps.toFixed(0)} fps` +
      (loading ? ` · loading ${loading} tiles` : "") + (tool ? ` · ${tool}: click ${pending ? "second" : "first"} point` : "") + (panoMode ? " · 360° view: drag to look, wheel to zoom, ←/→ next photo, Esc to exit" : "");
  }
});

// scripting / automated screenshots: window.openlixel.snapshot() -> PNG data URL
window.openlixel = {
  THREE, renderer, scene, camera, controls, fit,
  get tiles() { return tiles; }, get splat() { return splat; }, openPano, closePano,
  setEdits(list) { edits = list; drawEdits(); },
  snapshot() { renderer.render(scene, camera); return renderer.domElement.toDataURL("image/png"); },
};

main().catch((e) => { status.textContent = "failed to load: " + e; console.error(e); });
