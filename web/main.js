// Thin web shell: forwards raw input + lifecycle to the Rust engine.
// All map behaviour (gestures, LOD, styling, labels) lives in Rust.
import init, { create_app } from './pkg/alp_web.js';

const PLACES = [
  // name, lon, lat, distance m, tilt deg, bearing deg
  ['Overview', 11.39, 47.20, 70000, 50, 0],
  ['Innsbruck', 11.394, 47.245, 11000, 62, 0],
  ['Nordkette', 11.386, 47.300, 6000, 66, 175],
  ['Seegrube (lidar)', 11.383, 47.303, 4200, 70, 0],
  ['Patscherkofel', 11.462, 47.205, 7000, 64, 330],
  ['Serles', 11.372, 47.140, 7500, 65, 20],
  ['Kalkkögel', 11.265, 47.190, 6500, 66, 70],
  ['Axamer Lizum', 11.300, 47.195, 5000, 62, 200],
];

const params = new URLSearchParams(location.search);
const canvas = document.getElementById('map');
const $ = (id) => document.getElementById(id);

function sizeCanvas() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(canvas.clientWidth * dpr);
  canvas.height = Math.round(canvas.clientHeight * dpr);
  return dpr;
}

async function main() {
  await init();
  sizeCanvas();
  const app = await create_app(canvas, './data', params.has('webgl'), params.has('zerocopy'));
  window.app = app; // handy for debugging / tests
  if (params.has('nopresent')) app.set_option('present', 0); // headless golden-image tests
  $('backend').textContent = app.backend();
  $('attrib').textContent = app.attribution();

  // options
  document.querySelectorAll('input[data-opt]').forEach((el) => {
    const apply = () => {
      app.set_option(el.dataset.opt, el.checked ? 1 : 0);
      if (el.dataset.opt === 'slope') $('legend').style.display = el.checked ? 'block' : 'none';
    };
    el.addEventListener('change', apply);
    if (params.has(el.dataset.opt)) { el.checked = params.get(el.dataset.opt) !== '0'; }
    apply();
  });

  // fly-to buttons
  for (const [name, lon, lat, d, t, b] of PLACES) {
    const btn = document.createElement('button');
    btn.textContent = name;
    btn.onclick = () => app.fly_to(lon, lat, d, t, b);
    $('places').appendChild(btn);
  }

  // raw input -> engine
  const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', (e) => {
    canvas.setPointerCapture(e.pointerId);
    const [x, y] = pos(e);
    app.pointer_down(e.pointerId, x, y, e.button, e.shiftKey || e.ctrlKey || e.altKey || e.metaKey);
  });
  canvas.addEventListener('pointermove', (e) => {
    const [x, y] = pos(e);
    app.pointer_move(e.pointerId, x, y);
    lastHover = [x, y];
  });
  const up = (e) => app.pointer_up(e.pointerId);
  canvas.addEventListener('pointerup', up);
  canvas.addEventListener('pointercancel', up);
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    const [x, y] = pos(e);
    const k = e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1;
    app.wheel(e.deltaY * k, x, y);
  }, { passive: false });

  window.addEventListener('resize', () => {
    const dpr = sizeCanvas();
    app.resize(canvas.width, canvas.height, dpr);
  });

  let lastHover = null;
  let frames = 0;
  let lastStats = 0;
  function loop(t) {
    if (app.frame(t)) frames++;
    if (t - lastStats > 500) {
      lastStats = t;
      $('stats').textContent = app.stats();
      if (lastHover) {
        const q = app.query(lastHover[0], lastHover[1]);
        $('cursor').textContent = q.length
          ? `${q[1].toFixed(5)}°N ${q[0].toFixed(5)}°E · ${Math.round(q[2])} m · slope ${q[3].toFixed(0)}°`
          : 'no terrain under cursor';
      }
    }
    requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);

  if (params.has('place')) {
    const p = PLACES.find((p) => p[0].toLowerCase().startsWith(params.get('place').toLowerCase()));
    if (p) app.fly_to(p[1], p[2], p[3], p[4], p[5]);
  }
  document.title = 'Alpine Map · ready';
}

main().catch((e) => {
  console.error(e);
  const el = $('error');
  el.style.display = 'block';
  el.textContent = 'Failed to start: ' + (e && e.message ? e.message : e) + ' — try ?webgl';
  document.title = 'Alpine Map · error';
});
