// usage: node capture.mjs <url> <out.png> <waitMs> [js-before-wait] [--ui]
// Reads pixels back through the engine (works for WebGPU + WebGL2), optional UI overlay via page screenshot.
import { chromium } from 'playwright';
import fs from 'fs';
const [url, out, wait = '10000', pre = '', w = '1280', h = '800'] = process.argv.slice(2);
const browser = await chromium.launch({ args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--enable-unsafe-webgpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: +w, height: +h } });
page.on('console', m => { if (!['log', 'debug', 'info'].includes(m.type())) console.log('[console]', m.type(), m.text().slice(0, 300)); });
page.on('pageerror', e => console.log('[pageerror]', e.message));
await page.goto(url);
await page.waitForFunction(() => document.title.includes('ready') || document.title.includes('error'), null, { timeout: 120000 });
if (pre) await page.evaluate(pre);
// wait until streaming settles (no tiles in flight) or timeout
const t0 = Date.now();
while (Date.now() - t0 < +wait) {
  await page.waitForTimeout(1000);
  const s = await page.evaluate(() => app.stats()); if (process.env.V) console.log(((Date.now()-t0)/1000).toFixed(0)+'s', s);
  if (Date.now() - t0 > 4000 && !/\(\+[1-9]/.test(s)) break;
}
const png = await page.evaluate(async () => {
  const px = await app.capture();
  const c = document.getElementById('map');
  const oc = new OffscreenCanvas(c.width, c.height);
  const ctx = oc.getContext('2d');
  ctx.putImageData(new ImageData(new Uint8ClampedArray(px.buffer), c.width, c.height), 0, 0);
  const blob = await oc.convertToBlob({ type: 'image/png' });
  const b = new Uint8Array(await blob.arrayBuffer());
  let s = ''; for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode(...b.subarray(i, i + 0x8000));
  return btoa(s);
});
console.log('[stats]', await page.evaluate(() => app.backend() + ' | ' + app.stats()), `(${((Date.now() - t0) / 1000).toFixed(0)}s)`);
fs.writeFileSync(out, Buffer.from(png, 'base64'));
await browser.close();
