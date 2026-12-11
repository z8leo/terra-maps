// Final screenshot incl. HTML UI: engine readback drawn under the UI (headless WebGPU canvases can't be composited)
import { chromium } from 'playwright';
const [url, out, pre = ''] = process.argv.slice(2);
const browser = await chromium.launch({ args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--enable-unsafe-webgpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
page.on('pageerror', e => console.log('[pageerror]', e.message));
await page.goto(url);
await page.waitForFunction(() => document.title.includes('ready'), null, { timeout: 60000 });
if (pre) await page.evaluate(pre);
const t0 = Date.now();
while (Date.now() - t0 < 90000) { await page.waitForTimeout(1000); const s = await page.evaluate(() => app.stats()); if (Date.now() - t0 > 4000 && !/\(\+[1-9]/.test(s)) break; }
await page.mouse.move(700, 470);
await page.waitForTimeout(800);
await page.evaluate(async () => {
  const px = await app.capture();
  const c = document.getElementById('map');
  const bg = document.createElement('canvas'); bg.width = c.width; bg.height = c.height;
  bg.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(px.buffer), c.width, c.height), 0, 0);
  bg.style.cssText = 'position:fixed;inset:0;width:100vw;height:100vh;z-index:0'; c.style.visibility = 'hidden';
  document.body.prepend(bg);
});
await page.screenshot({ path: out });
console.log(await page.evaluate(() => app.stats()));
await browser.close();
