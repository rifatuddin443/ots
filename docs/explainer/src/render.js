// Render every frame with N parallel pages, each piping JPEGs into its own x264 segment.
const { chromium } = require('playwright'); const fs = require('fs'); const { spawn } = require('child_process');
(async () => {
  const [dir, outDir, nW = '3', fpsArg = '30'] = process.argv.slice(2); const N = +nW, FPS = +fpsArg;
  fs.mkdirSync(outDir, { recursive: true });
  const b = await chromium.launch();
  const p0 = await b.newPage({ viewport: { width: 1080, height: 1920 } });
  await p0.goto('file://' + dir + '/explainer.html'); await p0.evaluate(() => window.ready);
  const info = await p0.evaluate(() => window.EXPLAINER);
  fs.writeFileSync(outDir + '/events.json', JSON.stringify(info));
  const total = Math.ceil(info.duration * FPS), per = Math.ceil(total / N); await p0.close();
  console.log('frames', total, 'duration', info.duration);
  const t0 = Date.now();
  await Promise.all([...Array(N).keys()].map(async w => {
    const a = w * per, z = Math.min(total, a + per); if (a >= z) return;
    const page = await b.newPage({ viewport: { width: 1080, height: 1920 } });
    await page.goto('file://' + dir + '/explainer.html'); await page.evaluate(() => window.ready);
    const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'mjpeg', '-i', '-',
      '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-r', String(FPS), `${outDir}/seg${w}.mp4`], { stdio: ['pipe', 'inherit', 'inherit'] });
    for (let f = a; f < z; f++) {
      await page.evaluate(t => window.renderFrame(t), f / FPS);
      const buf = await page.screenshot({ type: 'jpeg', quality: 94 });
      if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once('drain', r));
      if (w === 0 && (f - a) % 150 === 0) console.log(`w0 ${f - a}/${z - a}  ${((Date.now() - t0) / 1000).toFixed(0)}s`);
    }
    ff.stdin.end(); await new Promise(r => ff.on('close', r)); await page.close();
  }));
  fs.writeFileSync(outDir + '/segs.txt', [...Array(N).keys()].map(w => `file 'seg${w}.mp4'`).join('\n') + '\n');
  console.log('done in', ((Date.now() - t0) / 1000).toFixed(0), 's'); await b.close();
})();
