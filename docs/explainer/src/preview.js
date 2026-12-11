const { chromium } = require('playwright'); const fs = require('fs');
(async () => {
  const [dir, outDir, ...times] = process.argv.slice(2);
  fs.mkdirSync(outDir, { recursive: true });
  const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1080, height: 1920 } });
  const errs = []; p.on('pageerror', e => errs.push(String(e))); p.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
  await p.goto('file://' + dir + '/explainer.html'); await p.evaluate(() => window.ready);
  for (const t of times) {
    const t0 = Date.now(); await p.evaluate(t => window.renderFrame(t), +t);
    await p.screenshot({ path: `${outDir}/f_${(+t).toFixed(2).padStart(7, '0')}.png` }); console.log(t, Date.now() - t0, 'ms');
  }
  console.log('errors:', errs.slice(0, 5)); await b.close();
})();
