// usage: node inline.js BUILD_DIR  -> BUILD_DIR/explainer.html (template + data.json + timeline.json)
const fs = require('fs'), path = require('path'); const dir = process.argv[2];
const tpl = fs.readFileSync(path.join(__dirname, 'explainer.template.html'), 'utf8');
const out = tpl.replace('__DATA__', fs.readFileSync(path.join(dir, 'data.json'), 'utf8'))
  .replace('__TIMELINE__', fs.readFileSync(path.join(dir, 'timeline.json'), 'utf8'));
fs.writeFileSync(path.join(dir, 'explainer.html'), out);
