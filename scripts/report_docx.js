// Render a document spec (JSON, written by scripts/real_data_report.py) as a .docx.
//
//   node scripts/report_docx.js spec.json out.docx
//
// Blocks: {h1|h2|h3: text}, {p: text | [runs]}, {bullets: [text | [runs]]},
// {table: {cols: [..] or null, rows: [[..]], widths: [twips..], keycol, caption}}, {img: path, w: inches,
// caption}, {pagebreak: true}, {toc: true}. A run is a string or {t, b, i}.
const fs = require("fs");
const sizeOf = (p) => {
  const b = fs.readFileSync(p);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };   // PNG IHDR
};
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType,
  ShadingType, BorderStyle, ImageRun, AlignmentType, LevelFormat, PageBreak, Footer,
  PageNumber, TableOfContents, VerticalAlign,
} = require("docx");

const [, , specPath, outPath] = process.argv;
const spec = JSON.parse(fs.readFileSync(specPath, "utf8"));
const FONT = "Arial";
const PAGE_W = 11906, MARGIN = 1080;                 // A4, 0.75 in margins
const TEXT_W = PAGE_W - 2 * MARGIN;

const runs = (x, base = {}) => {
  const list = Array.isArray(x) ? x : [x];
  return list.map((r) => typeof r === "string"
    ? new TextRun({ text: r, font: FONT, ...base })
    : new TextRun({ text: r.t, bold: !!r.b, italics: !!r.i, font: FONT, ...base }));
};
const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };

function table(t) {
  const n = t.cols ? t.cols.length : t.rows[0].length;
  const widths = t.widths || Array(n).fill(Math.floor(TEXT_W / n));
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (text, w, head, align, key) => new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: head ? { fill: "DCE6F0", type: ShadingType.CLEAR, color: "auto" }
      : key ? { fill: "F2F2F2", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    verticalAlign: VerticalAlign.CENTER,
    children: [new Paragraph({ alignment: align, children: runs(String(text ?? ""),
      { size: 17, bold: head || key }) })],
  });
  const isNum = (v) => typeof v === "number" || /^[-+]?\d+(\.\d+)?%?$/.test(String(v));
  // no cols: a table without a header row; keycol: the first column is a shaded label column
  const rows = t.cols ? [new TableRow({ tableHeader: true,
    children: t.cols.map((c, i) => cell(c, widths[i], true)) })] : [];
  for (const r of t.rows) {
    rows.push(new TableRow({ cantSplit: true, children: r.map((v, i) => cell(v, widths[i], false,
      i > 0 && isNum(v) ? AlignmentType.RIGHT : AlignmentType.LEFT, t.keycol && i === 0)) }));
  }
  const out = [new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows })];
  if (t.caption) out.push(caption(t.caption));
  return out;
}
const caption = (text) => new Paragraph({ spacing: { before: 60, after: 200 },
  children: runs(text, { size: 18, italics: true, color: "404040" }) });

function image(b) {
  const { w, h } = sizeOf(b.img);
  const wIn = Math.min(b.w || 6.4, TEXT_W / 1440);
  const out = [new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, children: [
    new ImageRun({ type: "png", data: fs.readFileSync(b.img),
      transformation: { width: Math.round(wIn * 96), height: Math.round(wIn * 96 * h / w) },
      altText: { title: b.alt || "figure", description: b.alt || b.caption || "", name: "fig" } })] })];
  if (b.caption) out.push(caption(b.caption));
  return out;
}

const children = [];
for (const b of spec.blocks) {
  if (b.title) {
    children.push(new Paragraph({ heading: HeadingLevel.TITLE, children: runs(b.title) }));
    if (b.subtitle) children.push(new Paragraph({ spacing: { after: 240 },
      children: runs(b.subtitle, { size: 24, color: "404040" }) }));
  } else if (b.h1) children.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs(b.h1) }));
  else if (b.h2) children.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: runs(b.h2) }));
  else if (b.h3) children.push(new Paragraph({ heading: HeadingLevel.HEADING_3, children: runs(b.h3) }));
  else if (b.p !== undefined) children.push(new Paragraph({ spacing: { after: 140 }, children: runs(b.p) }));
  else if (b.bullets) for (const x of b.bullets) children.push(new Paragraph({
    numbering: { reference: "bullets", level: 0 }, spacing: { after: 60 }, children: runs(x) }));
  else if (b.table) children.push(...table(b.table));
  else if (b.img) children.push(...image(b));
  else if (b.pagebreak) children.push(new Paragraph({ children: [new PageBreak()] }));
  else if (b.toc) children.push(new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }));
}

const doc = new Document({
  creator: "OTS project", title: spec.title || "Report",
  styles: {
    default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", run: { font: FONT, size: 40, bold: true, color: "1F3864" },
        paragraph: { spacing: { before: 0, after: 120 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 30, bold: true, color: "1F3864" },
        paragraph: { spacing: { before: 320, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 25, bold: true, color: "2E5395" },
        paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 22, bold: true, color: "404040" },
        paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET,
    text: "\u2022", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 16838 },
      margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: "808080" })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then((buf) => fs.writeFileSync(outPath, buf));
