// Copyright (c) 2026 SVWebo (https://github.com/SVWebo). MIT licence, see README.
// Reads benchmark tables out of a Markdown file in the style of docs/ampere-benchmarks.md
// (one "## " section per set of runs, hardware in the section's text, results in pipe tables)
// and returns one flat row per table row. Works in the browser and in Node.
(function (root) {
  'use strict';

  // Known column headings, lower-cased with backticks removed, mapped to field names.
  const COLS = [
    [/^model\s*\/\s*pack$|^model$|^pack$/, 'model_cell'],
    [/^quant/, 'quant'],
    [/^engine/, 'engine_cell'],
    [/^drafter/, 'drafter_cell'],
    [/^agg decode|^decode all/, 'dec_all'],
    [/^loaded/, 'loaded'],
    [/^16k prefill|^prefill 16k/, 'prefill_16k'],
    [/^64k prefill|^prefill 64k/, 'prefill_64k'],
    [/^prefill \(1k \/ 23k\)/, 'prefill_1k_23k'],
    [/^prefill/, 'prefill_any'],
    [/^conv decode|^decode conv/, 'dec_conv'],
    [/^struct decode|^decode struct/, 'dec_struct'],
    [/^prose decode|^decode prose/, 'dec_prose'],
    [/^decode avg/, 'dec_avg'],
    [/^warm decode/, 'dec_warm'],
    [/^think decode/, 'dec_think'],
    [/^peak coding/, 'dec_peak'],
    [/^4-stream/, 'conc4'],
    [/^accept/, 'accept'],
    [/^draft len/, 'draft_len'],
    [/^contributor/, 'contributor'],
    [/^gpu/, 'gpu_cell'],
    [/^driver/, 'driver_cell'],
    [/^setup|^flags/, 'flags'],
    [/^vision/, 'vision'],
    [/^vram/, 'mem'],
  ];

  const clean = (s) => String(s || '').replace(/\*\*/g, '').replace(/\s+/g, ' ').trim();
  const plain = (s) => clean(s).replace(/`/g, '').replace(/\*/g, '');
  // A row's id comes from what the row says, not where it stands, so a linked comparison (?cmp=) keeps pointing at
  // the same runs when rows or sections are added above it. FNV-1a, 32 bit, base 36: short and never holds a comma.
  const hash = (s) => { let h = 0x811c9dc5; for (const ch of String(s)) { h ^= ch.codePointAt(0); h = Math.imul(h, 0x01000193) >>> 0; } return h.toString(36); };

  // "2,916 t/s" -> 2916; "~3,500–3,600 t/s" -> 3550; "—" -> null
  function num(s) {
    const t = plain(s).replace(/(\d),(?=\d{3})/g, '$1');
    const m = t.match(/(\d+(?:\.\d+)?)(?:\s*[–-]\s*(\d+(?:\.\d+)?))?/);
    if (!m) return null;
    return m[2] ? Math.round((parseFloat(m[1]) + parseFloat(m[2])) / 2 * 10) / 10 : parseFloat(m[1]);
  }
  // "64.6% / 94.0% / 58.8%" -> [64.6, 94, 58.8]
  const triple = (s) => plain(s).split('/').map(num);

  function slug(h) { // GitHub's heading anchors
    return h.toLowerCase().replace(/[^\p{L}\p{N}\s_-]/gu, '').trim().replace(/\s/g, '-');
  }

  function normGpu(s) {
    // RTX A-series cards match only with their RTX prefix; every other A name keeps its own name
    const m = String(s || '').match(/\b(RTX\s?A\d{4}|RTX\s?\d{4}(?:\s?Ti)?|A100|A30|A40|A10G?|A16|A2)\b/i);
    if (!m) return '';
    let g = m[1].toUpperCase().replace(/\s+/g, ' ').replace(/^RTX(?=[A\d])/, 'RTX ').replace(/(\d)TI$/, '$1 Ti').replace(/ TI$/, ' Ti');
    return g;
  }

  // Hardware and settings from a section's heading and text (everything before its first table).
  function context(title, text) {
    const all = title + '\n' + text;
    const c = { title, anchor: slug(title) };
    c.version = (all.match(/v\d+\.\d+\.\d+-ampere\.\d+/) || [''])[0];
    c.gpu = normGpu(title) || normGpu(text);
    const vram = all.match(/\((\d+)\s?GB\b/); c.vram_gb = vram ? +vram[1] : null;
    c.gpus = /\bdual\b|2\s?[x×]\s?RTX/i.test(all) ? 2 : 1;
    const pw = all.match(/(\d{3})\s?W\b/); c.power_w = pw ? +pw[1] : null;
    const dr = all.match(/driver\s*`?(\d[\d.]+)/i); c.driver = dr ? dr[1] : '';
    const os = text.match(/Windows 1[01](?: (?:IoT LTSC|LTSC|Pro|Home|Enterprise))?|Ubuntu(?: \d+\.\d+)?|Debian(?: \d+)?|Fedora(?: \d+)?|Arch Linux|WSL ?2?|Linux/i) || title.match(/Windows 1[01]|Linux/i); c.os = os ? clean(os[0]) : '';
    const qt = all.match(/\b(NVFP4|MXFP4|IQ\d_\w+|UD-\w+|Q\d_K(?:_[SMLX]+)?|Q\d_0)\b/); c.quant_hint = qt ? qt[1] : '';
    const cpu = all.match(/\b(i[3579]-\d{4,5}\w*|Ryzen \d+ \d{4}\w*|Threadripper \w+|EPYC \w+|Xeon [\w-]+)/i); c.cpu = cpu ? cpu[1] : '';
    const ram = all.match(/(\d+)\s?GiB(?: DDR\d)? RAM|(\d+)\s?GiB DDR\d/i); c.ram_gib = ram ? +(ram[1] || ram[2]) : null;
    const own = text.split('\n').filter((l) => !/legacy manual snapshot|prior to standardized/i.test(l)).join('\n'); // the banner names the later preset, not this section's command
    const cmd = own.match(/```(?:sh|bash)?\n([^`]*basalt[^`]*)```/) || own.match(/`(basalt-bench[^`]*)`/);
    c.command = cmd ? cmd[1].trim() : '';
    c.heading_model = clean(title.split(/[(—–]/)[0]).replace(/^`|`$/g, '');
    c.notes = clean(text.replace(/```[\s\S]*?```/g, '').replace(/^>.*$/gm, ''));
    return c;
  }

  // "**Qwen4-35B-A3B GSQ-RCO `Q4_K_S`** *(DFlash 2)*" -> model, quant, note
  function modelCell(s) {
    const t = clean(s);
    const q = t.match(/`([^`]+)`/);
    const note = (t.match(/\*\(([^)]*(?:\([^)]*\)[^)]*)*)\)\*/) || [])[1] || '';
    const name = clean(t.replace(/\*\(.*\)\*/, '').replace(/`[^`]+`/, '')).replace(/\*/g, '').trim();
    return { model: name, quant: q ? q[1] : '', note: plain(note) };
  }

  function drafterOf(s) {
    const t = String(s || '');
    if (/dflash\s?2/i.test(t)) return 'DFlash 2';
    if (/dflash/i.test(t)) return 'DFlash';
    if (/\bmtp\b/i.test(t)) return 'MTP';
    if (/n-?gram/i.test(t)) return 'n-gram';
    return '';
  }

  // --flags in running text, each with its value when one follows ("--kv int8", "--kv=int8", "--gpu 0,1"); a comma or full
  // stop that ends the sentence is not part of the value ("--kv int8, auto cache" gives "--kv int8").
  // A value is a quoted string, or a run that may hold a comma followed by more of it ("0,1"); a comma before a space, a
  // dash or the end ("int8, auto" or "int8,--spec") ends the value.
  const textFlags = (s) => (String(s || '').match(/--[a-z][\w-]*(?:[ =](?:"[^"]*"|'[^']*'|(?!-)(?:[^\s;,]|,(?![\s-]|$))+))?/g) || []).map((f) => f.replace(/[,.;:)]+$/, ''));

  // A Setup cell's engine arguments: code spans exactly as written, and from the text between them only the --flags, so
  // "--kv `int8` --spec `8`" gives "--kv int8 --spec 8" and "`--kv int8`, auto cache" gives "--kv int8".
  function flagArgs(s) {
    if (!/`/.test(String(s || ''))) return plain(s); // no code spans: the cell as written
    const out = [];
    String(s || '').split(/(`[^`]*`)/).forEach((part) => {
      if (/^`.*`$/.test(part)) { const c = part.slice(1, -1).trim(); if (c) out.push(c); return; }
      textFlags(plain(part)).forEach((f) => out.push(f));
    });
    return out.join(' ') || plain(s);
  }

  function splitRow(line) {
    // split on | that is not inside backticks
    const out = []; let cur = '', tick = false;
    const s = line.trim().replace(/^\|/, '').replace(/\|$/, '');
    for (const ch of s) { if (ch === '`') tick = !tick; if (ch === '|' && !tick) { out.push(cur); cur = ''; } else cur += ch; }
    out.push(cur);
    return out.map((x) => x.trim());
  }

  function parse(md, source) {
    const rows = [], sections = [];
    const parts = String(md).replace(/\r\n/g, '\n').split(/^## /m).slice(1);
    const seen = new Map(); // content key -> rows with it so far: only exact duplicates get a counter
    for (const part of parts) {
      const nl = part.indexOf('\n'); const title = clean(part.slice(0, nl < 0 ? undefined : nl).replace(/`/g, '`'));
      const body = nl < 0 ? '' : part.slice(nl + 1);
      const lines = body.split('\n');
      const first = lines.findIndex((l) => /^\s*\|/.test(l));
      if (first < 0) continue; // no table: instructions and notes
      const ctx = context(title, lines.slice(0, first).join('\n'));
      ctx.source = source || '';
      sections.push(ctx);
      let i = first;
      while (i < lines.length) {
        if (!/^\s*\|/.test(lines[i])) { i++; continue; }
        const head = splitRow(lines[i]).map((h) => plain(h).toLowerCase());
        i += 2; // header and --- line
        const fields = head.map((h) => { const k = COLS.find(([re]) => re.test(h)); return k ? k[1] : null; });
        while (i < lines.length && /^\s*\|/.test(lines[i])) {
          const cells = splitRow(lines[i]); i++;
          const r = { id: '', section: ctx.title, anchor: ctx.anchor, source: ctx.source, version: ctx.version, gpu: ctx.gpu,
            gpus: ctx.gpus, power_w: ctx.power_w, driver: ctx.driver, os: ctx.os, cpu: ctx.cpu, ram_gib: ctx.ram_gib, command: ctx.command,
            engine: 'Basalt-Ampere', model: ctx.heading_model, quant: '', note: '', flags: '', contributor: '', extra: {} };
          cells.forEach((v, j) => {
            const f = fields[j], h = head[j] || 'column ' + (j + 1);
            if (!f) { if (plain(v)) r.extra[h] = plain(v); return; }
            if (f === 'model_cell') Object.assign(r, modelCell(v));
            else if (f === 'quant') r.quant = plain(v);
            else if (f === 'engine_cell') { // "**Basalt-Ampere `5eb1fca75b` — `NVFP4`** *(note)*": engine (and commit) left of the dash, the pack right of it
              const head = plain(v.replace(/\*\(.*\)\*/, '')), [eng, pack] = head.split(/\s+[—–]\s+/);
              r.engine = /basalt/i.test(eng) ? 'Basalt-Ampere' : eng.replace(/\s*\(.*\)$/, '').trim();
              const cm = /basalt/i.test(eng) && eng.match(/\b([0-9a-f]{7,12})\b/); if (cm) r.commit = cm[1];
              if (pack) r.quant = pack.trim();
              r.note = plain((v.match(/\*\((.*)\)\*/) || v.match(/\(([^)]*)\)/) || [])[1] || r.note); }
            else if (f === 'drafter_cell') r.drafter = drafterOf(v) || r.drafter;
            else if (f === 'loaded') { r.loaded_gib = num(v); r.loaded_text = plain(v); }
            else if (f === 'prefill_1k_23k') { const t = plain(v).split('/'); r.prefill_1k = num(t[0]); r.prefill_23k = num(t[1]); }
            else if (f === 'prefill_any') { r.prefill_other = num(v); r.prefill_other_text = plain(v); const k = plain(v).match(/\((\d+)K\)/i); if (k && +k[1] === 16) r.prefill_16k = r.prefill_other; }
            else if (f === 'accept') { [r.acc_conv, r.acc_struct, r.acc_prose] = triple(v); }
            else if (f === 'draft_len') { [r.dl_conv, r.dl_struct, r.dl_prose] = triple(v); }
            else if (f === 'contributor') r.contributor = plain(v);
            else if (f === 'gpu_cell') { r.gpu = normGpu(v) || r.gpu; const p = plain(v).match(/(\d{3})\s?W/); if (p) r.power_w = +p[1]; }
            else if (f === 'driver_cell') r.driver = plain(v).split('/')[0].trim() || r.driver;
            else if (f === 'flags') { r.flags = plain(v); r.flag_args = flagArgs(v); }
            else if (f === 'vision' || f === 'mem') r[f] = plain(v);
            else r[f] = num(v);
            if (h) r.extra[h] = plain(v);
          });
          if (!r.quant && ctx.quant_hint) r.quant = ctx.quant_hint;
          if (!r.drafter) r.drafter = drafterOf(r.note + ' ' + r.flags);
          if (r.engine !== 'Basalt-Ampere') r.command = ''; // the section's basalt-bench command is not another engine's
          const nf = textFlags(r.note); r.note_args = r.engine === 'Basalt-Ampere' ? nf.join(' ') : ''; // flags written in the model note
          r.dec_chat = r.dec_conv ?? r.dec_avg ?? r.dec_warm ?? null;
          r.vram_gb = ctx.vram_gb;
          r.gpu_label = r.gpu ? (r.gpus > 1 ? '2× ' : '') + r.gpu : 'GPU not stated';
          r.key = [r.model, r.quant].filter(Boolean).join(' · ');
          if (!(r.model || r.quant)) continue;
          // the whole row as written plus the section's set-up: any change to the run gives a new id, and only identical rows share one
          const base = (source || 'md') + '#r' + hash([ctx.anchor, ctx.version, ctx.gpu, ctx.gpus, ctx.power_w, ctx.driver, ctx.os, ctx.cpu, ctx.ram_gib, ctx.vram_gb, ctx.command].map((x) => plain(x).toLowerCase()).concat(cells).join('|')); // the cells raw: `NVFP4` in backticks is a quant, plain NVFP4 part of the name
          const k = (seen.get(base) || 0) + 1; seen.set(base, k);
          r.id = k > 1 ? base + '-' + k : base;
          rows.push(r);
        }
      }
    }
    return { rows, sections };
  }

  const api = { parse, num, normGpu, slug };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.BenchMd = api;
})(this);
