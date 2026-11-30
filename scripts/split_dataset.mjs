// split_dataset.mjs — Kevin Phase 1 split + seal + train-only augmentation (L2).
//
// Reads the REAL rows written by scripts/generate_dataset.mjs (no `split`
// field — the script refuses input that already carries splits, so a stale
// run can never be double-split), assigns splits grouped by page_key,
// appends train-only augmentations, seals the test set, and writes:
//   data/dataset.jsonl  (real + augmented rows, split fields assigned)
//   data/test.jsonl     (test-split rows copied verbatim, dataset order)
//   data/splits.json    ([CONTRACT] manifest: splits map, test SHA-256,
//                        seed 42, seal_history, counts)
//   data/coverage-gaps.json (only if a split misses an action; the
//                        fixture design covers all 9 actions per page,
//                        so this file is normally NOT written)
//
// Split algorithm (DESIGN-HEAD.md section 3.2, recorded here):
//  1. Group rows by page_key. Shuffle the page list with mulberry32(42),
//     then stable-sort by group size descending (largest groups first).
//  2. Greedy assign each page to the split furthest below its row quota
//     (70/15/15 of total rows); ties break toward train, then dev, then
//     test. Action stratification holds by construction: every fixture
//     page covers all 9 gold actions, so every split does too.
//  3. Floor pass: while the test split holds fewer than 110
//     target-bearing rows (buffer above the 100 gate floor), move the
//     page with the most target-bearing rows (ties: smallest page, then
//     page_key order) from train to test, keeping train >= 240 rows;
//     if train cannot spare a page, move from dev keeping dev >= 60.
//  4. Assert every hard rule (schema, target/null, gold-in-elements,
//     fixture hosts, thin-snapshot fractions, coverage, (goal,url) and
//     (goal_template,page_key) cross-split rules, base_id rules,
//     augmented:real ratio, page overlap 0, template overlap <= 20%).
//     Any violation is a script error — the split never writes bad data.
//
// Augmentation (DESIGN section 3.3, AFTER splitting, TRAIN ONLY):
//  - shuffle x1: every train real row, elements array order shuffled.
//  - paraphrase x1: every train row whose goal_template has an entry in
//    its page's paraphrase map (from PAGE_DEFS); literals substituted
//    into the paraphrase template in order, slot counts asserted equal.
//  - perturbation x1: every 3rd train real row (sorted-id order), with
//    case/whitespace changes INSIDE quoted literals only, so the
//    goal_template is unchanged. All copies carry base_id + source
//    'synthetic'. Caps honored: shuffle <= 2, paraphrase <= 2,
//    perturbation <= 1 per base; augmented:real <= 3:1 in train.
//
// Determinism: all randomness flows from mulberry32(seed 42). Re-running
// the pipeline (generate, then split) reproduces identical output SHAs.
//
// Usage (repo root, audit env):
//   corepack pnpm exec tsx scripts/split_dataset.mjs --seed 42
// (tsx is needed because the paraphrase catalog is imported from
// generate_dataset.mjs, which imports the repo's TS extractor.)

import { PAGE_DEFS, templateOf } from './generate_dataset.mjs';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const ACTIONS9 = ['navigate', 'press_key', 'click', 'hover', 'type', 'scroll', 'extract', 'back', 'done'];
const TARGET_ACTIONS = new Set(['click', 'type', 'hover', 'press_key']);
const SOURCES = new Set(['e2e-test', 'harness', 'synthetic', 'hand-built']);
const HOSTS = new Set(['example.test', 'localhost', '127.0.0.1']);

function fail(msg) {
  console.error('SPLIT FAIL: ' + msg);
  process.exit(1);
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sha256Text(text) {
  return crypto.createHash('sha256').update(text).digest('hex');
}

function quotedLiterals(goal) {
  const out = [];
  for (const m of goal.matchAll(/"([^"]*)"/g)) out.push(m[1]);
  return out;
}

function substituteLiterals(template, literals) {
  let i = 0;
  const out = template.replace(/\{\}/g, () => {
    if (i >= literals.length) fail('paraphrase template has more slots than literals: ' + template);
    return literals[i++];
  });
  if (i !== literals.length) fail('paraphrase template has fewer slots than literals: ' + template);
  return out;
}

// Perturbation MUST always change the literal (the split script asserts
// the perturbed goal differs). Numeric / single-token literals have no
// letters to case-swap and no spaces to double, so each mode has a
// whitespace fallback that still changes the string.
function perturbLiteral(lit, mode) {
  if (lit === '') return ' ';
  if (mode === 0) {
    // Swap the case of the first alphabetic character; fall back to a
    // leading space when the literal has no letters (e.g. "8").
    if (/[A-Za-z]/.test(lit)) {
      return lit.replace(/[A-Za-z]/, (c) => (c === c.toUpperCase() ? c.toLowerCase() : c.toUpperCase()));
    }
    return ' ' + lit;
  }
  // Double the first internal space; fall back to a trailing space when
  // the literal is a single token.
  if (lit.includes(' ')) return lit.replace(' ', '  ');
  return lit + ' ';
}

function main() {
  const args = process.argv.slice(2);
  let seed = 42;
  let minTestTb = 110;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--seed') seed = Number(args[++i]);
    else if (args[i] === '--min-test-tb') minTestTb = Number(args[++i]);
    else fail('unknown arg: ' + args[i]);
  }
  if (!Number.isInteger(seed)) fail('--seed must be an integer');
  if (seed !== 42) fail('split seed must be 42 (contract)');
  const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
  const datasetPath = path.join(root, 'data', 'dataset.jsonl');
  const testPath = path.join(root, 'data', 'test.jsonl');
  const splitsPath = path.join(root, 'data', 'splits.json');
  const gapsPath = path.join(root, 'data', 'coverage-gaps.json');

  const raw = fs.readFileSync(datasetPath, 'utf8');
  const rows = raw.split('\n').filter((l) => l.trim() !== '').map((l) => JSON.parse(l));
  if (rows.length === 0) fail('no rows in ' + datasetPath);
  const ids = new Set();
  for (const r of rows) {
    if ('split' in r) fail('input already carries splits (stale run?) — re-run generate_dataset.mjs first');
    if (r.base_id) fail('input carries base_id (stale run?) — re-run generate_dataset.mjs first');
    if (ids.has(r.example_id)) fail('duplicate example_id ' + r.example_id);
    ids.add(r.example_id);
    if (!SOURCES.has(r.source)) fail(r.example_id + ': bad source ' + r.source);
    if (r.source === 'synthetic') fail(r.example_id + ': generator must emit no synthetic rows');
  }

  // --- group by page_key, greedy assign ---------------------------------
  const groups = new Map();
  for (const r of rows) {
    if (!groups.has(r.page_key)) groups.set(r.page_key, []);
    groups.get(r.page_key).push(r);
  }
  const rng = mulberry32(seed);
  const pages = [...groups.keys()];
  for (let i = pages.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [pages[i], pages[j]] = [pages[j], pages[i]];
  }
  pages.sort((a, b) => groups.get(b).length - groups.get(a).length);
  const total = rows.length;
  const quota = { train: 0.7 * total, dev: 0.15 * total, test: 0.15 * total };
  const assigned = { train: 0, dev: 0, test: 0 };
  const pageSplit = new Map();
  const order = ['train', 'dev', 'test'];
  for (const p of pages) {
    let best = 'train';
    let bestDeficit = -Infinity;
    for (const s of order) {
      const deficit = quota[s] - assigned[s];
      if (deficit > bestDeficit) {
        bestDeficit = deficit;
        best = s;
      }
    }
    pageSplit.set(p, best);
    assigned[best] += groups.get(p).length;
  }
  const targetBearing = (rs) => rs.filter((r) => TARGET_ACTIONS.has(r.gold_action)).length;
  const countSplit = (s) => [...pageSplit.entries()].filter(([, v]) => v === s).reduce((n, [p]) => n + groups.get(p).length, 0);
  const tbSplit = (s) => [...pageSplit.entries()].filter(([, v]) => v === s).reduce((n, [p]) => n + targetBearing(groups.get(p)), 0);
  // Floor pass: test must hold >= minTestTb target-bearing rows.
  for (;;) {
    if (tbSplit('test') >= minTestTb) break;
    const donors = [...pageSplit.entries()]
      .filter(([, v]) => v !== 'test')
      .map(([p, v]) => ({ p, v, tb: targetBearing(groups.get(p)), n: groups.get(p).length }))
      .sort((a, b) => b.tb - a.tb || a.n - b.n || (a.p < b.p ? -1 : 1));
    let moved = false;
    for (const d of donors) {
      const floor = d.v === 'train' ? 240 : 60;
      if (countSplit(d.v) - d.n < floor) continue;
      pageSplit.set(d.p, 'test');
      moved = true;
      break;
    }
    if (!moved) fail('cannot reach test target-bearing floor ' + minTestTb + ' without breaking split minimums');
  }
  for (const r of rows) r.split = pageSplit.get(r.page_key);
  const counts = { train: countSplit('train'), dev: countSplit('dev'), test: countSplit('test') };
  if (counts.train < 240) fail('train ' + counts.train + ' < 240');
  if (counts.dev < 60) fail('dev ' + counts.dev + ' < 60');
  if (counts.test < 60) fail('test ' + counts.test + ' < 60');
  if (tbSplit('test') < 100) fail('target-bearing test ' + tbSplit('test') + ' < 100');

  // --- train-only augmentation ------------------------------------------
  const paraByPage = new Map(PAGE_DEFS.map((d) => [d.pageKey, d.paraphrases || {}]));
  const trainReal = rows.filter((r) => r.split === 'train').sort((a, b) => (a.example_id < b.example_id ? -1 : 1));
  const augmented = [];
  const pushCopy = (base, suffix, mutate) => {
    const copy = JSON.parse(JSON.stringify(base));
    copy.example_id = base.example_id + suffix;
    copy.base_id = base.example_id;
    copy.source = 'synthetic';
    mutate(copy);
    if (copy.gold_action === 'type') {
      const lits = quotedLiterals(copy.goal);
      if (lits.length < 1) fail(copy.example_id + ': type copy without a quoted literal');
      copy.gold_text = lits[0];
    } else {
      copy.gold_text = null;
    }
    copy.goal_template = templateOf(copy.goal);
    augmented.push(copy);
  };
  for (const base of trainReal) {
    pushCopy(base, '-shuf1', (copy) => {
      const els = copy.elements;
      for (let i = els.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [els[i], els[j]] = [els[j], els[i]];
      }
    });
  }
  for (const base of trainReal) {
    const para = (paraByPage.get(base.page_key) || {})[base.goal_template];
    if (!para) continue;
    const lits = quotedLiterals(base.goal);
    pushCopy(base, '-para1', (copy) => {
      copy.goal = substituteLiterals(para, lits);
    });
  }
  trainReal.forEach((base, idx) => {
    if (idx % 3 !== 0) return;
    // Perturbation only touches quoted literals; quoteless goals have
    // nothing to perturb, and copying them verbatim would plant exact
    // duplicate rows. Skip those bases (defect found by L2 self-hunt).
    if (!base.goal.includes('"')) return;
    pushCopy(base, '-pert1', (copy) => {
      let n = 0;
      copy.goal = copy.goal.replace(/"([^"]*)"/g, (_m, lit) => '"' + perturbLiteral(lit, n++ % 2) + '"');
      if (copy.goal === base.goal) fail('perturbation left the goal unchanged: ' + base.example_id);
    });
  });
  for (const copy of augmented) {
    const base = rows.find((r) => r.example_id === copy.base_id);
    const sameGoal = copy.goal === base.goal;
    const sameOrder = JSON.stringify(copy.elements.map((e) => e.id)) === JSON.stringify(base.elements.map((e) => e.id));
    if (sameGoal && sameOrder) fail('augmented copy identical to base: ' + copy.example_id);
  }
  const all = [...rows, ...augmented].sort((a, b) => (a.example_id < b.example_id ? -1 : 1));
  const allIds = new Set(all.map((r) => r.example_id));
  if (allIds.size !== all.length) fail('duplicate example_id after augmentation');
  const trainSynth = all.filter((r) => r.split === 'train' && r.source === 'synthetic').length;
  const trainRealCount = all.filter((r) => r.split === 'train' && r.source !== 'synthetic').length;
  if (trainSynth > 3 * trainRealCount) fail(`augmented:real ${trainSynth}:${trainRealCount} exceeds 3:1 in train`);

  // --- hard-rule assertions (mirror the G1 oracle) ----------------------
  const byId = new Map(all.map((r) => [r.example_id, r]));
  const perSplit = { train: [], dev: [], test: [] };
  for (const r of all) {
    for (const f of ['example_id', 'goal', 'page_key', 'goal_template', 'url', 'title', 'elements', 'gold_action', 'gold_target_id', 'gold_text', 'source', 'split']) {
      if (!(f in r)) fail(r.example_id + ': missing field ' + f);
    }
    if (!Array.isArray(r.elements)) fail(r.example_id + ': elements not an array');
    if (!ACTIONS9.includes(r.gold_action)) fail(r.example_id + ': bad gold_action');
    if (!SOURCES.has(r.source)) fail(r.example_id + ': bad source');
    const isTarget = TARGET_ACTIONS.has(r.gold_action);
    if (isTarget && !r.gold_target_id) fail(r.example_id + ': target action without gold_target_id');
    if (!isTarget && r.gold_target_id !== null) fail(r.example_id + ': no-target action with gold_target_id');
    if (r.gold_target_id && !r.elements.some((el) => el.id === r.gold_target_id)) fail(r.example_id + ': gold target not in elements');
    if (r.url) {
      let host;
      try { host = new URL(r.url).hostname; } catch { fail(r.example_id + ': bad url'); host = ''; }
      if (!HOSTS.has(host)) fail(r.example_id + ': non-fixture url host ' + host);
    }
    if (r.base_id && !byId.has(r.base_id)) fail(r.example_id + ': base_id names no example');
    perSplit[r.split].push(r);
  }
  for (const s of ['train', 'dev', 'test']) {
    const thin = perSplit[s].filter((r) => r.elements.length < 2).length;
    if (thin / perSplit[s].length > 0.1) fail(`${s}: ${thin}/${perSplit[s].length} snapshots have <2 candidates`);
  }
  const missing = [];
  for (const s of ['train', 'dev', 'test']) {
    const present = new Set(perSplit[s].map((r) => r.gold_action));
    for (const a of ACTIONS9) if (!present.has(a)) missing.push({ split: s, action: a });
  }
  const pairKey = (r, f1, f2) => JSON.stringify([r[f1], r[f2]]);
  const checkCross = (f1, f2, forbid) => {
    const seen = new Map();
    for (const r of all) {
      const k = pairKey(r, f1, f2);
      if (!seen.has(k)) seen.set(k, new Set());
      seen.get(k).add(r.split);
    }
    for (const [k, ss] of seen) {
      if (forbid(ss)) fail(`(${f1},${f2}) pair crosses splits: ${k}`);
    }
  };
  checkCross('goal', 'url', (ss) => ss.size > 1);
  checkCross('goal_template', 'page_key', (ss) => (ss.has('train') && ss.has('test')) || (ss.has('train') && ss.has('dev')));
  const baseSplit = {};
  for (const r of all) {
    const b = r.base_id || r.example_id;
    if (baseSplit[b] && baseSplit[b] !== r.split) fail('base_id ' + b + ' crosses splits');
    baseSplit[b] = r.split;
  }
  const trainPages = new Set(perSplit.train.map((r) => r.page_key));
  const pageOverlap = perSplit.test.filter((r) => trainPages.has(r.page_key)).length;
  if (pageOverlap) fail(pageOverlap + ' test rows share page_key with train');
  const trainTpls = new Set(perSplit.train.map((r) => r.goal_template));
  const tplOverlap = perSplit.test.filter((r) => trainTpls.has(r.goal_template)).length;
  const tplOverlapPct = (100 * tplOverlap) / perSplit.test.length;
  if (tplOverlapPct > 20) fail(`template overlap ${tplOverlap}/${perSplit.test.length} > 20%`);

  // --- write outputs ------------------------------------------------------
  const datasetText = all.map((r) => JSON.stringify(r)).join('\n') + '\n';
  const testRows = all.filter((r) => r.split === 'test');
  const testText = testRows.map((r) => JSON.stringify(r)).join('\n') + '\n';
  const testSha = sha256Text(testText);
  const finalCounts = { train: perSplit.train.length, dev: perSplit.dev.length, test: perSplit.test.length };
  const splitsDoc = {
    splits: Object.fromEntries(all.map((r) => [r.example_id, r.split])),
    test_sha256: testSha,
    test_file: 'data/test.jsonl',
    seed: 42,
    seal_history: [{ sha256: testSha, reason: 'Initial seal of the L2 test set (seed 42)' }],
    counts: finalCounts,
  };
  fs.writeFileSync(datasetPath, datasetText);
  fs.writeFileSync(testPath, testText);
  fs.writeFileSync(splitsPath, JSON.stringify(splitsDoc, null, 2) + '\n');
  if (missing.length) {
    fs.writeFileSync(gapsPath, JSON.stringify({ missing }, null, 2) + '\n');
  } else if (fs.existsSync(gapsPath)) {
    fs.unlinkSync(gapsPath);
  }
  console.log(`counts=${JSON.stringify(finalCounts)} test_target_bearing=${tbSplit('test')}`);
  console.log(`augmented_train=${trainSynth} real_train=${trainRealCount}`);
  console.log(`leakage: page_overlap=${pageOverlap} template_overlap=${tplOverlap}/${perSplit.test.length} (${tplOverlapPct.toFixed(1)}%)`);
  console.log(`coverage_gaps=${missing.length}`);
  console.log(`dataset_sha256=${sha256Text(datasetText)}`);
  console.log(`test_sha256=${testSha}`);
}

main();
