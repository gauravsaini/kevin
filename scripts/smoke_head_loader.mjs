#!/usr/bin/env node
// Step-3 smoke re-verification THROUGH loadModel (L1, kevin-phase1).
//
// Loads the pinned local bge-small q8 bundle via the repo's loadModel
// (device cpu, dtype q8, pinned revision, localBundle 'models'), asserts
// embedding shape + unit norms on 3 fixture texts, times the canonical
// single batched call (goal + 20 short candidate texts, N=100) against
// the 50ms p95 budget, and writes the [CONTRACT] smoke report to
// /mnt/sdc3/muse/kevin-phase1/logs/smoke-loadmodel.json.
//
// Prints SMOKE-LOADMODEL-OK only after its own assertions pass. Exits
// non-zero on any failure. The script anchors itself at the repo root,
// so it may be run from any directory:
//   corepack pnpm exec tsx scripts/smoke_head_loader.mjs
//
// The 20 candidate texts are fixed realistic short UI labels (all <= 60
// chars, 1-3 words): the honest representative of "short" candidate text.
// Longer texts are a known G3 risk carried to the gate run (D7c band
// split); this smoke does not claim worst-case coverage.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadModel } from '../packages/core/ai/model-loader.ts';

// The loader resolves localBundle 'models' relative to cwd; anchor the
// process at the repo root (parent of this script's directory) so the
// smoke behaves identically regardless of invocation directory.
process.chdir(path.dirname(path.dirname(fileURLToPath(import.meta.url))));

const REVISION = 'ea104dacec62c0de699686887e3f920caeb4f3e3';
const MODEL = 'Xenova/bge-small-en-v1.5';
const REPORT_PATH = '/mnt/sdc3/muse/kevin-phase1/logs/smoke-loadmodel.json';
const BUDGET_P95_MS = 50;
const BATCH_N = 100;
const WARMUP = 10;
const NORM_TOL = 1e-3;

const GOAL = "Click the Add to Cart button";
const CANDIDATES = [
  'Add to Cart',
  'Buy Now',
  'Proceed to Checkout',
  'Continue Shopping',
  'Search',
  'Search products',
  'Sign In',
  'Create Account',
  'Home',
  'Next Page',
  'Previous',
  'Add to Wishlist',
  'View Cart',
  'Apply Coupon',
  'Filter by Price',
  'Sort by Popularity',
  'Read Reviews',
  'Contact Support',
  'Track Order',
  'Back to Results',
];

function fail(message) {
  console.error('SMOKE FAIL: ' + message);
  process.exit(1);
}

function stats(xs) {
  const s = [...xs].sort((a, b) => a - b);
  const q = (p) => s[Math.min(s.length - 1, Math.floor(p * s.length))];
  const mean = s.reduce((a, b) => a + b, 0) / s.length;
  return { n: s.length, mean: +mean.toFixed(3), p50: +q(0.5).toFixed(3), p95: +q(0.95).toFixed(3), min: +s[0].toFixed(3), max: +s[s.length - 1].toFixed(3) };
}

const toList = (t) => (t && typeof t.tolist === 'function' ? t.tolist() : t);
const norm = (v) => Math.sqrt(v.reduce((a, x) => a + x * x, 0));

// Snapshot the transformers.js file cache before loading: a remote fetch
// would materialise a models--Xenova--bge-small-en-v1.5 entry. Only NEW
// entries count (a pre-existing entry is not this run's fetch).
const { env: tEnv } = await import('@huggingface/transformers');
const cacheDir = tEnv.cacheDir;
function cacheEntries() {
  try {
    return new Set(fs.readdirSync(cacheDir));
  } catch {
    return new Set();
  }
}
const cacheBefore = cacheEntries();
console.log(JSON.stringify({ cacheDir: cacheDir || null, cacheEntriesBefore: cacheBefore.size }));

const statuses = [];
const warnings = [];
const origWarn = console.warn;
console.warn = (...args) => { warnings.push(args.join(' ')); origWarn(...args); };
const t0 = performance.now();
let pipe;
try {
  pipe = await loadModel({
    model: MODEL,
    revision: REVISION,
    task: 'feature-extraction',
    dtype: 'q8',
    device: 'cpu',
    localBundle: 'models',
    onProgress: (p) => statuses.push(p.status),
  });
} finally {
  console.warn = origWarn;
}
const coldLoadMs = performance.now() - t0;

if (typeof pipe !== 'function') fail('loadModel did not return a pipeline function');
if (pipe.__kevinDevice !== 'cpu') fail('pipeline device is ' + pipe.__kevinDevice + ', expected cpu');
if (pipe.__kevinDtype !== 'q8') fail('pipeline dtype is ' + pipe.__kevinDtype + ', expected q8');
if (pipe.__kevinTask !== 'feature-extraction') fail('pipeline task is ' + pipe.__kevinTask + ', expected feature-extraction');
if (pipe.__kevinModelId !== MODEL) fail('pipeline model is ' + pipe.__kevinModelId + ', expected ' + MODEL);
console.log(JSON.stringify({ coldLoadMs: +coldLoadMs.toFixed(1), device: pipe.__kevinDevice, dtype: pipe.__kevinDtype, task: pipe.__kevinTask, statuses: [...new Set(statuses)] }));

// Remote-fetch ruling (verified in installed transformers.js 4.3.0,
// transformers.node.mjs): 'progress' events fire while READING any
// response body (loadResourceFile/readResponse), local FileResponse
// included — so loadModel's 'downloading' status is NOT a remote-fetch
// signal and is logged only. The true signals are: (1) a local miss
// logs 'Unable to load from local path' before falling through to a
// remote fetch; (2) only web Responses are cached (FileResponses are
// never cached), so a remote fetch materialises a new cache entry.
const sawLocalMiss = warnings.some((w) => w.includes('Unable to load from local path'));
const cacheAfter = cacheEntries();
const newCacheEntries = [...cacheAfter].filter((e) => !cacheBefore.has(e) && /bge-small/i.test(e));
const remoteFetch = sawLocalMiss || newCacheEntries.length > 0;
if (remoteFetch) {
  fail('remote fetch detected (localMiss=' + sawLocalMiss + ', newCacheEntries=' + JSON.stringify(newCacheEntries) + ')');
}

// 3 fixture texts, canonical single batched call
const probeTexts = ["Click 'Add to Cart'", 'Add to Cart', 'Proceed to Checkout'];
const probe = toList(await pipe(probeTexts, { pooling: 'mean', normalize: true }));
if (!Array.isArray(probe) || probe.length !== 3 || !Array.isArray(probe[0]) || probe[0].length !== 384) {
  fail('bad embedding shape: ' + (Array.isArray(probe) ? probe.length + 'x' + (probe[0] && probe[0].length) : typeof probe));
}
const probeNorms = probe.map((r) => norm(r));
console.log(JSON.stringify({ rows: probe.length, dims: probe[0].length, norms: probeNorms.map((x) => +x.toFixed(4)) }));
if (probeNorms.some((x) => Math.abs(x - 1) > NORM_TOL)) fail('embedding norms not unit within ' + NORM_TOL);

// Canonical single batched call: goal + 20 short candidate texts.
if (CANDIDATES.length !== 20) fail('candidate list must hold exactly 20 texts');
if (CANDIDATES.some((t) => t.length > 60) || GOAL.length > 60) fail('batch texts must all be short (<= 60 chars)');
const batchTexts = [GOAL, ...CANDIDATES];
for (let i = 0; i < WARMUP; i++) {
  await pipe(batchTexts, { pooling: 'mean', normalize: true });
}
const samples = [];
for (let i = 0; i < BATCH_N; i++) {
  const s = performance.now();
  await pipe(batchTexts, { pooling: 'mean', normalize: true });
  samples.push(performance.now() - s);
}
const batch = stats(samples);
console.log('BATCH ' + JSON.stringify(batch));
if (batch.p95 > BUDGET_P95_MS) fail('short-text batch p95 ' + batch.p95 + 'ms exceeds ' + BUDGET_P95_MS + 'ms budget');

const report = {
  via_loadModel: true,
  device: 'cpu',
  dtype: 'q8',
  revision: REVISION,
  localBundle: 'models',
  remote_fetch: false,
  embeddings: { rows: 3, dims: 384, norms_unit: true },
  batch: { n: batch.n, p50_ms: batch.p50, p95_ms: batch.p95, text_class: 'short' },
};
fs.mkdirSync(path.dirname(REPORT_PATH), { recursive: true });
fs.writeFileSync(REPORT_PATH, JSON.stringify(report, null, 2) + '\n');
console.log('REPORT ' + REPORT_PATH);
console.log('SMOKE-LOADMODEL-OK');
