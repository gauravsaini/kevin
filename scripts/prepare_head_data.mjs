#!/usr/bin/env node
// Canonical embedding preparation (Kevin Phase 1, L3).
//
// Precomputes FROZEN embeddings for every dataset split with the pinned
// q8 bundle, using the canonical Node pipeline call — the SAME runtime
// and call as inference (DESIGN sections 2.4/2.5). Never train on
// embeddings from Python sentence-transformers/ORT (runtime skew).
//
// Per example: ONE batched call, [goal, ...first-20 candidate texts],
// {pooling: 'mean', normalize: true}. The 20 parity texts are embedded
// as ONE batch of 20 in file order, so the P2 oracle's identical call
// reproduces the stored arrays bit-for-bit.
//
// Outputs (git-ignored, never committed — reproducible via this script):
//   data/embeddings/bge-small-en-v1.5-ea104da/embeddings.f32  (raw LE f32)
//   data/embeddings/bge-small-en-v1.5-ea104da/parity.f32      (raw LE f32)
//   data/embeddings/bge-small-en-v1.5-ea104da/index.json      ([CONTRACT] schema)
//
// Run from the repo root (the script anchors itself there):
//   corepack pnpm exec tsx scripts/prepare_head_data.mjs
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { candidateText } from '../packages/core/ai/decision-head.ts';
import { pipeline, env } from '@huggingface/transformers';

// Anchor at the repo root (parent of this script's directory) so the
// local model path 'models' and data paths resolve identically
// regardless of invocation directory.
process.chdir(path.dirname(path.dirname(fileURLToPath(import.meta.url))));

const EMBEDDER_ID = 'Xenova/bge-small-en-v1.5';
const REVISION = 'ea104dacec62c0de699686887e3f920caeb4f3e3';
const OUT_DIR = 'data/embeddings/bge-small-en-v1.5-ea104da';
const DIM = 384;
const MAX_CANDIDATES = 20;

// DESIGN section 2.3, empty-text rule (M1): if candidateText(el) is
// empty, the embedded text is `${tag} ${role} ${type}` trimmed, or
// 'element' when that is empty too. Same rule in training and
// inference; the empty check is on the exact empty string only.
export function embeddedText(el) {
  const text = candidateText(el);
  if (text !== '') return text;
  return `${el.tag || ''} ${el.role || ''} ${el.type || ''}`.trim() || 'element';
}

function fail(message) {
  console.error('FAIL: ' + message);
  process.exit(1);
}

function rowsOf(tensor) {
  const data = tensor.tolist();
  // A single-text call may return a rank-1 [384] row; normalize to [1, 384].
  return Array.isArray(data[0]) ? data : [data];
}

async function main() {
  const onnxPath = 'models/Xenova/bge-small-en-v1.5/onnx/model_quantized.onnx';
  if (!fs.existsSync(onnxPath)) fail('pinned embedder bundle missing: ' + onnxPath);
  const datasetPath = 'data/dataset.jsonl';
  const rows = fs
    .readFileSync(datasetPath, 'utf8')
    .split('\n')
    .filter(Boolean)
    .map((line) => JSON.parse(line));
  if (rows.length === 0) fail('no rows in ' + datasetPath);

  env.localModelPath = 'models';
  env.allowLocalModels = true;
  const pipe = await pipeline('feature-extraction', EMBEDDER_ID, {
    revision: REVISION,
    dtype: 'q8',
    device: 'cpu'
  });

  // First pass: count vectors so the store is one preallocated array.
  // DESIGN section 2.4: N <= 20 candidates, first 20 in elements order
  // (M1 truncation rule — elements array order is DOM order).
  let totalVectors = 0;
  let truncatedRows = 0;
  let goldBeyondCap = 0;
  for (const row of rows) {
    const n = Math.min(MAX_CANDIDATES, row.elements.length);
    if (row.elements.length > MAX_CANDIDATES) truncatedRows += 1;
    const goldIndex = row.elements.findIndex((el) => el.id === row.gold_target_id);
    if (goldIndex >= MAX_CANDIDATES) goldBeyondCap += 1;
    totalVectors += 1 + n;
  }
  const store = new Float32Array(totalVectors * DIM);
  const entries = [];
  let cursor = 0; // float32-element offset into store
  let fallbackTriggers = 0;
  let maxNormDev = 0;

  for (let r = 0; r < rows.length; r++) {
    const row = rows[r];
    // DESIGN section 2.4: ONE pipeline call per decision — goal plus
    // the first 20 candidate texts, in elements order. Goal text is the
    // raw userCommand (no lowercasing, no prefix, no trimming).
    const candidates = row.elements.slice(0, MAX_CANDIDATES);
    const texts = [row.goal];
    for (const el of candidates) {
      const text = embeddedText(el);
      if (candidateText(el) === '') fallbackTriggers += 1;
      texts.push(text);
    }
    const out = await pipe(texts, { pooling: 'mean', normalize: true });
    const vecs = rowsOf(out);
    if (vecs.length !== texts.length) {
      fail(`row ${row.example_id}: got ${vecs.length} vectors for ${texts.length} texts`);
    }
    const goalOffset = cursor;
    const candOffsets = [];
    for (let i = 0; i < vecs.length; i++) {
      const vec = vecs[i];
      if (!Array.isArray(vec) || vec.length !== DIM) {
        fail(`row ${row.example_id} text ${i}: bad vector shape`);
      }
      const f32 = Float32Array.from(vec);
      let normSq = 0;
      for (let j = 0; j < DIM; j++) normSq += f32[j] * f32[j];
      const dev = Math.abs(Math.sqrt(normSq) - 1);
      if (dev > maxNormDev) maxNormDev = dev;
      if (dev > 1e-4) fail(`row ${row.example_id} text ${i}: norm deviation ${dev}`);
      store.set(f32, cursor);
      if (i === 0) {
        // goal vector: offset already recorded as goalOffset
      } else {
        candOffsets.push(cursor);
      }
      cursor += DIM;
    }
    entries.push({ example_id: row.example_id, goal_offset: goalOffset, cand_offsets: candOffsets });
    if ((r + 1) % 200 === 0 || r + 1 === rows.length) {
      console.log(`embedded ${r + 1}/${rows.length} rows (${cursor / DIM} vectors)`);
    }
  }
  if (cursor !== totalVectors * DIM) fail(`cursor mismatch: ${cursor} vs ${totalVectors * DIM}`);

  // Parity block: the 20 parity texts as ONE batch of 20 in file order
  // with the canonical call — identical batch composition is what makes
  // bit-for-bit P2 parity achievable.
  const parityTexts = JSON.parse(fs.readFileSync('scripts/fixtures/parity-texts.json', 'utf8'));
  if (!Array.isArray(parityTexts) || parityTexts.length !== 20) {
    fail('need exactly 20 parity texts, got ' + (parityTexts && parityTexts.length));
  }
  const parityOut = await pipe(parityTexts, { pooling: 'mean', normalize: true });
  const parityVecs = rowsOf(parityOut);
  if (parityVecs.length !== 20) fail(`parity batch returned ${parityVecs.length} vectors`);
  const parityStore = new Float32Array(20 * DIM);
  const parityOffsets = [];
  for (let i = 0; i < 20; i++) {
    if (!Array.isArray(parityVecs[i]) || parityVecs[i].length !== DIM) {
      fail(`parity text ${i}: bad vector shape`);
    }
    parityStore.set(Float32Array.from(parityVecs[i]), i * DIM);
    parityOffsets.push(i * DIM);
  }

  fs.mkdirSync(OUT_DIR, { recursive: true });
  fs.writeFileSync(path.join(OUT_DIR, 'embeddings.f32'), Buffer.from(store.buffer));
  fs.writeFileSync(path.join(OUT_DIR, 'parity.f32'), Buffer.from(parityStore.buffer));
  const index = {
    embedder_id: EMBEDDER_ID,
    revision: REVISION,
    dtype: 'q8',
    pooling: 'mean',
    normalize: true,
    dim: DIM,
    file: 'embeddings.f32',
    entries,
    parity: { file: 'parity.f32', offsets: parityOffsets }
  };
  fs.writeFileSync(path.join(OUT_DIR, 'index.json'), JSON.stringify(index, null, 2) + '\n');

  console.log(`rows=${rows.length} vectors=${totalVectors} bytes=${store.byteLength + parityStore.byteLength}`);
  console.log(`truncated_rows=${truncatedRows} gold_beyond_cap=${goldBeyondCap} fallback_triggers=${fallbackTriggers}`);
  console.log(`max_norm_deviation=${maxNormDev}`);
  console.log('PREPARE-OK ' + OUT_DIR);
}

// Run main only when executed directly (not when imported for testing
// the exported embeddedText helper).
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((e) => fail('prepare failed: ' + (e && e.stack || e)));
}
