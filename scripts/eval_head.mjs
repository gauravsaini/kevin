#!/usr/bin/env node
/**
 * scripts/eval_head.mjs — PHASE-1 LEGACY, RETIRED (expert review 30 Nov 2026, P2-4).
 *
 * This script evaluates the PHASE 1 head (models/kevin-head-v1/) against
 * the Phase 1 splits — NOT the shipped head_v2 (Gate v3 SHIP). It is
 * retired: running it by accident would gate/report the wrong weights
 * (same byte size, different weights). Gate v3 used
 * kevin-decision/gate-v3-run/gate_eval_v3.mts instead.
 *
 * L6 dev-eval + ONE gate run (Kevin Phase 1, unlazy leaf 1.1.6).
 *
 * Run ONLY via tsx from the repo root (the imports below are .ts sources):
 *   corepack pnpm exec tsx scripts/eval_head.mjs --split dev [--out PATH] [--skip-verify]
 *   corepack pnpm exec tsx scripts/eval_head.mjs --split test
 *
 * --split dev: dev-eval. Writes a scratch report (default
 *   /mnt/sdc3/muse/kevin-phase1/tmp/dev-eval-report.json, overridable with
 *   --out). NEVER writes eval-report.json. Runs cross-checks that validate
 *   the end-to-end ranking reading against direct ranking computations.
 * --split test: THE GATE RUN. Executes EXACTLY ONCE on the sealed test set
 *   (data/test.jsonl). Writes eval-report.json at the repo root, atomically.
 *   Refuses to run a second time unless --reseal plus --build-log <existing
 *   file> are given (a reseal is a parent-directed new evaluation; the G7
 *   oracle will fail on runs != 1, as designed). Verifies the seal BEFORE
 *   any evaluation: SHA(data/test.jsonl) must equal splits.json's
 *   test_sha256, the latest seal_history entry, and the known seal SHA.
 *   No per-row test data is printed: progress counts and aggregate numbers
 *   only. No tuning follows the gate run (M2); a failed gate is reported
 *   honestly as FAIL.
 *
 * Measurement definitions (DESIGN-HEAD.md §3.1/§3.4, [CONTRACT] rev 1):
 * - Candidate top-1/top-3 over TARGET-BEARING rows only (gold action in
 *   {click, type, hover, press_key}); action accuracy over ALL rows.
 * - Candidate ranking is read end-to-end from the shipped decision:
 *   answers.targetElement.choice (top-1) and the first 3 keys of
 *   answers.targetElement.probabilities (top-3, insertion order = rank
 *   order, top-10 slice). When the predicted action is not target-bearing
 *   the decision emits no target: top-1/top-3 count as wrong. The
 *   payload.targetId is NOT used for candidate accuracy: for `type`
 *   actions browserDecision overrides it via findSearchInput. The
 *   end-to-end reading is the REPORTED gate metric (the brief requires
 *   the head to run through planDecisionAsync).
 * - DIRECT-RANKING DIAGNOSTIC: the same ranking is ALSO computed
 *   directly with the shipped functions (rankCandidates,
 *   runHeadInference, fuseHeadScores) for every row, including rows
 *   where the decision emits no target. The direct reading is a strict
 *   extension of the end-to-end reading (proven identical wherever both
 *   exist by the agreement check) and isolates pure ranking quality
 *   from action selection. It is reported on stdout and in the dev
 *   diagnostics so the parent can see the sensitivity of the G1 verdict
 *   to the reading; it is NOT written into eval-report.json metrics.
 * - heuristic: sync planDecision (pure heuristic; planDecisionAsync with
 *   the head off runs the legacy pipeline path, NOT pure heuristic).
 * - head-blend / head-only: planDecisionAsync with head options as in N3
 *   (alpha = head.json alpha / 1.0), through the integrated path.
 * - cosine-only: canonical batched pipeline call + shipped
 *   rankWithEmbeddings over ALL candidates; action = heuristic action
 *   (rankWithEmbeddings produces no action signal).
 * - Latency = telemetry head.latencyMs (embed + head + fusion, stamped by
 *   the shipped head path). warm_miss: embedding cache cleared before each
 *   sample. warm_hit: same row immediately after its miss sample (pure
 *   hit). legacy_two_call: wall time of runPipelineInference (the paired
 *   two-call legacy path) on the same rows. Bands (D7c): short = every
 *   text (goal + all candidateText values) <= 60 chars; long = any text
 *   > 60 chars. The real fixture distribution carries no long texts; when
 *   fewer than 20 eval rows classify long, the long band is topped up
 *   with disclosed synthetic long-text decisions (goal 153 chars, 20
 *   candidate texts ~156 chars; see LONG_SYNTH_*).
 * - Determinism (G6) runs on DEV rows (no extra test touches): 25
 *   fixtures x 3 passes (fresh client = cold cache, then warm cache).
 * - Cold start: 5 fresh child processes (--cold-start-child), each timing
 *   model load + first decision on one dev row, clock started after
 *   imports (tsx startup excluded, per the design definition).
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { execFile } from 'node:child_process';
import { performance } from 'node:perf_hooks';
import { NanoClient } from '../packages/core/ai/nano-client.js';
import {
  candidateText,
  embeddedText,
  buildCandidateFeatures,
  loadHeadSession,
  runHead,
  fuseHeadScores,
  HEAD_MAX_CANDIDATES
} from '../packages/core/ai/decision-head.js';
import { rankWithEmbeddings, cosineSimilarity } from '../packages/core/ai/decision-model.js';
import { rankCandidates } from '../packages/core/perception/decision-engine.js';

// ── PHASE-1 LEGACY GUARD (expert review 30 Nov 2026, P2-4) ─────────────
// This script reads the Phase 1 head (models/kevin-head-v1/head_fp32.onnx),
// NOT the shipped head_v2. It refuses to run unless explicitly re-enabled
// for a historical re-check:
//   KEVIN_ALLOW_PHASE1_EVAL=1 tsx scripts/eval_head.mjs --split dev
// Do not point it at data-v3/; Gate v3 used gate_eval_v3.mts instead.
if (process.env.KEVIN_ALLOW_PHASE1_EVAL !== '1') {
  console.error(
    'REFUSED: scripts/eval_head.mjs is Phase-1-legacy (it reads models/kevin-head-v1/head_fp32.onnx, not the shipped head_v2). ' +
    'Set KEVIN_ALLOW_PHASE1_EVAL=1 to run a historical re-check anyway.'
  );
  process.exit(2);
}

// Cold-start clock: first statement after imports (module evaluation of the
// imports above is excluded; the child measures model load + first decision).
const T0 = performance.now();
const REPO_ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const TARGET_BEARING = new Set(['click', 'type', 'hover', 'press_key']);
const KNOWN_SEAL_SHA = '320a278ae857e4602bc065e56c9dea4b74ca90ce9ad59b5f7173c95b4bf9d7b2';
const LONG_BAND_MIN_N = 20;
const LONG_SYNTH_GOAL =
  'Please open the quarterly financial performance report document and navigate to the executive summary section for review before the meeting starts today.';
const LONG_SYNTH_CANDIDATE_PREFIX =
  'Quarterly financial performance report document executive summary section for review and approval by the committee members today';

function fail(msg) {
  console.error('EVAL-ABORT: ' + msg);
  process.exit(2);
}

function sha256Bytes(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

/** Nearest-rank percentile over an ascending-sorted array. */
function pct(sortedAsc, q) {
  if (sortedAsc.length === 0) return NaN;
  const idx = Math.min(sortedAsc.length - 1, Math.max(0, Math.ceil(q * sortedAsc.length) - 1));
  return sortedAsc[idx];
}
function medianOf(values) {
  const s = [...values].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}
function stats(values) {
  const s = [...values].sort((a, b) => a - b);
  return { n: s.length, p50: pct(s, 0.5), p95: pct(s, 0.95), min: s[0], max: s[s.length - 1] };
}

// Exact one-sided McNemar p: P(X >= b), X ~ Bin(b+c, 0.5), in log space.
// VERBATIM copy of the l6-gate.mjs oracle algorithm so the reported p
// matches the recomputed p within 1e-9.
function mcnemarP(b, c) {
  const n = b + c;
  let logC = 0;
  let sum = 0;
  for (let i = 0; i <= n; i++) {
    if (i > 0) logC += Math.log(n - i + 1) - Math.log(i);
    if (i >= b) sum += Math.exp(logC - n * Math.LN2);
  }
  return sum;
}

function parseArgs(argv) {
  const out = { split: null, outPath: null, skipVerify: false, reseal: false, buildLog: null, coldChild: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--split') out.split = argv[++i];
    else if (a === '--out') out.outPath = argv[++i];
    else if (a === '--skip-verify') out.skipVerify = true;
    else if (a === '--reseal') out.reseal = true;
    else if (a === '--build-log') out.buildLog = argv[++i];
    else if (a === '--cold-start-child') out.coldChild = true;
    else if (a === '--help' || a === '-h') { console.log('usage: tsx scripts/eval_head.mjs --split dev|test [--out PATH] [--skip-verify] [--reseal --build-log FILE]'); process.exit(0); }
    else fail('unknown argument: ' + a);
  }
  return out;
}

function loadHeadConfig() {
  const headPath = path.join(REPO_ROOT, 'models', 'kevin-head-v1', 'head.json');
  if (!fs.existsSync(headPath)) fail('head.json missing: ' + headPath);
  const head = JSON.parse(fs.readFileSync(headPath, 'utf8'));
  if (!['q8', 'fp32'].includes(head.shipped)) fail('head.json shipped must be q8 or fp32, got ' + head.shipped);
  const modelFile = head.shipped === 'q8' ? 'head_q8.onnx' : 'head_fp32.onnx';
  const modelPath = path.join(REPO_ROOT, 'models', 'kevin-head-v1', modelFile);
  if (!fs.existsSync(modelPath)) fail('shipped head ONNX missing: ' + modelPath);
  return { head, modelPath };
}

function readJsonl(buf) {
  return buf.toString('utf8').trim().split('\n').filter(Boolean).map((line) => JSON.parse(line));
}

function loadSplits() {
  const splitsPath = path.join(REPO_ROOT, 'data', 'splits.json');
  const bytes = fs.readFileSync(splitsPath);
  return { splits: JSON.parse(bytes.toString('utf8')), splitsSha256: sha256Bytes(bytes), splitsPath };
}

/** Dev rows: dataset.jsonl filtered by the splits.json manifest (split === 'dev'). */
function loadDevRows() {
  const { splits } = loadSplits();
  const datasetPath = path.join(REPO_ROOT, 'data', 'dataset.jsonl');
  const bytes = fs.readFileSync(datasetPath);
  const datasetSha256 = sha256Bytes(bytes);
  const rows = [];
  let mismatches = 0;
  for (const row of readJsonl(bytes)) {
    if (splits.splits[row.example_id] === 'dev') {
      if (row.split && row.split !== 'dev') mismatches++;
      rows.push(row);
    }
  }
  if (mismatches > 0) fail(`splits.json/row.split disagree on ${mismatches} dev rows`);
  if (rows.length === 0) fail('no dev rows found');
  return { rows, datasetSha256 };
}

/** Sealed test rows: test.jsonl ONLY (the sealed file). Seal verified first. */
function loadTestRows() {
  const { splits, splitsSha256 } = loadSplits();
  const testPath = path.join(REPO_ROOT, 'data', 'test.jsonl');
  const bytes = fs.readFileSync(testPath);
  const testSha256 = sha256Bytes(bytes);
  if (testSha256 !== splits.test_sha256) {
    fail(`seal mismatch: SHA(data/test.jsonl)=${testSha256} != splits.json test_sha256=${splits.test_sha256}`);
  }
  const hist = splits.seal_history || [];
  if (hist.length < 1 || hist[hist.length - 1].sha256 !== testSha256) {
    fail('seal mismatch: latest seal_history entry does not match SHA(data/test.jsonl)');
  }
  if (testSha256 !== KNOWN_SEAL_SHA) {
    fail(`seal mismatch: SHA(data/test.jsonl)=${testSha256} != known seal SHA ${KNOWN_SEAL_SHA}`);
  }
  const rows = readJsonl(bytes);
  if (rows.length === 0) fail('no test rows found');
  return { rows, testSha256, splitsSha256 };
}

function makeHeadClient(headCfg, alpha) {
  return new NanoClient({
    model: headCfg.head.embedder_id,
    revision: headCfg.head.embedder_revision,
    task: 'feature-extraction',
    dtype: 'q8',
    device: 'cpu',
    localBundle: path.join(REPO_ROOT, 'models'),
    head: { enabled: true, modelPath: headCfg.modelPath, alpha }
  });
}
function makeHeuristicClient(headCfg) {
  return new NanoClient({
    model: headCfg.head.embedder_id,
    revision: headCfg.head.embedder_revision,
    task: 'feature-extraction',
    dtype: 'q8',
    device: 'cpu',
    localBundle: path.join(REPO_ROOT, 'models')
  });
}

/** End-to-end ranking read: choice = top-1, first 3 probability keys = top-3. */
function rankingFromAnswer(out) {
  const t = out?.answers?.targetElement;
  if (!t || typeof t.choice !== 'string') return { top1: null, top3: [] };
  const keys = t.probabilities ? Object.keys(t.probabilities) : [];
  return { top1: t.choice, top3: keys.slice(0, 3) };
}

/** Canonical batched embedding call (== runHeadInference / prepare_head_data). */
async function embedBatch(pipe, texts) {
  const out = await pipe(texts, { pooling: 'mean', normalize: true });
  const data = out && typeof out.tolist === 'function' ? out.tolist() : out;
  const rows = Array.isArray(data?.[0]) ? data : [data];
  if (rows.length !== texts.length) throw new Error(`embed batch returned ${rows.length} rows for ${texts.length} texts`);
  return rows;
}

function execFileAsync(cmd, args, opts) {
  return new Promise((resolve) => {
    execFile(cmd, args, opts, (error, stdout, stderr) => {
      resolve({ code: error ? (typeof error.code === 'number' ? error.code : 1) : 0, stdout: String(stdout || ''), stderr: String(stderr || ''), signal: error?.signal || null, timedOut: error?.killed === true && error?.signal === 'SIGTERM' });
    });
  });
}

/**
 * Accuracy pass over `rows` with the four variants. Returns per-row records:
 * { row, tb, heu, blend, only, cosine, direct } where each variant record
 * holds { action, top1, candTop1, candTop3, actionCorrect, head }.
 * `variants` selects which async variants run ('all' or ['blend'] for the
 * dev ECE pass). `direct` (both modes) ALSO computes the direct ranking
 * diagnostic with the shipped functions and checks its agreement with the
 * end-to-end read wherever a target is emitted.
 */
async function runAccuracyPass(rows, clients, pipe, { variants = 'all', direct = false, label = 'accuracy' } = {}) {
  const wantBlend = variants === 'all' || variants.includes('blend');
  const wantOnly = variants === 'all' || variants.includes('only');
  const wantCosine = variants === 'all' || variants.includes('cosine');
  const records = [];
  const xc = { checkedHeu: 0, agreeHeu: 0, checkedBlend: 0, agreeBlend: 0, checkedOnly: 0, agreeOnly: 0, nullHeu: 0, nullBlend: 0, nullOnly: 0, nullHeuTb: 0, nullBlendTb: 0, nullOnlyTb: 0, mismatches: [], headErrors: 0 };
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    const ctx = { url: row.url || '', title: row.title || '' };
    const elements = row.elements || [];
    const tb = TARGET_BEARING.has(row.gold_action);
    const rec = { row, tb };

    // Heuristic (sync, pure).
    const heuOut = clients.heuristic.planDecision(row.goal, ctx, elements);
    const heuRank = rankingFromAnswer(heuOut);
    rec.heu = {
      action: heuOut.action?.action || null,
      top1: heuRank.top1,
      candTop1: tb && heuRank.top1 !== null && heuRank.top1 === row.gold_target_id,
      candTop3: tb && heuRank.top3.includes(row.gold_target_id),
      actionCorrect: heuOut.action?.action === row.gold_action
    };

    // Head-blend (integrated path, alpha from head.json).
    if (wantBlend) {
      const blendOut = await clients.blend.planDecisionAsync(row.goal, ctx, elements);
      const bRank = rankingFromAnswer(blendOut);
      rec.blend = {
        action: blendOut.action?.action || null,
        top1: bRank.top1,
        candTop1: tb && bRank.top1 !== null && bRank.top1 === row.gold_target_id,
        candTop3: tb && bRank.top3.includes(row.gold_target_id),
        actionCorrect: blendOut.action?.action === row.gold_action,
        head: blendOut.telemetry?.head || null,
        candProb: bRank.top1 !== null && blendOut.answers?.targetElement?.probabilities
          ? blendOut.answers.targetElement.probabilities[bRank.top1] : null,
        // Probability of the CHOSEN action (actionType.choice); the emitted
        // payload.action can be rewritten downstream (type->navigate), so
        // the choice key is the calibrated probability of the decision.
        actionProb: blendOut.answers?.actionType?.probabilities
          ? blendOut.answers.actionType.probabilities[blendOut.answers.actionType.choice] ?? null : null
      };
    }

    // Head-only (alpha = 1.0, same shipped path incl. threshold fallback).
    if (wantOnly) {
      const onlyOut = await clients.only.planDecisionAsync(row.goal, ctx, elements);
      const oRank = rankingFromAnswer(onlyOut);
      rec.only = {
        action: onlyOut.action?.action || null,
        top1: oRank.top1,
        candTop1: tb && oRank.top1 !== null && oRank.top1 === row.gold_target_id,
        candTop3: tb && oRank.top3.includes(row.gold_target_id),
        actionCorrect: onlyOut.action?.action === row.gold_action,
        head: onlyOut.telemetry?.head || null
      };
    }

    // Cosine-only: full-list cosine ranking + heuristic action.
    if (wantCosine) {
      let cosRank = { top1: null, top3: [] };
      if (elements.length > 0) {
        const texts = [row.goal, ...elements.map(candidateText)];
        const vecs = await embedBatch(pipe, texts);
        const ranked = rankWithEmbeddings(vecs[0], vecs.slice(1), elements.map((e) => e.id));
        cosRank = { top1: ranked[0]?.id ?? null, top3: ranked.slice(0, 3).map((r) => r.id) };
      }
      rec.cosine = {
        action: rec.heu.action,
        top1: cosRank.top1,
        candTop1: tb && cosRank.top1 !== null && cosRank.top1 === row.gold_target_id,
        candTop3: tb && cosRank.top3.includes(row.gold_target_id),
        actionCorrect: rec.heu.actionCorrect
      };
    }

    // Direct-ranking diagnostic: the shipped ranking functions, read
    // directly (complete for every row, including no-target rows).
    if (direct) {
      const directHeu = rankCandidates({
        context: { url: ctx.url, title: ctx.title },
        candidates: elements,
        question: row.goal,
        topK: elements.length
      }).ranked.map((r) => ({ id: r.candidate.id, score: r.score }));
      const directHeuIds = directHeu.map((c) => c.id);
      const directRec = {
        heu: {
          top1: directHeuIds[0] ?? null,
          candTop1: tb && directHeuIds[0] === row.gold_target_id,
          candTop3: tb && directHeuIds.slice(0, 3).includes(row.gold_target_id)
        }
      };
      if (heuRank.top1 === null) { xc.nullHeu++; if (tb) xc.nullHeuTb++; }
      else {
        xc.checkedHeu++;
        if (directRec.heu.top1 === heuRank.top1) xc.agreeHeu++;
        else if (xc.mismatches.length < 5) xc.mismatches.push({ variant: 'heuristic', id: row.example_id, direct: directRec.heu.top1, endToEnd: heuRank.top1 });
      }
      // Fused direct ranking for a head client: runHeadInference +
      // fuseHeadScores (candidate verdict only; empty action scores leave
      // the candidate blend + threshold verdict identical). On fallback
      // the heuristic order stands, exactly as browserDecision does.
      const fusedDirect = async (client, endToEndTop1, variantKey, agreeKey, checkedKey, nullKey, nullTbKey) => {
        try {
          const headOut = await client.runHeadInference(row.goal, ctx, elements);
          const fused = fuseHeadScores({
            headCandidateLogits: headOut.headCandidateLogits,
            headActionLogits: headOut.headActionLogits,
            heuristicCandidates: directHeu,
            heuristicActionScores: {},
            alpha: headOut.headAlpha
          });
          let ids;
          if (fused.fallbackCause) {
            ids = directHeuIds;
          } else {
            ids = directHeu.map((c) => c.id).sort((a, b) => {
              const va = fused.candidateLogScores.get(a);
              const vb = fused.candidateLogScores.get(b);
              return (vb ?? -Infinity) - (va ?? -Infinity);
            });
          }
          directRec[variantKey] = {
            top1: ids[0] ?? null,
            candTop1: tb && ids[0] === row.gold_target_id,
            candTop3: tb && ids.slice(0, 3).includes(row.gold_target_id)
          };
          if (endToEndTop1 === null) { xc[nullKey]++; if (tb) xc[nullTbKey]++; }
          else {
            xc[checkedKey]++;
            if (directRec[variantKey].top1 === endToEndTop1) xc[agreeKey]++;
            else if (xc.mismatches.length < 5) xc.mismatches.push({ variant: variantKey, id: row.example_id, direct: directRec[variantKey].top1, endToEnd: endToEndTop1 });
          }
        } catch {
          xc.headErrors++;
        }
      };
      if (rec.blend) await fusedDirect(clients.blend, rec.blend.top1, 'blend', 'agreeBlend', 'checkedBlend', 'nullBlend', 'nullBlendTb');
      if (rec.only) await fusedDirect(clients.only, rec.only.top1, 'only', 'agreeOnly', 'checkedOnly', 'nullOnly', 'nullOnlyTb');
      rec.direct = directRec;
    }

    records.push(rec);
    if ((i + 1) % 40 === 0 || i + 1 === rows.length) console.log(`${label}: ${i + 1}/${rows.length} rows`);
  }
  // Direct-ranking summary + paired McNemar (blend-direct vs heu-direct).
  let directSummary = null;
  if (direct) {
    const tbRecs = records.filter((r) => r.tb && r.direct);
    const dFrac = (variant, key) => {
      const rs = tbRecs.filter((r) => r.direct[variant]);
      return rs.length ? rs.filter((r) => r.direct[variant][key]).length / rs.length : 0;
    };
    let db = 0;
    let dc = 0;
    for (const r of tbRecs) {
      if (!r.direct.blend || !r.direct.heu) continue;
      if (r.direct.blend.candTop1 && !r.direct.heu.candTop1) db++;
      else if (!r.direct.blend.candTop1 && r.direct.heu.candTop1) dc++;
    }
    directSummary = {
      heuristic: { cand_top1: dFrac('heu', 'candTop1'), cand_top3: dFrac('heu', 'candTop3') },
      head_only: { cand_top1: dFrac('only', 'candTop1'), cand_top3: dFrac('only', 'candTop3') },
      head_blend: { cand_top1: dFrac('blend', 'candTop1'), cand_top3: dFrac('blend', 'candTop3') },
      gain: dFrac('blend', 'candTop1') - dFrac('heu', 'candTop1'),
      mcnemar: { b: db, c: dc, p: mcnemarP(db, dc), method: 'exact-binomial-one-sided' },
      n_target_bearing: tbRecs.length,
      agreement: xc
    };
  }
  return { records, directSummary };
}

function summarizeVariants(records) {
  const tbRecs = records.filter((r) => r.tb);
  const frac = (recs, key, variant) => {
    const rs = recs.filter((r) => r[variant]);
    if (rs.length === 0) return 0;
    return rs.filter((r) => r[variant][key]).length / rs.length;
  };
  const out = {};
  for (const v of ['heu', 'cosine', 'only', 'blend']) {
    if (!records[0] || !records[0][v]) continue;
    out[v] = {
      cand_top1: frac(tbRecs, 'candTop1', v),
      cand_top3: frac(tbRecs, 'candTop3', v),
      action_acc: frac(records, 'actionCorrect', v)
    };
  }
  return { summary: out, nTb: tbRecs.length };
}

function ece(pairs, bins = 10) {
  // pairs: [{p, correct}]; p must be a finite number in [0,1].
  const usable = pairs.filter((x) => typeof x.p === 'number' && Number.isFinite(x.p));
  if (usable.length === 0) return { ece: null, n: 0, bins };
  const buckets = Array.from({ length: bins }, () => ({ n: 0, correct: 0, conf: 0 }));
  for (const { p, correct } of usable) {
    const b = Math.min(bins - 1, Math.max(0, Math.floor(p * bins)));
    buckets[b].n++;
    buckets[b].correct += correct ? 1 : 0;
    buckets[b].conf += p;
  }
  let total = 0;
  for (const bk of buckets) {
    if (bk.n === 0) continue;
    total += (bk.n / usable.length) * Math.abs(bk.correct / bk.n - bk.conf / bk.n);
  }
  return { ece: total, n: usable.length, bins };
}

function bucketFallbackCause(head) {
  if (!head) return 'no-telemetry';
  if (head.used === false) return 'error: ' + String(head.fallbackCause || 'unknown').slice(0, 120);
  if (head.fallbackCause) return String(head.fallbackCause).split(' (')[0];
  return 'none';
}

function fallbackStats(records, variant) {
  const rs = records.filter((r) => r[variant]);
  const byCause = {};
  let fellBack = 0;
  for (const r of rs) {
    const h = r[variant].head;
    const isFallback = !h || h.used === false || Boolean(h.fallbackCause);
    if (isFallback) {
      fellBack++;
      const key = bucketFallbackCause(h);
      byCause[key] = (byCause[key] || 0) + 1;
    }
  }
  return { rate: rs.length ? fellBack / rs.length : 0, by_cause: byCause, n: rs.length, fellBack };
}

function isShortRow(row) {
  const texts = [row.goal, ...(row.elements || []).map(candidateText)];
  return texts.every((t) => t.length <= 60);
}

function synthLongRow(i) {
  const elements = [];
  for (let j = 0; j < HEAD_MAX_CANDIDATES; j++) {
    elements.push({
      id: `syn-${i}-${j}`,
      tag: 'button',
      role: 'button',
      text: `${LONG_SYNTH_CANDIDATE_PREFIX} option number ${j + 1} of the list`,
      placeholder: '',
      type: 'button',
      name: '',
      value: '',
      disabled: false,
      rect: { x: 10, y: 10 + j * 40, width: 200, height: 30 }
    });
  }
  return { goal: LONG_SYNTH_GOAL, url: 'https://example.test/synth', title: 'Synthetic', elements };
}

/**
 * Latency pass. Returns the [CONTRACT] latency section plus diagnostics.
 * Telemetry head.latencyMs is the primary measurement; wall times and the
 * embed/head split are diagnostics (stdout + dev report only).
 */
async function runLatencyPass(rows, clients, pipe, headCfg, rowLabel) {
  const miss = [];
  const hit = [];
  const missWall = [];
  const hitWall = [];
  const shortMiss = [];
  const longMiss = [];
  let excluded = 0;
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    const ctx = { url: row.url || '', title: row.title || '' };
    const elements = row.elements || [];
    clients.blend.embeddingCache.clear();
    const t0 = performance.now();
    const outMiss = await clients.blend.planDecisionAsync(row.goal, ctx, elements);
    const wallMiss = performance.now() - t0;
    const t1 = performance.now();
    const outHit = await clients.blend.planDecisionAsync(row.goal, ctx, elements);
    const wallHit = performance.now() - t1;
    const hMiss = outMiss.telemetry?.head;
    const hHit = outHit.telemetry?.head;
    if (hMiss?.used === true && typeof hMiss.latencyMs === 'number') {
      miss.push(hMiss.latencyMs);
      missWall.push(wallMiss);
      (isShortRow(row) ? shortMiss : longMiss).push(hMiss.latencyMs);
    } else excluded++;
    if (hHit?.used === true && typeof hHit.latencyMs === 'number') {
      hit.push(hHit.latencyMs);
      hitWall.push(wallHit);
    } else excluded++;
    if ((i + 1) % 40 === 0 || i + 1 === rows.length) console.log(`latency: ${i + 1}/${rows.length} rows`);
  }

  // Long-band top-up with disclosed synthetic long-text decisions.
  let synthLong = 0;
  const longSamples = [...longMiss];
  if (longSamples.length < LONG_BAND_MIN_N) {
    const need = LONG_BAND_MIN_N - longSamples.length;
    for (let i = 0; i < need; i++) {
      const sRow = synthLongRow(i);
      clients.blend.embeddingCache.clear();
      const out = await clients.blend.planDecisionAsync(sRow.goal, { url: sRow.url, title: sRow.title }, sRow.elements);
      const h = out.telemetry?.head;
      if (h?.used === true && typeof h.latencyMs === 'number') {
        longSamples.push(h.latencyMs);
        synthLong++;
      } else excluded++;
    }
  }
  const longDef = synthLong > 0
    ? `any text >60 chars: ${longMiss.length} ${rowLabel} + ${synthLong} synthetic long-text decisions (goal 153 chars, 20 candidate texts ~156 chars)`
    : `any text (goal + all candidate texts) >60 chars, ${rowLabel} warm-miss decisions`;
  const shortDef = `every text (goal + all candidate texts) <=60 chars, ${rowLabel} warm-miss decisions`;

  // Paired legacy baseline: the two-call path on the same rows.
  const legacy = [];
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    const t0 = performance.now();
    await clients.blend.runPipelineInference(row.goal, { url: row.url || '', title: row.title || '' }, row.elements || []);
    legacy.push(performance.now() - t0);
    if ((i + 1) % 40 === 0 || i + 1 === rows.length) console.log(`legacy-baseline: ${i + 1}/${rows.length} rows`);
  }

  // Embed-only: canonical batched call, direct pipe (no cache).
  const embedOnly = [];
  for (const row of rows) {
    const embedded = (row.elements || []).slice(0, HEAD_MAX_CANDIDATES);
    const texts = [row.goal, ...embedded.map(embeddedText)];
    const t0 = performance.now();
    await embedBatch(pipe, texts);
    embedOnly.push(performance.now() - t0);
  }

  // Head-only: runHead forward alone (embeddings + features prepared untimed).
  const session = await loadHeadSession(headCfg.modelPath, { device: undefined });
  const headOnly = [];
  const headRows = rows.slice(0, 20);
  for (const row of headRows) {
    const embedded = (row.elements || []).slice(0, HEAD_MAX_CANDIDATES);
    if (embedded.length === 0) continue;
    const texts = [row.goal, ...embedded.map(embeddedText)];
    const vecs = await embedBatch(pipe, texts);
    const goalEmb = Float32Array.from(vecs[0]);
    const candEmbs = vecs.slice(1).map((v) => Float32Array.from(v));
    const feats = embedded.map((c, idx) => buildCandidateFeatures(c, row.goal, idx, embedded.length));
    const reps = [];
    for (let r = 0; r < 3; r++) {
      const t0 = performance.now();
      await runHead(session, { goalEmb, candEmbs, feats });
      reps.push(performance.now() - t0);
    }
    headOnly.push(medianOf(reps));
  }

  const missStats = stats(miss);
  const hitStats = stats(hit);
  const legacyStats = stats(legacy);
  const shortStats = stats(shortMiss);
  const longStats = stats(longSamples);
  const embedStats = stats(embedOnly);
  const headStats = stats(headOnly);
  return {
    latency: {
      device: 'cpu',
      dtype: 'q8',
      warm_miss: { n: missStats.n, p50: missStats.p50, p95: missStats.p95 },
      warm_hit: { n: hitStats.n, p50: hitStats.p50, p95: hitStats.p95 },
      cold_start: null, // filled by the caller (child processes)
      by_band: {
        short: { n: shortStats.n, p50: shortStats.p50, p95: shortStats.p95, definition: shortDef },
        long: { n: longStats.n, p50: longStats.p50, p95: longStats.p95, definition: longDef }
      },
      legacy_two_call: { n: legacyStats.n, p50: legacyStats.p50, p95: legacyStats.p95 }
    },
    diagnostics: {
      latencyExcludedFallbacks: excluded,
      warmMissWall: stats(missWall),
      warmHitWall: stats(hitWall),
      embedOnly: embedStats,
      headOnly: headStats,
      longBandEvalRows: longMiss.length,
      longBandSynthetic: synthLong
    }
  };
}

/** G6 determinism: 25 dev fixtures x 3 passes (cold cache, then warm x2). */
async function runDeterminism(devRows, headCfg) {
  const fixtures = devRows.slice(0, 25);
  if (fixtures.length < 20) fail(`determinism needs >=20 dev fixtures, got ${fixtures.length}`);
  const client = makeHeadClient(headCfg, headCfg.head.alpha);
  const passes = [];
  for (let p = 0; p < 3; p++) {
    const triples = [];
    for (const row of fixtures) {
      const out = await client.planDecisionAsync(row.goal, { url: row.url || '', title: row.title || '' }, row.elements || []);
      triples.push([
        out.action?.action || null,
        out.action?.targetId ?? null,
        out.answers?.targetElement?.choice ?? null
      ]);
    }
    passes.push(triples);
    console.log(`determinism: pass ${p + 1}/3 done (${p === 0 ? 'cold cache' : 'warm cache'})`);
  }
  let identical = true;
  for (let i = 0; i < fixtures.length; i++) {
    const a = JSON.stringify(passes[0][i]);
    if (JSON.stringify(passes[1][i]) !== a || JSON.stringify(passes[2][i]) !== a) identical = false;
  }
  return { fixtures: fixtures.length, runs: 3, identical, cache_states: ['cold', 'warm'] };
}

/** Cold start: 5 fresh child processes, each timing model load + first decision. */
async function runColdStart() {
  const samples = [];
  const walls = [];
  for (let i = 0; i < 5; i++) {
    const t0 = performance.now();
    const res = await execFileAsync(
      'corepack',
      ['pnpm', 'exec', 'tsx', 'scripts/eval_head.mjs', '--cold-start-child'],
      { cwd: REPO_ROOT, timeout: 180000, maxBuffer: 16 * 1024 * 1024, env: process.env }
    );
    walls.push(performance.now() - t0);
    const m = res.stdout.match(/COLD_MS\s+([0-9.]+)/);
    if (res.code !== 0 || !m) {
      fail(`cold-start child ${i + 1} failed (exit ${res.code}): ${res.stdout.slice(-300)} ${res.stderr.slice(-300)}`);
    }
    samples.push(Number(m[1]));
    console.log(`cold-start: child ${i + 1}/5 = ${m[1]} ms`);
  }
  return { n: samples.length, median: medianOf(samples), samples, wallMedian: medianOf(walls) };
}

/** G5 evidence at gate time: full `pnpm verify`, counts parsed from TAP summary. */
async function runVerify() {
  const res = await execFileAsync('corepack', ['pnpm', 'verify'], {
    cwd: REPO_ROOT, timeout: 600000, maxBuffer: 64 * 1024 * 1024, env: process.env
  });
  const combined = res.stdout + '\n' + res.stderr;
  if (res.signal) throw new Error(`pnpm verify killed by signal ${res.signal} (timeout or crash); not a test result`);
  const last = (re) => {
    let m = null;
    let match;
    const g = new RegExp(re.source, 'gm');
    while ((match = g.exec(combined)) !== null) m = match;
    return m ? Number(m[1]) : null;
  };
  return {
    pnpm_verify_exit: res.code,
    tests_pass: last(/^# pass (\d+)/m),
    tests_fail: last(/^# fail (\d+)/m),
    tests_total: last(/^# tests (\d+)/m)
  };
}

function sizeSection(headCfg) {
  const embPath = path.join(REPO_ROOT, 'models', 'Xenova', 'bge-small-en-v1.5', 'onnx', 'model_quantized.onnx');
  const tokPath = path.join(REPO_ROOT, 'models', 'Xenova', 'bge-small-en-v1.5', 'tokenizer.json');
  const embedderQ8 = fs.statSync(embPath).size;
  const tokenizer = fs.statSync(tokPath).size;
  const headBytes = fs.statSync(headCfg.modelPath).size;
  return {
    embedder_q8_bytes: embedderQ8,
    head_bytes: headBytes,
    tokenizer_bytes: tokenizer,
    total_bytes: embedderQ8 + headBytes + tokenizer
  };
}

/**
 * Error analysis (DESIGN §3.4): for every head-blend candidate error, the
 * cosine between the gold and predicted candidate embeddings (fresh
 * canonical embeddings == the L3 store bit-for-bit); the share with
 * cosine >= 0.80; top-5 action + candidate confusion pairs.
 */
async function runErrorAnalysis(records, pipe) {
  const errors = records.filter((r) => r.tb && r.blend && !r.blend.candTop1);
  const cosines = [];
  let noTarget = 0;
  const candPairs = new Map();
  for (const r of errors) {
    const predId = r.blend.top1;
    if (predId === null) { noTarget++; continue; }
    const goldEl = (r.row.elements || []).find((e) => e.id === r.row.gold_target_id);
    const predEl = (r.row.elements || []).find((e) => e.id === predId);
    if (!goldEl || !predEl) { noTarget++; continue; }
    const vecs = await embedBatch(pipe, [embeddedText(goldEl), embeddedText(predEl)]);
    const cos = cosineSimilarity(vecs[0], vecs[1]);
    cosines.push(cos);
    const key = `${r.row.gold_target_id} -> ${predId}`;
    if (!candPairs.has(key)) candPairs.set(key, { gold: r.row.gold_target_id, pred: predId, count: 0, cosine: cos });
    candPairs.get(key).count++;
  }
  const actionPairs = new Map();
  for (const r of records) {
    if (r.blend && !r.blend.actionCorrect) {
      const key = `${r.row.gold_action} -> ${r.blend.action}`;
      actionPairs.set(key, (actionPairs.get(key) || 0) + 1);
    }
  }
  const topAction = [...actionPairs.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5)
    .map(([pair, count]) => { const [gold, pred] = pair.split(' -> '); return { gold, pred, count }; });
  const topCand = [...candPairs.values()].sort((a, b) => b.count - a.count).slice(0, 5);
  const ge080 = cosines.filter((c) => c >= 0.80).length;
  return {
    candidate_errors: errors.length,
    candidate_errors_with_cosine: cosines.length,
    cosine_ge_080_share: cosines.length ? ge080 / cosines.length : 0,
    no_target_errors: noTarget,
    top_action_confusions: topAction,
    top_candidate_confusions: topCand
  };
}

async function coldStartChildMain() {
  if (process.env.KEVIN_HEAD !== undefined) fail('KEVIN_HEAD is set; refusing to run with an env head override');
  const headCfg = loadHeadConfig();
  const { rows } = loadDevRows();
  const row = rows[0];
  const client = makeHeadClient(headCfg, headCfg.head.alpha);
  await client.planDecisionAsync(row.goal, { url: row.url || '', title: row.title || '' }, row.elements || []);
  const elapsed = performance.now() - T0;
  console.log(`COLD_MS ${elapsed.toFixed(1)}`);
}

async function main() {
  const argv = process.argv.slice(2);
  const args = parseArgs(argv);
  if (args.coldChild) {
    await coldStartChildMain();
    return;
  }
  if (process.env.KEVIN_HEAD !== undefined) {
    fail('KEVIN_HEAD is set; refusing to run with an env head override (head enablement must be exactly as scripted)');
  }
  if (args.split !== 'dev' && args.split !== 'test') fail('--split must be dev or test');
  const gateMode = args.split === 'test';
  const reportPath = gateMode
    ? path.join(REPO_ROOT, 'eval-report.json')
    : (args.outPath ? path.resolve(args.outPath) : '/mnt/sdc3/muse/kevin-phase1/tmp/dev-eval-report.json');

  if (gateMode) {
    if (args.outPath) fail('--out is not allowed in gate mode: the report path is fixed to eval-report.json at the repo root');
    if (args.skipVerify) fail('--skip-verify is not allowed in gate mode: G5 verify always runs');
    // Once-only guard: an existing valid v1 report refuses a second gate run.
    if (fs.existsSync(reportPath)) {
      let prev = null;
      try { prev = JSON.parse(fs.readFileSync(reportPath, 'utf8')); } catch { /* corrupt file: refuse anyway */ }
      if (prev && prev.eval_report_version === 1 && prev.gate_run) {
        if (!args.reseal) {
          fail('eval-report.json already exists with a completed gate run (runs=' + prev.gate_run.runs + '). Refusing a second gate run. A parent-directed reseal requires --reseal plus --build-log <existing entry file>.');
        }
        if (!args.buildLog || !fs.existsSync(args.buildLog)) {
          fail('--reseal requires --build-log pointing at an existing build-log entry file');
        }
      } else {
        fail('eval-report.json already exists but is not a valid v1 report; refusing to overwrite. Remove it only under parent direction.');
      }
    }
  } else {
    if (path.resolve(reportPath) === path.join(REPO_ROOT, 'eval-report.json')) {
      fail('dev mode must never write eval-report.json; use a scratch --out path');
    }
    fs.mkdirSync(path.dirname(reportPath), { recursive: true });
  }

  const headCfg = loadHeadConfig();
  const { splitsSha256 } = loadSplits();

  // Load the evaluation rows (gate mode verifies the seal first, inside
  // loadTestRows, before any evaluation happens).
  const evalData = gateMode ? loadTestRows() : loadDevRows();
  const rows = evalData.rows;
  const nTb = rows.filter((r) => TARGET_BEARING.has(r.gold_action)).length;
  console.log(`split=${args.split} rows=${rows.length} target_bearing=${nTb}`);

  // Dev rows are always available for calibration + determinism (split
  // filter; in gate mode the test evaluation reads test.jsonl only).
  const devData = loadDevRows();
  if (devData.datasetSha256 !== headCfg.head.dataset_sha256) {
    fail(`dataset SHA mismatch: SHA(data/dataset.jsonl)=${devData.datasetSha256} != head.json dataset_sha256=${headCfg.head.dataset_sha256}`);
  }
  const datasetSha256 = devData.datasetSha256;
  const testSha256 = gateMode ? evalData.testSha256 : datasetSha256;

  const clients = {
    heuristic: makeHeuristicClient(headCfg),
    blend: makeHeadClient(headCfg, headCfg.head.alpha),
    only: makeHeadClient(headCfg, 1.0)
  };
  const pipe = await clients.blend.getSession();

  // Calibration pass on DEV (never fit on test): head-blend only in gate
  // mode; in dev mode the main pass doubles as the calibration pass.
  let devBlendRecords;
  let mainResult;
  if (gateMode) {
    const devPass = await runAccuracyPass(devData.rows, clients, pipe, { variants: ['blend'], direct: true, label: 'dev-calibration' });
    devBlendRecords = devPass.records;
    mainResult = await runAccuracyPass(rows, clients, pipe, { variants: 'all', direct: true, label: 'gate-accuracy' });
  } else {
    mainResult = await runAccuracyPass(rows, clients, pipe, { variants: 'all', direct: true, label: 'dev-accuracy' });
    devBlendRecords = mainResult.records;
  }
  const records = mainResult.records;
  const { summary } = summarizeVariants(records);
  const directSummary = mainResult.directSummary;
  console.log(`direct-ranking heuristic top1=${directSummary.heuristic.cand_top1.toFixed(4)} top3=${directSummary.heuristic.cand_top3.toFixed(4)}`);
  console.log(`direct-ranking head-only top1=${directSummary.head_only.cand_top1.toFixed(4)} top3=${directSummary.head_only.cand_top3.toFixed(4)}`);
  console.log(`direct-ranking head-blend top1=${directSummary.head_blend.cand_top1.toFixed(4)} top3=${directSummary.head_blend.cand_top3.toFixed(4)}`);
  console.log(`direct-ranking gain=${directSummary.gain.toFixed(4)} mcnemar b=${directSummary.mcnemar.b} c=${directSummary.mcnemar.c} p=${directSummary.mcnemar.p}`);
  console.log(`direct-ranking agreement: ${JSON.stringify(directSummary.agreement)}`);

  // McNemar (paired, over target-bearing rows): b = blend right + heuristic
  // wrong, c = blend wrong + heuristic right, from the SAME per-row
  // correctness arrays as the top-1 fractions.
  let b = 0;
  let c = 0;
  for (const r of records) {
    if (!r.tb) continue;
    const blendRight = r.blend.candTop1;
    const heuRight = r.heu.candTop1;
    if (blendRight && !heuRight) b++;
    else if (!blendRight && heuRight) c++;
  }
  const mcnemar = { b, c, p: mcnemarP(b, c), method: 'exact-binomial-one-sided' };

  // Per-class action recall drops (gold classes present in the eval rows).
  const recallDrops = {};
  const classes = [...new Set(rows.map((r) => r.gold_action))].sort();
  for (const cls of classes) {
    const clsRows = records.filter((r) => r.row.gold_action === cls);
    const heuRecall = clsRows.filter((r) => r.heu.actionCorrect).length / clsRows.length;
    const blendRecall = clsRows.filter((r) => r.blend.actionCorrect).length / clsRows.length;
    recallDrops[cls] = heuRecall - blendRecall;
  }

  // Calibration ECE on DEV (10 bins), from head-blend probabilities.
  const candPairs = devBlendRecords
    .filter((r) => r.tb && r.blend && r.blend.candProb !== null)
    .map((r) => ({ p: r.blend.candProb, correct: r.blend.candTop1 }));
  const actPairs = devBlendRecords
    .filter((r) => r.blend && r.blend.actionProb !== null)
    .map((r) => ({ p: r.blend.actionProb, correct: r.blend.actionCorrect }));
  const candEce = ece(candPairs, 10);
  const actEce = ece(actPairs, 10);
  const calibration = {
    dev_candidate_ece: candEce.ece,
    dev_action_ece: actEce.ece,
    bins: 10,
    n_dev: devBlendRecords.length,
    n_candidate_pairs: candEce.n,
    n_action_pairs: actEce.n,
    note: 'ECE on dev only; temperatures folded into the graph; nothing fit on test'
  };

  // Fallback (head-blend variant) + head-only fallback for the report prose.
  const fallback = fallbackStats(records, 'blend');
  const fallbackOnly = fallbackStats(records, 'only');

  // Latency (primary: telemetry head.latencyMs) + paired legacy baseline.
  const latResult = await runLatencyPass(rows, clients, pipe, headCfg, gateMode ? 'test-row' : 'dev-row');
  const cold = await runColdStart();
  latResult.latency.cold_start = { n: cold.n, median: cold.median };

  // Determinism on dev rows.
  const determinism = await runDeterminism(devData.rows, headCfg);

  // Verify suite at gate time (dev mode may skip for iteration).
  let verify;
  if (args.skipVerify) {
    verify = { pnpm_verify_exit: null, tests_pass: null, tests_fail: null };
    console.log('verify: SKIPPED (--skip-verify, dev mode only)');
  } else {
    const v = await runVerify();
    verify = { pnpm_verify_exit: v.pnpm_verify_exit, tests_pass: v.tests_pass, tests_fail: v.tests_fail };
    console.log(`verify: exit=${v.pnpm_verify_exit} tests=${v.tests_total} pass=${v.tests_pass} fail=${v.tests_fail}`);
  }

  const size = sizeSection(headCfg);
  const errorAnalysis = await runErrorAnalysis(records, pipe);

  // Gate-run record. In gate mode runs is 1 (or previous+1 on a --reseal).
  let gateRun;
  if (gateMode) {
    let runs = 1;
    if (args.reseal) {
      const prev = JSON.parse(fs.readFileSync(reportPath, 'utf8'));
      runs = (prev.gate_run?.runs || 0) + 1;
    }
    gateRun = { runs, reseal: args.reseal, argv };
  } else {
    gateRun = { runs: 0, reseal: false, argv };
  }

  const report = {
    eval_report_version: 1,
    gate_run: gateRun,
    test: { sha256: testSha256, n: rows.length, n_target_bearing: nTb },
    splits_sha256: splitsSha256,
    dataset_sha256: datasetSha256,
    metrics: {
      heuristic: summary.heu,
      cosine_only: summary.cosine,
      head_only: summary.only,
      head_blend: summary.blend
    },
    mcnemar,
    action_recall_drops: recallDrops,
    latency: latResult.latency,
    size,
    fallback: { rate: fallback.rate, by_cause: fallback.by_cause },
    calibration,
    error_analysis: errorAnalysis,
    determinism,
    head: { shipped: headCfg.head.shipped, seed: headCfg.head.seed, alpha: headCfg.head.alpha },
    embedder: {
      id: headCfg.head.embedder_id,
      revision: headCfg.head.embedder_revision,
      sha256: headCfg.head.embedder_sha256
    },
    verify
  };
  if (!gateMode) {
    report.dev_diagnostics = {
      split_evaluated: 'dev',
      test_section_describes: 'dataset.jsonl SHA (dev split evaluated; sealed test untouched)',
      direct_ranking: directSummary,
      latency_diagnostics: latResult.diagnostics,
      cold_start_samples: cold.samples,
      cold_start_wall_median_ms: cold.wallMedian,
      fallback_head_only: fallbackOnly,
      head_only_metrics_note: 'head_only uses alpha=1.0 through the shipped path incl. threshold fallback'
    };
  }

  // Atomic write: temp file + rename, so a crash never leaves a partial
  // eval-report.json behind (the once-only guard keys on its existence).
  const tmpPath = `${reportPath}.tmp-${process.pid}`;
  fs.writeFileSync(tmpPath, JSON.stringify(report, null, 2) + '\n', 'utf8');
  fs.renameSync(tmpPath, reportPath);

  console.log('--- EVAL SUMMARY ---');
  console.log(`split=${args.split} n=${rows.length} n_target_bearing=${nTb}`);
  console.log(`heuristic  top1=${summary.heu.cand_top1.toFixed(4)} top3=${summary.heu.cand_top3.toFixed(4)} action=${summary.heu.action_acc.toFixed(4)}`);
  console.log(`cosine     top1=${summary.cosine.cand_top1.toFixed(4)} top3=${summary.cosine.cand_top3.toFixed(4)} action=${summary.cosine.action_acc.toFixed(4)}`);
  console.log(`head-only  top1=${summary.only.cand_top1.toFixed(4)} top3=${summary.only.cand_top3.toFixed(4)} action=${summary.only.action_acc.toFixed(4)}`);
  console.log(`head-blend top1=${summary.blend.cand_top1.toFixed(4)} top3=${summary.blend.cand_top3.toFixed(4)} action=${summary.blend.action_acc.toFixed(4)}`);
  console.log(`gain=${(summary.blend.cand_top1 - summary.heu.cand_top1).toFixed(4)} mcnemar b=${b} c=${c} p=${mcnemar.p}`);
  console.log(`latency warm_miss p50=${latResult.latency.warm_miss.p50} p95=${latResult.latency.warm_miss.p95} (n=${latResult.latency.warm_miss.n})`);
  console.log(`latency warm_hit p50=${latResult.latency.warm_hit.p50} p95=${latResult.latency.warm_hit.p95} (n=${latResult.latency.warm_hit.n})`);
  console.log(`latency cold_start median=${cold.median} (n=${cold.n})`);
  console.log(`latency short p50=${latResult.latency.by_band.short.p50} p95=${latResult.latency.by_band.short.p95} (n=${latResult.latency.by_band.short.n})`);
  console.log(`latency long p50=${latResult.latency.by_band.long.p50} p95=${latResult.latency.by_band.long.p95} (n=${latResult.latency.by_band.long.n})`);
  console.log(`latency legacy_two_call p50=${latResult.latency.legacy_two_call.p50.toFixed(2)} p95=${latResult.latency.legacy_two_call.p95.toFixed(2)} (n=${latResult.latency.legacy_two_call.n})`);
  console.log(`latency embed-only p50=${latResult.diagnostics.embedOnly.p50.toFixed(2)} p95=${latResult.diagnostics.embedOnly.p95.toFixed(2)}; head-only p50=${latResult.diagnostics.headOnly.p50.toFixed(2)} p95=${latResult.diagnostics.headOnly.p95.toFixed(2)}`);
  console.log(`fallback rate=${fallback.rate.toFixed(4)} by_cause=${JSON.stringify(fallback.by_cause)}`);
  console.log(`size total_bytes=${size.total_bytes} (embedder=${size.embedder_q8_bytes} head=${size.head_bytes} tokenizer=${size.tokenizer_bytes})`);
  console.log(`determinism identical=${determinism.identical} fixtures=${determinism.fixtures} runs=${determinism.runs}`);
  console.log(`calibration dev candidate ECE=${candEce.ece} action ECE=${actEce.ece}`);
  console.log(`report written: ${reportPath}`);
  if (gateMode) {
    console.log(`GATE-RUN argv=${JSON.stringify(argv)} time=${new Date().toISOString()} n=${rows.length} n_target_bearing=${nTb} test_sha256=${testSha256}`);
  }
}

main().catch((err) => {
  console.error('EVAL-ERROR: ' + (err?.stack || err));
  process.exit(1);
});
