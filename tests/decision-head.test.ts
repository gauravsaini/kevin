import { test } from 'node:test';
import assert from 'node:assert';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  candidateText,
  embeddedText,
  buildCandidateFeatures,
  loadHeadSession,
  runHead,
  fuseHeadScores,
  HEAD_V2_FP32_PATH,
  HEAD_V2_FP32_SHA256,
  HEAD_V2_Q8_SHA256,
  expectedHeadSha256,
  HEAD_ACTION_ORDER,
  HEAD_DEFAULT_ALPHA,
  _resetHeadSessionsForTest
} from '../packages/core/ai/decision-head.js';
import { tokenize, getTermFreq, computeSimilarity } from '../packages/core/perception/decision-engine.js';
import { browserDecision, describeModel } from '../packages/core/ai/decision-model.js';
import { lookupDecisionModel, _resetForTest as resetModelLoader } from '../packages/core/ai/model-loader.js';
import { NanoClient } from '../packages/core/ai/nano-client.js';
import {
  EmbeddingCache,
  embeddingCacheNamespace,
  candidateCacheKey,
  hashCacheKey
} from '../packages/core/ai/embedding-cache.js';

const repoRoot = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const embedderOnnxPath = path.join(repoRoot, 'models', 'Xenova', 'bge-small-en-v1.5', 'onnx', 'model_quantized.onnx');
const hasEmbedder = fs.existsSync(embedderOnnxPath);
// Shipped head_v2 (Gate v3 SHIP): the default head path the runtime uses.
const headV2OnnxPath = path.join(repoRoot, 'models', 'kevin-head-v2', 'head_v2_fp32.onnx');
const hasHeadV2 = fs.existsSync(headV2OnnxPath);

// Independent softmax for expected-value computation (verifies wiring,
// not the math library: id-join, masking, thresholds, alpha application).
function softmax(xs: number[]): number[] {
  const m = Math.max(...xs);
  const ex = xs.map((x) => Math.exp(x - m));
  const s = ex.reduce((a, b) => a + b, 0);
  return ex.map((e) => e / s);
}

function approx(actual: number, expected: number, eps = 1e-9): void {
  assert.ok(
    Math.abs(actual - expected) < eps,
    `expected ${actual} to be within ${eps} of ${expected}`
  );
}

const ALL_ACTIONS = ['navigate', 'press_key', 'click', 'hover', 'type', 'scroll', 'extract', 'back', 'done'];

function uniformActionScores(value: number): Record<string, number> {
  const out: Record<string, number> = {};
  for (const a of ALL_ACTIONS) out[a] = value;
  return out;
}

// ── Pure API ─────────────────────────────────────────────────────────

test('candidateText joins present fields, filters falsy, slices to 200', () => {
  const c: any = { id: 'x', text: 'Search', ariaLabel: '', name: 'q', placeholder: undefined, title: 'T' };
  assert.strictEqual(candidateText(c), 'Search q T');
  assert.strictEqual(candidateText({ id: 'y' } as any), '');
  const long = candidateText({ id: 'z', text: 'a'.repeat(300) } as any);
  assert.strictEqual(long.length, 200);
});

test('embeddedText applies the empty-text rule with exact-empty gating', () => {
  // Empty candidateText -> tag/role/type fallback.
  assert.strictEqual(
    embeddedText({ id: 'a', tag: 'input', role: 'searchbox', type: 'search' } as any),
    'input searchbox search'
  );
  // Whitespace-only candidateText does NOT trigger the fallback.
  assert.strictEqual(embeddedText({ id: 'b', text: '   ', tag: 'input' } as any), '   ');
  // Everything empty -> 'element'.
  assert.strictEqual(embeddedText({ id: 'c' } as any), 'element');
  // Non-empty candidateText passes through untouched.
  assert.strictEqual(embeddedText({ id: 'd', text: 'Go', tag: 'button' } as any), 'Go');
});

test('buildCandidateFeatures returns 16 features in [0,1], deterministically', () => {
  const c: any = {
    id: 'b1', text: 'Search', tag: 'button', role: 'button', type: 'submit',
    rect: { x: 10, y: 100, width: 80, height: 30 }
  };
  const f1 = buildCandidateFeatures(c, 'Click the Search button', 2, 10);
  const f2 = buildCandidateFeatures(c, 'Click the Search button', 2, 10);
  assert.strictEqual(f1.length, 16);
  assert.deepStrictEqual(f1, f2);
  for (const v of f1) assert.ok(v >= 0 && v <= 1, `feature ${v} outside [0,1]`);
});

test('buildCandidateFeatures f15 position uses the embedded count (D-L4-1)', () => {
  const c: any = { id: 'b1', text: 'X', tag: 'button' };
  assert.strictEqual(buildCandidateFeatures(c, 'click', 5, 20)[15], 5 / 19);
  assert.strictEqual(buildCandidateFeatures(c, 'click', 5, 6)[15], 1);
  assert.strictEqual(buildCandidateFeatures(c, 'click', 0, 1)[15], 0);
});

test('decision-engine exports the lexical helpers (D-L3-2 unification)', () => {
  assert.deepStrictEqual(tokenize('Hello, World!'), ['hello', 'world']);
  // getTermFreq returns a null-prototype object: compare keys, not prototypes.
  const freq = getTermFreq(['a', 'b', 'a']);
  assert.strictEqual(freq.a, 2);
  assert.strictEqual(freq.b, 1);
  const tf = getTermFreq(tokenize('search box'));
  approx(computeSimilarity(tf, tf), 1);
  assert.strictEqual(computeSimilarity(tf, getTermFreq([])), 0);
});

test('HEAD_ACTION_ORDER matches the contract order', () => {
  assert.deepStrictEqual(HEAD_ACTION_ORDER, ALL_ACTIONS);
  assert.strictEqual(HEAD_DEFAULT_ALPHA, 0.7);
});

// ── Fusion ───────────────────────────────────────────────────────────

test('fuseHeadScores joins by candidate id, never positionally (OQ-7)', () => {
  // Heuristic order is [A, B, C] with EQUAL scores; head logits arrive in
  // REVERSE id order favoring C. A positional zip would crown A; the
  // id-join must crown C.
  const res = fuseHeadScores({
    headCandidateLogits: [
      { id: 'C', logit: 5 },
      { id: 'B', logit: 0 },
      { id: 'A', logit: 0 }
    ],
    headActionLogits: uniformActionScores(0),
    heuristicCandidates: [
      { id: 'A', score: 1 },
      { id: 'B', score: 1 },
      { id: 'C', score: 1 }
    ],
    heuristicActionScores: uniformActionScores(0.1),
    alpha: 0.7
  });
  assert.strictEqual(res.fallbackCause, null);
  const pHead = softmax([5, 0, 0]); // order C, B, A as given
  const pHeu = 1 / 3;
  approx(res.candidateLogScores.get('C')!, Math.log(0.7 * pHead[0] + 0.3 * pHeu));
  approx(res.candidateLogScores.get('A')!, Math.log(0.7 * pHead[2] + 0.3 * pHeu));
  assert.ok(res.candidateLogScores.get('C')! > res.candidateLogScores.get('A')!);
  assert.ok(res.candidateLogScores.get('C')! > res.candidateLogScores.get('B')!);
  // Uniform action blend -> uniform log-scores.
  for (const a of ALL_ACTIONS) approx(res.actionLogScores[a], Math.log(1 / 9));
});

test('fuseHeadScores gives non-embedded candidates head mass 0', () => {
  const res = fuseHeadScores({
    headCandidateLogits: [{ id: 'A', logit: 3 }],
    headActionLogits: uniformActionScores(0),
    heuristicCandidates: [
      { id: 'A', score: 2 },
      { id: 'B', score: 1 },
      { id: 'C', score: 0 }
    ],
    heuristicActionScores: uniformActionScores(0.1),
    alpha: 0.7
  });
  assert.strictEqual(res.fallbackCause, null);
  const pHeu = softmax([2.1, 1.1, 0.1]);
  // B and C have no head logit: p_final = (1 - alpha) * p_heu exactly.
  approx(res.candidateLogScores.get('B')!, Math.log(0.3 * pHeu[1]));
  approx(res.candidateLogScores.get('C')!, Math.log(0.3 * pHeu[2]));
  approx(res.candidateLogScores.get('A')!, Math.log(0.7 * 1 + 0.3 * pHeu[0]));
});

test('fuseHeadScores blends over the full list past the 20-cap', () => {
  // 25 heuristic candidates, head logits for the first 20 only: the last
  // five get head mass 0 but still participate in p_heu and the threshold.
  const heu = Array.from({ length: 25 }, (_, i) => ({ id: 'c' + i, score: i === 0 ? 3 : 0.5 }));
  const head = Array.from({ length: 20 }, (_, i) => ({ id: 'c' + i, logit: i === 0 ? 4 : 0 }));
  const res = fuseHeadScores({
    headCandidateLogits: head,
    headActionLogits: uniformActionScores(0),
    heuristicCandidates: heu,
    heuristicActionScores: uniformActionScores(0.1),
    alpha: 0.7
  });
  assert.strictEqual(res.fallbackCause, null);
  assert.strictEqual(res.candidateLogScores.size, 25);
  const pHeu = softmax(heu.map((c) => c.score + 0.1));
  approx(res.candidateLogScores.get('c24')!, Math.log(0.3 * pHeu[24]));
  assert.ok(res.candidateLogScores.get('c0')! > res.candidateLogScores.get('c1')!);
});

test('fuseHeadScores treats a non-finite alpha as the default', () => {
  const base = {
    headCandidateLogits: [
      { id: 'A', logit: 3 },
      { id: 'B', logit: 0 }
    ],
    headActionLogits: uniformActionScores(0),
    heuristicCandidates: [
      { id: 'A', score: 1 },
      { id: 'B', score: 1 }
    ],
    heuristicActionScores: uniformActionScores(0.1)
  };
  assert.deepStrictEqual(fuseHeadScores({ ...base, alpha: NaN }), fuseHeadScores({ ...base, alpha: 0.7 }));
  assert.deepStrictEqual(
    fuseHeadScores({ ...base, alpha: Infinity }),
    fuseHeadScores({ ...base, alpha: 0.7 })
  );
});

test('fuseHeadScores falls back when blended top-1 is below 0.25', () => {
  const ids = ['a', 'b', 'c', 'd', 'e'];
  const res = fuseHeadScores({
    headCandidateLogits: ids.map((id) => ({ id, logit: 0 })),
    headActionLogits: uniformActionScores(0),
    heuristicCandidates: ids.map((id) => ({ id, score: 1 })),
    heuristicActionScores: uniformActionScores(0.1),
    alpha: 0.7
  });
  assert.ok(res.fallbackCause, 'expected a fallback cause for uniform 5-way blend');
  assert.match(res.fallbackCause, /threshold/);
  assert.match(res.fallbackCause, /top1=0\.200/);
});

test('fuseHeadScores falls back when the margin is below 0.03', () => {
  // Pure-head blend (alpha=1) with two near-tied leaders: top-1 passes
  // but the margin does not.
  const res = fuseHeadScores({
    headCandidateLogits: [
      { id: 'A', logit: 1.0 },
      { id: 'B', logit: 0.99 },
      { id: 'C', logit: -5 }
    ],
    headActionLogits: uniformActionScores(0),
    heuristicCandidates: [
      { id: 'A', score: 1 },
      { id: 'B', score: 1 },
      { id: 'C', score: 1 }
    ],
    heuristicActionScores: uniformActionScores(0.1),
    alpha: 1
  });
  assert.ok(res.fallbackCause, 'expected a margin fallback cause');
  assert.match(res.fallbackCause, /threshold/);
});

test('fuseHeadScores structural guards name their cause', () => {
  const base = {
    headActionLogits: uniformActionScores(0),
    heuristicActionScores: uniformActionScores(0.1),
    alpha: 0.7
  };
  assert.strictEqual(
    fuseHeadScores({ ...base, headCandidateLogits: [], heuristicCandidates: [] }).fallbackCause,
    'no-candidates'
  );
  assert.strictEqual(
    fuseHeadScores({ ...base, headCandidateLogits: [], heuristicCandidates: [{ id: 'A', score: 1 }] }).fallbackCause,
    'no-head-candidates'
  );
  assert.strictEqual(
    fuseHeadScores({
      ...base,
      headCandidateLogits: [{ id: 'Z', logit: 5 }],
      heuristicCandidates: [{ id: 'A', score: 1 }]
    }).fallbackCause,
    'head-candidates-unmatched'
  );
  assert.strictEqual(
    fuseHeadScores({
      headCandidateLogits: [{ id: 'A', logit: 5 }],
      headActionLogits: {},
      heuristicCandidates: [{ id: 'A', score: 1 }],
      heuristicActionScores: uniformActionScores(0.1),
      alpha: 0.7
    }).fallbackCause,
    'missing-head-action-logits'
  );
});

test('fuseHeadScores blends actions in probability space', () => {
  const heu = uniformActionScores(0.1);
  heu.click = 5;
  const head = uniformActionScores(0);
  head.type = 5;
  const res = fuseHeadScores({
    headCandidateLogits: [{ id: 'only', logit: 2 }],
    headActionLogits: head,
    heuristicCandidates: [{ id: 'only', score: 1 }],
    heuristicActionScores: heu,
    alpha: 0.7
  });
  assert.strictEqual(res.fallbackCause, null);
  const pHeu = softmax(ALL_ACTIONS.map((k) => heu[k]));
  const pHead = softmax(ALL_ACTIONS.map((k) => head[k]));
  const ti = ALL_ACTIONS.indexOf('type');
  const ci = ALL_ACTIONS.indexOf('click');
  approx(res.actionLogScores.type, Math.log(0.7 * pHead[ti] + 0.3 * pHeu[ti]));
  assert.ok(res.actionLogScores.type > res.actionLogScores.click);
  // Key order preserved.
  assert.deepStrictEqual(Object.keys(res.actionLogScores), ALL_ACTIONS);
});

test('fuseHeadScores clamps alpha to [0,1] and is deterministic', () => {
  const input = {
    headCandidateLogits: [
      { id: 'A', logit: 3 },
      { id: 'B', logit: 0 }
    ],
    headActionLogits: uniformActionScores(0),
    heuristicCandidates: [
      { id: 'A', score: 1 },
      { id: 'B', score: 1 }
    ],
    heuristicActionScores: uniformActionScores(0.1),
    alpha: 0.7
  };
  assert.deepStrictEqual(fuseHeadScores(input), fuseHeadScores(input));
  const over = fuseHeadScores({ ...input, alpha: 2 });
  const one = fuseHeadScores({ ...input, alpha: 1 });
  assert.deepStrictEqual(over, one);
  const under = fuseHeadScores({ ...input, alpha: -1 });
  const zero = fuseHeadScores({ ...input, alpha: 0 });
  assert.deepStrictEqual(under, zero);
});

// ── Decoupled fusion (bge-small lane, expert step 3) ────────────────

test('fuseHeadScores decouples the blends: candidate fallback does not veto a confident action head', () => {
  // Candidate blend is uniform (top-1 0.2 < 0.25) while the action blend
  // is confident on 'type' (~0.94). The old coupled gate zeroed BOTH;
  // the decoupled gates fall back the candidate blend only.
  const ids = ['a', 'b', 'c', 'd', 'e'];
  const res = fuseHeadScores({
    headCandidateLogits: ids.map((id) => ({ id, logit: 0 })),
    headActionLogits: { ...uniformActionScores(0), type: 5 },
    heuristicCandidates: ids.map((id) => ({ id, score: 1 })),
    heuristicActionScores: { ...uniformActionScores(0.1), type: 5 },
    alpha: 0.7
  });
  assert.ok(res.candidateFallbackCause, 'candidate blend must fall back');
  assert.match(res.candidateFallbackCause, /threshold/);
  assert.match(res.candidateFallbackCause, /top1=0\.200/);
  assert.strictEqual(res.actionFallbackCause, null);
  assert.ok(res.actionLogScores.type > res.actionLogScores.click);
  // Legacy cause still names the candidate fallback (back-compat).
  assert.ok(res.fallbackCause);
  assert.match(res.fallbackCause, /threshold/);
  // The fallen-back candidate scores are heuristic-only (alpha := 0).
  const pHeu = softmax([1.1, 1.1, 1.1, 1.1, 1.1]);
  approx(res.candidateLogScores.get('a')!, Math.log(pHeu[0]));
});

test('fuseHeadScores decouples the blends: action fallback does not veto a confident candidate head', () => {
  // Candidate blend crowns C while the action blend is uniform (top-1
  // 1/9 < 0.25). The candidate blend still applies; only the action
  // scores fall back to heuristics.
  const res = fuseHeadScores({
    headCandidateLogits: [
      { id: 'C', logit: 5 },
      { id: 'B', logit: 0 },
      { id: 'A', logit: 0 }
    ],
    headActionLogits: uniformActionScores(0),
    heuristicCandidates: [
      { id: 'A', score: 1 },
      { id: 'B', score: 1 },
      { id: 'C', score: 1 }
    ],
    heuristicActionScores: uniformActionScores(0.1),
    alpha: 0.7
  });
  assert.strictEqual(res.candidateFallbackCause, null);
  assert.ok(res.actionFallbackCause, 'action blend must fall back on uniform action probs');
  assert.match(res.actionFallbackCause, /threshold/);
  // A pure action-threshold fallback is routine (e.g. no-target rows):
  // it does NOT set the legacy whole-decision cause.
  assert.strictEqual(res.fallbackCause, null);
  assert.ok(res.candidateLogScores.get('C')! > res.candidateLogScores.get('A')!);
  for (const a of ALL_ACTIONS) approx(res.actionLogScores[a], Math.log(1 / 9));
});

test('browserDecision decoupled fusion: a failed candidate blend no longer vetoes the action head', () => {
  // Five identical candidates + uniform head logits -> candidate blend
  // 0.2, below threshold. The head is confident the action is 'back'.
  // Coupled code kept the heuristic action ('click'); decoupled code
  // applies the action blend and answers 'back'.
  const elements = [0, 1, 2, 3, 4].map((i) => ({ id: 'dup-' + i, role: 'button', text: 'Same', tag: 'button' }));
  const state = { goal: 'Click the Same button', url: 'https://example.com', title: 'T', elements };
  const headed = browserDecision({
    state,
    modelOutput: {
      task: 'feature-extraction+head',
      headCandidateLogits: elements.map((e) => ({ id: e.id, logit: 0 })),
      headActionLogits: { ...uniformActionScores(0), back: 5 },
      headAlpha: 0.7
    }
  });
  assert.strictEqual(headed.action.action, 'back');
  assert.ok(headed.telemetry.head!.candidateFallbackCause, 'candidate fallback must be recorded');
  assert.strictEqual(headed.telemetry.head!.actionFallbackCause, undefined);
});

test('browserDecision keeps the model-chosen target on multi-input type actions (findSearchInput no longer clobbers)', () => {
  // Three inputs; findSearchInput() returns the FIRST one ('search-box').
  // The head ranks 'name-input' first. The old code let the first input
  // win on every type action; the model's choice must win.
  const state = {
    goal: 'Type hello into the Full name field',
    url: 'https://example.com/form',
    title: 'Form',
    elements: [
      { id: 'search-box', tag: 'input', type: 'search', role: 'searchbox', placeholder: 'Search', name: 'q' },
      { id: 'name-input', tag: 'input', type: 'text', role: 'textbox', placeholder: 'Full name', name: 'Full name', text: 'Full name' },
      { id: 'email-input', tag: 'input', type: 'email', role: 'textbox', placeholder: 'Email', name: 'Email', text: 'Email' }
    ]
  };
  const headed = browserDecision({
    state,
    modelOutput: {
      task: 'feature-extraction+head',
      headCandidateLogits: [
        { id: 'search-box', logit: 0 },
        { id: 'name-input', logit: 5 },
        { id: 'email-input', logit: 0 }
      ],
      headActionLogits: { ...uniformActionScores(0), type: 5 },
      headAlpha: 0.7
    }
  });
  assert.strictEqual(headed.action.action, 'type');
  assert.strictEqual(headed.action.targetId, 'name-input');
});

test('browserDecision joins feature-extraction candidateScores by id, never positionally (OQ-7)', () => {
  const state = {
    goal: 'Click the Beta button',
    url: 'https://example.com',
    title: 'T',
    elements: [
      { id: 'a-alpha', role: 'button', text: 'Alpha', tag: 'button' },
      { id: 'b-beta', role: 'button', text: 'Beta', tag: 'button' },
      { id: 'c-gamma', role: 'button', text: 'Gamma', tag: 'button' }
    ]
  };
  // Sanity: heuristics alone rank b-beta first (it matches the goal).
  assert.strictEqual(browserDecision({ state }).action.targetId, 'b-beta');
  // Plain number[] scores arrive in DOM order favoring a-alpha. The
  // heuristic-ranked list is [b-beta, a-alpha, c-gamma], so a positional
  // zip would hand the 0.9 to b-beta; the id-join must hand it to a-alpha.
  const byNumber = browserDecision({
    state,
    modelOutput: { task: 'feature-extraction', candidateScores: [0.9, 0.1, 0.1] }
  });
  assert.strictEqual(byNumber.action.targetId, 'a-alpha');
  // {id, score} pairs join by id regardless of pair order.
  const byId = browserDecision({
    state,
    modelOutput: {
      task: 'feature-extraction',
      candidateScores: [
        { id: 'c-gamma', score: 0.1 },
        { id: 'a-alpha', score: 0.9 },
        { id: 'b-beta', score: 0.1 }
      ]
    }
  });
  assert.strictEqual(byId.action.targetId, 'a-alpha');
});

// ── NanoClient runner ordering + honest fallback (expert landmines 2, 4) ──

test('NanoClient runs pipeline inference before the decisionRunner (no runner short-circuit)', async () => {
  let runnerCalls = 0;
  const runner = {
    score: async () => {
      runnerCalls += 1;
      return { action: { action: 'done', explanation: 'runner' }, answers: {} };
    }
  };
  const transport = {
    infer: async () => ({
      success: true,
      task: 'text-classification',
      output: { labels: [{ label: 'click', score: 0.95 }] }
    })
  };
  const client = new NanoClient({ transport: transport as any, decisionRunner: runner });
  const res = await client.planDecisionAsync(
    'Click the Search button',
    { url: 'https://example.com', title: 'Example Page' },
    clickSearchState.elements as any
  );
  assert.strictEqual(runnerCalls, 0, 'decisionRunner must not run before pipeline inference');
  assert.strictEqual(res.action.action, 'click');
  assert.strictEqual(res.telemetry.fallback, undefined);
});

test('NanoClient falls back to the decisionRunner only when pipeline inference fails, and says so', async () => {
  let runnerCalls = 0;
  const runner = {
    score: async () => {
      runnerCalls += 1;
      return { action: { action: 'done', explanation: 'runner fallback' }, answers: {} };
    }
  };
  const transport = {
    infer: async () => {
      throw new Error('transport down');
    }
  };
  const client = new NanoClient({ transport: transport as any, decisionRunner: runner });
  const res = await client.planDecisionAsync(
    'Click the Search button',
    { url: 'https://example.com', title: 'Example Page' },
    clickSearchState.elements as any
  );
  assert.strictEqual(runnerCalls, 1);
  assert.strictEqual(res.action.action, 'done');
  assert.strictEqual(res.telemetry.fallback, 'heuristic-only');
  assert.strictEqual(res.telemetry.llmFallbackAvailable, false);
});

test('NanoClient heuristic fallback is labelled honestly (no big-LLM fallback exists)', async () => {
  const client = new NanoClient();
  const res = await client.planDecisionAsync(
    'Click the Search button',
    { url: 'https://example.com', title: 'Example Page' },
    clickSearchState.elements as any
  );
  assert.strictEqual(res.action.action, 'click');
  assert.strictEqual(res.telemetry.fallback, 'heuristic-only');
  assert.strictEqual(res.telemetry.llmFallbackAvailable, false);
});

// ── browserDecision integration (no ONNX) ────────────────────────────

const clickSearchState = {
  goal: 'Click the Search button',
  url: 'https://example.com',
  title: 'Example Page',
  elements: [
    { id: 'btn-search', role: 'button', text: 'Search', tag: 'button' },
    { id: 'btn-cancel', role: 'button', text: 'Cancel', tag: 'button' },
    { id: 'link-home', role: 'link', text: 'Home', tag: 'a' }
  ]
};

test('browserDecision with head fields steers the target and reports head telemetry', () => {
  const plain = browserDecision({ state: clickSearchState });
  assert.strictEqual(plain.action.targetId, 'btn-search');
  assert.strictEqual(plain.telemetry.head, undefined);

  const headed = browserDecision({
    state: clickSearchState,
    modelOutput: {
      task: 'feature-extraction+head',
      headCandidateLogits: [
        { id: 'btn-search', logit: 0 },
        { id: 'btn-cancel', logit: 5 },
        { id: 'link-home', logit: 0 }
      ],
      headActionLogits: { ...uniformActionScores(0), click: 3 },
      headAlpha: 0.6
    }
  });
  assert.strictEqual(headed.action.targetId, 'btn-cancel');
  assert.strictEqual(headed.telemetry.head!.used, true);
  assert.strictEqual(headed.telemetry.head!.alpha, 0.6);
  assert.strictEqual(headed.telemetry.head!.fallbackCause, undefined);
});

test('browserDecision decoupled fallback: failed candidate blend leaves the target untouched but the action blend still applies', () => {
  // Five identical candidates + uniform head logits -> candidate blend
  // 0.2, below the 0.25 threshold, so the TARGET must stay exactly the
  // heuristic one. The action blend is confident enough (blended click
  // 0.362, margin 0.26) to pass its OWN gate, so the action
  // probabilities DO change: the uniform head dilutes the confident
  // heuristic. That split is the decoupled fusion (bge-small lane) —
  // the old coupled test asserted both sides identical, which the
  // decoupled gate deliberately no longer does.
  const elements = [0, 1, 2, 3, 4].map((i) => ({ id: 'dup-' + i, role: 'button', text: 'Same', tag: 'button' }));
  const state = { goal: 'Click the Same button', url: 'https://example.com', title: 'T', elements };
  const plain = browserDecision({ state });
  const headed = browserDecision({
    state,
    modelOutput: {
      task: 'feature-extraction+head',
      headCandidateLogits: elements.map((e) => ({ id: e.id, logit: 0 })),
      headActionLogits: uniformActionScores(0),
      headAlpha: 0.7
    }
  });
  assert.strictEqual(headed.telemetry.head!.used, true);
  assert.strictEqual(headed.telemetry.head!.alpha, 0.7);
  assert.ok(headed.telemetry.head!.candidateFallbackCause, 'candidate fallback cause must be recorded');
  assert.strictEqual(headed.telemetry.head!.actionFallbackCause, undefined);
  // Candidate side: identical to the head-off call.
  assert.deepStrictEqual(headed.answers.targetElement, plain.answers.targetElement);
  assert.deepStrictEqual(headed.action, plain.action);
  // Action side: the blend applied (uniform head dilutes click 0.949 -> 0.362).
  const actionAnswer = headed.answers.actionType;
  assert.strictEqual(actionAnswer.type, 'choice');
  assert.strictEqual(actionAnswer.choice, 'click');
  assert.ok(
    Math.abs(actionAnswer.probabilities.click - 0.362) < 0.002,
    `blended click prob should be ~0.362, got ${actionAnswer.probabilities.click}`
  );
  const plainActionAnswer = plain.answers.actionType;
  assert.strictEqual(plainActionAnswer.type, 'choice');
  assert.ok(actionAnswer.probabilities.click < plainActionAnswer.probabilities.click);
});

test('head-off bit-identity: outputs match the pristine-tree fixtures', () => {
  const fixturePath = path.join(repoRoot, 'tests', 'fixtures', 'head-off-bit-identity.json');
  const fixtures = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));
  assert.ok(Array.isArray(fixtures.browserCases) && fixtures.browserCases.length >= 10);
  for (const c of fixtures.browserCases) {
    assert.deepStrictEqual(browserDecision(c.params), c.expected, `browser case ${c.name} drifted`);
  }
  assert.ok(Array.isArray(fixtures.planCases) && fixtures.planCases.length >= 2);
  const client = new NanoClient();
  for (const c of fixtures.planCases) {
    assert.deepStrictEqual(client.planDecision(c.args[0], c.args[1], c.args[2]), c.expected, `plan case ${c.name} drifted`);
  }
});

// ── Embedding cache ──────────────────────────────────────────────────

test('embeddingCacheNamespace contains embedder id and revision', () => {
  const ns = embeddingCacheNamespace('Xenova/bge-small-en-v1.5', 'ea104da');
  assert.ok(ns.includes('Xenova/bge-small-en-v1.5'));
  assert.ok(ns.includes('ea104da'));
});

test('candidateCacheKey is deterministic and separates tag/role/text', () => {
  const k1 = candidateCacheKey('Search', 'button', 'button');
  assert.strictEqual(k1, candidateCacheKey('Search', 'button', 'button'));
  assert.notStrictEqual(k1, candidateCacheKey('Search', 'a', 'button'));
  assert.notStrictEqual(k1, candidateCacheKey('Search', 'button', 'link'));
  assert.notStrictEqual(k1, candidateCacheKey('Cancel', 'button', 'button'));
  assert.strictEqual(hashCacheKey('abc'), hashCacheKey('abc'));
  assert.notStrictEqual(hashCacheKey('abc'), hashCacheKey('abd'));
});

test('EmbeddingCache round-trips vectors and evicts LRU past the cap', () => {
  const cache = new EmbeddingCache('test@rev', { candidateCap: 2, goalCap: 1 });
  const v1 = new Float32Array([1, 2, 3]);
  cache.setCandidate('k1', v1);
  assert.deepStrictEqual(cache.getCandidate('k1'), v1);
  assert.strictEqual(cache.candidateCount, 1);
  // Stored copy: mutating the source must not corrupt the cache.
  v1[0] = 99;
  assert.strictEqual(cache.getCandidate('k1')![0], 1);

  cache.setCandidate('k2', [4, 5, 6]);
  cache.getCandidate('k1'); // refresh: k1 newest, k2 oldest
  cache.setCandidate('k3', [7, 8, 9]);
  assert.strictEqual(cache.getCandidate('k2'), undefined);
  assert.notStrictEqual(cache.getCandidate('k1'), undefined);
  assert.notStrictEqual(cache.getCandidate('k3'), undefined);

  cache.setGoal('g1', [1]);
  cache.setGoal('g2', [2]);
  assert.strictEqual(cache.getGoal('g1'), undefined);
  assert.strictEqual(cache.goalCount, 1);
  cache.clear();
  assert.strictEqual(cache.candidateCount, 0);
  assert.strictEqual(cache.goalCount, 0);
});

// ── Registry ─────────────────────────────────────────────────────────

test('model registry resolves the bge embedder and minilm fallback', () => {
  const bge = lookupDecisionModel('bge-small-en-v1.5');
  assert.strictEqual(bge!.id, 'Xenova/bge-small-en-v1.5');
  assert.strictEqual(bge!.family, 'bge');
  assert.strictEqual(lookupDecisionModel('Xenova/bge-small-en-v1.5')!.id, 'Xenova/bge-small-en-v1.5');
  assert.strictEqual(describeModel({ id: 'bge-small-en-v1.5' }).family, 'bge');
  const mini = lookupDecisionModel('minilm-l6-v2');
  assert.ok(mini);
  assert.strictEqual(mini!.id, 'Xenova/all-MiniLM-L6-v2');
});

// ── Head session ─────────────────────────────────────────────────────

test('loadHeadSession memoises failure: same rejected promise on repeat calls', async () => {
  _resetHeadSessionsForTest();
  const bad = '/nonexistent-dir-xyz/head.onnx';
  const p1 = loadHeadSession(bad);
  const p2 = loadHeadSession(bad);
  const p3 = loadHeadSession(bad, { device: 'cpu' });
  assert.strictEqual(p1, p2);
  assert.strictEqual(p1, p3);
  await assert.rejects(p1);
  await assert.rejects(p2);
  _resetHeadSessionsForTest();
});

(hasHeadV2 ? test : test.skip)(
  'real head session runs runHead with contract shapes',
  async () => {
    _resetHeadSessionsForTest();
    const s1 = loadHeadSession(headV2OnnxPath);
    const s2 = loadHeadSession(headV2OnnxPath);
    assert.strictEqual(s1, s2);
    const session = await s1;
    assert.strictEqual(session.modelPath, headV2OnnxPath);
    const goalEmb = new Float32Array(384).fill(0.05);
    const candEmbs = [0, 1, 2].map(() => new Float32Array(384).fill(0.05));
    const feats = [0, 1, 2].map(() => new Array(16).fill(0.1));
    const out = await runHead(session, { goalEmb, candEmbs, feats });
    assert.strictEqual(out.candLogits.length, 3);
    assert.strictEqual(out.actionLogits.length, 9);
    for (const v of [...out.candLogits, ...out.actionLogits]) assert.ok(Number.isFinite(v));
    // Validation rejects bad shapes.
    await assert.rejects(runHead(session, { goalEmb: new Float32Array(10), candEmbs, feats }));
    await assert.rejects(runHead(session, { goalEmb, candEmbs: [], feats: [] }));
    await assert.rejects(
      runHead(session, { goalEmb, candEmbs: Array.from({ length: 21 }, () => new Float32Array(384)), feats: [] })
    );
    _resetHeadSessionsForTest();
  }
);

// ── NanoClient head path ─────────────────────────────────────────────

test('NanoClient head error falls back to heuristics with used=false telemetry', async () => {
  _resetHeadSessionsForTest();
  const client = new NanoClient({ head: { enabled: true, modelPath: '/nonexistent-dir-xyz/head2.onnx' } });
  const res = await client.planDecisionAsync(
    'Click the Search button',
    { url: 'https://example.com', title: 'Example Page' },
    clickSearchState.elements as any
  );
  assert.strictEqual(res.action.action, 'click');
  assert.strictEqual(res.action.targetId, 'btn-search');
  assert.strictEqual(res.telemetry.head!.used, false);
  assert.strictEqual(res.telemetry.head!.alpha, 0.7);
  assert.ok(Number.isFinite(res.telemetry.head!.latencyMs));
  assert.ok(res.telemetry.head!.fallbackCause, 'fallback cause must name the head error');
  _resetHeadSessionsForTest();
});

test('NanoClient reports the default alpha when configured alpha is NaN', async () => {
  _resetHeadSessionsForTest();
  const client = new NanoClient({
    head: { enabled: true, modelPath: '/nonexistent-dir-xyz/head3.onnx', alpha: NaN }
  });
  const res = await client.planDecisionAsync(
    'Click the Search button',
    { url: 'https://example.com', title: 'Example Page' },
    clickSearchState.elements as any
  );
  assert.strictEqual(res.telemetry.head!.used, false);
  assert.strictEqual(res.telemetry.head!.alpha, 0.7);
  _resetHeadSessionsForTest();
});

(hasHeadV2 && hasEmbedder ? test : test.skip)(
  'NanoClient head path runs end to end with real weights',
  { timeout: 300000 },
  async () => {
    _resetHeadSessionsForTest();
    resetModelLoader();
    const client = new NanoClient({
      model: 'Xenova/bge-small-en-v1.5',
      revision: 'ea104dacec62c0de699686887e3f920caeb4f3e3',
      task: 'feature-extraction',
      dtype: 'q8',
      device: 'cpu',
      localBundle: 'models',
      head: { enabled: true, modelPath: headV2OnnxPath, alpha: 0.7 }
    });
    const res = await client.planDecisionAsync(
      'Click the Search button',
      { url: 'https://example.com', title: 'Example Page' },
      clickSearchState.elements as any
    );
    assert.ok(res.action.action, 'must return a valid action');
    assert.strictEqual(res.telemetry.family, 'bge-head');
    assert.strictEqual(res.telemetry.head!.used, true);
    assert.strictEqual(res.telemetry.head!.alpha, 0.7);
    assert.ok(Number.isFinite(res.telemetry.head!.latencyMs));
    assert.ok(client.embeddingCache.candidateCount > 0);
    assert.ok(client.embeddingCache.goalCount > 0);
    // Second identical call: cache-hit path still runs the head.
    const res2 = await client.planDecisionAsync(
      'Click the Search button',
      { url: 'https://example.com', title: 'Example Page' },
      clickSearchState.elements as any
    );
    assert.strictEqual(res2.telemetry.head!.used, true);
    assert.deepStrictEqual(res2.action, res.action);
    _resetHeadSessionsForTest();
  }
);

// ── Shipped head_v2: default path, SHA assert, head ON by default ────────
// (Ship integration, Gate v3 SHIP, 30 Nov 2026. The Phase 1 head at
// models/kevin-head-v1/head_fp32.onnx is a different set of weights in a
// same-size file; the shipped code must never reference it as a default.)

test('shipped head_v2 constants point at the v2 path, never the Phase 1 path', () => {
  assert.strictEqual(HEAD_V2_FP32_PATH, 'models/kevin-head-v2/head_v2_fp32.onnx');
  assert.ok(!HEAD_V2_FP32_PATH.includes('kevin-head-v1'), 'default path must not be the Phase 1 head');
  // Gate report G4 table values.
  assert.strictEqual(HEAD_V2_FP32_SHA256, '28aa1e9261439d7db272a47c181f4df415d1ffcfbb00f7c74a0687ae989ed914');
  assert.strictEqual(HEAD_V2_Q8_SHA256, '657dfa4809ac7977eed38d3a1cb97b722216319713f7554cc1bed8b6f15e20d7');
  // Known shipped paths resolve to their pinned SHA; anything else is the
  // caller's responsibility and is not asserted.
  assert.strictEqual(expectedHeadSha256(HEAD_V2_FP32_PATH), HEAD_V2_FP32_SHA256);
  assert.strictEqual(
    expectedHeadSha256('/mnt/sdc3/muse/kevin/models/kevin-head-v2/head_v2_fp32.onnx'),
    HEAD_V2_FP32_SHA256
  );
  assert.strictEqual(
    expectedHeadSha256('models/kevin-head-v2/head_v2_q8.onnx'),
    HEAD_V2_Q8_SHA256
  );
  assert.strictEqual(expectedHeadSha256('models/kevin-head-v1/head_fp32.onnx'), null);
  assert.strictEqual(expectedHeadSha256('/nonexistent-dir-xyz/head2.onnx'), null);
  // P2-2: path normalisation + '/' boundary. Unnormalised spellings of
  // the shipped path still resolve; prefix-attached names do not match.
  assert.strictEqual(expectedHeadSha256('models//kevin-head-v2/head_v2_fp32.onnx'), HEAD_V2_FP32_SHA256);
  assert.strictEqual(expectedHeadSha256('models/kevin-head-v2/./head_v2_fp32.onnx'), HEAD_V2_FP32_SHA256);
  assert.strictEqual(expectedHeadSha256('./models/kevin-head-v2/head_v2_fp32.onnx'), HEAD_V2_FP32_SHA256);
  assert.strictEqual(expectedHeadSha256('models\\kevin-head-v2\\head_v2_fp32.onnx'), HEAD_V2_FP32_SHA256);
  assert.strictEqual(expectedHeadSha256('xmodels/kevin-head-v2/head_v2_fp32.onnx'), null);
  assert.strictEqual(expectedHeadSha256('foo_models/kevin-head-v2/head_v2_fp32.onnx'), null);
});

(hasHeadV2 ? test : test.skip)(
  'loadHeadSession rejects a tampered head_v2 file (SHA assert fires)',
  async () => {
    // A copy of the shipped file with one flipped byte, under a path that
    // ends in the shipped default path, must fail with the SHA mismatch —
    // never load wrong weights silently.
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'kevin-head-v2-tamper-'));
    try {
      const tamperedDir = path.join(tmp, 'models', 'kevin-head-v2');
      fs.mkdirSync(tamperedDir, { recursive: true });
      const tamperedPath = path.join(tamperedDir, 'head_v2_fp32.onnx');
      const bytes = fs.readFileSync(headV2OnnxPath);
      bytes[bytes.length - 1] ^= 0xff;
      fs.writeFileSync(tamperedPath, bytes);
      _resetHeadSessionsForTest();
      await assert.rejects(loadHeadSession(tamperedPath), /SHA mismatch/);
    } finally {
      _resetHeadSessionsForTest();
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  }
);

(hasHeadV2 ? test : test.skip)(
  'shipped head_v2 session runs runHead with contract shapes',
  async () => {
    _resetHeadSessionsForTest();
    const session = await loadHeadSession(headV2OnnxPath);
    assert.strictEqual(session.modelPath, headV2OnnxPath);
    const goalEmb = new Float32Array(384).fill(0.05);
    const candEmbs = [0, 1, 2].map(() => new Float32Array(384).fill(0.05));
    const feats = [0, 1, 2].map(() => new Array(16).fill(0.1));
    const out = await runHead(session, { goalEmb, candEmbs, feats });
    assert.strictEqual(out.candLogits.length, 3);
    assert.strictEqual(out.actionLogits.length, 9);
    for (const v of [...out.candLogits, ...out.actionLogits]) assert.ok(Number.isFinite(v));
    _resetHeadSessionsForTest();
  }
);

(hasHeadV2 && hasEmbedder ? test : test.skip)(
  'NanoClient head is ON by default on the bge-small path (no head options)',
  { timeout: 300000 },
  async () => {
    // The ship behaviour, on a truly BARE client: no explicit revision,
    // dtype, task, or localBundle — the registry pins (revision ea104…,
    // dtype q8) and the head default-ON must come from the code, not
    // from the caller's options. KEVIN_* env must not leak in either
    // (KEVIN_HEAD=0 would switch the head off; KEVIN_DTYPE=fp32 would
    // defeat the q8 pin and fetch remote weights).
    const savedEnv: Record<string, string | undefined> = {};
    for (const k of ['KEVIN_HEAD', 'KEVIN_MODEL', 'KEVIN_REVISION', 'KEVIN_DTYPE', 'KEVIN_TASK', 'KEVIN_DEVICE', 'KEVIN_LOCAL_MODEL_PATH']) {
      savedEnv[k] = process.env[k];
      delete process.env[k];
    }
    try {
      _resetHeadSessionsForTest();
      resetModelLoader();
      const client = new NanoClient({ model: 'Xenova/bge-small-en-v1.5', device: 'cpu' });
      assert.strictEqual(client.modelConfig.revision, 'ea104dacec62c0de699686887e3f920caeb4f3e3');
      assert.strictEqual(client.modelConfig.dtype, 'q8');
      const res = await client.planDecisionAsync(
        'Click the Search button',
        { url: 'https://example.com', title: 'Example Page' },
        clickSearchState.elements as any
      );
      assert.ok(res.action.action, 'must return a valid action');
      assert.strictEqual(res.telemetry.family, 'bge-head');
      assert.strictEqual(res.telemetry.head!.used, true);
      assert.strictEqual(res.telemetry.head!.alpha, 0.7);
      assert.ok(Number.isFinite(res.telemetry.head!.latencyMs));
    } finally {
      for (const [k, v] of Object.entries(savedEnv)) {
        if (v === undefined) delete process.env[k];
        else process.env[k] = v;
      }
      _resetHeadSessionsForTest();
    }
  }
);

(hasHeadV2 && hasEmbedder ? test : test.skip)(
  'NanoClient head-off (enabled:false) suppresses the head on the bge-small path (no transport)',
  { timeout: 300000 },
  async () => {
    // P1-3: head:{enabled:false} must suppress runHeadInference ON ITS
    // OWN — the old test passed a failing transport alongside, and the
    // transport carve-out already disabled the head, so deleting the
    // `enabled:false` check would not have failed any test. Here there
    // is no transport and the encoder is real: with the check deleted,
    // the head runs and telemetry.head.used becomes true.
    const prevHead = process.env.KEVIN_HEAD;
    delete process.env.KEVIN_HEAD;
    try {
      _resetHeadSessionsForTest();
      resetModelLoader();
      const client = new NanoClient({
        model: 'Xenova/bge-small-en-v1.5',
        device: 'cpu',
        head: { enabled: false }
      });
      const res = await client.planDecisionAsync(
        'Click the Search button',
        { url: 'https://example.com', title: 'Example Page' },
        clickSearchState.elements as any
      );
      assert.ok(res.action.action, 'must return a valid action');
      assert.strictEqual(res.telemetry.head, undefined);
      assert.strictEqual(res.telemetry.family, 'bge');
    } finally {
      if (prevHead === undefined) delete process.env.KEVIN_HEAD;
      else process.env.KEVIN_HEAD = prevHead;
      _resetHeadSessionsForTest();
    }
  }
);

test('NanoClient head-off (enabled:false) with no encoder is the heuristic decision', async () => {
  // Same suppression proof as above, but with the encoder stubbed out:
  // the decision must be exactly the pure heuristic one, with no head
  // telemetry at all (distinct from a failed head attempt, which stamps
  // head.used=false).
  const prevHead = process.env.KEVIN_HEAD;
  delete process.env.KEVIN_HEAD;
  try {
    _resetHeadSessionsForTest();
    const client = new NanoClient({
      model: 'Xenova/bge-small-en-v1.5',
      device: 'cpu',
      head: { enabled: false }
    });
    (client as any).getSession = async () => {
      throw new Error('stubbed: no encoder');
    };
    const res = await client.planDecisionAsync(
      'Click the Search button',
      { url: 'https://example.com', title: 'Example Page' },
      clickSearchState.elements as any
    );
    assert.strictEqual(res.telemetry.head, undefined);
    assert.strictEqual(res.telemetry.fallback, 'heuristic-only');
    assert.strictEqual(res.telemetry.llmFallbackAvailable, false);
    const heuristic = browserDecision({ state: clickSearchState });
    assert.deepStrictEqual(res.action, heuristic.action);
  } finally {
    if (prevHead === undefined) delete process.env.KEVIN_HEAD;
    else process.env.KEVIN_HEAD = prevHead;
    _resetHeadSessionsForTest();
  }
});

// Tampered copy of the shipped head_v2 fp32 file, under a path that ends
// in the shipped default path (so expectedHeadSha256 pins it) but with
// one flipped byte (so the SHA assert rejects it).
function makeTamperedHeadV2(): { tmp: string; tamperedPath: string } {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'kevin-head-v2-tamper-'));
  const tamperedDir = path.join(tmp, 'models', 'kevin-head-v2');
  fs.mkdirSync(tamperedDir, { recursive: true });
  const tamperedPath = path.join(tamperedDir, 'head_v2_fp32.onnx');
  const bytes = fs.readFileSync(headV2OnnxPath);
  bytes[bytes.length - 1] ^= 0xff;
  fs.writeFileSync(tamperedPath, bytes);
  return { tmp, tamperedPath };
}

(hasHeadV2 ? test : test.skip)(
  'NanoClient planDecisionAsync with a tampered head falls back to heuristics (pipeline also fails)',
  async () => {
    // P1-3: the SHA-mismatch path through the real decision entry point.
    // Head fails (SHA mismatch) AND the pipeline fails (no WebGPU on
    // Node for the default model), so the decision is pure heuristics.
    const prevHead = process.env.KEVIN_HEAD;
    delete process.env.KEVIN_HEAD;
    const { tmp, tamperedPath } = makeTamperedHeadV2();
    try {
      _resetHeadSessionsForTest();
      const client = new NanoClient({ head: { enabled: true, modelPath: tamperedPath } });
      const res = await client.planDecisionAsync(
        'Click the Search button',
        { url: 'https://example.com', title: 'Example Page' },
        clickSearchState.elements as any
      );
      assert.strictEqual(res.telemetry.head!.used, false);
      assert.match(res.telemetry.head!.fallbackCause || '', /SHA mismatch/);
      assert.strictEqual(res.telemetry.fallback, 'heuristic-only');
      assert.strictEqual(res.telemetry.llmFallbackAvailable, false);
      assert.strictEqual(res.action.action, 'click');
      assert.strictEqual(res.action.targetId, 'btn-search');
    } finally {
      if (prevHead === undefined) delete process.env.KEVIN_HEAD;
      else process.env.KEVIN_HEAD = prevHead;
      _resetHeadSessionsForTest();
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  }
);

(hasHeadV2 && hasEmbedder ? test : test.skip)(
  'NanoClient planDecisionAsync with a tampered head falls back to the pipeline (encoder healthy)',
  { timeout: 300000 },
  async () => {
    // Same SHA mismatch, healthy encoder: the pipeline answers with
    // cosine-only (family 'bge') — pure heuristics run only when the
    // pipeline fails too (P2-3 chain: head → pipeline → runner →
    // heuristic, not head → heuristic).
    const prevHead = process.env.KEVIN_HEAD;
    delete process.env.KEVIN_HEAD;
    const { tmp, tamperedPath } = makeTamperedHeadV2();
    try {
      _resetHeadSessionsForTest();
      resetModelLoader();
      const client = new NanoClient({
        model: 'Xenova/bge-small-en-v1.5',
        device: 'cpu',
        head: { enabled: true, modelPath: tamperedPath }
      });
      const res = await client.planDecisionAsync(
        'Click the Search button',
        { url: 'https://example.com', title: 'Example Page' },
        clickSearchState.elements as any
      );
      assert.strictEqual(res.telemetry.head!.used, false);
      assert.match(res.telemetry.head!.fallbackCause || '', /SHA mismatch/);
      assert.strictEqual(res.telemetry.family, 'bge');
      assert.strictEqual(res.telemetry.fallback, undefined);
      assert.strictEqual(res.telemetry.llmFallbackAvailable, undefined);
    } finally {
      if (prevHead === undefined) delete process.env.KEVIN_HEAD;
      else process.env.KEVIN_HEAD = prevHead;
      _resetHeadSessionsForTest();
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  }
);

test('NanoClient head is OFF by default on non-bge models (MiniLM) and bare clients', async () => {
  // P1-2: default-ON is scoped to Xenova/bge-small-en-v1.5. MiniLM also
  // emits 384-dim vectors (it would pass the head shape check and feed
  // foreign embeddings into head_v2), and bare new NanoClient() is
  // receptron/laya-onnx — both must stay head-off unless explicitly
  // opted in. The encoder is stubbed out: with the old unscoped
  // default-ON, the head would be attempted and stamp head.used=false.
  const prevHead = process.env.KEVIN_HEAD;
  delete process.env.KEVIN_HEAD;
  try {
    _resetHeadSessionsForTest();
    const minilm = new NanoClient({ model: 'Xenova/all-MiniLM-L6-v2', device: 'cpu' });
    (minilm as any).getSession = async () => {
      throw new Error('stubbed: no encoder');
    };
    const resMini = await minilm.planDecisionAsync(
      'Click the Search button',
      { url: 'https://example.com', title: 'Example Page' },
      clickSearchState.elements as any
    );
    assert.strictEqual(resMini.telemetry.head, undefined);
    assert.strictEqual(resMini.telemetry.fallback, 'heuristic-only');
    const bare = new NanoClient();
    (bare as any).getSession = async () => {
      throw new Error('stubbed: no encoder');
    };
    const resBare = await bare.planDecisionAsync(
      'Click the Search button',
      { url: 'https://example.com', title: 'Example Page' },
      clickSearchState.elements as any
    );
    assert.strictEqual(resBare.telemetry.head, undefined);
    assert.strictEqual(resBare.telemetry.fallback, 'heuristic-only');
  } finally {
    if (prevHead === undefined) delete process.env.KEVIN_HEAD;
    else process.env.KEVIN_HEAD = prevHead;
    _resetHeadSessionsForTest();
  }
});

test('KEVIN_HEAD=1 overrides head:{enabled:false} (head is attempted)', async () => {
  // Env wins over options: with KEVIN_HEAD=1 the head is attempted even
  // though head.enabled is false — so telemetry.head is stamped
  // used:false (the stubbed encoder fails the attempt), not undefined.
  const prev = process.env.KEVIN_HEAD;
  process.env.KEVIN_HEAD = '1';
  try {
    _resetHeadSessionsForTest();
    const client = new NanoClient({
      model: 'Xenova/bge-small-en-v1.5',
      device: 'cpu',
      head: { enabled: false }
    });
    (client as any).getSession = async () => {
      throw new Error('stubbed: no encoder');
    };
    const res = await client.planDecisionAsync(
      'Click the Search button',
      { url: 'https://example.com', title: 'Example Page' },
      clickSearchState.elements as any
    );
    assert.strictEqual(res.telemetry.head!.used, false);
    assert.ok(res.telemetry.head!.fallbackCause, 'head attempt must be recorded');
  } finally {
    if (prev === undefined) delete process.env.KEVIN_HEAD;
    else process.env.KEVIN_HEAD = prev;
    _resetHeadSessionsForTest();
  }
});

test('KEVIN_HEAD=false overrides head:{enabled:true} (head never attempted)', async () => {
  // Env wins the other way too: KEVIN_HEAD=false disables the head even
  // when explicitly enabled — telemetry.head stays undefined, NOT
  // used:false (no attempt at all, not even against the bad model path).
  const prev = process.env.KEVIN_HEAD;
  process.env.KEVIN_HEAD = 'false';
  try {
    _resetHeadSessionsForTest();
    const client = new NanoClient({
      head: { enabled: true, modelPath: '/nonexistent-dir-xyz/head-kevinfalse.onnx' }
    });
    const res = await client.planDecisionAsync(
      'Click the Search button',
      { url: 'https://example.com', title: 'Example Page' },
      clickSearchState.elements as any
    );
    assert.strictEqual(res.telemetry.head, undefined);
    assert.strictEqual(res.action.action, 'click');
    assert.strictEqual(res.action.targetId, 'btn-search');
  } finally {
    if (prev === undefined) delete process.env.KEVIN_HEAD;
    else process.env.KEVIN_HEAD = prev;
    _resetHeadSessionsForTest();
  }
});

test('KEVIN_HEAD=0 disables the head even when explicitly enabled (never attempted)', async () => {
  const prev = process.env.KEVIN_HEAD;
  process.env.KEVIN_HEAD = '0';
  try {
    _resetHeadSessionsForTest();
    const client = new NanoClient({
      head: { enabled: true, modelPath: '/nonexistent-dir-xyz/head-kevin0.onnx' }
    });
    const res = await client.planDecisionAsync(
      'Click the Search button',
      { url: 'https://example.com', title: 'Example Page' },
      clickSearchState.elements as any
    );
    // No head attempt at all: telemetry.head is undefined, NOT used:false.
    assert.strictEqual(res.telemetry.head, undefined);
    assert.strictEqual(res.action.action, 'click');
    assert.strictEqual(res.action.targetId, 'btn-search');
  } finally {
    if (prev === undefined) delete process.env.KEVIN_HEAD;
    else process.env.KEVIN_HEAD = prev;
    _resetHeadSessionsForTest();
  }
});
