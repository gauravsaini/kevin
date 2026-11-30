/**
 * Decision head — pure API (Kevin Phase 1, L3).
 *
 * This module is the single source for candidate text and the 16-dim
 * candidate feature vector (DESIGN-HEAD.md section 2.3). It is pure:
 * no DOM access, no network, no model loading, no ONNX runtime import
 * (the runtime loads lazily inside loadHeadSession, L5). L5 extends
 * this file with session/fusion code; L3 owns only the pure API below.
 *
 * candidateText moved here byte-identically from nano-client.ts (parent
 * decision D8) so training (scripts/prepare_head_data.mjs) and serving
 * share one canonical implementation.
 *
 * L5 extends this file with the head session (lazy ONNX runtime load),
 * the runHead forward, and the fuseHeadScores probability-space blend
 * (DESIGN-HEAD.md sections 2.6/2.7). The lexical helpers are imported
 * from decision-engine.ts (D-L3-2 unification); the L3 private copies
 * were removed once the exports landed.
 */

import type { DOMElementCandidate } from '../types.js';
import { tokenize, getTermFreq, computeSimilarity } from '../perception/decision-engine.js';

export function candidateText(c: DOMElementCandidate): string {
  return [c.text, c.ariaLabel, c.name, c.placeholder, c.title].filter(Boolean).join(' ').slice(0, 200);
}

/**
 * Text actually sent to the embedder for a candidate (DESIGN section 2.3,
 * empty-text rule, exact-empty gating): if candidateText(el) is exactly
 * empty, the embedded text is `${tag} ${role} ${type}` trimmed, or
 * 'element' when that is empty too. Whitespace-only candidateText does
 * NOT trigger the fallback. Identical rule to scripts/prepare_head_data.mjs
 * (kept in lockstep; that script is outside L5 scope so it keeps its copy).
 */
export function embeddedText(c: DOMElementCandidate): string {
  const text = candidateText(c);
  if (text !== '') return text;
  return `${c.tag || ''} ${c.role || ''} ${c.type || ''}`.trim() || 'element';
}

// Lexical helpers (tokenize, getTermFreq, computeSimilarity) are imported
// from decision-engine.ts (D-L3-2 unification). The L3 private copies were
// byte-identical to the decision-engine originals; the P1 parity oracle
// pins buildCandidateFeatures behavior across the unification.

function clip(x: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, x));
}

/**
 * 16-dim candidate feature vector, DESIGN section 2.3 (EXACT spec).
 * `goal` is the raw user command; `index` is the 0-based DOM-order index
 * and `count` the candidate count of the snapshot. All features in [0,1].
 * The Python port (scripts/head_features.py) must match this function
 * within 1e-6 on the P1 fixtures; keep the two implementations in lockstep.
 */
export function buildCandidateFeatures(
  c: DOMElementCandidate,
  goal: string,
  index: number,
  count: number
): number[] {
  const questionTokens = tokenize(goal);
  const questionTf = getTermFreq(questionTokens);
  const qLower = (goal || '').toLowerCase();

  // f0 lex_cosine: identical to rankCandidates `sim`. NOTE the template
  // interpolates c.text / c.role UNGUARDED: a missing field formats as the
  // literal string 'undefined' (JS template semantics). The Python port
  // replicates this; the P1 fixtures include a candidate without text/role.
  const elTokens = tokenize(`${c.text} ${c.role} ${c.placeholder || ''} ${c.name || ''} ${c.type || ''}`);
  const elTf = getTermFreq(elTokens);
  const lexCosine = computeSimilarity(questionTf, elTf);

  // f1 exact_substring: same condition as the rankCandidates +2.5 boost.
  const elTextLower = String(c.text || '').toLowerCase();
  const exactSubstring = elTextLower !== '' && qLower.includes(elTextLower) ? 1 : 0;

  // f2 token_hit_frac: per question-token occurrence (duplicates count),
  // matching the rankCandidates +1.0 loop.
  let hits = 0;
  let denom = 0;
  for (const token of questionTokens) {
    if (token.length > 2) {
      denom += 1;
      if (elTextLower.includes(token)) hits += 1;
    }
  }
  const tokenHitFrac = hits / Math.max(1, denom);

  const tag = c.tag;
  const role = c.role;
  const type = c.type;
  // f3..f8 overlap deliberately (e.g. combobox in f3 and f7); do not "fix".
  const isInput =
    tag === 'input' || tag === 'textarea' || role === 'textbox' || role === 'searchbox' || role === 'combobox' ? 1 : 0;
  const isButton = tag === 'button' || role === 'button' || type === 'button' || type === 'submit' ? 1 : 0;
  const isLink = tag === 'a' || role === 'link' || Boolean(c.href) ? 1 : 0;
  const isCheckable = role === 'checkbox' || role === 'radio' || type === 'checkbox' || type === 'radio' ? 1 : 0;
  const isSelect = tag === 'select' || role === 'combobox' || role === 'listbox' || role === 'option' ? 1 : 0;
  // f8: DESIGN table reading — /search/i tested against placeholder OR name
  // separately. (rankCandidates tests `placeholder || name` as one string;
  // the table formula governs here; see L3 report decision D-L3-1.)
  const isSearchField =
    type === 'search' || role === 'searchbox' || /search/i.test(c.placeholder || '') || /search/i.test(c.name || '')
      ? 1
      : 0;
  const disabled = c.disabled ? 1 : 0;

  // f10: same 900px proxy as rankCandidates.
  const inViewportY = c.rect && c.rect.y >= 0 && c.rect.y <= 900 ? 1 : 0;
  const rectYNorm = clip(c.rect?.y ?? 2000, 0, 2000) / 2000;
  const rectXNorm = clip(c.rect?.x ?? 0, 0, 2000) / 2000;
  // f13: missing rect (or non-numeric dims) -> 0. The finite guard only
  // triggers on impossible geometry (negative area below -1); real
  // Playwright rects never hit it.
  let logArea = 0;
  if (c.rect && typeof c.rect.width === 'number' && typeof c.rect.height === 'number') {
    const v = clip(Math.log1p(c.rect.width * c.rect.height) / Math.log1p(500 * 500), 0, 1);
    logArea = Number.isFinite(v) ? v : 0;
  }
  const candText = candidateText(c);
  const textLen = clip(Math.log1p(candText.length) / Math.log1p(200), 0, 1);
  const position = index / Math.max(1, count - 1);

  return [
    lexCosine,
    exactSubstring,
    tokenHitFrac,
    isInput,
    isButton,
    isLink,
    isCheckable,
    isSelect,
    isSearchField,
    disabled,
    inViewportY,
    rectYNorm,
    rectXNorm,
    logArea,
    textLen,
    position
  ];
}

// ── Head session + forward (L5) ──────────────────────────────────────

/**
 * Fixed action order of the head graph's action_logits [B,9] ([CONTRACT]).
 * Must match the training label order exactly.
 */
export const HEAD_ACTION_ORDER: string[] = [
  'navigate',
  'press_key',
  'click',
  'hover',
  'type',
  'scroll',
  'extract',
  'back',
  'done'
];

/** Max candidates per decision; feeds are always padded to this width. */
export const HEAD_MAX_CANDIDATES = 20;
/** bge-small-en-v1.5 embedding dimension. */
export const HEAD_EMBEDDING_DIM = 384;
/** buildCandidateFeatures output dimension. */
export const HEAD_FEATURE_DIM = 16;
/** Default blend weight for both blends ([CONTRACT]). */
export const HEAD_DEFAULT_ALPHA = 0.7;
/** Fallback threshold (c): blended top-1 probability must reach this. */
export const HEAD_MIN_TOP1_PROB = 0.25;
/** Fallback threshold (c): blended top-1 minus top-2 margin must reach this. */
export const HEAD_MIN_MARGIN = 0.03;

// ── Shipped head_v2 (Gate v3 SHIP, 30 Nov 2026) ─────────────────────────
// head_v2 (seed 7) is the gate-verified decision head: bge-small-en-v1.5 q8
// encoder + 16-feature dual head + decoupled fusion (blend α=0.7, per-blend
// gates top-1 ≥ 0.25, margin ≥ 0.03). The repo's Phase 1 head
// (models/kevin-head-v1/head_fp32.onnx, SHA 3111c547...) is a DIFFERENT set
// of weights in a same-size file — it must never be loaded as the shipped
// head. The default path below is the only path the runtime uses unless a
// caller passes an explicit modelPath, and loadHeadSession verifies its
// SHA-256 on first load, exactly like the gate eval script did
// (gate_eval_v3.mts L35-36 + L90-91: explicit path + in-script SHA assert
// before any row is read).
/** Default head path (cwd-relative): the gate-verified head_v2, fp32. */
export const HEAD_V2_FP32_PATH = 'models/kevin-head-v2/head_v2_fp32.onnx';
/** SHA-256 of the shipped head_v2 fp32 ONNX (gate report G4 table). */
export const HEAD_V2_FP32_SHA256 =
  '28aa1e9261439d7db272a47c181f4df415d1ffcfbb00f7c74a0687ae989ed914';
/** Default-path location of the q8 head_v2 ONNX (ship file, not the default). */
export const HEAD_V2_Q8_PATH = 'models/kevin-head-v2/head_v2_q8.onnx';
/** SHA-256 of the shipped head_v2 q8 ONNX (gate report G4 table). */
export const HEAD_V2_Q8_SHA256 =
  '657dfa4809ac7977eed38d3a1cb97b722216319713f7554cc1bed8b6f15e20d7';
// NOTE on fp32-vs-q8: fp32 is the default because it is the EVALUATED
// artifact — the q8 head had 1 candidate argmax flip on v2 val (parity:
// fp32 cosine 1.0000 / 0 flips; q8 cosine 0.99999 / 1 flip). The q8 file
// ships for size-constrained use, but no gate covers it, so it is never
// selected by default. Its SHA is pinned here only so an explicit q8 load
// is identity-checked the same way.

/**
 * POSIX path normalisation (local equivalent of path.posix.normalize).
 * Kept dependency-free on purpose: this module is pure and browser-safe,
 * so it must not take a static `node:path` import. Collapses `//`, `.`
 * segments, and resolvable `..` segments. Used by expectedHeadSha256 so
 * a non-normalised path cannot dodge the SHA check or false-match.
 */
function normalizePosixPath(p: string): string {
  const isAbsolute = p.startsWith('/');
  const out: string[] = [];
  for (const seg of p.split('/')) {
    if (seg === '' || seg === '.') continue;
    if (seg === '..') {
      if (out.length > 0 && out[out.length - 1] !== '..') out.pop();
      else if (!isAbsolute) out.push('..');
      continue;
    }
    out.push(seg);
  }
  return (isAbsolute ? '/' : '') + out.join('/');
}

/**
 * Expected SHA-256 for a known shipped head_v2 file, or null for any other
 * path. A caller-supplied path (e.g. a test fixture or an experiment) is
 * the caller's responsibility and is not asserted. Matching is exact or
 * by `/`-bounded suffix, so the same check covers the cwd-relative
 * default and absolute paths — while `xmodels/...` (no `/` boundary)
 * and unnormalised `models//...` / `models/./...` paths cannot
 * false-match or dodge the check.
 */
export function expectedHeadSha256(modelPath: string): string | null {
  const p = normalizePosixPath(modelPath.replace(/\\/g, '/'));
  if (p === HEAD_V2_FP32_PATH || p.endsWith(`/${HEAD_V2_FP32_PATH}`)) return HEAD_V2_FP32_SHA256;
  if (p === HEAD_V2_Q8_PATH || p.endsWith(`/${HEAD_V2_Q8_PATH}`)) return HEAD_V2_Q8_SHA256;
  return null;
}

export interface HeadRunInput {
  goalEmb: Float32Array;
  candEmbs: Float32Array[];
  feats: number[][];
}

export interface HeadRunOutput {
  /** Candidate logits for the n embedded candidates (padded positions dropped). */
  candLogits: Float32Array;
  /** Action logits in HEAD_ACTION_ORDER. */
  actionLogits: Float32Array;
}

/**
 * Opaque head session. The ONNX runtime never appears in this module's
 * static surface: the implementation class below holds the runtime
 * references as `any`, loaded lazily inside loadHeadSession.
 */
export interface HeadSession {
  readonly modelPath: string;
  run(input: HeadRunInput): Promise<HeadRunOutput>;
}

export interface LoadHeadSessionOptions {
  /** Execution device; 'cpu' default ('auto' normalizes to 'cpu'). */
  device?: string;
}

/**
 * Resolve the ONNX runtime bundled by the installed
 * @huggingface/transformers package and import it. The runtime is found
 * through the transformers package directory (pnpm symlinks a package's
 * dependencies into its own node_modules), so the head always runs on the
 * exact ORT build the embedder pipeline uses (OQ-6) with no new
 * dependency. Node-only: in environments without node:module resolution
 * this rejects, and the caller falls through to the pipeline → runner →
 * heuristic chain (pure heuristics only if the pipeline fails too).
 */
async function loadOrtRuntime(): Promise<any> {
  const { createRequire } = await import('node:module');
  const path = await import('node:path');
  const fs = await import('node:fs');
  const req = createRequire(import.meta.url);
  const tfMain: string = req.resolve('@huggingface/transformers');
  let dir = path.dirname(tfMain);
  let tfDir: string | null = null;
  for (let i = 0; i < 6; i++) {
    const pj = path.join(dir, 'package.json');
    if (fs.existsSync(pj)) {
      try {
        if (JSON.parse(fs.readFileSync(pj, 'utf8')).name === '@huggingface/transformers') {
          tfDir = dir;
          break;
        }
      } catch {
        // Unreadable package.json: keep walking up.
      }
    }
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  if (!tfDir) {
    throw new Error('head runtime unavailable: @huggingface/transformers package dir not found');
  }
  const ortPath: string = req.resolve('onnxruntime-node', { paths: [tfDir] });
  return import(ortPath);
}

class OrtHeadSession implements HeadSession {
  readonly modelPath: string;
  private readonly session: any;
  private readonly TensorCtor: any;

  constructor(modelPath: string, session: any, TensorCtor: any) {
    this.modelPath = modelPath;
    this.session = session;
    this.TensorCtor = TensorCtor;
  }

  async run(input: HeadRunInput): Promise<HeadRunOutput> {
    const n = input.candEmbs.length;
    // Pad to full width exactly as training batches do (D-L5-1): zero
    // vectors/features past n, mask 0 there, mask 1 for embedded rows.
    const candEmbs = new Float32Array(HEAD_MAX_CANDIDATES * HEAD_EMBEDDING_DIM);
    const feats = new Float32Array(HEAD_MAX_CANDIDATES * HEAD_FEATURE_DIM);
    const mask = new Float32Array(HEAD_MAX_CANDIDATES);
    for (let i = 0; i < n; i++) {
      candEmbs.set(input.candEmbs[i], i * HEAD_EMBEDDING_DIM);
      feats.set(input.feats[i], i * HEAD_FEATURE_DIM);
      mask[i] = 1;
    }
    const T = this.TensorCtor;
    const feeds = {
      goal_emb: new T('float32', Float32Array.from(input.goalEmb), [1, HEAD_EMBEDDING_DIM]),
      cand_embs: new T('float32', candEmbs, [1, HEAD_MAX_CANDIDATES, HEAD_EMBEDDING_DIM]),
      feats: new T('float32', feats, [1, HEAD_MAX_CANDIDATES, HEAD_FEATURE_DIM]),
      mask: new T('float32', mask, [1, HEAD_MAX_CANDIDATES])
    };
    const out = await this.session.run(feeds);
    const candData = out.cand_logits?.data;
    const actionData = out.action_logits?.data;
    if (!candData || candData.length < n || !actionData || actionData.length < HEAD_ACTION_ORDER.length) {
      throw new Error('head graph returned unexpected output shapes');
    }
    return {
      candLogits: Float32Array.from(candData.slice(0, n)),
      actionLogits: Float32Array.from(actionData.slice(0, HEAD_ACTION_ORDER.length))
    };
  }
}

const headSessions = new Map<string, Promise<HeadSession>>();

/**
 * Lazy singleton head session, memoised per modelPath+device. The FIRST
 * call loads the runtime and creates the session; repeat calls return the
 * same promise — including when the first call FAILED (failure memoised:
 * a missing/corrupt model file fails once and keeps failing without
 * retrying the load on every decision). A known shipped head_v2 path is
 * SHA-256-verified before the session is created (see
 * expectedHeadSha256); a mismatch rejects here. The caller (nano-client)
 * treats any rejection as a head error and falls through to the
 * pipeline → runner → heuristic chain.
 */
export function loadHeadSession(modelPath: string, options: LoadHeadSessionOptions = {}): Promise<HeadSession> {
  const device = options.device && options.device !== 'auto' ? options.device : 'cpu';
  const key = `${modelPath}|${device}`;
  const existing = headSessions.get(key);
  if (existing) return existing;
  const pending = (async (): Promise<HeadSession> => {
    // Ship-weights identity check: a known head_v2 path must hash to its
    // pinned SHA before the runtime touches it. A mismatch (wrong weights
    // under the shipped name, e.g. the Phase 1 head copied into the v2
    // path) throws here, and the caller falls through to the pipeline →
    // runner → heuristic chain (pure heuristics only if the pipeline
    // fails too). The check runs before the ORT session is created, so a
    // bad file fails fast with the SHA as the cause.
    // The already-hashed bytes are passed straight to ORT below: the
    // file is read exactly once (no double-read / TOCTOU between the
    // hash and the load).
    let modelBytes: Uint8Array | null = null;
    const expectedSha = expectedHeadSha256(modelPath);
    if (expectedSha !== null) {
      const { createHash } = await import('node:crypto');
      const fs = await import('node:fs');
      const bytes = fs.readFileSync(modelPath);
      const actualSha = createHash('sha256').update(bytes).digest('hex');
      if (actualSha !== expectedSha) {
        throw new Error(
          `shipped head ONNX SHA mismatch: ${modelPath} hashes to ${actualSha}, expected ${expectedSha} — refusing to load (wrong head weights would silently change decisions)`
        );
      }
      modelBytes = bytes;
    }
    const ort = await loadOrtRuntime();
    const session = await ort.InferenceSession.create(modelBytes ?? modelPath, { executionProviders: [device] });
    return new OrtHeadSession(modelPath, session, ort.Tensor);
  })();
  headSessions.set(key, pending);
  return pending;
}

/** @internal Test-only: clear the memoised sessions (success and failure). */
export function _resetHeadSessionsForTest(): void {
  headSessions.clear();
}

/**
 * Run the head forward. Validates shapes (any violation rejects, and the
 * caller treats it as a head error for heuristic fallback) and delegates
 * to the session. Temperatures are FOLDED into the graph's final layers —
 * no temperature scaling is applied here (L4 handoff item 2). Declared
 * without `async` (returning the session promise directly) so the export
 * shape stays `export function runHead`.
 */
export function runHead(session: HeadSession, input: HeadRunInput): Promise<HeadRunOutput> {
  try {
    validateHeadRunInput(input);
  } catch (err) {
    return Promise.reject(err);
  }
  return session.run(input);
}

function validateHeadRunInput(input: HeadRunInput): void {
  if (input.goalEmb.length !== HEAD_EMBEDDING_DIM) {
    throw new Error(`head input goalEmb must have length ${HEAD_EMBEDDING_DIM}, got ${input.goalEmb.length}`);
  }
  const n = input.candEmbs.length;
  if (n === 0 || n > HEAD_MAX_CANDIDATES) {
    throw new Error(`head input needs 1..${HEAD_MAX_CANDIDATES} candidates, got ${n}`);
  }
  if (input.feats.length !== n) {
    throw new Error(`head input feats rows (${input.feats.length}) must match candidates (${n})`);
  }
  for (let i = 0; i < n; i++) {
    if (input.candEmbs[i].length !== HEAD_EMBEDDING_DIM) {
      throw new Error(`head input candEmbs[${i}] must have length ${HEAD_EMBEDDING_DIM}`);
    }
    if (input.feats[i].length !== HEAD_FEATURE_DIM) {
      throw new Error(`head input feats[${i}] must have length ${HEAD_FEATURE_DIM}`);
    }
  }
}

// ── Probability-space fusion (L5) ────────────────────────────────────

function softmax(logits: number[]): number[] {
  const max = Math.max(...logits);
  const exps = logits.map((x) => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export interface FuseHeadScoresInput {
  /** Head candidate logits, joined to heuristic candidates BY ID (OQ-7). */
  headCandidateLogits: Array<{ id: string; logit: number }>;
  /** Head action logits keyed by action name (HEAD_ACTION_ORDER). */
  headActionLogits: Record<string, number>;
  /** Full heuristic-ranked candidate list (id + heuristic score). */
  heuristicCandidates: Array<{ id: string; score: number }>;
  /** Heuristic action scores keyed by action name (key order preserved). */
  heuristicActionScores: Record<string, number>;
  /** Configured blend weight; clamped to [0,1]; non-finite falls back to HEAD_DEFAULT_ALPHA. */
  alpha: number;
}

export interface FuseHeadScoresResult {
  /**
   * Blended log-scores per candidate id: log(max(p_final, 1e-9)).
   * Precondition: candidate ids are unique (D-L5-8); duplicates collapse
   * in the map. When candidateFallbackCause is non-null this is the
   * heuristic-only blend (alpha := 0 for the candidate blend).
   */
  candidateLogScores: Map<string, number>;
  /** Blended log-scores per action key (same key order as the input). */
  actionLogScores: Record<string, number>;
  /**
   * Legacy whole-decision fallback (back-compat): the candidate blend's
   * cause when the candidate blend fell back; otherwise the action
   * blend's cause when it fell back for a STRUCTURAL reason
   * ('missing-head-action-logits'); null otherwise. A pure
   * action-threshold fallback does NOT set it: low action confidence is
   * a routine per-row outcome (e.g. no-target rows) and the candidate
   * blend may still have applied. New code should read the per-blend
   * causes below instead.
   */
  fallbackCause: string | null;
  /**
   * Non-null when the CANDIDATE blend must NOT be applied (alpha := 0
   * for the candidate blend only): the caller keeps heuristic candidate
   * scores and records this string as telemetry
   * head.candidateFallbackCause. The action blend is unaffected.
   */
  candidateFallbackCause: string | null;
  /**
   * Non-null when the ACTION blend must NOT be applied (alpha := 0 for
   * the action blend only): the caller keeps heuristic action scores and
   * records this string as telemetry head.actionFallbackCause. The
   * candidate blend is unaffected. In particular, no-target rows
   * (back/done/scroll/navigate/extract) are judged on the action head's
   * own confidence: a weak candidate blend never discards a confident
   * action head, and vice versa (decoupled fusion, bge-small lane).
   */
  actionFallbackCause: string | null;
}

/**
 * Pure probability-space blend (DESIGN section 2.6). Candidate blend over
 * the FULL heuristic list, joined by candidate id — never positionally
 * (OQ-7): head logits arrive as {id, logit} pairs and are looked up by id;
 * candidates with no head logit (beyond the 20-cap, or never embedded)
 * get head mass 0. No temperature scaling: temperatures are folded into
 * the graph (L4 handoff item 2).
 *
 *   p_head = softmax(head_logits) over embedded candidates
 *   p_heu  = softmax(heuristic_score + 0.1) over the full list
 *   p_final = alpha * p_head + (1 - alpha) * p_heu
 *
 * The action blend has the same form over the action keys. DECOUPLED
 * fusion (bge-small lane, expert step 3): each blend has its OWN
 * fallback gate on its OWN blended probabilities (top-1 >= 0.25 AND
 * margin top1-top2 >= 0.03). A failing gate zeroes alpha for that blend
 * ONLY — the other blend still applies. The old coupled behavior (one
 * candidate threshold discarding the action head too) is gone: for
 * no-target rows the candidate head has no meaningful target, so its
 * confidence is arbitrary, and it must never veto the action head.
 */
export function fuseHeadScores(input: FuseHeadScoresInput): FuseHeadScoresResult {
  const alpha = Number.isFinite(input.alpha)
    ? Math.min(1, Math.max(0, input.alpha))
    : HEAD_DEFAULT_ALPHA;
  const heu = input.heuristicCandidates;

  // Id-join: head mass per candidate id (0 when the id has no head logit).
  const headProbs = softmax(input.headCandidateLogits.map((h) => h.logit));
  const pHead = new Map<string, number>();
  input.headCandidateLogits.forEach((h, i) => pHead.set(h.id, headProbs[i]));

  const pHeu = softmax(heu.map((c) => c.score + 0.1));
  const pFinal: number[] = heu.map((c, i) => alpha * (pHead.get(c.id) ?? 0) + (1 - alpha) * pHeu[i]);

  // Candidate gate: structural guards first (without head signal the
  // threshold could pass spuriously on a peaked heuristic distribution
  // alone), then the confidence threshold on the BLENDED candidate probs.
  let candidateFallbackCause: string | null = null;
  if (heu.length === 0) {
    candidateFallbackCause = 'no-candidates';
  } else if (input.headCandidateLogits.length === 0) {
    candidateFallbackCause = 'no-head-candidates';
  } else if (!heu.some((c) => pHead.has(c.id))) {
    candidateFallbackCause = 'head-candidates-unmatched';
  } else {
    const sorted = [...pFinal].sort((a, b) => b - a);
    const top1 = sorted[0];
    const top2 = sorted.length > 1 ? sorted[1] : 0;
    if (!(top1 >= HEAD_MIN_TOP1_PROB) || !(top1 - top2 >= HEAD_MIN_MARGIN)) {
      candidateFallbackCause =
        `head-blend below confidence threshold (top1=${top1.toFixed(3)}, margin=${(top1 - top2).toFixed(3)})`;
    }
  }

  // A fallen-back candidate blend degrades to heuristic-only log-scores
  // (alpha := 0 for this blend); a passing blend keeps the blended ones.
  const candidateLogScores = new Map<string, number>();
  heu.forEach((c, i) =>
    candidateLogScores.set(c.id, Math.log(Math.max(candidateFallbackCause ? pHeu[i] : pFinal[i], 1e-9)))
  );

  // Action blend: heuristic action scores already carry +0.1 each (a
  // constant shift is softmax-invariant, so no extra term is needed).
  const actionKeys = Object.keys(input.heuristicActionScores);
  const pHeuAct = softmax(actionKeys.map((k) => input.heuristicActionScores[k]));
  const headActLogits = actionKeys.map((k) => {
    const v = input.headActionLogits[k];
    return typeof v === 'number' && Number.isFinite(v) ? v : -1e9;
  });
  const pHeadAct = softmax(headActLogits);
  const pFinalAct: number[] = actionKeys.map((k, i) => alpha * pHeadAct[i] + (1 - alpha) * pHeuAct[i]);

  // Action gate: its OWN threshold on the BLENDED action probs, evaluated
  // independently of the candidate gate. Missing head action logits are a
  // structural failure of this blend only.
  let actionFallbackCause: string | null = null;
  if (
    actionKeys.length > 0 &&
    !actionKeys.some(
      (k) => typeof input.headActionLogits[k] === 'number' && Number.isFinite(input.headActionLogits[k])
    )
  ) {
    actionFallbackCause = 'missing-head-action-logits';
  } else if (actionKeys.length > 0) {
    const sorted = [...pFinalAct].sort((a, b) => b - a);
    const top1 = sorted[0];
    const top2 = sorted.length > 1 ? sorted[1] : 0;
    if (!(top1 >= HEAD_MIN_TOP1_PROB) || !(top1 - top2 >= HEAD_MIN_MARGIN)) {
      actionFallbackCause =
        `head action blend below confidence threshold (top1=${top1.toFixed(3)}, margin=${(top1 - top2).toFixed(3)})`;
    }
  }

  const actionLogScores: Record<string, number> = {};
  actionKeys.forEach((k, i) => {
    actionLogScores[k] = Math.log(Math.max(actionFallbackCause ? pHeuAct[i] : pFinalAct[i], 1e-9));
  });

  // Legacy whole-decision cause (back-compat): the candidate cause when
  // the candidate blend fell back; otherwise a STRUCTURAL action cause.
  // A pure action-threshold fallback leaves it null.
  const fallbackCause =
    candidateFallbackCause ??
    (actionFallbackCause === 'missing-head-action-logits' ? actionFallbackCause : null);

  return { candidateLogScores, actionLogScores, fallbackCause, candidateFallbackCause, actionFallbackCause };
}
