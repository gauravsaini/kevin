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
 */

import type { DOMElementCandidate } from '../types.js';

export function candidateText(c: DOMElementCandidate): string {
  return [c.text, c.ariaLabel, c.name, c.placeholder, c.title].filter(Boolean).join(' ').slice(0, 200);
}

// Lexical helpers below mirror decision-engine.ts (tokenize, getTermFreq,
// computeSimilarity) line for line. They are private copies: decision-engine.ts
// does not export them yet (the export edit is L5-owned, DESIGN section 2.7),
// and L3 must not touch that file. L5 may unify the two copies once the
// exports land; until then the P1 parity test pins this copy's behavior.

function tokenize(text: any): string[] {
  if (!text) return [];
  return String(text)
    .toLowerCase()
    .replace(/[^a-z0-9\s_-]/g, ' ')
    .split(/\s+/)
    .filter(Boolean);
}

function getTermFreq(tokens: string[]): Record<string, number> {
  const tf: Record<string, number> = Object.create(null);
  for (const t of tokens) {
    tf[t] = (tf[t] || 0) + 1;
  }
  return tf;
}

function computeSimilarity(tf1: Record<string, number>, tf2: Record<string, number>): number {
  let dot = 0;
  let mag1 = 0;
  let mag2 = 0;

  for (const k in tf1) {
    const v1 = tf1[k];
    mag1 += v1 * v1;
    if (tf2[k]) {
      dot += v1 * tf2[k];
    }
  }
  for (const k in tf2) {
    const v2 = tf2[k];
    mag2 += v2 * v2;
  }

  if (mag1 === 0 || mag2 === 0) return 0;
  return dot / (Math.sqrt(mag1) * Math.sqrt(mag2));
}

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
