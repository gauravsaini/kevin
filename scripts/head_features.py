"""Python port of the TypeScript candidate features (DESIGN section 2.3).

Line-by-line port of buildCandidateFeatures / candidateText from
packages/core/ai/decision-head.ts. P1 requires max abs diff <= 1e-6 on
the 20 fixtures in scripts/fixtures/feature-parity-20.json, plus exact
candidateText string equality. Keep the two implementations in lockstep:
any change here needs the mirror change in decision-head.ts.

JS semantics replicated deliberately (do not "pythonify" them):
- Template literals format a missing field as the literal string
  'undefined' (String(undefined)), NOT 'None'. The elTokens template
  interpolates el.text / el.role UNGUARDED, so a candidate without
  text/role keys yields the tokens ['undefined', 'undefined', ...].
- `|| ''` guards (placeholder/name/type) collapse every falsy value
  (None, '', 0, False) to ''; `??` defaults (rect x/y) trigger only on
  None/missing, never on 0.
- String.length / .slice count UTF-16 code units; lengths and the
  200-char slice below are computed on UTF-16 units.
- tokenize lowercases first, then replaces [^a-z0-9\\s_-] with a space,
  then splits on whitespace runs and drops empties.

Assumptions (verified for the dataset; fixtures honor them): rect
fields, when present, are numbers or absent; text-ish fields are
strings or absent. A JSON null rect.y would coerce to 0 in the JS
relational check for f10; the port mirrors that via the explicit
null branch. No embedding code lives here or anywhere in scripts/:
training reads the frozen float32 arrays produced by
scripts/prepare_head_data.mjs.
"""

import math
import re

_MISSING = object()

_TOKEN_CLEAN = re.compile(r"[^a-z0-9\s_-]")
_TOKEN_SPLIT = re.compile(r"\s+")
_SEARCH_RE = re.compile("search", re.IGNORECASE)


def _js_string(value):
    """Mirror JS String() for values a template literal can see."""
    if value is None:
        return "undefined"
    if value is True:
        return "true"
    if value is False:
        return "false"
    return str(value)


def _js_length(s):
    """Length in UTF-16 code units, mirroring JS String.length."""
    return len(s.encode("utf-16-le", errors="surrogatepass")) // 2


def _js_slice_200(s):
    """Mirror JS .slice(0, 200): cut at 200 UTF-16 code units."""
    raw = s.encode("utf-16-le", errors="surrogatepass")[:400]
    return raw.decode("utf-16-le", errors="surrogatepass")


def candidate_text(el):
    """Mirror candidateText: [text, ariaLabel, name, placeholder, title]
    filtered by truthiness, joined with ' ', sliced to 200 units."""
    parts = [
        el.get("text"),
        el.get("ariaLabel"),
        el.get("name"),
        el.get("placeholder"),
        el.get("title"),
    ]
    kept = [_js_string(p) for p in parts if p]
    return _js_slice_200(" ".join(kept))


def tokenize(text):
    """Mirror decision-engine.ts tokenize."""
    if not text:
        return []
    s = _js_string(text).lower()
    s = _TOKEN_CLEAN.sub(" ", s)
    return [t for t in _TOKEN_SPLIT.split(s) if t]


def get_term_freq(tokens):
    tf = {}
    for t in tokens:
        tf[t] = tf.get(t, 0) + 1
    return tf


def compute_similarity(tf1, tf2):
    """Mirror decision-engine.ts computeSimilarity (TF cosine)."""
    dot = 0
    mag1 = 0
    mag2 = 0
    for k, v1 in tf1.items():
        mag1 += v1 * v1
        if tf2.get(k):
            dot += v1 * tf2[k]
    for v2 in tf2.values():
        mag2 += v2 * v2
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return dot / (math.sqrt(mag1) * math.sqrt(mag2))


def _clip(x, lo, hi):
    # float() coercion: min/max return the first argument on ties, which
    # would leak ints into the feature vector (harmless numerically, but
    # keep the vector uniformly float).
    return min(float(hi), max(float(lo), float(x)))


def build_candidate_features(el, goal, index, count):
    """16-dim candidate feature vector, DESIGN section 2.3 (EXACT spec).
    Mirror of buildCandidateFeatures in decision-head.ts."""
    question_tokens = tokenize(goal)
    question_tf = get_term_freq(question_tokens)
    q_lower = (goal or "").lower()

    # f0 lex_cosine: identical to rankCandidates `sim`. The template
    # interpolates text/role UNGUARDED ('undefined' when missing);
    # placeholder/name/type carry `or ''` guards, mirroring `|| ''`.
    el_tokens = tokenize(
        "%s %s %s %s %s"
        % (
            _js_string(el.get("text")),
            _js_string(el.get("role")),
            el.get("placeholder") or "",
            el.get("name") or "",
            el.get("type") or "",
        )
    )
    el_tf = get_term_freq(el_tokens)
    lex_cosine = compute_similarity(question_tf, el_tf)

    # f1 exact_substring: same condition as the rankCandidates +2.5 boost.
    el_text_lower = str(el.get("text") or "").lower()
    exact_substring = 1.0 if (el_text_lower != "" and el_text_lower in q_lower) else 0.0

    # f2 token_hit_frac: per question-token occurrence (duplicates count).
    hits = 0
    denom = 0
    for token in question_tokens:
        if len(token) > 2:
            denom += 1
            if token in el_text_lower:
                hits += 1
    token_hit_frac = hits / max(1, denom)

    tag = el.get("tag")
    role = el.get("role")
    typ = el.get("type")
    # f3..f8 overlap deliberately (e.g. combobox in f3 and f7); do not "fix".
    is_input = (
        1.0
        if (tag in ("input", "textarea") or role in ("textbox", "searchbox", "combobox"))
        else 0.0
    )
    is_button = 1.0 if (tag == "button" or role == "button" or typ in ("button", "submit")) else 0.0
    is_link = 1.0 if (tag == "a" or role == "link" or bool(el.get("href"))) else 0.0
    is_checkable = 1.0 if (role in ("checkbox", "radio") or typ in ("checkbox", "radio")) else 0.0
    is_select = 1.0 if (tag == "select" or role in ("combobox", "listbox", "option")) else 0.0
    # f8: DESIGN table reading — /search/i tested against placeholder OR
    # name separately (see L3 report decision D-L3-1).
    is_search_field = (
        1.0
        if (
            typ == "search"
            or role == "searchbox"
            or _SEARCH_RE.search(_js_string(el.get("placeholder") or ""))
            or _SEARCH_RE.search(_js_string(el.get("name") or ""))
        )
        else 0.0
    )
    disabled = 1.0 if el.get("disabled") else 0.0

    rect = el.get("rect")
    # f10: same 900px proxy as rankCandidates. A JSON null y coerces to 0
    # in the JS relational check (null >= 0 is true); mirror it. A missing
    # key (undefined) fails the check.
    in_viewport_y = 0.0
    if isinstance(rect, dict):
        y = rect.get("y", _MISSING)
        if y is None and "y" in rect:
            in_viewport_y = 1.0
        elif isinstance(y, (int, float)) and 0 <= y <= 900:
            # No bool exclusion: JS relational ops coerce true->1, false->0,
            # and Python bool comparisons do the same.
            in_viewport_y = 1.0
    # f11/f12: `??` defaults trigger only on None/missing, never on 0.
    ry = rect.get("y") if isinstance(rect, dict) else None
    rx = rect.get("x") if isinstance(rect, dict) else None
    rect_y_norm = _clip(2000 if ry is None else ry, 0, 2000) / 2000
    rect_x_norm = _clip(0 if rx is None else rx, 0, 2000) / 2000
    # f13: missing rect (or non-numeric dims) -> 0; finite guard mirrors TS.
    log_area = 0.0
    if isinstance(rect, dict):
        w = rect.get("width")
        h = rect.get("height")
        if (
            isinstance(w, (int, float))
            and not isinstance(w, bool)
            and isinstance(h, (int, float))
            and not isinstance(h, bool)
        ):
            v = _clip(math.log1p(w * h) / math.log1p(500 * 500), 0, 1)
            log_area = v if math.isfinite(v) else 0.0
    cand_text = candidate_text(el)
    text_len = _clip(math.log1p(_js_length(cand_text)) / math.log1p(200), 0, 1)
    position = index / max(1, count - 1)

    return [
        lex_cosine,
        exact_substring,
        token_hit_frac,
        is_input,
        is_button,
        is_link,
        is_checkable,
        is_select,
        is_search_field,
        disabled,
        in_viewport_y,
        rect_y_norm,
        rect_x_norm,
        log_area,
        text_len,
        position,
    ]
