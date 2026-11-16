/**
 * Embedding cache (Kevin Phase 1, L5).
 *
 * In-memory LRU caches for frozen embedder vectors, keyed so train/serve
 * text matches exactly. No persistence: entries live for the process only.
 *
 * - Candidate key: cyrb53 hash of the EMBEDDED text (the post-fallback text
 *   from embeddedText, DESIGN section 2.3) + '|' + tag + '|' + role.
 *   The design text says `candidateText + '|' + tag + '|' + role`; keying on
 *   the embedded text instead is D-L5-2: two elements with empty
 *   candidateText, same tag/role, but different `type` have different
 *   fallback texts (`${tag} ${role} ${type}`) and must not collide. The two
 *   keys are identical whenever candidateText is non-empty (all real data).
 * - Goal key: the exact goal string (no normalization), per design.
 * - Namespace: embedder id + revision, so vectors from different embedder
 *   builds never share a cache.
 *
 * Caps: 2000 candidates, 200 goals (DESIGN section 2.7). Vectors are
 * treated as immutable once cached; set() stores a copy.
 */

/** Cache namespace: always contains both the embedder id and the revision. */
export function embeddingCacheNamespace(embedderId: string, revision: string): string {
  return `${embedderId}@${revision}`;
}

/** cyrb53 string hash (deterministic, 53-bit), rendered as hex. */
export function hashCacheKey(input: string): string {
  let h1 = 0xdeadbeef;
  let h2 = 0x41c6ce57;
  for (let i = 0; i < input.length; i++) {
    const ch = input.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return (h2 >>> 0).toString(16).padStart(8, '0') + (h1 >>> 0).toString(16).padStart(8, '0');
}

/**
 * Candidate cache key. `embeddedText` is the post-fallback text actually
 * sent to the embedder (see module comment, D-L5-2).
 */
export function candidateCacheKey(embeddedText: string, tag?: string, role?: string): string {
  return hashCacheKey(`${embeddedText}|${tag || ''}|${role || ''}`);
}

export interface EmbeddingCacheOptions {
  candidateCap?: number;
  goalCap?: number;
}

export class EmbeddingCache {
  readonly namespace: string;
  private readonly candidateCap: number;
  private readonly goalCap: number;
  private readonly candidates = new Map<string, Float32Array>();
  private readonly goals = new Map<string, Float32Array>();

  constructor(namespace: string, options: EmbeddingCacheOptions = {}) {
    this.namespace = namespace;
    this.candidateCap = Math.max(1, Math.floor(options.candidateCap ?? 2000));
    this.goalCap = Math.max(1, Math.floor(options.goalCap ?? 200));
  }

  get candidateCount(): number {
    return this.candidates.size;
  }

  get goalCount(): number {
    return this.goals.size;
  }

  getCandidate(key: string): Float32Array | undefined {
    return refresh(this.candidates, key);
  }

  setCandidate(key: string, vec: ArrayLike<number>): void {
    insert(this.candidates, key, vec, this.candidateCap);
  }

  getGoal(goal: string): Float32Array | undefined {
    return refresh(this.goals, goal);
  }

  setGoal(goal: string, vec: ArrayLike<number>): void {
    insert(this.goals, goal, vec, this.goalCap);
  }

  clear(): void {
    this.candidates.clear();
    this.goals.clear();
  }
}

/** Map.get + recency refresh (LRU): a hit moves the entry to newest. */
function refresh(map: Map<string, Float32Array>, key: string): Float32Array | undefined {
  const vec = map.get(key);
  if (vec !== undefined) {
    map.delete(key);
    map.set(key, vec);
  }
  return vec;
}

/** Map.set with copy-on-store + oldest-first eviction past the cap. */
function insert(map: Map<string, Float32Array>, key: string, vec: ArrayLike<number>, cap: number): void {
  if (map.has(key)) map.delete(key);
  map.set(key, Float32Array.from(vec));
  while (map.size > cap) {
    const oldest = map.keys().next().value;
    if (oldest === undefined) break;
    map.delete(oldest);
  }
}
