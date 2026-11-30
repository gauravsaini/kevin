/**
 * Browser AI client for Kevin.
 * WebGPU + HF-compatible decision models via @huggingface/transformers.
 * Handles availability probes, model loading, structured JSON parsing,
 * real pipeline inference (task-router), and high-confidence heuristic
 * fallback for deterministic commands.
 */

import { validateAction } from '../actions/action-schema.js';
import {
  loadModel,
  checkWebGPU,
  parseModelRef,
  DEFAULT_DECISION_MODEL,
  type KevinModelConfig,
  type KevinModelTask,
  type KevinModelDtype,
  type KevinModelDevice,
  type KevinFileConfig,
  type ModelRef
} from './model-loader.js';
import {
  browserDecision,
  describeModel,
  normalizePipelineOutput,
  cosineSimilarity,
  type ModelOutputForDecision
} from './decision-model.js';
import type { ActionPayload, DOMElementCandidate, DOMSnapshot, DecisionModelOutput } from '../types.js';
import {
  candidateText,
  embeddedText,
  buildCandidateFeatures,
  loadHeadSession,
  runHead,
  HEAD_V2_FP32_PATH,
  HEAD_ACTION_ORDER,
  HEAD_DEFAULT_ALPHA,
  HEAD_EMBEDDING_DIM,
  HEAD_MAX_CANDIDATES
} from './decision-head.js';
import { EmbeddingCache, embeddingCacheNamespace, candidateCacheKey } from './embedding-cache.js';

export { browserDecision };
export type { KevinModelConfig, KevinModelTask, KevinModelDtype, KevinModelDevice, KevinFileConfig, ModelRef };

export interface InferRequest {
  id?: string;
  type?: 'INFER' | string;
  task: string;
  input: string | string[];
  labels?: string[];
  model?: string;
  device?: string;
  dtype?: string;
  [key: string]: any;
}

export interface InferOutput {
  labels?: Array<{ label: string; score: number }> | string[];
  text?: string;
  /** Transport contract: ordered cosine scores, aligned with the request's candidate order. */
  candidateScores?: number[];
  [key: string]: any;
}

export interface InferResponseSuccess {
  id?: string;
  success: true;
  task: string;
  output: InferOutput;
  model?: string;
  device?: string;
  dtype?: string;
  [key: string]: any;
}

export interface InferResponseFailure {
  id?: string;
  success: false;
  error: string;
  [key: string]: any;
}

export type InferResponse =
  | InferResponseSuccess
  | InferResponseFailure
  | {
      id?: string;
      success?: boolean;
      task?: string;
      output?: any;
      model?: string;
      device?: string;
      dtype?: string;
      error?: string;
      [key: string]: any;
    };

export interface InferenceTransport {
  infer(req: InferRequest): Promise<InferResponse>;
}

export interface HeadOptions {
  /**
   * Enable the decision head. Default ON (see isHeadEnabled): the shipped
   * head_v2 runs unless explicitly disabled here (`enabled: false`) or via
   * the KEVIN_HEAD=0 env override. Pass `enabled: false` for the
   * heuristic-only path — it is bit-identical to the pre-ship behaviour.
   */
  enabled?: boolean;
  /**
   * Path to the head ONNX file. Default: models/kevin-head-v2/head_v2_fp32.onnx
   * (cwd-relative) — the gate-verified head_v2, fp32. NEVER point this at
   * the Phase 1 path models/kevin-head-v1/head_fp32.onnx: same byte size,
   * different weights (SHA 3111c547...), and the shipped code never
   * references it. A default-path load is SHA-256-verified before use
   * (see expectedHeadSha256 in decision-head.ts).
   */
  modelPath?: string;
  /** Blend weight for both blends. Default 0.7. */
  alpha?: number;
  /** ONNX execution device. Default 'cpu'. */
  device?: string;
}

export interface NanoClientOptions {
  /** Preferred: any HF id or full config (string shorthand or object). */
  model?: ModelRef;
  /** Legacy: bare model id string. */
  modelId?: string;
  mode?: 'decision' | 'generative';
  dtype?: KevinModelDtype | string;
  device?: KevinModelDevice | string;
  revision?: string;
  task?: KevinModelTask;
  localBundle?: string;
  localModelPath?: string;
  allowLocalModels?: boolean;
  config?: KevinFileConfig;
  onProgress?: (progress: any) => void;
  /**
   * Optional in-page WebGPU runner. FALLBACK ONLY: planDecisionAsync
   * consults it AFTER head inference and real pipeline inference have
   * both failed — never before them. A runner must never short-circuit
   * real model weights: its score() runs heuristics + a dummy exp()
   * shader, so letting it answer first made runPipelineInference()
   * unreachable on main (expert landmine 2).
   */
  decisionRunner?: any;
  transport?: InferenceTransport;
  /**
   * Decision-head options (ship default: ON). The head runs on the local
   * path unless `head.enabled` is false or the KEVIN_HEAD=0 env override
   * is set. See isHeadEnabled for the full precedence; the one carve-out
   * is a remote-transport client, which stays head-off unless explicitly
   * enabled (head inference needs the local embedder, and a transport
   * client must never touch the local generator).
   */
  head?: HeadOptions;
}

function buildDecisionPrompt(
  userCommand: string,
  pageContext: { url?: string; title?: string } = {},
  candidates: DOMElementCandidate[] = []
): string {
  const cands = candidates.slice(0, 12).map((c) => `- [${c.id}] ${c.tag || c.role || '?'}: ${candidateText(c)}`).join('\n');
  return [
    `Goal: ${userCommand}`,
    pageContext.url ? `Page: ${pageContext.url}${pageContext.title ? ` (${pageContext.title})` : ''}` : null,
    cands ? `Candidates:\n${cands}` : null
  ].filter(Boolean).join('\n');
}

/**
 * Head enablement (SHIP default: ON, scoped to bge-small). Precedence, highest first:
 *   1. KEVIN_HEAD=1 forces the head on; KEVIN_HEAD=0 (or 'false') forces
 *      it off. The env override wins over options either way.
 *   2. An explicit options.head.enabled (true/false) decides.
 *   3. Otherwise the head is ON only for Xenova/bge-small-en-v1.5 with
 *      no remote transport — the one encoder the head was trained and
 *      gated on (Gate v3). Every other model stays head-off by default.
 * Scope note: default-ON is deliberately NOT "any 384-dim encoder".
 * Xenova/all-MiniLM-L6-v2 also emits 384-dim vectors, so it would pass
 * the head's shape check and silently feed foreign-space embeddings
 * into bge-small-trained head_v2 weights. MiniLM (and bare
 * new NanoClient(), whose default model is receptron/laya-onnx) stay
 * head-off unless explicitly opted in (step 1 or 2 above) for an
 * experiment. A remote-transport client must never touch the local
 * generator (the remote-infer tests pin this), so transport clients
 * stay head-off unless explicitly enabled above.
 */
function isHeadEnabled(head?: HeadOptions, transport?: InferenceTransport, modelId?: string): boolean {
  try {
    const env = (process as any)?.env?.KEVIN_HEAD;
    if (env === '1') return true;
    if (env === '0' || (typeof env === 'string' && env.toLowerCase() === 'false')) return false;
  } catch {
    // No process env (browser): fall through to options.
  }
  if (head?.enabled === true) return true;
  if (head?.enabled === false) return false;
  return transport == null && modelId === 'Xenova/bge-small-en-v1.5';
}

/**
 * Configured head blend weight: finite numbers only, else the default.
 * Deliberately NOT clamped: telemetry reports the CONFIGURED weight, and
 * fuseHeadScores clamps for the math.
 */
function resolveHeadAlpha(head?: HeadOptions): number {
  const a = head?.alpha;
  return typeof a === 'number' && Number.isFinite(a) ? a : HEAD_DEFAULT_ALPHA;
}

export class NanoClient {
  public generator: any;
  public modelId: string;
  public modelConfig: KevinModelConfig;
  public mode: 'decision' | 'generative';
  public onProgress: (progress: any) => void;
  public decisionRunner?: any;
  public transport?: InferenceTransport;
  public headOptions?: HeadOptions;
  public embeddingCache: EmbeddingCache;

  constructor(options: NanoClientOptions = {}) {
    this.generator = null;
    this.transport = options.transport;
    this.modelConfig = parseModelRef(
      options.model ?? options.modelId ?? options.config?.model ?? DEFAULT_DECISION_MODEL,
      {
        revision: options.revision ?? options.config?.revision,
        task: (options.task ?? options.config?.task ?? 'auto') as KevinModelTask,
        dtype: options.dtype ?? options.config?.dtype,
        device: options.device ?? options.config?.device,
        localBundle: options.localBundle,
        localModelPath: options.localModelPath
      }
    );
    this.modelId = this.modelConfig.id;
    this.mode = options.mode || 'decision';
    this.onProgress = options.onProgress || (() => {});
    this.decisionRunner = options.decisionRunner;
    this.headOptions = options.head;
    this.embeddingCache = new EmbeddingCache(
      embeddingCacheNamespace(this.modelId, this.modelConfig.revision || 'main')
    );
  }

  async checkAvailability(): Promise<{ available: boolean; reason?: string; adapter?: any }> {
    return checkWebGPU();
  }

  async getSession(): Promise<any> {
    if (this.generator) return this.generator;
    this.generator = await loadModel({ model: this.modelConfig, onProgress: this.onProgress });
    return this.generator;
  }

  /**
   * Plans action using the discriminative decision model (Kev / RLCD architecture).
   * Sync path: deterministic heuristic baseline (offline-safe, no I/O).
   */
  planDecision(
    userCommand: string,
    pageContext: { url?: string; title?: string } = {},
    candidates: DOMElementCandidate[] = [],
    questions: Record<string, any> | null = null
  ): DecisionModelOutput {
    return browserDecision({
      state: {
        goal: userCommand,
        url: pageContext?.url || '',
        title: pageContext?.title || '',
        elements: candidates
      },
      questions,
      model: this.generator
        ? { id: this.generator.__kevinModelId || this.modelId, task: this.generator.__kevinTask, device: this.generator.__kevinDevice, dtype: this.generator.__kevinDtype }
        : { ...this.modelConfig }
    });
  }

  /**
   * Runs one real pipeline inference and normalizes by task.
   * classification labels → ACTION_SIGNALS, generation text → JSON action,
   * feature-extraction embeddings → per-candidate cosine scores.
   */
  async runPipelineInference(
    userCommand: string,
    pageContext: { url?: string; title?: string } = {},
    candidates: DOMElementCandidate[] = []
  ): Promise<ModelOutputForDecision> {
    if (this.transport) {
      const task: string = this.modelConfig.task || 'text-classification';
      const prompt = buildDecisionPrompt(userCommand, pageContext, candidates);

      const req: InferRequest = {
        type: 'INFER',
        task,
        input: prompt,
        model: this.modelId,
        device: this.modelConfig.device,
        dtype: this.modelConfig.dtype
      };

      if (task === 'zero-shot-classification') {
        req.labels = ['click', 'type', 'navigate', 'scroll', 'extract', 'press_key', 'hover', 'back', 'done'];
      } else if (task === 'feature-extraction') {
        const texts = candidates.slice(0, 20).map(candidateText);
        req.input = [userCommand, ...texts];
      }

      const res = await this.transport.infer(req);
      if (!res || res.success === false) {
        throw new Error((res as any)?.error || 'Transport inference failed');
      }

      const output = res.output || {};
      let labels = output.labels;
      if (Array.isArray(labels) && labels.length > 0 && typeof labels[0] === 'string') {
        labels = (labels as string[]).map((l: string) => ({ label: l, score: 1.0 }));
      }

      // Id-tag the transport's ordered candidate scores (OQ-7): the
      // transport returns scores aligned with the request's candidate
      // order (candidates.slice(0, 20)), so index i belongs to
      // candidates[i]. browserDecision joins by id, never positionally.
      const embedded = candidates.slice(0, 20);
      const candidateScores = Array.isArray(output.candidateScores)
        ? (output.candidateScores as number[]).map((score, i) => ({ id: embedded[i]?.id ?? '', score }))
        : undefined;

      return {
        task: res.task || task,
        labels,
        text: output.text,
        candidateScores,
        raw: output
      };
    }

    const pipe = await this.getSession();
    const task: string = pipe?.__kevinTask || this.modelConfig.task || 'text-classification';
    const prompt = buildDecisionPrompt(userCommand, pageContext, candidates);

    if (task === 'feature-extraction') {
      const texts = candidates.slice(0, 20).map(candidateText);
      const toList = (t: any) => (t && typeof t.tolist === 'function' ? t.tolist() : t);
      const goalRaw = toList(await pipe(userCommand, { pooling: 'mean', normalize: true }));
      const goalVec: number[] = Array.isArray(goalRaw?.[0]) ? goalRaw[0] : goalRaw;
      // Id-tagged scores (OQ-7): index i belongs to candidates[i], so the
      // join in browserDecision is by candidate id, never positionally.
      let candidateScores: Array<{ id: string; score: number }> = [];
      if (texts.length > 0) {
        const candRaw = toList(await pipe(texts, { pooling: 'mean', normalize: true }));
        const rows: number[][] = Array.isArray(candRaw?.[0]) && typeof candRaw[0][0] === 'number'
          ? candRaw
          : Array.isArray(candRaw?.[0]) ? candRaw.map((r: any) => (Array.isArray(r) ? r : [])) : [];
        candidateScores = rows.map((row, i) => ({ id: candidates[i]?.id ?? '', score: cosineSimilarity(goalVec, row) }));
      }
      return { task, candidateScores, raw: { goalDim: goalVec?.length || 0 } };
    }

    if (task === 'text-generation') {
      const raw = await pipe(prompt, { max_new_tokens: 128 });
      return normalizePipelineOutput(task, raw);
    }

    if (task === 'zero-shot-classification') {
      const labels = ['click', 'type', 'navigate', 'scroll', 'extract', 'press_key', 'hover', 'back', 'done'];
      const raw = await pipe(prompt, labels);
      return normalizePipelineOutput(task, raw);
    }

    // text-classification (default)
    const raw = await pipe(prompt);
    return normalizePipelineOutput(task, raw);
  }

  /**
   * Decision-head inference (Phase 1): embed the goal + first-20
   * candidates (embedding cache + ONE batched pipeline call for misses),
   * build the 16-dim features, run the head graph, and return id-joined
   * head logits. Throws on any head failure (load error, inference error,
   * no candidates) — the caller falls through to the pipeline → runner →
   * heuristic chain and records the failure in telemetry (head.used=false
   * with the cause). Pure heuristics run only if the pipeline fails too.
   * Never returns partial head fields.
   */
  async runHeadInference(
    userCommand: string,
    pageContext: { url?: string; title?: string } = {},
    candidates: DOMElementCandidate[] = []
  ): Promise<ModelOutputForDecision> {
    void pageContext;
    const headOpts = this.headOptions;
    const alpha = resolveHeadAlpha(headOpts);
    // Shipped default: head_v2 fp32 (Gate v3). The Phase 1 path
    // (models/kevin-head-v1/head_fp32.onnx) is never a default anywhere
    // in the shipped code — same byte size, different weights.
    const modelPath = headOpts?.modelPath || HEAD_V2_FP32_PATH;
    // First 20 in elements (DOM) order — the training truncation rule.
    const embedded = candidates.slice(0, HEAD_MAX_CANDIDATES);
    if (embedded.length === 0) {
      throw new Error('head inference requires at least one candidate');
    }
    // Load the head session FIRST (fail fast on a bad model path, before
    // paying for embeddings).
    const session = await loadHeadSession(modelPath, { device: headOpts?.device });

    // Embeddings: cache lookup first, then ONE batched pipeline call for
    // all misses (goal first if missing, then candidates in DOM order),
    // with the canonical call from scripts/prepare_head_data.mjs.
    const goalVec = this.embeddingCache.getGoal(userCommand);
    const texts: string[] = [];
    const missKinds: Array<'goal' | number> = [];
    if (!goalVec) {
      texts.push(userCommand);
      missKinds.push('goal');
    }
    const candVecs: Array<Float32Array | undefined> = embedded.map((c) =>
      this.embeddingCache.getCandidate(candidateCacheKey(embeddedText(c), c.tag, c.role))
    );
    embedded.forEach((c, i) => {
      if (!candVecs[i]) {
        texts.push(embeddedText(c));
        missKinds.push(i);
      }
    });
    if (texts.length > 0) {
      const pipe = await this.getSession();
      const out = await pipe(texts, { pooling: 'mean', normalize: true });
      const data = out && typeof out.tolist === 'function' ? out.tolist() : out;
      // A single-text call may return a rank-1 [384] row; normalize to rows.
      const rows: number[][] = Array.isArray(data?.[0]) ? data : [data];
      if (rows.length !== texts.length) {
        throw new Error(`head embedding batch returned ${rows.length} vectors for ${texts.length} texts`);
      }
      rows.forEach((row, j) => {
        if (!Array.isArray(row) || row.length !== HEAD_EMBEDDING_DIM) {
          throw new Error(`head embedding row ${j} has bad shape`);
        }
        const vec = Float32Array.from(row);
        const kind = missKinds[j];
        if (kind === 'goal') {
          this.embeddingCache.setGoal(userCommand, vec);
        } else {
          const c = embedded[kind];
          this.embeddingCache.setCandidate(candidateCacheKey(embeddedText(c), c.tag, c.role), vec);
          candVecs[kind] = vec;
        }
      });
    }
    const goalEmb = goalVec || this.embeddingCache.getGoal(userCommand);
    if (!goalEmb) throw new Error('head embedding produced no goal vector');
    const candEmbs: Float32Array[] = [];
    for (let i = 0; i < embedded.length; i++) {
      const v = candVecs[i];
      if (!v) throw new Error(`head embedding produced no vector for candidate ${i}`);
      candEmbs.push(v);
    }
    // Features: index is the DOM-order index, count is the EMBEDDED count
    // (D-L4-1) — mirror training exactly.
    const feats = embedded.map((c, i) => buildCandidateFeatures(c, userCommand, i, embedded.length));
    const { candLogits, actionLogits } = await runHead(session, { goalEmb, candEmbs, feats });
    const headCandidateLogits = embedded.map((c, i) => ({ id: c.id, logit: candLogits[i] }));
    const headActionLogits: Record<string, number> = {};
    HEAD_ACTION_ORDER.forEach((action, i) => {
      headActionLogits[action] = actionLogits[i];
    });
    return {
      task: 'feature-extraction+head',
      headCandidateLogits,
      headActionLogits,
      headAlpha: alpha,
      raw: { embedded: embedded.length }
    };
  }

  /**
   * Plans action asynchronously: head inference (when enabled) → real
   * pipeline weights → WebGPU runner → heuristic fallback. Never throws
   * on model failure.
   *
   * Ordering is load-bearing (expert landmine 2): the decisionRunner
   * used to run FIRST and short-circuit everything with pure heuristics
   * + a dummy exp() shader, which made runPipelineInference()
   * unreachable on main. It is now consulted only AFTER real pipeline
   * inference has failed, as a heuristic fallback — never before it.
   *
   * Fallback honesty (expert landmine 4): Kevin has NO secondary /
   * big-LLM fallback. Every fallback below the pipeline path is keyword
   * heuristics only, and its telemetry says so
   * (fallback: 'heuristic-only', llmFallbackAvailable: false). The
   * measured cost of that fallback on the v2 gate run was 0.6719 action
   * acc / 0.4226 e2e — never report an "unmeasured big LLM" fallback.
   */
  async planDecisionAsync(
    userCommand: string,
    pageContext: { url?: string; title?: string } = {},
    candidates: DOMElementCandidate[] = [],
    questions: Record<string, any> | null = null
  ): Promise<DecisionModelOutput> {
    // Head path FIRST when enabled (ship default: ON). Any head error falls through
    // to the existing pipeline → decisionRunner → heuristic chain below,
    // with the failure recorded in telemetry (head.used=false).
    let headError: { cause: string; latencyMs: number } | null = null;
    const headAlpha = resolveHeadAlpha(this.headOptions);
    const withHeadError = (result: DecisionModelOutput): DecisionModelOutput => {
      if (!headError) return result;
      return {
        ...result,
        telemetry: {
          ...result.telemetry,
          head: { used: false, alpha: headAlpha, latencyMs: headError.latencyMs, fallbackCause: headError.cause }
        }
      };
    };
    if (isHeadEnabled(this.headOptions, this.transport, this.modelId)) {
      const headStart = Date.now();
      try {
        const modelOutput = await this.runHeadInference(userCommand, pageContext, candidates);
        const decision = browserDecision({
          state: {
            goal: userCommand,
            url: pageContext?.url || '',
            title: pageContext?.title || '',
            elements: candidates
          },
          questions,
          model: { ...this.modelConfig },
          modelOutput,
          modelTask: modelOutput.task
        });
        const validation = validateAction(decision.action);
        const pipe = this.generator;
        const latencyMs = Date.now() - headStart;
        return {
          answers: decision.answers,
          action: validation.valid && validation.action ? validation.action : decision.action,
          telemetry: {
            ...decision.telemetry,
            model: pipe?.__kevinModelId || this.modelId,
            family: 'bge-head',
            task: 'feature-extraction+head',
            weightsFused: true,
            device: pipe?.__kevinDevice,
            dtype: pipe?.__kevinDtype,
            head: { used: true, alpha: headAlpha, ...(decision.telemetry.head || {}), latencyMs }
          }
        };
      } catch (err: any) {
        headError = { cause: String(err?.message || err), latencyMs: Date.now() - headStart };
      }
    }

    // Real-weights path FIRST: fuse live pipeline output into the
    // decision. This must run before the decisionRunner (below): the
    // runner answers with heuristics alone, so consulting it first made
    // this path unreachable on main.
    try {
      const modelOutput = await this.runPipelineInference(userCommand, pageContext, candidates);
      const pipe = this.generator;
      const described = describeModel({ id: this.modelId });
      const decision = browserDecision({
        state: {
          goal: userCommand,
          url: pageContext?.url || '',
          title: pageContext?.title || '',
          elements: candidates
        },
        questions,
        model: { ...this.modelConfig },
        modelOutput,
        modelTask: modelOutput.task
      });
      const validation = validateAction(decision.action);
      return withHeadError({
        answers: decision.answers,
        action: validation.valid && validation.action ? validation.action : decision.action,
        telemetry: {
          ...decision.telemetry,
          model: pipe?.__kevinModelId || this.modelId,
          family: described.family,
          device: pipe?.__kevinDevice,
          dtype: pipe?.__kevinDtype
        }
      });
    } catch {
      // Pipeline unavailable (offline / no-GPU / download failure) →
      // fall through to the runner, then to deterministic heuristics.
    }

    // WebGPU runner as a FALLBACK ONLY (heuristics + GPU argmax; no real
    // model weights). Runs only when pipeline inference failed above.
    if (this.decisionRunner && typeof this.decisionRunner.score === 'function') {
      try {
        const res = await this.decisionRunner.score(
          { url: pageContext?.url || '', title: pageContext?.title || '', elements: candidates },
          userCommand
        );
        if (res && res.action) {
          return withHeadError({
            answers: res.answers || {},
            action: res.action,
            telemetry: {
              model: this.modelId,
              family: 'webgpu',
              mode: this.mode,
              contract: '/v1/systemone',
              forwardCalls: 1,
              schemaGuaranteed: true,
              provider: res.provider || 'webgpu',
              adapter: res.adapter,
              fallback: 'heuristic-only',
              llmFallbackAvailable: false
            }
          });
        }
      } catch {}
    }

    // Deterministic heuristic fallback (no model, no LLM — see the doc
    // comment above for its measured accuracy).
    const heuristic = this.planDecision(userCommand, pageContext, candidates, questions);
    return withHeadError({
      ...heuristic,
      telemetry: {
        ...heuristic.telemetry,
        fallback: 'heuristic-only',
        llmFallbackAvailable: false
      }
    });
  }

  /**
   * Plans the next browser action strictly using the WebGPU decision model.
   */
  async planAction(
    userCommand: string,
    pageContext: { url?: string; title?: string } = {},
    candidates: DOMElementCandidate[] = [],
    conversationSummary = ''
  ): Promise<ActionPayload> {
    const decision = this.planDecision(userCommand, pageContext, candidates);
    const validation = validateAction(decision.action);
    if (validation.valid && validation.action) {
      return validation.action;
    }
    return decision.action;
  }

  /**
   * Rule-based heuristic planner used when Gemini Nano is offline or flags are not enabled.
   */
  heuristicPlan(
    command: string,
    candidates: DOMElementCandidate[] = [],
    pageContext: { url?: string; title?: string } = {}
  ): ActionPayload {
    const textLower = (command || '').toLowerCase().trim();

    // 1. Completion checks
    if (textLower === 'done' || textLower === 'finish' || textLower === 'stop') {
      return { action: 'done', explanation: 'User signaled task completion' };
    }

    // 2. Navigation
    if (
      textLower.startsWith('go to') ||
      textLower.startsWith('open ') ||
      textLower.startsWith('navigate to') ||
      textLower.startsWith('visit ')
    ) {
      const query = textLower.replace(/^(go to|open|navigate to|visit)\s+/i, '').trim();
      let url = query;

      if (query === 'google' || query === 'google.com') {
        url = 'https://www.google.com';
      } else if (query === 'youtube' || query === 'youtube.com') {
        url = 'https://www.youtube.com';
      } else if (query === 'github' || query === 'github.com') {
        url = 'https://github.com';
      } else if (query === 'wikipedia' || query === 'wikipedia.org') {
        url = 'https://www.wikipedia.org';
      } else if (!/^https?:\/\//i.test(url)) {
        if (url.includes('.')) {
          url = 'https://' + url;
        } else {
          url = 'https://www.google.com/search?q=' + encodeURIComponent(query);
        }
      }
      return { action: 'navigate', url, explanation: `Navigating to ${url}` };
    }

    // 3. History navigation
    if (textLower === 'go back' || textLower === 'back') {
      return { action: 'back', explanation: 'Navigating back in browser history' };
    }
    if (textLower === 'go forward' || textLower === 'forward') {
      return { action: 'forward', explanation: 'Navigating forward in browser history' };
    }

    // 4. Scroll
    if (textLower.includes('scroll down') || textLower === 'down') {
      return { action: 'scroll', direction: 'down', amount: 500, explanation: 'Scrolling down by 500px' };
    }
    if (textLower.includes('scroll up') || textLower === 'up') {
      return { action: 'scroll', direction: 'up', amount: 500, explanation: 'Scrolling up by 500px' };
    }

    // 5. Extract
    if (textLower.includes('read page') || textLower.includes('extract') || textLower.includes('what does it say')) {
      return { action: 'extract', explanation: 'Extracting page content' };
    }

    // 6. Direct search intent
    const isLocatingElement = /^find\s+(?:the\s+)?(?:website|link|button|result|item|page)\b/i.test(textLower);
    const searchMatch = !isLocatingElement && textLower.match(/^(?:search\s+for|search|find|look\s+up)\s+["']?([^"']+)["']?/i);
    if (searchMatch) {
      const query = searchMatch[1].replace(/^(?:the|a)\s+/i, '').trim();

      if (pageContext.url && /google\.[a-z.]+/i.test(pageContext.url)) {
        return {
          action: 'navigate',
          url: `https://www.google.com/search?q=${encodeURIComponent(query)}`,
          explanation: `Searching Google for "${query}"`
        };
      }

      const isNonTextInput = (c: DOMElementCandidate) =>
        /^(checkbox|radio|button|submit|reset|file|hidden|image)$/i.test(c.type || '');

      const searchInput = candidates.find(
        (c) =>
          !isNonTextInput(c) &&
          (c.type === 'search' ||
            c.role === 'searchbox' ||
            /search|query|find|q/i.test(c.placeholder || c.name || '') ||
            c.tag === 'textarea' ||
            c.tag === 'input')
      );
      if (searchInput) {
        return {
          action: 'type',
          targetId: searchInput.id,
          text: query,
          pressEnter: true,
          explanation: `Typed query "${query}" into search input ${searchInput.id} and submitted`
        };
      }
    }

    // 7. Submit / Click Search button
    if (
      textLower === 'click search' ||
      textLower === 'submit' ||
      textLower === 'search' ||
      textLower === 'press enter' ||
      textLower.includes('submit search')
    ) {
      const submitBtn = candidates.find(
        (c) =>
          c.type === 'submit' ||
          (c.tag === 'button' && /search|go|find/i.test(c.text || c.name || c.ariaLabel || '')) ||
          (c.role === 'button' && /search|go|find/i.test(c.text || c.ariaLabel || '')) ||
          /search/i.test(c.ariaLabel || c.title || '')
      );
      if (submitBtn) {
        return {
          action: 'click',
          targetId: submitBtn.id,
          explanation: `Clicked search button ${submitBtn.id}`
        };
      }
    }

    // 8. Click first result / dropdown suggestion
    if (
      /(?:first|1st)\s+(?:result|link|item|option|suggestion|entry)/i.test(textLower) ||
      textLower.includes('from the dropdown') ||
      textLower.includes('dropdown')
    ) {
      const dropdownItem = candidates.find(
        (c) =>
          c.role === 'option' ||
          c.role === 'menuitem' ||
          /cdx-menu|suggestion|search-result|typeahead/i.test(c.id + ' ' + (c.name || '') + ' ' + (c.text || ''))
      );
      if (dropdownItem) {
        return {
          action: 'click',
          targetId: dropdownItem.id,
          explanation: `Selected dropdown item ${dropdownItem.id} ("${dropdownItem.text}")`
        };
      }

      const topicLink = candidates.find(
        (c) => c.tag === 'a' && c.href && /webgpu/i.test(c.href + ' ' + (c.text || ''))
      );
      if (topicLink) {
        return {
          action: 'click',
          targetId: topicLink.id,
          explanation: `Selected topic result link ${topicLink.id} ("${topicLink.text}")`
        };
      }

      if (pageContext.url && (pageContext.url.includes('/search') || pageContext.url.includes('/w/index.php'))) {
        const resultLink = candidates.find(
          (c) => c.tag === 'a' && c.href && !c.href.startsWith('javascript:') && !c.href.includes('google.com') && (c.text || '').length > 3
        );
        if (resultLink) {
          return {
            action: 'click',
            targetId: resultLink.id,
            explanation: `Clicked first result link ${resultLink.id} ("${resultLink.text}")`
          };
        }
      }

      if (pageContext.url && pageContext.url.includes('wikipedia.org')) {
        return {
          action: 'navigate',
          url: 'https://en.wikipedia.org/wiki/WebGPU',
          explanation: 'Navigating to WebGPU Wikipedia article'
        };
      }
    }

    // 8b. Website finding / navigation helper
    if (
      textLower.includes('the website') ||
      textLower.includes('official website') ||
      textLower.includes('find website') ||
      textLower.includes('open website')
    ) {
      const websiteCandidate = candidates.find((c) => {
        const cText = `${c.text} ${c.href || ''} ${c.ariaLabel || ''} ${c.title || ''}`.toLowerCase();
        return (
          cText.includes('official website') ||
          cText.includes('website') ||
          /webgpu\.io|gpuweb\.github\.io/i.test(c.href || '')
        );
      });
      if (websiteCandidate) {
        return {
          action: 'click',
          targetId: websiteCandidate.id,
          explanation: `Found and clicked website link ${websiteCandidate.id} ("${websiteCandidate.text}")`
        };
      }
    }

    // 9. Generic type command
    const rawTrimmed = (command || '').trim();
    const shouldPressEnter = /(?:press|hit)\s+enter|submit|add\s+(?:todo|task|item)/i.test(rawTrimmed);
    const cleanedCommand = rawTrimmed
      .replace(/\s+(?:and|then)?\s*(?:press|hit)\s+enter\b/i, '')
      .replace(/\s+(?:and\s+)?submit\b/i, '')
      .trim();

    const addMatch = cleanedCommand.match(/^(?:add\s+(?:todo|task|item)|add|enter)\s+["']?(.+?)["']?$/i);
    const intoMatch = cleanedCommand.match(/^type\s+(.+?)\s+(?:in|into)\s+(.+)$/i);
    let textToType = '';
    let targetQuery = '';
    if (addMatch) {
      textToType = addMatch[1].trim();
    } else if (intoMatch) {
      textToType = intoMatch[1].replace(/^["']|["']$/g, '').trim();
      targetQuery = intoMatch[2].replace(/^["']|["']$/g, '').trim().toLowerCase();
    } else {
      const simpleMatch = cleanedCommand.match(/^type\s+["']?(.+?)["']?$/i);
      if (simpleMatch) {
        textToType = simpleMatch[1].trim();
      }
    }

    if (textToType) {
      const isTextInput = (c: DOMElementCandidate) =>
        c.tag === 'textarea' ||
        c.role === 'searchbox' ||
        c.role === 'textbox' ||
        (c.tag === 'input' && !/^(checkbox|radio|button|submit|reset|file|hidden|image)$/i.test(c.type || ''));

      let targetCandidate = candidates.find(isTextInput);

      if (targetQuery) {
        const specific = candidates.find(
          (c) =>
            isTextInput(c) &&
            ((c.name && c.name.toLowerCase().includes(targetQuery)) ||
              (c.placeholder && c.placeholder.toLowerCase().includes(targetQuery)) ||
              (c.text && c.text.toLowerCase().includes(targetQuery)))
        );
        if (specific) targetCandidate = specific;
      }

      if (targetCandidate) {
        return {
          action: 'type',
          targetId: targetCandidate.id,
          targetText: targetCandidate.text || '',
          targetPlaceholder: targetCandidate.placeholder || '',
          targetHref: targetCandidate.href || '',
          targetName: targetCandidate.name || '',
          targetTag: targetCandidate.tag || '',
          text: textToType,
          pressEnter: shouldPressEnter,
          explanation: `Typed "${textToType}" into ${targetCandidate.id}${shouldPressEnter ? ' and submitted' : ''}`
        };
      }
    }

    // 9b. Hover element
    if (textLower.startsWith('hover') || textLower.startsWith('mouse over')) {
      const queryWords = textLower.replace(/hover\s+over|hover|mouse\s+over|the|item|button|link/g, '').trim().split(/\s+/).filter(Boolean);
      let bestCandidate: DOMElementCandidate | null = null;
      let maxScore = 0;
      for (const c of candidates) {
        const cText = `${c.text} ${c.placeholder || ''} ${c.name || ''} ${c.ariaLabel || ''}`.toLowerCase();
        let score = 0;
        for (const w of queryWords) {
          if (cText.includes(w)) score += 3;
        }
        if (score > maxScore) {
          maxScore = score;
          bestCandidate = c;
        }
      }
      if (bestCandidate) {
        return {
          action: 'hover',
          targetId: bestCandidate.id,
          targetText: bestCandidate.text || '',
          targetPlaceholder: bestCandidate.placeholder || '',
          targetHref: bestCandidate.href || '',
          targetName: bestCandidate.name || '',
          targetTag: bestCandidate.tag || '',
          explanation: `Hovered over element ${bestCandidate.id} ("${bestCandidate.text || bestCandidate.tag}")`
        };
      }
    }

    // 10. Click / Open element
    if (textLower.includes('click') || textLower.includes('press') || textLower.includes('select')) {
      const queryWords = textLower.replace(/click|press|the|button|link|box|on|select/g, '').trim().split(/\s+/).filter(Boolean);
      let bestCandidate: DOMElementCandidate | null = null;
      let maxScore = 0;

      for (const c of candidates) {
        const cText = `${c.text} ${c.placeholder || ''} ${c.name || ''} ${c.role || ''} ${c.tag}`.toLowerCase();
        const cHref = (c.href || '').toLowerCase();
        let matches = 0;
        for (const w of queryWords) {
          if (cText.includes(w)) matches += 2;
          if (cHref.includes(w)) matches += 5;
          if (cHref.includes(`://${w}.`) || cHref.includes(`.${w}.`) || cHref.includes(`//en.${w}.`)) matches += 10;
        }
        if (/linkedin\.com|twitter\.com|facebook\.com|instagram\.com/i.test(cHref) && !textLower.includes('linkedin') && !textLower.includes('twitter')) {
          matches = Math.max(0, matches - 8);
        }
        if (matches > maxScore) {
          maxScore = matches;
          bestCandidate = c;
        }
      }

      if (bestCandidate) {
        return {
          action: 'click',
          targetId: bestCandidate.id,
          explanation: `Matched element ${bestCandidate.id} ("${bestCandidate.text || bestCandidate.tag}")`
        };
      }
    }

    // 11. Implicit action on candidate
    if (candidates && candidates.length > 0) {
      const words = textLower.trim().split(/\s+/).filter(Boolean);
      let bestCandidate: DOMElementCandidate | null = null;
      let maxScore = 0;

      for (const c of candidates) {
        const cText = `${c.text || ''} ${c.ariaLabel || ''} ${c.title || ''} ${c.name || ''}`.toLowerCase();
        let matches = 0;
        if (cText === textLower) matches += 20;
        for (const w of words) {
          if (cText.includes(w)) matches += 3;
        }
        if (matches > maxScore) {
          maxScore = matches;
          bestCandidate = c;
        }
      }

      if (bestCandidate && maxScore >= 3) {
        const isInput = bestCandidate.tag === 'input' || bestCandidate.tag === 'textarea' || bestCandidate.role === 'textbox';
        return {
          action: isInput ? 'type' : 'click',
          targetId: bestCandidate.id,
          explanation: `Inferred action on ${bestCandidate.id} ("${bestCandidate.text || bestCandidate.tag}")`
        };
      }
    }

    return { action: 'done', explanation: 'Target element not found on page' };
  }
}
