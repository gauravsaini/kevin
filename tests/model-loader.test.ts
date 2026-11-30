import { test } from 'node:test';
import assert from 'node:assert';

import {
  checkWebGPU,
  isModelLoaded,
  _resetForTest,
  resolveDtypeCandidates,
  parseModelRef,
  SUPPORTED_DECISION_MODELS,
  DEFAULT_DECISION_MODEL
} from '../src/ai/model-loader.js';
import { PipelineHarness } from '../src/testing/agent-harness.js';
import { NanoClient } from '../src/ai/nano-client.js';

test('SUPPORTED_DECISION_MODELS registers receptron/laya-onnx as default and all models', () => {
  assert.strictEqual(DEFAULT_DECISION_MODEL, 'receptron/laya-onnx');
  assert.ok(SUPPORTED_DECISION_MODELS['laya-onnx']);
  assert.strictEqual(SUPPORTED_DECISION_MODELS['laya-onnx'].contract, '/v1/systemone');
  assert.strictEqual(SUPPORTED_DECISION_MODELS['laya-onnx'].id, 'receptron/laya-onnx');
  assert.ok(SUPPORTED_DECISION_MODELS['lfm2.5-350m-onnx']);
  assert.strictEqual(SUPPORTED_DECISION_MODELS['lfm2.5-350m-onnx'].contract, 'constrained-likelihood');
  assert.ok(SUPPORTED_DECISION_MODELS['lfm2.5-rlcd']);
  assert.strictEqual(SUPPORTED_DECISION_MODELS['lfm2.5-rlcd'].contract, 'constrained-likelihood');
  assert.ok(SUPPORTED_DECISION_MODELS['kev-0.6b']);
  assert.strictEqual(SUPPORTED_DECISION_MODELS['kev-0.6b'].contract, '/v1/systemone');
});

test('checkWebGPU returns unavailable in Node.js environment', async () => {
  const result = await checkWebGPU();
  assert.strictEqual(result.available, false);
  assert.ok(result.reason?.includes('WebGPU'));
});

test('checkWebGPU handles mock navigator.gpu successfully', async () => {
  if (!globalThis.navigator) {
    (globalThis as any).navigator = {};
  }
  const nav = (globalThis as any).navigator;
  const origDesc = Object.getOwnPropertyDescriptor(nav, 'gpu');
  try {
    Object.defineProperty(nav, 'gpu', {
      value: {
        requestAdapter: async () => ({
          name: 'Apple M-series GPU',
          features: new Set(['shader-f16'])
        })
      },
      configurable: true,
      writable: true
    });

    const result = await checkWebGPU();
    assert.strictEqual(result.available, true);
  } finally {
    if (origDesc) {
      Object.defineProperty(nav, 'gpu', origDesc);
    } else {
      try {
        delete nav.gpu;
      } catch {
        nav.gpu = undefined;
      }
    }
  }
});

test('isModelLoaded returns false before any load and updates after reset', () => {
  _resetForTest();
  assert.strictEqual(isModelLoaded(), false);
});

test("resolveDtypeCandidates('auto') never tries fp16 (banned dtype)", () => {
  // Node order (no window/document): fp32 first, then q8, then q4.
  const node = resolveDtypeCandidates('auto');
  assert.ok(!node.includes('fp16'), `auto must not try fp16, got [${node.join(', ')}]`);
  assert.deepStrictEqual(node, ['fp32', 'q8', 'q4']);
  assert.deepStrictEqual(resolveDtypeCandidates(undefined), ['fp32', 'q8', 'q4']);
  assert.deepStrictEqual(resolveDtypeCandidates('q4'), ['q4']);
  // An explicit fp16 falls back to fp32 (banned dtype) — it never runs.
  assert.deepStrictEqual(resolveDtypeCandidates('fp16'), ['fp32']);
});

test("resolveDtypeCandidates('fp16') falls back to fp32, other explicit dtypes pass through", () => {
  // Explicit fp16 must never run: case-insensitive, always fp32.
  assert.deepStrictEqual(resolveDtypeCandidates('fp16'), ['fp32']);
  assert.deepStrictEqual(resolveDtypeCandidates('FP16'), ['fp32']);
  assert.deepStrictEqual(resolveDtypeCandidates('Fp16'), ['fp32']);
  // No 'fp16' anywhere in any resolved list.
  for (const d of ['auto', undefined, 'fp16', 'FP16', 'fp32', 'q8', 'q4']) {
    assert.ok(!resolveDtypeCandidates(d).includes('fp16'), `fp16 leaked for ${String(d)}`);
  }
  // Other explicit dtypes are untouched.
  assert.deepStrictEqual(resolveDtypeCandidates('fp32'), ['fp32']);
  assert.deepStrictEqual(resolveDtypeCandidates('q8'), ['q8']);
  assert.deepStrictEqual(resolveDtypeCandidates('q4'), ['q4']);
});

test("resolveDtypeCandidates trims input and bans the fp16 dtype family (P2-4)", () => {
  // Whitespace must not smuggle a banned dtype through as a literal.
  assert.deepStrictEqual(resolveDtypeCandidates(' fp16 '), ['fp32']);
  assert.deepStrictEqual(resolveDtypeCandidates(' fp32 '), ['fp32']);
  assert.deepStrictEqual(resolveDtypeCandidates(' q8 '), ['q8']);
  assert.deepStrictEqual(resolveDtypeCandidates(' auto '), ['fp32', 'q8', 'q4']);
  // fp16-derived transformers.js dtypes never run either.
  for (const d of ['float16', 'FLOAT16', 'q4f16', 'q2f16', 'q1f16', ' float16 ']) {
    assert.deepStrictEqual(resolveDtypeCandidates(d), ['fp32'], `${d} must fall back to fp32`);
  }
});

test("resolveDtypeCandidates('auto') never tries fp16 in the browser order", () => {
  const g = globalThis as any;
  const prevWindow = g.window;
  const prevDocument = g.document;
  try {
    g.window = { document: {} };
    const browser = resolveDtypeCandidates('auto');
    assert.ok(!browser.includes('fp16'), `auto must not try fp16, got [${browser.join(', ')}]`);
    assert.deepStrictEqual(browser, ['q4', 'q8', 'fp32']);
  } finally {
    if (prevWindow === undefined) delete g.window;
    else g.window = prevWindow;
    if (prevDocument === undefined) delete g.document;
    else g.document = prevDocument;
  }
});

test('parseModelRef pins the gate-verified bge-small revision + dtype unless explicit', () => {
  // Env must not leak into this test: save + clear the model env vars.
  const saved: Record<string, string | undefined> = {};
  for (const k of ['KEVIN_MODEL', 'KEVIN_REVISION', 'KEVIN_DTYPE', 'KEVIN_TASK', 'KEVIN_DEVICE']) {
    saved[k] = process.env[k];
    delete process.env[k];
  }
  try {
    // Bare id resolves to exactly the Gate v3 configuration.
    const pinned = parseModelRef('Xenova/bge-small-en-v1.5');
    assert.strictEqual(pinned.revision, 'ea104dacec62c0de699686887e3f920caeb4f3e3');
    assert.strictEqual(pinned.dtype, 'q8');
    // Bare registry key resolves the same way.
    const pinnedKey = parseModelRef('bge-small-en-v1.5');
    assert.strictEqual(pinnedKey.id, 'Xenova/bge-small-en-v1.5');
    assert.strictEqual(pinnedKey.revision, 'ea104dacec62c0de699686887e3f920caeb4f3e3');
    assert.strictEqual(pinnedKey.dtype, 'q8');
    // Explicit values win over the pin (string segments).
    const explicit = parseModelRef('Xenova/bge-small-en-v1.5:main#fp32@cpu');
    assert.strictEqual(explicit.revision, 'main');
    assert.strictEqual(explicit.dtype, 'fp32');
    // Explicit values win over the pin (object fields).
    const explicitObj = parseModelRef({ id: 'Xenova/bge-small-en-v1.5', revision: 'main', dtype: 'fp32' });
    assert.strictEqual(explicitObj.revision, 'main');
    assert.strictEqual(explicitObj.dtype, 'fp32');
    // Explicit defaults win over the pin too.
    const explicitDefaults = parseModelRef('Xenova/bge-small-en-v1.5', { revision: 'main', dtype: 'fp32' });
    assert.strictEqual(explicitDefaults.revision, 'main');
    assert.strictEqual(explicitDefaults.dtype, 'fp32');
    // Unpinned models are unaffected.
    const laya = parseModelRef('receptron/laya-onnx');
    assert.strictEqual(laya.revision, 'main');
    assert.strictEqual(laya.dtype, 'auto');
  } finally {
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete process.env[k];
      else process.env[k] = v;
    }
  }
});

test("parseModelRef treats dtype 'auto' as non-explicit, so the bge-small q8 pin still applies (P1-1)", () => {
  // 'auto' means "no preference", not an explicit dtype: a bare 'auto'
  // in defaults, env, '#auto', or { dtype: 'auto' } must not defeat the
  // gate-pinned q8 — otherwise the daemon INFER path silently downloads
  // remote fp32 weights when the local bundle is q8-only.
  const saved: Record<string, string | undefined> = {};
  for (const k of ['KEVIN_MODEL', 'KEVIN_REVISION', 'KEVIN_DTYPE', 'KEVIN_TASK', 'KEVIN_DEVICE']) {
    saved[k] = process.env[k];
    delete process.env[k];
  }
  try {
    assert.strictEqual(parseModelRef('Xenova/bge-small-en-v1.5', { dtype: 'auto' }).dtype, 'q8');
    assert.strictEqual(parseModelRef({ id: 'Xenova/bge-small-en-v1.5', dtype: 'auto' }).dtype, 'q8');
    assert.strictEqual(parseModelRef('Xenova/bge-small-en-v1.5#auto').dtype, 'q8');
    assert.strictEqual(parseModelRef('Xenova/bge-small-en-v1.5#AUTO').dtype, 'q8');
    process.env.KEVIN_DTYPE = 'auto';
    assert.strictEqual(parseModelRef('Xenova/bge-small-en-v1.5').dtype, 'q8');
    delete process.env.KEVIN_DTYPE;
    // A concrete dtype still wins over the pin, and the revision pin
    // still applies when only the dtype was made explicit.
    const explicit = parseModelRef('Xenova/bge-small-en-v1.5', { dtype: 'fp32' });
    assert.strictEqual(explicit.dtype, 'fp32');
    assert.strictEqual(explicit.revision, 'ea104dacec62c0de699686887e3f920caeb4f3e3');
    assert.strictEqual(parseModelRef('Xenova/bge-small-en-v1.5#q4').dtype, 'q4');
  } finally {
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete process.env[k];
      else process.env[k] = v;
    }
  }
});

test('PipelineHarness leverages jaredpalmer/kev-0.6b decision model with WebGPU metadata', async () => {
  const mockSnapshot = {
    url: 'https://huggingface.co/jaredpalmer/kev-0.6b',
    title: 'Kev 0.6B Decision Model',
    elements: [
      { id: 'btn-readme', role: 'tab', text: 'Model card' },
      { id: 'btn-files', role: 'tab', text: 'Files' }
    ]
  };

  const mockKevWebGpuModel = {
    id: 'jaredpalmer/kev-0.6b',
    family: 'kev',
    baseModel: 'Qwen/Qwen3-0.6B-Base',
    contract: '/v1/systemone',
    device: 'webgpu',
    dtype: 'q4'
  };

  let capturedDecision: any = null;

  const harness = new PipelineHarness({
    initialSnapshot: mockSnapshot,
    model: mockKevWebGpuModel,
    onDecision: ({ answers, action }: any) => {
      capturedDecision = { answers, action };
    }
  });

  const trace = await harness.run('click Files tab');

  assert.strictEqual(trace.success, true);
  assert.strictEqual(trace.modelLoaded, true);
  assert.strictEqual(trace.payloads.length, 1);
  assert.strictEqual(trace.payloads[0].action, 'click');
  assert.strictEqual(trace.payloads[0].targetId, 'btn-files');

  // Verify Kev /v1/systemone answers & confidence were produced
  assert.ok(capturedDecision);
  assert.strictEqual(capturedDecision.answers.actionType.choice, 'click');
  assert.ok(capturedDecision.answers.actionType.confidence > 0);
  assert.strictEqual(capturedDecision.answers.targetElement.choice, 'btn-files');
});

test('PipelineHarness leverages notnotsamuel/LFM2.5-350M-RLCD decision model', async () => {
  const mockSnapshot = {
    url: 'https://huggingface.co/notnotsamuel/LFM2.5-350M-RLCD',
    title: 'LFM2.5 RLCD Decision Engine',
    elements: [
      { id: 'btn-benchmark', role: 'button', text: 'View Benchmark Report' }
    ]
  };

  const mockRlcdModel = {
    id: 'notnotsamuel/LFM2.5-350M-RLCD',
    family: 'rlcd',
    baseModel: 'LiquidAI/LFM2.5-350M',
    contract: 'constrained-likelihood',
    device: 'webgpu',
    dtype: 'q4'
  };

  const harness = new PipelineHarness({
    initialSnapshot: mockSnapshot,
    model: mockRlcdModel
  });

  const { passed, trace, errors } = await harness.verify('click View Benchmark Report', {
    actions: [{ action: 'click', targetId: 'btn-benchmark' }]
  });

  assert.strictEqual(passed, true, errors.join(', '));
  assert.strictEqual(trace.modelLoaded, true);
  assert.strictEqual(trace.payloads[0].targetId, 'btn-benchmark');
});

test('PipelineHarness leverages NanoClient decision mode for complex workflow', async () => {
  const mockSnapshot = {
    url: 'https://docs.local',
    title: 'Documentation',
    elements: [
      { id: 'search-input', role: 'searchbox', text: 'Search docs', tag: 'input', type: 'search' },
      { id: 'link-guide', role: 'link', text: 'Getting Started Guide', tag: 'a' }
    ]
  };

  const client = new NanoClient({ mode: 'decision' });
  const harness = new PipelineHarness({
    initialSnapshot: mockSnapshot,
    nanoClient: client
  });

  const { passed, trace, errors } = await harness.verify('search for WebGPU', {
    decomposed: ['search for WebGPU'],
    actions: [
      { action: 'type', targetId: 'search-input', text: 'WebGPU' }
    ]
  });

  assert.strictEqual(passed, true, errors.join(', '));
  assert.strictEqual(trace.steps[0].action.pressEnter, true);
});

test('PipelineHarness leverages onnx-community/LFM2.5-350M-ONNX decision model', async () => {
  const mockSnapshot = {
    url: 'https://huggingface.co/onnx-community/LFM2.5-350M-ONNX',
    title: 'LFM2.5 350M ONNX WebGPU Model',
    elements: [
      { id: 'btn-tree', role: 'tab', text: 'Files tab' }
    ]
  };

  const mockOnnxModel = {
    id: 'onnx-community/LFM2.5-350M-ONNX',
    family: 'rlcd-decision',
    baseModel: 'LiquidAI/LFM2.5-350M',
    contract: 'constrained-likelihood',
    device: 'webgpu',
    dtype: 'q4'
  };

  const harness = new PipelineHarness({
    initialSnapshot: mockSnapshot,
    model: mockOnnxModel
  });

  const { passed, trace, errors } = await harness.verify('click Files tab', {
    actions: [{ action: 'click', targetId: 'btn-tree' }]
  });

  assert.strictEqual(passed, true, errors.join(', '));
  assert.strictEqual(trace.modelLoaded, true);
  assert.strictEqual(trace.payloads[0].targetId, 'btn-tree');
  assert.strictEqual(trace.steps[0].decisionTelemetry.model, 'onnx-community/LFM2.5-350M-ONNX');
  assert.strictEqual(trace.steps[0].decisionTelemetry.contract, 'constrained-likelihood');
});

test('PipelineHarness leverages receptron/laya-onnx decision model', async () => {
  const mockSnapshot = {
    url: 'https://huggingface.co/receptron/laya-onnx',
    title: 'Laya ONNX Model',
    elements: [
      { id: 'btn-explore', role: 'button', text: 'Explore Architecture' }
    ]
  };

  const mockLayaModel = {
    id: 'receptron/laya-onnx',
    family: 'laya',
    baseModel: 'convaiinnovations/laya',
    contract: '/v1/systemone',
    device: 'webgpu',
    dtype: 'fp32'
  };

  const harness = new PipelineHarness({
    initialSnapshot: mockSnapshot,
    model: mockLayaModel
  });

  const { passed, trace, errors } = await harness.verify('click Explore Architecture', {
    actions: [{ action: 'click', targetId: 'btn-explore' }]
  });

  assert.strictEqual(passed, true, errors.join(', '));
  assert.strictEqual(trace.modelLoaded, true);
  assert.strictEqual(trace.payloads[0].targetId, 'btn-explore');
  assert.strictEqual(trace.steps[0].decisionTelemetry.model, 'receptron/laya-onnx');
  assert.strictEqual(trace.steps[0].decisionTelemetry.family, 'laya');
  assert.strictEqual(trace.steps[0].decisionTelemetry.contract, '/v1/systemone');
});
