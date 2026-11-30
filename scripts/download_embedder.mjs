#!/usr/bin/env node
/**
 * download_embedder.mjs — Phase 1 (DESIGN-HEAD.md §2.7, OQ-5).
 *
 * Downloads the PINNED revision of the primary embedder
 * (Xenova/bge-small-en-v1.5, dtype q8) via HF GETs only, verifies SHA-256,
 * and lays files out exactly where @huggingface/transformers 4.3.0 looks
 * for local models:
 *
 *   localPath = pathJoin(env.localModelPath, modelId, filename)
 *   (transformers.node.mjs: buildResourcePaths)
 *
 * Kevin's loader sets env.localModelPath = the registry localBundle, so
 * the bundle lives at models/Xenova/bge-small-en-v1.5/ with localBundle
 * "models" (see Deviation D1 in the Phase 1 report: DESIGN-HEAD.md §2.7
 * assumed files directly under models/bge-small-en-v1.5/, but the loader
 * source appends the model id — the layout here is what the loader reads).
 *
 * Verification: the HF tree API at the pinned revision reports an LFS
 * oid (SHA-256 of file content) for LFS-tracked files; downloaded bytes
 * must match it. Non-LFS files are fetched at the pinned revision via
 * the resolve URL and their SHA-256 is recorded. An existing file whose
 * bytes differ is NEVER overwritten unless --force is passed.
 *
 * Run from the repo root, on the box dev clone only. ~35 MB total.
 */
import { createHash } from 'node:crypto';
import { createWriteStream } from 'node:fs';
import { mkdir, readFile, rename, rm, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const MODEL_ID = 'Xenova/bge-small-en-v1.5';
export const REVISION = 'ea104dacec62c0de699686887e3f920caeb4f3e3';
export const BUNDLE_DIR = path.join('models', 'Xenova', 'bge-small-en-v1.5');

// Files transformers.js requests for a feature-extraction q8 pipeline.
// (Confirmed against the installed transformers 4.3.0 + smoke run; the
// smoke run must show no "Unable to load from local path" warnings.)
export const FILES = [
  'config.json',
  'tokenizer.json',
  'tokenizer_config.json',
  'special_tokens_map.json',
  'vocab.txt',
  'onnx/model_quantized.onnx',
];

const HF = 'https://huggingface.co';

async function sha256File(filePath) {
  const hash = createHash('sha256');
  const data = await readFile(filePath);
  hash.update(data);
  return hash.digest('hex');
}

async function fetchTree(revision) {
  const url = `${HF}/api/models/${MODEL_ID}/tree/${revision}?recursive=true`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`tree API ${res.status} for ${url}`);
  const entries = await res.json();
  const byPath = new Map();
  for (const e of entries) {
    if (e?.type === 'file') byPath.set(e.path, e);
  }
  return byPath;
}

async function downloadToTemp(url, tmpPath) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`download ${res.status} for ${url}`);
  if (!res.body) throw new Error(`empty body for ${url}`);
  await new Promise((resolve, reject) => {
    const ws = createWriteStream(tmpPath);
    // @ts-ignore — Node fetch body is a web ReadableStream; pipe via reader
    const reader = res.body.getReader();
    const pump = async () => {
      try {
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          if (!ws.write(value)) await new Promise((r) => ws.once('drain', r));
        }
        ws.end(resolve);
      } catch (err) {
        reject(err);
      }
    };
    ws.on('error', reject);
    pump();
  });
  const { size } = await stat(tmpPath);
  return size;
}

async function main() {
  const force = process.argv.includes('--force');
  const repoRoot = path.dirname(fileURLToPath(import.meta.url));
  const root = path.resolve(repoRoot, '..');
  process.chdir(root);
  const pkg = JSON.parse(await readFile(path.join(root, 'package.json'), 'utf8'));
  if (pkg?.name !== '@gauravsaini/kevin') {
    throw new Error('must run from the kevin repo root');
  }

  const tree = await fetchTree(REVISION);
  const bundleDir = path.join(root, BUNDLE_DIR);
  await mkdir(path.join(bundleDir, 'onnx'), { recursive: true });
  const tmpDir = path.join(bundleDir, '.download-tmp');
  await mkdir(tmpDir, { recursive: true });

  const manifestFiles = [];
  let totalBytes = 0;
  try {
    for (const rel of FILES) {
      const entry = tree.get(rel);
      if (!entry) throw new Error(`file ${rel} not present in tree at ${REVISION}`);
      const expectedSha = entry?.lfs?.oid || null;
      const expectedSize = entry?.size ?? null;
      const dest = path.join(bundleDir, rel);
      const tmp = path.join(tmpDir, rel.replaceAll('/', '_'));
      const url = `${HF}/${MODEL_ID}/resolve/${REVISION}/${rel}`;
      const size = await downloadToTemp(url, tmp);
      if (expectedSize !== null && size !== expectedSize) {
        throw new Error(`size mismatch for ${rel}: got ${size}, tree says ${expectedSize}`);
      }
      const sha256 = await sha256File(tmp);
      if (expectedSha && sha256 !== expectedSha) {
        throw new Error(`SHA-256 mismatch for ${rel}: got ${sha256}, expected ${expectedSha}`);
      }
      let action = 'downloaded';
      try {
        const existingSha = await sha256File(dest);
        if (existingSha === sha256) {
          action = 'already-present';
        } else if (!force) {
          throw new Error(
            `refusing to overwrite mismatching existing file ${dest} (existing ${existingSha}, downloaded ${sha256}); re-run with --force`
          );
        } else {
          action = 'overwritten(--force)';
        }
      } catch (err) {
        if (err && err.code !== 'ENOENT') throw err;
      }
      if (action !== 'already-present') {
        await mkdir(path.dirname(dest), { recursive: true });
        await rename(tmp, dest);
      }
      totalBytes += size;
      manifestFiles.push({
        path: rel,
        size,
        sha256,
        verifiedAgainstLfsOid: Boolean(expectedSha),
      });
      console.log(`${action} ${rel} (${size} bytes, sha256 ${sha256.slice(0, 16)}…)`);
    }
  } finally {
    await rm(tmpDir, { recursive: true, force: true });
  }

  const manifest = {
    modelId: MODEL_ID,
    revision: REVISION,
    dtype: 'q8',
    bundleDir: BUNDLE_DIR,
    downloadedAt: new Date().toISOString(),
    totalBytes,
    files: manifestFiles,
  };
  await import('node:fs/promises').then(({ writeFile }) =>
    writeFile(path.join(bundleDir, 'sha256-manifest.json'), JSON.stringify(manifest, null, 2) + '\n', 'utf8')
  );
  console.log(`manifest: ${path.join(BUNDLE_DIR, 'sha256-manifest.json')} (${totalBytes} bytes total)`);
}

const invoked = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (invoked) {
  main().catch((err) => {
    console.error(err?.stack || err);
    process.exit(1);
  });
}
