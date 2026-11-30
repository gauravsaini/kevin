#!/usr/bin/env python3
"""Train the Kevin decision head on frozen embeddings (DESIGN 2.2/2.5/2.7).

PHASE-1 LEGACY (expert review 30 Nov 2026, P2-4): this script trains the
Phase 1 head into models/kevin-head-v1/ from Phase 1 data/dataset.jsonl.
It does NOT implement the Gate Spec v3 tie-break rule and must NOT be
reused for a v4 / head_v2 training run without updating the recipe (seed
selection, tie-break, out-dir) first. The shipped head_v2 (seed 7,
models/kevin-head-v2/) was produced by the bge-small-shortcut path, not
by this script; this file is kept for provenance only.

Locked recipe (DESIGN 2.5; train_log.json records every value):
  frozen q8 embeddings (Node canonical call, precomputed by L3), 3 seeds
  (42, 1, 7), median-dev ships, AdamW lr 1e-3 / betas (0.9, 0.999) /
  wd 1e-4, cosine decay to 10% with 10% linear warmup, grad clip 1.0,
  dropout 0.1 on both head hidden layers (train only), batch 32,
  max 40 epochs, early stop patience 6 on dev candidate top-1
  (min-delta 0.002, restore best), class weights 1/sqrt(freq) mean-1
  normalized on TRAIN only, L = L_cand + 0.5 * L_action.

M1 - NO TEST DATA (parent-reviewed gate; read this before touching data
loading): this script never opens the sealed test file and never uses a
test-split entry. Enforcement, in code:
  * load_rows() reads the split manifest (data/splits.json) FIRST and
    streams data/dataset.jsonl, skipping every row whose split is 'test'
    before any field beyond example_id is used; it asserts the kept set
    is disjoint from the test set and logs the skipped count.
  * load_embeddings() slices the frozen store ONLY for kept example_ids
    and asserts no test entry offset is touched (test entries are
    dropped from the entry map before any slicing).
  * The sealed test file path appears nowhere in this file (grep-verified
    at review time); the manifest's test_file field is never read.
  * The full-file SHA-256 of data/dataset.jsonl recorded in head.json is
    a provenance binding only (DESIGN 2.7 requires it). Hashing bytes is
    not reading test entries: no test entry influences any tensor, loss,
    selection, or temperature in this script.
  * Temperatures, seed selection, and early stopping use DEV ONLY.

D-L4-1 - feature `count` convention (DESIGN 2.3 f15 leaves "candidate
count" open): count is the number of EMBEDDED candidates for the example
(len(cand_offsets), i.e. min(20, n_elements)), matching the design's N in
section 2.2. L5 MUST mirror this at inference: buildCandidateFeatures is
called with count = number of embedded candidates, index = position in
the embedded list. If L5 uses the full snapshot count instead, f15
differs on every >20-element snapshot (321 rows) and train/serve parity
breaks silently.

Locked defaults used without a tuning round (recorded in the L4 report):
  lambda_action 0.5 (DESIGN allows one dev round over {0.3, 0.5, 1.0};
  with 90 target-bearing dev examples a <2pp grid difference is noise, so the
  locked default stands), alpha 0.7 (DESIGN 2.6 default; alpha tuning
  needs the TS heuristic blend and is L6's eval-stage job), mean pooling
  (M2 ablation SKIP, justified in the L4 report).

Outputs (untracked, git-ignored, never committed - see .gitignore D3):
  models/kevin-head-v1/head_fp32.onnx, head_q8.onnx, head.json,
  train_log.json, p3_report.json, p3_fixtures.npz
Run (paths anchor at the repo root, invocation directory independent):
  /mnt/sdc3/muse/.venvs/kevin-head/bin/python scripts/train_decision_head.py [--smoke] [--out-dir DIR]
"""

import sys

sys.dont_write_bytecode = True  # keep the tree clean: importing head_features must not create scripts/__pycache__

import argparse
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- paths (anchored at the repo root: parent of this script's directory) ---
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from head_features import build_candidate_features  # noqa: E402  (P1-verified port; no embedding code)

EMBEDDER_ID = "Xenova/bge-small-en-v1.5"
EMBEDDER_REVISION = "ea104dacec62c0de699686887e3f920caeb4f3e3"
EMBEDDINGS_DIR = REPO_ROOT / "data" / "embeddings" / "bge-small-en-v1.5-ea104da"
EMBEDDER_ONNX = REPO_ROOT / "models" / "Xenova" / "bge-small-en-v1.5" / "onnx" / "model_quantized.onnx"
DATASET_PATH = REPO_ROOT / "data" / "dataset.jsonl"
SPLITS_PATH = REPO_ROOT / "data" / "splits.json"
DECISION_MODEL_TS = REPO_ROOT / "packages" / "core" / "ai" / "decision-model.ts"
DIM = 384
MAX_CANDIDATES = 20
TARGET_BEARING = frozenset({"click", "type", "hover", "press_key"})

# Locked recipe (DESIGN 2.5).
SEEDS = (42, 1, 7)
LR = 1e-3
BETAS = (0.9, 0.999)
WEIGHT_DECAY = 1e-4
BATCH = 32
DROPOUT = 0.1
LAMBDA_ACTION = 0.5
MAX_EPOCHS = 40
PATIENCE = 6
MIN_DELTA = 0.002
COSINE_FLOOR_FRAC = 0.1
WARMUP_FRAC = 0.1
CLIP = 1.0
ALPHA = 0.7
TEMP_GRID = [0.25 + 0.05 * k for k in range(76)]  # 0.25 .. 4.00 step 0.05
PARAM_COUNT = 72458
ONNX_OP_ALLOWLIST = {
    "MatMul", "Add", "Relu", "Mul", "Sub", "Abs", "Div", "Sqrt",
    "ReduceMean", "ReduceSum", "Concat", "Reshape", "Unsqueeze",
    "Squeeze", "Expand", "Cast", "Transpose", "Gather", "Shape",
    "Constant", "Identity", "Slice", "Neg", "Clip",
}


def fail(message):
    raise SystemExit("FAIL: " + message)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_action_order():
    """Parse ACTION_SIGNALS key order from the code (DESIGN 2.1: the
    training label map follows the CODE order). Same regex the L4
    manifest oracle uses, so head.json matches by construction."""
    text = DECISION_MODEL_TS.read_text(encoding="utf-8")
    m = re.search(r"const ACTION_SIGNALS[^=]*=\s*\{([\s\S]*?)\n\};", text)
    if not m:
        fail("ACTION_SIGNALS literal not found in decision-model.ts")
    keys = re.findall(r"^\s{2}(\w+):", m.group(1), flags=re.M)
    if len(keys) != 9:
        fail(f"ACTION_SIGNALS keys parsed: {len(keys)}, expected 9")
    return keys


def _linear_params(out_features, in_features):
    """Weight + bias with EXACTLY nn.Linear's default init (kaiming
    uniform, a=sqrt(5); bias uniform +/-1/sqrt(fan_in)). The graph uses
    explicit MatMul + Add instead of nn.Linear because the TorchScript
    ONNX exporter maps nn.Linear to Gemm, which is NOT on the DESIGN 2.7
    op allowlist (MatMul + Add are). Same math, same params, same init."""
    weight = nn.Parameter(torch.empty(out_features, in_features))
    bias = nn.Parameter(torch.empty(out_features))
    nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
    bound = 1.0 / math.sqrt(in_features)
    nn.init.uniform_(bias, -bound, bound)
    return weight, bias


def _linear(x, weight, bias):
    return torch.matmul(x, weight.t()) + bias


class DecisionHead(nn.Module):
    """DESIGN 2.2 architecture, exactly 72,458 parameters.

    Two scalar buffers (eps, mask_fill) become ONNX initializers, so the
    exported graph carries 72,460 initializer elements: within the
    [CONTRACT] slack of 72458-72460. No other scalar constants appear as
    tensor expressions in forward(); all other literals are op attributes
    or Constant nodes, which the L4 export oracle does not count.
    """

    def __init__(self):
        super().__init__()
        self.proj_w, self.proj_b = _linear_params(96, DIM)
        self.act_hidden_w, self.act_hidden_b = _linear_params(48, 192)
        self.act_out_w, self.act_out_b = _linear_params(9, 48)
        self.cand_hidden_w, self.cand_hidden_b = _linear_params(64, 401)
        self.cand_out_w, self.cand_out_b = _linear_params(1, 64)
        self.dropout = nn.Dropout(DROPOUT)
        self.register_buffer("eps", torch.tensor(1e-8))
        self.register_buffer("mask_fill", torch.tensor(-1e9))

    def forward(self, goal_emb, cand_embs, feats, mask):
        # goal_emb [B,384], cand_embs [B,N,384], feats [B,N,16], mask [B,N].
        g = F.relu(_linear(goal_emb, self.proj_w, self.proj_b))  # [B,96]
        c = F.relu(_linear(cand_embs, self.proj_w, self.proj_b))  # [B,N,96]
        # Mask-aware mean over real candidates only; an all-masked row
        # yields zeros(96) (numerator 0, denominator eps).
        denom = mask.sum(dim=1, keepdim=True) + self.eps  # [B,1]
        cmean = (c * mask.unsqueeze(-1)).sum(dim=1) / denom  # [B,96]
        a = torch.cat([g, cmean], dim=-1)  # [B,192]
        a = F.relu(_linear(a, self.act_hidden_w, self.act_hidden_b))
        if self.training:  # branch resolves statically at export: no Dropout op in-graph
            a = self.dropout(a)
        action_logits = _linear(a, self.act_out_w, self.act_out_b)  # [B,9]
        # Cosine computed IN-GRAPH from the raw embeddings (no
        # normalisation assumption inside the graph).
        dot = (goal_emb.unsqueeze(1) * cand_embs).sum(dim=-1)  # [B,N]
        gn = torch.sqrt((goal_emb * goal_emb).sum(dim=-1, keepdim=True))  # [B,1]
        cn = torch.sqrt((cand_embs * cand_embs).sum(dim=-1))  # [B,N]
        cos = dot / (gn * cn + self.eps)  # [B,N]
        gexp = g.unsqueeze(1).expand_as(c)  # [B,N,96]
        x = torch.cat(
            [gexp, c, gexp * c, torch.abs(gexp - c), cos.unsqueeze(-1), feats],
            dim=-1,
        )  # [B,N,401]
        h = F.relu(_linear(x, self.cand_hidden_w, self.cand_hidden_b))
        if self.training:  # branch resolves statically at export: no Dropout op in-graph
            h = self.dropout(h)
        cand_logits = _linear(h, self.cand_out_w, self.cand_out_b).squeeze(-1)  # [B,N]
        cand_logits = cand_logits + (1.0 - mask) * self.mask_fill
        return cand_logits, action_logits


def param_count(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- data ---

def load_split_map():
    manifest = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    if manifest.get("seed") != 42:
        fail(f"splits manifest seed {manifest.get('seed')}, expected 42")
    return manifest["splits"], manifest.get("counts", {})


def load_rows(split_map):
    """Stream dataset.jsonl; keep train/dev only (M1 enforcement).

    Every row whose manifest split is 'test' is skipped by example_id
    before any other field is used. Returns (train_rows, dev_rows,
    n_skipped_test). Asserts the kept set is disjoint from the test set.
    """
    train_rows, dev_rows = [], []
    n_skipped = 0
    kept_ids = set()
    with DATASET_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            eid = row["example_id"]
            split = split_map.get(eid)
            if split is None:
                fail(f"example {eid} missing from splits manifest")
            if split == "test":
                n_skipped += 1
                continue
            if split == "train":
                train_rows.append(row)
            elif split == "dev":
                dev_rows.append(row)
            else:
                fail(f"example {eid} has unknown split {split!r}")
            kept_ids.add(eid)
            if row.get("split") not in (None, split):
                fail(f"example {eid}: row split {row.get('split')!r} != manifest {split!r}")
    test_ids = {eid for eid, s in split_map.items() if s == "test"}
    if kept_ids & test_ids:
        fail("M1 VIOLATION: test example_ids present in kept set")
    return train_rows, dev_rows, n_skipped


def load_embeddings(kept_ids):
    """Load the frozen store; build an entry map for kept ids ONLY.

    Test entries are dropped here, before any slicing, so no test offset
    is ever touched (M1). Offsets are float32-element offsets."""
    index = json.loads((EMBEDDINGS_DIR / "index.json").read_text(encoding="utf-8"))
    if index["embedder_id"] != EMBEDDER_ID or index["revision"] != EMBEDDER_REVISION:
        fail("embeddings index is not the pinned embedder/revision")
    if (
        index["dtype"] != "q8"
        or index["pooling"] != "mean"
        or index["normalize"] is not True
        or index["dim"] != DIM
    ):
        fail(f"embeddings index mismatch: {index}")
    store_name = index.get("file")
    if not store_name:
        fail("embeddings index lacks the 'file' field naming the store")
    store = np.fromfile(EMBEDDINGS_DIR / store_name, dtype="<f4")
    if store.size % DIM != 0:
        fail("embeddings store size is not a multiple of dim")
    store = store.reshape(-1, DIM)
    entries = {}
    for entry in index["entries"]:
        if entry["example_id"] in kept_ids:
            entries[entry["example_id"]] = entry
    missing = kept_ids - set(entries)
    if missing:
        fail(f"{len(missing)} kept examples lack embeddings entries")
    return store, entries


def build_examples(rows, store, entries, action_index):
    """Assemble per-example tensors. cand_offsets[i] addresses elements[i]
    (prepare script order: first 20 in elements order). Features use the
    P1-verified port with count = number of embedded candidates (D-L4-1).
    rankable = target-bearing AND gold present among embedded candidates.
    """
    examples = []
    n_beyond_cap = 0
    n_non_target = 0
    for row in rows:
        eid = row["example_id"]
        entry = entries[eid]
        elements = row["elements"]
        n = len(entry["cand_offsets"])
        if n != min(MAX_CANDIDATES, len(elements)):
            fail(f"{eid}: cand_offsets {n} != min(20, elements {len(elements)})")
        if n < 1:
            fail(f"{eid}: no embedded candidates")
        goal_emb = store[entry["goal_offset"] // DIM]
        cand_embs = np.stack([store[off // DIM] for off in entry["cand_offsets"]])
        goal = row["goal"]
        feats = np.array(
            [build_candidate_features(elements[i], goal, i, n) for i in range(n)],
            dtype=np.float32,
        )
        gold_action = action_index[row["gold_action"]]
        gold_idx = -1
        target_id = row["gold_target_id"]
        if target_id is not None:
            for i in range(n):
                if elements[i]["id"] == target_id:
                    gold_idx = i
                    break
            if gold_idx < 0:
                n_beyond_cap += 1
        if row["gold_action"] not in TARGET_BEARING:
            n_non_target += 1
        rankable = row["gold_action"] in TARGET_BEARING and gold_idx >= 0
        examples.append(
            {
                "example_id": eid,
                "goal_emb": np.ascontiguousarray(goal_emb, dtype=np.float32),
                "cand_embs": np.ascontiguousarray(cand_embs, dtype=np.float32),
                "feats": feats,
                "gold_action": gold_action,
                "gold_cand": gold_idx if gold_idx >= 0 else 0,
                "rankable": rankable,
            }
        )
    return examples, n_beyond_cap, n_non_target


def make_batches(examples, batch_size, generator=None, shuffle=True):
    if shuffle:
        order = torch.randperm(len(examples), generator=generator).tolist()
    else:
        order = list(range(len(examples)))
    batches = []
    for start in range(0, len(order), batch_size):
        chunk = [examples[i] for i in order[start : start + batch_size]]
        # Pad every batch to the full MAX_CANDIDATES width (not the batch
        # max): downstream code concatenates per-batch logits (temperature
        # fit, P3 ORT comparison), which requires uniform shapes. The mask
        # + in-graph -1e9 fill make padding positions inert.
        n_max = MAX_CANDIDATES
        b = len(chunk)
        goal = np.stack([ex["goal_emb"] for ex in chunk])
        cand = np.zeros((b, n_max, DIM), dtype=np.float32)
        feats = np.zeros((b, n_max, 16), dtype=np.float32)
        mask = np.zeros((b, n_max), dtype=np.float32)
        for j, ex in enumerate(chunk):
            n = ex["cand_embs"].shape[0]
            cand[j, :n] = ex["cand_embs"]
            feats[j, :n] = ex["feats"]
            mask[j, :n] = 1.0
        batches.append(
            {
                "goal_emb": torch.from_numpy(goal),
                "cand_embs": torch.from_numpy(cand),
                "feats": torch.from_numpy(feats),
                "mask": torch.from_numpy(mask),
                "gold_action": torch.tensor([ex["gold_action"] for ex in chunk], dtype=torch.long),
                "gold_cand": torch.tensor([ex["gold_cand"] for ex in chunk], dtype=torch.long),
                "cand_weight": torch.tensor(
                    [1.0 if ex["rankable"] else 0.0 for ex in chunk], dtype=torch.float32
                ),
            }
        )
    return batches


def train_class_weights(train_rows, action_index):
    """w_k = 1/sqrt(freq_k), normalised to mean 1, TRAIN ONLY."""
    freq = np.zeros(9, dtype=np.float64)
    for row in train_rows:
        freq[action_index[row["gold_action"]]] += 1
    if (freq == 0).any():
        fail(f"train split misses actions: {freq.tolist()}")
    w = 1.0 / np.sqrt(freq)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32), w.tolist()


# ------------------------------------------------------------- training ---

def lr_at(step, total_steps, warmup_steps):
    """Linear warmup over the first 10% of steps, then cosine decay to
    the 10% floor over the remaining steps (DESIGN 2.5)."""
    if step < warmup_steps:
        return LR * (step + 1) / warmup_steps
    t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return LR * (COSINE_FLOOR_FRAC + (1.0 - COSINE_FLOOR_FRAC) * 0.5 * (1.0 + math.cos(math.pi * t)))


@torch.no_grad()
def evaluate(model, examples, batch_size=64):
    model.eval()
    batches = make_batches(examples, batch_size, shuffle=False)
    n_rank = top1 = top3 = n_all = act_ok = 0
    for batch in batches:
        cand_logits, action_logits = model(
            batch["goal_emb"], batch["cand_embs"], batch["feats"], batch["mask"]
        )
        pred_c = cand_logits.argmax(dim=-1)
        k = min(3, cand_logits.shape[1])
        top3_pred = cand_logits.topk(k, dim=-1).indices
        rank_mask = batch["cand_weight"] > 0
        n_rank += int(rank_mask.sum())
        top1 += int(((pred_c == batch["gold_cand"]) & rank_mask).sum())
        top3 += int(((top3_pred == batch["gold_cand"].unsqueeze(-1)).any(dim=-1) & rank_mask).sum())
        n_all += int(batch["gold_action"].shape[0])
        act_ok += int((action_logits.argmax(dim=-1) == batch["gold_action"]).sum())
    return {
        "cand_top1": top1 / n_rank if n_rank else 0.0,
        "cand_top3": top3 / n_rank if n_rank else 0.0,
        "action_acc": act_ok / n_all if n_all else 0.0,
        "n_rankable": n_rank,
        "n_total": n_all,
    }


def train_seed(seed, train_examples, dev_examples, class_weights, max_epochs):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    model = DecisionHead()
    if param_count(model) != PARAM_COUNT:
        fail(f"model param count {param_count(model)}, expected {PARAM_COUNT}")
    opt = torch.optim.AdamW(
        model.parameters(), lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY
    )
    steps_per_epoch = math.ceil(len(train_examples) / BATCH)
    total_steps = max_epochs * steps_per_epoch
    warmup_steps = int(WARMUP_FRAC * total_steps)
    gen = torch.Generator()
    gen.manual_seed(seed)
    best_dev_top1 = -1.0
    best_state = None
    best_epoch = 0
    patience_left = PATIENCE
    epochs_run = 0
    history = []
    global_step = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        batches = make_batches(train_examples, BATCH, generator=gen, shuffle=True)
        for batch in batches:
            lr = lr_at(global_step, total_steps, warmup_steps)
            for group in opt.param_groups:
                group["lr"] = lr
            cand_logits, action_logits = model(
                batch["goal_emb"], batch["cand_embs"], batch["feats"], batch["mask"]
            )
            ce_cand = F.cross_entropy(cand_logits, batch["gold_cand"], reduction="none")
            w = batch["cand_weight"]
            # Mask, don't drop: non-rankable examples contribute 0 to the
            # candidate loss but still train the action head.
            loss_cand = (ce_cand * w).sum() / w.sum().clamp(min=1.0)
            loss_action = F.cross_entropy(
                action_logits, batch["gold_action"], weight=class_weights
            )
            loss = loss_cand + LAMBDA_ACTION * loss_action
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            global_step += 1
        epochs_run = epoch
        metrics = evaluate(model, dev_examples)
        history.append(
            {
                "epoch": epoch,
                "dev_top1": metrics["cand_top1"],
                "dev_top3": metrics["cand_top3"],
                "dev_action_acc": metrics["action_acc"],
            }
        )
        if metrics["cand_top1"] > best_dev_top1 + MIN_DELTA:
            best_dev_top1 = metrics["cand_top1"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience_left = PATIENCE
        else:
            patience_left -= 1
            if patience_left == 0:
                break
    model.load_state_dict(best_state)
    final_metrics = evaluate(model, dev_examples)
    return model, {
        "best_dev_top1": best_dev_top1,
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "final_dev": final_metrics,
        "history": history,
    }


# ----------------------------------------------------------- calibration ---

@torch.no_grad()
def collect_logits(model, examples, batch_size=64):
    model.eval()
    batches = make_batches(examples, batch_size, shuffle=False)
    cand_parts, act_parts, gold_c, gold_a, weights = [], [], [], [], []
    for batch in batches:
        cl, al = model(batch["goal_emb"], batch["cand_embs"], batch["feats"], batch["mask"])
        cand_parts.append(cl)
        act_parts.append(al)
        gold_c.append(batch["gold_cand"])
        gold_a.append(batch["gold_action"])
        weights.append(batch["cand_weight"])
    return (
        torch.cat(cand_parts),
        torch.cat(act_parts),
        torch.cat(gold_c),
        torch.cat(gold_a),
        torch.cat(weights),
    )


def fit_temperature(logits, gold, weights=None):
    """Grid T in [0.25, 4.0] step 0.05 minimising NLL (DESIGN 2.6).
    weights: optional per-example mask (candidate head: rankable only)."""
    best_t, best_nll = None, float("inf")
    for t in TEMP_GRID:
        nll = F.cross_entropy(logits / t, gold, reduction="none")
        if weights is not None:
            nll = (nll * weights).sum() / weights.sum().clamp(min=1.0)
        else:
            nll = nll.mean()
        nll = float(nll)
        if nll < best_nll:
            best_nll, best_t = nll, t
    return best_t, best_nll


def expected_calibration_error(probs, gold, weights=None, n_bins=10):
    """ECE over 10 equal-width confidence bins. probs: softmax probs."""
    conf, pred = probs.max(dim=-1)
    correct = (pred == gold).float()
    if weights is not None:
        keep = weights > 0
        conf, correct = conf[keep], correct[keep]
    if conf.numel() == 0:
        return 0.0
    total = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        m = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            total += abs(float(correct[m].mean()) - float(conf[m].mean())) * float(m.float().mean())
    return total


def fold_temperatures(model, t_cand, t_action):
    """Fold T into each head's final linear layer: W' = W/T, b' = b/T
    (DESIGN 2.6). The exported graph IS the folded graph; P3 re-verifies
    parity on it."""
    with torch.no_grad():
        model.cand_out_w.div_(t_cand)
        model.cand_out_b.div_(t_cand)
        model.act_out_w.div_(t_action)
        model.act_out_b.div_(t_action)


# ---------------------------------------------------------------- export ---

def export_onnx(model, fp32_path):
    model.eval()
    dummy = (
        torch.zeros(2, DIM),
        torch.zeros(2, 3, DIM),
        torch.zeros(2, 3, 16),
        torch.ones(2, 3),
    )
    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        input_names=["goal_emb", "cand_embs", "feats", "mask"],
        output_names=["cand_logits", "action_logits"],
        dynamic_axes={
            "goal_emb": {0: "B"},
            "cand_embs": {0: "B", 1: "N"},
            "feats": {0: "B", 1: "N"},
            "mask": {0: "B", 1: "N"},
            "cand_logits": {0: "B", 1: "N"},
            "action_logits": {0: "B"},
        },
        opset_version=13,
        do_constant_folding=True,
        dynamo=False,
    )


def verify_onnx(fp32_path):
    """Fail closed unless the exported graph matches the spec: opset 13,
    allowlisted ops only, initializer count 72458-72460, dynamic B/N axes
    named exactly. Returns the inventory for the report."""
    import onnx

    m = onnx.load(str(fp32_path))
    onnx.checker.check_model(m)
    params = 0
    for init in m.graph.initializer:
        n = 1
        for d in init.dims:
            n *= d
        params += n
    opset = [o.version for o in m.opset_import if o.domain in ("", "ai.onnx")][0]
    ops = sorted({node.op_type for node in m.graph.node})
    if opset != 13:
        fail(f"exported opset {opset}, expected 13")
    for op in ops:
        if op not in ONNX_OP_ALLOWLIST:
            fail(f"exported graph uses disallowed op {op}")
    if params < PARAM_COUNT or params > PARAM_COUNT + 2:
        fail(f"ONNX initializer count {params}, expected {PARAM_COUNT} plus at most 2 scalar constants")

    def dims(v):
        return [(d.dim_param or d.dim_value) for d in v.type.tensor_type.shape.dim]

    inputs = {i.name: dims(i) for i in m.graph.input}
    for name in ("cand_embs", "feats", "mask"):
        if inputs.get(name, [])[:2] != ["B", "N"]:
            fail(f"{name} lacks dynamic axes named B/N: {inputs.get(name)}")
    if not inputs.get("goal_emb") or inputs["goal_emb"][0] != "B":
        fail(f"goal_emb lacks dynamic batch axis named B: {inputs.get('goal_emb')}")
    return {"params": params, "opset": opset, "ops": ops, "inputs": inputs}


def quantize_head(fp32_path, q8_path):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(q8_path),
        weight_type=QuantType.QInt8,
    )


def run_ort(session_path, batches):
    import onnxruntime as ort

    sess = ort.InferenceSession(str(session_path), providers=["CPUExecutionProvider"])
    cand_outs, act_outs = [], []
    for batch in batches:
        feed = {k: batch[k].numpy() for k in ("goal_emb", "cand_embs", "feats", "mask")}
        co, ao = sess.run(None, feed)
        cand_outs.append(co)
        act_outs.append(ao)
    return np.concatenate(cand_outs), np.concatenate(act_outs)


def p3_compare(torch_cand, torch_act, ort_cand, ort_act, gold_c, gold_a, rank_mask):
    """P3 numbers for one ONNX graph vs the torch reference (DESIGN 2.5).
    Candidate accuracy is over rankable examples only; action accuracy
    over all examples. Returns fp32-style diffs and (for q8) deltas."""
    tc = np.asarray(torch_cand, dtype=np.float64)
    ta = np.asarray(torch_act, dtype=np.float64)
    oc = np.asarray(ort_cand, dtype=np.float64)
    oa = np.asarray(ort_act, dtype=np.float64)
    max_diff = float(max(np.max(np.abs(oc - tc)), np.max(np.abs(oa - ta))))
    pred_c = oc.argmax(axis=-1)
    pred_a = oa.argmax(axis=-1)
    ref_c = tc.argmax(axis=-1)
    ref_a = ta.argmax(axis=-1)
    cand_acc = float(np.mean(pred_c[rank_mask] == gold_c[rank_mask]))
    ref_cand_acc = float(np.mean(ref_c[rank_mask] == gold_c[rank_mask]))
    act_acc = float(np.mean(pred_a == gold_a))
    ref_act_acc = float(np.mean(ref_a == gold_a))
    dc = np.abs(oc - tc)
    da = np.abs(oa - ta)
    return {
        "max_abs_diff": max_diff,
        "cand_acc": cand_acc,
        "ref_cand_acc": ref_cand_acc,
        "action_acc": act_acc,
        "ref_action_acc": ref_act_acc,
        "acc_delta_pp": float(max(abs(cand_acc - ref_cand_acc), abs(act_acc - ref_act_acc)) * 100),
        "p99_abs_dlogit": float(max(np.percentile(dc, 99), np.percentile(da, 99))),
        "flips_cand": int(np.sum(pred_c != ref_c)),
        "flips_action": int(np.sum(pred_a != ref_a)),
    }


# ------------------------------------------------------------------ main ---

def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the Kevin decision head (DESIGN 2.5). [PHASE-1 LEGACY: trains the Phase 1 head only; see module docstring before reusing for any v4/head_v2 run.]")
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="validation-only: seed 42, 3 epochs; artifacts still written to --out-dir",
    )
    ap.add_argument("--out-dir", default=None, help="output dir (default: models/kevin-head-v1 — the Phase 1 output dir; never the shipped models/kevin-head-v2/ without updating the recipe first)")
    args = ap.parse_args(argv)
    t0 = time.time()
    if args.smoke and not args.out_dir:
        fail("smoke mode requires --out-dir (never write smoke artifacts to models/)")
    out_dir = Path(args.out_dir) if args.out_dir else REPO_ROOT / "models" / "kevin-head-v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    action_order = code_action_order()
    design_order = ["navigate", "press_key", "click", "hover", "type", "scroll", "extract", "back", "done"]
    if action_order != design_order:
        print(f"WARNING: code action order {action_order} differs from DESIGN 2.1 list; code order governs")
    action_index = {name: i for i, name in enumerate(action_order)}

    split_map, split_counts = load_split_map()
    train_rows, dev_rows, n_skipped = load_rows(split_map)
    print(f"rows: train={len(train_rows)} dev={len(dev_rows)} skipped_test={n_skipped} manifest_counts={split_counts}")
    kept_ids = {r["example_id"] for r in train_rows} | {r["example_id"] for r in dev_rows}
    store, entries = load_embeddings(kept_ids)
    print(f"embeddings: store_vectors={store.shape[0]} kept_entries={len(entries)}")

    train_examples, train_beyond, train_nontarget = build_examples(
        train_rows, store, entries, action_index
    )
    dev_examples, dev_beyond, dev_nontarget = build_examples(
        dev_rows, store, entries, action_index
    )
    n_train_rank = sum(1 for ex in train_examples if ex["rankable"])
    n_dev_rank = sum(1 for ex in dev_examples if ex["rankable"])
    print(
        f"examples: train_rankable={n_train_rank}/{len(train_examples)} "
        f"dev_rankable={n_dev_rank}/{len(dev_examples)} "
        f"beyond_cap train={train_beyond} dev={dev_beyond} "
        f"non_target train={train_nontarget} dev={dev_nontarget}"
    )

    class_weights, class_weight_values = train_class_weights(train_rows, action_index)
    print(f"class_weights={class_weight_values}")

    seeds = (42,) if args.smoke else SEEDS
    max_epochs = 3 if args.smoke else MAX_EPOCHS
    results = {}
    for seed in seeds:
        model, info = train_seed(seed, train_examples, dev_examples, class_weights, max_epochs)
        results[seed] = (model, info)
        print(
            f"seed={seed} best_dev_top1={info['best_dev_top1']:.4f} "
            f"best_epoch={info['best_epoch']} epochs_run={info['epochs_run']} "
            f"final_dev_top1={info['final_dev']['cand_top1']:.4f} "
            f"final_dev_action={info['final_dev']['action_acc']:.4f}"
        )

    # Median-dev selection (DESIGN 2.5): among seeds attaining the median
    # dev_top1 value, pick the best dev action accuracy, then canonical
    # seed order. Never cherry-pick the best seed.
    dev_top1s = {s: results[s][1]["best_dev_top1"] for s in seeds}
    median_value = sorted(dev_top1s.values())[len(seeds) // 2]
    candidates = [s for s in seeds if dev_top1s[s] == median_value]
    shipped_seed = max(
        candidates,
        key=lambda s: (results[s][1]["final_dev"]["action_acc"], -seeds.index(s)),
    )
    spread_pp = (max(dev_top1s.values()) - min(dev_top1s.values())) * 100
    print(f"median_dev_value={median_value:.4f} shipped_seed={shipped_seed} spread_pp={spread_pp:.2f}")
    if spread_pp > 5.0:
        print(f"WARNING: seed spread {spread_pp:.2f}pp > 5pp: result is unstable, median still ships (no cherry-pick)")

    model = results[shipped_seed][0]
    shipped_info = results[shipped_seed][1]

    # Temperatures on DEV ONLY (DESIGN 2.6), then fold and re-verify.
    cand_logits, act_logits, gold_c, gold_a, weights = collect_logits(model, dev_examples)
    t_cand, nll_cand = fit_temperature(cand_logits, gold_c, weights)
    t_action, nll_action = fit_temperature(act_logits, gold_a, None)
    ece_cand_before = expected_calibration_error(F.softmax(cand_logits, dim=-1), gold_c, weights)
    ece_act_before = expected_calibration_error(F.softmax(act_logits, dim=-1), gold_a, None)
    ece_cand_after = expected_calibration_error(F.softmax(cand_logits / t_cand, dim=-1), gold_c, weights)
    ece_act_after = expected_calibration_error(F.softmax(act_logits / t_action, dim=-1), gold_a, None)
    print(
        f"temperatures: cand={t_cand} (NLL {nll_cand:.4f}) action={t_action} (NLL {nll_action:.4f}) "
        f"ECE cand {ece_cand_before:.4f}->{ece_cand_after:.4f} action {ece_act_before:.4f}->{ece_act_after:.4f}"
    )
    pred_before = (cand_logits.argmax(dim=-1), act_logits.argmax(dim=-1))
    fold_temperatures(model, t_cand, t_action)
    cand_logits_f, act_logits_f, _, _, _ = collect_logits(model, dev_examples)
    pred_after = (cand_logits_f.argmax(dim=-1), act_logits_f.argmax(dim=-1))
    flips = int((pred_before[0] != pred_after[0]).sum()) + int((pred_before[1] != pred_after[1]).sum())
    if flips != 0:
        fail(f"temperature folding flipped {flips} dev predictions (argmax must be preserved)")
    print("fold check: 0 dev prediction flips after temperature folding")

    # Export + verify the folded graph, then quantize.
    fp32_path = out_dir / "head_fp32.onnx"
    q8_path = out_dir / "head_q8.onnx"
    export_onnx(model, fp32_path)
    inventory = verify_onnx(fp32_path)
    print(f"onnx: params={inventory['params']} opset={inventory['opset']} ops={inventory['ops']}")
    quantize_head(fp32_path, q8_path)

    # P3 on the FULL dev set (torch folded reference vs ONNX fp32/q8).
    dev_batches = make_batches(dev_examples, 64, shuffle=False)
    torch_cand, torch_act, gold_c_t, gold_a_t, weights_t = collect_logits(model, dev_examples)
    gold_c_np = gold_c_t.numpy()
    gold_a_np = gold_a_t.numpy()
    rank_mask = weights_t.numpy() > 0
    fp32_cand, fp32_act = run_ort(fp32_path, dev_batches)
    q8_cand, q8_act = run_ort(q8_path, dev_batches)
    fp32_nums = p3_compare(torch_cand, torch_act, fp32_cand, fp32_act, gold_c_np, gold_a_np, rank_mask)
    q8_nums = p3_compare(fp32_cand, fp32_act, q8_cand, q8_act, gold_c_np, gold_a_np, rank_mask)
    print(f"P3 full-dev: fp32_max_abs_diff={fp32_nums['max_abs_diff']:.3e} "
          f"q8_acc_delta_pp={q8_nums['acc_delta_pp']:.3f} q8_p99={q8_nums['p99_abs_dlogit']:.4f} "
          f"q8_flips cand={q8_nums['flips_cand']} action={q8_nums['flips_action']}")

    # P3 fixtures: ALL rankable target-bearing dev examples, one batch.
    fixture_examples = [ex for ex in dev_examples if ex["rankable"]]
    if len(fixture_examples) < 32:
        fail(f"only {len(fixture_examples)} rankable target-bearing dev examples, need >= 32")
    fixture_batches = make_batches(fixture_examples, len(fixture_examples), shuffle=False)
    fb = fixture_batches[0]
    with torch.no_grad():
        model.eval()
        fx_torch_cand, fx_torch_act = model(fb["goal_emb"], fb["cand_embs"], fb["feats"], fb["mask"])
    fx_fp32_cand, fx_fp32_act = run_ort(fp32_path, fixture_batches)
    fx_q8_cand, fx_q8_act = run_ort(q8_path, fixture_batches)
    fx_gold_c = fb["gold_cand"].numpy()
    fx_gold_a = fb["gold_action"].numpy()
    fx_rank = np.ones(len(fixture_examples), dtype=bool)
    fx_fp32 = p3_compare(fx_torch_cand, fx_torch_act, fx_fp32_cand, fx_fp32_act, fx_gold_c, fx_gold_a, fx_rank)
    fx_q8 = p3_compare(fx_fp32_cand, fx_fp32_act, fx_q8_cand, fx_q8_act, fx_gold_c, fx_gold_a, fx_rank)
    print(f"P3 fixtures: n={len(fixture_examples)} fp32_max_abs_diff={fx_fp32['max_abs_diff']:.3e} "
          f"q8_acc_delta_pp={fx_q8['acc_delta_pp']:.3f} q8_p99={fx_q8['p99_abs_dlogit']:.4f} "
          f"q8_flips cand={fx_q8['flips_cand']} action={fx_q8['flips_action']}")

    # Ship rule (DESIGN 2.7): q8 ships iff its parity checks pass on BOTH
    # the fixtures (the oracle's re-run set) and the full dev set.
    q8_ok = (
        fx_q8["flips_cand"] == 0
        and fx_q8["flips_action"] == 0
        and fx_q8["p99_abs_dlogit"] <= 0.05
        and fx_q8["acc_delta_pp"] <= 0.5
        and q8_nums["p99_abs_dlogit"] <= 0.05
        and q8_nums["acc_delta_pp"] <= 0.5
    )
    shipped = "q8" if q8_ok else "fp32"
    print(f"shipped={shipped} q8_failed={not q8_ok}")

    np.savez(
        out_dir / "p3_fixtures.npz",
        goal_emb=fb["goal_emb"].numpy(),
        cand_embs=fb["cand_embs"].numpy(),
        feats=fb["feats"].numpy(),
        mask=fb["mask"].numpy(),
        torch_cand_logits=fx_torch_cand.numpy(),
        torch_action_logits=fx_torch_act.numpy(),
        gold_cand_index=fx_gold_c,
        gold_action=fx_gold_a,
    )

    head = {
        "embedder_id": EMBEDDER_ID,
        "embedder_revision": EMBEDDER_REVISION,
        "embedder_sha256": sha256_file(EMBEDDER_ONNX),
        "pooling": "mean",
        "action_order": action_order,
        "alpha": ALPHA,
        "temperatures": {"cand": t_cand, "action": t_action},
        "feature_spec_version": 1,
        "dataset_sha256": sha256_file(DATASET_PATH),
        "split_manifest_sha256": sha256_file(SPLITS_PATH),
        "seed": shipped_seed,
        "dev_metrics": {
            "seeds": {str(s): {"dev_top1": dev_top1s[s]} for s in seeds},
            "spread_pp": spread_pp,
        },
        "param_count": PARAM_COUNT,
        "shipped": shipped,
        "onnx_sha256": {"fp32": sha256_file(fp32_path), "q8": sha256_file(q8_path)},
    }
    (out_dir / "head.json").write_text(json.dumps(head, indent=2) + "\n", encoding="utf-8")

    train_log = {
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "batch": BATCH,
        "dropout": DROPOUT,
        "lambda_action": LAMBDA_ACTION,
        "epochs_run": shipped_info["epochs_run"],
        "betas": list(BETAS),
        "scheduler": "cosine",
        "cosine_floor_frac": COSINE_FLOOR_FRAC,
        "warmup_frac": WARMUP_FRAC,
        "clip": CLIP,
        "patience": PATIENCE,
        "min_delta": MIN_DELTA,
        "class_weights": "inv-sqrt-freq-normalized",
        "seeds": list(seeds),
        "epochs_per_seed": {str(s): results[s][1]["epochs_run"] for s in seeds},
        "best_epoch_per_seed": {str(s): results[s][1]["best_epoch"] for s in seeds},
        "dev_action_acc_per_seed": {str(s): results[s][1]["final_dev"]["action_acc"] for s in seeds},
        "history_per_seed": {str(s): results[s][1]["history"] for s in seeds},
        "train_examples": len(train_examples),
        "dev_examples": len(dev_examples),
        "train_rankable": n_train_rank,
        "dev_rankable": n_dev_rank,
        "gold_beyond_cap": {"train": train_beyond, "dev": dev_beyond},
        "class_weight_values": class_weight_values,
        "ece_dev": {
            "cand_before": ece_cand_before,
            "cand_after": ece_cand_after,
            "action_before": ece_act_before,
            "action_after": ece_act_after,
        },
    }
    (out_dir / "train_log.json").write_text(json.dumps(train_log, indent=2) + "\n", encoding="utf-8")

    p3_report = {
        "fp32_max_abs_diff": fp32_nums["max_abs_diff"],
        "int8_acc_delta_pp": q8_nums["acc_delta_pp"],
        "int8_p99_abs_dlogit": q8_nums["p99_abs_dlogit"],
        "q8_failed": not q8_ok,
        "n_dev": len(dev_examples),
        "fixtures": {
            "n": len(fixture_examples),
            "fp32_max_abs_diff": fx_fp32["max_abs_diff"],
            "int8_acc_delta_pp": fx_q8["acc_delta_pp"],
            "int8_p99_abs_dlogit": fx_q8["p99_abs_dlogit"],
            "flips_cand": fx_q8["flips_cand"],
            "flips_action": fx_q8["flips_action"],
        },
    }
    (out_dir / "p3_report.json").write_text(json.dumps(p3_report, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {out_dir} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
