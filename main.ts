// Nonogram solver portfolio: two independent solvers alternate work slices
// per puzzle. Solver A is a BP-guided DFS with Luby restarts and a probing
// fallback. Solver B adds an adaptive BP and local-search root, an
// assumption CDCL search with clause learning, and batch bisection. All
// budgets are work counters (line solves), never the clock, so two runs
// agree byte for byte.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ================= Solver A: BP-guided DFS =================
const SolverA = (() => {
// Exact line DP (forward/backward over block placements, with completion
// counts), queue propagation, full probing to a fixpoint, and DFS search
// guided by belief propagation over the line factor graph. Branching is
// either single-cell in BP-confidence order or batch branching (the top BP
// cells as one decision, siblings flip one cell each), with Luby restarts
// over several BP configurations; a probing DFS with line-completion and
// block branching runs as a fallback phase.

const U = 0, F = 1, E = 2;
const CAP = 1e12; // cap for completion counts (ratios and minima stay meaningful)
const LINE_CAP = 24; // branch over a line's completions when it has at most this many
const TRIAL_CAP = 800; // max line solves per probing trial (partial deductions stay sound)

// ---------- puzzle parsing ----------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { W: w, H: h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

// ---------- line DP (scratch buffers reused by every call) ----------
const MAXL = 128, MAXK = 64;
const sF = new Uint8Array((MAXK + 1) * (MAXL + 1));
const sB = new Uint8Array((MAXK + 1) * (MAXL + 2));
const sFC = new Float64Array((MAXK + 1) * (MAXL + 1));
const sBC = new Float64Array((MAXK + 1) * (MAXL + 2));
const pF = new Int32Array(MAXL + 1), pE = new Int32Array(MAXL + 1), mark = new Int32Array(MAXL + 1);
const fillWays = new Float64Array(MAXL);

// Boolean line solve: writes into out the value every valid completion agrees on (U if both
// occur). Returns false on contradiction. Leaves the F/B tables ready for enumDP.
const sFW = new Float64Array((MAXK + 1) * (MAXL + 1));
const sBW = new Float64Array((MAXK + 1) * (MAXL + 2));
const sCT = new Float64Array((MAXK + 1) * (MAXL + 1));
function solveLineB(cells, L, clue, out) {
  const k = clue.length;
  let firstF = L, lastF = -1;
  for (let i = 0; i < L; i++) {
    pE[i + 1] = pE[i] + (cells[i] === E ? 1 : 0);
    if (cells[i] === F) { if (i < firstF) firstF = i; lastF = i; }
  }
  const W1 = L + 1, W2 = L + 2;
  fillRanges(L, clue, k);
  const pre = preArr;
  for (let i = 0; i <= L; i++) sF[i] = i <= firstF ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    const i0 = pre[j] + j - 1;
    for (let i = 0; i < i0; i++) sF[base + i] = 0;
    let prevOk = sF[base + Math.max(1, i0) - 1];
    for (let i = Math.max(1, i0); i <= L; i++) {
      let ok = 0;
      if (cells[i - 1] !== F && prevOk) ok = 1;
      else {
        const s = i - len;
        if (s >= 0 && pE[i] - pE[s] === 0) {
          if (j === 1) { if (sF[s]) ok = 1; }
          else if (s >= 1 && cells[s - 1] !== F && sF[prev + s - 1]) ok = 1;
        }
      }
      sF[base + i] = ok;
      prevOk = ok;
    }
  }
  if (!sF[k * W1 + L]) return false;
  const kb = k * W2;
  for (let i = 0; i <= L; i++) sB[kb + i] = i > lastF ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, next = (j + 1) * W2;
    const i1 = maxSArr[j];
    for (let i = L; i > i1; i--) sB[base + i] = 0;
    let nextOk = sB[base + Math.min(L - 1, i1) + 1];
    for (let i = Math.min(L - 1, i1); i >= 0; i--) {
      let ok = 0;
      if (cells[i] !== F && nextOk) ok = 1;
      else {
        const e = i + len;
        if (e <= L && pE[e] - pE[i] === 0) {
          if (j === k - 1) { if (sB[kb + e]) ok = 1; }
          else if (e < L && cells[e] !== F && sB[next + e + 1]) ok = 1;
        }
      }
      sB[base + i] = ok;
      nextOk = ok;
    }
  }
  for (let i = 0; i <= L; i++) mark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = minSArr[j]; s <= maxSArr[j]; s++) {
      if (pE[s + len] - pE[s] !== 0) continue;
      if (j === 0) { if (!sF[s]) continue; }
      else if (s < 1 || cells[s - 1] === F || !sF[j * W1 + s - 1]) continue;
      const e = s + len;
      if (j === k - 1) { if (!sB[kb + e]) continue; }
      else if (e >= L || cells[e] === F || !sB[(j + 1) * W2 + e + 1]) continue;
      mark[s]++; mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const canF = run > 0;
    let canE = false;
    if (cells[c] !== F) {
      for (let j = 0; j <= k; j++) if (sF[j * W1 + c] && sB[j * W2 + c + 1]) { canE = true; break; }
    }
    if (!canF && !canE) return false;
    out[c] = canF && canE ? U : canF ? F : E;
  }
  return true;
}

function solveLineFull(cells, L, clue, probOut) {
  const k = clue.length;
  for (let i = 0; i < L; i++) { pF[i + 1] = pF[i] + (cells[i] === F ? 1 : 0); pE[i + 1] = pE[i] + (cells[i] === E ? 1 : 0); }
  const W1 = L + 1, W2 = L + 2;
  for (let i = 0; i <= L; i++) { sF[i] = pF[i] === 0 ? 1 : 0; sFC[i] = sF[i]; }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    sF[base] = 0; sFC[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = 0, ways = 0;
      if (cells[i - 1] !== F && sF[base + i - 1]) { ok = 1; ways = sFC[base + i - 1]; }
      const s = i - len;
      if (s >= 0 && pE[i] - pE[s] === 0) {
        if (j === 1) { if (sF[s]) { ok = 1; ways += sFC[s]; } }
        else if (s >= 1 && cells[s - 1] !== F && sF[prev + s - 1]) { ok = 1; ways += sFC[prev + s - 1]; }
      }
      sF[base + i] = ok; sFC[base + i] = ways > CAP ? CAP : ways;
    }
  }
  if (!sF[k * W1 + L]) return 0;
  const kb = k * W2;
  for (let i = 0; i <= L; i++) { sB[kb + i] = pF[L] - pF[i] === 0 ? 1 : 0; sBC[kb + i] = sB[kb + i]; }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, next = (j + 1) * W2;
    sB[base + L] = 0; sBC[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0, ways = 0;
      if (cells[i] !== F && sB[base + i + 1]) { ok = 1; ways = sBC[base + i + 1]; }
      const e = i + len;
      if (e <= L && pE[e] - pE[i] === 0) {
        if (j === k - 1) { if (sB[kb + e]) { ok = 1; ways += sBC[kb + e]; } }
        else if (e < L && cells[e] !== F && sB[next + e + 1]) { ok = 1; ways += sBC[next + e + 1]; }
      }
      sB[base + i] = ok; sBC[base + i] = ways > CAP ? CAP : ways;
    }
  }
  for (let c = 0; c < L; c++) fillWays[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (pE[s + len] - pE[s] !== 0) continue;
      let lw;
      if (j === 0) { if (!sF[s]) continue; lw = sFC[s]; }
      else { if (s < 1 || cells[s - 1] === F || !sF[j * W1 + s - 1]) continue; lw = sFC[j * W1 + s - 1]; }
      const e = s + len;
      let rw;
      if (j === k - 1) { if (!sB[kb + e]) continue; rw = sBC[kb + e]; }
      else { if (e >= L || cells[e] === F || !sB[(j + 1) * W2 + e + 1]) continue; rw = sBC[(j + 1) * W2 + e + 1]; }
      let w = lw * rw; if (w > CAP) w = CAP;
      for (let c = s; c < e; c++) { fillWays[c] += w; if (fillWays[c] > CAP) fillWays[c] = CAP; }
    }
  }
  const total = sFC[k * W1 + L];
  for (let c = 0; c < L; c++) probOut[c] = total > 0 ? Math.min(1, fillWays[c] / total) : 0;
  return total;
}

// Enumerate a line's completions (at most cap+1) using the F/B tables of the last line solve.
function enumDP(cells, L, clue, cap) {
  const k = clue.length, W1 = L + 1, W2 = L + 2, kb = k * W2;
  const results = [];
  const cur = new Int8Array(L);
  const rec = (j, pos) => {
    if (results.length > cap) return;
    if (j === k) { for (let i = pos; i < L; i++) cur[i] = E; results.push(cur.slice()); return; }
    const len = clue[j];
    for (let s = pos; s + len <= L; s++) {
      if (pE[s + len] - pE[s] !== 0) continue;
      if (j === 0) { if (!sF[s]) continue; }
      else if (s < 1 || cells[s - 1] === F || !sF[j * W1 + s - 1]) continue;
      const e = s + len;
      if (j === k - 1) { if (!sB[kb + e]) continue; }
      else if (e >= L || cells[e] === F || !sB[(j + 1) * W2 + e + 1]) continue;
      for (let i = pos; i < s; i++) cur[i] = E;
      for (let i = s; i < e; i++) cur[i] = F;
      if (j < k - 1) { cur[e] = E; rec(j + 1, e + 1); } else rec(j + 1, e);
      if (results.length > cap) return;
    }
  };
  rec(0, 0);
  return results;
}

// ---------- belief propagation (weighted line DP) ----------

// Factor-to-variable message for one line: out[c] = P(cell c filled) under the line's
// completions weighted by wF/wE (the perpendicular messages). Returns false when the
// line has no completion of positive weight (the grid is contradictory).
const bwCache = new Float64Array((MAXL + 1) * (MAXL + 1));
const bwJ = new Float64Array((MAXK + 1) * (MAXL + 1));
const bwGen = new Int32Array((MAXL + 1) * (MAXL + 1));
let bwCallGen = 0;
const bpCells = new Int8Array(MAXL), bpWF = new Float64Array(MAXL), bpWE = new Float64Array(MAXL), bpOut = new Float64Array(MAXL);
const preArr = new Int32Array(MAXK + 1), minSArr = new Int32Array(MAXK + 1), maxSArr = new Int32Array(MAXK + 1);
function fillRanges(L, clue, k) {
  preArr[0] = 0;
  for (let j = 0; j < k; j++) preArr[j + 1] = preArr[j] + clue[j];
  for (let j = 0; j <= k; j++) { minSArr[j] = preArr[j] + j; maxSArr[j] = L - (preArr[k] - preArr[j]) - (k - j - 1); }
}

function lineMessage(cells, L, clue, wF, wE, out) {
  const k = clue.length, W1 = L + 1, W2 = L + 2;
  // Block weights are recomputed by the forward DP, the backward DP and the
  // contribution pass; caching them per call keeps every float result identical
  // (same products, same summation order) at a fraction of the cost.
  const gen = ++bwCallGen;
  const blockW = (s, e) => {
    const key = s * W1 + e;
    if (bwGen[key] === gen) return bwCache[key];
    let p = 1;
    for (let i = s; i < e; i++) { p *= wF[i]; if (p === 0) break; }
    bwCache[key] = p; bwGen[key] = gen;
    return p;
  };
  fillRanges(L, clue, k);
  const pre = preArr;
  sFW[0] = 1;
  for (let i = 1; i <= L; i++) sFW[i] = sFW[i - 1] * wE[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    const bwBase = (j - 1) * W1;
    for (let s = minSArr[j - 1]; s <= maxSArr[j - 1]; s++) bwJ[bwBase + s] = blockW(s, s + len);
    const i0 = pre[j] + j - 1;
    for (let i = 0; i < i0; i++) sFW[base + i] = 0;
    let prevV = sFW[base + Math.max(1, i0) - 1];
    for (let i = Math.max(1, i0); i <= L; i++) {
      let v = prevV * wE[i - 1];
      const s = i - len;
      if (s >= minSArr[j - 1] && s <= maxSArr[j - 1]) {
        const bw = bwJ[bwBase + s];
        if (bw > 0) {
          const left = j === 1 ? sFW[s] : s >= 1 ? sFW[prev + s - 1] * wE[s - 1] : 0;
          v += left * bw;
        }
      }
      sFW[base + i] = v;
      prevV = v;
    }
  }
  const kb = k * W2;
  sBW[kb + L] = 1;
  for (let i = L - 1; i >= 0; i--) sBW[kb + i] = sBW[kb + i + 1] * wE[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, next = (j + 1) * W2;
    const i1 = maxSArr[j];
    for (let i = L; i > i1; i--) sBW[base + i] = 0;
    const bwBase = j * W1;
    let nextV = sBW[base + Math.min(L - 1, i1) + 1];
    for (let i = Math.min(L - 1, i1); i >= 0; i--) {
      let v = nextV * wE[i];
      const e = i + len;
      if (i >= minSArr[j] && i <= maxSArr[j]) {
        const bw = bwJ[bwBase + i];
        if (bw > 0) {
          const right = j === k - 1 ? sBW[kb + e] : e < L ? sBW[next + e + 1] * wE[e] : 0;
          v += bw * right;
        }
      }
      sBW[base + i] = v;
      nextV = v;
    }
  }
  if (sFW[k * W1 + L] === 0) return false;
  // Per-placement contributions: contrib[j][s] = weight of block j starting at s.
  for (let j = 0; j < k; j++) {
    const len = clue[j], base = j * W1;
    for (let s = 0; s < minSArr[j]; s++) sCT[base + s] = 0;
    for (let s = maxSArr[j] + 1; s + len <= L; s++) sCT[base + s] = 0;
    for (let s = minSArr[j]; s <= maxSArr[j]; s++) {
      const e = s + len;
      const bw = bwJ[j * W1 + s];
      if (bw === 0) { sCT[base + s] = 0; continue; }
      const left = j === 0 ? sFW[s] : s >= 1 ? sFW[j * W1 + s - 1] * wE[s - 1] : 0;
      if (left === 0) { sCT[base + s] = 0; continue; }
      const right = j === k - 1 ? sBW[kb + e] : e < L ? sBW[(j + 1) * W2 + e + 1] * wE[e] : 0;
      sCT[base + s] = left * bw * right;
    }
  }
  for (let c = 0; c < L; c++) {
    if (cells[c] === F) { out[c] = 1; continue; }
    if (cells[c] === E) { out[c] = 0; continue; }
    let mE = 0;
    for (let j = 0; j <= k; j++) mE += sFW[j * W1 + c] * sBW[j * W2 + c + 1];
    let mF = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j], base = j * W1;
      for (let s = Math.max(0, c - len + 1); s <= c && s + len <= L; s++) mF += sCT[base + s];
    }
    mF /= Math.max(wF[c], 1e-300);
    const p = mF / (mF + mE);
    out[c] = Math.min(1 - 1e-6, Math.max(1e-6, p));
  }
  return true;
}

// ---------- solver ----------
class Solver {
  constructor(p) {
    this.p = p; this.W = p.W; this.H = p.H; this.N = p.W * p.H;
    this.work = 0; this.budget = Infinity; this.out = false;
    this.nodes = 0; this.nodeLimit = Infinity; this.abort = false;
    this.lines = [];
    for (let y = 0; y < p.H; y++) {
      const idx = new Int32Array(p.W);
      for (let x = 0; x < p.W; x++) idx[x] = y * p.W + x;
      this.lines.push({ start: y * p.W, stride: 1, L: p.W, clue: p.rows[y], row: true, idx });
    }
    for (let x = 0; x < p.W; x++) {
      const idx = new Int32Array(p.H);
      for (let y = 0; y < p.H; y++) idx[y] = y * p.W + x;
      this.lines.push({ start: x, stride: p.W, L: p.H, clue: p.cols[x], row: false, idx });
    }
    this.buf = new Int8Array(MAXL); this.outB = new Int8Array(MAXL);
    this.inQ = new Uint8Array(this.lines.length);
    this.lineTotal = new Float64Array(this.lines.length);
    this.lineUnk = new Int32Array(this.lines.length);
    this.lineProb = this.lines.map((ln) => new Float64Array(ln.L));
    this.lineSnap = this.lines.map((ln) => new Int8Array(ln.L).fill(-1));
    this.lineStarts = this.lines.map(() => null); // per line: feasible starts per block
    this.lineMinStarts = new Int32Array(this.lines.length).fill(999);
    this.lineMinBlock = new Int32Array(this.lines.length).fill(-1);
    this.cellProb = new Float64Array(this.N);
    this.activity = new Float64Array(this.N);
    this.phase = new Int8Array(this.N);
    this.impact = new Float64Array(this.N);
    this.trialMark = new Int32Array(this.N);
    this.trialVal = new Int8Array(this.N);
    this.trialSeq = 0;
    this.conflictLine = -1;
    this.bpMode = false;
    this.variant = 0;
    this.rngState = 1;
    // Deterministic per-puzzle hash (seeds restart randomization).
    let h = 2166136261 >>> 0;
    const mix = (v) => { h ^= v + 0x9e3779b9; h = Math.imul(h, 16777619) >>> 0; };
    mix(p.W); mix(p.H);
    for (const c of p.rows) for (const v of c) mix(v);
    for (const c of p.cols) for (const v of c) mix(v);
    this.puzzleHash = h >>> 0;
  }

  rng() { // mulberry32
    this.rngState = (this.rngState + 0x6d2b79f5) >>> 0;
    let t = this.rngState;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  // Propagate line solving to a fixpoint. seed: array of line indices, or null for all.
  // Returns 'ok' or 'contra'; appends every newly set cell to changed (when given).
  // Stops early (status 'ok', this.out set) when the work budget is spent, or when the
  // optional local work cap (line solves in this call) is hit: partial deductions are sound.
  propagate(grid, seed, changed, localCap) {
    this.inQ.fill(0);
    const q = [];
    const push = (li) => { if (!this.inQ[li]) { this.inQ[li] = 1; q.push(li); } };
    if (seed === null) for (let li = 0; li < this.lines.length; li++) push(li);
    else for (const li of seed) push(li);
    let local = 0;
    while (q.length > 0) {
      const li = q.pop(); this.inQ[li] = 0;
      const ln = this.lines[li];
      let unk = 0;
      for (let i = 0; i < ln.L; i++) { const v = grid[ln.start + i * ln.stride]; this.buf[i] = v; if (v === U) unk++; }
      if (unk === 0) {
        // Full line: check its clue directly instead of running the DP.
        let j = 0, run = 0, bad = false;
        for (let i = 0; i <= ln.L; i++) {
          if (i < ln.L && this.buf[i] === F) run++;
          else if (run > 0) { if (ln.clue[j] !== run) { bad = true; break; } j++; run = 0; }
        }
        if (bad || j !== ln.clue.length) { this.conflictLine = li; return 'contra'; }
        continue;
      }
      this.work++; local++;
      if (this.work > this.budget) { this.out = true; return 'ok'; }
      if (localCap !== undefined && local > localCap) return 'ok';
      if (!solveLineB(this.buf, ln.L, ln.clue, this.outB)) { this.conflictLine = li; return 'contra'; }
      for (let i = 0; i < ln.L; i++) {
        const v = this.outB[i];
        if (v !== U && this.buf[i] === U) {
          const cell = ln.start + i * ln.stride;
          grid[cell] = v;
          if (changed) changed.push(cell);
          push(ln.row ? this.H + (cell % this.W) : (cell / this.W | 0));
        }
      }
    }
    return 'ok';
  }

  countUnknown(grid) { let n = 0; for (let i = 0; i < this.N; i++) if (grid[i] === U) n++; return n; }

  verify(grid) {
    const { W, H } = this;
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    const clueOf = (get, n) => { const o = []; let r = 0; for (let i = 0; i < n; i++) { if (get(i) === F) r++; else if (r) { o.push(r); r = 0; } } if (r) o.push(r); return o; };
    for (let y = 0; y < H; y++) if (!same(clueOf((x) => grid[y * W + x], W), this.p.rows[y])) return false;
    for (let x = 0; x < W; x++) if (!same(clueOf((y) => grid[y * W + x], H), this.p.cols[x])) return false;
    return true;
  }

  // Refresh per-line completion totals and per-cell combined fill probabilities.
  // Lines whose cells match their snapshot keep their cached stats.
  refreshStats(grid) {
    for (let li = 0; li < this.lines.length; li++) {
      const ln = this.lines[li], snap = this.lineSnap[li];
      let same = true, unk = 0;
      for (let i = 0; i < ln.L; i++) { const v = grid[ln.start + i * ln.stride]; this.buf[i] = v; if (v === U) unk++; if (snap[i] !== v) same = false; }
      this.lineUnk[li] = unk;
      if (same) continue;
      for (let i = 0; i < ln.L; i++) snap[i] = this.buf[i];
      if (unk === 0) { this.lineTotal[li] = 1; this.lineMinStarts[li] = 999; this.lineStarts[li] = null; continue; }
      this.work++;
      this.lineTotal[li] = solveLineFull(this.buf, ln.L, ln.clue, this.lineProb[li]);
      // Feasible starts per block, from the DP tables solveLineFull just computed.
      const k = ln.clue.length, W1 = ln.L + 1, W2 = ln.L + 2, kb = k * W2;
      const starts = [];
      let minS = 999, minB = -1;
      for (let j = 0; j < k; j++) {
        const len = ln.clue[j], list = [];
        for (let s = 0; s + len <= ln.L; s++) {
          if (pE[s + len] - pE[s] !== 0) continue;
          if (j === 0) { if (!sF[s]) continue; }
          else if (s < 1 || this.buf[s - 1] === F || !sF[j * W1 + s - 1]) continue;
          const e = s + len;
          if (j === k - 1) { if (!sB[kb + e]) continue; }
          else if (e >= ln.L || this.buf[e] === F || !sB[(j + 1) * W2 + e + 1]) continue;
          list.push(s);
        }
        starts.push(list);
        if (list.length > 1 && list.length < minS) { minS = list.length; minB = j; }
      }
      this.lineStarts[li] = starts;
      this.lineMinStarts[li] = minS;
      this.lineMinBlock[li] = minB;
    }
    for (let c = 0; c < this.N; c++) {
      if (grid[c] === F) { this.cellProb[c] = 1; continue; }
      if (grid[c] === E) { this.cellProb[c] = 0; continue; }
      const pr = Math.min(0.999, Math.max(0.001, this.lineProb[c / this.W | 0][c % this.W]));
      const pc = Math.min(0.999, Math.max(0.001, this.lineProb[this.H + (c % this.W)][c / this.W | 0]));
      const o = (pr / (1 - pr)) * (pc / (1 - pc));
      this.cellProb[c] = o / (1 + o);
    }
  }

  // One probing trial on the grid itself with an undo trail: set cell=value, propagate
  // (capped), record the deduced cells and their values, then undo. No grid copies.
  // Returns {status, cells, vals, solved} where solved means the trial filled the grid
  // consistently (the grid is left filled in that case).
  trial(grid, cell, value, unk) {
    const trail = [cell];
    grid[cell] = value;
    const st = this.propagate(grid, [(cell / this.W | 0), this.H + (cell % this.W)], trail, TRIAL_CAP);
    if (st === 'ok' && trail.length >= unk && this.verify(grid)) {
      return { status: st, cells: trail, vals: null, solved: true };
    }
    const vals = new Int8Array(trail.length);
    for (let i = 0; i < trail.length; i++) vals[i] = grid[trail[i]];
    for (let i = trail.length - 1; i >= 0; i--) grid[trail[i]] = U;
    const status = st === 'ok' && trail.length >= unk ? 'contra' : st;
    return { status, cells: trail, vals, solved: false };
  }

  // Apply a trial's recorded deductions to the grid.
  applyTrial(grid, t) {
    for (let i = 0; i < t.cells.length; i++) grid[t.cells[i]] = t.vals[i];
  }

  // Set every cell implied by "block j of line ln starts at s": the block cells filled,
  // and empty cells from the previous block's latest possible end to s, and from s+len
  // to the next block's earliest possible start. (Block cells plus separators alone do
  // not pin the block when a neighbour block could occupy the same filled cells.)
  // Appends set cells to trail; returns false if a known cell conflicts.
  applyBlockStart(grid, ln, starts, j, s, trail) {
    const len = ln.clue[j];
    const prevMaxEnd = j === 0 ? 0 : Math.max(...starts[j - 1]) + ln.clue[j - 1];
    const nextMinStart = j === ln.clue.length - 1 ? ln.L : Math.min(...starts[j + 1]);
    const setC = (idx, v) => {
      const c = ln.start + idx * ln.stride;
      if (grid[c] === U) { grid[c] = v; trail.push(c); return true; }
      return grid[c] === v;
    };
    // Empty cells before the block: from the previous block's latest end to s, and in
    // any case the separator cell s-1 (the previous block may reach past it in other
    // completions, so it is not always inside that range).
    const beforeFrom = s === 0 ? 0 : Math.min(prevMaxEnd, s - 1);
    for (let i = beforeFrom; i < s; i++) if (!setC(i, E)) return false;
    for (let i = s; i < s + len; i++) if (!setC(i, F)) return false;
    const afterTo = Math.min(ln.L, Math.max(nextMinStart, s + len + 1));
    for (let i = s + len; i < afterTo; i++) if (!setC(i, E)) return false;
    return true;
  }

  bumpConflict() {
    if (this.conflictLine < 0) return;
    const ln = this.lines[this.conflictLine];
    for (let i = 0; i < ln.L; i++) this.activity[ln.start + i * ln.stride] += 1;
    this.conflictLine = -1;
  }

  // Probing to a fixpoint: unknown cells tried both ways; a contradicting value is ruled
  // out, cells both trials agree on are set. A line worklist plus per-cell version stamps
  // keep re-probing local: a cell is re-tried only after its row or column changed.
  // At the root every line is queued; in child nodes only lines touched since the parent
  // (which was already at a probing fixpoint) are queued. Probing completeness affects
  // only search size, never correctness. Returns 'solved' | 'contra' | 'stuck'.
  fullProbe(grid, seed, isRoot) {
    const lineVer = new Int32Array(this.lines.length);
    const stamp = new Int32Array(this.N).fill(-1);
    const bump = (cells) => { for (const c of cells) { lineVer[c / this.W | 0]++; lineVer[this.H + (c % this.W)]++; } };
    const linesOf = (cells) => {
      const out = [], seen = new Set();
      for (const c of cells) {
        const r = c / this.W | 0, co = this.H + (c % this.W);
        if (!seen.has(r)) { seen.add(r); out.push(r); }
        if (!seen.has(co)) { seen.add(co); out.push(co); }
      }
      return out;
    };
    const changed0 = [];
    let st = this.propagate(grid, seed, changed0);
    if (st === 'contra') { this.bumpConflict(); return 'contra'; }
    if (this.out) return 'stuck';
    bump(changed0);
    let unk = this.countUnknown(grid);
    if (unk === 0) return this.verify(grid) ? 'solved' : 'contra';
    const inQ = new Uint8Array(this.lines.length);
    const q = [];
    const pushLine = (li) => { if (!inQ[li]) { inQ[li] = 1; q.push(li); } };
    if (isRoot) for (let li = 0; li < this.lines.length; li++) pushLine(li);
    else { if (seed) for (const li of seed) pushLine(li); for (const li of linesOf(changed0)) pushLine(li); }
    while (q.length > 0) {
      const li = q.pop(); inQ[li] = 0;
      const ln = this.lines[li];
      for (let i = 0; i < ln.L; i++) {
        const cell = ln.start + i * ln.stride;
        if (grid[cell] !== U) continue;
        const sv = lineVer[cell / this.W | 0] * 1000 + lineVer[this.H + (cell % this.W)];
        if (stamp[cell] === sv) continue;
        stamp[cell] = sv;
        const a = this.trial(grid, cell, F, unk);
        if (a.solved) return 'solved';
        if (this.out) return 'stuck';
        const b = this.trial(grid, cell, E, unk);
        if (b.solved) return 'solved';
        if (this.out) return 'stuck';
        this.impact[cell] = a.cells.length * b.cells.length;
        if (a.status === 'contra' && b.status === 'contra') { this.bumpConflict(); return 'contra'; }
        let setCells = null;
        if (a.status === 'contra' || b.status === 'contra') {
          const src = a.status === 'contra' ? b : a;
          this.applyTrial(grid, src);
          setCells = src.cells;
        } else {
          // Intersect: set cells both trials deduced the same way.
          const seq = ++this.trialSeq;
          for (let i = 0; i < b.cells.length; i++) { this.trialMark[b.cells[i]] = seq; this.trialVal[b.cells[i]] = b.vals[i]; }
          setCells = [];
          for (let i = 0; i < a.cells.length; i++) {
            const c = a.cells[i];
            if (grid[c] === U && this.trialMark[c] === seq && this.trialVal[c] === a.vals[i]) { grid[c] = a.vals[i]; setCells.push(c); }
          }
        }
        if (setCells.length > 0) {
          bump(setCells);
          const more = [];
          st = this.propagate(grid, linesOf(setCells), more);
          if (st === 'contra') { this.bumpConflict(); return 'contra'; }
          if (this.out) return 'stuck';
          bump(more);
          for (const l2 of linesOf(setCells)) pushLine(l2);
          for (const l2 of linesOf(more)) pushLine(l2);
          unk -= setCells.length + more.length;
          if (unk === 0) return this.verify(grid) ? 'solved' : 'contra';
        }
      }
    }
    return 'stuck';
  }

  // Block probing: for blocks with few feasible starts, trial every start; starts that
  // contradict are ruled out, and cells every surviving start agrees on are set. Much
  // stronger than single-cell probing on large sparse puzzles. Returns 'changed' |
  // 'same' | 'contra' | 'solved'. Work-capped by a deterministic trial budget.
  blockProbe(grid, workCap) {
    const workStart = this.work;
    let anyChange = false;
    for (let round = 0; round < 20; round++) {
      this.refreshStats(grid);
      if (this.out) return anyChange ? 'changed' : 'same';
      // Candidate blocks: 2..6 feasible starts, fewest first.
      const cand = [];
      for (let li = 0; li < this.lines.length; li++) {
        if (this.lineUnk[li] === 0 || !this.lineStarts[li]) continue;
        const starts = this.lineStarts[li];
        for (let j = 0; j < starts.length; j++) {
          if (starts[j].length >= 2 && starts[j].length <= 6) cand.push([starts[j].length, li, j]);
        }
      }
      cand.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
      let roundChange = false;
      for (const [, li, j] of cand) {
        if (this.work - workStart > workCap || this.out) break;
        const ln = this.lines[li];
        const len = ln.clue[j];
        const starts = this.lineStarts[li][j];
        // Re-validate starts against the current grid (it may have changed this round).
        const live = starts.filter((s) => {
          for (let i = s; i < s + len; i++) if (grid[ln.start + i * ln.stride] === E) return false;
          if (s > 0 && grid[ln.start + (s - 1) * ln.stride] === F) return false;
          if (s + len < ln.L && grid[ln.start + (s + len) * ln.stride] === F) return false;
          return true;
        });
        if (live.length === 0) { this.conflictLine = li; this.bumpConflict(); return 'contra'; }
        if (live.length === 1) {
          const s = live[0];
          const trail = [];
          if (!this.applyBlockStart(grid, ln, this.lineStarts[li], j, s, trail)) { this.conflictLine = li; this.bumpConflict(); return 'contra'; }
          if (trail.length > 0) {
            const seedLines = [li];
            { const seen = new Set([li]); for (const c of trail) { const r = c / this.W | 0, co = this.H + (c % this.W); if (!seen.has(r)) { seen.add(r); seedLines.push(r); } if (!seen.has(co)) { seen.add(co); seedLines.push(co); } } }
            const st = this.propagate(grid, seedLines, trail);
            if (st === 'contra') { this.bumpConflict(); return 'contra'; }
            if (this.out) return 'changed';
            roundChange = true; anyChange = true;
            if (this.countUnknown(grid) === 0) return this.verify(grid) ? 'solved' : 'contra';
          }
          continue;
        }
        // Trial every live start.
        const trials = [];
        let contraAll = true;
        for (const s of live) {
          const trail = [];
          if (!this.applyBlockStart(grid, ln, this.lineStarts[li], j, s, trail)) {
            for (let i = trail.length - 1; i >= 0; i--) grid[trail[i]] = U;
            continue; // start infeasible against the current grid
          }
          const seedLines = [li];
          { const seen = new Set([li]); for (const c of trail) { const r = c / this.W | 0, co = this.H + (c % this.W); if (!seen.has(r)) { seen.add(r); seedLines.push(r); } if (!seen.has(co)) { seen.add(co); seedLines.push(co); } } }
          let st = this.propagate(grid, seedLines, trail, TRIAL_CAP);
          if (st === 'ok' && this.countUnknown(grid) === 0) {
            if (this.verify(grid)) return 'solved';
            st = 'contra';
          }
          const vals = new Int8Array(trail.length);
          for (let i = 0; i < trail.length; i++) vals[i] = grid[trail[i]];
          for (let i = trail.length - 1; i >= 0; i--) grid[trail[i]] = U;
          if (this.out) return anyChange ? 'changed' : 'same';
          if (st === 'ok') { contraAll = false; trials.push({ cells: trail, vals }); }
        }
        if (contraAll) { this.conflictLine = li; this.bumpConflict(); return 'contra'; }
        if (trials.length === 1) {
          this.applyTrial(grid, trials[0]);
          const seedLines = [li];
          { const seen = new Set([li]); for (const c of trials[0].cells) { const r = c / this.W | 0, co = this.H + (c % this.W); if (!seen.has(r)) { seen.add(r); seedLines.push(r); } if (!seen.has(co)) { seen.add(co); seedLines.push(co); } } }
          const st = this.propagate(grid, seedLines, null);
          if (st === 'contra') { this.bumpConflict(); return 'contra'; }
          if (this.out) return 'changed';
          roundChange = true; anyChange = true;
          if (this.countUnknown(grid) === 0) return this.verify(grid) ? 'solved' : 'contra';
          continue;
        }
        // Intersect across surviving starts: keep cells every trial set the same way.
        // agree[i] stays 1 only while every trial so far set trials[0].cells[i] to the
        // same value; once a trial disagrees or omits the cell, it drops out for good.
        const agree = new Uint8Array(trials[0].cells.length).fill(1);
        for (let t = 1; t < trials.length; t++) {
          const tr = trials[t];
          const seq2 = ++this.trialSeq;
          for (let i = 0; i < tr.cells.length; i++) { this.trialMark[tr.cells[i]] = seq2; this.trialVal[tr.cells[i]] = tr.vals[i]; }
          for (let i = 0; i < trials[0].cells.length; i++) {
            if (!agree[i]) continue;
            const c = trials[0].cells[i];
            if (this.trialMark[c] !== seq2 || this.trialVal[c] !== trials[0].vals[i]) agree[i] = 0;
          }
        }
        const setCells = [];
        for (let i = 0; i < trials[0].cells.length; i++) {
          const c = trials[0].cells[i];
          if (agree[i] && grid[c] === U) { grid[c] = trials[0].vals[i]; setCells.push(c); }
        }
        if (setCells.length > 0) {
          const seedLines = [li];
          { const seen = new Set([li]); for (const c of setCells) { const r = c / this.W | 0, co = this.H + (c % this.W); if (!seen.has(r)) { seen.add(r); seedLines.push(r); } if (!seen.has(co)) { seen.add(co); seedLines.push(co); } } }
          const st = this.propagate(grid, seedLines, null);
          if (st === 'contra') { this.bumpConflict(); return 'contra'; }
          if (this.out) return 'changed';
          roundChange = true; anyChange = true;
          if (this.countUnknown(grid) === 0) return this.verify(grid) ? 'solved' : 'contra';
        }
      }
      if (!roundChange) break;
    }
    return anyChange ? 'changed' : 'same';
  }

  // Trial one block start: apply it, propagate (capped), undo. Returns
  // {status, deduced, solved} (grid left filled when solved).
  trialBlock(grid, ln, starts, j, s) {
    const trail = [];
    if (!this.applyBlockStart(grid, ln, starts, j, s, trail)) {
      for (let i = trail.length - 1; i >= 0; i--) grid[trail[i]] = U;
      return { status: 'contra', deduced: 0, solved: false };
    }
    const seedLines = [];
    const seen = new Set();
    for (const c of trail) {
      const r = c / this.W | 0, co = this.H + (c % this.W);
      if (!seen.has(r)) { seen.add(r); seedLines.push(r); }
      if (!seen.has(co)) { seen.add(co); seedLines.push(co); }
    }
    let st = this.propagate(grid, seedLines, trail, 1500);
    if (st === 'ok' && this.countUnknown(grid) === 0) {
      if (this.verify(grid)) return { status: st, deduced: trail.length, solved: true };
      st = 'contra';
    }
    const deduced = trail.length;
    for (let i = trail.length - 1; i >= 0; i--) grid[trail[i]] = U;
    return { status: st, deduced, solved: false };
  }

  // Probe the BP candidate cells: trial both values of each; a contradicting value is
  // ruled out, and deductions common to both trials are sound. This catches wrong BP
  // guesses before the search dives on them. Returns 'contra' | 'solved' | 'ok'.
  probePending(grid, pend) {
    const unk = this.countUnknown(grid);
    const agree = new Int8Array(this.N);
    let anyFix = false;
    for (const [cell, val] of pend) {
      if (grid[cell] !== U) continue;
      if (this.out) return 'ok';
      const a = this.trial(grid, cell, val, unk);
      if (a.solved) return 'solved';
      const b = this.trial(grid, cell, val === F ? E : F, unk);
      if (b.solved) return 'solved';
      if (a.status === 'contra' && b.status === 'contra') return 'contra';
      if (a.status === 'contra') { this.applyTrial(grid, b); anyFix = true; continue; }
      if (b.status === 'contra') { this.applyTrial(grid, a); anyFix = true; continue; }
      const bmap = new Map();
      for (let i = 0; i < b.cells.length; i++) bmap.set(b.cells[i], b.vals[i]);
      for (let i = 0; i < a.cells.length; i++) {
        const c = a.cells[i];
        if (bmap.get(c) === a.vals[i] && grid[c] === U) agree[c] = a.vals[i];
      }
    }
    let applied = false;
    for (let c = 0; c < this.N; c++) if (agree[c] !== 0 && grid[c] === U) { grid[c] = agree[c]; applied = true; }
    if (applied || anyFix) {
      const st = this.propagate(grid, null, null);
      if (st === 'contra') return 'contra';
      if (this.countUnknown(grid) === 0) return this.verify(grid) ? 'solved' : 'contra';
    }
    return 'ok';
  }

  // BP-guided node processing (Phase A): branch on cells in BP-confidence order.
  // `pending` is the remaining decision list from the last BP run ([cell, value] pairs,
  // most confident first); each entry becomes one binary branch, so wrong BP guesses
  // backtrack like any other decision. When pending runs out, BP runs again.
  processNodeBP(grid, seed, depth, pending, msgs) {
    let unk = this.countUnknown(grid);
    if (unk <= 300) {
      const st = this.fullProbe(grid, seed, depth === 0);
      if (st === 'solved') return { kind: 'solved', grid };
      if (st === 'contra' || this.out) return { kind: 'dead' };
    } else {
      const st = this.propagate(grid, seed, null);
      if (st === 'contra') { this.bumpConflict(); return { kind: 'dead' }; }
      if (this.out) return { kind: 'dead' };
      if (this.countUnknown(grid) === 0) return this.verify(grid) ? { kind: 'solved', grid } : { kind: 'dead' };
    }
    unk = this.countUnknown(grid);
    if (unk === 0) return this.verify(grid) ? { kind: 'solved', grid } : { kind: 'dead' };
    let pend = pending;
    while (pend.length > 0 && grid[pend[0][0]] !== U) pend = pend.slice(1);
    let outMsgs = msgs;
    let pendFresh = false;
    if (pend.length === 0) {
      pendFresh = true;
      const bp = this.runBP(grid, depth === 0 ? this.bpCfg.root : this.bpCfg.deep, this.bpCfg.warm ? msgs : null);
      if (!bp) { this.bumpConflict(); return { kind: 'dead' }; }
      const belief = bp.belief;
      outMsgs = bp;
      if (this.out) return { kind: 'dead' };
      const scored = [];
      for (let c = 0; c < this.N; c++) {
        if (grid[c] !== U) continue;
        const conf = Math.abs(belief[c] - 0.5);
        if (conf >= 0.3) {
          let v = belief[c] >= 0.5 ? F : E;
          if (conf < 0.45 && this.rng() < 0.1) v = v === F ? E : F; // restart diversification
          scored.push([conf + Math.min(0.05, this.activity[c] * 0.001) + this.rng() * 0.02, c, v]);
        }
      }
      scored.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
      pend = scored.slice(0, 80).map(([, c, v]) => [c, v]);
      if (pend.length === 0) {
        // No confident cell: branch on the most uncertain one.
        let bestCell = -1, bestUnc = Infinity;
        for (let c = 0; c < this.N; c++) {
          if (grid[c] !== U) continue;
          const unc = Math.abs(belief[c] - 0.5);
          if (unc < bestUnc) { bestUnc = unc; bestCell = c; }
        }
        if (bestCell < 0) return this.verify(grid) ? { kind: 'solved', grid } : { kind: 'dead' };
        pend = [[bestCell, belief[bestCell] >= 0.5 ? F : E]];
      }
    }
    if (pendFresh && this.bpCfg.batch && unk > 300) {
      // Batch branching: apply the top BP cells as one decision; the sibling children
      // flip one batch cell each (least confident first), so a wrong BP batch is
      // undone cell by cell instead of by chronological backtracking over single cells.
      const batch = pend.slice(0, 30);
      const children = [];
      const mkChild = (flipIdx) => {
        const g = grid.slice();
        const seedLines = [];
        const seen = new Set();
        for (let k = 0; k < batch.length; k++) {
          const [c, v] = batch[k];
          g[c] = k === flipIdx ? (v === F ? E : F) : v;
          const r = c / this.W | 0, co = this.H + (c % this.W);
          if (!seen.has(r)) { seen.add(r); seedLines.push(r); }
          if (!seen.has(co)) { seen.add(co); seedLines.push(co); }
        }
        return { grid: g, seed: seedLines, pending: [], msgs: outMsgs };
      };
      children.push(mkChild(-1));
      for (let k = batch.length - 1; k >= 0; k--) children.push(mkChild(k));
      return { kind: 'branch', children, branchCell: batch[batch.length - 1][0] };
    }
    if (pendFresh && unk > 300) {
      const pr = this.probePending(grid, pend);
      if (pr === 'solved') return { kind: 'solved', grid };
      if (pr === 'contra') { this.bumpConflict(); return { kind: 'dead' }; }
      if (this.out) return { kind: 'dead' };
      pend = pend.filter(([c]) => grid[c] === U);
      if (pend.length === 0) return this.processNodeBP(grid, null, depth, [], outMsgs);
    }
    const [cell, val] = pend[0];
    const rest = pend.slice(1);
    const children = [val, val === F ? E : F].map((v) => {
      const g = grid.slice();
      g[cell] = v;
      return { grid: g, seed: [(cell / this.W | 0), this.H + (cell % this.W)], pending: rest, msgs: outMsgs };
    });
    return { kind: 'branch', children, branchCell: cell };
  }

  // Process one DFS node: probe, then branch. Returns solved/dead/branch outcome.
  processNode(grid, seed, depth) {
    if (depth > 12) {
      // Deep nodes: propagation only (probing is reserved for shallow nodes, where it
      // shapes the early choices; branch-block lookahead below still applies).
      const st = this.propagate(grid, seed, null);
      if (st === 'contra') { this.bumpConflict(); return { kind: 'dead' }; }
      if (this.out) return { kind: 'dead' };
      if (this.countUnknown(grid) === 0) return this.verify(grid) ? { kind: 'solved', grid } : { kind: 'dead' };
    } else {
      let st = this.fullProbe(grid, seed, depth === 0);
      if (st === 'solved') return { kind: 'solved', grid };
      if (st === 'contra' || this.out) return { kind: 'dead' };
      for (let iter = 0; iter < 3; iter++) {
        const bp = this.blockProbe(grid, depth === 0 ? 250000 : 80000);
        if (bp === 'solved') return { kind: 'solved', grid };
        if (bp === 'contra' || this.out) return { kind: 'dead' };
        if (bp === 'same') break;
        st = this.fullProbe(grid, null, false);
        if (st === 'solved') return { kind: 'solved', grid };
        if (st === 'contra' || this.out) return { kind: 'dead' };
      }
    }
    this.refreshStats(grid);
    if (this.out) return { kind: 'dead' };
    let bl = -1, bk = Infinity, bu = Infinity;
    for (let li = 0; li < this.lines.length; li++) {
      if (this.lineUnk[li] === 0) continue;
      const key = Math.min(this.lineTotal[li], 1e9);
      if (key < bk || (key === bk && this.lineUnk[li] < bu)) { bk = key; bu = this.lineUnk[li]; bl = li; }
    }
    if (bl < 0) return this.verify(grid) ? { kind: 'solved', grid } : { kind: 'dead' };
    if (this.lineTotal[bl] <= LINE_CAP) {
      const ln = this.lines[bl];
      for (let i = 0; i < ln.L; i++) this.buf[i] = grid[ln.start + i * ln.stride];
      this.work++;
      if (!solveLineB(this.buf, ln.L, ln.clue, this.outB)) { this.bumpConflict(); return { kind: 'dead' }; }
      const comps = enumDP(this.buf, ln.L, ln.clue, LINE_CAP);
      if (comps.length > 0 && comps.length <= LINE_CAP) {
        const scored = comps.map((comp, idx) => {
          let s = 0;
          for (let i = 0; i < ln.L; i++) {
            const cell = ln.start + i * ln.stride;
            if (grid[cell] !== U) continue;
            const p = Math.min(0.999, Math.max(0.001, this.cellProb[cell]));
            s += comp[i] === F ? Math.log(p) : Math.log(1 - p);
          }
          return [this.variant === 1 ? -s : s, idx, comp];
        });
        scored.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
        const children = scored.map(([, , comp]) => {
          const g = grid.slice();
          for (let i = 0; i < ln.L; i++) g[ln.start + i * ln.stride] = comp[i];
          return { grid: g, seed: [bl] };
        });
        return { kind: 'branch', children, branchCell: -1 };
      }
    }
    // Block branching with lookahead: trial every start of the most constrained blocks,
    // drop starts that contradict, and branch on the block whose starts deduce the most.
    for (let lookRound = 0; lookRound < 4; lookRound++) {
      const candBlocks = [];
      for (let li = 0; li < this.lines.length; li++) {
        if (this.lineUnk[li] === 0 || !this.lineStarts[li]) continue;
        const starts = this.lineStarts[li];
        for (let j = 0; j < starts.length; j++) {
          if (starts[j].length >= 2 && starts[j].length <= 14) candBlocks.push([starts[j].length, li, j]);
        }
      }
      if (candBlocks.length === 0) break;
      candBlocks.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
      let best = null;
      let applied = false;
      for (const [, li, j] of candBlocks.slice(0, 6)) {
        const ln = this.lines[li];
        const starts = this.lineStarts[li][j];
        const trials = [];
        let contraCount = 0;
        for (const s of starts) {
          const tr = this.trialBlock(grid, ln, this.lineStarts[li], j, s);
          if (tr.solved) return { kind: 'solved', grid };
          if (this.out) return { kind: 'dead' };
          if (tr.status === 'contra') contraCount++;
          else trials.push([tr.deduced, s]);
        }
        if (trials.length === 0) { this.conflictLine = li; this.bumpConflict(); return { kind: 'dead' }; }
        if (trials.length === 1) {
          const trail = [];
          this.applyBlockStart(grid, ln, this.lineStarts[li], j, trials[0][1], trail);
          const seedLines = [];
          const seen = new Set();
          for (const c of trail) {
            const r = c / this.W | 0, co = this.H + (c % this.W);
            if (!seen.has(r)) { seen.add(r); seedLines.push(r); }
            if (!seen.has(co)) { seen.add(co); seedLines.push(co); }
          }
          const st = this.propagate(grid, seedLines, null);
          if (st === 'contra') { this.bumpConflict(); return { kind: 'dead' }; }
          if (this.out) return { kind: 'dead' };
          if (this.countUnknown(grid) === 0) return this.verify(grid) ? { kind: 'solved', grid } : { kind: 'dead' };
          this.refreshStats(grid);
          applied = true;
          break;
        }
        let score = contraCount * 60;
        for (const [ded] of trials) score += ded + 1;
        if (!best || score > best.score) best = { score, li, j, trials };
      }
      if (applied) continue;
      if (!best) break;
      const ln = this.lines[best.li];
      const len = ln.clue[best.j];
      const scored = best.trials.map(([ded, s], idx) => {
        let sc = ded * 2;
        for (let i = s - 1; i <= s + len; i++) {
          if (i < 0 || i >= ln.L) continue;
          const cell = ln.start + i * ln.stride;
          if (grid[cell] !== U) continue;
          const p = Math.min(0.999, Math.max(0.001, this.cellProb[cell]));
          sc += i >= s && i < s + len ? Math.log(p) : Math.log(1 - p);
        }
        return [sc + this.rng() * 0.5, idx, s];
      });
      scored.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
      const children = [];
      let sawEmpty = false;
      for (const [, , s] of scored) {
        const g = grid.slice();
        const trail = [];
        if (!this.applyBlockStart(g, ln, this.lineStarts[best.li], best.j, s, trail)) continue;
        if (trail.length === 0) { sawEmpty = true; break; }
        const seed = [best.li];
        const seen = new Set([best.li]);
        for (const c of trail) {
          const r = c / this.W | 0, co = this.H + (c % this.W);
          if (!seen.has(r)) { seen.add(r); seed.push(r); }
          if (!seen.has(co)) { seen.add(co); seed.push(co); }
        }
        children.push({ grid: g, seed });
      }
      if (!sawEmpty && children.length > 0) return { kind: 'branch', children, branchCell: -1 };
      break;
    }
    // Cell branching: pick among the top-impact cells (restart randomization breaks ties
    // differently each restart; activity carries conflict history across restarts).
    const cand = [];
    for (let c = 0; c < this.N; c++) {
      if (grid[c] !== U) continue;
      cand.push([(this.impact[c] || 1) + this.activity[c] * 20, c]);
    }
    if (cand.length === 0) return { kind: 'dead' };
    cand.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    const top = cand.slice(0, Math.min(5, cand.length));
    const bestCell = top[Math.floor(this.rng() * top.length)][1];
    const p = this.cellProb[bestCell];
    let first = this.phase[bestCell] !== U ? this.phase[bestCell] : (p >= 0.5 ? F : E);
    if (this.rng() < 0.2) first = first === F ? E : F;
    const order = this.variant === 1 ? [first === F ? E : F, first] : [first, first === F ? E : F];
    const children = order.map((v) => {
      this.phase[bestCell] = v;
      const g = grid.slice();
      g[bestCell] = v;
      return { grid: g, seed: [(bestCell / this.W | 0), this.H + (bestCell % this.W)] };
    });
    return { kind: 'branch', children, branchCell: bestCell };
  }

  // Iterative DFS (explicit stack, so depth cannot overflow the call stack).
  dfs(rootGrid) {
    const stack = [{ grid: rootGrid, seed: null, depth: 0, children: null, idx: 0, branchCell: -1, pending: [], msgs: null }];
    while (stack.length > 0) {
      if (this.out || this.abort) return null;
      const fr = stack[stack.length - 1];
      if (fr.children === null) {
        this.nodes++;
        if (this.nodes > this.nodeLimit) { this.abort = true; return null; }
        const r = this.bpMode ? this.processNodeBP(fr.grid, fr.seed, fr.depth, fr.pending, fr.msgs) : this.processNode(fr.grid, fr.seed, fr.depth);
        if (r.kind === 'solved') return r.grid;
        if (r.kind === 'dead') { stack.pop(); continue; }
        fr.children = r.children; fr.branchCell = r.branchCell; fr.idx = 0;
      }
      if (fr.idx < fr.children.length) {
        const ch = fr.children[fr.idx++];
        stack.push({ grid: ch.grid, seed: ch.seed, depth: fr.depth + 1, children: null, idx: 0, branchCell: -1, pending: ch.pending ?? [], msgs: ch.msgs ?? null });
      } else {
        if (fr.branchCell >= 0) this.activity[fr.branchCell] += 2;
        stack.pop();
      }
    }
    return null;
  }

  // Belief propagation over the line factor graph. Returns per-cell beliefs, or null
  // when some line has no completion (grid contradictory). Deterministic: fixed update
  // order, damping 0.5, fixed iteration cap.
  runBP(grid, iters, init) {
    const { W, H, N } = this;
    const rowMsg = init ? init.row.slice() : new Float64Array(N).fill(0.5);
    const colMsg = init ? init.col.slice() : new Float64Array(N).fill(0.5);
    const cells = bpCells, wF = bpWF, wE = bpWE, out = bpOut;
    // Cell values are fixed for the whole BP run: snapshot them per line once.
    const lineCells = this.bpLineCells ?? (this.bpLineCells = this.lines.map(() => new Int8Array(MAXL)));
    for (let li = 0; li < this.lines.length; li++) {
      const ln = this.lines[li], lc = lineCells[li];
      let u = 0;
      for (let i = 0; i < ln.L; i++) { const v = grid[ln.idx[i]]; lc[i] = v; if (v === U) u++; }
      ln.unk = u;
    }
    const fillWeights = (ln, li, msg) => {
      const lc = lineCells[li];
      for (let i = 0; i < ln.L; i++) {
        const cv = lc[i];
        cells[i] = cv;
        if (cv === F) { wF[i] = 1; wE[i] = 0; }
        else if (cv === E) { wF[i] = 0; wE[i] = 1; }
        else { const m = msg[ln.idx[i]]; wF[i] = Math.max(m, 1e-9); wE[i] = Math.max(1 - m, 1e-9); }
      }
    };
    for (let it = 0; it < iters; it++) {
      let maxChange = 0;
      for (let y = 0; y < H; y++) {
        const ln = this.lines[y];
        if (ln.unk === 0) continue;
        fillWeights(ln, y, colMsg);
        this.work += 3;
        if (!lineMessage(cells, ln.L, ln.clue, wF, wE, out)) return null;
        for (let i = 0; i < ln.L; i++) {
          const c = ln.idx[i];
          const nv = 0.5 * rowMsg[c] + 0.5 * out[i];
          const ch = Math.abs(nv - rowMsg[c]);
          if (ch > maxChange) maxChange = ch;
          rowMsg[c] = nv;
        }
      }
      for (let x = 0; x < W; x++) {
        const ln = this.lines[H + x];
        if (ln.unk === 0) continue;
        fillWeights(ln, H + x, rowMsg);
        this.work += 3;
        if (!lineMessage(cells, ln.L, ln.clue, wF, wE, out)) return null;
        for (let i = 0; i < ln.L; i++) {
          const c = ln.idx[i];
          const nv = 0.5 * colMsg[c] + 0.5 * out[i];
          const ch = Math.abs(nv - colMsg[c]);
          if (ch > maxChange) maxChange = ch;
          colMsg[c] = nv;
        }
      }
      if (maxChange < 5e-3) break;
    }
    const belief = new Float64Array(N);
    for (let c = 0; c < N; c++) {
      if (grid[c] === F) { belief[c] = 1; continue; }
      if (grid[c] === E) { belief[c] = 0; continue; }
      const a = rowMsg[c] * colMsg[c], b = (1 - rowMsg[c]) * (1 - colMsg[c]);
      belief[c] = a / (a + b);
    }
    return { belief, row: rowMsg, col: colMsg };
  }

  // Resumable solve: runs the restart portfolio until the cumulative work
  // budget is reached, pausing only between restarts (a restart always runs
  // to its node limit, so the restart sequence, RNG streams and activity
  // evolution are identical to one long solve). The set allocator calls this
  // repeatedly with growing cumulative budgets, so work spent on a hard
  // puzzle in early rounds is never repeated.
  solveTo(cumBudget, variant, final) {
    const luby = (i) => { let k = 1; while ((1 << k) - 1 < i) k++; return i === (1 << k) - 1 ? 1 << (k - 1) : luby(i - (1 << (k - 1)) + 1); };
    if (!this.ss) {
      this.ss = { block: 0, ci: 0, k: 0, counters: [0, 0, 0, 0], totalNodes: 0, phase: 'A', bRestart: 1, bStartWork: -1, exhausted: false, solvedGrid: null };
      this.variant = variant;
    }
    const ss = this.ss;
    const cfgs = [{ root: 200, deep: 40, warm: true, batch: true }, { root: 60, deep: 15, warm: true }, { root: 120, deep: 40, warm: true, batch: true }, { root: 200, deep: 25, warm: true }];
    this.budget = Infinity;
    this.out = false;
    if (ss.phase === 'A') {
      this.bpMode = true;
      outer: while (ss.block < 4) {
        while (ss.ci < 4) {
          this.bpCfg = cfgs[ss.ci];
          while (ss.k < (cfgs[ss.ci].batch ? 6 : 3)) {
            if (this.work >= cumBudget) break outer;
            ss.counters[ss.ci]++;
            const restart = ss.counters[ss.ci];
            this.nodes = 0; this.abort = false;
            this.nodeLimit = 400 * luby(restart);
            this.rngState = (this.puzzleHash ^ Math.imul(restart, 2654435761) ^ (variant * 0x85ebca6b)) >>> 0;
            const r = this.dfs(new Int8Array(this.N));
            ss.totalNodes += this.nodes;
            ss.k++;
            if (r) { ss.solvedGrid = r; break outer; }
            if (!this.abort) { ss.exhausted = true; break outer; }
          }
          ss.ci++; ss.k = 0;
        }
        ss.block++; ss.ci = 0; ss.k = 0;
      }
      if (ss.solvedGrid) return { grid: ss.solvedGrid, solved: true, work: this.work, nodes: ss.totalNodes, restarts: ss.counters[0] + ss.counters[1] + ss.counters[2] + ss.counters[3] };
      if (ss.block >= 4 || ss.exhausted) { ss.phase = 'B'; ss.bStartWork = this.work; }
      else if (!final) return { grid: null, solved: false, work: this.work, nodes: ss.totalNodes, restarts: ss.counters[0] + ss.counters[1] + ss.counters[2] + ss.counters[3] };
    }
    if (ss.phase === 'B') {
      this.bpMode = false;
      // Phase B (probing search) converts work to time more slowly, so its
      // cumulative work is capped harder than the BP phase.
      while (this.work < cumBudget && this.work - ss.bStartWork < 500000) {
        this.nodes = 0; this.abort = false;
        this.nodeLimit = 400 * luby(ss.bRestart);
        this.rngState = (this.puzzleHash ^ Math.imul(ss.bRestart, 2654435761) ^ (variant * 0x85ebca6b)) >>> 0;
        const r = this.dfs(new Int8Array(this.N));
        ss.totalNodes += this.nodes;
        ss.bRestart++;
        if (r) return { grid: r, solved: true, work: this.work, nodes: ss.totalNodes, restarts: ss.bRestart };
        if (!this.abort) break;
        for (let i = 0; i < this.N; i++) this.activity[i] *= 0.9;
      }
      if (this.work - ss.bStartWork >= 500000) ss.phase = 'done';
      if (!final && ss.phase !== 'done') return { grid: null, solved: false, work: this.work, nodes: ss.totalNodes, restarts: ss.bRestart };
    }
    if (!final) return { grid: null, solved: false, work: this.work, nodes: ss.totalNodes, restarts: -1 };
    this.nodes = ss.totalNodes;
    // Fallback: probing fixpoint of a fresh grid, unknowns filled by probability.
    const g2 = new Int8Array(this.N);
    this.budget = this.work + 80000; this.out = false;
    const st = this.fullProbe(g2, null, true);
    if (st === 'solved') return { grid: g2, solved: true, work: this.work, nodes: this.nodes, restarts: -1 };
    this.refreshStats(g2);
    for (let c = 0; c < this.N; c++) if (g2[c] === U) g2[c] = this.cellProb[c] >= 0.5 ? F : E;
    return { grid: g2, solved: this.verify(g2), work: this.work, nodes: this.nodes, restarts: -1 };
  }

  solve(budget, variant) {
    return this.solveTo(budget, variant, true);
  }
}

return Solver;
})();

// ================= Solver B: CDCL, local search, batch bisection =================
const SolverB = (() => {
// Exact line DP core shared with solver A, plus an adaptive root (chunked
// belief propagation, PAWS local search, exact LNS finisher), an
// assumption CDCL search with clause learning, batch bisection search
// with Luby restarts, and a probing DFS fallback.

const U = 0, F = 1, E = 2;
const CAP = 1e12; // cap for completion counts (ratios and minima stay meaningful)
const LINE_CAP = 24; // branch over a line's completions when it has at most this many
const TRIAL_CAP = 800; // max line solves per probing trial (partial deductions stay sound)

// ---------- puzzle parsing ----------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { W: w, H: h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

// ---------- line DP (scratch buffers reused by every call) ----------
const MAXL = 128, MAXK = 64;
const sF = new Uint8Array((MAXK + 1) * (MAXL + 1));
const sB = new Uint8Array((MAXK + 1) * (MAXL + 2));
const sFC = new Float64Array((MAXK + 1) * (MAXL + 1));
const sBC = new Float64Array((MAXK + 1) * (MAXL + 2));
const pF = new Int32Array(MAXL + 1), pE = new Int32Array(MAXL + 1), mark = new Int32Array(MAXL + 1);
const fillWays = new Float64Array(MAXL);

// Boolean line solve: writes into out the value every valid completion agrees on (U if both
// occur). Returns false on contradiction. Leaves the F/B tables ready for enumDP.
const sFW = new Float64Array((MAXK + 1) * (MAXL + 1));
const sBW = new Float64Array((MAXK + 1) * (MAXL + 2));
const sCT = new Float64Array((MAXK + 1) * (MAXL + 1));
function solveLineB(cells, L, clue, out) {
  const k = clue.length;
  let firstF = L, lastF = -1;
  for (let i = 0; i < L; i++) {
    pE[i + 1] = pE[i] + (cells[i] === E ? 1 : 0);
    if (cells[i] === F) { if (i < firstF) firstF = i; lastF = i; }
  }
  const W1 = L + 1, W2 = L + 2;
  fillRanges(L, clue, k);
  const pre = preArr;
  for (let i = 0; i <= L; i++) sF[i] = i <= firstF ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    const i0 = pre[j] + j - 1;
    for (let i = 0; i < i0; i++) sF[base + i] = 0;
    let prevOk = sF[base + Math.max(1, i0) - 1];
    for (let i = Math.max(1, i0); i <= L; i++) {
      let ok = 0;
      if (cells[i - 1] !== F && prevOk) ok = 1;
      else {
        const s = i - len;
        if (s >= 0 && pE[i] - pE[s] === 0) {
          if (j === 1) { if (sF[s]) ok = 1; }
          else if (s >= 1 && cells[s - 1] !== F && sF[prev + s - 1]) ok = 1;
        }
      }
      sF[base + i] = ok;
      prevOk = ok;
    }
  }
  if (!sF[k * W1 + L]) return false;
  const kb = k * W2;
  for (let i = 0; i <= L; i++) sB[kb + i] = i > lastF ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, next = (j + 1) * W2;
    const i1 = maxSArr[j];
    for (let i = L; i > i1; i--) sB[base + i] = 0;
    let nextOk = sB[base + Math.min(L - 1, i1) + 1];
    for (let i = Math.min(L - 1, i1); i >= 0; i--) {
      let ok = 0;
      if (cells[i] !== F && nextOk) ok = 1;
      else {
        const e = i + len;
        if (e <= L && pE[e] - pE[i] === 0) {
          if (j === k - 1) { if (sB[kb + e]) ok = 1; }
          else if (e < L && cells[e] !== F && sB[next + e + 1]) ok = 1;
        }
      }
      sB[base + i] = ok;
      nextOk = ok;
    }
  }
  for (let i = 0; i <= L; i++) mark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = minSArr[j]; s <= maxSArr[j]; s++) {
      if (pE[s + len] - pE[s] !== 0) continue;
      if (j === 0) { if (!sF[s]) continue; }
      else if (s < 1 || cells[s - 1] === F || !sF[j * W1 + s - 1]) continue;
      const e = s + len;
      if (j === k - 1) { if (!sB[kb + e]) continue; }
      else if (e >= L || cells[e] === F || !sB[(j + 1) * W2 + e + 1]) continue;
      mark[s]++; mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const canF = run > 0;
    let canE = false;
    if (cells[c] !== F) {
      for (let j = 0; j <= k; j++) if (sF[j * W1 + c] && sB[j * W2 + c + 1]) { canE = true; break; }
    }
    if (!canF && !canE) return false;
    out[c] = canF && canE ? U : canF ? F : E;
  }
  return true;
}

function solveLineFull(cells, L, clue, probOut) {
  const k = clue.length;
  for (let i = 0; i < L; i++) { pF[i + 1] = pF[i] + (cells[i] === F ? 1 : 0); pE[i + 1] = pE[i] + (cells[i] === E ? 1 : 0); }
  const W1 = L + 1, W2 = L + 2;
  for (let i = 0; i <= L; i++) { sF[i] = pF[i] === 0 ? 1 : 0; sFC[i] = sF[i]; }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    sF[base] = 0; sFC[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = 0, ways = 0;
      if (cells[i - 1] !== F && sF[base + i - 1]) { ok = 1; ways = sFC[base + i - 1]; }
      const s = i - len;
      if (s >= 0 && pE[i] - pE[s] === 0) {
        if (j === 1) { if (sF[s]) { ok = 1; ways += sFC[s]; } }
        else if (s >= 1 && cells[s - 1] !== F && sF[prev + s - 1]) { ok = 1; ways += sFC[prev + s - 1]; }
      }
      sF[base + i] = ok; sFC[base + i] = ways > CAP ? CAP : ways;
    }
  }
  if (!sF[k * W1 + L]) return 0;
  const kb = k * W2;
  for (let i = 0; i <= L; i++) { sB[kb + i] = pF[L] - pF[i] === 0 ? 1 : 0; sBC[kb + i] = sB[kb + i]; }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, next = (j + 1) * W2;
    sB[base + L] = 0; sBC[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0, ways = 0;
      if (cells[i] !== F && sB[base + i + 1]) { ok = 1; ways = sBC[base + i + 1]; }
      const e = i + len;
      if (e <= L && pE[e] - pE[i] === 0) {
        if (j === k - 1) { if (sB[kb + e]) { ok = 1; ways += sBC[kb + e]; } }
        else if (e < L && cells[e] !== F && sB[next + e + 1]) { ok = 1; ways += sBC[next + e + 1]; }
      }
      sB[base + i] = ok; sBC[base + i] = ways > CAP ? CAP : ways;
    }
  }
  for (let c = 0; c < L; c++) fillWays[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (pE[s + len] - pE[s] !== 0) continue;
      let lw;
      if (j === 0) { if (!sF[s]) continue; lw = sFC[s]; }
      else { if (s < 1 || cells[s - 1] === F || !sF[j * W1 + s - 1]) continue; lw = sFC[j * W1 + s - 1]; }
      const e = s + len;
      let rw;
      if (j === k - 1) { if (!sB[kb + e]) continue; rw = sBC[kb + e]; }
      else { if (e >= L || cells[e] === F || !sB[(j + 1) * W2 + e + 1]) continue; rw = sBC[(j + 1) * W2 + e + 1]; }
      let w = lw * rw; if (w > CAP) w = CAP;
      for (let c = s; c < e; c++) { fillWays[c] += w; if (fillWays[c] > CAP) fillWays[c] = CAP; }
    }
  }
  const total = sFC[k * W1 + L];
  for (let c = 0; c < L; c++) probOut[c] = total > 0 ? Math.min(1, fillWays[c] / total) : 0;
  return total;
}

// Enumerate a line's completions (at most cap+1) using the F/B tables of the last line solve.
function enumDP(cells, L, clue, cap) {
  const k = clue.length, W1 = L + 1, W2 = L + 2, kb = k * W2;
  const results = [];
  const cur = new Int8Array(L);
  const rec = (j, pos) => {
    if (results.length > cap) return;
    if (j === k) { for (let i = pos; i < L; i++) cur[i] = E; results.push(cur.slice()); return; }
    const len = clue[j];
    for (let s = pos; s + len <= L; s++) {
      if (pE[s + len] - pE[s] !== 0) continue;
      if (j === 0) { if (!sF[s]) continue; }
      else if (s < 1 || cells[s - 1] === F || !sF[j * W1 + s - 1]) continue;
      const e = s + len;
      if (j === k - 1) { if (!sB[kb + e]) continue; }
      else if (e >= L || cells[e] === F || !sB[(j + 1) * W2 + e + 1]) continue;
      for (let i = pos; i < s; i++) cur[i] = E;
      for (let i = s; i < e; i++) cur[i] = F;
      if (j < k - 1) { cur[e] = E; rec(j + 1, e + 1); } else rec(j + 1, e);
      if (results.length > cap) return;
    }
  };
  rec(0, 0);
  return results;
}

// ---------- belief propagation (weighted line DP) ----------

// Factor-to-variable message for one line: out[c] = P(cell c filled) under the line's
// completions weighted by wF/wE (the perpendicular messages). Returns false when the
// line has no completion of positive weight (the grid is contradictory).
const bwCache = new Float64Array((MAXL + 1) * (MAXL + 1));
const bwJ = new Float64Array((MAXK + 1) * (MAXL + 1));
const bwGen = new Int32Array((MAXL + 1) * (MAXL + 1));
let bwCallGen = 0;
const bpCells = new Int8Array(MAXL), bpWF = new Float64Array(MAXL), bpWE = new Float64Array(MAXL), bpOut = new Float64Array(MAXL);
const lsMF = new Int32Array((MAXK + 1) * (MAXL + 1)), lsMB = new Int32Array((MAXK + 1) * (MAXL + 2));
const lsPreF = new Int32Array(MAXL + 1), lsPreE = new Int32Array(MAXL + 1);
const lsCF = new Int32Array(MAXL), lsCE = new Int32Array(MAXL);
const lsArgF = new Float64Array((MAXK + 1) * (MAXL + 1)), lsPreFd = new Float64Array(MAXL + 1);
const ABORT = { abort: true };
const preArr = new Int32Array(MAXK + 1), minSArr = new Int32Array(MAXK + 1), maxSArr = new Int32Array(MAXK + 1);
function fillRanges(L, clue, k) {
  preArr[0] = 0;
  for (let j = 0; j < k; j++) preArr[j + 1] = preArr[j] + clue[j];
  for (let j = 0; j <= k; j++) { minSArr[j] = preArr[j] + j; maxSArr[j] = L - (preArr[k] - preArr[j]) - (k - j - 1); }
}

function lineMessage(cells, L, clue, wF, wE, out) {
  const k = clue.length, W1 = L + 1, W2 = L + 2;
  // Block weights are recomputed by the forward DP, the backward DP and the
  // contribution pass; caching them per call keeps every float result identical
  // (same products, same summation order) at a fraction of the cost.
  const gen = ++bwCallGen;
  const blockW = (s, e) => {
    const key = s * W1 + e;
    if (bwGen[key] === gen) return bwCache[key];
    let p = 1;
    for (let i = s; i < e; i++) { p *= wF[i]; if (p === 0) break; }
    bwCache[key] = p; bwGen[key] = gen;
    return p;
  };
  fillRanges(L, clue, k);
  const pre = preArr;
  sFW[0] = 1;
  for (let i = 1; i <= L; i++) sFW[i] = sFW[i - 1] * wE[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    const bwBase = (j - 1) * W1;
    for (let s = minSArr[j - 1]; s <= maxSArr[j - 1]; s++) bwJ[bwBase + s] = blockW(s, s + len);
    const i0 = pre[j] + j - 1;
    for (let i = 0; i < i0; i++) sFW[base + i] = 0;
    let prevV = sFW[base + Math.max(1, i0) - 1];
    for (let i = Math.max(1, i0); i <= L; i++) {
      let v = prevV * wE[i - 1];
      const s = i - len;
      if (s >= minSArr[j - 1] && s <= maxSArr[j - 1]) {
        const bw = bwJ[bwBase + s];
        if (bw > 0) {
          const left = j === 1 ? sFW[s] : s >= 1 ? sFW[prev + s - 1] * wE[s - 1] : 0;
          v += left * bw;
        }
      }
      sFW[base + i] = v;
      prevV = v;
    }
  }
  const kb = k * W2;
  sBW[kb + L] = 1;
  for (let i = L - 1; i >= 0; i--) sBW[kb + i] = sBW[kb + i + 1] * wE[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, next = (j + 1) * W2;
    const i1 = maxSArr[j];
    for (let i = L; i > i1; i--) sBW[base + i] = 0;
    const bwBase = j * W1;
    let nextV = sBW[base + Math.min(L - 1, i1) + 1];
    for (let i = Math.min(L - 1, i1); i >= 0; i--) {
      let v = nextV * wE[i];
      const e = i + len;
      if (i >= minSArr[j] && i <= maxSArr[j]) {
        const bw = bwJ[bwBase + i];
        if (bw > 0) {
          const right = j === k - 1 ? sBW[kb + e] : e < L ? sBW[next + e + 1] * wE[e] : 0;
          v += bw * right;
        }
      }
      sBW[base + i] = v;
      nextV = v;
    }
  }
  if (sFW[k * W1 + L] === 0) return false;
  // Per-placement contributions: contrib[j][s] = weight of block j starting at s.
  for (let j = 0; j < k; j++) {
    const len = clue[j], base = j * W1;
    for (let s = 0; s < minSArr[j]; s++) sCT[base + s] = 0;
    for (let s = maxSArr[j] + 1; s + len <= L; s++) sCT[base + s] = 0;
    for (let s = minSArr[j]; s <= maxSArr[j]; s++) {
      const e = s + len;
      const bw = bwJ[j * W1 + s];
      if (bw === 0) { sCT[base + s] = 0; continue; }
      const left = j === 0 ? sFW[s] : s >= 1 ? sFW[j * W1 + s - 1] * wE[s - 1] : 0;
      if (left === 0) { sCT[base + s] = 0; continue; }
      const right = j === k - 1 ? sBW[kb + e] : e < L ? sBW[(j + 1) * W2 + e + 1] * wE[e] : 0;
      sCT[base + s] = left * bw * right;
    }
  }
  for (let c = 0; c < L; c++) {
    if (cells[c] === F) { out[c] = 1; continue; }
    if (cells[c] === E) { out[c] = 0; continue; }
    let mE = 0;
    for (let j = 0; j <= k; j++) mE += sFW[j * W1 + c] * sBW[j * W2 + c + 1];
    let mF = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j], base = j * W1;
      for (let s = Math.max(0, c - len + 1); s <= c && s + len <= L; s++) mF += sCT[base + s];
    }
    mF /= Math.max(wF[c], 1e-300);
    const p = mF / (mF + mE);
    out[c] = Math.min(1 - 1e-6, Math.max(1e-6, p));
  }
  return true;
}

// ---------- solver ----------
class Solver {
  constructor(p) {
    this.p = p; this.W = p.W; this.H = p.H; this.N = p.W * p.H;
    this.work = 0; this.budget = Infinity; this.out = false;
    this.nodes = 0; this.nodeLimit = Infinity; this.abort = false;
    this.lines = [];
    for (let y = 0; y < p.H; y++) {
      const idx = new Int32Array(p.W);
      for (let x = 0; x < p.W; x++) idx[x] = y * p.W + x;
      this.lines.push({ start: y * p.W, stride: 1, L: p.W, clue: p.rows[y], row: true, idx });
    }
    for (let x = 0; x < p.W; x++) {
      const idx = new Int32Array(p.H);
      for (let y = 0; y < p.H; y++) idx[y] = y * p.W + x;
      this.lines.push({ start: x, stride: p.W, L: p.H, clue: p.cols[x], row: false, idx });
    }
    this.buf = new Int8Array(MAXL); this.outB = new Int8Array(MAXL);
    this.inQ = new Uint8Array(this.lines.length);
    this.lineTotal = new Float64Array(this.lines.length);
    this.lineUnk = new Int32Array(this.lines.length);
    this.lineProb = this.lines.map((ln) => new Float64Array(ln.L));
    this.lineSnap = this.lines.map((ln) => new Int8Array(ln.L).fill(-1));
    this.lineStarts = this.lines.map(() => null); // per line: feasible starts per block
    this.lineMinStarts = new Int32Array(this.lines.length).fill(999);
    this.lineMinBlock = new Int32Array(this.lines.length).fill(-1);
    this.cellProb = new Float64Array(this.N);
    this.activity = new Float64Array(this.N);
    this.phase = new Int8Array(this.N);
    this.impact = new Float64Array(this.N);
    this.trialMark = new Int32Array(this.N);
    this.trialVal = new Int8Array(this.N);
    this.trialSeq = 0;
    this.conflictLine = -1;
    this.lineCache = new Map();
    // Numeric open-addressing line cache: packs are base-3 digits per 22-cell segment.
    this.lcSize = 1 << 20;
    this.lcMask = this.lcSize - 1;
    this.lcLi = new Int32Array(this.lcSize).fill(-1);
    this.lcP = new Float64Array(this.lcSize * 4);
    this.lcOut = new Float64Array(this.lcSize * 4);
    this.lcOk = new Uint8Array(this.lcSize);
    this.packSeg = new Int8Array(this.N * 2);
    this.packW = new Float64Array(this.N * 2);
    {
      const pow3 = [1];
      for (let i = 1; i < 24; i++) pow3.push(pow3[i - 1] * 3);
      for (let li = 0; li < this.lines.length; li++) {
        const ln = this.lines[li];
        const segLen = [Math.min(22, ln.L), Math.min(22, Math.max(0, ln.L - 22)), Math.min(22, Math.max(0, ln.L - 44)), Math.max(0, ln.L - 66)];
        for (let i = 0; i < ln.L; i++) {
          const seg = i < 22 ? 0 : i < 44 ? 1 : i < 66 ? 2 : 3;
          const posInSeg = i - seg * 22;
          const w = pow3[segLen[seg] - 1 - posInSeg];
          const c = ln.idx[i];
          const slot = ln.row ? c * 2 : c * 2 + 1;
          this.packSeg[slot] = seg;
          this.packW[slot] = w;
        }
      }
    }
    this.cacheHits = 0; this.cacheMiss = 0;
    this.belief = null; this.lsGrid = null; this.bpMsgs = null; this.rootGrid = null;
    this.bpMode = false;
    this.variant = 0;
    this.rngState = 1;
    // Deterministic per-puzzle hash (seeds restart randomization).
    let h = 2166136261 >>> 0;
    const mix = (v) => { h ^= v + 0x9e3779b9; h = Math.imul(h, 16777619) >>> 0; };
    mix(p.W); mix(p.H);
    for (const c of p.rows) for (const v of c) mix(v);
    for (const c of p.cols) for (const v of c) mix(v);
    this.puzzleHash = h >>> 0;
  }

  rng() { // mulberry32
    this.rngState = (this.rngState + 0x6d2b79f5) >>> 0;
    let t = this.rngState;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  // Propagate line solving to a fixpoint. seed: array of line indices, or null for all.
  // Returns 'ok' or 'contra'; appends every newly set cell to changed (when given).
  // Stops early (status 'ok', this.out set) when the work budget is spent, or when the
  // optional local work cap (line solves in this call) is hit: partial deductions are sound.
  lcHash(li, p0, p1, p2, p3) {
    let h = li * 2654435761;
    h = Math.imul(h ^ (p0 | 0), 2654435761);
    h = Math.imul(h ^ (p1 | 0), 2654435761);
    h = Math.imul(h ^ (p2 | 0), 2654435761);
    h = Math.imul(h ^ (p3 | 0), 2654435761);
    return h & this.lcMask;
  }
  // Returns 1 hit-ok (outB filled), 0 hit-contra, -1 miss.
  lcGet(li, p0, p1, p2, p3, ln) {
    let slot = this.lcHash(li, p0, p1, p2, p3);
    for (let probe = 0; probe < 32; probe++) {
      const s = (slot + probe) & this.lcMask;
      if (this.lcLi[s] === -1) return -1;
      const b = s * 4;
      if (this.lcLi[s] === li && this.lcP[b] === p0 && this.lcP[b + 1] === p1 && this.lcP[b + 2] === p2 && this.lcP[b + 3] === p3) {
        if (!this.lcOk[s]) return 0;
        for (let seg = 0; seg < 4; seg++) {
          let p = this.lcOut[b + seg];
          const end = Math.min(ln.L, seg * 22 + 22);
          for (let i = end - 1; i >= seg * 22; i--) {
            const d = p % 3;
            this.outB[i] = d;
            p = (p - d) / 3;
          }
        }
        return 1;
      }
    }
    return -1;
  }
  lcSet(li, p0, p1, p2, p3, ok, ln) {
    let slot = this.lcHash(li, p0, p1, p2, p3);
    for (let probe = 0; probe < 32; probe++) {
      const s = (slot + probe) & this.lcMask;
      const b = s * 4;
      if (this.lcLi[s] === -1 || (this.lcLi[s] === li && this.lcP[b] === p0 && this.lcP[b + 1] === p1 && this.lcP[b + 2] === p2 && this.lcP[b + 3] === p3) || probe === 31) {
        this.lcLi[s] = li;
        this.lcP[b] = p0; this.lcP[b + 1] = p1; this.lcP[b + 2] = p2; this.lcP[b + 3] = p3;
        this.lcOk[s] = ok ? 1 : 0;
        if (ok) {
          let q0 = 0, q1 = 0, q2 = 0, q3 = 0;
          for (let i = 0; i < ln.L; i++) {
            const c = ln.idx[i];
            const slotW = ln.row ? c * 2 : c * 2 + 1;
            const seg = this.packSeg[slotW];
            const wv = this.outB[i] * this.packW[slotW];
            if (seg === 0) q0 += wv; else if (seg === 1) q1 += wv; else if (seg === 2) q2 += wv; else q3 += wv;
          }
          this.lcOut[b] = q0; this.lcOut[b + 1] = q1; this.lcOut[b + 2] = q2; this.lcOut[b + 3] = q3;
        }
        return;
      }
    }
  }
  propagate(grid, seed, changed, localCap) {
    this.inQ.fill(0);
    const q = [];
    const push = (li) => { if (!this.inQ[li]) { this.inQ[li] = 1; q.push(li); } };
    if (seed === null) for (let li = 0; li < this.lines.length; li++) push(li);
    else for (const li of seed) push(li);
    let local = 0;
    while (q.length > 0) {
      const li = q.pop(); this.inQ[li] = 0;
      const ln = this.lines[li];
      let unk = 0;
      for (let i = 0; i < ln.L; i++) { const v = grid[ln.start + i * ln.stride]; this.buf[i] = v; if (v === U) unk++; }
      if (unk === 0) {
        // Full line: check its clue directly instead of running the DP.
        let j = 0, run = 0, bad = false;
        for (let i = 0; i <= ln.L; i++) {
          if (i < ln.L && this.buf[i] === F) run++;
          else if (run > 0) { if (ln.clue[j] !== run) { bad = true; break; } j++; run = 0; }
        }
        if (bad || j !== ln.clue.length) { this.conflictLine = li; return 'contra'; }
        continue;
      }
      this.work++; local++;
      if (this.work > this.budget) { this.out = true; return 'ok'; }
      if (localCap !== undefined && local > localCap) return 'ok';
      {
        let p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        for (let i = 0; i < ln.L; i++) { const v = this.buf[i]; if (i < 22) p0 = p0 * 3 + v; else if (i < 44) p1 = p1 * 3 + v; else if (i < 66) p2 = p2 * 3 + v; else p3 = p3 * 3 + v; }
        const hit = this.lcGet(li, p0, p1, p2, p3, ln);
        if (hit >= 0) {
          this.cacheHits++;
          if (hit === 0) { this.conflictLine = li; return 'contra'; }
        } else {
          this.cacheMiss++;
          const okLine = solveLineB(this.buf, ln.L, ln.clue, this.outB);
          this.lcSet(li, p0, p1, p2, p3, okLine, ln);
          if (!okLine) { this.conflictLine = li; return 'contra'; }
        }
      }
      for (let i = 0; i < ln.L; i++) {
        const v = this.outB[i];
        if (v !== U && this.buf[i] === U) {
          const cell = ln.start + i * ln.stride;
          grid[cell] = v;
          if (changed) changed.push(cell);
          push(ln.row ? this.H + (cell % this.W) : (cell / this.W | 0));
        }
      }
    }
    return 'ok';
  }

  countUnknown(grid) { let n = 0; for (let i = 0; i < this.N; i++) if (grid[i] === U) n++; return n; }

  verify(grid) {
    const { W, H } = this;
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    const clueOf = (get, n) => { const o = []; let r = 0; for (let i = 0; i < n; i++) { if (get(i) === F) r++; else if (r) { o.push(r); r = 0; } } if (r) o.push(r); return o; };
    for (let y = 0; y < H; y++) if (!same(clueOf((x) => grid[y * W + x], W), this.p.rows[y])) return false;
    for (let x = 0; x < W; x++) if (!same(clueOf((y) => grid[y * W + x], H), this.p.cols[x])) return false;
    return true;
  }

  // Refresh per-line completion totals and per-cell combined fill probabilities.
  // Lines whose cells match their snapshot keep their cached stats.
  refreshStats(grid) {
    for (let li = 0; li < this.lines.length; li++) {
      const ln = this.lines[li], snap = this.lineSnap[li];
      let same = true, unk = 0;
      for (let i = 0; i < ln.L; i++) { const v = grid[ln.start + i * ln.stride]; this.buf[i] = v; if (v === U) unk++; if (snap[i] !== v) same = false; }
      this.lineUnk[li] = unk;
      if (same) continue;
      for (let i = 0; i < ln.L; i++) snap[i] = this.buf[i];
      if (unk === 0) { this.lineTotal[li] = 1; this.lineMinStarts[li] = 999; this.lineStarts[li] = null; continue; }
      this.work += 24;
      this.lineTotal[li] = solveLineFull(this.buf, ln.L, ln.clue, this.lineProb[li]);
      // Feasible starts per block, from the DP tables solveLineFull just computed.
      const k = ln.clue.length, W1 = ln.L + 1, W2 = ln.L + 2, kb = k * W2;
      const starts = [];
      let minS = 999, minB = -1;
      for (let j = 0; j < k; j++) {
        const len = ln.clue[j], list = [];
        for (let s = 0; s + len <= ln.L; s++) {
          if (pE[s + len] - pE[s] !== 0) continue;
          if (j === 0) { if (!sF[s]) continue; }
          else if (s < 1 || this.buf[s - 1] === F || !sF[j * W1 + s - 1]) continue;
          const e = s + len;
          if (j === k - 1) { if (!sB[kb + e]) continue; }
          else if (e >= ln.L || this.buf[e] === F || !sB[(j + 1) * W2 + e + 1]) continue;
          list.push(s);
        }
        starts.push(list);
        if (list.length > 1 && list.length < minS) { minS = list.length; minB = j; }
      }
      this.lineStarts[li] = starts;
      this.lineMinStarts[li] = minS;
      this.lineMinBlock[li] = minB;
    }
    for (let c = 0; c < this.N; c++) {
      if (grid[c] === F) { this.cellProb[c] = 1; continue; }
      if (grid[c] === E) { this.cellProb[c] = 0; continue; }
      const pr = Math.min(0.999, Math.max(0.001, this.lineProb[c / this.W | 0][c % this.W]));
      const pc = Math.min(0.999, Math.max(0.001, this.lineProb[this.H + (c % this.W)][c / this.W | 0]));
      const o = (pr / (1 - pr)) * (pc / (1 - pc));
      this.cellProb[c] = o / (1 + o);
    }
  }

  // One probing trial on the grid itself with an undo trail: set cell=value, propagate
  // (capped), record the deduced cells and their values, then undo. No grid copies.
  // Returns {status, cells, vals, solved} where solved means the trial filled the grid
  // consistently (the grid is left filled in that case).
  trial(grid, cell, value, unk) {
    const trail = [cell];
    grid[cell] = value;
    const st = this.propagate(grid, [(cell / this.W | 0), this.H + (cell % this.W)], trail, TRIAL_CAP);
    if (st === 'ok' && trail.length >= unk && this.verify(grid)) {
      return { status: st, cells: trail, vals: null, solved: true };
    }
    const vals = new Int8Array(trail.length);
    for (let i = 0; i < trail.length; i++) vals[i] = grid[trail[i]];
    for (let i = trail.length - 1; i >= 0; i--) grid[trail[i]] = U;
    const status = st === 'ok' && trail.length >= unk ? 'contra' : st;
    return { status, cells: trail, vals, solved: false };
  }

  // Apply a trial's recorded deductions to the grid.
  applyTrial(grid, t) {
    for (let i = 0; i < t.cells.length; i++) grid[t.cells[i]] = t.vals[i];
  }

  // Set every cell implied by "block j of line ln starts at s": the block cells filled,
  // and empty cells from the previous block's latest possible end to s, and from s+len
  // to the next block's earliest possible start. (Block cells plus separators alone do
  // not pin the block when a neighbour block could occupy the same filled cells.)
  // Appends set cells to trail; returns false if a known cell conflicts.
  applyBlockStart(grid, ln, starts, j, s, trail) {
    const len = ln.clue[j];
    const prevMaxEnd = j === 0 ? 0 : Math.max(...starts[j - 1]) + ln.clue[j - 1];
    const nextMinStart = j === ln.clue.length - 1 ? ln.L : Math.min(...starts[j + 1]);
    const setC = (idx, v) => {
      const c = ln.start + idx * ln.stride;
      if (grid[c] === U) { grid[c] = v; trail.push(c); return true; }
      return grid[c] === v;
    };
    // Empty cells before the block: from the previous block's latest end to s, and in
    // any case the separator cell s-1 (the previous block may reach past it in other
    // completions, so it is not always inside that range).
    const beforeFrom = s === 0 ? 0 : Math.min(prevMaxEnd, s - 1);
    for (let i = beforeFrom; i < s; i++) if (!setC(i, E)) return false;
    for (let i = s; i < s + len; i++) if (!setC(i, F)) return false;
    const afterTo = Math.min(ln.L, Math.max(nextMinStart, s + len + 1));
    for (let i = s + len; i < afterTo; i++) if (!setC(i, E)) return false;
    return true;
  }

  bumpConflict() {
    if (this.conflictLine < 0) return;
    const ln = this.lines[this.conflictLine];
    for (let i = 0; i < ln.L; i++) this.activity[ln.start + i * ln.stride] += 1;
    this.conflictLine = -1;
  }

  // Probing to a fixpoint: unknown cells tried both ways; a contradicting value is ruled
  // out, cells both trials agree on are set. A line worklist plus per-cell version stamps
  // keep re-probing local: a cell is re-tried only after its row or column changed.
  // At the root every line is queued; in child nodes only lines touched since the parent
  // (which was already at a probing fixpoint) are queued. Probing completeness affects
  // only search size, never correctness. Returns 'solved' | 'contra' | 'stuck'.
  fullProbe(grid, seed, isRoot) {
    const lineVer = new Int32Array(this.lines.length);
    const stamp = new Int32Array(this.N).fill(-1);
    const bump = (cells) => { for (const c of cells) { lineVer[c / this.W | 0]++; lineVer[this.H + (c % this.W)]++; } };
    const linesOf = (cells) => {
      const out = [], seen = new Set();
      for (const c of cells) {
        const r = c / this.W | 0, co = this.H + (c % this.W);
        if (!seen.has(r)) { seen.add(r); out.push(r); }
        if (!seen.has(co)) { seen.add(co); out.push(co); }
      }
      return out;
    };
    const changed0 = [];
    let st = this.propagate(grid, seed, changed0);
    if (st === 'contra') { this.bumpConflict(); return 'contra'; }
    if (this.out) return 'stuck';
    bump(changed0);
    let unk = this.countUnknown(grid);
    if (unk === 0) return this.verify(grid) ? 'solved' : 'contra';
    const inQ = new Uint8Array(this.lines.length);
    const q = [];
    const pushLine = (li) => { if (!inQ[li]) { inQ[li] = 1; q.push(li); } };
    if (isRoot) for (let li = 0; li < this.lines.length; li++) pushLine(li);
    else { if (seed) for (const li of seed) pushLine(li); for (const li of linesOf(changed0)) pushLine(li); }
    while (q.length > 0) {
      const li = q.pop(); inQ[li] = 0;
      const ln = this.lines[li];
      for (let i = 0; i < ln.L; i++) {
        const cell = ln.start + i * ln.stride;
        if (grid[cell] !== U) continue;
        const sv = lineVer[cell / this.W | 0] * 1000 + lineVer[this.H + (cell % this.W)];
        if (stamp[cell] === sv) continue;
        stamp[cell] = sv;
        const a = this.trial(grid, cell, F, unk);
        if (a.solved) return 'solved';
        if (this.out) return 'stuck';
        const b = this.trial(grid, cell, E, unk);
        if (b.solved) return 'solved';
        if (this.out) return 'stuck';
        this.impact[cell] = a.cells.length * b.cells.length;
        if (a.status === 'contra' && b.status === 'contra') { this.bumpConflict(); return 'contra'; }
        let setCells = null;
        if (a.status === 'contra' || b.status === 'contra') {
          const src = a.status === 'contra' ? b : a;
          this.applyTrial(grid, src);
          setCells = src.cells;
        } else {
          // Intersect: set cells both trials deduced the same way.
          const seq = ++this.trialSeq;
          for (let i = 0; i < b.cells.length; i++) { this.trialMark[b.cells[i]] = seq; this.trialVal[b.cells[i]] = b.vals[i]; }
          setCells = [];
          for (let i = 0; i < a.cells.length; i++) {
            const c = a.cells[i];
            if (grid[c] === U && this.trialMark[c] === seq && this.trialVal[c] === a.vals[i]) { grid[c] = a.vals[i]; setCells.push(c); }
          }
        }
        if (setCells.length > 0) {
          bump(setCells);
          const more = [];
          st = this.propagate(grid, linesOf(setCells), more);
          if (st === 'contra') { this.bumpConflict(); return 'contra'; }
          if (this.out) return 'stuck';
          bump(more);
          for (const l2 of linesOf(setCells)) pushLine(l2);
          for (const l2 of linesOf(more)) pushLine(l2);
          unk -= setCells.length + more.length;
          if (unk === 0) return this.verify(grid) ? 'solved' : 'contra';
        }
      }
    }
    return 'stuck';
  }

  // Block probing: for blocks with few feasible starts, trial every start; starts that
  // contradict are ruled out, and cells every surviving start agrees on are set. Much
  // stronger than single-cell probing on large sparse puzzles. Returns 'changed' |
  // 'same' | 'contra' | 'solved'. Work-capped by a deterministic trial budget.
  blockProbe(grid, workCap) {
    const workStart = this.work;
    let anyChange = false;
    for (let round = 0; round < 20; round++) {
      this.refreshStats(grid);
      if (this.out) return anyChange ? 'changed' : 'same';
      // Candidate blocks: 2..6 feasible starts, fewest first.
      const cand = [];
      for (let li = 0; li < this.lines.length; li++) {
        if (this.lineUnk[li] === 0 || !this.lineStarts[li]) continue;
        const starts = this.lineStarts[li];
        for (let j = 0; j < starts.length; j++) {
          if (starts[j].length >= 2 && starts[j].length <= 6) cand.push([starts[j].length, li, j]);
        }
      }
      cand.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
      let roundChange = false;
      for (const [, li, j] of cand) {
        if (this.work - workStart > workCap || this.out) break;
        const ln = this.lines[li];
        const len = ln.clue[j];
        const starts = this.lineStarts[li][j];
        // Re-validate starts against the current grid (it may have changed this round).
        const live = starts.filter((s) => {
          for (let i = s; i < s + len; i++) if (grid[ln.start + i * ln.stride] === E) return false;
          if (s > 0 && grid[ln.start + (s - 1) * ln.stride] === F) return false;
          if (s + len < ln.L && grid[ln.start + (s + len) * ln.stride] === F) return false;
          return true;
        });
        if (live.length === 0) { this.conflictLine = li; this.bumpConflict(); return 'contra'; }
        if (live.length === 1) {
          const s = live[0];
          const trail = [];
          if (!this.applyBlockStart(grid, ln, this.lineStarts[li], j, s, trail)) { this.conflictLine = li; this.bumpConflict(); return 'contra'; }
          if (trail.length > 0) {
            const seedLines = [li];
            { const seen = new Set([li]); for (const c of trail) { const r = c / this.W | 0, co = this.H + (c % this.W); if (!seen.has(r)) { seen.add(r); seedLines.push(r); } if (!seen.has(co)) { seen.add(co); seedLines.push(co); } } }
            const st = this.propagate(grid, seedLines, trail);
            if (st === 'contra') { this.bumpConflict(); return 'contra'; }
            if (this.out) return 'changed';
            roundChange = true; anyChange = true;
            if (this.countUnknown(grid) === 0) return this.verify(grid) ? 'solved' : 'contra';
          }
          continue;
        }
        // Trial every live start.
        const trials = [];
        let contraAll = true;
        for (const s of live) {
          const trail = [];
          if (!this.applyBlockStart(grid, ln, this.lineStarts[li], j, s, trail)) {
            for (let i = trail.length - 1; i >= 0; i--) grid[trail[i]] = U;
            continue; // start infeasible against the current grid
          }
          const seedLines = [li];
          { const seen = new Set([li]); for (const c of trail) { const r = c / this.W | 0, co = this.H + (c % this.W); if (!seen.has(r)) { seen.add(r); seedLines.push(r); } if (!seen.has(co)) { seen.add(co); seedLines.push(co); } } }
          let st = this.propagate(grid, seedLines, trail, TRIAL_CAP);
          if (st === 'ok' && this.countUnknown(grid) === 0) {
            if (this.verify(grid)) return 'solved';
            st = 'contra';
          }
          const vals = new Int8Array(trail.length);
          for (let i = 0; i < trail.length; i++) vals[i] = grid[trail[i]];
          for (let i = trail.length - 1; i >= 0; i--) grid[trail[i]] = U;
          if (this.out) return anyChange ? 'changed' : 'same';
          if (st === 'ok') { contraAll = false; trials.push({ cells: trail, vals }); }
        }
        if (contraAll) { this.conflictLine = li; this.bumpConflict(); return 'contra'; }
        if (trials.length === 1) {
          this.applyTrial(grid, trials[0]);
          const seedLines = [li];
          { const seen = new Set([li]); for (const c of trials[0].cells) { const r = c / this.W | 0, co = this.H + (c % this.W); if (!seen.has(r)) { seen.add(r); seedLines.push(r); } if (!seen.has(co)) { seen.add(co); seedLines.push(co); } } }
          const st = this.propagate(grid, seedLines, null);
          if (st === 'contra') { this.bumpConflict(); return 'contra'; }
          if (this.out) return 'changed';
          roundChange = true; anyChange = true;
          if (this.countUnknown(grid) === 0) return this.verify(grid) ? 'solved' : 'contra';
          continue;
        }
        // Intersect across surviving starts: keep cells every trial set the same way.
        // agree[i] stays 1 only while every trial so far set trials[0].cells[i] to the
        // same value; once a trial disagrees or omits the cell, it drops out for good.
        const agree = new Uint8Array(trials[0].cells.length).fill(1);
        for (let t = 1; t < trials.length; t++) {
          const tr = trials[t];
          const seq2 = ++this.trialSeq;
          for (let i = 0; i < tr.cells.length; i++) { this.trialMark[tr.cells[i]] = seq2; this.trialVal[tr.cells[i]] = tr.vals[i]; }
          for (let i = 0; i < trials[0].cells.length; i++) {
            if (!agree[i]) continue;
            const c = trials[0].cells[i];
            if (this.trialMark[c] !== seq2 || this.trialVal[c] !== trials[0].vals[i]) agree[i] = 0;
          }
        }
        const setCells = [];
        for (let i = 0; i < trials[0].cells.length; i++) {
          const c = trials[0].cells[i];
          if (agree[i] && grid[c] === U) { grid[c] = trials[0].vals[i]; setCells.push(c); }
        }
        if (setCells.length > 0) {
          const seedLines = [li];
          { const seen = new Set([li]); for (const c of setCells) { const r = c / this.W | 0, co = this.H + (c % this.W); if (!seen.has(r)) { seen.add(r); seedLines.push(r); } if (!seen.has(co)) { seen.add(co); seedLines.push(co); } } }
          const st = this.propagate(grid, seedLines, null);
          if (st === 'contra') { this.bumpConflict(); return 'contra'; }
          if (this.out) return 'changed';
          roundChange = true; anyChange = true;
          if (this.countUnknown(grid) === 0) return this.verify(grid) ? 'solved' : 'contra';
        }
      }
      if (!roundChange) break;
    }
    return anyChange ? 'changed' : 'same';
  }

  // Trial one block start: apply it, propagate (capped), undo. Returns
  // {status, deduced, solved} (grid left filled when solved).
  trialBlock(grid, ln, starts, j, s) {
    const trail = [];
    if (!this.applyBlockStart(grid, ln, starts, j, s, trail)) {
      for (let i = trail.length - 1; i >= 0; i--) grid[trail[i]] = U;
      return { status: 'contra', deduced: 0, solved: false };
    }
    const seedLines = [];
    const seen = new Set();
    for (const c of trail) {
      const r = c / this.W | 0, co = this.H + (c % this.W);
      if (!seen.has(r)) { seen.add(r); seedLines.push(r); }
      if (!seen.has(co)) { seen.add(co); seedLines.push(co); }
    }
    let st = this.propagate(grid, seedLines, trail, 1500);
    if (st === 'ok' && this.countUnknown(grid) === 0) {
      if (this.verify(grid)) return { status: st, deduced: trail.length, solved: true };
      st = 'contra';
    }
    const deduced = trail.length;
    for (let i = trail.length - 1; i >= 0; i--) grid[trail[i]] = U;
    return { status: st, deduced, solved: false };
  }

  // Process one DFS node: probe, then branch. Returns solved/dead/branch outcome.
  processNode(grid, seed, depth) {
    if (depth > 12) {
      // Deep nodes: propagation only (probing is reserved for shallow nodes, where it
      // shapes the early choices; branch-block lookahead below still applies).
      const st = this.propagate(grid, seed, null);
      if (st === 'contra') { this.bumpConflict(); return { kind: 'dead' }; }
      if (this.out) return { kind: 'dead' };
      if (this.countUnknown(grid) === 0) return this.verify(grid) ? { kind: 'solved', grid } : { kind: 'dead' };
    } else {
      let st = this.fullProbe(grid, seed, depth === 0);
      if (st === 'solved') return { kind: 'solved', grid };
      if (st === 'contra' || this.out) return { kind: 'dead' };
      for (let iter = 0; iter < 3; iter++) {
        const bp = this.blockProbe(grid, depth === 0 ? 250000 : 80000);
        if (bp === 'solved') return { kind: 'solved', grid };
        if (bp === 'contra' || this.out) return { kind: 'dead' };
        if (bp === 'same') break;
        st = this.fullProbe(grid, null, false);
        if (st === 'solved') return { kind: 'solved', grid };
        if (st === 'contra' || this.out) return { kind: 'dead' };
      }
    }
    this.refreshStats(grid);
    if (this.out) return { kind: 'dead' };
    let bl = -1, bk = Infinity, bu = Infinity;
    for (let li = 0; li < this.lines.length; li++) {
      if (this.lineUnk[li] === 0) continue;
      const key = Math.min(this.lineTotal[li], 1e9);
      if (key < bk || (key === bk && this.lineUnk[li] < bu)) { bk = key; bu = this.lineUnk[li]; bl = li; }
    }
    if (bl < 0) return this.verify(grid) ? { kind: 'solved', grid } : { kind: 'dead' };
    if (this.lineTotal[bl] <= LINE_CAP) {
      const ln = this.lines[bl];
      for (let i = 0; i < ln.L; i++) this.buf[i] = grid[ln.start + i * ln.stride];
      this.work++;
      if (!solveLineB(this.buf, ln.L, ln.clue, this.outB)) { this.bumpConflict(); return { kind: 'dead' }; }
      const comps = enumDP(this.buf, ln.L, ln.clue, LINE_CAP);
      if (comps.length > 0 && comps.length <= LINE_CAP) {
        const scored = comps.map((comp, idx) => {
          let s = 0;
          for (let i = 0; i < ln.L; i++) {
            const cell = ln.start + i * ln.stride;
            if (grid[cell] !== U) continue;
            const p = Math.min(0.999, Math.max(0.001, this.cellProb[cell]));
            s += comp[i] === F ? Math.log(p) : Math.log(1 - p);
          }
          return [this.variant === 1 ? -s : s, idx, comp];
        });
        scored.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
        const children = scored.map(([, , comp]) => {
          const g = grid.slice();
          for (let i = 0; i < ln.L; i++) g[ln.start + i * ln.stride] = comp[i];
          return { grid: g, seed: [bl] };
        });
        return { kind: 'branch', children, branchCell: -1 };
      }
    }
    // Block branching with lookahead: trial every start of the most constrained blocks,
    // drop starts that contradict, and branch on the block whose starts deduce the most.
    for (let lookRound = 0; lookRound < 4; lookRound++) {
      const candBlocks = [];
      for (let li = 0; li < this.lines.length; li++) {
        if (this.lineUnk[li] === 0 || !this.lineStarts[li]) continue;
        const starts = this.lineStarts[li];
        for (let j = 0; j < starts.length; j++) {
          if (starts[j].length >= 2 && starts[j].length <= 14) candBlocks.push([starts[j].length, li, j]);
        }
      }
      if (candBlocks.length === 0) break;
      candBlocks.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
      let best = null;
      let applied = false;
      for (const [, li, j] of candBlocks.slice(0, 6)) {
        const ln = this.lines[li];
        const starts = this.lineStarts[li][j];
        const trials = [];
        let contraCount = 0;
        for (const s of starts) {
          const tr = this.trialBlock(grid, ln, this.lineStarts[li], j, s);
          if (tr.solved) return { kind: 'solved', grid };
          if (this.out) return { kind: 'dead' };
          if (tr.status === 'contra') contraCount++;
          else trials.push([tr.deduced, s]);
        }
        if (trials.length === 0) { this.conflictLine = li; this.bumpConflict(); return { kind: 'dead' }; }
        if (trials.length === 1) {
          const trail = [];
          this.applyBlockStart(grid, ln, this.lineStarts[li], j, trials[0][1], trail);
          const seedLines = [];
          const seen = new Set();
          for (const c of trail) {
            const r = c / this.W | 0, co = this.H + (c % this.W);
            if (!seen.has(r)) { seen.add(r); seedLines.push(r); }
            if (!seen.has(co)) { seen.add(co); seedLines.push(co); }
          }
          const st = this.propagate(grid, seedLines, null);
          if (st === 'contra') { this.bumpConflict(); return { kind: 'dead' }; }
          if (this.out) return { kind: 'dead' };
          if (this.countUnknown(grid) === 0) return this.verify(grid) ? { kind: 'solved', grid } : { kind: 'dead' };
          this.refreshStats(grid);
          applied = true;
          break;
        }
        let score = contraCount * 60;
        for (const [ded] of trials) score += ded + 1;
        if (!best || score > best.score) best = { score, li, j, trials };
      }
      if (applied) continue;
      if (!best) break;
      const ln = this.lines[best.li];
      const len = ln.clue[best.j];
      const scored = best.trials.map(([ded, s], idx) => {
        let sc = ded * 2;
        for (let i = s - 1; i <= s + len; i++) {
          if (i < 0 || i >= ln.L) continue;
          const cell = ln.start + i * ln.stride;
          if (grid[cell] !== U) continue;
          const p = Math.min(0.999, Math.max(0.001, this.cellProb[cell]));
          sc += i >= s && i < s + len ? Math.log(p) : Math.log(1 - p);
        }
        return [sc + this.rng() * 0.5, idx, s];
      });
      scored.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
      const children = [];
      let sawEmpty = false;
      for (const [, , s] of scored) {
        const g = grid.slice();
        const trail = [];
        if (!this.applyBlockStart(g, ln, this.lineStarts[best.li], best.j, s, trail)) continue;
        if (trail.length === 0) { sawEmpty = true; break; }
        const seed = [best.li];
        const seen = new Set([best.li]);
        for (const c of trail) {
          const r = c / this.W | 0, co = this.H + (c % this.W);
          if (!seen.has(r)) { seen.add(r); seed.push(r); }
          if (!seen.has(co)) { seen.add(co); seed.push(co); }
        }
        children.push({ grid: g, seed });
      }
      if (!sawEmpty && children.length > 0) return { kind: 'branch', children, branchCell: -1 };
      break;
    }
    // Cell branching: pick among the top-impact cells (restart randomization breaks ties
    // differently each restart; activity carries conflict history across restarts).
    const cand = [];
    for (let c = 0; c < this.N; c++) {
      if (grid[c] !== U) continue;
      cand.push([(this.impact[c] || 1) + this.activity[c] * 20, c]);
    }
    if (cand.length === 0) return { kind: 'dead' };
    cand.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    const top = cand.slice(0, Math.min(5, cand.length));
    const bestCell = top[Math.floor(this.rng() * top.length)][1];
    const p = this.cellProb[bestCell];
    let first = this.phase[bestCell] !== U ? this.phase[bestCell] : (p >= 0.5 ? F : E);
    if (this.rng() < 0.2) first = first === F ? E : F;
    const order = this.variant === 1 ? [first === F ? E : F, first] : [first, first === F ? E : F];
    const children = order.map((v) => {
      this.phase[bestCell] = v;
      const g = grid.slice();
      g[bestCell] = v;
      return { grid: g, seed: [(bestCell / this.W | 0), this.H + (bestCell % this.W)] };
    });
    return { kind: 'branch', children, branchCell: bestCell };
  }

  // Iterative DFS (explicit stack, so depth cannot overflow the call stack).
  dfs(rootGrid) {
    const stack = [{ grid: rootGrid, seed: null, depth: 0, children: null, idx: 0, branchCell: -1, pending: [], msgs: null }];
    while (stack.length > 0) {
      if (this.out || this.abort) return null;
      const fr = stack[stack.length - 1];
      if (fr.children === null) {
        this.nodes++;
        if (this.nodes > this.nodeLimit) { this.abort = true; return null; }
        const r = this.processNode(fr.grid, fr.seed, fr.depth);
        if (r.kind === 'solved') return r.grid;
        if (r.kind === 'dead') { stack.pop(); continue; }
        fr.children = r.children; fr.branchCell = r.branchCell; fr.idx = 0;
      }
      if (fr.idx < fr.children.length) {
        const ch = fr.children[fr.idx++];
        stack.push({ grid: ch.grid, seed: ch.seed, depth: fr.depth + 1, children: null, idx: 0, branchCell: -1, pending: ch.pending ?? [], msgs: ch.msgs ?? null });
      } else {
        if (fr.branchCell >= 0) this.activity[fr.branchCell] += 2;
        stack.pop();
      }
    }
    return null;
  }

  // Belief propagation over the line factor graph, residual-scheduled: a line is
  // recomputed only when its input messages moved since its last computation.
  // Deterministic queue order. `iters` is a sweep budget: at most iters*(W+H)
  // message computations. Damping 0.25 (tuned: less damping polarizes better here).
  runBP(grid, iters, init) {
    const { W, H, N } = this;
    const rowMsg = init ? init.row.slice() : new Float64Array(N).fill(0.5);
    const colMsg = init ? init.col.slice() : new Float64Array(N).fill(0.5);
    const cells = bpCells, wF = bpWF, wE = bpWE, out = bpOut;
    const lineCells = this.bpLineCells ?? (this.bpLineCells = this.lines.map(() => new Int8Array(MAXL)));
    const NL = this.lines.length;
    for (let li = 0; li < NL; li++) {
      const ln = this.lines[li], lc = lineCells[li];
      let u = 0;
      for (let i = 0; i < ln.L; i++) { const v = grid[ln.idx[i]]; lc[i] = v; if (v === U) u++; }
      ln.unk = u;
    }
    const residual = new Float64Array(NL).fill(1);
    const inQ = new Uint8Array(NL);
    const q = [];
    for (let li = 0; li < NL; li++) if (this.lines[li].unk > 0) { inQ[li] = 1; q.push(li); }
    const maxMsg = Math.max(200, iters * NL);
    let msgCount = 0;
    let qhead = 0;
    const DAMP = 0.25, EPS = 2e-4;
    while (qhead < q.length && msgCount < maxMsg) {
      const li = q[qhead++]; inQ[li] = 0;
      if (residual[li] < EPS && msgCount > 0) continue;
      residual[li] = 0;
      const ln = this.lines[li];
      const msg = ln.row ? colMsg : rowMsg;
      const tgt = ln.row ? rowMsg : colMsg;
      const lc = lineCells[li];
      for (let i = 0; i < ln.L; i++) {
        const cv = lc[i];
        cells[i] = cv;
        if (cv === F) { wF[i] = 1; wE[i] = 0; }
        else if (cv === E) { wF[i] = 0; wE[i] = 1; }
        else { const m = msg[ln.idx[i]]; wF[i] = Math.max(m, 1e-9); wE[i] = Math.max(1 - m, 1e-9); }
      }
      this.work += 3;
      msgCount++;
      if (!lineMessage(cells, ln.L, ln.clue, wF, wE, out)) return null;
      for (let i = 0; i < ln.L; i++) {
        const c = ln.idx[i];
        const nv = DAMP * tgt[c] + (1 - DAMP) * out[i];
        const ch = Math.abs(nv - tgt[c]);
        tgt[c] = nv;
        if (ch > EPS) {
          const pli = ln.row ? H + (c % W) : (c / W | 0);
          if (ch > residual[pli]) residual[pli] = ch;
          if (!inQ[pli] && this.lines[pli].unk > 0) { inQ[pli] = 1; q.push(pli); }
        }
      }
    }
    const belief = new Float64Array(N);
    for (let c = 0; c < N; c++) {
      if (grid[c] === F) { belief[c] = 1; continue; }
      if (grid[c] === E) { belief[c] = 0; continue; }
      const a = rowMsg[c] * colMsg[c], b = (1 - rowMsg[c]) * (1 - colMsg[c]);
      belief[c] = a / (a + b);
    }
    return { belief, row: rowMsg, col: colMsg };
  }

  // ---------- local search (PAWS + line moves) ----------
  // Min-plus line DP: forcedF/forcedE = min flips to satisfy the line with the cell
  // forced; returns the line's min flip cost against the current grid.
  lineForced(ln, grid, outF, outE) {
    const L = ln.L, clue = ln.clue, k = clue.length, W1 = L + 1, W2 = L + 2, idx = ln.idx;
    const INF = 1e9;
    const mF = lsMF, mB = lsMB, preF = lsPreF, preE = lsPreE, cF = lsCF, cE = lsCE;
    for (let i = 0; i < L; i++) { const v = grid[idx[i]]; cF[i] = v === F ? 0 : 1; cE[i] = v === E ? 0 : 1; preF[i + 1] = preF[i] + cF[i]; preE[i + 1] = preE[i] + cE[i]; }
    for (let i = 0; i <= L; i++) mF[i] = preE[i];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
      mF[base] = INF;
      for (let i = 1; i <= L; i++) {
        let best = mF[base + i - 1] + cE[i - 1];
        const s = i - len;
        if (s >= 0) {
          const left = j === 1 ? mF[s] : s >= 1 ? mF[prev + s - 1] + cE[s - 1] : INF;
          const v = left + preF[i] - preF[s];
          if (v < best) best = v;
        }
        mF[base + i] = best;
      }
    }
    const kb = k * W2;
    for (let i = 0; i <= L; i++) mB[kb + i] = preE[L] - preE[i];
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j], base = j * W2, next = (j + 1) * W2;
      mB[base + L] = INF;
      for (let i = L - 1; i >= 0; i--) {
        let best = mB[base + i + 1] + cE[i];
        const e = i + len;
        if (e <= L) {
          const right = j === k - 1 ? mB[kb + e] : e < L ? mB[next + e + 1] + cE[e] : INF;
          const v = preF[e] - preF[i] + right;
          if (v < best) best = v;
        }
        mB[base + i] = best;
      }
    }
    for (let c = 0; c < L; c++) {
      let bE = INF;
      for (let j = 0; j <= k; j++) { const v = mF[j * W1 + c] + cE[c] + mB[j * W2 + c + 1]; if (v < bE) bE = v; }
      outE[c] = bE;
      outF[c] = INF;
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        const e = s + len;
        const left = j === 0 ? mF[s] : s >= 1 ? mF[j * W1 + s - 1] + cE[s - 1] : INF;
        if (left >= INF) continue;
        const right = j === k - 1 ? mB[kb + e] : e < L ? mB[(j + 1) * W2 + e + 1] + cE[e] : INF;
        const v = left + preF[e] - preF[s] + right;
        for (let c = s; c < e; c++) if (v < outF[c]) outF[c] = v;
      }
    }
    return mF[k * W1 + L];
  }

  lineArgmin(ln, cF, cE, out) {
    const L = ln.L, clue = ln.clue, k = clue.length, W1 = L + 1;
    const f = lsArgF, pf = lsPreFd;
    for (let i = 0; i < L; i++) pf[i + 1] = pf[i] + cF[i];
    let runE = 0;
    f[0] = 0;
    for (let i = 1; i <= L; i++) { runE += cE[i - 1]; f[i] = runE; }
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
      f[base] = 1e18;
      for (let i = 1; i <= L; i++) {
        let best = f[base + i - 1] + cE[i - 1];
        const s = i - len;
        if (s >= 0) {
          const left = j === 1 ? f[s] : s >= 1 ? f[prev + s - 1] + cE[s - 1] : 1e18;
          const v = left + pf[i] - pf[s];
          if (v < best) best = v;
        }
        f[base + i] = best;
      }
    }
    for (let t = 0; t < L; t++) out[t] = E;
    let j = k, i = L;
    while (j > 0 && i > 0) {
      const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
      const s = i - len;
      let placed = false;
      if (s >= 0) {
        const left = j === 1 ? f[s] : s >= 1 ? f[prev + s - 1] + cE[s - 1] : 1e18;
        if (Math.abs(left + pf[i] - pf[s] - f[base + i]) < 1e-9) {
          for (let t = s; t < i; t++) out[t] = F;
          i = j === 1 ? s : s - 1; j--; placed = true;
        }
      }
      if (!placed) i--;
    }
  }

  // PAWS local search from a complete grid. Deterministic (seeded rng, step budget).
  // Returns {best, bestGrid, steps, solved}. Work charged 4 units per step.
  localSearch(grid, belief, maxSteps, seed) {
    const s = this;
    this.rngState = seed >>> 0;
    const NL = s.lines.length;
    const fF = s.lines.map((ln) => new Int32Array(ln.L));
    const fE = s.lines.map((ln) => new Int32Array(ln.L));
    const lc = new Int32Array(NL);
    const wgt = new Float64Array(NL).fill(1);
    let total = 0;
    for (let li = 0; li < NL; li++) { lc[li] = s.lineForced(s.lines[li], grid, fF[li], fE[li]); total += lc[li]; }
    let best = total, bestGrid = grid.slice();
    const tabu = new Int32Array(s.N).fill(-1000000000);
    let steps = 0, sinceImprove = 0;
    const deltaOf = (c) => {
      const r = c / s.W | 0, co = s.H + (c % s.W);
      const ri = c % s.W, ci = c / s.W | 0;
      if (grid[c] === F) return wgt[r] * (fE[r][ri] - 1 - lc[r]) + wgt[co] * (fE[co][ci] - 1 - lc[co]);
      return wgt[r] * (fF[r][ri] - 1 - lc[r]) + wgt[co] * (fF[co][ci] - 1 - lc[co]);
    };
    const applyFlip = (c) => {
      grid[c] = grid[c] === F ? E : F;
      tabu[c] = steps;
      const r = c / s.W | 0, co = s.H + (c % s.W);
      total -= lc[r] + lc[co];
      lc[r] = s.lineForced(s.lines[r], grid, fF[r], fE[r]);
      lc[co] = s.lineForced(s.lines[co], grid, fF[co], fE[co]);
      total += lc[r] + lc[co];
    };
    const cF = new Float64Array(MAXL), cE = new Float64Array(MAXL), comp = new Int8Array(MAXL);
    const lineMove = () => {
      const viol = [];
      for (let li = 0; li < NL; li++) if (lc[li] > 0) viol.push(li);
      if (!viol.length) return;
      const li = viol[(s.rng() * viol.length) | 0];
      const ln = s.lines[li];
      for (let i = 0; i < ln.L; i++) {
        const c = ln.idx[i];
        const pli = ln.row ? s.H + (c % s.W) : (c / s.W | 0);
        const pi = ln.row ? (c / s.W | 0) : (c % s.W);
        const d = wgt[pli] * (fF[pli][pi] - fE[pli][pi]);
        cF[i] = d > 0 ? d : 0; cE[i] = d < 0 ? -d : 0;
        if (belief) { const b = belief[c]; cF[i] += (1 - b) * 0.01; cE[i] += b * 0.01; }
      }
      s.lineArgmin(ln, cF, cE, comp);
      let changed = false;
      for (let i = 0; i < ln.L; i++) { const c = ln.idx[i]; if (grid[c] !== comp[i]) { grid[c] = comp[i]; changed = true; tabu[c] = steps; } }
      if (!changed) return;
      total -= lc[li];
      lc[li] = s.lineForced(ln, grid, fF[li], fE[li]);
      total += lc[li];
      for (let i = 0; i < ln.L; i++) {
        const c = ln.idx[i];
        const pli = ln.row ? s.H + (c % s.W) : (c / s.W | 0);
        total -= lc[pli];
        lc[pli] = s.lineForced(s.lines[pli], grid, fF[pli], fE[pli]);
        total += lc[pli];
      }
    };
    while (total > 0 && steps < maxSteps) {
      steps++; sinceImprove++;
      s.work += 4;
      if (sinceImprove % 400 === 0) {
        if (s.rng() < 0.85) { for (let li = 0; li < NL; li++) if (lc[li] > 0) wgt[li] += 1; }
        else { for (let li = 0; li < NL; li++) if (wgt[li] > 1) wgt[li] -= 1; }
      }
      if (steps % 25 === 0) {
        lineMove();
        if (total < best) { best = total; bestGrid = grid.slice(); sinceImprove = 0; }
        continue;
      }
      let li = -1;
      for (let tries = 0; tries < 30; tries++) { const cand = (s.rng() * NL) | 0; if (lc[cand] > 0) { li = cand; break; } }
      if (li < 0) { for (let i = 0; i < NL; i++) if (lc[i] > 0) { li = i; break; } if (li < 0) break; }
      const ln = s.lines[li];
      let cell = -1;
      if (s.rng() < 0.08) {
        cell = ln.idx[(s.rng() * ln.L) | 0];
      } else {
        let bestD = Infinity, ties = 0;
        for (let i = 0; i < ln.L; i++) {
          const c = ln.idx[i];
          const d = deltaOf(c);
          if (steps - tabu[c] < 10 && total + d >= best) continue;
          if (d < bestD - 1e-9) { bestD = d; cell = c; ties = 1; }
          else if (d < bestD + 1e-9) { ties++; if (s.rng() < 1 / ties) cell = c; }
        }
        if (cell < 0) cell = ln.idx[(s.rng() * ln.L) | 0];
      }
      applyFlip(cell);
      if (total < best) { best = total; bestGrid = grid.slice(); sinceImprove = 0; }
    }
    return { best, bestGrid, steps, solved: best === 0 && s.verify(bestGrid) };
  }

  // ---------- assumption CDCL: BP/LS assumptions + line reasons + learning ----------
  cdclInit() {
    const N = this.N;
    this.cVal = new Int8Array(N);
    this.cLevel = new Int32Array(N);
    this.cReason = new Int32Array(N).fill(-1);
    this.cSnapLine = new Int32Array(N).fill(-1);
    this.cSnap = new Array(N).fill(null);
    this.cSnapPack = new Float64Array(N * 4);
    this.cDep = new Array(N).fill(null);
    this.cDepMemo = new Map(); this.cConfMemo = new Map();
    this.cSeen2 = new Uint8Array(N);
    this.cSeen = new Uint8Array(N);
    this.cTrail = [];
    this.cTrailLim = [];
    this.cQhead = 0;
    this.clauses = [];
    this.watch = Array.from({ length: N * 2 }, () => []);
    this.cAct = new Float64Array(N);
    this.cHeap = [];
    this.cHeapPos = new Int32Array(N).fill(-1);
    this.cPhase = new Int8Array(N);
    this.cInLineQ = new Uint8Array(this.lines.length);
    this.cLineQ = [];
    this.cLineVer = new Int32Array(512);
    this.cProbeVer = new Int32Array(512).fill(-1);
    this.cLinePack = new Float64Array(512 * 4);
    this.cStartsCache = new Map();
    this.cVarInc = 1;
    if (this.decisions === undefined) this.decisions = 0;
    if (this.conflicts === undefined) this.conflicts = 0;
    this.cRestartAt = 0;
    this.cRestartCount = 0;
    this.cStarted = false;
    this.cLbdQueue = null;
    this.cRetired = new Set();
    this.cProbeRounds = 0;
    const fF1 = new Int32Array(MAXL), fE1 = new Int32Array(MAXL);
    const inViol = new Uint8Array(N);
    if (this.lsGrid) {
      for (let li = 0; li < this.lines.length; li++) {
        const cst = this.lineForced(this.lines[li], this.lsGrid, fF1, fE1);
        if (cst > 0) for (let i = 0; i < this.lines[li].L; i++) inViol[this.lines[li].idx[i]] = 1;
      }
    }
    for (let c = 0; c < N; c++) {
      const b = this.belief ? this.belief[c] : 0.5;
      this.cAct[c] = (1 - Math.abs(b - 0.5) * 2) * 2 + (inViol[c] ? 3 : 0) + (this.lsGrid && this.lsGrid[c] !== (b >= 0.5 ? F : E) ? 2 : 0);
      this.cPhase[c] = this.phase[c];
      this.cHeapPush(c);
    }
    // Assumptions: BP-confident cells where LS agrees, outside violated lines.
    const assumps = [];
    for (let c = 0; c < N; c++) {
      if (this.rootGrid[c] !== U) continue;
      const b = this.belief ? this.belief[c] : 0.5;
      const conf = Math.abs(b - 0.5);
      const bpPhase = b >= 0.5 ? F : E;
      if (conf >= 0.49 && this.lsGrid[c] === bpPhase && !inViol[c]) assumps.push([conf, c * 2 + (this.lsGrid[c] === F ? 0 : 1)]);
    }
    assumps.sort((x, y) => y[0] - x[0] || x[1] - y[1]);
    this.cAssumps = assumps.map(([, l]) => l);
    this.cAssumpSet = new Set(this.cAssumps.map((l) => l >> 1));
    this.cAssumpLit = new Int32Array(N).fill(-1);
    for (const l of this.cAssumps) this.cAssumpLit[l >> 1] = l;
  }

  cLitVal(lit) {
    const v = this.cVal[lit >> 1];
    if (v === U) return 0;
    return ((lit & 1) === 0) === (v === F) ? 1 : -1;
  }
  cDl() { return this.cTrailLim.length; }
  cAssign(c, v, reason, snapLine, snapPb) {
    this.cVal[c] = v;
    this.cLevel[c] = this.cDl();
    this.cReason[c] = reason;
    this.cSnapLine[c] = snapLine ?? -1;
    if (snapPb !== undefined && snapPb >= 0) {
      const cb = c * 4;
      this.cSnapPack[cb] = this.cLinePack[snapPb];
      this.cSnapPack[cb + 1] = this.cLinePack[snapPb + 1];
      this.cSnapPack[cb + 2] = this.cLinePack[snapPb + 2];
      this.cSnapPack[cb + 3] = this.cLinePack[snapPb + 3];
    }
    this.cDep[c] = null;
    this.cTrail.push(c);
    this.cLineVer[c / this.W | 0]++;
    this.cLineVer[this.H + (c % this.W)]++;
    this.cLinePack[(c / this.W | 0) * 4 + this.packSeg[c * 2]] += v * this.packW[c * 2];
    this.cLinePack[(this.H + (c % this.W)) * 4 + this.packSeg[c * 2 + 1]] += v * this.packW[c * 2 + 1];
    // queue lines
    const r = c / this.W | 0, co = this.H + (c % this.W);
    if (!this.cInLineQ[r]) { this.cInLineQ[r] = 1; this.cLineQ.push(r); }
    if (!this.cInLineQ[co]) { this.cInLineQ[co] = 1; this.cLineQ.push(co); }
  }
  cAddClause(lits, learned) {
    const id = this.clauses.length;
    const cl = { lits: Int32Array.from(lits), lbd: 0, act: 0, learned: !!learned, deleted: false };
    this.clauses.push(cl);
    if (lits.length >= 2) {
      this.cWatchAdd(lits[0], id); this.cWatchAdd(lits[1], id);
    }
    return id;
  }
  cWatchAdd(lit, id) {
    const a = this.watch[lit];
    a.push(id);
  }
  // Sound deps for line-deduced cell c: deletion-minimal subset of snapshot set cells
  // that alone forces c's value. Window expansion first (deductions are local), then
  // deletion-minimize inside the window. (Single-removal sensitivity is NOT sound.)
  cTightDeps(c) {
    if (this.cDep[c]) return this.cDep[c];
    const li = this.cSnapLine[c];
    const ln = this.lines[li];
    const ci = ln.row ? (c % this.W) : (c / this.W | 0);
    const cb = c * 4;
    const mk = li + ':' + ci + ':' + this.cSnapPack[cb] + ',' + this.cSnapPack[cb + 1] + ',' + this.cSnapPack[cb + 2] + ',' + this.cSnapPack[cb + 3];
    const memo = this.cDepMemo.get(mk);
    if (memo) { this.cDep[c] = memo; return memo; }
    // decode snapshot buf from pack
    const snap = new Int8Array(ln.L);
    for (let i = 0; i < ln.L; i++) {
      const cell = ln.idx[i];
      const slot = ln.row ? cell * 2 : cell * 2 + 1;
      const seg = this.packSeg[slot];
      snap[i] = Math.floor(this.cSnapPack[cb + seg] / this.packW[slot]) % 3;
    }
    const buf = this.buf, outB = this.outB;
    for (let i = 0; i < ln.L; i++) buf[i] = snap[i];
    solveLineB(buf, ln.L, ln.clue, outB);
    const base = outB[ci];
    const forces = (S) => {
      this.work++;
      for (let t = 0; t < ln.L; t++) buf[t] = U;
      for (const j of S) buf[j] = snap[j];
      let n0 = 0, n1 = 0, n2 = 0, n3 = 0;
      for (let i = 0; i < ln.L; i++) { const v = buf[i]; if (i < 22) n0 = n0 * 3 + v; else if (i < 44) n1 = n1 * 3 + v; else if (i < 66) n2 = n2 * 3 + v; else n3 = n3 * 3 + v; }
      const hit = this.lcGet(li, n0, n1, n2, n3, ln);
      if (hit >= 0) return hit === 1 && outB[ci] === base;
      const ok = solveLineB(buf, ln.L, ln.clue, outB);
      this.lcSet(li, n0, n1, n2, n3, ok, ln);
      return ok && outB[ci] === base;
    };
    let S = [];
    for (let i = 0; i < ln.L; i++) if (snap[i] !== U) S.push(i);
    let W = 6;
    while (W < ln.L) {
      const a = Math.max(0, ci - W), b = Math.min(ln.L - 1, ci + W);
      const win = S.filter((i) => i >= a && i <= b);
      if (win.length < S.length && forces(win)) { S = win; break; }
      if (a === 0 && b === ln.L - 1) break;
      W *= 2;
    }
    // deletion-minimize S: drop cells whose removal keeps the force
    for (const j of S.slice()) {
      if (S.length <= 1) break;
      const trial = S.filter((x) => x !== j);
      if (forces(trial)) S = trial;
    }
    const deps = S.map((i) => ln.start + i * ln.stride);
    this.cDep[c] = deps;
    if (this.cDepMemo.size > 200000) this.cDepMemo.clear();
    this.cDepMemo.set(mk, deps);
    return deps;
  }
  cLineConflictClause(li) {
    const ln = this.lines[li];
    const buf = this.buf, outB = this.outB;
    const cells = [];
    for (let i = 0; i < ln.L; i++) { const v = this.cVal[ln.start + i * ln.stride]; buf[i] = v; if (v !== U) cells.push(i); }
    // deletion minimization on line-local test
    let S = cells.slice();
    for (const i of cells) {
      const saved = buf[i];
      buf[i] = U;
      // test with current S\{i}: need buf reflecting S: rebuild
      for (let t = 0; t < ln.L; t++) buf[t] = U;
      for (const j of S) if (j !== i) buf[j] = this.cVal[ln.start + j * ln.stride];
      const ok = solveLineB(buf, ln.L, ln.clue, outB);
      if (!ok) S = S.filter((j) => j !== i);
    }
    const lits = S.map((i) => {
      const c = ln.start + i * ln.stride;
      return (c * 2 + (this.cVal[c] === F ? 0 : 1)) ^ 1;
    });
    return lits;
  }
  // propagate lines + clauses; returns conflict clause lits (array) or null
  cPropagate(maxNewAssign) {
    const s = this;
    const startTrail = this.cTrail.length;
    while (true) {
      // clause propagation for newly assigned vars
      while (this.cQhead < this.cTrail.length) {
        const c = this.cTrail[this.cQhead++];
        this.cProps++;
        const falseLit = c * 2 + (this.cVal[c] === F ? 1 : 0); // literal that became false
        const ws = this.watch[falseLit];
        let i = 0;
        while (i < ws.length) {
          const cid = ws[i];
          const cl = this.clauses[cid];
          if (cl.deleted) { ws[i] = ws[ws.length - 1]; ws.pop(); continue; }
          const lits = cl.lits;
          // ensure lits[1] is the false watched lit
          if (lits[0] === falseLit) { lits[0] = lits[1]; lits[1] = falseLit; }
          if (lits[1] !== falseLit) { i++; continue; }
          const firstVal = this.cLitVal(lits[0]);
          if (firstVal === 1) { i++; continue; }
          // find new watch
          let found = -1;
          for (let k = 2; k < lits.length; k++) if (this.cLitVal(lits[k]) !== -1) { found = k; break; }
          if (found >= 0) {
            const tmp = lits[1]; lits[1] = lits[found]; lits[found] = tmp;
            this.cWatchAdd(lits[1], cid);
            ws[i] = ws[ws.length - 1]; ws.pop();
            continue;
          }
          if (firstVal === -1) {
            // conflict: return clause lits (copy)
            return Array.from(lits);
          }
          // unit: assign lits[0]
          const uc = lits[0] >> 1;
          this.cAssign(uc, (lits[0] & 1) === 0 ? F : E, cid);
          i++;
        }
      }
      if (maxNewAssign !== undefined && this.cTrail.length - startTrail > maxNewAssign) return 'limit';
      // line propagation
      let lineConflict = null;
      while (this.cLineQ.length > 0) {
        const li = this.cLineQ.pop(); this.cInLineQ[li] = 0;
        const ln = s.lines[li];
        let unk = 0;
        for (let i = 0; i < ln.L; i++) { const v = this.cVal[ln.start + i * ln.stride]; this.buf[i] = v; if (v === U) unk++; }
        if (unk === 0) {
          let j = 0, run = 0, bad = false;
          for (let i = 0; i <= ln.L; i++) {
            if (i < ln.L && this.buf[i] === F) run++;
            else if (run > 0) { if (ln.clue[j] !== run) { bad = true; break; } j++; run = 0; }
          }
          if (bad || j !== ln.clue.length) { lineConflict = this.cLineConflictClause(li); break; }
          continue;
        }
        this.work++;
        {
          const pb = li * 4;
          const hit = this.lcGet(li, this.cLinePack[pb], this.cLinePack[pb + 1], this.cLinePack[pb + 2], this.cLinePack[pb + 3], ln);
          if (hit >= 0) {
            if (hit === 0) { lineConflict = this.cLineConflictClause(li); break; }
            for (let i = 0; i < ln.L; i++) {
              const v = this.outB[i];
              if (v !== U && this.buf[i] === U) this.cAssign(ln.start + i * ln.stride, v, -2, li, pb);
            }
            continue;
          } else {
            const okLine = solveLineB(this.buf, ln.L, ln.clue, this.outB);
            this.lcSet(li, this.cLinePack[pb], this.cLinePack[pb + 1], this.cLinePack[pb + 2], this.cLinePack[pb + 3], okLine, ln);
            if (!okLine) { lineConflict = this.cLineConflictClause(li); break; }
          }
        }
        {
          const pb = li * 4;
          for (let i = 0; i < ln.L; i++) {
            const v = this.outB[i];
            if (v !== U && this.buf[i] === U) this.cAssign(ln.start + i * ln.stride, v, -2, li, pb);
          }
        }
      }
      if (lineConflict) return lineConflict;
      if (this.cQhead >= this.cTrail.length && this.cLineQ.length === 0) return null;
    }
  }
  cHeapPush(c) {
    const h = this.cHeap;
    this.cHeapPos[c] = h.length;
    h.push(c);
    this.cHeapUp(h.length - 1);
  }
  cHeapUp(i) {
    const h = this.cHeap;
    const c = h[i];
    while (i > 0) {
      const par = (i - 1) >> 1;
      if (this.cAct[h[par]] >= this.cAct[c]) break;
      h[i] = h[par]; this.cHeapPos[h[i]] = i;
      i = par;
    }
    h[i] = c; this.cHeapPos[c] = i;
  }
  cHeapDown(i) {
    const h = this.cHeap;
    const c = h[i];
    const n = h.length;
    while (true) {
      let l = i * 2 + 1, r = l + 1, best = i;
      if (l < n && this.cAct[h[l]] > this.cAct[c]) best = l;
      if (r < n && this.cAct[h[r]] > this.cAct[h[best]]) best = r;
      if (best === i) break;
      h[i] = h[best]; this.cHeapPos[h[i]] = i;
      i = best;
    }
    h[i] = c; this.cHeapPos[c] = i;
  }
  heapPopMax() {
    const h = this.cHeap;
    const top = h[0];
    const last = h.pop();
    this.cHeapPos[top] = -1;
    if (h.length > 0) { h[0] = last; this.cHeapPos[last] = 0; this.cHeapDown(0); }
    return top;
  }
  cBump(c) {
    this.cAct[c] += this.cVarInc;
    if (this.cAct[c] > 1e100) { for (let i = 0; i < this.N; i++) this.cAct[i] *= 1e-100; this.cVarInc *= 1e-100; }
    if (this.cHeapPos[c] >= 0) this.cHeapUp(this.cHeapPos[c]);
  }
  cAnalyze(confLits, dlO) {
    const learned = [0];
    const seen = this.cSeen;
    const touched = [];
    let pathC = 0;
    let clause = confLits;
    let idx = this.cTrail.length - 1;
    const dl = dlO ?? this.cDl();
    let p = -1;
    let pl = -1;
    do {
      this.work++;
      for (let j = 0; j < clause.length; j++) {
        const lit = clause[j];
        if (p !== -1 && lit === pl) continue;
        const c = lit >> 1;
        if (!seen[c] && this.cLevel[c] > 0) {
          seen[c] = 1;
          touched.push(c);
          this.cBump(c);
          if (this.cLevel[c] >= dl) pathC++;
          else learned.push(lit);
        }
      }
      while (idx >= 0 && !seen[this.cTrail[idx]]) idx--;
      p = this.cTrail[idx];
      seen[p] = 0;
      pathC--;
      idx--;
      if (pathC <= 0) break;
      // reason clause of p: lits = [lit(p), neg deps...]
      const r = this.cReason[p];
      if (r === -2) {
        const deps = this.cTightDeps(p);
        pl = p * 2 + (this.cVal[p] === F ? 0 : 1);
        clause = [pl];
        for (const d of deps) clause.push((d * 2 + (this.cVal[d] === F ? 0 : 1)) ^ 1);
      } else if (r >= 0) {
        clause = this.clauses[r].lits;
        pl = p * 2 + (this.cVal[p] === F ? 0 : 1);
      } else {
        pl = p * 2 + (this.cVal[p] === F ? 0 : 1);
        clause = [pl];
      }
    } while (true);
    learned[0] = (p * 2 + (this.cVal[p] === F ? 0 : 1)) ^ 1;
    for (const c of touched) seen[c] = 0;
    // backjump level + lbd
    let bt = 0;
    const levels = new Set();
    for (let j = 1; j < learned.length; j++) {
      const lv = this.cLevel[learned[j] >> 1];
      if (lv > bt) bt = lv;
      levels.add(lv);
    }
    // move max-level lit to position 1
    if (learned.length > 1) {
      let mi = 1;
      for (let j = 2; j < learned.length; j++) if (this.cLevel[learned[j] >> 1] > this.cLevel[learned[mi] >> 1]) mi = j;
      const tmp = learned[1]; learned[1] = learned[mi]; learned[mi] = tmp;
    }
    const minLearned = this.cMinimizeClause(learned);
    let bt2 = 0;
    const levels2 = new Set();
    for (let j = 1; j < minLearned.length; j++) { const lv = this.cLevel[minLearned[j] >> 1]; if (lv > bt2) bt2 = lv; levels2.add(lv); }
    if (minLearned.length > 1) {
      let mi = 1;
      for (let j = 2; j < minLearned.length; j++) if (this.cLevel[minLearned[j] >> 1] > this.cLevel[minLearned[mi] >> 1]) mi = j;
      const tmp = minLearned[1]; minLearned[1] = minLearned[mi]; minLearned[mi] = tmp;
    }
    return { learned: minLearned, bt: bt2, lbd: levels2.size + 1 };
  }
  cLitRedundant(lit, abstractLevels) {
    // MiniSat-style: lit redundant if all reason vars are in clause (seen) or level 0, recursively.
    const stack = [lit >> 1];
    const seenLocal = [];
    while (stack.length) {
      const v = stack.pop();
      const r = this.cReason[v];
      if (r === -1) { for (const x of seenLocal) this.cSeen2[x] = 0; return false; }
      const rl = this.cReasonLits(v);
      for (let j = 1; j < rl.length; j++) {
        const v2 = rl[j] >> 1;
        if (!this.cSeen2[v2] && this.cLevel[v2] > 0) {
          if (this.cReason[v2] !== -1 && ((1 << (this.cLevel[v2] & 31)) & abstractLevels) !== 0) {
            this.cSeen2[v2] = 1;
            seenLocal.push(v2);
            stack.push(v2);
          } else {
            for (const x of seenLocal) this.cSeen2[x] = 0;
            return false;
          }
        }
      }
    }
    for (const x of seenLocal) this.cSeen2[x] = 0;
    return true;
  }
  cMinimizeClause(lits) {
    if (lits.length <= 6) return lits;
    let abstractLevels = 0;
    for (let j = 1; j < lits.length; j++) abstractLevels |= 1 << (this.cLevel[lits[j] >> 1] & 31);
    const out = [lits[0]];
    for (let j = 1; j < lits.length; j++) {
      const lit = lits[j];
      // mark clause vars in seen2
      for (const l2 of lits) this.cSeen2[l2 >> 1] = 1;
      const red = this.cLitRedundant(lit, abstractLevels);
      for (const l2 of lits) this.cSeen2[l2 >> 1] = 0;
      if (!red) out.push(lit);
    }
    return out;
  }
  cCancelUntil(level) {
    if (this.cDl() <= level) return;
    const target = this.cTrailLim[level];
    for (let i = this.cTrail.length - 1; i >= target; i--) {
      const c = this.cTrail[i];
      this.cPhase[c] = this.cVal[c];
      this.cLinePack[(c / this.W | 0) * 4 + this.packSeg[c * 2]] -= this.cVal[c] * this.packW[c * 2];
      this.cLinePack[(this.H + (c % this.W)) * 4 + this.packSeg[c * 2 + 1]] -= this.cVal[c] * this.packW[c * 2 + 1];
      this.cVal[c] = U;
      this.cLineVer[c / this.W | 0]++;
      this.cLineVer[this.H + (c % this.W)]++;
      this.cReason[c] = -1;
      this.cSnapLine[c] = -1; this.cSnap[c] = null; this.cDep[c] = null;
      if (this.cHeapPos[c] < 0) this.cHeapPush(c);
    }
    this.cTrail.length = target;
    this.cTrailLim.length = level;
    this.cQhead = Math.min(this.cQhead, this.cTrail.length);
    // line queue: requeue lines of unassigned? Lines will be requeued when vars assigned again; but line deductions that were undone need lines rechecked when their vars get reassigned - assign() queues lines. However lines whose vars were unassigned and not reassigned yet don't need work. Clear queue.
    this.cLineQ.length = 0;
    this.cInLineQ.fill(0);
  }
  // Trial top-activity unassigned vars; learn from trial conflicts.
  // Returns 'progress' if a trial conflict produced a learned assertion, else best var or -1.
  // Feasible starts for block j of a line given current cell values (DP reachability).
  cFeasibleStarts(ln, j) {
    const li = ln.row ? (ln.start / this.W | 0) : this.H + (ln.start % this.W);
    const cacheKey = li * 128 + j;
    const hit = this.cStartsCache.get(cacheKey);
    if (hit && hit.ver === this.cLineVer[li]) return hit.starts;
    const starts = this.cFeasibleStartsRaw(ln, j);
    if (this.cStartsCache.size > 40000) this.cStartsCache.clear();
    this.cStartsCache.set(cacheKey, { ver: this.cLineVer[li], starts });
    return starts;
  }
  cFeasibleStartsRaw(ln, j) {
    const L = ln.L, clue = ln.clue, k = clue.length;
    this.work += 120;
    const buf = this.buf;
    for (let i = 0; i < L; i++) buf[i] = this.cVal[ln.start + i * ln.stride];
    // forward reachability: fwd[j][i] = blocks 0..j-1 placed within prefix i (cells <i filled, cell i-1 separator or i=0)
    // Use boolean DP over (block index, position): canPlace(j, s): block j at s consistent with buf; reachF[j] = set of end positions.
    // Simpler: compute via forward/backward DP tables f[j][i]: first j blocks fit in cells [0..i) ending with separator at i-1 (or i=0).
    const W1 = L + 1;
    const fwd = new Uint8Array((k + 1) * W1);
    const bwd = new Uint8Array((k + 1) * W1);
    fwd[0] = 1;
    for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1] && buf[i - 1] !== F ? 1 : 0;
    for (let jj = 1; jj <= k; jj++) {
      const len = clue[jj - 1];
      for (let i = 0; i <= L; i++) {
        let ok = i > 0 && fwd[jj * W1 + i - 1] && buf[i - 1] !== F;
        if (!ok) {
          const s = i - len;
          if (s >= 0) {
            let blockOk = true;
            for (let t = s; t < i; t++) if (buf[t] === E) { blockOk = false; break; }
            if (blockOk) {
              if (jj === 1) ok = fwd[s] === 1;
              else ok = s >= 1 && fwd[(jj - 1) * W1 + s - 1] === 1 && buf[s - 1] !== F;
            }
          }
        }
        fwd[jj * W1 + i] = ok ? 1 : 0;
      }
    }
    bwd[k * W1 + L] = 1;
    for (let i = L - 1; i >= 0; i--) bwd[k * W1 + i] = bwd[k * W1 + i + 1] && buf[i] !== F ? 1 : 0;
    for (let jj = k - 1; jj >= 0; jj--) {
      const len = clue[jj];
      for (let i = L; i >= 0; i--) {
        let ok = i < L && bwd[jj * W1 + i + 1] && buf[i] !== F;
        if (!ok) {
          const e = i + len;
          if (e <= L) {
            let blockOk = true;
            for (let t = i; t < e; t++) if (buf[t] === E) { blockOk = false; break; }
            if (blockOk) {
              if (jj === k - 1) ok = bwd[k * W1 + e] === 1;
              else ok = e < L && bwd[(jj + 1) * W1 + e + 1] === 1 && buf[e] !== F;
            }
          }
        }
        bwd[jj * W1 + i] = ok ? 1 : 0;
      }
    }
    const len = clue[j];
    const starts = [];
    for (let s = 0; s + len <= L; s++) {
      let blockOk = true;
      for (let t = s; t < s + len; t++) if (buf[t] === E) { blockOk = false; break; }
      if (!blockOk) continue;
      const leftOk = j === 0 ? fwd[s] === 1 : s >= 1 && fwd[j * W1 + s - 1] === 1 && buf[s - 1] !== F;
      if (!leftOk) continue;
      const e = s + len;
      const rightOk = j === k - 1 ? bwd[k * W1 + e] === 1 : e < L && bwd[(j + 1) * W1 + e + 1] === 1 && buf[e] !== F;
      if (!rightOk) continue;
      starts.push(s);
    }
    return starts;
  }
  // Decide a block placement: fewest feasible starts (2..8), assign its cells as decisions.
  // Returns 'progress' (conflict learned), 'assigned' (block assigned), or null.
  cBlockDecide() {
    let best = null;
    for (let li = 0; li < this.lines.length; li++) {
      const ln = this.lines[li];
      let unk = 0;
      for (let i = 0; i < ln.L; i++) if (this.cVal[ln.start + i * ln.stride] === U) unk++;
      if (unk < 3) continue;
      for (let j = 0; j < ln.clue.length; j++) {
        const starts = this.cFeasibleStarts(ln, j);
        if (starts.length >= 2 && starts.length <= 8) {
          // count unknown cells this placement would assign (best start)
          let bestStart = -1, bestScore = -Infinity, bestAssign = 0;
          const len = ln.clue[j];
          for (const s of starts) {
            let score = 0, assign = 0;
            for (let t = s; t < s + len; t++) {
              const c = ln.start + t * ln.stride;
              if (this.cVal[c] === U) { assign++; score += Math.log(Math.max(1e-6, this.belief[c])); }
            }
            if (s > 0 && this.cVal[ln.start + (s - 1) * ln.stride] === U) { assign++; score += Math.log(Math.max(1e-6, 1 - this.belief[ln.start + (s - 1) * ln.stride])); }
            const e = s + len;
            if (e < ln.L && this.cVal[ln.start + e * ln.stride] === U) { assign++; score += Math.log(Math.max(1e-6, 1 - this.belief[ln.start + e * ln.stride])); }
            if (score > bestScore) { bestScore = score; bestStart = s; bestAssign = assign; }
          }
          if (bestAssign >= 3 && (!best || starts.length < best.starts || (starts.length === best.starts && bestAssign > best.assign))) {
            best = { ln, j, starts: starts.length, s: bestStart, assign: bestAssign };
          }
        }
      }
    }
    if (!best) return null;
    const { ln, j, s } = best;
    const len = ln.clue[j];
    const assigns = [];
    if (s > 0) assigns.push([ln.start + (s - 1) * ln.stride, E]);
    for (let t = s; t < s + len; t++) assigns.push([ln.start + t * ln.stride, F]);
    const e = s + len;
    if (e < ln.L) assigns.push([ln.start + e * ln.stride, E]);
    for (const [c, v] of assigns) {
      if (this.cVal[c] !== U) continue;
      this.decisions++;
      this.cTrailLim.push(this.cTrail.length);
      this.cAssign(c, v, -1);
      const conf = this.cPropagate();
      if (conf) {
        this.conflicts++;
        if (this.cDl() === 0) return 'progress';
        const { learned, bt, lbd } = this.cAnalyze(conf);
        this.cCancelUntil(bt);
        const cid = this.cAddClause(learned, true);
        this.clauses[cid].lbd = lbd;
        const uc = learned[0] >> 1;
        this.cAssign(uc, (learned[0] & 1) === 0 ? F : E, cid);
        this.cVarInc *= 1 / 0.93;
        return 'progress';
      }
    }
    return 'assigned';
  }

  // Trial every unassigned cell both ways; learn from trial conflicts.
  // Returns 'progress' if any trial conflict produced a learned assertion.
  cProbeAll() {
    const baseDl = this.cDl();
    const cells = [];
    for (let c = 0; c < this.N; c++) if (this.cVal[c] === U) cells.push(c);
    cells.sort((x, y) => this.cAct[y] - this.cAct[x]);
    const limit = Math.min(cells.length, 80);
    for (let ci = 0; ci < limit; ci++) {
      const v = cells[ci];
      if (this.cVal[v] !== U) continue;
      for (let side = 1; side < 2; side++) {
        const val = side === 0 ? (this.cPhase[v] !== U ? this.cPhase[v] : F) : (this.cPhase[v] === F ? E : F);
        this.cTrailLim.push(this.cTrail.length);
        this.cAssign(v, val, -1);
        const conf = this.cPropagate(200);
        if (conf && conf !== 'limit') {
          this.conflicts++;
          const { learned, bt, lbd } = this.cAnalyze(conf);
          this.cCancelUntil(bt);
          const cid = this.cAddClause(learned, true);
          this.clauses[cid].lbd = lbd;
          const uc = learned[0] >> 1;
          this.cAssign(uc, (learned[0] & 1) === 0 ? F : E, cid);
          this.cVarInc *= 1 / 0.93;
          return 'progress';
        }
        this.cCancelUntil(baseDl);
      }
    }
    this.cProbeVer.set(this.cLineVer);
    return null;
  }
  cLineCompletions(ln, cap) {
    const L = ln.L, clue = ln.clue, k = clue.length;
    this.work += 120;
    const buf = this.buf;
    for (let i = 0; i < L; i++) buf[i] = this.cVal[ln.start + i * ln.stride];
    const scF = new Float64Array(L), scE = new Float64Array(L);
    for (let i = 0; i < L; i++) {
      const c = ln.start + i * ln.stride;
      const b = Math.min(0.999, Math.max(0.001, this.belief[c]));
      scF[i] = Math.log(b); scE[i] = Math.log(1 - b);
    }
    const NEG = -Infinity;
    const W1 = L + 2;
    const best = new Float64Array((k + 1) * W1).fill(NEG);
    const eSuf = new Float64Array(L + 2).fill(NEG);
    eSuf[L] = 0;
    for (let i = L - 1; i >= 0; i--) eSuf[i] = buf[i] !== F && eSuf[i + 1] !== NEG ? scE[i] + eSuf[i + 1] : NEG;
    for (let i = 0; i <= L; i++) best[k * W1 + i] = eSuf[i];
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      for (let i = L; i >= 0; i--) {
        let bv = NEG;
        if (i < L && buf[i] !== F && best[j * W1 + i + 1] !== NEG) bv = Math.max(bv, scE[i] + best[j * W1 + i + 1]);
        const e = i + len;
        if (e <= L) {
          let ok = true, bs = 0;
          for (let t = i; t < e; t++) { if (buf[t] === E) { ok = false; break; } bs += scF[t]; }
          if (ok) {
            if (j === k - 1) { if (eSuf[e] !== NEG) bv = Math.max(bv, bs + eSuf[e]); }
            else if (e < L && buf[e] !== F && best[(j + 1) * W1 + e + 1] !== NEG) bv = Math.max(bv, bs + scE[e] + best[(j + 1) * W1 + e + 1]);
          }
        }
        best[j * W1 + i] = bv;
      }
    }
    if (best[0] === NEG) return [];
    const results = [];
    const pq = [{ j: 0, i: 0, score: 0, cells: new Int8Array(L) }];
    let expansions = 0;
    while (pq.length > 0 && results.length < cap && expansions < cap * 60) {
      let bi = 0, bv = -Infinity;
      for (let t = 0; t < pq.length; t++) {
        const nd = pq[t];
        const v = nd.score + best[nd.j * W1 + nd.i];
        if (v > bv) { bv = v; bi = t; }
      }
      const nd = pq.splice(bi, 1)[0];
      expansions++;
      const { j, i } = nd;
      if (j === k) {
        if (eSuf[i] === NEG) continue;
        const cells = nd.cells.slice();
        for (let t = i; t < L; t++) cells[t] = E;
        results.push(cells);
        continue;
      }
      const len = clue[j];
      if (i < L && buf[i] !== F && best[j * W1 + i + 1] !== NEG) {
        const cells = nd.cells.slice();
        cells[i] = E;
        pq.push({ j, i: i + 1, score: nd.score + scE[i], cells });
      }
      const e = i + len;
      if (e <= L) {
        let ok = true, bs = 0;
        for (let t = i; t < e; t++) { if (buf[t] === E) { ok = false; break; } bs += scF[t]; }
        if (ok) {
          if (j === k - 1) {
            if (eSuf[e] !== NEG) {
              const cells = nd.cells.slice();
              for (let t = i; t < e; t++) cells[t] = F;
              pq.push({ j: k, i: e, score: nd.score + bs, cells });
            }
          } else if (e < L && buf[e] !== F && best[(j + 1) * W1 + e + 1] !== NEG) {
            const cells = nd.cells.slice();
            for (let t = i; t < e; t++) cells[t] = F;
            cells[e] = E;
            pq.push({ j: j + 1, i: e + 1, score: nd.score + bs + scE[e], cells });
          }
        }
      }
    }
    return results;
  }
  // Decide the best completion of the line with fewest completions (2..64).
  cCountCompletions(ln, cap) {
    const li = ln.row ? (ln.start / this.W | 0) : this.H + (ln.start % this.W);
    const hit = this.cStartsCache.get(li * 256 + 255);
    if (hit && hit.ver === this.cLineVer[li]) return hit.starts;
    const L = ln.L, clue = ln.clue, k = clue.length;
    this.work += 12;
    const buf = this.buf;
    for (let i = 0; i < L; i++) buf[i] = this.cVal[ln.start + i * ln.stride];
    const W1 = L + 2;
    const dp = new Float64Array((k + 1) * W1);
    dp[k * W1 + L] = 1;
    for (let i = L - 1; i >= 0; i--) dp[k * W1 + i] = buf[i] !== F ? dp[k * W1 + i + 1] : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      for (let i = L; i >= 0; i--) {
        let ways = 0;
        if (i < L && buf[i] !== F) ways += dp[j * W1 + i + 1];
        const e = i + len;
        if (e <= L) {
          let ok = true;
          for (let t = i; t < e; t++) if (buf[t] === E) { ok = false; break; }
          if (ok) {
            if (j === k - 1) ways += dp[k * W1 + e];
            else if (e < L && buf[e] !== F) ways += dp[(j + 1) * W1 + e + 1];
          }
        }
        dp[j * W1 + i] = Math.min(cap, ways);
      }
    }
    const cnt = dp[0];
    if (this.cStartsCache.size > 40000) this.cStartsCache.clear();
    this.cStartsCache.set(li * 256 + 255, { ver: this.cLineVer[li], starts: cnt });
    return cnt;
  }
  cLineCompletionDecide() {
    let bestLn = null, bestCount = Infinity;
    for (let li = 0; li < this.lines.length; li++) {
      const ln = this.lines[li];
      let unk = 0;
      for (let i = 0; i < ln.L; i++) if (this.cVal[ln.start + i * ln.stride] === U) unk++;
      if (unk < 2) continue;
      const cnt = this.cCountCompletions(ln, 65);
      if (cnt >= 2 && cnt < bestCount) { bestCount = cnt; bestLn = ln; }
    }
    let bestComps = null;
    if (bestLn && bestCount <= 64) bestComps = this.cLineCompletions(bestLn, 1);
    if (!bestComps || bestComps.length === 0) bestLn = null;
    if (!bestLn) return null;
    const cells = bestComps[0];
    for (let i = 0; i < bestLn.L; i++) {
      const c = bestLn.start + i * bestLn.stride;
      if (this.cVal[c] !== U) continue;
      this.decisions++;
      this.cTrailLim.push(this.cTrail.length);
      this.cAssign(c, cells[i], -1);
      const conf = this.cPropagate();
      if (conf) {
        this.conflicts++;
        if (this.cDl() === 0) return 'progress';
        const { learned, bt, lbd } = this.cAnalyze(conf);
        this.cCancelUntil(bt);
        const cid = this.cAddClause(learned, true);
        this.clauses[cid].lbd = lbd;
        const uc = learned[0] >> 1;
        this.cAssign(uc, (learned[0] & 1) === 0 ? F : E, cid);
        this.cVarInc *= 1 / 0.93;
        return 'progress';
      }
    }
    return 'assigned';
  }
  cProbeDecide() {
    const cand = [];
    const heapCopy = this.cHeap.slice();
    heapCopy.sort((a, b) => this.cAct[b] - this.cAct[a]);
    for (const v of heapCopy) {
      if (this.cVal[v] === U) cand.push(v);
      if (cand.length >= 8) break;
    }
    if (cand.length === 0) return -1;
    let bestVar = -1, bestScore = -1;
    const baseTrail = this.cTrail.length;
    const baseDl = this.cDl();
    for (const v of cand) {
      const impacts = [0, 0];
      for (let side = 1; side < 2; side++) {
        const val = side === 0 ? (this.cPhase[v] !== U ? this.cPhase[v] : F) : (this.cPhase[v] === F ? E : F);
        this.cTrailLim.push(this.cTrail.length);
        this.cAssign(v, val, -1);
        const conf = this.cPropagate(200);
        if (conf && conf !== 'limit') {
          this.conflicts++;
          const { learned, bt, lbd } = this.cAnalyze(conf);
          this.cCancelUntil(bt);
          const cid = this.cAddClause(learned, true);
          this.clauses[cid].lbd = lbd;
          const uc = learned[0] >> 1;
          this.cAssign(uc, (learned[0] & 1) === 0 ? F : E, cid);
          this.cVarInc *= 1 / 0.93;
          return 'progress';
        }
        impacts[side] = this.cTrail.length - baseTrail;
        this.cCancelUntil(baseDl);
      }
      const score = impacts[0] * impacts[1] + impacts[0] + impacts[1];
      if (score > bestScore) { bestScore = score; bestVar = v; }
    }
    return bestVar;
  }
  cPickVar() {
    while (this.cHeap.length > 0) {
      const c = this.heapPopMax();
      if (this.cVal[c] === U) return c;
    }
    return -1;
  }
  cReasonLits(p) {
    const r = this.cReason[p];
    if (r === -2) {
      const deps = this.cTightDeps(p);
      const clause = [p * 2 + (this.cVal[p] === F ? 0 : 1)];
      for (const d of deps) clause.push((d * 2 + (this.cVal[d] === F ? 0 : 1)) ^ 1);
      return clause;
    }
    if (r >= 0) {
      const clause = Array.from(this.clauses[r].lits);
      const pl = p * 2 + (this.cVal[p] === F ? 0 : 1);
      const pos = clause.indexOf(pl);
      if (pos > 0) { clause[pos] = clause[0]; clause[0] = pl; }
      return clause;
    }
    return [p * 2 + (this.cVal[p] === F ? 0 : 1)];
  }
  // Expand a falsified assumption lit to the assumption core.
  // Frontier vars whose current assignments imply fv's current value:
  // expand fv's reason chain until assumption vars or decision vars.
  cAnalyzeFinal(lit, assumpSet) {
    const fv = lit >> 1;
    const frontier = new Set([fv]);
    const seen = new Set([fv]);
    const stack = [fv];
    while (stack.length) {
      const v = stack.pop();
      if (this.cLevel[v] === 0) continue;
      const rl = this.cReasonLits(v);
      for (let j = 1; j < rl.length; j++) {
        const v2 = rl[j] >> 1;
        if (!seen.has(v2) && this.cLevel[v2] > 0) {
          seen.add(v2);
          if (assumpSet.has(v2) || this.cReason[v2] === -1) frontier.add(v2);
          else stack.push(v2);
        }
      }
    }
    return [...frontier];
  }
  cdclRun(cumBudget) {
    const luby = (i) => { let k = 1; while ((1 << k) - 1 < i) k++; return i === (1 << k) - 1 ? 1 << (k - 1) : luby(i - (1 << (k - 1)) + 1); };
    if (!this.cStarted) {
      for (let li = 0; li < this.lines.length; li++) { this.cInLineQ[li] = 1; this.cLineQ.push(li); }
      this.cStarted = true;
    }
    this.cCancelUntil(0);
    const assumps = this.cAssumps;
    const assumpSet = this.cAssumpSet;
    const assumpLit = this.cAssumpLit;
    const retired = this.cRetired;
    if (!this.cLbdQueue) { this.cLbdQueue = []; this.cLbdSum = 0; this.cLbdCount = 0; }
    const restartBase = 400;
    let conflictsAtRestart = this.cRestartAt;
    let restartCount = this.cRestartCount;
    while (true) {
      const conf = this.cPropagate();
      if (conf) {
        this.conflicts++;
        if (this.conflicts >= 15000) return null; // hand remaining budget to batch phase
        if (this.cDl() === 0) return null;
        if (this.work >= cumBudget) return null;
        const { learned, bt, lbd } = this.cAnalyze(conf);
        this.cCancelUntil(bt);
        const cid = this.cAddClause(learned, true);
        this.clauses[cid].lbd = lbd;
        const uc = learned[0] >> 1;
        this.cAssign(uc, (learned[0] & 1) === 0 ? F : E, cid);
        this.cVarInc *= 1 / 0.93;
        this.cLbdQueue.push(lbd);
        if (this.cLbdQueue.length > 50) this.cLbdQueue.shift();
        this.cLbdSum += lbd; this.cLbdCount++;
        const sinceRestart = this.conflicts - conflictsAtRestart;
        let doRestart = false;
        if (sinceRestart >= 50 && this.cLbdQueue.length >= 50) {
          const recentAvg = this.cLbdQueue.reduce((a, b) => a + b, 0) / this.cLbdQueue.length;
          const globalAvg = this.cLbdSum / this.cLbdCount;
          if (recentAvg > globalAvg * 1.1) doRestart = true;
        }
        if (sinceRestart >= restartBase * luby(restartCount + 1) * 4) doRestart = true;
        if (doRestart) {
          restartCount++;
          this.cdclRestarts++;
          conflictsAtRestart = this.conflicts;
          this.cRestartAt = conflictsAtRestart; this.cRestartCount = restartCount;
          this.cCancelUntil(0);
        }
        if (this.conflicts % 3000 === 0) this.cReduceDB();
      } else {
        if (this.work >= cumBudget) return null;
        if (this.cTrail.length === this.N) {
          const g = this.cVal.slice();
          return this.verify(g) ? g : null;
        }
        const dl = this.cDl();
        if (dl < assumps.length) {
          const lit = assumps[dl];
          if (retired.has(lit >> 1)) { this.cTrailLim.push(this.cTrail.length); continue; }
          const lv = this.cLitVal(lit);
          if (lv === 1) { this.cTrailLim.push(this.cTrail.length); continue; }
          if (lv === -1) {
            // Learn the assumption core as a clause and retire this assumption.
            this.conflicts++;
            retired.add(lit >> 1);
            const core = this.cAnalyzeFinal(lit, assumpSet);
            const fv = lit >> 1;
            const fvLit = fv * 2 + (this.cVal[fv] === F ? 0 : 1); // true lit (negation of assumed)
            const others = core.filter((v) => v !== fv);
            let bt = 0;
            const lvls = new Set([this.cLevel[fv]]);
            let maxOther = -1;
            for (const v of others) {
              bt = Math.max(bt, this.cLevel[v]);
              lvls.add(this.cLevel[v]);
              if (maxOther < 0 || this.cLevel[v] > this.cLevel[maxOther]) maxOther = v;
            }
            const C = [fvLit];
            for (const v of others) C.push((v * 2 + (this.cVal[v] === F ? 0 : 1)) ^ 1);
            if (maxOther >= 0) {
              const mi = C.indexOf((maxOther * 2 + (this.cVal[maxOther] === F ? 0 : 1)) ^ 1);
              const tmp = C[1]; C[1] = C[mi]; C[mi] = tmp;
            }
            const Cmin = this.cMinimizeClause(C);
            let btMin = 0;
            for (let j = 1; j < Cmin.length; j++) btMin = Math.max(btMin, this.cLevel[Cmin[j] >> 1]);
            bt = btMin;
            const cid = this.cAddClause(Cmin, true);
            this.clauses[cid].lbd = lvls.size;
            this.cCancelUntil(bt);
            if (this.cVal[fv] === U) this.cAssign(fv, (fvLit & 1) === 0 ? F : E, cid);
            this.cVarInc *= 1 / 0.93;
            continue;
          }
          this.decisions++;
          this.cTrailLim.push(this.cTrail.length);
          this.cAssign(lit >> 1, (lit & 1) === 0 ? F : E, -1);
          continue;
        }
        // VSIDS-only decisions: probing/block/line-completion heuristics burned
        // most work without producing conflicts (measured); pure VSIDS with
        // minimized clauses searches far deeper per work unit.
        let c = this.cPickVar();
        if (c < 0) {
          const g = this.cVal.slice();
          return this.verify(g) ? g : null;
        }
        this.decisions++;
        this.cTrailLim.push(this.cTrail.length);
        this.cAssign(c, this.cPhase[c] !== U ? this.cPhase[c] : F, -1);
      }
    }
  }
  cReduceDB() {
    // delete half of learned clauses with lbd > 6, not reasons of current trail
    const reasons = new Set();
    for (const c of this.cTrail) if (this.cReason[c] >= 0) reasons.add(this.cReason[c]);
    const cand = [];
    for (let i = 0; i < this.clauses.length; i++) {
      const cl = this.clauses[i];
      if (cl.learned && !cl.deleted && cl.lbd > 6 && !reasons.has(i)) cand.push(i);
    }
    cand.sort((a, b) => this.clauses[b].lbd - this.clauses[a].lbd);
    for (let i = 0; i < cand.length / 2; i++) this.clauses[cand[i]].deleted = true;
  }

  // ---------- batch search: decimation with bisection + core branching ----------
  seedOf(cells) {
    const out = []; const seen = new Set();
    for (const c of cells) {
      const r = c / this.W | 0, co = this.H + (c % this.W);
      if (!seen.has(r)) { seen.add(r); out.push(r); }
      if (!seen.has(co)) { seen.add(co); out.push(co); }
    }
    return out;
  }

  // Candidate batch cells from beliefs: confidence order, value from the LS phase grid.
  buildCandidates(grid, belief, minConf) {
    const cand = [];
    for (let c = 0; c < this.N; c++) {
      if (grid[c] !== U) continue;
      const conf = Math.abs(belief[c] - 0.5);
      if (conf >= minConf) cand.push([conf, c]);
    }
    cand.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    return cand.map(([, c]) => [c, this.phase[c] !== U ? this.phase[c] : (belief[c] >= 0.5 ? F : E)]);
  }

  dfsMain(grid, seed, cand, msgs, depth) {
    this.nodes++;
    if (this.nodes > this.nodeLimit) throw ABORT;
    const st = this.propagate(grid, seed, null);
    if (st === 'contra') { this.bumpConflict(); return null; }
    let unk = this.countUnknown(grid);
    if (unk === 0) return this.verify(grid) ? grid : null;
    if (unk <= 340) {
      const pst = this.fullProbe(grid, null, true);
      if (pst === 'solved') return grid;
      if (pst === 'contra' || this.out) return null;
      unk = this.countUnknown(grid);
      if (unk === 0) return this.verify(grid) ? grid : null;
    }
    // next batch from candidates
    let ci = 0;
    while (ci < cand.length && grid[cand[ci][0]] !== U) ci++;
    if (ci < cand.length) {
      const batch = [];
      let cj = ci;
      while (cj < cand.length && batch.length < 192) {
        if (grid[cand[cj][0]] === U) batch.push(cand[cj]);
        cj++;
      }
      const rest = cand.slice(cj);
      return this.applyBatch(grid, batch, rest, msgs, depth, false);
    }
    // candidates exhausted: refresh beliefs, rebuild candidates, or branch in the core
    const bp = this.runBP(grid, 60, msgs);
    if (!bp) { this.bumpConflict(); return null; }
    this.belief = bp.belief;
    const newCand = this.buildCandidates(grid, bp.belief, depth === 0 ? 0.4 : 0.42);
    if (newCand.length > 0) {
      const batch = newCand.slice(0, 192);
      return this.applyBatch(grid, batch, newCand.slice(192), bp, depth, false);
    }
    return this.coreBranch(grid, bp, depth);
  }

  applyBatch(grid, batch, rest, msgs, depth, flipped) {
    const g = grid.slice();
    const cells = [];
    for (const [c, v] of batch) if (g[c] === U) { g[c] = v; cells.push(c); }
    if (cells.length === 0) return this.dfsMain(g, [], rest, msgs, depth + 1);
    const bisect = () => {
      if (batch.length === 1) {
        if (flipped) return null;
        const [c, v] = batch[0];
        this.activity[c] += 2;
        return this.applyBatch(grid, [[c, v === F ? E : F]], rest, msgs, depth, true);
      }
      const mid = batch.length >> 1;
      const A = batch.slice(0, mid), B = batch.slice(mid);
      return this.applyBatch(grid, A, B.concat(rest), msgs, depth, false);
    };
    const st = this.propagate(g, this.seedOf(cells), null);
    if (st === 'contra') { this.bumpConflict(); return bisect(); }
    if (this.countUnknown(g) === 0) return this.verify(g) ? g : bisect();
    const r = this.dfsMain(g, [], rest, msgs, depth + 1);
    if (r) return r;
    return bisect();
  }

  coreBranch(grid, bp, depth) {
    this.refreshStats(grid);
    let bl = -1, bk = Infinity;
    for (let li = 0; li < this.lines.length; li++) {
      if (this.lineUnk[li] === 0) continue;
      const key = Math.min(this.lineTotal[li], 1e12);
      if (key < bk) { bk = key; bl = li; }
    }
    if (bl >= 0 && this.lineTotal[bl] <= 32) {
      const ln = this.lines[bl];
      for (let i = 0; i < ln.L; i++) this.buf[i] = grid[ln.start + i * ln.stride];
      this.work++;
      if (!solveLineB(this.buf, ln.L, ln.clue, this.outB)) { this.bumpConflict(); return null; }
      const comps = enumDP(this.buf, ln.L, ln.clue, 32);
      if (comps.length > 0 && comps.length <= 32) {
        const scored = comps.map((comp, idx) => {
          let sc = 0;
          for (let i = 0; i < ln.L; i++) {
            const cell = ln.start + i * ln.stride;
            if (grid[cell] !== U) continue;
            sc += comp[i] === this.phase[cell] ? 1 : 0;
            const b = bp.belief[cell];
            sc += (comp[i] === F ? Math.log(Math.max(b, 1e-6)) : Math.log(Math.max(1 - b, 1e-6))) * 0.05;
          }
          return [sc, idx, comp];
        });
        scored.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
        for (const [, , comp] of scored) {
          const g = grid.slice();
          for (let i = 0; i < ln.L; i++) g[ln.start + i * ln.stride] = comp[i];
          const r = this.dfsMain(g, [bl], [], bp, depth + 1);
          if (r) return r;
        }
        return null;
      }
    }
    // block branching with lookahead
    for (let lookRound = 0; lookRound < 3; lookRound++) {
      const candBlocks = [];
      for (let li = 0; li < this.lines.length; li++) {
        if (this.lineUnk[li] === 0 || !this.lineStarts[li]) continue;
        const starts = this.lineStarts[li];
        for (let j = 0; j < starts.length; j++) {
          if (starts[j].length >= 2 && starts[j].length <= 14) candBlocks.push([starts[j].length, li, j]);
        }
      }
      if (candBlocks.length === 0) break;
      candBlocks.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
      let best = null;
      let applied = false;
      for (const [, li, j] of candBlocks.slice(0, 6)) {
        const ln = this.lines[li];
        const starts = this.lineStarts[li][j];
        const trials = [];
        let contraCount = 0;
        for (const s of starts) {
          const tr = this.trialBlock(grid, ln, this.lineStarts[li], j, s);
          if (tr.solved) return grid;
          if (tr.status === 'contra') contraCount++;
          else trials.push([tr.deduced, s]);
        }
        if (trials.length === 0) { this.conflictLine = li; this.bumpConflict(); return null; }
        if (trials.length === 1) {
          const trail = [];
          this.applyBlockStart(grid, ln, this.lineStarts[li], j, trials[0][1], trail);
          const st = this.propagate(grid, this.seedOf(trail), null);
          if (st === 'contra') { this.bumpConflict(); return null; }
          if (this.countUnknown(grid) === 0) return this.verify(grid) ? grid : null;
          this.refreshStats(grid);
          applied = true;
          break;
        }
        let score = contraCount * 60;
        for (const [ded] of trials) score += ded + 1;
        if (!best || score > best.score) best = { score, li, j, trials };
      }
      if (applied) continue;
      if (!best) break;
      const ln = this.lines[best.li];
      const scored = best.trials.map(([ded, s], idx) => {
        let sc = ded * 2;
        for (let i = s; i < s + ln.clue[best.j]; i++) {
          const cell = ln.start + i * ln.stride;
          if (grid[cell] !== U) continue;
          sc += this.phase[cell] === F ? 1 : -1;
        }
        return [sc, idx, s];
      });
      scored.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
      for (const [, , s] of scored) {
        const g = grid.slice();
        const trail = [];
        if (!this.applyBlockStart(g, ln, this.lineStarts[best.li], best.j, s, trail)) continue;
        if (trail.length === 0) continue;
        const r = this.dfsMain(g, this.seedOf(trail), [], bp, depth + 1);
        if (r) return r;
      }
      return null;
    }
    // cell branching
    let cell = -1, bestScore = -Infinity;
    for (let c = 0; c < this.N; c++) {
      if (grid[c] !== U) continue;
      const lt = Math.min(Math.min(this.lineTotal[c / this.W | 0], 1e6), Math.min(this.lineTotal[this.H + (c % this.W)], 1e6));
      const score = this.activity[c] * 2 - Math.log10(lt + 1) * 3 + (this.impact[c] || 0) * 0.002;
      if (score > bestScore) { bestScore = score; cell = c; }
    }
    if (cell < 0) return this.verify(grid) ? grid : null;
    const first = this.phase[cell] !== U ? this.phase[cell] : (bp.belief[cell] >= 0.5 ? F : E);
    for (const v of [first, first === F ? E : F]) {
      this.phase[cell] = v;
      const g = grid.slice();
      g[cell] = v;
      const r = this.dfsMain(g, this.seedOf([cell]), [], bp, depth + 1);
      if (r) return r;
      this.activity[cell] += 0.5;
    }
    return null;
  }

  // Exact LNS finisher: free every cell of the lines the LS grid violates,
  // keep the rest fixed, propagate, and solve the subproblem with dfsMain.
  // On contradiction or failure, widen the freed set by the conflict line
  // (or a parallel neighbor) and retry. Returns only verified grids.
  lnsFinish(rootGrid, bp, lsGrid, workCap) {
    const fF = new Int32Array(MAXL), fE = new Int32Array(MAXL);
    const freeLines = new Set();
    for (let li = 0; li < this.lines.length; li++) {
      if (this.lineForced(this.lines[li], lsGrid, fF, fE) > 0) freeLines.add(li);
    }
    if (freeLines.size === 0) return this.verify(lsGrid) ? lsGrid : null;
    const w0 = this.work;
    const addNeighbor = () => {
      for (const li of freeLines) {
        for (const d of [-2, -1, 1, 2]) {
          const nl = li + d;
          if (nl < 0 || nl >= this.lines.length) continue;
          if ((nl < this.H) !== (li < this.H)) continue;
          if (!freeLines.has(nl)) { freeLines.add(nl); return true; }
        }
      }
      return false;
    };
    for (let round = 0; round < 30; round++) {
      if (this.work - w0 > workCap) return null;
      const partial = lsGrid.slice();
      for (const li of freeLines) for (let i = 0; i < this.lines[li].L; i++) partial[this.lines[li].idx[i]] = U;
      for (let c = 0; c < this.N; c++) if (rootGrid[c] !== U) partial[c] = rootGrid[c];
      if (this.countUnknown(partial) > 2600) return null;
      const st = this.propagate(partial, null, null);
      if (st === 'contra') {
        const cl = this.conflictLine;
        if (cl >= 0 && !freeLines.has(cl)) freeLines.add(cl);
        else if (!addNeighbor()) return null;
        continue;
      }
      this.nodes = 0; this.nodeLimit = 400; this.out = false; this.abort = false;
      let res = null;
      try {
        const cand = this.buildCandidates(partial, bp.belief, 0.4);
        res = this.dfsMain(partial, [], cand, bp, 0);
      } catch (e) {
        if (e !== ABORT) throw e;
        return null;
      }
      if (res && this.verify(res)) return res;
      const cl = this.conflictLine;
      if (cl >= 0 && !freeLines.has(cl)) freeLines.add(cl);
      else if (!addNeighbor()) return null;
    }
    return null;
  }

  // Resumable solve: adaptive BP + local search + LNS once, then assumption
  // CDCL, then batch-bisection search with Luby restarts, then probing DFS.
  solveTo(cumBudget, variant, final) {
    const luby = (i) => { let k = 1; while ((1 << k) - 1 < i) k++; return i === (1 << k) - 1 ? 1 << (k - 1) : luby(i - (1 << (k - 1)) + 1); };
    if (!this.ss) {
      this.ss = { restart: 0, totalNodes: 0, solvedGrid: null, exhausted: false, phase: 'cdcl', bRestart: 1, bStartWork: -1, cdclInitDone: false };
      this.variant = variant;
      const g = new Int8Array(this.N);
      const st = this.propagate(g, null, null);
      this.rootGrid = g;
      if (st === 'contra') { this.ss.exhausted = true; }
      else if (this.countUnknown(g) === 0) { if (this.verify(g)) this.ss.solvedGrid = g; else this.ss.exhausted = true; }
      else if (this.countUnknown(g) <= 90) { this.ss.phase = 'B'; this.ss.bStartWork = this.work; }
      else {
        const bp = this.runBP(g, 300, null);
        if (!bp) { this.ss.exhausted = true; }
        else {
          // Adaptive root: measure BP polarization (f49 = fraction of unknown
          // cells with |belief-0.5| >= 0.49). Easy puzzles polarize fully by
          // 300 sweeps (f49 >= 0.94 measured) and proceed exactly as baseline.
          // Monsters (f49 < 0.90) get chunked BP extension with plateau
          // detection, extra LS seeds in the promising band, and an exact LNS
          // finisher. Root work is capped deterministically.
          const seed1 = (this.puzzleHash ^ 0x9e3779b9) >>> 0;
          const seed2 = (this.puzzleHash ^ 0x85ebca6b) >>> 0;
          const polOf = (belief) => {
            let unk = 0, c49 = 0;
            for (let c = 0; c < this.N; c++) {
              if (g[c] !== U) continue;
              unk++; if (Math.abs(belief[c] - 0.5) >= 0.49) c49++;
            }
            return unk ? c49 / unk : 1;
          };
          const lsFrom = (belief) => {
            const gLS = g.slice();
            for (let c = 0; c < this.N; c++) if (gLS[c] === U) gLS[c] = belief[c] >= 0.5 ? F : E;
            let r = this.localSearch(gLS, belief, 12000, seed1);
            if (!r.solved && r.best > 10) {
              const r2 = this.localSearch(gLS, belief, 12000, seed2);
              if (r2.best < r.best) r = r2;
            }
            return r;
          };
          let bestBp = bp;
          let ls = lsFrom(bp.belief);
          const f49_300 = polOf(bp.belief);
          const monster = f49_300 < 0.90;
          if (monster && !ls.solved) {
            let cur = bp, curF49 = f49_300, lastLsF49 = f49_300, bestF49 = f49_300;
            let bestSeenF49 = f49_300, sinceBest = 0, sweeps = 300;
            const adopt = (nbp, nls, nf) => {
              if (nls.solved || nls.best < ls.best || (nf >= bestF49 + 0.05 && nls.best <= ls.best + 8)) {
                bestBp = nbp; ls = nls; bestF49 = nf; return true;
              }
              return false;
            };
            while (sweeps < 1200 && !ls.solved && this.work < 700000) {
              const nbp = this.runBP(g, 100, cur);
              if (!nbp) break;
              cur = nbp; sweeps += 100;
              const nf = polOf(nbp.belief);
              curF49 = nf;
              if (nf > bestSeenF49 + 0.002) { bestSeenF49 = nf; sinceBest = 0; } else sinceBest++;
              if (nf - lastLsF49 >= 0.04 || nf >= 0.94) {
                const nls = lsFrom(nbp.belief);
                lastLsF49 = nf; sinceBest = 0; bestSeenF49 = nf;
                adopt(nbp, nls, nf);
                if (ls.solved || nf >= 0.94) break;
              } else if (sinceBest >= 2 && nf - lastLsF49 < 0.04) {
                break;
              }
            }
            if (!ls.solved && curF49 - lastLsF49 >= 0.02 && this.work < 700000) {
              const nls = lsFrom(cur.belief);
              adopt(cur, nls, curF49);
            }
          }
          if (monster && !ls.solved && ls.best <= 30) {
            for (const sx of [0x27d4eb2f, 0x165667b1]) {
              const gLS = g.slice();
              for (let c = 0; c < this.N; c++) if (gLS[c] === U) gLS[c] = bestBp.belief[c] >= 0.5 ? F : E;
              const rx = this.localSearch(gLS, bestBp.belief, 12000, (this.puzzleHash ^ sx) >>> 0);
              if (rx.best < ls.best) ls = rx;
              if (ls.solved) break;
            }
          }
          this.belief = bestBp.belief; this.bpMsgs = bestBp;
          this.lsGrid = ls.bestGrid;
          for (let c = 0; c < this.N; c++) this.phase[c] = ls.bestGrid[c];
          if (monster && !ls.solved && ls.best <= 30) {
            const lnsRes = this.lnsFinish(g, bestBp, ls.bestGrid, 250000);
            if (lnsRes) { ls = { best: 0, bestGrid: lnsRes, solved: true }; this.lsGrid = lnsRes; }
          }
          if (ls.solved) this.ss.solvedGrid = ls.bestGrid;
        }
      }
    }
    const ss = this.ss;
    const report = (solved) => ({ grid: ss.solvedGrid, solved, work: this.work, nodes: ss.totalNodes, restarts: ss.restart });
    if (ss.solvedGrid) return report(true);
    this.budget = Infinity;
    this.out = false;
    if (ss.phase === 'cdcl') {
      if (!ss.cdclInitDone) { this.cdclInit(); ss.cdclInitDone = true; }
      const g = this.cdclRun(cumBudget);
      ss.totalNodes = this.conflicts + this.decisions;
      if (g) { ss.solvedGrid = g; return report(true); }
      if (this.conflicts >= 15000) ss.phase = 'main';
      else if (!final) return report(false);
      else ss.phase = 'main';
    }
    if (ss.phase === 'main' && !ss.exhausted) {
      while (this.work < cumBudget) {
        ss.restart++;
        this.nodes = 0;
        this.nodeLimit = 250 * luby(ss.restart);
        this.rngState = (this.puzzleHash ^ Math.imul(ss.restart, 2654435761)) >>> 0;
        // restart perturbation: flip phases of low-confidence cells
        if (ss.restart > 1 && this.belief) {
          for (let c = 0; c < this.N; c++) {
            if (this.rootGrid[c] !== U) continue;
            if (Math.abs(this.belief[c] - 0.5) < 0.45 && this.rng() < 0.06) this.phase[c] = this.phase[c] === F ? E : F;
          }
        }
        const cand = this.buildCandidates(this.rootGrid, this.belief, 0.4);
        let r = null;
        try {
          r = this.dfsMain(this.rootGrid.slice(), [], cand, this.bpMsgs, 0);
        } catch (e) {
          if (e !== ABORT) throw e;
          ss.totalNodes += this.nodes;
          for (let c = 0; c < this.N; c++) this.activity[c] *= 0.95;
          continue;
        }
        ss.totalNodes += this.nodes;
        if (r) { ss.solvedGrid = r; return report(true); }
        ss.exhausted = true;
        break;
      }
      if (ss.solvedGrid) return report(true);
      if (ss.exhausted) { ss.phase = 'B'; ss.bStartWork = this.work; }
      else if (!final) return report(false);
    }
    if (ss.phase === 'B') {
      while (this.work < cumBudget && this.work - ss.bStartWork < 150000) {
        this.nodes = 0; this.abort = false;
        this.nodeLimit = 400 * luby(ss.bRestart);
        this.rngState = (this.puzzleHash ^ Math.imul(ss.bRestart, 2654435761)) >>> 0;
        const r = this.dfs(new Int8Array(this.N));
        ss.totalNodes += this.nodes;
        ss.bRestart++;
        if (r) { ss.solvedGrid = r; return report(true); }
        if (!this.abort) break;
        for (let i = 0; i < this.N; i++) this.activity[i] *= 0.9;
      }
      if (this.work - ss.bStartWork >= 150000) ss.phase = 'done';
      if (!final && ss.phase !== 'done') return report(false);
    }
    if (!final) return report(false);
    this.nodes = ss.totalNodes;
    const g2 = new Int8Array(this.N);
    this.budget = this.work + 80000; this.out = false;
    const st = this.fullProbe(g2, null, true);
    if (st === 'solved') { ss.solvedGrid = g2; return report(true); }
    this.refreshStats(g2);
    for (let c = 0; c < this.N; c++) if (g2[c] === U) g2[c] = (this.lsGrid ? this.lsGrid[c] : (this.cellProb[c] >= 0.5 ? F : E));
    const ok = this.verify(g2);
    ss.solvedGrid = g2;
    return { grid: g2, solved: ok, work: this.work, nodes: this.nodes, restarts: -1 };
  }

  solve(budget, variant) {
    return this.solveTo(budget, variant, true);
  }
}

return Solver;
})();

// ---------- portfolio allocation across the set ----------
// Work units of the two solvers cost different wall time (measured: B about
// 1.8x A per unit), so the set budget is tracked in A-equivalent units and
// capped at the same total the single-solver entry used.
const TOTAL_WEIGHTED = 2400000;
const WEIGHT_B = 1.8;

function readPuzzleTop(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { W: w, H: h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

function solveSet(puzzles) {
  const order = puzzles.map((p, i) => [p.W * p.H, i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((x) => x[1]);
  const A = puzzles.map((p) => new SolverA(p));
  const B = puzzles.map((p) => new SolverB(p));
  const results = new Array(puzzles.length).fill(null);
  const spent = () => A.reduce((a, s) => a + s.work, 0) + WEIGHT_B * B.reduce((a, s) => a + s.work, 0);
  const tryA = (i, cap) => { const r = A[i].solveTo(cap, 0, false); if (r.solved) results[i] = r; };
  const tryB = (i, cap) => { const r = B[i].solveTo(cap, 0, false); if (r.solved) results[i] = r; };
  // Round 0: smallest first, modest slices from both solvers.
  for (const i of order) {
    tryA(i, 250000);
    if (!results[i]) tryB(i, 250000);
  }
  // Later rounds: largest unsolved first, alternating slices. Both solvers
  // resume where they paused, so no restart work is ever repeated.
  for (let round = 1; round <= 6; round++) {
    const unsolved = order.filter((i) => !results[i]).sort((a, b) => puzzles[b].W * puzzles[b].H - puzzles[a].W * puzzles[a].H);
    if (unsolved.length === 0) break;
    for (const i of unsolved) {
      if (spent() >= TOTAL_WEIGHTED) break;
      tryA(i, A[i].work + 250000);
      if (results[i]) continue;
      if (spent() >= TOTAL_WEIGHTED) break;
      tryB(i, B[i].work + 200000);
    }
  }
  // Fallback: A's probing fixpoint fill first. If that grid does not verify,
  // B's final pass (probing fixpoint filled from its local-search grid) gets
  // its chance too; a verified grid from either solver wins.
  for (const i of order) {
    if (results[i]) continue;
    const ra = A[i].solveTo(A[i].work, 0, true);
    if (ra.solved) { results[i] = ra; continue; }
    const rb = B[i].solveTo(B[i].work, 0, true);
    results[i] = rb.solved ? rb : ra;
  }
  return { results, spent: spent() };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => readPuzzleTop(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
const { results } = solveSet(puzzles);
ids.forEach((id, i) => {
  const p = puzzles[i], g = results[i].grid;
  const rows = [];
  for (let y = 0; y < p.H; y++) {
    let row = '';
    for (let x = 0; x < p.W; x++) row += g[y * p.W + x] === 1 ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
});
