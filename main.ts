// Nonogram solver: exact line DP (forward/backward over block placements, with completion
// counts), queue propagation, full probing to a fixpoint, and DFS search guided by belief
// propagation over the line factor graph. Branching is either single-cell in BP-confidence
// order or batch branching (the top BP cells as one decision, siblings flip one cell each),
// with Luby restarts over several BP configurations; a probing DFS with line-completion and
// block branching runs as a fallback phase. All budgets are work counters (line solves),
// never the clock, so two runs agree byte for byte.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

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

// ---------- main: budget allocation across the set ----------
const TOTAL_WORK = 2400000; // work units across all 10 puzzles (calibrated in tests)

function solveSet(puzzles) {
  const order = puzzles.map((p, i) => [p.W * p.H, i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((x) => x[1]);
  const solvers = puzzles.map((p) => new Solver(p));
  const results = new Array(puzzles.length).fill(null);
  const spent = () => solvers.reduce((a, s) => a + s.work, 0);
  // Round 0: smallest first with a modest cumulative cap, so easy puzzles
  // finish cheaply. Later rounds give the largest unsolved puzzle most of
  // the remaining budget (reserving a floor for the others): hard puzzles
  // that need one long uninterrupted portfolio run get it, and because the
  // solver resumes where it paused, no restart work is ever repeated.
  for (const i of order) {
    const r = solvers[i].solveTo(250000, 0, false);
    if (r.solved) results[i] = r;
  }
  for (let round = 1; round <= 3; round++) {
    const unsolved = order.filter((i) => !results[i]).sort((a, b) => puzzles[b].W * puzzles[b].H - puzzles[a].W * puzzles[a].H);
    if (unsolved.length === 0) break;
    for (let u = 0; u < unsolved.length; u++) {
      const i = unsolved[u];
      const remaining = TOTAL_WORK - spent();
      if (remaining <= 0) break;
      const reserve = 150000 * (unsolved.length - u - 1);
      const cap = solvers[i].work + Math.max(200000, remaining - reserve);
      const r = solvers[i].solveTo(cap, 0, false);
      if (r.solved) results[i] = r;
    }
  }
  for (const i of order) {
    if (!results[i]) results[i] = solvers[i].solveTo(solvers[i].work, 0, true);
  }
  return { results, spent: spent() };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
const { results } = solveSet(puzzles);
ids.forEach((id, i) => {
  const p = puzzles[i], g = results[i].grid;
  const rows = [];
  for (let y = 0; y < p.H; y++) {
    let row = '';
    for (let x = 0; x < p.W; x++) row += g[y * p.W + x] === F ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
});
