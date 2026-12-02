// Nonogram solver: complete line solving (automaton DP over each row/column,
// intersected to a fixed point) inside a CDCL-style search with nogood
// learning, minimized reasons, VSIDS branching and Luby restarts.
// Work is budgeted by counters (line-solve steps), never by the clock, so
// two runs on the same set produce byte-identical output.
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------- line automaton (ordered states, bitset DP over 32-bit words) ----------
function buildLine(clue, n) {
  const m = clue.length;
  let S = 0;
  const sIdx = [], fIdx = [];
  for (let j = 0; j < m; j++) { sIdx.push(S); S += clue[j] + 1; fIdx.push(S - 1); }
  const sM = S++;
  const W4 = Math.max(1, Math.ceil(S / 32));
  const stay0 = new Uint32Array(W4), adv0 = new Uint32Array(W4), adv1 = new Uint32Array(W4), accept = new Uint32Array(W4);
  const set = (a, s) => { a[s >> 5] |= 1 << (s & 31); };
  for (let j = 0; j < m; j++) {
    set(stay0, sIdx[j]); set(adv1, sIdx[j]); set(adv0, fIdx[j]);
    for (let k = 1; k < clue[j]; k++) set(adv1, sIdx[j] + k);
  }
  set(stay0, sM); set(accept, sM);
  if (m > 0) set(accept, fIdx[m - 1]);
  return { S, W4, stay0, adv0, adv1, accept, start: m > 0 ? sIdx[0] : sM, n, f: new Uint32Array((n + 1) * W4), bNext: new Uint32Array(W4), tmp: new Uint32Array(W4) };
}

// Solve one line against current cells; write forced values (0/1/2) to out.
// Returns false when the line has no completion.
function solveLine(L, cells, off, stride, out, work) {
  const { W4, stay0, adv0, adv1, accept, start, n, f, bNext, tmp } = L;
  work.units += n * W4;
  f.fill(0); f[start >> 5] = 1 << (start & 31);
  for (let i = 0; i < n; i++) {
    const c = cells[off + i * stride], b = i * W4, nb = (i + 1) * W4;
    let any = 0;
    for (let w = 0; w < W4; w++) {
      let v = 0; const cur = f[b + w];
      if (c !== 1) { v |= cur & stay0[w]; let sh = (cur & adv0[w]) << 1; if (w > 0) sh |= (f[b + w - 1] & adv0[w - 1]) >>> 31; v |= sh; }
      if (c !== 0) { let sh = (cur & adv1[w]) << 1; if (w > 0) sh |= (f[b + w - 1] & adv1[w - 1]) >>> 31; v |= sh; }
      f[nb + w] = v; any |= v;
    }
    if (!any) return false;
  }
  let acc = 0;
  for (let w = 0; w < W4; w++) acc |= f[n * W4 + w] & accept[w];
  if (!acc) return false;
  bNext.set(accept);
  for (let i = n - 1; i >= 0; i--) {
    const c = cells[off + i * stride], b = i * W4;
    let can0 = false, can1 = false;
    for (let w = 0; w < W4; w++) {
      const cur = f[b + w];
      if (c !== 1 && !can0) {
        if ((cur & stay0[w] & bNext[w]) !== 0) can0 = true;
        else { let sh = (cur & adv0[w]) << 1; if (w > 0) sh |= (f[b + w - 1] & adv0[w - 1]) >>> 31; if ((sh & bNext[w]) !== 0) can0 = true; }
      }
      if (c !== 0 && !can1) { let sh = (cur & adv1[w]) << 1; if (w > 0) sh |= (f[b + w - 1] & adv1[w - 1]) >>> 31; if ((sh & bNext[w]) !== 0) can1 = true; }
      if (can0 && can1) break;
    }
    if (!can0 && !can1) return false;
    out[i] = can0 && can1 ? 2 : (can1 ? 1 : 0);
    for (let w = 0; w < W4; w++) {
      let v = 0; const bn = bNext[w];
      if (c !== 1) { v |= bn & stay0[w]; let sh = (bn >>> 1) & adv0[w]; if (w + 1 < W4) sh |= ((bNext[w + 1] & 1) << 31) & adv0[w]; v |= sh; }
      if (c !== 0) { let sh = (bn >>> 1) & adv1[w]; if (w + 1 < W4) sh |= ((bNext[w + 1] & 1) << 31) & adv1[w]; v |= sh; }
      tmp[w] = v;
    }
    bNext.set(tmp);
  }
  return true;
}

// Feasibility only (forward pass), contiguous cells.
function lineFeasible(L, cells, work) {
  const { W4, stay0, adv0, adv1, accept, start, n, f } = L;
  work.units += n * W4;
  f.fill(0); f[start >> 5] = 1 << (start & 31);
  for (let i = 0; i < n; i++) {
    const c = cells[i], b = i * W4, nb = (i + 1) * W4;
    let any = 0;
    for (let w = 0; w < W4; w++) {
      let v = 0; const cur = f[b + w];
      if (c !== 1) { v |= cur & stay0[w]; let sh = (cur & adv0[w]) << 1; if (w > 0) sh |= (f[b + w - 1] & adv0[w - 1]) >>> 31; v |= sh; }
      if (c !== 0) { let sh = (cur & adv1[w]) << 1; if (w > 0) sh |= (f[b + w - 1] & adv1[w - 1]) >>> 31; v |= sh; }
      f[nb + w] = v; any |= v;
    }
    if (!any) return false;
  }
  let acc = 0;
  for (let w = 0; w < W4; w++) acc |= f[n * W4 + w] & accept[w];
  return acc !== 0;
}

// Does the line (contiguous cells) force position pos to value v?
function lineForces(L, cells, pos, v, work) {
  const { W4, stay0, adv0, adv1, accept, start, n, f, bNext, tmp } = L;
  work.units += n * W4;
  f.fill(0); f[start >> 5] = 1 << (start & 31);
  for (let i = 0; i < n; i++) {
    const c = cells[i], b = i * W4, nb = (i + 1) * W4;
    let any = 0;
    for (let w = 0; w < W4; w++) {
      let vv = 0; const cur = f[b + w];
      if (c !== 1) { vv |= cur & stay0[w]; let sh = (cur & adv0[w]) << 1; if (w > 0) sh |= (f[b + w - 1] & adv0[w - 1]) >>> 31; vv |= sh; }
      if (c !== 0) { let sh = (cur & adv1[w]) << 1; if (w > 0) sh |= (f[b + w - 1] & adv1[w - 1]) >>> 31; vv |= sh; }
      f[nb + w] = vv; any |= vv;
    }
    if (!any) return true;
  }
  let acc = 0;
  for (let w = 0; w < W4; w++) acc |= f[n * W4 + w] & accept[w];
  if (!acc) return true;
  bNext.set(accept);
  for (let i = n - 1; i >= pos; i--) {
    const c = cells[i];
    if (i === pos) {
      const b = i * W4;
      let can0 = false, can1 = false;
      for (let w = 0; w < W4; w++) {
        const cur = f[b + w];
        if (c !== 1 && !can0) {
          if ((cur & stay0[w] & bNext[w]) !== 0) can0 = true;
          else { let sh = (cur & adv0[w]) << 1; if (w > 0) sh |= (f[b + w - 1] & adv0[w - 1]) >>> 31; if ((sh & bNext[w]) !== 0) can0 = true; }
        }
        if (c !== 0 && !can1) { let sh = (cur & adv1[w]) << 1; if (w > 0) sh |= (f[b + w - 1] & adv1[w - 1]) >>> 31; if ((sh & bNext[w]) !== 0) can1 = true; }
        if (can0 && can1) break;
      }
      return v === 1 ? (can1 && !can0) : (can0 && !can1);
    }
    for (let w = 0; w < W4; w++) {
      let vv = 0; const bn = bNext[w];
      if (c !== 1) { vv |= bn & stay0[w]; let sh = (bn >>> 1) & adv0[w]; if (w + 1 < W4) sh |= ((bNext[w + 1] & 1) << 31) & adv0[w]; vv |= sh; }
      if (c !== 0) { let sh = (bn >>> 1) & adv1[w]; if (w + 1 < W4) sh |= ((bNext[w + 1] & 1) << 31) & adv1[w]; vv |= sh; }
      tmp[w] = vv;
    }
    bNext.set(tmp);
  }
  return false;
}

// Array automaton for completion counting (initial phase/activity only).
function buildAutoArr(clue, n) {
  const m = clue.length;
  const sIdx = [], fIdx = [], inIdx = [];
  let S = 0;
  for (let j = 0; j < m; j++) { sIdx.push(S++); inIdx.push([]); for (let k = 1; k < clue[j]; k++) inIdx[j].push(S++); fIdx.push(S++); }
  const sM = S++;
  const t0 = new Int16Array(S).fill(-1), t1 = new Int16Array(S).fill(-1);
  for (let j = 0; j < m; j++) {
    t0[sIdx[j]] = sIdx[j];
    t1[sIdx[j]] = clue[j] === 1 ? fIdx[j] : inIdx[j][0];
    for (let k = 1; k < clue[j]; k++) t1[inIdx[j][k - 1]] = (k + 1 === clue[j]) ? fIdx[j] : inIdx[j][k];
    t0[fIdx[j]] = j + 1 < m ? sIdx[j + 1] : sM;
  }
  t0[sM] = sM;
  const accept = new Uint8Array(S); accept[sM] = 1;
  if (m > 0) accept[fIdx[m - 1]] = 1;
  return { S, t0, t1, start: m > 0 ? sIdx[0] : sM, accept, n };
}

const CAPC = 1e15;
function lineCellCounts(A, cells, off, stride, c0out, c1out) {
  const { S, t0, t1, start, accept, n } = A;
  const fc = new Float64Array((n + 1) * S), bc = new Float64Array((n + 1) * S);
  fc[start] = 1;
  for (let i = 0; i < n; i++) {
    const c = cells[off + i * stride], b = i * S, nb = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const v = fc[b + s]; if (!v) continue;
      if (c !== 1) { const ns = t0[s]; if (ns >= 0) fc[nb + ns] = Math.min(CAPC, fc[nb + ns] + v); }
      if (c !== 0) { const ns = t1[s]; if (ns >= 0) fc[nb + ns] = Math.min(CAPC, fc[nb + ns] + v); }
    }
  }
  for (let s = 0; s < S; s++) if (accept[s]) bc[n * S + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const c = cells[off + i * stride], b = i * S, nb = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let v = 0;
      if (c !== 1) { const ns = t0[s]; if (ns >= 0) v += bc[nb + ns]; }
      if (c !== 0) { const ns = t1[s]; if (ns >= 0) v += bc[nb + ns]; }
      bc[b + s] = Math.min(CAPC, v);
    }
  }
  let total = 0;
  for (let s = 0; s < S; s++) if (accept[s]) total += fc[n * S + s];
  for (let i = 0; i < n; i++) {
    const c = cells[off + i * stride], b = i * S, nb = (i + 1) * S;
    let c0 = 0, c1 = 0;
    for (let s = 0; s < S; s++) {
      const v = fc[b + s]; if (!v) continue;
      if (c !== 1) { const ns = t0[s]; if (ns >= 0) c0 += v * bc[nb + ns]; }
      if (c !== 0) { const ns = t1[s]; if (ns >= 0) c1 += v * bc[nb + ns]; }
    }
    c0out[i] = c0; c1out[i] = c1;
  }
  return total;
}

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}

// ---------- CDCL solver ----------
function solveCDCL(p, budgetUnits, mode) {
  const { W, H } = p;
  const N = W * H;
  const work = { units: 0 };
  const lines = [];
  for (let y = 0; y < H; y++) { const cs = []; for (let x = 0; x < W; x++) cs.push(y * W + x); lines.push({ L: buildLine(p.rows[y], W), cells: cs, off: y * W, stride: 1 }); }
  for (let x = 0; x < W; x++) { const cs = []; for (let y = 0; y < H; y++) cs.push(y * W + x); lines.push({ L: buildLine(p.cols[x], H), cells: cs, off: x, stride: W }); }
  const NL = lines.length;
  const out = new Int8Array(Math.max(W, H));
  const val = new Int8Array(N).fill(2);
  const level = new Int32Array(N).fill(-1);
  const tpos = new Int32Array(N).fill(-1);
  const reason = new Int32Array(N).fill(-3);
  const assignId = new Int32Array(N).fill(0);
  let assignCounter = 0;
  const trail = [];
  const trailLim = [0];
  let curLevel = 0;
  const activity = new Float64Array(N);
  let actInc = 1;
  const phase = new Int8Array(N).fill(1);
  let nogoods = [];
  let cellNogoods = Array.from({ length: N }, () => []);
  let conflicts = 0, decisions = 0, props = 0;
  const lineQueue = [];
  const inLineQ = new Uint8Array(NL);
  function enqueueLine(li) { if (!inLineQ[li]) { inLineQ[li] = 1; lineQueue.push(li); } }
  function assign(cell, v, rsn) {
    val[cell] = v; level[cell] = curLevel; tpos[cell] = trail.length; reason[cell] = rsn;
    assignId[cell] = ++assignCounter; trail.push(cell);
    enqueueLine((cell / W) | 0); enqueueLine(H + (cell % W));
    for (const e of cellNogoods[cell]) { const ng = nogoods[e[0]]; ng.nUn--; if (ng.vals[e[1]] === v) ng.nTrue++; }
  }
  const heap = [];
  function heapPush(cell) {
    heap.push(cell);
    let i = heap.length - 1;
    while (i > 0) { const par = (i - 1) >> 1; if (activity[heap[par]] >= activity[heap[i]]) break; const t = heap[par]; heap[par] = heap[i]; heap[i] = t; i = par; }
  }
  function heapPop() {
    while (heap.length) {
      const top = heap[0];
      const last = heap.pop();
      if (heap.length) {
        heap[0] = last;
        let i = 0;
        for (;;) {
          let l = 2 * i + 1, r = l + 1, m = i;
          if (l < heap.length && activity[heap[l]] > activity[heap[m]]) m = l;
          if (r < heap.length && activity[heap[r]] > activity[heap[m]]) m = r;
          if (m === i) break;
          const t = heap[m]; heap[m] = heap[i]; heap[i] = t; i = m;
        }
      }
      if (val[top] === 2) return top;
    }
    return -1;
  }
  let lc = 0;
  function undoTo(lvl) {
    const target = lvl < curLevel ? trailLim[lvl + 1] : trail.length;
    while (trail.length > target) {
      const cell = trail.pop();
      phase[cell] = val[cell];
      for (const e of cellNogoods[cell]) { const ng = nogoods[e[0]]; ng.nUn++; if (ng.vals[e[1]] === val[cell]) ng.nTrue--; }
      val[cell] = 2; level[cell] = -1; tpos[cell] = -1; reason[cell] = -3;
      heapPush(cell);
    }
    trailLim.length = lvl + 1;
    curLevel = lvl;
    lineQueue.length = 0; inLineQ.fill(0);
    lc = trail.length;
  }
  function propagate() {
    let qi = 0;
    while (true) {
      while (lc < trail.length) {
        const cell = trail[lc++];
        for (const e of cellNogoods[cell]) {
          const ng = nogoods[e[0]];
          if (ng.nTrue === ng.lits.length) { ng.used++; return { type: 'nogood', id: e[0] }; }
          if (ng.nTrue === ng.lits.length - 1 && ng.nUn === 1) {
            ng.used++;
            for (let i = 0; i < ng.lits.length; i++) if (val[ng.lits[i]] === 2) { assign(ng.lits[i], 1 - ng.vals[i], -2 - e[0]); break; }
          }
        }
      }
      if (qi >= lineQueue.length) {
        if (lc >= trail.length) return null;
        continue;
      }
      const li = lineQueue[qi++]; inLineQ[li] = 0; props++;
      const ln = lines[li];
      if (!solveLine(ln.L, val, ln.off, ln.stride, out, work)) return { type: 'line', id: li };
      for (let i = 0; i < ln.cells.length; i++) {
        const cell = ln.cells[i];
        if (val[cell] === 2 && out[i] !== 2) assign(cell, out[i], li);
      }
    }
  }
  // --- minimization (ddmin with a per-analysis test budget) ---
  const tmpCells = new Int8Array(Math.max(W, H));
  function fillTmp(li, subset) {
    const ln = lines[li];
    tmpCells.fill(2);
    for (const c of subset) {
      const pos = ln.stride === 1 ? c - ln.off : (c - ln.off) / ln.stride;
      tmpCells[pos] = val[c];
    }
  }
  let minBudget = 0;
  function ddmin(cand, test) {
    let set = cand.slice();
    let chunk = Math.max(1, set.length >> 1);
    while (chunk >= 1 && set.length > 1) {
      let i = 0, removed = false;
      while (i < set.length) {
        if (minBudget <= 0) return set;
        const trial = set.slice(0, i).concat(set.slice(i + chunk));
        if (trial.length < set.length) {
          minBudget--;
          if (test(trial)) { set = trial; removed = true; } else i += chunk;
        } else i += chunk;
      }
      if (!removed) chunk >>= 1;
    }
    return set;
  }
  const reasonCache = new Map();
  function minimizedReason(cell) {
    const id = assignId[cell];
    if (reasonCache.has(id)) return reasonCache.get(id);
    const rsn = reason[cell];
    let res;
    if (rsn >= 0) {
      const ln = lines[rsn];
      const cand = [];
      for (const c of ln.cells) if (c !== cell && val[c] !== 2 && tpos[c] < tpos[cell]) cand.push(c);
      const pos = ln.stride === 1 ? cell - ln.off : (cell - ln.off) / ln.stride;
      const tv = val[cell];
      res = ddmin(cand, (subset) => { fillTmp(rsn, subset); return lineForces(ln.L, tmpCells, pos, tv, work); });
    } else if (rsn <= -2) {
      res = nogoods[-2 - rsn].lits.filter((c) => c !== cell);
    } else res = [];
    reasonCache.set(id, res);
    return res;
  }
  function minimizedConflictLine(li) {
    const ln = lines[li];
    const cand = [];
    for (const c of ln.cells) if (val[c] !== 2) cand.push(c);
    const res = ddmin(cand, (subset) => { fillTmp(li, subset); return !lineFeasible(ln.L, tmpCells, work); });
    const mp = new Map();
    for (const c of res) mp.set(c, val[c]);
    return mp;
  }
  function analyze(conflict) {
    conflicts++;
    minBudget = 500;
    let C = new Map();
    if (conflict.type === 'line') C = minimizedConflictLine(conflict.id);
    else { const ng = nogoods[conflict.id]; ng.lits.forEach((c, i) => C.set(c, ng.vals[i])); }
    let count = 0;
    for (const c of C.keys()) if (level[c] === curLevel) count++;
    const seen = new Set();
    let ti = trail.length - 1;
    while (count > 1) {
      while (ti >= 0 && !C.has(trail[ti])) ti--;
      const cell = trail[ti--];
      C.delete(cell); count--;
      if (!seen.has(cell)) { seen.add(cell); activity[cell] += actInc; heapPush(cell); }
      for (const rc of minimizedReason(cell)) {
        if (!C.has(rc)) {
          C.set(rc, val[rc]);
          if (level[rc] === curLevel) count++;
          if (!seen.has(rc)) { seen.add(rc); activity[rc] += actInc; heapPush(rc); }
        }
      }
    }
    actInc *= 1.05;
    if (actInc > 1e100) { for (let i = 0; i < N; i++) activity[i] *= 1e-100; actInc *= 1e-100; }
    let uip = -1;
    for (const c of C.keys()) if (level[c] === curLevel) uip = c;
    if (uip < 0) throw new Error('no uip');
    const cset = new Set(C.keys());
    const memo = new Map();
    function redundant(cell, stack) {
      if (level[cell] === 0) return true;
      if (reason[cell] === -1) return false;
      if (memo.has(cell)) return memo.get(cell);
      if (stack.has(cell)) return false;
      stack.add(cell);
      let ok = true;
      for (const rc of minimizedReason(cell)) {
        if (rc === uip) { ok = false; break; }
        if (cset.has(rc)) continue;
        if (!redundant(rc, stack)) { ok = false; break; }
      }
      stack.delete(cell);
      memo.set(cell, ok);
      return ok;
    }
    for (const c of [...C.keys()]) {
      if (c === uip) continue;
      if (redundant(c, new Set())) C.delete(c);
    }
    let bjLevel = 0;
    for (const c of C.keys()) if (c !== uip && level[c] > bjLevel) bjLevel = level[c];
    const lits = [...C.keys()];
    const vals = lits.map((c) => C.get(c));
    const lbd = new Set(lits.map((c) => level[c])).size;
    const ngid = nogoods.length;
    const ng = { lits, vals, nTrue: 0, nUn: 0, used: 0, lbd };
    nogoods.push(ng);
    lits.forEach((c, i) => cellNogoods[c].push([ngid, i]));
    undoTo(bjLevel);
    ng.nTrue = 0; ng.nUn = 0;
    lits.forEach((c, i) => { if (val[c] === 2) ng.nUn++; else if (val[c] === vals[i]) ng.nTrue++; });
    assign(uip, 1 - C.get(uip), -2 - ngid);
  }
  function reduceNogoods() {
    const referenced = new Set();
    for (const c of trail) if (reason[c] <= -2) referenced.add(-2 - reason[c]);
    const oldToNew = new Map();
    const keep = [];
    for (let i = 0; i < nogoods.length; i++) {
      const ng = nogoods[i];
      if (referenced.has(i) || ng.lbd <= 10 || ng.lits.length <= 16) { oldToNew.set(i, keep.length); keep.push(ng); }
      ng.used = 0;
    }
    nogoods = keep;
    cellNogoods = Array.from({ length: N }, () => []);
    nogoods.forEach((ng, i) => {
      ng.nTrue = 0; ng.nUn = 0;
      ng.lits.forEach((c, j) => { cellNogoods[c].push([i, j]); if (val[c] === 2) ng.nUn++; else if (val[c] === ng.vals[j]) ng.nTrue++; });
    });
    for (const c of trail) if (reason[c] <= -2) reason[c] = -2 - oldToNew.get(-2 - reason[c]);
    lc = trail.length;
  }
  // initial phase / activity from completion counts
  {
    const c0 = new Float64Array(Math.max(W, H)), c1 = new Float64Array(Math.max(W, H));
    const rowTot = [], colTot = [], prob = new Float64Array(N).fill(0.5);
    for (let y = 0; y < H; y++) {
      const A = buildAutoArr(p.rows[y], W);
      rowTot.push(lineCellCounts(A, val, y * W, 1, c0, c1));
      for (let x = 0; x < W; x++) { const s = c0[x] + c1[x]; prob[y * W + x] = s > 0 ? c1[x] / s : 0.5; }
    }
    for (let x = 0; x < W; x++) {
      const A = buildAutoArr(p.cols[x], H);
      colTot.push(lineCellCounts(A, val, x, W, c0, c1));
      for (let y = 0; y < H; y++) { const s = c0[y] + c1[y]; const pc = s > 0 ? c1[y] / s : 0.5; prob[y * W + x] = (prob[y * W + x] + pc) / 2; }
    }
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const i = y * W + x;
      phase[i] = prob[i] >= 0.5 ? 1 : 0;
      activity[i] = -(Math.log(rowTot[y] + 1) + Math.log(colTot[x] + 1)) + 100;
    }
  }
  for (let i = 0; i < N; i++) heapPush(i);
  for (let li = 0; li < NL; li++) enqueueLine(li);
  // row-mode helpers
  const rowAuto = p.rows.map((c) => buildAutoArr(c, W));
  const rc0 = new Float64Array(W), rc1 = new Float64Array(W);
  function rowOrderDecision() {
    for (let y = 0; y < H; y++) {
      let has = false;
      for (let x = 0; x < W; x++) if (val[y * W + x] === 2) { has = true; break; }
      if (!has) continue;
      lineCellCounts(rowAuto[y], val, y * W, 1, rc0, rc1);
      let best = -1, bs = -1, bv = 1;
      for (let x = 0; x < W; x++) {
        const c = y * W + x;
        if (val[c] !== 2) continue;
        const sc = Math.min(rc0[x], rc1[x]);
        if (sc > bs) { bs = sc; best = c; bv = rc1[x] >= rc0[x] ? 1 : 0; }
      }
      return { cell: best, value: bv };
    }
    return null;
  }
  let bestSnapshot = null, bestAssigned = -1;
  let sinceRestart = 0, lubyIdx = 0;
  const lubySeq = [1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, 1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, 16];
  while (work.units < budgetUnits) {
    const confl = propagate();
    if (confl) {
      if (curLevel === 0) break;
      analyze(confl);
      sinceRestart++;
      continue;
    }
    if (trail.length > bestAssigned) { bestAssigned = trail.length; bestSnapshot = Int8Array.from(val); }
    if (trail.length === N) return { solved: true, grid: Int8Array.from(val), units: work.units, conflicts };
    if (sinceRestart >= 100 * lubySeq[lubyIdx % lubySeq.length]) {
      lubyIdx++; sinceRestart = 0;
      undoTo(0);
      if (nogoods.length > 3000) reduceNogoods();
      continue;
    }
    let cell, cellVal;
    if (mode === 'row') {
      const d = rowOrderDecision();
      if (!d) break;
      cell = d.cell; cellVal = d.value;
    } else {
      cell = heapPop();
      if (cell < 0) break;
      cellVal = phase[cell];
    }
    curLevel++; trailLim.push(trail.length); decisions++;
    assign(cell, cellVal, -1);
  }
  // fallback: best consistent snapshot, unknowns filled by count majority
  const grid = bestSnapshot ? Int8Array.from(bestSnapshot) : new Int8Array(N).fill(2);
  {
    const c0 = new Float64Array(Math.max(W, H)), c1 = new Float64Array(Math.max(W, H));
    const prob = new Float64Array(N).fill(0.5);
    for (let y = 0; y < H; y++) {
      lineCellCounts(rowAuto[y], grid, y * W, 1, c0, c1);
      for (let x = 0; x < W; x++) { const s = c0[x] + c1[x]; prob[y * W + x] = s > 0 ? c1[x] / s : 0.5; }
    }
    for (let i = 0; i < N; i++) if (grid[i] === 2) grid[i] = prob[i] >= 0.5 ? 1 : 0;
  }
  return { solved: false, grid, units: work.units, conflicts };
}

function verifyGrid(p, grid) {
  const { W, H, rows, cols } = p;
  const clueOf = (cells) => { const o = []; let r = 0; for (const c of cells) { if (c) r++; else if (r) { o.push(r); r = 0; } } if (r) o.push(r); return o; };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) { const row = []; for (let x = 0; x < W; x++) row.push(grid[y * W + x] === 1); if (!same(clueOf(row), rows[y])) return false; }
  for (let x = 0; x < W; x++) { const col = []; for (let y = 0; y < H; y++) col.push(grid[y * W + x] === 1); if (!same(clueOf(col), cols[x])) return false; }
  return true;
}


// ---------- BP-guided search ----------
function buildAuto(clue,n){
  const m=clue.length; const Sidx=[],Fidx=[],Inidx=[]; let S=0;
  for(let j=0;j<m;j++){Sidx.push(S++);Inidx.push([]);for(let k=1;k<clue[j];k++)Inidx[j].push(S++);Fidx.push(S++);}
  const Sm=S++; const t0=new Int16Array(S).fill(-1),t1=new Int16Array(S).fill(-1);
  for(let j=0;j<m;j++){t0[Sidx[j]]=Sidx[j];t1[Sidx[j]]=clue[j]===1?Fidx[j]:Inidx[j][0];
    for(let k=1;k<clue[j];k++)t1[Inidx[j][k-1]]=(k+1===clue[j])?Fidx[j]:Inidx[j][k];
    t0[Fidx[j]]=j+1<m?Sidx[j+1]:Sm;}
  t0[Sm]=Sm; const accept=new Uint8Array(S);accept[Sm]=1;if(m>0)accept[Fidx[m-1]]=1;
  const rev0=[],rev1=[]; for(let s2=0;s2<S;s2++){rev0.push([]);rev1.push([]);}
  for(let s2=0;s2<S;s2++){if(t0[s2]>=0)rev0[t0[s2]].push(s2); if(t1[s2]>=0)rev1[t1[s2]].push(s2);}
  return{S,t0,t1,rev0,rev1,start:m>0?Sidx[0]:Sm,accept,n,_F:new Float64Array((n+1)*S),_B:new Float64Array((n+1)*S),_out:new Float64Array(n),_mark:new Int32Array(S),_stamp:0,_lf:new Int16Array((n+1)*S),_lb:new Int16Array((n+1)*S),_lv:new Int16Array((n+1)*S),_cf:new Int16Array(n+1),_cb:new Int16Array(n+1),_cv:new Int16Array(n+1)};
}
const NEG=-1e18;
const LSE_TAB=new Float64Array(30001);
for(let i=0;i<=30000;i++)LSE_TAB[i]=Math.log1p(Math.exp(-i/1000));
function lse(a,b){if(a<=NEG/2)return b;if(b<=NEG/2)return a;const d=a-b;if(d>30)return a;if(d<-30)return b;const ad=d>0?d:-d;const x=ad*1000;const i=x|0;const f=x-i;const c=LSE_TAB[i]+(LSE_TAB[i+1]-LSE_TAB[i])*f;return (d>0?a:b)+c;}
function bpLine(A,w,fixed){
  const{S,t0,t1,rev0,rev1,start,accept,n}=A;
  const F=A._F,B=A._B,mark=A._mark;
  const lf=A._lf,lb=A._lb,lv=A._lv; // Int16Array((n+1)*S) state lists
  const cf=A._cf,cb=A._cb,cv=A._cv; // Int16Array(n+1) counts
  lf[0]=start; cf[0]=1;
  for(let i=0;i<n;i++){const fv=fixed[i]; const b=i*S,nb=(i+1)*S; A._stamp++; let cnt=0;
    for(let k=0;k<cf[i];k++){const s2=lf[b+k];
      if(fv!==1){const t=t0[s2]; if(t>=0&&mark[t]!==A._stamp){mark[t]=A._stamp;lf[nb+cnt++]=t;}}
      if(fv!==0){const t=t1[s2]; if(t>=0&&mark[t]!==A._stamp){mark[t]=A._stamp;lf[nb+cnt++]=t;}}
    }
    if(!cnt)return false; cf[i+1]=cnt;}
  let anyAcc=false; for(let k=0;k<cf[n];k++)if(accept[lf[n*S+k]])anyAcc=true; if(!anyAcc)return false;
  let cntb=0; for(let s2=0;s2<S;s2++)if(accept[s2])lb[n*S+cntb++]=s2; cb[n]=cntb;
  for(let i=n-1;i>=0;i--){const fv=fixed[i]; const b=i*S,nb=(i+1)*S; A._stamp++; let cnt=0;
    for(let k=0;k<cb[i+1];k++){const s2=lb[nb+k];
      if(fv!==1){const rv=rev0[s2]; for(let j=0;j<rv.length;j++){const p2=rv[j]; if(mark[p2]!==A._stamp){mark[p2]=A._stamp;lb[b+cnt++]=p2;}}}
      if(fv!==0){const rv=rev1[s2]; for(let j=0;j<rv.length;j++){const p2=rv[j]; if(mark[p2]!==A._stamp){mark[p2]=A._stamp;lb[b+cnt++]=p2;}}}
    }
    cb[i]=cnt;}
  for(let i=0;i<=n;i++){const b=i*S; A._stamp++; for(let k=0;k<cb[i];k++)mark[lb[b+k]]=A._stamp;
    let cnt=0; for(let k=0;k<cf[i];k++){const s2=lf[b+k]; if(mark[s2]===A._stamp)lv[b+cnt++]=s2;}
    if(!cnt)return false; cv[i]=cnt;}
  F.fill(NEG); B.fill(NEG);
  F[start]=0;
  for(let i=0;i<n;i++){const b=i*S,nb=(i+1)*S,fv=fixed[i];
    const lw0=fv===1?NEG:0, lw1=fv===0?NEG:(fv===1?0:w[i]);
    for(let k=0;k<cv[i];k++){const s2=lv[b+k]; const fvv=F[b+s2]; if(fvv<=NEG/2)continue;
      const n0=t0[s2]; if(n0>=0&&lw0>NEG/2)F[nb+n0]=lse(F[nb+n0],fvv+lw0);
      const n1=t1[s2]; if(n1>=0&&lw1>NEG/2)F[nb+n1]=lse(F[nb+n1],fvv+lw1);}}
  for(let k=0;k<cv[n];k++){const s2=lv[n*S+k]; if(accept[s2])B[n*S+s2]=0;}
  for(let i=n-1;i>=0;i--){const b=i*S,nb=(i+1)*S,fv=fixed[i];
    const lw0=fv===1?NEG:0, lw1=fv===0?NEG:(fv===1?0:w[i]);
    for(let k=0;k<cv[i];k++){const s2=lv[b+k]; let best=NEG;
      const n0=t0[s2]; if(n0>=0&&lw0>NEG/2)best=lse(best,lw0+B[nb+n0]);
      const n1=t1[s2]; if(n1>=0&&lw1>NEG/2)best=lse(best,lw1+B[nb+n1]);
      B[b+s2]=best;}}
  if(B[start]<=NEG/2)return false;
  const out=A._out;
  for(let i=0;i<n;i++){if(fixed[i]!==2){out[i]=0;continue;} const b=i*S,nb=(i+1)*S;let s0=NEG,s1=NEG;
    for(let k=0;k<cv[i];k++){const s2=lv[b+k]; const fvv=F[b+s2]; if(fvv<=NEG/2)continue;
      const n0=t0[s2]; if(n0>=0)s0=lse(s0,fvv+B[nb+n0]);
      const n1=t1[s2]; if(n1>=0)s1=lse(s1,fvv+B[nb+n1]);}
    out[i]=s1-s0;}
  return true;
}
function solveBP(p,budgetUnits,opts){
  const{W,H}=p,N=W*H;
  const rowA=p.rows.map(c=>buildAuto(c,W)),colA=p.cols.map(c=>buildAuto(c,H));
  const rowL=p.rows.map(c=>buildLine(c,W)),colL=p.cols.map(c=>buildLine(c,H));
  const out=new Int8Array(Math.max(W,H)); const dummyWork={units:0};
  let bpOps=0,propOps=0,budgetHit=false;
  const units=()=>bpOps+propOps*300;
  function propagate(cells,seed,assigned){
    const inQ=new Uint8Array(W+H);const q=[];
    for(const li of seed)if(!inQ[li]){q.push(li);inQ[li]=1;}
    let qi=0;
    while(qi<q.length){const li=q[qi++];inQ[li]=0; propOps++;
      if(li<H){if(!solveLine(rowL[li],cells,li*W,1,out,dummyWork))return false;
        for(let x=0;x<W;x++){const id=li*W+x;if(cells[id]===2&&out[x]!==2){cells[id]=out[x];if(assigned)assigned.push(id);if(!inQ[H+x]){q.push(H+x);inQ[H+x]=1;}}}}
      else{const x=li-H;if(!solveLine(colL[x],cells,x,W,out,dummyWork))return false;
        for(let y=0;y<H;y++){const id=y*W+x;if(cells[id]===2&&out[y]!==2){cells[id]=out[y];if(assigned)assigned.push(id);if(!inQ[y]){q.push(y);inQ[y]=1;}}}}
    }return true;}
  const wRow=new Float64Array(W),wCol=new Float64Array(H);
  const fixedRow=new Int8Array(W),fixedCol=new Int8Array(H);
  function runBP(cells,mr,mc,dirtyR,dirtyC,opts){
    if(opts.exactBP){
      for(let it=0;it<opts.iters;it++){
        let maxDelta=0;
        for(let y=0;y<H;y++){
          let hasUnk=false;
          for(let x=0;x<W;x++){wRow[x]=mc[y*W+x];fixedRow[x]=cells[y*W+x]; if(fixedRow[x]===2)hasUnk=true;}
          if(!hasUnk)continue;
          bpOps+=W*rowA[y].S*3;
          if(units()>budgetUnits){budgetHit=true;return false;}
          if(!bpLine(rowA[y],wRow,fixedRow))return false;
          const o=rowA[y]._out;
          for(let x=0;x<W;x++){const idx=y*W+x; if(cells[idx]!==2)continue; const nv=mr[idx]*(1-opts.damp)+o[x]*opts.damp; const d=Math.abs(nv-mr[idx]); if(d>maxDelta)maxDelta=d; mr[idx]=nv;}
        }
        for(let x=0;x<W;x++){
          let hasUnk=false;
          for(let y=0;y<H;y++){wCol[y]=mr[y*W+x];fixedCol[y]=cells[y*W+x]; if(fixedCol[y]===2)hasUnk=true;}
          if(!hasUnk)continue;
          bpOps+=H*colA[x].S*3;
          if(units()>budgetUnits){budgetHit=true;return false;}
          if(!bpLine(colA[x],wCol,fixedCol))return false;
          const o=colA[x]._out;
          for(let y=0;y<H;y++){const idx=y*W+x; if(cells[idx]!==2)continue; const nv=mc[idx]*(1-opts.damp)+o[y]*opts.damp; const d=Math.abs(nv-mc[idx]); if(d>maxDelta)maxDelta=d; mc[idx]=nv;}
        }
        if(maxDelta<1e-4)break;
      }
      return true;
    }
    for(let it=0;it<opts.iters;it++){
      let anyDirty=false;
      for(let y=0;y<H;y++){
        if(!dirtyR[y])continue; dirtyR[y]=0; anyDirty=true;
        let hasUnk=false;
        for(let x=0;x<W;x++){wRow[x]=mc[y*W+x];fixedRow[x]=cells[y*W+x]; if(fixedRow[x]===2)hasUnk=true;}
        if(!hasUnk)continue;
        bpOps+=W*rowA[y].S*3;
        if(units()>budgetUnits){budgetHit=true;return false;}
        if(!bpLine(rowA[y],wRow,fixedRow))return false;
        const o=rowA[y]._out;
        for(let x=0;x<W;x++){const idx=y*W+x; if(cells[idx]!==2)continue; const nv=mr[idx]*(1-opts.damp)+o[x]*opts.damp; if(Math.abs(nv-mr[idx])>0.03)dirtyC[x]=1; mr[idx]=nv;}
      }
      for(let x=0;x<W;x++){
        if(!dirtyC[x])continue; dirtyC[x]=0; anyDirty=true;
        let hasUnk=false;
        for(let y=0;y<H;y++){wCol[y]=mr[y*W+x];fixedCol[y]=cells[y*W+x]; if(fixedCol[y]===2)hasUnk=true;}
        if(!hasUnk)continue;
        bpOps+=H*colA[x].S*3;
        if(units()>budgetUnits){budgetHit=true;return false;}
        if(!bpLine(colA[x],wCol,fixedCol))return false;
        const o=colA[x]._out;
        for(let y=0;y<H;y++){const idx=y*W+x; if(cells[idx]!==2)continue; const nv=mc[idx]*(1-opts.damp)+o[y]*opts.damp; if(Math.abs(nv-mc[idx])>0.03)dirtyR[y]=1; mc[idx]=nv;}
      }
      if(!anyDirty)break;
    }
    return true;
  }
  const cells0=new Int8Array(N).fill(2); const all=[];for(let i=0;i<W+H;i++)all.push(i);
  let bestGrid=Int8Array.from(cells0),bestAssigned=-1;
  function noteBest(cells){let a=0;for(const c of cells)if(c!==2)a++; if(a>bestAssigned){bestAssigned=a;bestGrid=Int8Array.from(cells);} return a;}
  if(!propagate(cells0,all,null))return{solved:false,grid:fallbackFill(p,cells0),units:units(),bestGrid,bestAssigned:0};
  noteBest(cells0);
  const cycles=[opts];
  for(const opts of cycles){
    const cycleCap=budgetUnits;
    let rngState=(opts.shuffleSeed||0)>>>0;
    function tryAssign(fr,v){
      const copy=Int8Array.from(fr.cells); copy[fr.candCell]=v;
      const assigned=[fr.candCell];
      if(!propagate(copy,[(fr.candCell/W)|0,H+(fr.candCell%W)],assigned))return null;
      noteBest(copy);
      const dirtyR=Uint8Array.from(fr.dirtyR),dirtyC=Uint8Array.from(fr.dirtyC);
      for(const id of assigned){dirtyR[(id/W)|0]=1;dirtyC[id%W]=1;}
      return{cells:copy,mr:fr.mr,mc:fr.mc,dirtyR,dirtyC,queue:fr.queue.slice(),stage:0,candCell:-1,candVal:0};
    }
    const stack=[{cells:Int8Array.from(cells0),mr:new Float64Array(N),mc:new Float64Array(N),dirtyR:new Uint8Array(H).fill(1),dirtyC:new Uint8Array(W).fill(1),queue:null,stage:0,candCell:-1,candVal:0}];
    while(stack.length){
      if(budgetHit||units()>cycleCap)break;
      const fr=stack[stack.length-1];
      if(fr.stage===0){
        let unk=0; for(const c of fr.cells)if(c===2)unk++;
        if(unk===0)return{solved:true,grid:Int8Array.from(fr.cells),units:units(),bestGrid,bestAssigned:N};
        if(!fr.queue||fr.queue.length===0){
          fr.mr=Float64Array.from(fr.mr); fr.mc=Float64Array.from(fr.mc); fr.dirtyR=Uint8Array.from(fr.dirtyR); fr.dirtyC=Uint8Array.from(fr.dirtyC);
          if(!runBP(fr.cells,fr.mr,fr.mc,fr.dirtyR,fr.dirtyC,opts)){if(budgetHit)break;stack.pop();continue;}
          const q=[];
          for(let i=0;i<N;i++){if(fr.cells[i]!==2)continue; const b=fr.mr[i]+fr.mc[i]; let conf=Math.abs(b); if(opts.shuffleSeed){rngState=(rngState*1664525+1013904223)>>>0; conf*=1+((rngState/4294967296)-0.5)*0.3;} q.push([conf,i,b>=0?1:0]);}
          q.sort((a,b2)=>b2[0]-a[0]); fr.queue=q.slice(0,opts.qcap);
          if(fr.queue.length===0){stack.pop();continue;}
        }
        let cand=null;
        while(fr.queue.length){const c=fr.queue.shift(); if(fr.cells[c[1]]===2){cand=c;break;}}
        if(!cand){fr.queue=null;continue;}
        fr.candCell=cand[1]; fr.candVal=cand[2]; fr.stage=1;
        const child=tryAssign(fr,fr.candVal);
        if(child){stack.push(child);continue;}
      }
      if(fr.stage===1){
        fr.stage=2;
        const child=tryAssign(fr,1-fr.candVal);
        if(child){stack.push(child);continue;}
      }
      stack.pop();
    }
    if(units()>budgetUnits)break;
  }
  return{solved:false,grid:fallbackFill(p,bestGrid),units:units(),bestGrid,bestAssigned};
}
function fallbackFill(p,cells){
  const{W,H}=p,N=W*H;
  const grid=Int8Array.from(cells);
  const prob=new Float64Array(N);
  const c0=new Float64Array(Math.max(W,H)),c1=new Float64Array(Math.max(W,H));
  for(let y=0;y<H;y++){const A=buildAutoArr(p.rows[y],W); lineCellCounts(A,cells,y*W,1,c0,c1);
    for(let x=0;x<W;x++){const t=c0[x]+c1[x]; prob[y*W+x]+=t>0?c1[x]/t:0.5;}}
  for(let x=0;x<W;x++){const A=buildAutoArr(p.cols[x],H); lineCellCounts(A,cells,x,W,c0,c1);
    for(let y=0;y<H;y++){const t=c0[y]+c1[y]; prob[y*W+x]+=t>0?c1[y]/t:0.5;}}
  for(let i=0;i<N;i++)if(grid[i]===2)grid[i]=prob[i]>=1.0?1:0;
  return grid;
}
function main(){
  const inDir=IN_DIR,outDir=OUT_DIR;
  const ids=readdirSync(inDir).filter(d=>existsSync(join(inDir,d,'puzzle.txt'))).sort();
  const puzzles=ids.map(id=>({id,p:parsePuzzle(readFileSync(join(inDir,id,'puzzle.txt'),'utf8'))}));
  const order=puzzles.slice().sort((a,b)=>(a.p.W*a.p.H)-(b.p.W*b.p.H));
  const TOTAL=1800000000;
  const weight=p=>{const a=p.W*p.H;return a*a;};
  const results=new Map();
  function writeOut(o){
    const r=results.get(o.id); if(!r)return;
    const grid=r.grid; const lines=[];
    for(let y=0;y<o.p.H;y++){let line='';for(let x=0;x<o.p.W;x++)line+=grid[y*o.p.W+x]===1?'#':'.';lines.push(line);}
    mkdirSync(join(outDir,o.id),{recursive:true});
    writeFileSync(join(outDir,o.id,'solution.txt'),lines.join('\n')+'\n');
  }
  for(const o of puzzles){
    const cells=new Int8Array(o.p.W*o.p.H).fill(2);
    results.set(o.id,{solved:false,grid:fallbackFill(o.p,cells),bestGrid:cells,bestAssigned:0});
    writeOut(o);
  }
  let totalUsed=0;
  const attempts=[
    {iters:15,qcap:512,damp:0.5,f:0.20},
    {iters:10,qcap:512,damp:0.6,f:0.30},
    {iters:15,qcap:512,damp:0.5,f:0.55},
    {iters:40,qcap:256,damp:0.5,exactBP:1,f:0.75},
    {iters:10,qcap:512,damp:0.6,f:1.0},
  ];
  for(const att of attempts){
    const unsolved=order.filter(o=>!results.get(o.id).solved);
    if(!unsolved.length)break;
    let pool=(TOTAL-totalUsed)*att.f;
    let wR=unsolved.reduce((s2,o)=>s2+weight(o.p),0);
    for(const o of unsolved){
      const w=weight(o.p);
      const budget=Math.floor(pool*w/wR);
      const r=solveBP(o.p,budget,att);
      pool-=r.units; totalUsed+=r.units; wR-=w;
      const prev=results.get(o.id);
      if(r.solved&&verifyGrid(o.p,r.grid)){results.set(o.id,{solved:true,grid:r.grid,bestGrid:r.bestGrid,bestAssigned:r.bestAssigned});writeOut(o);}
      else if(r.bestAssigned>prev.bestAssigned){results.set(o.id,{solved:false,grid:r.grid,bestGrid:r.bestGrid,bestAssigned:r.bestAssigned});writeOut(o);}
    }
  }
  const unsolved3=order.filter(o=>!results.get(o.id).solved);
  if(unsolved3.length){
    let pool3=(TOTAL-totalUsed)*0.43;
    let wR=unsolved3.reduce((s2,o)=>s2+weight(o.p),0);
    for(const o of unsolved3){
      const w=weight(o.p);
      const budget=Math.floor(pool3*w/wR);
      const r=solveCDCL(o.p,budget,'vsids');
      pool3-=r.units; wR-=w;
      if(r.solved&&verifyGrid(o.p,r.grid)){results.set(o.id,{solved:true,grid:r.grid,bestGrid:r.grid,bestAssigned:o.p.W*o.p.H});writeOut(o);}
    }
  }
  for(const o of puzzles)writeOut(o);
}
main();
