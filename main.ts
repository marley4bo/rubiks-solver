// A two-phase (Kociemba) Rubik's Cube solver, written from scratch for the make.fun rubiks-cube-solver-01
// bounty. It answers every instance of a set in one run: for each /input/<id>/cube.txt (a 54-letter facelet
// string in Kociemba's order U, R, F, D, L, B, the competition's published definition) it writes the solving
// move sequence to /output/<id>/solution.txt, half-turn metric.
//
// How it differs from a plain first-solution two-phase solver: the search does not stop at the first solution.
// For every cube it keeps hunting for shorter ones under a fixed budget of search nodes, over six views of the
// cube (three whole-cube rotation relabellings, each with the cube itself and its inverse, whose solution is
// inverted back), enumerating phase-1 solutions by increasing depth and solving phase 2 optimally for each
// phase-1 prefix under the best total length found so far. All budgets are node counts, never the clock, so
// two executions do exactly the same work and write the same bytes.
//
// The algorithm: phase 1 brings the cube into the subgroup <U, D, R2, F2, L2, B2> (orientations solved, the
// four middle-slice edges in the slice), guided by BFS pruning tables over (twist, slice), (flip, slice) and
// the joint (twist, flip) orientations; phase 2 solves inside the subgroup with pruning tables over (corner
// permutation, slice permutation, parity) and (edge permutation, slice permutation, parity). Phase 2 visits
// its children in increasing heuristic order throughout, and phase 1 does so down to depth 8, keyed there on
// the two slice pruning tables (the full three-table distance still prunes every node on entry), so short
// solutions surface early and tighten the bound for everything after. Coordinates are the standard ones:
// twist (3^7), flip (2^11), and subset-permutation coordinates ranked with the combinatorial number system.
// All tables are built in memory at startup; nothing is read but the inputs.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ------------------------------------------------------------------ the cube in cubie form

const FACE_NAMES = 'URFDLB';

// The six clockwise face turns as cubie permutations/orientation deltas. Corners are numbered
// URF UFL ULB UBR DFR DLF DBL DRB, edges UR UF UL UB DR DF DL DB FR FL BL BR (the competition's numbering).
const TURN = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

class Cubie {
  constructor() {
    this.cp = [0, 1, 2, 3, 4, 5, 6, 7];
    this.co = [0, 0, 0, 0, 0, 0, 0, 0];
    this.ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    this.eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  }
  /** this := this * m, corners only. */
  mulCorners(m) {
    const { cp, co } = this;
    const ncp = new Array(8), nco = new Array(8);
    for (let i = 0; i < 8; i++) {
      const from = m.cp[i];
      ncp[i] = cp[from];
      nco[i] = (co[from] + m.co[i]) % 3;
    }
    this.cp = ncp; this.co = nco;
    return this;
  }
  /** this := this * m, edges only. */
  mulEdges(m) {
    const { ep, eo } = this;
    const nep = new Array(12), neo = new Array(12);
    for (let i = 0; i < 12; i++) {
      const from = m.ep[i];
      nep[i] = ep[from];
      neo[i] = (eo[from] + m.eo[i]) % 2;
    }
    this.ep = nep; this.eo = neo;
    return this;
  }
  /** Applies move number m (face * 3 + power; power 0 quarter, 1 half, 2 counter-quarter). */
  turn(m) {
    const face = TURN[(m / 3) | 0];
    for (let k = 0, n = (m % 3) + 1; k < n; k++) { this.mulCorners(face); this.mulEdges(face); }
    return this;
  }
  isSolved() {
    for (let i = 0; i < 8; i++) if (this.cp[i] !== i || this.co[i] !== 0) return false;
    for (let i = 0; i < 12; i++) if (this.ep[i] !== i || this.eo[i] !== 0) return false;
    return true;
  }
  /** The inverse cube. */
  inverted() {
    const inv = new Cubie();
    for (let i = 0; i < 8; i++) {
      inv.cp[this.cp[i]] = i;
      inv.co[this.cp[i]] = (3 - this.co[i]) % 3;
    }
    for (let i = 0; i < 12; i++) {
      inv.ep[this.ep[i]] = i;
      inv.eo[this.ep[i]] = this.eo[i];
    }
    return inv;
  }
}

// Facelet layout of the competition's cube.txt: face f occupies letters 9f..9f+8, row by row as seen from
// outside that face. The facelets of each corner/edge position, and the colours of each cubie.
const at = (face, n) => 9 * FACE_NAMES.indexOf(face) + n - 1;
const CORNER_FACELETS = [
  [at('U', 9), at('R', 1), at('F', 3)], [at('U', 7), at('F', 1), at('L', 3)],
  [at('U', 1), at('L', 1), at('B', 3)], [at('U', 3), at('B', 1), at('R', 3)],
  [at('D', 3), at('F', 9), at('R', 7)], [at('D', 1), at('L', 9), at('F', 7)],
  [at('D', 7), at('B', 9), at('L', 7)], [at('D', 9), at('R', 9), at('B', 7)],
];
const EDGE_FACELETS = [
  [at('U', 6), at('R', 2)], [at('U', 8), at('F', 2)], [at('U', 4), at('L', 2)], [at('U', 2), at('B', 2)],
  [at('D', 6), at('R', 8)], [at('D', 2), at('F', 8)], [at('D', 4), at('L', 8)], [at('D', 8), at('B', 8)],
  [at('F', 6), at('R', 4)], [at('F', 4), at('L', 6)], [at('B', 6), at('L', 4)], [at('B', 4), at('R', 6)],
];
const CORNER_COLOURS = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOURS = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

/** The cubie cube a facelet string names, or null when it names none. */
function cubeFromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACE_NAMES[i]) return null;
  const cube = new Cubie();
  const seenC = new Set(), seenE = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELETS[i][ori]] !== 'U' && s[CORNER_FACELETS[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const want = s[CORNER_FACELETS[i][ori]] + s[CORNER_FACELETS[i][(ori + 1) % 3]] + s[CORNER_FACELETS[i][(ori + 2) % 3]];
    const j = CORNER_COLOURS.indexOf(want);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    cube.cp[i] = j; cube.co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELETS[i][0]], b = s[EDGE_FACELETS[i][1]];
    let j = EDGE_COLOURS.indexOf(a + b), o = 0;
    if (j < 0) { j = EDGE_COLOURS.indexOf(b + a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    cube.ep[i] = j; cube.eo[i] = o;
  }
  return cube;
}

// ------------------------------------------------------------------ coordinates

const choose = (n, k) => {
  if (k < 0 || n < k) return 0;
  if (k > n - k) k = n - k;
  let r = 1;
  for (let i = 0; i < k; i++) { r *= n - i; r /= i + 1; }
  return r;
};
const FACT = [1, 1, 2, 6, 24, 120, 720];

const twistCoord = {
  size: 2187,
  get(c) { let v = 0; for (let i = 0; i < 7; i++) v = 3 * v + c.co[i]; return v; },
  set(c, v) {
    let sum = 0;
    for (let i = 6; i >= 0; i--) { c.co[i] = v % 3; sum += c.co[i]; v = (v / 3) | 0; }
    c.co[7] = (3 - (sum % 3)) % 3;
  },
};
const flipCoord = {
  size: 2048,
  get(c) { let v = 0; for (let i = 0; i < 11; i++) v = 2 * v + c.eo[i]; return v; },
  set(c, v) {
    let sum = 0;
    for (let i = 10; i >= 0; i--) { c.eo[i] = v % 2; sum += c.eo[i]; v = (v / 2) | 0; }
    c.eo[11] = (2 - (sum % 2)) % 2;
  },
};

/**
 * A subset-permutation coordinate: the cubies lo..hi of one orbit (corners or edges), ranked as
 * (combination of their positions) * (hi-lo+1)! + (Lehmer rank of their order). Positions are scanned in
 * increasing order and the combination uses the combinatorial number system sum C(p_i, i+1).
 * set() writes -1 into the orbit's other positions; move tables only ever read this coordinate back.
 */
function subsetCoord(isCorner, lo, hi) {
  const K = hi - lo + 1, N = isCorner ? 8 : 12, factK = FACT[K];
  const key = isCorner ? 'cp' : 'ep';
  return {
    size: choose(N, K) * factK,
    get(c) {
      const perm = c[key];
      let comb = 0, x = 0, b = 0;
      const seq = new Array(K);
      for (let j = 0; j < N; j++) {
        const v = perm[j];
        if (v >= lo && v <= hi) { comb += choose(j, x + 1); seq[x++] = v; }
      }
      for (let i = 0; i < K; i++) {
        let cnt = 0;
        for (let j = i + 1; j < K; j++) if (seq[j] < seq[i]) cnt++;
        b = b * (K - i) + cnt;
      }
      return comb * factK + b;
    },
    set(c, coord) {
      const perm = c[key];
      let b = coord % factK;
      let comb = (coord / factK) | 0;
      // unrank the combination: positions p_0 < ... < p_{K-1}
      const pos = new Array(K);
      let rest = comb;
      for (let i = K - 1; i >= 0; i--) {
        let p = i; // smallest p with choose(p, i+1) possibly 0
        while (choose(p + 1, i + 1) <= rest) p++;
        pos[i] = p;
        rest -= choose(p, i + 1);
      }
      // unrank the Lehmer code over the sorted cubie list lo..hi
      const avail = [];
      for (let v = lo; v <= hi; v++) avail.push(v);
      const seq = new Array(K);
      for (let i = 0; i < K; i++) {
        const f = FACT[K - 1 - i];
        const d = (b / f) | 0;
        b -= d * f;
        seq[i] = avail.splice(d, 1)[0];
      }
      for (let j = 0; j < N; j++) perm[j] = -1;
      for (let i = 0; i < K; i++) perm[pos[i]] = seq[i];
    },
  };
}

const frToBr = subsetCoord(false, 8, 11);   // the four slice edges: 495 * 24 = 11880
const urfToDlf = subsetCoord(true, 0, 5);   // six corners: 28 * 720 = 20160
const urToUl = subsetCoord(false, 0, 2);    // 220 * 6 = 1320
const ubToDf = subsetCoord(false, 3, 5);    // 1320
const urToDf = subsetCoord(false, 0, 5);    // six U/D edges; see URDF_STATES below

// The URtoDF coordinate's full ranking spans C(12,6)*720 values, but it is only ever used inside phase 2,
// where those six edges are confined to the eight U/D positions: there the combination part stays under
// C(8,6) = 28 and the coordinate under 28 * 720 = 20160. Its tables are built over that range only (phase-2
// moves keep the coordinate in range; other moves' columns are never read).
const URDF_STATES = 20160;

const N_SLICE = 495;          // combinations of the slice edges' positions
const SLICE_SOLVED = 494;     // combination rank of positions {8, 9, 10, 11}
const cornerParity = (c) => {
  let s = 0;
  for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (c.cp[j] > c.cp[i]) s++;
  return s % 2;
};

// ------------------------------------------------------------------ tables

const ALL_MOVES = Array.from({ length: 18 }, (_, m) => m);
const MOVES_PHASE2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16]; // U U2 U' R2 F2 D D2 D' L2 B2
const IN_PHASE2 = new Uint8Array(18);
for (const m of MOVES_PHASE2) IN_PHASE2[m] = 1;
const PARITY_AFTER = [
  [1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1],
  [0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0],
];

// Successor moves in each phase after a move of a given face (6 = none yet): never the same face twice,
// and opposite faces only in the fixed order (U before D, R before L, F before B) to kill duplicates.
function successors(moves) {
  return Array.from({ length: 7 }, (_, last) => {
    const out = [];
    for (const m of moves) {
      const face = (m / 3) | 0;
      if (last === 6 || (face !== last && face !== last - 3)) out.push(m);
    }
    return Int8Array.from(out);
  });
}
const NEXT1 = successors(ALL_MOVES);
const NEXT2 = successors(MOVES_PHASE2);

let mvTwist, mvFlip, mvFrToBr, mvUrfToDlf, mvUrToDf, mvSlice, mvUrToUl, mvUbToDf;
let prTwistSlice, prFlipSlice, prTwistFlip, prUrfSlicePar, prUrDfSlicePar;

function buildMoveTable(coord, isCorner, limit = coord.size) {
  const table = new Int32Array(limit * 18);
  const cube = new Cubie();
  for (let i = 0; i < limit; i++) {
    coord.set(cube, i);
    for (let f = 0; f < 6; f++) {
      for (let k = 0; k < 3; k++) {
        if (isCorner) cube.mulCorners(TURN[f]); else cube.mulEdges(TURN[f]);
        table[i * 18 + f * 3 + k] = coord.get(cube);
      }
      if (isCorner) cube.mulCorners(TURN[f]); else cube.mulEdges(TURN[f]);
    }
  }
  return table;
}

/** Breadth-first distances from the goal index over a combined coordinate; -1 never occurs in the result. */
function buildPruning(size, goal, moves, step) {
  const dist = new Int8Array(size).fill(-1);
  dist[goal] = 0;
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  queue[tail++] = goal;
  while (head < tail) {
    const cur = queue[head++];
    const d = dist[cur] + 1;
    for (const m of moves) {
      const nxt = step(cur, m);
      if (dist[nxt] === -1) { dist[nxt] = d; queue[tail++] = nxt; }
    }
  }
  return dist;
}

function initTables() {
  mvTwist = buildMoveTable(twistCoord, true);
  mvFlip = buildMoveTable(flipCoord, false);
  mvFrToBr = buildMoveTable(frToBr, false);
  mvUrfToDlf = buildMoveTable(urfToDlf, true);
  mvUrToDf = buildMoveTable(urToDf, false, URDF_STATES);
  mvUrToUl = buildMoveTable(urToUl, false);
  mvUbToDf = buildMoveTable(ubToDf, false);
  // The slice (positions of the slice edges) after a move, from the FRtoBR table at permutation part 0:
  // where the slice edges sit after a move depends only on where they sit before it.
  mvSlice = new Int32Array(N_SLICE * 18);
  for (let s = 0; s < N_SLICE; s++) for (let m = 0; m < 18; m++) mvSlice[s * 18 + m] = (mvFrToBr[(s * 24) * 18 + m] / 24) | 0;

  prTwistSlice = buildPruningPair(N_SLICE, SLICE_SOLVED, mvTwist, mvSlice);
  prFlipSlice = buildPruningPair(N_SLICE, SLICE_SOLVED, mvFlip, mvSlice);
  // The joint orientation table: exact distance to solve twist and flip together (positions ignored).
  // At 2187 * 2048 entries it is the strongest of the three phase-1 heuristics on most nodes.
  prTwistFlip = buildPruningPair(flipCoord.size, 0, mvTwist, mvFlip);
  const phase2Step = (coordMove) => (i, m) => {
    const parity = i % 2;
    const slice2 = ((i / 2) | 0) % 24;
    const coord = (i / 48) | 0;
    const fr = mvFrToBr[(SLICE_SOLVED * 24 + slice2) * 18 + m];
    return (coordMove[coord * 18 + m] * 24 + (fr % 24)) * 2 + PARITY_AFTER[parity][m];
  };
  prUrfSlicePar = buildPruning(urfToDlf.size * 48, 0, MOVES_PHASE2, phase2Step(mvUrfToDlf));
  prUrDfSlicePar = buildPruning(URDF_STATES * 48, 0, MOVES_PHASE2, phase2Step(mvUrToDf));
}

/**
 * Breadth-first distances over a product coordinate a * sizeB + b whose two halves move by move
 * tables (the three phase-1 tables). Decoding the halves once per state, instead of once per
 * neighbour, builds the same table faster; the layout matches buildPruning's exactly.
 */
function buildPruningPair(sizeB, goal, mvA, mvB) {
  const size = mvA.length / 18 * sizeB;
  const dist = new Int8Array(size).fill(-1);
  dist[goal] = 0;
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  queue[tail++] = goal;
  while (head < tail) {
    const cur = queue[head++];
    const d = dist[cur] + 1;
    const a = (cur / sizeB) | 0, b = cur % sizeB;
    const aRow = a * 18, bRow = b * 18;
    for (let k = 0; k < 18; k++) {
      const nxt = mvA[aRow + k] * sizeB + mvB[bRow + k];
      if (dist[nxt] === -1) { dist[nxt] = d; queue[tail++] = nxt; }
    }
  }
  return dist;
}

// ------------------------------------------------------------------ the search

const dist1 = (flip, twist, slice) => Math.max(
  prFlipSlice[flip * N_SLICE + slice],
  prTwistSlice[twist * N_SLICE + slice],
  prTwistFlip[twist * flipCoord.size + flip],
);
const dist2 = (urDf, urfDlf, slice2, parity) => Math.max(
  prUrDfSlicePar[(urDf * 24 + slice2) * 2 + parity],
  prUrfSlicePar[(urfDlf * 24 + slice2) * 2 + parity],
);

/** Merges the URtoUL and UBtoDF partial edge permutations into the URtoDF coordinate. */
function mergedUrToDf(urUl, ubDf) {
  const a = new Cubie(), b = new Cubie();
  urToUl.set(a, urUl);
  ubToDf.set(b, ubDf);
  for (let i = 0; i < 12; i++) {
    if (a.ep[i] !== -1) {
      if (b.ep[i] !== -1) return -1;
      b.ep[i] = a.ep[i];
    }
  }
  return urToDf.get(b);
}

// Phase-1 child ordering is applied only above this depth (see phase1).
const ORDER_DEPTH = 8;

// Per-depth scratch for phase 1's child ordering (depth < 64, at most 15 successors a node).
const P1D = new Int32Array(64 * 16), P1M = new Int32Array(64 * 16);
const P1F = new Int32Array(64 * 16), P1T = new Int32Array(64 * 16), P1S = new Int32Array(64 * 16);
// Per-depth scratch for phase 2's child ordering (at most 10 successors a node).
const P2D = new Int32Array(64 * 10), P2M = new Int32Array(64 * 10);
const P2U = new Int32Array(64 * 10), P2C = new Int32Array(64 * 10), P2F = new Int32Array(64 * 10), P2P = new Int32Array(64 * 10);

/**
 * Searches one view of a cube for solutions, writing any improvement into state {best, bestLen}.
 * state.nodes counts the work; the search stops when it passes state.budget. Deterministic.
 */
function searchView(cube, state) {
  const flip0 = flipCoord.get(cube);
  const twist0 = twistCoord.get(cube);
  const fr0 = frToBr.get(cube);
  const slice0 = (fr0 / 24) | 0;
  const urf0 = urfToDlf.get(cube);
  const urUl0 = urToUl.get(cube);
  const ubDf0 = ubToDf.get(cube);
  const parity0 = cornerParity(cube);
  const path = state.path;

  function phase2(depth, togo, urDf, urfDlf, fr, parity, last) {
    if (++state.nodes > state.budget) { state.stop = true; return false; }
    if (togo === 0) return dist2(urDf, urfDlf, fr % 24, parity) === 0;
    if (dist2(urDf, urfDlf, fr % 24, parity) > togo) return false;
    const next = NEXT2[last];
    // Children in increasing phase-2 distance order (scratch row indexed by depth; phase 2 has at most
    // 10 successors). Finding the completion sooner shortens every later search under the bound.
    const base = depth * 10;
    let cnt = 0;
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      const u2 = mvUrToDf[urDf * 18 + m], c2 = mvUrfToDlf[urfDlf * 18 + m], f2 = mvFrToBr[fr * 18 + m], p2 = PARITY_AFTER[parity][m];
      const d = dist2(u2, c2, f2 % 24, p2);
      if (d > togo - 1) continue;
      let j = cnt++;
      while (j > 0 && P2D[base + j - 1] > d) {
        P2D[base + j] = P2D[base + j - 1]; P2M[base + j] = P2M[base + j - 1];
        P2U[base + j] = P2U[base + j - 1]; P2C[base + j] = P2C[base + j - 1]; P2F[base + j] = P2F[base + j - 1]; P2P[base + j] = P2P[base + j - 1];
        j--;
      }
      P2D[base + j] = d; P2M[base + j] = m; P2U[base + j] = u2; P2C[base + j] = c2; P2F[base + j] = f2; P2P[base + j] = p2;
    }
    for (let k = 0; k < cnt; k++) {
      const m = P2M[base + k];
      path[depth] = m;
      if (phase2(depth + 1, togo - 1, P2U[base + k], P2C[base + k], P2F[base + k], P2P[base + k], (m / 3) | 0)) return true;
      if (state.stop) return false;
    }
    return false;
  }

  function startPhase2(d1) {
    let urf = urf0, fr = fr0, parity = parity0, urUl = urUl0, ubDf = ubDf0;
    for (let i = 0; i < d1; i++) {
      const m = path[i];
      urf = mvUrfToDlf[urf * 18 + m];
      fr = mvFrToBr[fr * 18 + m];
      parity = PARITY_AFTER[parity][m];
      urUl = urToUlMove(urUl, m);
      ubDf = ubToDfMove(ubDf, m);
    }
    const urDf = mergedUrToDf(urUl, ubDf);
    const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
    for (let d2 = dist2(urDf, urf, fr % 24, parity); d1 + d2 < state.bestLen; d2++) {
      if (phase2(d1, d2, urDf, urf, fr, parity, last)) {
        state.best = Array.from(path.slice(0, d1 + d2));
        state.bestLen = d1 + d2;
        return;
      }
      if (state.stop) return;
    }
  }

  function phase1(depth, togo, flip, twist, slice, last) {
    if (++state.nodes > state.budget) { state.stop = true; return; }
    if (togo === 0) {
      // A phase-1 prefix ending in a phase-2 move is the same solution one move shorter; skip it.
      if (dist1(flip, twist, slice) === 0 && (depth === 0 || !IN_PHASE2[path[depth - 1]])) startPhase2(depth);
      return;
    }
    if (dist1(flip, twist, slice) > togo) return;
    const next = NEXT1[last];
    if (depth < ORDER_DEPTH) {
      // Near the root, visit children in increasing heuristic order: promising prefixes first, so a short
      // solution (and the tighter bound it sets) is found early. Deeper down the plain order is cheaper.
      const base = depth * 16;
      const fR = flip * 18, tR = twist * 18, sR = slice * 18;
      let cnt = 0;
      for (let k = 0; k < next.length; k++) {
        const m = next[k];
        const f2 = mvFlip[fR + m], t2 = mvTwist[tR + m], s2 = mvSlice[sR + m];
        const d = Math.max(prFlipSlice[f2 * N_SLICE + s2], prTwistSlice[t2 * N_SLICE + s2]);
        if (d > togo - 1) continue;
        let j = cnt++;
        while (j > 0 && P1D[base + j - 1] > d) {
          P1D[base + j] = P1D[base + j - 1]; P1M[base + j] = P1M[base + j - 1];
          j--;
        }
        P1D[base + j] = d; P1M[base + j] = m;
      }
      for (let k = 0; k < cnt; k++) {
        const m = P1M[base + k];
        path[depth] = m;
        phase1(depth + 1, togo - 1, mvFlip[fR + m], mvTwist[tR + m], mvSlice[sR + m], (m / 3) | 0);
        if (state.stop) return;
      }
      return;
    }
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      phase1(depth + 1, togo - 1, mvFlip[flip * 18 + m], mvTwist[twist * 18 + m], mvSlice[slice * 18 + m], (m / 3) | 0);
      if (state.stop) return;
    }
  }

  const lb = dist1(flip0, twist0, slice0);
  for (let d1 = lb; d1 < state.bestLen && !state.stop; d1++) phase1(0, d1, flip0, twist0, slice0, 6);
}

const urToUlMove = (coord, m) => mvUrToUl[coord * 18 + m];
const ubToDfMove = (coord, m) => mvUbToDf[coord * 18 + m];

/** Inverts a move sequence: reverse order, each move replaced by its inverse. */
function invertMoves(moves) {
  const invPower = [2, 1, 0];
  const out = new Array(moves.length);
  for (let i = 0; i < moves.length; i++) {
    const m = moves[moves.length - 1 - i];
    out[i] = ((m / 3) | 0) * 3 + invPower[m % 3];
  }
  return out;
}

// ------------------------------------------------------------------ symmetry views
//
// The two-phase split privileges the U/D axis. Relabelling the whole cube by a whole-cube rotation
// (positions and colours renamed together, a cube-group isomorphism) makes another pair of faces the
// U/D axis, and the search then finds genuinely different solutions. Two rotations are used beside
// the identity: rotA cycles U->F->D->B->U about the R axis, rotB cycles U->L->D->R->U about the F
// axis. PERM moves the sticker at index i to index PERM[i]; SIGMA maps an old face index to its new
// face index (for relabelling colours), and a solution move found in a view maps back through
// SIGMA_INV with its power unchanged (proper rotations preserve clockwise sense).
const VIEWS = [
  { perm: null, sigma: [0, 1, 2, 3, 4, 5] },
  { perm: [18, 19, 20, 21, 22, 23, 24, 25, 26, 15, 12, 9, 16, 13, 10, 17, 14, 11, 27, 28, 29, 30, 31, 32, 33, 34, 35, 53, 52, 51, 50, 49, 48, 47, 46, 45, 38, 41, 44, 37, 40, 43, 36, 39, 42, 8, 7, 6, 5, 4, 3, 2, 1, 0], sigma: [2, 1, 3, 5, 4, 0] },
  { perm: [42, 39, 36, 43, 40, 37, 44, 41, 38, 6, 3, 0, 7, 4, 1, 8, 5, 2, 24, 21, 18, 25, 22, 19, 26, 23, 20, 15, 12, 9, 16, 13, 10, 17, 14, 11, 33, 30, 27, 34, 31, 28, 35, 32, 29, 47, 50, 53, 46, 49, 52, 45, 48, 51], sigma: [4, 0, 2, 1, 3, 5] },
];
for (const v of VIEWS) {
  v.sigmaInv = new Array(6);
  for (let f = 0; f < 6; f++) v.sigmaInv[v.sigma[f]] = f;
}

/** The facelet string of the same cube seen in a view's frame (identity view: unchanged). */
function viewFacelets(s, view) {
  if (view.perm === null) return s;
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[view.perm[i]] = FACE_NAMES[view.sigma[FACE_NAMES.indexOf(s[i])]];
  return out.join('');
}

/** Maps a solution found in a view's frame back to moves of the original cube. */
function viewMovesBack(moves, view) {
  if (view.perm === null) return moves;
  return moves.map((m) => view.sigmaInv[(m / 3) | 0] * 3 + (m % 3));
}

const moveName = (m) => FACE_NAMES[(m / 3) | 0] + ['', '2', "'"][m % 3];

/**
 * Solves one cube given its facelet string: every symmetry view of the cube, and in each view the
 * cube and its inverse, each search under the node budget and starting from the best length found
 * so far (so later searches only hunt for something strictly shorter). Keeps the shortest solution.
 */
function solveCube(facelets, budgetPerView) {
  const original = cubeFromFacelets(facelets);
  if (original === null) return null;
  let best = null, bestLen = 25;
  for (const view of VIEWS) {
    const viewCube = view.perm === null ? original : cubeFromFacelets(viewFacelets(facelets, view));
    if (viewCube === null) continue;
    for (const inverse of [false, true]) {
      const state = { best: null, bestLen, nodes: 0, budget: budgetPerView, stop: false, path: new Int8Array(64) };
      searchView(inverse ? viewCube.inverted() : viewCube, state);
      if (state.best === null) continue;
      const moves = viewMovesBack(inverse ? invertMoves(state.best) : state.best, view);
      if (moves.length < bestLen) { best = moves; bestLen = moves.length; }
    }
  }
  // Safety net, never expected to run: a plain deep search if the bounded search found nothing, and a
  // replay check of whatever is returned (a wrong answer scores the same as none, so be sure).
  const check = new Cubie();
  check.cp = original.cp.slice(); check.co = original.co.slice(); check.ep = original.ep.slice(); check.eo = original.eo.slice();
  if (best !== null) for (const m of best) check.turn(m);
  if (best === null || !check.isSolved()) {
    const deep = { best: null, bestLen: 33, nodes: 0, budget: 60000000, stop: false, path: new Int8Array(64) };
    searchView(original, deep);
    return deep.best;
  }
  return best;
}

// ------------------------------------------------------------------ main

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const NODES_PER_VIEW = 3000000; // per view (three rotation frames, each with the cube and its inverse)

initTables();

for (const id of readdirSync(INPUT_DIR).sort()) {
  const facelets = readFileSync(join(INPUT_DIR, id, 'cube.txt'), 'utf8').trim();
  const moves = solveCube(facelets, NODES_PER_VIEW);
  if (moves === null) throw new Error(`${id}/cube.txt names no cube`);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}
