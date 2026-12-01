/* ==========================================================================
 * Interactive Companion & Live Two-Pathway Ridge Sandbox
 * Automated Kinematic Scoring of Tool-Use Pantomime in Limb Apraxia
 * ========================================================================== */

(function () {
  "use strict";

  const ALPHA_STEPS = [0.5, 1.0, 2.0, 10.0, 25.0, 50.0, 100.0];
  const CLINICAL_CUTOFF = 2.52;

  // High-yield 12-item compact battery combining strong apraxia discrimination,
  // reliable kinematic predictability, and diverse mechanical demands (Discussion)
  const COMPACT_12_ITEM_NAMES = new Set([
    "Lipstick",
    "Syringe",
    "Nail Clipper",
    "Fork",
    "Corkscrew",
    "Iron",
    "Toothbrush",
    "Lighter",
    "Clamp",
    "Scissors",
    "Screwdriver",
    "Hammer",
  ]);

  // Lowest 6 standalone apraxia AUC items
  const LOWEST_6_ITEM_NAMES = new Set([
    "Beer Mug",
    "Paper Clip",
    "Clothing Pin",
    "Key",
    "Remote Control",
    "Soap Dispenser",
  ]);

  const STATE = {
    data: null,
    fullTrueByPid: {},
    split: "full53", // "full53" | "train41" | "test12"
    classifyIncludeControls: false, // false = Stroke only (Paper), true = All (+Controls)
    blendItemWeight: 0.5, // 0 = 100% Participant, 0.5 = 50/50, 1 = 100% Item
    alpha: 10.0,
    cutoff: CLINICAL_CUTOFF, // Decision threshold applied to predicted scores
    activeFeatures: new Set(),
    activeItems: new Set(),
    selectedParticipant: "ST067",
    highlightedAtlasItem: null,
    featureSearch: "",
    itemSearch: "",
    traceItem: "Corkscrew",
    showWrist: true,
    showIndex: false,
    showThumb: false,
    traceTimePct: 100,
    playingTrace: false,
    rotElev: 18,
    rotAzim: -62,
    atlasXMode: "manual_auc", // "manual_auc" | "kinematic_auc"
    atlasSortKey: "manual_auc",
    atlasSortAsc: false,
    atlasSearch: "",
    baselineMetrics: {},
    pathwayCache: new Map(),
    lastResult: null,
  };

  // ========================================================================
  // 1. EXACT LINEAR ALGEBRA & STATISTICAL HELPERS (MATCHING MODEL.PY)
  // ========================================================================

  function clip(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  // Pre-allocated scratch buffers for zero-GC inner Ridge solves (max n <= 128, max p <= 128)
  const _SCRATCH_G = new Float64Array(128 * 128);
  const _SCRATCH_L = new Float64Array(128 * 128);
  const _SCRATCH_Z = new Float64Array(128);
  const _SCRATCH_B = new Float64Array(128);
  const _SCRATCH_XMEAN = new Float64Array(128);
  const _SCRATCH_XC = new Float64Array(128 * 128);
  const _SCRATCH_YC = new Float64Array(128);
  const _SCRATCH_XTR = new Float64Array(128 * 128);
  const _SCRATCH_YTR = new Float64Array(128);
  const _SCRATCH_FOLDS = new Int32Array(16);

  /** Cholesky solve G u = b in-place using pre-allocated scratch when n <= 128. */
  function solveSymPosDef(G, b, n) {
    const L = n <= 128 ? _SCRATCH_L : new Float64Array(n * n);
    const z = n <= 128 ? _SCRATCH_Z : new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const iOff = i * n;
      for (let j = 0; j <= i; j++) {
        let sum = G[iOff + j];
        const jOff = j * n;
        for (let k = 0; k < j; k++) {
          sum -= L[iOff + k] * L[jOff + k];
        }
        if (i === j) {
          L[iOff + i] = Math.sqrt(sum > 1e-12 ? sum : 1e-12);
        } else {
          L[iOff + j] = sum / L[jOff + j];
        }
      }
    }
    for (let i = 0; i < n; i++) {
      const iOff = i * n;
      let sum = b[i];
      for (let k = 0; k < i; k++) sum -= L[iOff + k] * z[k];
      z[i] = sum / L[iOff + i];
    }
    const u = new Float64Array(n);
    for (let i = n - 1; i >= 0; i--) {
      let sum = z[i];
      for (let k = i + 1; k < n; k++) sum -= L[k * n + i] * u[k];
      u[i] = sum / L[i * n + i];
    }
    return u;
  }

  /**
   * Fit Ridge regression matching `sklearn.linear_model.Ridge(alpha=alpha)`:
   * Dispatches primal (p x p) when p < n and dual Woodbury (n x n) when n <= p.
   */
  function fitRidge(X, y, n, p, alpha) {
    let yMean = 0.0;
    for (let i = 0; i < n; i++) yMean += y[i];
    yMean /= n;

    const xMean = p <= 128 ? _SCRATCH_XMEAN : new Float64Array(p);
    for (let j = 0; j < p; j++) xMean[j] = 0.0;
    for (let i = 0; i < n; i++) {
      const off = i * p;
      for (let j = 0; j < p; j++) xMean[j] += X[off + j];
    }
    for (let j = 0; j < p; j++) xMean[j] /= n;

    const Xc = n <= 128 && p <= 128 ? _SCRATCH_XC : new Float64Array(n * p);
    for (let i = 0; i < n; i++) {
      const off = i * p;
      for (let j = 0; j < p; j++) Xc[off + j] = X[off + j] - xMean[j];
    }

    const yc = n <= 128 ? _SCRATCH_YC : new Float64Array(n);
    for (let i = 0; i < n; i++) yc[i] = y[i] - yMean;

    let coef;
    if (p < n) {
      // Primal solve: (Xc^T Xc + alpha I_p) coef = Xc^T yc
      const G = p <= 128 ? _SCRATCH_G : new Float64Array(p * p);
      const rhs = p <= 128 ? _SCRATCH_B : new Float64Array(p);
      for (let j = 0; j < p; j++) {
        rhs[j] = 0.0;
        for (let k = 0; k <= j; k++) G[j * p + k] = 0.0;
      }
      for (let i = 0; i < n; i++) {
        const off = i * p;
        const yci = yc[i];
        for (let j = 0; j < p; j++) {
          const xij = Xc[off + j];
          rhs[j] += xij * yci;
          const jOff = j * p;
          for (let k = 0; k <= j; k++) {
            G[jOff + k] += xij * Xc[off + k];
          }
        }
      }
      for (let j = 0; j < p; j++) {
        G[j * p + j] += alpha;
        for (let k = 0; k < j; k++) G[k * p + j] = G[j * p + k];
      }
      coef = solveSymPosDef(G, rhs, p);
    } else {
      // Dual Woodbury solve: (Xc Xc^T + alpha I_n) u = yc, coef = Xc^T u
      const G = n <= 128 ? _SCRATCH_G : new Float64Array(n * n);
      for (let i = 0; i < n; i++) {
        const offI = i * p;
        for (let j = 0; j <= i; j++) {
          const offJ = j * p;
          let dot = 0.0;
          for (let k = 0; k < p; k++) dot += Xc[offI + k] * Xc[offJ + k];
          if (i === j) dot += alpha;
          G[i * n + j] = dot;
          G[j * n + i] = dot;
        }
      }
      const u = solveSymPosDef(G, yc, n);
      coef = new Float64Array(p);
      for (let i = 0; i < n; i++) {
        const ui = u[i];
        const off = i * p;
        for (let j = 0; j < p; j++) coef[j] += Xc[off + j] * ui;
      }
    }

    let intercept = yMean;
    for (let j = 0; j < p; j++) intercept -= xMean[j] * coef[j];
    return { coef, intercept };
  }

  /** Standardize matrix X (n x p) with population mean/std (matching sklearn StandardScaler). */
  function fitStandardScaler(X, n, p) {
    const mean = new Float64Array(p);
    const scale = new Float64Array(p);
    for (let i = 0; i < n; i++) {
      const off = i * p;
      for (let j = 0; j < p; j++) mean[j] += X[off + j];
    }
    for (let j = 0; j < p; j++) mean[j] /= n;

    for (let i = 0; i < n; i++) {
      const off = i * p;
      for (let j = 0; j < p; j++) {
        const d = X[off + j] - mean[j];
        scale[j] += d * d;
      }
    }
    for (let j = 0; j < p; j++) {
      const s = Math.sqrt(scale[j] / n);
      scale[j] = s > 1e-12 ? s : 1.0;
    }

    const Xs = new Float64Array(n * p);
    for (let i = 0; i < n; i++) {
      const off = i * p;
      for (let j = 0; j < p; j++) Xs[off + j] = (X[off + j] - mean[j]) / scale[j];
    }
    return { mean, scale, Xs };
  }

  const _SCRATCH_K = new Float64Array(128 * 128);
  const _SCRATCH_RDM = new Float64Array(128);
  const _SCRATCH_TRIDX = new Int32Array(128);

  /**
   * Simultaneous item Ridge fit + contiguous K-fold CV MSE on zero-mean `Xs` (`n <= 128`),
   * sharing a single `n x n` Gram matrix `K = Xs Xs^T` across both the full-item dual
   * solve and all `k` inner CV folds (exact Woodbury identity, ~2.3x faster LOPO).
   */
  function fitItemRidgeAndKfoldMse(Xs, y, n, p, alpha, kSplits) {
    if (n > 128) {
      const mdl = fitRidge(Xs, y, n, p, alpha);
      const mse = kfoldRidgeMse(Xs, y, n, p, alpha, kSplits);
      return { mdl, mse };
    }

    for (let i = 0; i < n; i++) {
      const offI = i * p;
      for (let j = 0; j <= i; j++) {
        const offJ = j * p;
        let dot = 0.0;
        for (let c = 0; c < p; c++) dot += Xs[offI + c] * Xs[offJ + c];
        _SCRATCH_K[i * n + j] = dot;
        _SCRATCH_K[j * n + i] = dot;
      }
    }

    // 1. Full-item Ridge fit on zero-mean Xs (intercept = yMean)
    let yTot = 0.0;
    for (let i = 0; i < n; i++) yTot += y[i];
    const yMeanFull = yTot / n;
    for (let i = 0; i < n; i++) {
      _SCRATCH_YC[i] = y[i] - yMeanFull;
      const rOff = i * n;
      for (let j = 0; j <= i; j++) {
        const v = _SCRATCH_K[rOff + j] + (i === j ? alpha : 0.0);
        _SCRATCH_G[rOff + j] = v;
        _SCRATCH_G[j * n + i] = v;
      }
    }
    const uFull = solveSymPosDef(_SCRATCH_G, _SCRATCH_YC, n);
    const coef = new Float64Array(p);
    for (let i = 0; i < n; i++) {
      const ui = uFull[i];
      const off = i * p;
      for (let c = 0; c < p; c++) coef[c] += Xs[off + c] * ui;
    }
    const mdl = { coef, intercept: yMeanFull };

    // 2. Contiguous K-fold CV MSE reusing K (since columns of Xs sum to 0, sum_j K[a,j] === 0)
    const k = Math.min(kSplits, n);
    const base = Math.floor(n / k);
    const rem = n % k;
    for (let f = 0; f < k; f++) _SCRATCH_FOLDS[f] = base + (f < rem ? 1 : 0);

    let mseSum = 0.0;
    let start = 0;
    for (let f = 0; f < k; f++) {
      const end = start + _SCRATCH_FOLDS[f];
      const m = n - (end - start);
      let tLen = 0;
      let yHold = 0.0;
      for (let i = 0; i < n; i++) {
        if (i >= start && i < end) yHold += y[i];
        else _SCRATCH_TRIDX[tLen++] = i;
      }
      const yMean = (yTot - yHold) / m;

      for (let a = 0; a < n; a++) {
        let hSum = 0.0;
        const aOff = a * n;
        for (let h = start; h < end; h++) hSum += _SCRATCH_K[aOff + h];
        _SCRATCH_RDM[a] = -hSum / m;
      }
      let meanNormSq = 0.0;
      for (let ti = 0; ti < m; ti++) meanNormSq += _SCRATCH_RDM[_SCRATCH_TRIDX[ti]];
      meanNormSq /= m;

      for (let ti = 0; ti < m; ti++) {
        const ia = _SCRATCH_TRIDX[ti];
        _SCRATCH_YC[ti] = y[ia] - yMean;
        const ra = _SCRATCH_RDM[ia];
        const iaOff = ia * n;
        const gOff = ti * m;
        for (let tj = 0; tj <= ti; tj++) {
          const ib = _SCRATCH_TRIDX[tj];
          let val = _SCRATCH_K[iaOff + ib] - ra - _SCRATCH_RDM[ib] + meanNormSq;
          if (ti === tj) val += alpha;
          _SCRATCH_G[gOff + tj] = val;
          _SCRATCH_G[tj * m + ti] = val;
        }
      }
      const u = solveSymPosDef(_SCRATCH_G, _SCRATCH_YC, m);
      for (let h = start; h < end; h++) {
        const rh = _SCRATCH_RDM[h];
        const hOff = h * n;
        let pred = yMean;
        for (let ti = 0; ti < m; ti++) {
          const ib = _SCRATCH_TRIDX[ti];
          pred += (_SCRATCH_K[hOff + ib] - rh - _SCRATCH_RDM[ib] + meanNormSq) * u[ti];
        }
        const diff = pred - y[h];
        mseSum += diff * diff;
      }
      start = end;
    }
    return { mdl, mse: mseSum / n };
  }

  /** Contiguous K-fold cross_val_predict MSE matching `sklearn.model_selection.KFold(n_splits=k)`. */
  function kfoldRidgeMse(Xs, y, n, p, alpha, kSplits) {
    const k = Math.min(kSplits, n);
    const foldSizes = k <= 16 ? _SCRATCH_FOLDS : new Int32Array(k);
    const base = Math.floor(n / k);
    const rem = n % k;
    for (let f = 0; f < k; f++) foldSizes[f] = base + (f < rem ? 1 : 0);

    const Xtr = n <= 128 && p <= 128 ? _SCRATCH_XTR : new Float64Array(n * p);
    const ytr = n <= 128 ? _SCRATCH_YTR : new Float64Array(n);

    let mseSum = 0.0;
    let start = 0;
    for (let f = 0; f < k; f++) {
      const end = start + foldSizes[f];
      const nTr = n - (end - start);
      let dst = 0;
      for (let i = 0; i < n; i++) {
        if (i >= start && i < end) continue;
        ytr[dst] = y[i];
        const srcOff = i * p;
        const dstOff = dst * p;
        for (let j = 0; j < p; j++) Xtr[dstOff + j] = Xs[srcOff + j];
        dst++;
      }
      const mdl = fitRidge(Xtr, ytr, nTr, p, alpha);
      for (let i = start; i < end; i++) {
        const off = i * p;
        let pred = mdl.intercept;
        for (let j = 0; j < p; j++) pred += Xs[off + j] * mdl.coef[j];
        const diff = pred - y[i];
        mseSum += diff * diff;
      }
      start = end;
    }
    return mseSum / n;
  }

  /** Golden-section + parabolic bounded 1D minimization on [a, b] matching scipy minimize_scalar. */
  function minimizeScalarBounded(fn, a, b) {
    const phi = 0.3819660112501051;
    let x = a + phi * (b - a);
    let w = x;
    let v = x;
    let fx = fn(x);
    let fw = fx;
    let fv = fx;
    let d = 0.0;
    let e = 0.0;

    for (let iter = 0; iter < 45; iter++) {
      const xm = 0.5 * (a + b);
      const tol1 = 1e-6 * Math.abs(x) + 1e-9;
      const tol2 = 2.0 * tol1;
      if (Math.abs(x - xm) <= tol2 - 0.5 * (b - a)) break;

      let useGolden = true;
      if (Math.abs(e) > tol1) {
        const r = (x - w) * (fx - fv);
        let q = (x - v) * (fx - fw);
        let p = (x - v) * q - (x - w) * r;
        q = 2.0 * (q - r);
        if (q > 0.0) p = -p;
        q = Math.abs(q);
        const etemp = e;
        e = d;
        if (Math.abs(p) < Math.abs(0.5 * q * etemp) && p > q * (a - x) && p < q * (b - x)) {
          d = p / q;
          const u = x + d;
          if (u - a < tol2 || b - u < tol2) d = x < xm ? tol1 : -tol1;
          useGolden = false;
        }
      }
      if (useGolden) {
        e = x >= xm ? a - x : b - x;
        d = phi * e;
      }
      const u = Math.abs(d) >= tol1 ? x + d : x + (d > 0 ? tol1 : -tol1);
      const fu = fn(u);
      if (fu <= fx) {
        if (u >= x) a = x;
        else b = x;
        v = w;
        fv = fw;
        w = x;
        fw = fx;
        x = u;
        fx = fu;
      } else {
        if (u < x) a = u;
        else b = u;
        if (fu <= fw || w === x) {
          v = w;
          fv = fw;
          w = u;
          fw = fu;
        } else if (fu <= fv || v === x || v === w) {
          v = u;
          fv = fu;
        }
      }
    }
    return x;
  }

  /** Compute exact double-precision full-battery manual praxis score per participant. */
  function computeFullTrueByPid(allTrials) {
    const acc = new Map();
    const cnt = new Map();
    for (let r = 0; r < allTrials.total.length; r++) {
      const pid = allTrials.participant[r];
      acc.set(pid, (acc.get(pid) || 0.0) + allTrials.total[r]);
      cnt.set(pid, (cnt.get(pid) || 0) + 1);
    }
    const out = {};
    for (const [pid, s] of acc.entries()) {
      out[pid] = s / cnt.get(pid);
    }
    return out;
  }

  /**
   * Fit a single BlendModel fold on active trials/features and return model parameters.
   * When `fullTrueMap` is provided on a reduced tool subset (`!isFullBattery`),
   * participant-level targets stay anchored to each participant's gold-standard
   * 39-item clinical praxis score (`0-3`, cut-off `2.52`).
   */
  function fitBlendFold(trainIdx, allTrials, featIdx, alpha, fullTrueMap = null, isFullBattery = true) {
    const p = featIdx.length;
    const nTr = trainIdx.length;
    let ySum = 0.0;

    const byItem = new Map();
    const byPart = new Map();

    for (let t = 0; t < nTr; t++) {
      const rowIdx = trainIdx[t];
      const yVal = allTrials.total[rowIdx];
      const itemId = allTrials.item[rowIdx];
      const pid = allTrials.participant[rowIdx];
      ySum += yVal;

      if (!byItem.has(itemId)) byItem.set(itemId, []);
      byItem.get(itemId).push(rowIdx);

      if (!byPart.has(pid)) byPart.set(pid, []);
      byPart.get(pid).push(rowIdx);
    }

    const globalMean = ySum / nTr;
    const itemModels = new Map();
    const itemScalers = new Map();
    const itemMeans = new Map();
    const itemWeights = new Map();

    for (const [itemId, rList] of byItem.entries()) {
      const ni = rList.length;
      let s = 0.0;
      const uniq = new Set();
      for (let i = 0; i < ni; i++) {
        const yv = allTrials.total[rList[i]];
        s += yv;
        uniq.add(yv);
      }
      itemMeans.set(itemId, s / ni);

      if (ni < 10 || uniq.size < 2) {
        itemWeights.set(itemId, 0.1);
        continue;
      }

      const Xi = new Float64Array(ni * p);
      const yi = new Float64Array(ni);
      for (let i = 0; i < ni; i++) {
        const r = rList[i];
        yi[i] = allTrials.total[r];
        const srcRow = allTrials.X[r];
        const off = i * p;
        for (let j = 0; j < p; j++) Xi[off + j] = srcRow[featIdx[j]];
      }

      const sc = fitStandardScaler(Xi, ni, p);
      itemScalers.set(itemId, sc);
      const { mdl, mse } = fitItemRidgeAndKfoldMse(sc.Xs, yi, ni, p, alpha, 5);
      itemModels.set(itemId, mdl);
      itemWeights.set(itemId, 1.0 / (mse + 0.01));
    }

    let wTot = 0.0;
    for (const v of itemWeights.values()) wTot += v;
    if (wTot > 0) {
      for (const [k, v] of itemWeights.entries()) itemWeights.set(k, v / wTot);
    }

    // Predict training trials for bias_factor optimization
    const useGoldTarget = Boolean(fullTrueMap && !isFullBattery);
    const partLoio = [];
    let wPredAcc = 0.0;
    let goldAcc = 0.0;
    for (const [pid, rList] of byPart.entries()) {
      let wSum = 0.0;
      let wpSum = 0.0;
      let tSum = 0.0;
      for (let i = 0; i < rList.length; i++) {
        const r = rList[i];
        const itemId = allTrials.item[r];
        let pred = itemMeans.has(itemId) ? itemMeans.get(itemId) : globalMean;
        if (itemModels.has(itemId)) {
          const mdl = itemModels.get(itemId);
          const sc = itemScalers.get(itemId);
          const srcRow = allTrials.X[r];
          pred = mdl.intercept;
          for (let j = 0; j < p; j++) {
            pred += ((srcRow[featIdx[j]] - sc.mean[j]) / sc.scale[j]) * mdl.coef[j];
          }
        }
        pred = clip(pred, 0.0, 3.0);
        const w = itemWeights.has(itemId) ? itemWeights.get(itemId) : 0.1;
        wpSum += pred * w;
        wSum += w;
        tSum += allTrials.total[r];
      }
      const wPred = wpSum / (wSum || 1.0);
      const tMean = useGoldTarget && fullTrueMap[pid] !== undefined ? fullTrueMap[pid] : tSum / rList.length;
      wPredAcc += wPred;
      goldAcc += tMean;
      partLoio.push({
        pid,
        weightedPred: wPred,
        trueMean: tMean,
      });
    }

    const loioCenterIn = useGoldTarget ? wPredAcc / Math.max(1, partLoio.length) : globalMean;
    const loioCenterOut = useGoldTarget ? goldAcc / Math.max(1, partLoio.length) : globalMean;

    const biasFactor = minimizeScalarBounded((bias) => {
      let errSq = 0.0;
      for (let i = 0; i < partLoio.length; i++) {
        const d = partLoio[i];
        const pr = clip(loioCenterOut + (d.weightedPred - loioCenterIn) * (1.0 + bias), 0.0, 3.0);
        const df = pr - d.trueMean;
        errSq += df * df;
      }
      return errSq / partLoio.length;
    }, -1.0, 3.0);

    // Participant-level Ridge on [mean, std] (2*p inputs)
    const pids = Array.from(byPart.keys()).sort();
    const nParts = pids.length;
    const p2 = 2 * p;
    const Xparts = new Float64Array(nParts * p2);
    const yparts = new Float64Array(nParts);

    for (let idxP = 0; idxP < nParts; idxP++) {
      const pid = pids[idxP];
      const rList = byPart.get(pid);
      const m = rList.length;
      const off = idxP * p2;

      let yAcc = 0.0;
      for (let i = 0; i < m; i++) {
        const r = rList[i];
        yAcc += allTrials.total[r];
        const srcRow = allTrials.X[r];
        for (let j = 0; j < p; j++) Xparts[off + j] += srcRow[featIdx[j]];
      }
      yparts[idxP] = useGoldTarget && fullTrueMap[pid] !== undefined ? fullTrueMap[pid] : yAcc / m;
      for (let j = 0; j < p; j++) Xparts[off + j] /= m;

      for (let i = 0; i < m; i++) {
        const srcRow = allTrials.X[rList[i]];
        for (let j = 0; j < p; j++) {
          const diff = srcRow[featIdx[j]] - Xparts[off + j];
          Xparts[off + p + j] += diff * diff;
        }
      }
      for (let j = 0; j < p; j++) {
        Xparts[off + p + j] = Math.sqrt(Xparts[off + p + j] / m);
      }
    }

    const directScaler = fitStandardScaler(Xparts, nParts, p2);
    const directModel = fitRidge(directScaler.Xs, yparts, nParts, p2, alpha);

    // Store training-fold loio & direct predictions so calibration can be evaluated instantly for ANY blend weight
    const trainLoioByPid = new Map();
    for (let i = 0; i < partLoio.length; i++) {
      const d = partLoio[i];
      trainLoioByPid.set(
        d.pid,
        clip(loioCenterOut + (d.weightedPred - loioCenterIn) * (1.0 + biasFactor), 0.0, 3.0)
      );
    }

    const trainDirectArr = new Float64Array(nParts);
    const trainLoioArr = new Float64Array(nParts);
    for (let idxP = 0; idxP < nParts; idxP++) {
      const off = idxP * p2;
      let pr = directModel.intercept;
      for (let j = 0; j < p2; j++) pr += directScaler.Xs[off + j] * directModel.coef[j];
      trainDirectArr[idxP] = clip(pr, 0.0, 3.0);
      trainLoioArr[idxP] = trainLoioByPid.get(pids[idxP]);
    }

    return {
      p,
      featIdx,
      globalMean,
      loioCenterIn,
      loioCenterOut,
      biasFactor,
      itemModels,
      itemScalers,
      itemMeans,
      itemWeights,
      directScaler,
      directModel,
      trainDirectArr,
      trainLoioArr,
      trainTrueArr: yparts,
    };
  }

  /** Predict held-out trials for one or more test participants using a fitted fold model. */
  function predictFoldParticipants(mdl, testIdx, allTrials) {
    const p = mdl.p;
    const p2 = 2 * p;
    const featIdx = mdl.featIdx;
    const byPart = new Map();
    for (let t = 0; t < testIdx.length; t++) {
      const r = testIdx[t];
      const pid = allTrials.participant[r];
      if (!byPart.has(pid)) byPart.set(pid, []);
      byPart.get(pid).push(r);
    }

    const cIn = mdl.loioCenterIn !== undefined ? mdl.loioCenterIn : mdl.globalMean;
    const cOut = mdl.loioCenterOut !== undefined ? mdl.loioCenterOut : mdl.globalMean;

    const out = {};
    for (const [pid, rList] of byPart.entries()) {
      const m = rList.length;
      let wSum = 0.0;
      let wpSum = 0.0;
      const itemDetail = [];

      const agg = new Float64Array(p2);
      for (let i = 0; i < m; i++) {
        const r = rList[i];
        const itemId = allTrials.item[r];
        const srcRow = allTrials.X[r];
        for (let j = 0; j < p; j++) agg[j] += srcRow[featIdx[j]];

        let pred = mdl.itemMeans.has(itemId) ? mdl.itemMeans.get(itemId) : mdl.globalMean;
        if (mdl.itemModels.has(itemId)) {
          const im = mdl.itemModels.get(itemId);
          const sc = mdl.itemScalers.get(itemId);
          pred = im.intercept;
          for (let j = 0; j < p; j++) {
            pred += ((srcRow[featIdx[j]] - sc.mean[j]) / sc.scale[j]) * im.coef[j];
          }
        }
        pred = clip(pred, 0.0, 3.0);
        const w = mdl.itemWeights.has(itemId) ? mdl.itemWeights.get(itemId) : 0.1;
        wpSum += pred * w;
        wSum += w;
        itemDetail.push({
          item: itemId,
          pred,
          trueScore: allTrials.total[r],
          weight: w,
        });
      }

      for (let j = 0; j < p; j++) agg[j] /= m;
      for (let i = 0; i < m; i++) {
        const srcRow = allTrials.X[rList[i]];
        for (let j = 0; j < p; j++) {
          const diff = srcRow[featIdx[j]] - agg[j];
          agg[p + j] += diff * diff;
        }
      }
      for (let j = 0; j < p; j++) agg[p + j] = Math.sqrt(agg[p + j] / m);

      const rawItem = wpSum / (wSum || 1.0);
      const loioPred = clip(cOut + (rawItem - cIn) * (1.0 + mdl.biasFactor), 0.0, 3.0);

      let dirRaw = mdl.directModel.intercept;
      const featContrib = new Float64Array(46);
      for (let j = 0; j < p; j++) {
        const zMean = (agg[j] - mdl.directScaler.mean[j]) / mdl.directScaler.scale[j];
        const zSd = (agg[p + j] - mdl.directScaler.mean[p + j]) / mdl.directScaler.scale[p + j];
        const cMean = zMean * mdl.directModel.coef[j];
        const cSd = zSd * mdl.directModel.coef[p + j];
        dirRaw += cMean + cSd;
        featContrib[featIdx[j]] = cMean + cSd;
      }
      const directPred = clip(dirRaw, 0.0, 3.0);

      out[pid] = {
        direct: directPred,
        loio: loioPred,
        featContrib,
        itemDetail,
        trainDirectArr: mdl.trainDirectArr,
        trainLoioArr: mdl.trainLoioArr,
        trainTrueArr: mdl.trainTrueArr,
      };
    }
    return out;
  }

  /**
   * Combine pathways for any blend weight `bw` (0..1).
   * Variance attenuation from averaging two imperfectly correlated pathways is
   * proportional to `bw * (1 - bw)`. Weighting eqn. 6 variance-matching calibration
   * by `4 * bw * (1 - bw)` ensures:
   *   - `bw = 0.0` (Participant only): exact match to `partPred` (`fo.direct`)
   *   - `bw = 0.5` (50/50 blend):      exact match to manuscript eqn. 6
   *   - `bw = 1.0` (Item only):        exact match to `itemPred` (`fo.loio`)
   *   - `0 < bw < 1`:                  smooth interpolation with zero endpoint jump.
   */
  function combineWithCalibration(foldOutputs, trueByPid, bw) {
    const partPred = {};
    const itemPred = {};
    const blendPred = {};
    const calWeight = 4.0 * bw * (1.0 - bw);

    for (const pid of Object.keys(foldOutputs)) {
      const fo = foldOutputs[pid];
      partPred[pid] = fo.direct;
      itemPred[pid] = fo.loio;

      if (calWeight <= 1e-12) {
        blendPred[pid] = bw <= 0.5 ? fo.direct : fo.loio;
        continue;
      }

      const n = fo.trainTrueArr.length;
      let mTrue = 0.0;
      let mBlend = 0.0;
      const trBlended = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const b = bw * fo.trainLoioArr[i] + (1.0 - bw) * fo.trainDirectArr[i];
        trBlended[i] = b;
        mBlend += b;
        mTrue += fo.trainTrueArr[i];
      }
      mBlend /= n;
      mTrue /= n;

      let vBlend = 0.0;
      let vTrue = 0.0;
      for (let i = 0; i < n; i++) {
        const db = trBlended[i] - mBlend;
        const dt = fo.trainTrueArr[i] - mTrue;
        vBlend += db * db;
        vTrue += dt * dt;
      }
      const sBlend = Math.sqrt(vBlend / n);
      const sTrue = Math.sqrt(vTrue / n);
      let slope = 1.0;
      let intercept = 0.0;
      if (sBlend > 1e-8) {
        slope = sTrue / sBlend;
        intercept = mTrue - slope * mBlend;
      }
      const raw = bw * fo.loio + (1.0 - bw) * fo.direct;
      const cal = slope * raw + intercept;
      blendPred[pid] = clip((1.0 - calWeight) * raw + calWeight * cal, 0.0, 3.0);
    }
    return { partPred, itemPred, blendPred, trueByPid };
  }

  /** Run or retrieve cached pathways for current (split, alpha, activeFeatures, activeItems). */
  function evaluateActivePipeline() {
    const t0 = performance.now();
    const featIdx = Array.from(STATE.activeFeatures).sort((a, b) => a - b);
    const itemSet = STATE.activeItems;
    const isFullBattery = itemSet.size === STATE.data.items.length;
    const key = `${STATE.split}|${STATE.alpha}|${featIdx.join(",")}|${Array.from(itemSet).sort((a, b) => a - b).join(",")}`;

    let cached = STATE.pathwayCache.get(key);
    if (!cached) {
      const allTrials = STATE.data.trials;
      const testSet = new Set(STATE.data.test_participants);
      const nRows = allTrials.total.length;
      const fullTrueByPid = STATE.fullTrueByPid;

      const filteredIdx = [];
      const activePidsInBattery = new Set();
      for (let r = 0; r < nRows; r++) {
        if (!itemSet.has(allTrials.item[r])) continue;
        const pid = allTrials.participant[r];
        if (STATE.split === "train41" && testSet.has(pid)) continue;
        filteredIdx.push(r);
        if (STATE.split !== "test12" || testSet.has(pid)) {
          activePidsInBattery.add(pid);
        }
      }

      const foldOutputs = {};
      const accumAbsCoef = new Float64Array(92);
      const accumSignedCoef = new Float64Array(92);
      let nModels = 0;

      if (STATE.split === "test12") {
        const trIdx = [];
        const teIdx = [];
        for (let i = 0; i < filteredIdx.length; i++) {
          const r = filteredIdx[i];
          if (testSet.has(allTrials.participant[r])) teIdx.push(r);
          else trIdx.push(r);
        }
        const mdl = fitBlendFold(trIdx, allTrials, featIdx, STATE.alpha, fullTrueByPid, isFullBattery);
        Object.assign(foldOutputs, predictFoldParticipants(mdl, teIdx, allTrials));
        for (let j = 0; j < featIdx.length; j++) {
          const f = featIdx[j];
          accumAbsCoef[f] += Math.abs(mdl.directModel.coef[j]);
          accumAbsCoef[46 + f] += Math.abs(mdl.directModel.coef[featIdx.length + j]);
          accumSignedCoef[f] += mdl.directModel.coef[j];
          accumSignedCoef[46 + f] += mdl.directModel.coef[featIdx.length + j];
        }
        nModels = 1;
      } else {
        const evalPids = Array.from(activePidsInBattery).sort();
        for (let fIdx = 0; fIdx < evalPids.length; fIdx++) {
          const holdPid = evalPids[fIdx];
          const trIdx = [];
          const hoIdx = [];
          for (let i = 0; i < filteredIdx.length; i++) {
            const r = filteredIdx[i];
            if (allTrials.participant[r] === holdPid) hoIdx.push(r);
            else trIdx.push(r);
          }
          if (hoIdx.length === 0 || trIdx.length < 15) continue;
          const mdl = fitBlendFold(trIdx, allTrials, featIdx, STATE.alpha, fullTrueByPid, isFullBattery);
          Object.assign(foldOutputs, predictFoldParticipants(mdl, hoIdx, allTrials));
          for (let j = 0; j < featIdx.length; j++) {
            const f = featIdx[j];
            accumAbsCoef[f] += Math.abs(mdl.directModel.coef[j]);
            accumAbsCoef[46 + f] += Math.abs(mdl.directModel.coef[featIdx.length + j]);
            accumSignedCoef[f] += mdl.directModel.coef[j];
            accumSignedCoef[46 + f] += mdl.directModel.coef[featIdx.length + j];
          }
          nModels++;
        }
      }

      // Ground-truth praxis score is always each participant's canonical 39-item manual score
      const trueByPid = {};
      for (const pid of Object.keys(foldOutputs)) {
        trueByPid[pid] = fullTrueByPid[pid];
      }

      const relWeightPct = new Float64Array(46);
      const signedMeanCoef = new Float64Array(46);
      let totMag = 0.0;
      for (let f = 0; f < 46; f++) {
        const mag = (accumAbsCoef[f] + accumAbsCoef[46 + f]) / Math.max(1, nModels);
        relWeightPct[f] = mag;
        signedMeanCoef[f] = accumSignedCoef[f] / Math.max(1, nModels);
        totMag += mag;
      }
      if (totMag > 0) {
        for (let f = 0; f < 46; f++) relWeightPct[f] = (100.0 * relWeightPct[f]) / totMag;
      }

      cached = { foldOutputs, trueByPid, fullTrueByPid, relWeightPct, signedMeanCoef };
      STATE.pathwayCache.set(key, cached);
    }

    const combined = combineWithCalibration(cached.foldOutputs, cached.trueByPid, STATE.blendItemWeight);
    const elapsedMs = performance.now() - t0;

    return {
      ...combined,
      foldOutputs: cached.foldOutputs,
      relWeightPct: cached.relWeightPct,
      signedMeanCoef: cached.signedMeanCoef,
      elapsedMs,
    };
  }

  // ========================================================================
  // 2. METRICS: PEARSON r, SPEARMAN rho, MAE, RMSE, ROC AUC & CURVE
  // ========================================================================

  function pearsonR(x, y) {
    const n = x.length;
    if (n < 2) return 0;
    let mx = 0, my = 0;
    for (let i = 0; i < n; i++) { mx += x[i]; my += y[i]; }
    mx /= n; my /= n;
    let num = 0, dx2 = 0, dy2 = 0;
    for (let i = 0; i < n; i++) {
      const dx = x[i] - mx;
      const dy = y[i] - my;
      num += dx * dy;
      dx2 += dx * dx;
      dy2 += dy * dy;
    }
    return dx2 > 1e-12 && dy2 > 1e-12 ? num / Math.sqrt(dx2 * dy2) : 0;
  }

  function rankArray(arr) {
    const indexed = arr.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
    const ranks = new Float64Array(arr.length);
    let i = 0;
    while (i < indexed.length) {
      let j = i;
      while (j + 1 < indexed.length && indexed[j + 1].v === indexed[i].v) j++;
      const avgRank = 0.5 * (i + j) + 1;
      for (let k = i; k <= j; k++) ranks[indexed[k].i] = avgRank;
      i = j + 1;
    }
    return ranks;
  }

  function computeRocAndAuc(labels, scores) {
    // labels: 1 = apraxic, 0 = non-apraxic; higher `scores` = more likely apraxic (-pred)
    const n = labels.length;
    let nPos = 0, nNeg = 0;
    for (let i = 0; i < n; i++) {
      if (labels[i] === 1) nPos++;
      else nNeg++;
    }
    if (nPos === 0 || nNeg === 0) return { auc: 0.5, curve: [[0, 0], [1, 1]] };

    const pairs = scores.map((s, i) => ({ s, y: labels[i] })).sort((a, b) => b.s - a.s);
    const curve = [[0, 0]];
    let tp = 0, fp = 0, prevTp = 0, prevFp = 0, auc = 0;
    let idx = 0;
    while (idx < n) {
      let end = idx;
      while (end + 1 < n && pairs[end + 1].s === pairs[idx].s) end++;
      for (let k = idx; k <= end; k++) {
        if (pairs[k].y === 1) tp++;
        else fp++;
      }
      auc += ((fp - prevFp) / nNeg) * (((tp + prevTp) * 0.5) / nPos);
      curve.push([fp / nNeg, tp / nPos]);
      prevTp = tp;
      prevFp = fp;
      idx = end + 1;
    }
    return { auc, curve };
  }

  /**
   * Compute continuous agreement (across all `pids`) and binary apraxia classification
   * metrics at `decisionCutoff`, keeping ground-truth clinical apraxia fixed at
   * `!isCtrl && trueMap[p] < CLINICAL_CUTOFF` (`2.52`).
   *
   * When `includeControls === false` (Paper default), binary classification (`AUC`,
   * `Sensitivity`, `Specificity`, `Confusion Matrix`) is evaluated over stroke patients
   * (`ST*`) only. When `includeControls === true`, healthy controls (`CL*`, all true
   * non-apraxic) are included alongside stroke patients without apraxia.
   */
  function computeMetrics(predMap, trueMap, decisionCutoff = CLINICAL_CUTOFF, includeControls = false) {
    const pids = Object.keys(predMap).sort();
    const n = pids.length;
    const pArr = pids.map((k) => predMap[k]);
    const tArr = pids.map((k) => trueMap[k]);

    let absErr = 0, sqErr = 0;
    for (let i = 0; i < n; i++) {
      const e = pArr[i] - tArr[i];
      absErr += Math.abs(e);
      sqErr += e * e;
    }
    const r = pearsonR(pArr, tArr);
    const rho = pearsonR(rankArray(pArr), rankArray(tArr));
    const mae = absErr / Math.max(1, n);
    const rmse = Math.sqrt(sqErr / Math.max(1, n));

    let nControls = 0;
    let ctrlFp = 0;
    for (let i = 0; i < n; i++) {
      const p = pids[i];
      if (p.startsWith("CL")) {
        nControls++;
        if (predMap[p] < decisionCutoff) ctrlFp++;
      }
    }

    const evalPids = includeControls ? pids : pids.filter((k) => k.startsWith("ST"));
    const labels = evalPids.map((k) => (!k.startsWith("CL") && trueMap[k] < CLINICAL_CUTOFF ? 1 : 0));
    const negPreds = evalPids.map((k) => -predMap[k]);
    const { auc, curve } = computeRocAndAuc(labels, negPreds);

    let tp = 0, fn = 0, tn = 0, fp = 0;
    for (let i = 0; i < evalPids.length; i++) {
      const p = evalPids[i];
      const tAp = !p.startsWith("CL") && trueMap[p] < CLINICAL_CUTOFF;
      const pAp = predMap[p] < decisionCutoff;
      if (tAp && pAp) tp++;
      else if (tAp && !pAp) fn++;
      else if (!tAp && !pAp) tn++;
      else fp++;
    }
    const sens = tp + fn > 0 ? tp / (tp + fn) : 0;
    const spec = tn + fp > 0 ? tn / (tn + fp) : 0;

    return {
      n,
      nClassEval: evalPids.length,
      nControls,
      ctrlFp,
      includeControls,
      r,
      rho,
      mae,
      rmse,
      auc,
      curve,
      tp,
      fn,
      tn,
      fp,
      sens,
      spec,
    };
  }

  // ========================================================================
  // 3. TOOLTIP & SVG RENDERING UTILITIES
  // ========================================================================

  const tooltipEl = typeof document !== "undefined" ? document.getElementById("tooltip") : null;
  function showTooltip(evt, html) {
    if (!tooltipEl) return;
    tooltipEl.innerHTML = html;
    tooltipEl.style.opacity = "1";
    const x = Math.min(window.innerWidth - 315, evt.clientX + 14);
    const y = Math.min(window.innerHeight - 110, evt.clientY + 14);
    tooltipEl.style.left = `${Math.max(8, x)}px`;
    tooltipEl.style.top = `${Math.max(8, y)}px`;
  }
  function hideTooltip() {
    if (tooltipEl) tooltipEl.style.opacity = "0";
  }

  function formatDeltaBadge(el, val, baseVal, higherIsBetter, digits = 3) {
    const diff = val - baseVal;
    if (Math.abs(diff) < 0.0005) {
      el.className = "kpi-delta neutral";
      el.textContent = "baseline";
      return;
    }
    const good = higherIsBetter ? diff > 0 : diff < 0;
    el.className = `kpi-delta ${good ? "good" : "warn"}`;
    const sign = diff > 0 ? "+" : "";
    el.textContent = `${sign}${diff.toFixed(digits)}`;
  }

  // ========================================================================
  // 4. SANDBOX CHARTS: SCATTER, PATHWAY BARS, CONFUSION MATRIX, ROC
  // ========================================================================

  function renderScatter(res) {
    const container = document.getElementById("scatter-container");
    const pids = Object.keys(res.blendPred).sort();
    const cutoff = STATE.cutoff;
    const W = 470, H = 430;
    const pad = { l: 54, r: 20, t: 18, b: 48 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const vals = [CLINICAL_CUTOFF, cutoff];
    for (const p of pids) {
      vals.push(res.blendPred[p], res.trueByPid[p]);
    }
    const mn = Math.min(1.65, Math.floor((Math.min(...vals) - 0.06) * 20) / 20);
    const mx = Math.max(3.16, Math.ceil((Math.max(...vals) + 0.06) * 20) / 20);
    const sx = (v) => pad.l + ((v - mn) / (mx - mn)) * pw;
    const sy = (v) => pad.t + (1 - (v - mn) / (mx - mn)) * ph;

    // Vertical reference = fixed clinical apraxia diagnosis (2.52); Horizontal = model decision cut-off
    const cx = sx(clip(CLINICAL_CUTOFF, mn, mx));
    const cy = sy(clip(cutoff, mn, mx));

    const ticks = [];
    for (let v = Math.ceil(mn * 5) / 5; v <= mx - 0.05; v += 0.2) {
      ticks.push(Number(v.toFixed(2)));
    }

    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="True versus predicted praxis score scatter plot">`;
    // Quadrant fills (True Positive bottom-left, True Negative top-right)
    svg += `<rect x="${pad.l}" y="${cy}" width="${Math.max(0, cx - pad.l)}" height="${Math.max(0, pad.t + ph - cy)}" fill="#d32f2f" fill-opacity="0.085"/>`;
    svg += `<rect x="${cx}" y="${pad.t}" width="${Math.max(0, pad.l + pw - cx)}" height="${Math.max(0, cy - pad.t)}" fill="#1976d2" fill-opacity="0.085"/>`;

    // Grid & identity & cutoff lines
    for (const tv of ticks) {
      const tx = sx(tv), ty = sy(tv);
      svg += `<line x1="${tx}" y1="${pad.t}" x2="${tx}" y2="${pad.t + ph}" stroke="#ece9e1" stroke-width="1"/>`;
      svg += `<line x1="${pad.l}" y1="${ty}" x2="${pad.l + pw}" y2="${ty}" stroke="#ece9e1" stroke-width="1"/>`;
      svg += `<text x="${tx}" y="${pad.t + ph + 17}" text-anchor="middle" font-size="11" fill="#494e59">${tv.toFixed(1)}</text>`;
      svg += `<text x="${pad.l - 8}" y="${ty + 4}" text-anchor="end" font-size="11" fill="#494e59">${tv.toFixed(1)}</text>`;
    }

    svg += `<line x1="${sx(mn)}" y1="${sy(mn)}" x2="${sx(mx)}" y2="${sy(mx)}" stroke="#8c8f99" stroke-width="1.4" stroke-dasharray="5,4"/>`;
    svg += `<line x1="${cx}" y1="${pad.t}" x2="${cx}" y2="${pad.t + ph}" stroke="#595e6b" stroke-width="1.2" stroke-dasharray="4,3"/>`;
    svg += `<line x1="${pad.l}" y1="${cy}" x2="${pad.l + pw}" y2="${cy}" stroke="${Math.abs(cutoff - CLINICAL_CUTOFF) >= 0.005 ? "#0a1f4d" : "#595e6b"}" stroke-width="1.3" stroke-dasharray="4,3"/>`;
    if (Math.abs(cutoff - CLINICAL_CUTOFF) >= 0.005) {
      svg += `<text x="${pad.l + pw - 5}" y="${Math.max(pad.t + 12, cy - 4)}" text-anchor="end" font-size="9.5" font-family="var(--font-mono)" font-weight="600" fill="#0a1f4d" stroke="#ffffff" stroke-width="2.5" paint-order="stroke">cutoff ${cutoff.toFixed(2)}</text>`;
    }

    svg += `<text x="${pad.l + 8}" y="${pad.t + ph - 9}" font-size="11.5" font-style="italic" font-weight="700" fill="#7f0000" stroke="#ffffff" stroke-width="2.5" paint-order="stroke">With Apraxia</text>`;
    svg += `<text x="${pad.l + pw - 8}" y="${pad.t + 15}" text-anchor="end" font-size="11.5" font-style="italic" font-weight="700" fill="#0a2e5c" stroke="#ffffff" stroke-width="2.5" paint-order="stroke">Without Apraxia</text>`;

    // Border & Axis labels
    svg += `<rect x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}" fill="none" stroke="#333740" stroke-width="1.2"/>`;
    svg += `<text x="${pad.l + pw / 2}" y="${H - 8}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#181a1f">Manually Coded Praxis Score (0–3)</text>`;
    svg += `<text x="15" y="${pad.t + ph / 2}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#181a1f" transform="rotate(-90 15 ${pad.t + ph / 2})">Predicted Praxis Score (0–3)</text>`;

    const screenPts = pids.map((p) => ({ id: p, x: sx(res.trueByPid[p]), y: sy(res.blendPred[p]) }));

    // Points: mark ANY participant (including controls) whose predicted side of `cutoff` disagrees with true status
    for (const pid of pids) {
      const tr = res.trueByPid[pid];
      const pr = res.blendPred[pid];
      const px = sx(tr);
      const py = sy(pr);
      const isCtrl = pid.startsWith("CL");
      const trueAp = !isCtrl && tr < CLINICAL_CUTOFF;
      const predAp = pr < cutoff;
      const color = isCtrl ? "#0a1f4d" : trueAp ? "#d32f2f" : "#1976d2";
      const mis = trueAp !== predAp;
      const isSel = pid === STATE.selectedParticipant;

      if (isSel) {
        svg += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="10.5" fill="none" stroke="#181a1f" stroke-width="2" stroke-dasharray="2,2"/>`;
      }
      if (mis) {
        const d = 5.4;
        svg += `<g class="pt-node" data-pid="${pid}" style="cursor:pointer;">
          <line x1="${(px - d).toFixed(1)}" y1="${(py - d).toFixed(1)}" x2="${(px + d).toFixed(1)}" y2="${(py + d).toFixed(1)}" stroke="#181a1f" stroke-width="4.2" stroke-linecap="round"/>
          <line x1="${(px - d).toFixed(1)}" y1="${(py + d).toFixed(1)}" x2="${(px + d).toFixed(1)}" y2="${(py - d).toFixed(1)}" stroke="#181a1f" stroke-width="4.2" stroke-linecap="round"/>
          <line x1="${(px - d).toFixed(1)}" y1="${(py - d).toFixed(1)}" x2="${(px + d).toFixed(1)}" y2="${(py + d).toFixed(1)}" stroke="${color}" stroke-width="2.6" stroke-linecap="round"/>
          <line x1="${(px - d).toFixed(1)}" y1="${(py + d).toFixed(1)}" x2="${(px + d).toFixed(1)}" y2="${(py - d).toFixed(1)}" stroke="${color}" stroke-width="2.6" stroke-linecap="round"/>
        </g>`;
      } else {
        svg += `<circle class="pt-node" data-pid="${pid}" cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="5.8" fill="${color}" fill-opacity="0.9" stroke="#181a1f" stroke-width="1.1" style="cursor:pointer;"/>`;
      }

      const showTestLabel = STATE.split === "test12" && trueAp;
      if (isSel || showTestLabel) {
        const rightBlocked = screenPts.some((o) => o.id !== pid && o.x - px > 2 && o.x - px < 44 && Math.abs(o.y - py) < 11);
        const leftBlocked = screenPts.some((o) => o.id !== pid && px - o.x > 2 && px - o.x < 44 && Math.abs(o.y - py) < 11);
        let lx = px + 12;
        let ly = py + 3.5;
        let anchor = "start";
        if (rightBlocked && leftBlocked && py < pad.t + ph - 22) {
          lx = px;
          ly = py + 19;
          anchor = "middle";
        } else if (px > pad.l + pw * 0.72 || (rightBlocked && !leftBlocked && px > pad.l + 48)) {
          lx = px - 12;
          anchor = "end";
        }
        svg += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchor}" font-size="10.5" font-family="var(--font-mono)" font-weight="700" fill="${isSel ? "#17191e" : color}" stroke="#ffffff" stroke-width="3" paint-order="stroke" style="pointer-events:none;">${pid}</text>`;
      }
    }
    svg += `</svg>`;
    container.innerHTML = svg;

    container.querySelectorAll(".pt-node").forEach((node) => {
      const pid = node.getAttribute("data-pid");
      node.addEventListener("mousemove", (evt) => {
        const tr = res.trueByPid[pid];
        const pr = res.blendPred[pid];
        const pt = res.partPred[pid];
        const it = res.itemPred[pid];
        const isCtrl = pid.startsWith("CL");
        const trueAp = !isCtrl && tr < CLINICAL_CUTOFF;
        const predAp = pr < cutoff;
        const grp = isCtrl
          ? "Healthy control"
          : trueAp
          ? "Stroke: with apraxia"
          : "Stroke: without apraxia";
        let statusLine = "";
        if (trueAp === predAp) {
          statusLine = `<span style="color:#86efac;">Correctly classified (${predAp ? "with" : "without"} apraxia at ${cutoff.toFixed(2)})</span>`;
        } else if (isCtrl && predAp) {
          statusLine = STATE.classifyIncludeControls
            ? `<span style="color:#fca5a5;">False positive: control predicted &lt; ${cutoff.toFixed(2)} (counted in Specificity)</span>`
            : `<span style="color:#fde68a;">Predicted &lt; ${cutoff.toFixed(2)} (marked &times;; excluded from stroke-only Specificity)</span>`;
        } else if (trueAp && !predAp) {
          statusLine = `<span style="color:#fca5a5;">False negative: predicted &ge; ${cutoff.toFixed(2)}</span>`;
        } else {
          statusLine = `<span style="color:#fca5a5;">False positive: predicted &lt; ${cutoff.toFixed(2)}</span>`;
        }
        showTooltip(
          evt,
          `<strong>${pid}</strong> (${grp})<br/>` +
            `Manual score: <strong>${tr.toFixed(3)}</strong><br/>` +
            `Blended pred: <strong>${pr.toFixed(3)}</strong> (err ${(pr - tr >= 0 ? "+" : "") + (pr - tr).toFixed(3)})<br/>` +
            `Part. pathway: ${pt.toFixed(3)} &middot; Item pathway: ${it.toFixed(3)}<br/>` +
            `${statusLine}<br/>` +
            `<span style="color:#cbd5e1;">Click to inspect feature &amp; tool contributions</span>`
        );
      });
      node.addEventListener("mouseleave", hideTooltip);
      node.addEventListener("click", () => {
        STATE.selectedParticipant = pid;
        renderScatter(res);
        renderParticipantInspector(res);
        document.getElementById("inspector-section").scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
    });
  }

  function renderPathwayBars(mPart, mItem, mBlend) {
    const container = document.getElementById("pathway-container");
    const W = 380, H = 195;
    const pad = { l: 42, r: 14, t: 22, b: 44 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const rows = [
      { label: "Participant", desc: "Participant-level ridge on cross-tool mean & SD", m: mPart },
      { label: "Item", desc: "Reliability-weighted item-level ridge models", m: mItem },
      { label: "Blended", desc: "Active pathway blend", m: mBlend },
    ];

    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Pathway performance comparison">`;
    for (const yv of [0, 0.25, 0.5, 0.75, 1.0]) {
      const yy = pad.t + (1 - yv / 1.08) * ph;
      svg += `<line x1="${pad.l}" y1="${yy}" x2="${pad.l + pw}" y2="${yy}" stroke="#ece9e1" stroke-width="1"/>`;
      svg += `<text x="${pad.l - 6}" y="${yy + 3.5}" text-anchor="end" font-size="10" fill="#494e59">${yv.toFixed(2)}</text>`;
    }

    const colW = pw / 3;
    const barW = 28;
    rows.forEach((row, idx) => {
      const cx = pad.l + colW * (idx + 0.5);
      const rVal = Math.max(0, row.m.r);
      const aVal = Math.max(0, row.m.auc);
      const hr = (rVal / 1.08) * ph;
      const ha = (aVal / 1.08) * ph;
      const yBase = pad.t + ph;

      svg += `<g class="pw-col" data-pidx="${idx}" style="cursor:pointer;">`;
      svg += `<rect x="${pad.l + colW * idx}" y="${pad.t}" width="${colW}" height="${ph + 36}" fill="transparent"/>`;
      svg += `<rect x="${cx - barW - 2}" y="${yBase - hr}" width="${barW}" height="${hr}" fill="#4a4e58" rx="2"/>`;
      svg += `<rect x="${cx + 2}" y="${yBase - ha}" width="${barW}" height="${ha}" fill="#b8bcc6" rx="2"/>`;
      svg += `<text x="${cx - barW / 2 - 2}" y="${yBase - hr - 4}" text-anchor="middle" font-size="10" font-family="var(--font-mono)" fill="#181a1f">${row.m.r.toFixed(2)}</text>`;
      svg += `<text x="${cx + barW / 2 + 2}" y="${yBase - ha - 4}" text-anchor="middle" font-size="10" font-family="var(--font-mono)" fill="#181a1f">${row.m.auc.toFixed(2)}</text>`;
      svg += `<text x="${cx}" y="${yBase + 16}" text-anchor="middle" font-size="11" font-weight="600" fill="#181a1f">${row.label}</text>`;
      svg += `<text x="${cx}" y="${yBase + 30}" text-anchor="middle" font-size="9.5" font-family="var(--font-mono)" fill="#6e7482">MAE ${row.m.mae.toFixed(3)}</text>`;
      svg += `</g>`;
    });

    svg += `<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#333740" stroke-width="1.1"/>`;
    svg += `<line x1="${pad.l}" y1="${pad.t + ph}" x2="${pad.l + pw}" y2="${pad.t + ph}" stroke="#333740" stroke-width="1.1"/>`;
    // Mini legend top-right
    svg += `<rect x="${W - 118}" y="4" width="9" height="9" fill="#4a4e58" rx="1.5"/>`;
    svg += `<text x="${W - 105}" y="12" font-size="10" font-style="italic" fill="#181a1f">r</text>`;
    svg += `<rect x="${W - 86}" y="4" width="9" height="9" fill="#b8bcc6" rx="1.5"/>`;
    svg += `<text x="${W - 73}" y="12" font-size="10" fill="#181a1f">AUC</text>`;
    svg += `</svg>`;
    container.innerHTML = svg;

    container.querySelectorAll(".pw-col").forEach((el) => {
      const row = rows[Number(el.getAttribute("data-pidx"))];
      el.addEventListener("mousemove", (evt) => {
        const m = row.m;
        showTooltip(
          evt,
          `<strong>${row.label} Pathway</strong><br/>` +
            `<span style="color:#cbd5e1;">${row.desc}</span><br/>` +
            `Pearson <em>r</em> = <strong>${m.r.toFixed(3)}</strong> (&rho; = ${m.rho.toFixed(3)})<br/>` +
            `MAE = <strong>${m.mae.toFixed(3)}</strong> &middot; AUC = <strong>${m.auc.toFixed(3)}</strong><br/>` +
            `Sens = <strong>${m.sens.toFixed(2)}</strong> (${m.tp}/${m.tp + m.fn}) &middot; Spec = <strong>${m.spec.toFixed(2)}</strong> (${m.tn}/${m.tn + m.fp})`
        );
      });
      el.addEventListener("mouseleave", hideTooltip);
    });
  }

  function renderConfusionAndRoc(mBlend) {
    const cmWrap = document.getElementById("confusion-container");
    const rocWrap = document.getElementById("roc-container");

    // Layout mirrors scatter quadrants:
    //   row 0 (top):    Predicted Without Apraxia (>= cut-off) -> [FN, TN]
    //   row 1 (bottom): Predicted With Apraxia    (<  cut-off) -> [TP, FP]
    const cellMeta = [
      [
        { v: mBlend.fn, tag: "FN", title: "False Negatives (FN)", detail: "True with apraxia, predicted without apraxia" },
        { v: mBlend.tn, tag: "TN", title: "True Negatives (TN)", detail: "True without apraxia, predicted without apraxia" },
      ],
      [
        { v: mBlend.tp, tag: "TP", title: "True Positives (TP)", detail: "True with apraxia, predicted with apraxia" },
        { v: mBlend.fp, tag: "FP", title: "False Positives (FP)", detail: "True without apraxia, predicted with apraxia" },
      ],
    ];
    const maxC = Math.max(1, mBlend.fn, mBlend.tn, mBlend.tp, mBlend.fp);

    let cmSvg = `<svg viewBox="0 0 200 168" role="img" aria-label="Apraxia confusion matrix">`;
    const ox = 58, oy = 14, sz = 54;
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 2; c++) {
        const cell = cellMeta[r][c];
        const v = cell.v;
        const t = v / maxC;
        const red = Math.round(255 - t * (255 - 46));
        const grn = Math.round(255 - t * (255 - 125));
        const blu = Math.round(255 - t * (255 - 50));
        const fg = t > 0.58 ? "#ffffff" : "#181a1f";
        const tagFg = t > 0.58 ? "rgba(255,255,255,0.82)" : "#6e7482";
        cmSvg += `<g class="cm-cell" data-r="${r}" data-c="${c}" style="cursor:pointer;">`;
        cmSvg += `<rect x="${ox + c * sz}" y="${oy + r * sz}" width="${sz - 2}" height="${sz - 2}" rx="4" fill="rgb(${red},${grn},${blu})" stroke="#e4e1d9"/>`;
        cmSvg += `<text x="${ox + c * sz + 5}" y="${oy + r * sz + 11.5}" font-size="8" font-weight="600" font-family="var(--font-mono)" fill="${tagFg}">${cell.tag}</text>`;
        cmSvg += `<text x="${ox + c * sz + (sz - 2) / 2}" y="${oy + r * sz + 34}" text-anchor="middle" font-size="15" font-weight="700" font-family="var(--font-mono)" fill="${fg}">${v}</text>`;
        cmSvg += `</g>`;
      }
    }
    cmSvg += `<text x="${ox + 26}" y="${oy + 2 * sz + 13}" text-anchor="middle" font-size="9.5" fill="#494e59">With</text>`;
    cmSvg += `<text x="${ox + sz + 26}" y="${oy + 2 * sz + 13}" text-anchor="middle" font-size="9.5" fill="#494e59">Without</text>`;
    cmSvg += `<text x="${ox + sz}" y="${oy + 2 * sz + 29}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#181a1f">True Apraxia</text>`;
    cmSvg += `<text x="11" y="${oy + sz}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#181a1f" transform="rotate(-90 11 ${oy + sz})">Predicted</text>`;
    cmSvg += `<text x="${ox - 6}" y="${oy + 29}" text-anchor="end" font-size="9" fill="#494e59">Without</text>`;
    cmSvg += `<text x="${ox - 6}" y="${oy + sz + 29}" text-anchor="end" font-size="9" fill="#494e59">With</text>`;
    cmSvg += `</svg>`;
    cmWrap.innerHTML = cmSvg;

    cmWrap.querySelectorAll(".cm-cell").forEach((el) => {
      const r = Number(el.getAttribute("data-r"));
      const c = Number(el.getAttribute("data-c"));
      const cell = cellMeta[r][c];
      el.addEventListener("mousemove", (evt) => {
        const denom = c === 0 ? mBlend.tp + mBlend.fn : mBlend.tn + mBlend.fp;
        const pct = denom > 0 ? ((100 * cell.v) / denom).toFixed(1) : "0.0";
        showTooltip(
          evt,
          `<strong>${cell.title}: ${cell.v}</strong> (${pct}% of true ${c === 0 ? "with" : "without"} apraxia)<br/>` +
            `<span style="color:#cbd5e1;">${cell.detail} at cutoff ${STATE.cutoff.toFixed(2)}</span>`
        );
      });
      el.addEventListener("mouseleave", hideTooltip);
    });

    // ROC Curve
    const rw = 185, rh = 165;
    const rp = { l: 34, r: 12, t: 12, b: 32 };
    const pw = rw - rp.l - rp.r;
    const ph = rh - rp.t - rp.b;
    const pts = mBlend.curve
      .map(([fpr, tpr]) => `${(rp.l + fpr * pw).toFixed(1)},${(rp.t + (1 - tpr) * ph).toFixed(1)}`)
      .join(" ");
    const polyPts = `${rp.l},${rp.t + ph} ${pts} ${rp.l + pw},${rp.t + ph}`;

    let rocSvg = `<svg viewBox="0 0 ${rw} ${rh}" role="img" aria-label="Apraxia ROC curve">`;
    rocSvg += `<polygon points="${polyPts}" fill="#1976d2" fill-opacity="0.12"/>`;
    rocSvg += `<line x1="${rp.l}" y1="${rp.t + ph}" x2="${rp.l + pw}" y2="${rp.t}" stroke="#9ea4b0" stroke-dasharray="3,3"/>`;
    rocSvg += `<polyline points="${pts}" fill="none" stroke="#0a1f4d" stroke-width="2.2" stroke-linejoin="round"/>`;
    // Operating point at active decision cutoff
    const fprNow = mBlend.fp + mBlend.tn > 0 ? mBlend.fp / (mBlend.fp + mBlend.tn) : 0;
    const tprNow = mBlend.sens;
    rocSvg += `<circle class="roc-op-pt" cx="${(rp.l + fprNow * pw).toFixed(1)}" cy="${(rp.t + (1 - tprNow) * ph).toFixed(1)}" r="4.5" fill="#d32f2f" stroke="#fff" stroke-width="1.3" style="cursor:pointer;"/>`;
    rocSvg += `<rect x="${rp.l}" y="${rp.t}" width="${pw}" height="${ph}" fill="none" stroke="#333740" stroke-width="1" style="pointer-events:none;"/>`;
    rocSvg += `<text x="${rp.l + pw / 2}" y="${rh - 6}" text-anchor="middle" font-size="10" font-weight="600" fill="#181a1f">1 &minus; Specificity</text>`;
    rocSvg += `<text x="10" y="${rp.t + ph / 2}" text-anchor="middle" font-size="10" font-weight="600" fill="#181a1f" transform="rotate(-90 10 ${rp.t + ph / 2})">Sensitivity</text>`;
    rocSvg += `<text x="${rp.l + pw - 5}" y="${rp.t + ph - 8}" text-anchor="end" font-size="10" font-family="var(--font-mono)" font-weight="600" fill="#0a1f4d">AUC ${mBlend.auc.toFixed(3)}</text>`;
    rocSvg += `</svg>`;
    rocWrap.innerHTML = rocSvg;

    const opPt = rocWrap.querySelector(".roc-op-pt");
    if (opPt) {
      opPt.addEventListener("mousemove", (evt) => {
        showTooltip(
          evt,
          `<strong>Operating Point (cutoff ${STATE.cutoff.toFixed(2)})</strong><br/>` +
            `Sensitivity (TPR): <strong>${mBlend.sens.toFixed(2)}</strong> (${mBlend.tp}/${mBlend.tp + mBlend.fn})<br/>` +
            `Specificity (TNR): <strong>${mBlend.spec.toFixed(2)}</strong> (${mBlend.tn}/${mBlend.tn + mBlend.fp})`
        );
      });
      opPt.addEventListener("mouseleave", hideTooltip);
    }
  }

  function renderFamilyStackedBar(res) {
    const families = [
      { key: "Hand posture", lo: 0, hi: 19, color: "#882255" },
      { key: "Arm posture & trajectory", lo: 19, hi: 32, color: "#e69f00" },
      { key: "Amplitude & timing", lo: 32, hi: 45, color: "#44aa99" },
      { key: "Motion-specific", lo: 45, hi: 46, color: "#7a7a84" },
    ];
    const shares = families.map((fam) => {
      let s = 0;
      for (let i = fam.lo; i < fam.hi; i++) s += res.relWeightPct[i];
      return { ...fam, pct: s };
    });

    document.getElementById("family-share-readout").textContent = shares
      .map((s) => `${s.key.split(" ")[0]}: ${s.pct.toFixed(1)}%`)
      .join(" · ");

    let html = `<div style="display:flex; height:16px; border-radius:8px; overflow:hidden; background:#e5e2da;">`;
    for (const s of shares) {
      if (s.pct <= 0.05) continue;
      html += `<div style="width:${s.pct.toFixed(2)}%; background:${s.color}; transition:width 0.2s ease;" title="${s.key}: ${s.pct.toFixed(1)}%"></div>`;
    }
    html += `</div><div class="legend-inline" style="margin-top:0.45rem;">`;
    for (const s of shares) {
      html += `<span class="legend-item"><span class="legend-swatch" style="background:${s.color}; border:none;"></span>${s.key}: <strong>${s.pct.toFixed(1)}%</strong></span>`;
    }
    html += `</div>`;
    document.getElementById("family-stacked-bar").innerHTML = html;
  }

  // ========================================================================
  // 5. FEATURE & TOOL CHECKBOX LISTS
  // ========================================================================

  function renderFeatureControls(res) {
    const fams = [
      { name: "Hand posture", short: "Hand (19)", color: "#882255", bg: "var(--fam-hand-bg)" },
      { name: "Arm posture & trajectory", short: "Arm (13)", color: "#e69f00", bg: "var(--fam-arm-bg)" },
      { name: "Amplitude & timing", short: "Amp/Time (13)", color: "#44aa99", bg: "var(--fam-amp-bg)" },
      { name: "Motion-specific", short: "Motion (1)", color: "#7a7a84", bg: "var(--fam-mot-bg)" },
    ];

    const famWrap = document.getElementById("family-toggles");
    famWrap.innerHTML = "";
    fams.forEach((fm) => {
      const members = STATE.data.features.filter((f) => f.family === fm.name);
      const activeCnt = members.filter((f) => STATE.activeFeatures.has(f.index)).length;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `fam-toggle ${activeCnt === 0 ? "off" : ""}`;
      btn.style.background = fm.bg;
      btn.innerHTML = `<span class="fam-dot" style="background:${fm.color};"></span>${fm.short}: ${activeCnt}/${members.length}`;
      btn.addEventListener("click", () => {
        const turnOff = activeCnt === members.length;
        if (turnOff && STATE.activeFeatures.size === members.length) return; // keep >= 1 feature active
        members.forEach((f) => {
          if (turnOff) STATE.activeFeatures.delete(f.index);
          else STATE.activeFeatures.add(f.index);
        });
        clearActivePresetHighlight();
        updateAll();
      });
      famWrap.appendChild(btn);
    });

    document.getElementById("count-features").textContent = `${STATE.activeFeatures.size}/46`;
    const listWrap = document.getElementById("feature-list");
    const q = STATE.featureSearch.trim().toLowerCase();
    const maxW = Math.max(4.0, ...Array.from(res.relWeightPct));

    const sorted = [...STATE.data.features].sort((a, b) => {
      const wa = res.relWeightPct[a.index] || a.rel_weight_53;
      const wb = res.relWeightPct[b.index] || b.rel_weight_53;
      return wb - wa;
    });

    listWrap.innerHTML = "";
    for (const f of sorted) {
      if (q && !f.name.toLowerCase().includes(q) && !f.family.toLowerCase().includes(q) && !f.description.toLowerCase().includes(q)) {
        continue;
      }
      const checked = STATE.activeFeatures.has(f.index);
      const wt = res.relWeightPct[f.index];
      const sign = res.signedMeanCoef[f.index];
      const row = document.createElement("label");
      row.className = "feat-item";
      row.innerHTML = `
        <input type="checkbox" ${checked ? "checked" : ""} data-fidx="${f.index}" />
        <div class="feat-name-wrap">
          <div class="feat-name">
            <span class="fam-dot" style="background:${f.color}; flex-shrink:0;"></span>
            <span class="feat-title-text">${f.name}</span>
            ${f.in_top8_train ? '<span class="badge-top8">Top 8</span>' : ""}
          </div>
          <div class="feat-bar-track">
            <div class="feat-bar-fill" style="width:${Math.min(100, (wt / maxW) * 100).toFixed(1)}%; background:${f.color};"></div>
          </div>
        </div>
        <div class="feat-weight-num">${checked ? `${wt.toFixed(1)}% ${sign >= 0 ? "+" : "−"}` : "off"}</div>
      `;
      row.addEventListener("mousemove", (evt) => {
        showTooltip(
          evt,
          `<strong>${f.name}</strong><br/>` +
            `<span style="color:#cbd5e1;">${f.family}</span><br/>` +
            `${f.description}<br/>` +
            `Active weight share: <strong>${wt.toFixed(2)}%</strong> (full-sample baseline: ${f.rel_weight_53.toFixed(2)}%)`
        );
      });
      row.addEventListener("mouseleave", hideTooltip);
      const cb = row.querySelector("input");
      cb.addEventListener("change", () => {
        if (!cb.checked && STATE.activeFeatures.size <= 1) {
          cb.checked = true;
          return;
        }
        if (cb.checked) STATE.activeFeatures.add(f.index);
        else STATE.activeFeatures.delete(f.index);
        clearActivePresetHighlight();
        updateAll();
      });
      listWrap.appendChild(row);
    }
  }

  function renderItemControls() {
    document.getElementById("count-items").textContent = `${STATE.activeItems.size}/39`;
    const listWrap = document.getElementById("item-list");
    const q = STATE.itemSearch.trim().toLowerCase();
    const sorted = [...STATE.data.items].sort((a, b) => b.manual_auc - a.manual_auc);

    listWrap.innerHTML = "";
    for (const it of sorted) {
      if (q && !it.name.toLowerCase().includes(q) && !it.motion_type.toLowerCase().includes(q)) {
        continue;
      }
      const checked = STATE.activeItems.has(it.id);
      const row = document.createElement("label");
      row.className = "feat-item";
      row.style.gridTemplateColumns = "auto minmax(0, 1fr) 92px";
      row.innerHTML = `
        <input type="checkbox" ${checked ? "checked" : ""} data-iid="${it.id}" />
        <div class="feat-name-wrap">
          <div class="feat-name"><span>${it.name}</span></div>
          <div class="feat-bar-track">
            <div class="feat-bar-fill" style="width:${((it.manual_auc - 0.45) / 0.4 * 100).toFixed(1)}%; background:var(--c-item);"></div>
          </div>
        </div>
        <div class="feat-weight-num">${it.manual_auc.toFixed(2)} &middot; ${it.weight_full53.toFixed(1)}%</div>
      `;
      row.addEventListener("mousemove", (evt) => {
        showTooltip(
          evt,
          `<strong>${it.name}</strong> (${it.motion_type.replace(/_/g, " ")})<br/>` +
            `Manual AUC: <strong>${it.manual_auc.toFixed(2)}</strong> &middot; Kinematic AUC: <strong>${it.kinematic_auc.toFixed(2)}</strong><br/>` +
            `Model reliability weight: <strong>${it.weight_full53.toFixed(2)}%</strong><br/>` +
            `<span style="color:#cbd5e1;">Hand: ${it.hand_posture}</span>`
        );
      });
      row.addEventListener("mouseleave", hideTooltip);
      const cb = row.querySelector("input");
      cb.addEventListener("change", () => {
        if (!cb.checked && STATE.activeItems.size <= 1) {
          cb.checked = true;
          return;
        }
        if (cb.checked) STATE.activeItems.add(it.id);
        else STATE.activeItems.delete(it.id);
        clearActivePresetHighlight();
        updateAll();
      });
      listWrap.appendChild(row);
    }
  }

  // ========================================================================
  // 6. SECTION 2: PARTICIPANT CONTRIBUTION INSPECTOR
  // ========================================================================

  function renderParticipantInspector(res) {
    const availPids = Object.keys(res.blendPred).sort((a, b) => res.trueByPid[a] - res.trueByPid[b]);
    if (!availPids.includes(STATE.selectedParticipant)) {
      const stAprax = availPids.find((p) => p.startsWith("ST") && res.trueByPid[p] < CLINICAL_CUTOFF);
      STATE.selectedParticipant = stAprax || availPids[0];
    }
    const pid = STATE.selectedParticipant;
    const sel = document.getElementById("select-participant");
    sel.innerHTML = "";
    for (const p of availPids) {
      const tr = res.trueByPid[p];
      const grp = p.startsWith("CL")
        ? "Control"
        : tr < CLINICAL_CUTOFF
        ? "Stroke: with apraxia"
        : "Stroke: without apraxia";
      const opt = document.createElement("option");
      opt.value = p;
      opt.selected = p === pid;
      opt.textContent = `${p} — ${grp} (True ${tr.toFixed(2)} | Pred ${res.blendPred[p].toFixed(2)})`;
      sel.appendChild(opt);
    }

    document.querySelectorAll(".quick-pid-btn").forEach((btn) => {
      btn.classList.toggle("btn-primary", btn.getAttribute("data-pid") === pid);
    });

    const pMeta = STATE.data.participants.find((x) => x.id === pid);
    const fo = res.foldOutputs[pid];
    const tr = res.trueByPid[pid];
    const bl = res.blendPred[pid];
    const isCtrl = pid.startsWith("CL");
    const trueAp = !isCtrl && tr < CLINICAL_CUTOFF;
    const predAp = bl < STATE.cutoff;
    const matchColor = trueAp === predAp ? "var(--c-positive)" : "var(--c-negative)";
    const classBadge = `<span class="part-stat" style="color:${matchColor}; border-color:${matchColor};">${
      trueAp === predAp ? "Classified: " : "Misclassified (&times;): "
    }<strong>${predAp ? "With apraxia" : "Without apraxia"}</strong></span>`;

    document.getElementById("participant-summary-pills").innerHTML = `
      <span class="part-stat">Manual: <strong>${tr.toFixed(2)}</strong> (HP ${pMeta.hp.toFixed(2)}, AP ${pMeta.ap.toFixed(2)}, AT ${pMeta.at.toFixed(2)})</span>
      <span class="part-stat">Part.: <strong>${res.partPred[pid].toFixed(2)}</strong></span>
      <span class="part-stat">Item: <strong>${res.itemPred[pid].toFixed(2)}</strong></span>
      <span class="part-stat">Blended: <strong>${bl.toFixed(2)}</strong></span>
      ${classBadge}
    `;

    // Left plot: Top 16 signed feature contributions
    const featContribs = STATE.data.features
      .filter((f) => STATE.activeFeatures.has(f.index))
      .map((f) => ({
        index: f.index,
        name: f.name,
        family: f.family,
        description: f.description,
        color: f.color,
        val: fo.featContrib[f.index],
      }))
      .sort((a, b) => Math.abs(b.val) - Math.abs(a.val))
      .slice(0, 16)
      .sort((a, b) => a.val - b.val);

    const W = 540, rowH = 22;
    const H = 56 + featContribs.length * rowH;
    const pad = { l: 195, r: 24, t: 16, b: 34 };
    const pw = W - pad.l - pad.r;
    const vmax = Math.max(0.04, ...featContribs.map((d) => Math.abs(d.val))) * 1.15;
    const sx = (v) => pad.l + ((v + vmax) / (2 * vmax)) * pw;
    const xZero = sx(0);

    let fSvg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Participant signed feature contributions">`;
    fSvg += `<line x1="${xZero}" y1="${pad.t - 4}" x2="${xZero}" y2="${H - pad.b}" stroke="#333740" stroke-width="1.1"/>`;
    featContribs.forEach((d, idx) => {
      const yy = pad.t + idx * rowH;
      const x1 = Math.min(xZero, sx(d.val));
      const bw = Math.max(1.5, Math.abs(sx(d.val) - xZero));
      const barCol = d.val < 0 ? "#c93835" : "#1f7a4c";
      fSvg += `<g class="insp-feat-row" data-idx="${idx}" style="cursor:pointer;">
        <rect x="0" y="${yy}" width="${W}" height="${rowH}" fill="transparent"/>
        <line x1="${pad.l}" y1="${yy + 9}" x2="${W - pad.r}" y2="${yy + 9}" stroke="#f0ede6" stroke-width="1"/>
        <rect x="${x1.toFixed(1)}" y="${yy + 3}" width="${bw.toFixed(1)}" height="12" rx="2" fill="${barCol}" fill-opacity="0.88"/>
        <circle cx="${pad.l - 184}" cy="${yy + 9}" r="3.5" fill="${d.color}"/>
        <text x="${pad.l - 8}" y="${yy + 13}" text-anchor="end" font-size="10.5" fill="#181a1f">${d.name}</text>
      </g>`;
    });
    for (const tv of [-vmax * 0.75, 0, vmax * 0.75]) {
      const lbl = Math.abs(tv) < 1e-9 ? "0" : `${tv > 0 ? "+" : ""}${tv.toFixed(3)}`;
      fSvg += `<text x="${sx(tv)}" y="${H - 14}" text-anchor="middle" font-size="10" font-family="var(--font-mono)" fill="#494e59">${lbl}</text>`;
    }
    fSvg += `</svg>`;
    const fWrap = document.getElementById("inspector-features-svg");
    fWrap.innerHTML = fSvg;
    fWrap.querySelectorAll(".insp-feat-row").forEach((el) => {
      const d = featContribs[Number(el.getAttribute("data-idx"))];
      el.addEventListener("mousemove", (evt) => {
        showTooltip(
          evt,
          `<strong>${d.name}</strong> (${d.family})<br/>` +
            `Score contribution for ${pid}: <strong>${d.val >= 0 ? "+" : ""}${d.val.toFixed(4)}</strong><br/>` +
            `<span style="color:#cbd5e1;">${d.description}</span>`
        );
      });
      el.addEventListener("mouseleave", hideTooltip);
    });

    // Right plot: Per-tool predictions vs manual score for this participant (largest 16 absolute deviations)
    const itemById = new Map(STATE.data.items.map((it) => [it.id, it.name]));
    const byTool = new Map();
    for (const d of fo.itemDetail) {
      if (!byTool.has(d.item)) byTool.set(d.item, { preds: [], trues: [] });
      byTool.get(d.item).preds.push(d.pred);
      byTool.get(d.item).trues.push(d.trueScore);
    }
    const toolRows = Array.from(byTool.entries())
      .map(([iid, obj]) => {
        const pr = obj.preds.reduce((a, b) => a + b, 0) / obj.preds.length;
        const trS = obj.trues.reduce((a, b) => a + b, 0) / obj.trues.length;
        return { name: itemById.get(iid) || `Item ${iid}`, pred: pr, trueScore: trS, err: pr - trS };
      })
      .sort((a, b) => Math.abs(b.err) - Math.abs(a.err))
      .slice(0, 16)
      .sort((a, b) => b.err - a.err);

    const H2 = 56 + toolRows.length * rowH;
    const pad2 = { l: 130, r: 24, t: 16, b: 34 };
    const pw2 = W - pad2.l - pad2.r;
    const sx2 = (v) => pad2.l + (v / 3.0) * pw2;

    let iSvg = `<svg viewBox="0 0 ${W} ${H2}" role="img" aria-label="Per-tool predicted versus manual scores">`;
    for (const scv of [0, 1, 2, 3]) {
      const xx = sx2(scv);
      iSvg += `<line x1="${xx}" y1="${pad2.t - 4}" x2="${xx}" y2="${H2 - pad2.b}" stroke="#ece9e1" stroke-width="1"/>`;
      iSvg += `<text x="${xx}" y="${H2 - 14}" text-anchor="middle" font-size="10.5" font-family="var(--font-mono)" fill="#494e59">${scv}</text>`;
    }
    toolRows.forEach((d, idx) => {
      const yy = pad2.t + idx * rowH + 9;
      const xp = sx2(d.pred);
      const xt = sx2(d.trueScore);
      const lineCol = d.err > 0.25 ? "#c93835" : d.err < -0.25 ? "#1976d2" : "#8c8f99";
      iSvg += `<g class="insp-tool-row" data-idx="${idx}" style="cursor:pointer;">
        <rect x="0" y="${yy - 9}" width="${W}" height="${rowH}" fill="transparent"/>
        <line x1="${pad2.l}" y1="${yy}" x2="${W - pad2.r}" y2="${yy}" stroke="#f3f1eb" stroke-width="1"/>
        <line x1="${xt.toFixed(1)}" y1="${yy}" x2="${xp.toFixed(1)}" y2="${yy}" stroke="${lineCol}" stroke-width="2"/>
        <circle cx="${xt.toFixed(1)}" cy="${yy}" r="4.5" fill="#ffffff" stroke="#181a1f" stroke-width="1.6"/>
        <circle cx="${xp.toFixed(1)}" cy="${yy}" r="4.6" fill="#7e6fb2" stroke="#181a1f" stroke-width="1"/>
        <text x="${pad2.l - 8}" y="${yy + 3.8}" text-anchor="end" font-size="10.5" fill="#181a1f">${d.name}</text>
      </g>`;
    });
    iSvg += `</svg>`;
    const iWrap = document.getElementById("inspector-items-svg");
    iWrap.innerHTML = iSvg;
    iWrap.querySelectorAll(".insp-tool-row").forEach((el) => {
      const d = toolRows[Number(el.getAttribute("data-idx"))];
      el.addEventListener("mousemove", (evt) => {
        showTooltip(
          evt,
          `<strong>${d.name}</strong> (${pid})<br/>` +
            `Manual coder score: <strong>${d.trueScore.toFixed(2)} / 3</strong><br/>` +
            `Item-model prediction: <strong>${d.pred.toFixed(2)} / 3</strong> (${d.err >= 0 ? "+" : ""}${d.err.toFixed(2)})`
        );
      });
      el.addEventListener("mouseleave", hideTooltip);
    });
  }

  // ========================================================================
  // 7. SECTION 3: INTERACTIVE 3D PANTOMIME TRAJECTORIES & SYNCHRONIZED PROFILES
  // ========================================================================

  const GROUP_COLORS = ["#0a1f4d", "#1976d2", "#d32f2f"];

  function project3D(pt, elevDeg, azimDeg, halfCube, cx, cy, scalePx) {
    const az = (azimDeg * Math.PI) / 180;
    const el = (elevDeg * Math.PI) / 180;
    const x = pt[0] / halfCube;
    const y = pt[1] / halfCube;
    const z = pt[2] / halfCube;

    // Match Matplotlib mplot3d azimuth/elevation convention
    const x1 = -x * Math.sin(az) + y * Math.cos(az);
    const y1 = -x * Math.cos(az) - y * Math.sin(az);
    const screenX = cx + x1 * scalePx;
    const screenY = cy - (z * Math.cos(el) + y1 * Math.sin(el)) * scalePx;
    return [screenX, screenY];
  }

  function build3DCards() {
    const wrap = document.getElementById("traces-3d-cards");
    const list = STATE.data.sample_traces[STATE.traceItem] || [];
    wrap.innerHTML = "";
    list.forEach((tr, idx) => {
      const col = GROUP_COLORS[idx] || "#333";
      const card = document.createElement("div");
      card.className = "trace-col-card";
      card.innerHTML = `
        <div class="trace-col-head">
          <strong style="color:${col}; font-size:0.9rem;">${tr.label} (${tr.participant})</strong>
          <span style="font-family:var(--font-mono); font-size:0.76rem; color:var(--text-secondary);">
            Score ${tr.score_total}/3 &middot; ${tr.duration.toFixed(1)} s
          </span>
        </div>
        <div style="font-size:0.73rem; color:var(--text-muted); margin-bottom:0.45rem;">
          HP: ${tr.score_hp} &middot; AP: ${tr.score_ap} &middot; AT: ${tr.score_at}
        </div>
        <canvas class="trace-canvas" width="360" height="250" data-cidx="${idx}"></canvas>
      `;
      wrap.appendChild(card);

      const canvas = card.querySelector("canvas");
      let dragging = false;
      let lastX = 0, lastY = 0;
      canvas.addEventListener("pointerdown", (e) => {
        dragging = true;
        lastX = e.clientX;
        lastY = e.clientY;
        canvas.setPointerCapture(e.pointerId);
      });
      canvas.addEventListener("pointermove", (e) => {
        if (!dragging) return;
        STATE.rotAzim += (e.clientX - lastX) * 0.65;
        STATE.rotElev = clip(STATE.rotElev + (e.clientY - lastY) * 0.5, -65, 75);
        lastX = e.clientX;
        lastY = e.clientY;
        draw3DCanvases();
      });
      canvas.addEventListener("pointerup", () => {
        dragging = false;
      });
    });
    draw3DCanvases();
    renderTracesTimeseries();
  }

  function update3DHeaderTitle() {
    const titleEl = document.getElementById("traces-3d-title");
    if (!titleEl) return;
    const activeNames = [];
    if (STATE.showWrist) activeNames.push("Wrist");
    if (STATE.showIndex) activeNames.push("Index Tip");
    if (STATE.showThumb) activeNames.push("Thumb Tip");
    if (activeNames.length === 1 && activeNames[0] === "Wrist") {
      titleEl.textContent = `3D Wrist Trajectory in Space · ${STATE.traceItem} (cm, mean-centered)`;
    } else {
      titleEl.textContent = `3D Trajectory in Space (${activeNames.join(" + ")}) · ${STATE.traceItem} (cm, mean-centered)`;
    }
  }

  function draw3DCanvases() {
    update3DHeaderTitle();
    const list = STATE.data.sample_traces[STATE.traceItem] || [];
    let halfCube = 8.0;
    for (const tr of list) {
      for (const stream of [tr.wrist_xyz, tr.index_xyz, tr.thumb_xyz]) {
        for (const p of stream) {
          halfCube = Math.max(halfCube, Math.abs(p[0]), Math.abs(p[1]), Math.abs(p[2]));
        }
      }
    }
    halfCube *= 1.08;

    const canvases = document.querySelectorAll("#traces-3d-cards canvas");
    canvases.forEach((canvas, idx) => {
      const tr = list[idx];
      if (!tr) return;
      const dpr = window.devicePixelRatio || 1;
      const cssW = canvas.clientWidth || 360;
      const cssH = canvas.clientHeight || 250;
      if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
        canvas.width = Math.round(cssW * dpr);
        canvas.height = Math.round(cssH * dpr);
      }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssW, cssH);

      const cx = cssW * 0.5;
      const cy = cssH * 0.53;
      const sc = Math.min(cssW, cssH) * 0.33;

      const h = halfCube;
      // Subtle 3D cube wireframe so spatial depth is immediately clear
      const backEdges = [
        [[-h, -h, -h], [-h, h, -h]],
        [[-h, h, -h], [h, h, -h]],
        [[-h, -h, -h], [-h, -h, h]],
        [[-h, -h, h], [h, -h, h]],
        [[h, -h, h], [h, h, h]],
        [[-h, h, h], [h, h, h]],
        [[-h, -h, h], [-h, h, h]],
        [[-h, h, -h], [-h, h, h]],
        [[h, -h, -h], [h, -h, h]],
      ];
      ctx.strokeStyle = "#e6e3da";
      ctx.lineWidth = 0.9;
      ctx.setLineDash([2.5, 2.5]);
      for (const [p1, p2] of backEdges) {
        const [x1, y1] = project3D(p1, STATE.rotElev, STATE.rotAzim, h, cx, cy, sc);
        const [x2, y2] = project3D(p2, STATE.rotElev, STATE.rotAzim, h, cx, cy, sc);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
      }
      ctx.setLineDash([]);

      // Foreground X, Y, Z reference axes with spatial axis labels
      const axisEdges = [
        { p1: [-h, -h, -h], p2: [h, -h, -h], lbl: "X", mid: [0, -h * 1.18, -h * 1.06] },
        { p1: [h, -h, -h], p2: [h, h, -h], lbl: "Y", mid: [h * 1.18, 0, -h * 1.06] },
        { p1: [h, h, -h], p2: [h, h, h], lbl: "Z", mid: [h * 1.14, h * 1.14, 0] },
      ];
      ctx.strokeStyle = "#333740";
      ctx.lineWidth = 1.25;
      ctx.font = "600 10px Inter, -apple-system, sans-serif";
      ctx.fillStyle = "#595e6b";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (const ax of axisEdges) {
        const [x1, y1] = project3D(ax.p1, STATE.rotElev, STATE.rotAzim, h, cx, cy, sc);
        const [x2, y2] = project3D(ax.p2, STATE.rotElev, STATE.rotAzim, h, cx, cy, sc);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
        const [lx, ly] = project3D(ax.mid, STATE.rotElev, STATE.rotAzim, h, cx, cy, sc);
        ctx.fillText(ax.lbl, lx, ly);
      }

      // Spatial cube scale tag in bottom-left
      ctx.font = "500 9.5px 'JetBrains Mono', monospace";
      ctx.fillStyle = "#6c7280";
      ctx.textAlign = "left";
      ctx.fillText(`±${Math.round(h)} cm 3D box`, 8, cssH - 9);

      const nFrames = tr.wrist_xyz.length;
      const maxFrame = Math.max(1, Math.round((STATE.traceTimePct / 100) * (nFrames - 1)));
      const baseHex = GROUP_COLORS[idx] || "#1976d2";

      const streamsToDraw = [];
      if (STATE.showWrist) streamsToDraw.push({ pts: tr.wrist_xyz, color: baseHex, lw: 2.8, dash: [] });
      if (STATE.showIndex) streamsToDraw.push({ pts: tr.index_xyz, color: "#882255", lw: 1.8, dash: [] });
      if (STATE.showThumb) streamsToDraw.push({ pts: tr.thumb_xyz, color: "#237c6d", lw: 1.8, dash: [3, 2] });

      for (const st of streamsToDraw) {
        ctx.setLineDash(st.dash);
        for (let i = 1; i <= maxFrame; i++) {
          const [x1, y1] = project3D(st.pts[i - 1], STATE.rotElev, STATE.rotAzim, h, cx, cy, sc);
          const [x2, y2] = project3D(st.pts[i], STATE.rotElev, STATE.rotAzim, h, cx, cy, sc);
          const alpha = 0.25 + 0.75 * (i / Math.max(1, nFrames - 1));
          ctx.strokeStyle = st.color;
          ctx.globalAlpha = alpha;
          ctx.lineWidth = st.lw;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        }
        ctx.globalAlpha = 1.0;
        ctx.setLineDash([]);

        // Start ring & current timehead dot
        const [sx0, sy0] = project3D(st.pts[0], STATE.rotElev, STATE.rotAzim, h, cx, cy, sc);
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = st.color;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(sx0, sy0, 4.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        const [cxNow, cyNow] = project3D(st.pts[maxFrame], STATE.rotElev, STATE.rotAzim, h, cx, cy, sc);
        ctx.fillStyle = st.color;
        ctx.beginPath();
        ctx.arc(cxNow, cyNow, 4.8, 0, Math.PI * 2);
        ctx.fill();
      }
    });
  }

  function renderTracesTimeseries() {
    const list = STATE.data.sample_traces[STATE.traceItem] || [];
    if (list.length === 0) return;

    // Generous row height + 2-line rotated y-axis labels so adjacent row titles never overlap
    const W = 1140, H = 350;
    const rows = [
      { key: "aperture", l1: "Thumb–Index", l2: "Aperture (cm)" },
      { key: "elbow_angle", l1: "Elbow", l2: "Angle (°)" },
      { key: "wrist_speed", l1: "Wrist Speed", l2: "(cm/s)" },
    ];
    const colGap = 24;
    const padL = 80, padR = 16, padT = 14, padB = 30;
    const colW = (W - padL - padR - 2 * colGap) / 3;
    const rowGap = 22;
    const rowH = (H - padT - padB - 2 * rowGap) / 3;

    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Synchronized kinematic time series">`;
    rows.forEach((rm, rIdx) => {
      let ymin = Infinity, ymax = -Infinity;
      for (const tr of list) {
        for (const v of tr[rm.key]) {
          if (v < ymin) ymin = v;
          if (v > ymax) ymax = v;
        }
      }
      if (rm.key === "wrist_speed") ymin = 0;
      const rawSpan = Math.max(1e-3, ymax - ymin);
      if (rm.key !== "wrist_speed") ymin = Math.max(0, ymin - 0.05 * rawSpan);
      ymax += 0.06 * rawSpan;
      const yTop = padT + rIdx * (rowH + rowGap);
      const yMid = 0.5 * (ymin + ymax);
      const fmtTick = (v) => (ymax - ymin < 12 ? v.toFixed(1) : v.toFixed(0));

      list.forEach((tr, cIdx) => {
        const xLeft = padL + cIdx * (colW + colGap);
        const col = GROUP_COLORS[cIdx] || "#333";
        svg += `<rect x="${xLeft}" y="${yTop}" width="${colW}" height="${rowH}" fill="#fbfaf7" stroke="#e4e1d9"/>`;
        svg += `<line x1="${xLeft}" y1="${(yTop + rowH * 0.5).toFixed(1)}" x2="${(xLeft + colW).toFixed(1)}" y2="${(yTop + rowH * 0.5).toFixed(1)}" stroke="#eeebe3" stroke-width="1"/>`;

        const pts = tr.tnorm
          .map((tn, i) => {
            const x = xLeft + (tn / 100) * colW;
            const y = yTop + (1 - (tr[rm.key][i] - ymin) / (ymax - ymin)) * rowH;
            return `${x.toFixed(1)},${y.toFixed(1)}`;
          })
          .join(" ");
        svg += `<polyline points="${pts}" fill="none" stroke="${col}" stroke-width="2" stroke-linejoin="round"/>`;

        // Playhead cursor
        const xCur = xLeft + (STATE.traceTimePct / 100) * colW;
        svg += `<line class="trace-playhead" data-col="${cIdx}" data-xleft="${xLeft}" data-colw="${colW}" x1="${xCur.toFixed(1)}" y1="${yTop}" x2="${xCur.toFixed(1)}" y2="${yTop + rowH}" stroke="#181a1f" stroke-width="1.2" stroke-dasharray="3,2"/>`;

        if (cIdx === 0) {
          svg += `<text x="${xLeft - 7}" y="${(yTop + 9).toFixed(1)}" text-anchor="end" font-size="9.5" font-family="var(--font-mono)" fill="#494e59">${fmtTick(ymax)}</text>`;
          svg += `<text x="${xLeft - 7}" y="${(yTop + rowH * 0.5 + 3.2).toFixed(1)}" text-anchor="end" font-size="9.5" font-family="var(--font-mono)" fill="#8c8f99">${fmtTick(yMid)}</text>`;
          svg += `<text x="${xLeft - 7}" y="${(yTop + rowH).toFixed(1)}" text-anchor="end" font-size="9.5" font-family="var(--font-mono)" fill="#494e59">${fmtTick(ymin)}</text>`;
          const cyLbl = yTop + rowH / 2;
          svg += `<text transform="translate(22, ${cyLbl.toFixed(1)}) rotate(-90)" text-anchor="middle" font-size="10.2" font-weight="600" fill="#181a1f">` +
            `<tspan x="0" dy="-5">${rm.l1}</tspan>` +
            `<tspan x="0" dy="12.5">${rm.l2}</tspan>` +
            `</text>`;
        }
        if (rIdx === 2) {
          svg += `<text x="${xLeft + colW / 2}" y="${H - 7}" text-anchor="middle" font-size="10.5" fill="#494e59">Normalized Movement Time (0–100%)</text>`;
        }
      });
    });
    svg += `</svg>`;
    document.getElementById("traces-timeseries-svg").innerHTML = svg;
  }

  function updateTracePlayheadsOnly() {
    document.querySelectorAll(".trace-playhead").forEach((ln) => {
      const xLeft = parseFloat(ln.getAttribute("data-xleft"));
      const colW = parseFloat(ln.getAttribute("data-colw"));
      const xCur = (xLeft + (STATE.traceTimePct / 100) * colW).toFixed(1);
      ln.setAttribute("x1", xCur);
      ln.setAttribute("x2", xCur);
    });
  }

  // ========================================================================
  // 8. SECTION 4: 39-TOOL BATTERY ATLAS (SCATTER + SORTABLE TABLE)
  // ========================================================================

  function renderAtlas() {
    const items = STATE.data.items;
    const xKey = STATE.atlasXMode;
    const xLabel = xKey === "manual_auc" ? "Standalone Manual-Score Apraxia AUC" : "Standalone Kinematic Apraxia AUC";

    // Scatter plot
    const W = 400, H = 345;
    const pad = { l: 48, r: 18, t: 24, b: 44 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;
    const xmin = 0.45, xmax = 0.90;
    const ymax = Math.max(7.0, Math.ceil(Math.max(...items.map((d) => d.weight_full53)) + 0.8));
    const sx = (v) => pad.l + ((v - xmin) / (xmax - xmin)) * pw;
    const sy = (v) => pad.t + (1 - v / ymax) * ph;

    const xs = items.map((d) => d[xKey]);
    const ys = items.map((d) => d.weight_full53);
    const rCorr53 = pearsonR(xs, ys);
    const rCorr41 = pearsonR(
      xs,
      items.map((d) => d.weight_train41)
    );

    // Least-squares linear trend line (y on x)
    const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
    const my = ys.reduce((a, b) => a + b, 0) / ys.length;
    let num = 0, den = 0;
    for (let i = 0; i < xs.length; i++) {
      num += (xs[i] - mx) * (ys[i] - my);
      den += (xs[i] - mx) * (xs[i] - mx);
    }
    const bSlope = den > 1e-12 ? num / den : 0;
    const bInter = my - bSlope * mx;
    const xL = Math.min(...xs), xR = Math.max(...xs);

    const corrBanner =
      xKey === "manual_auc"
        ? `Weight vs. Manual AUC: r = ${rCorr53.toFixed(2)} (N=53) · r = ${rCorr41.toFixed(2)} (train n=41)`
        : `Weight vs. Kinematic AUC: r = ${rCorr53.toFixed(2)} (N=53)`;

    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Item reliability weight versus apraxia AUC">`;
    for (const xv of [0.5, 0.6, 0.7, 0.8, 0.9]) {
      const xx = sx(xv);
      svg += `<line x1="${xx}" y1="${pad.t}" x2="${xx}" y2="${pad.t + ph}" stroke="#ece9e1"/>`;
      svg += `<text x="${xx}" y="${pad.t + ph + 16}" text-anchor="middle" font-size="10.5" fill="#494e59">${xv.toFixed(1)}</text>`;
    }
    for (let yv = 0; yv <= ymax; yv += 2) {
      const yy = sy(yv);
      svg += `<line x1="${pad.l}" y1="${yy}" x2="${pad.l + pw}" y2="${yy}" stroke="#ece9e1"/>`;
      svg += `<text x="${pad.l - 7}" y="${yy + 3.5}" text-anchor="end" font-size="10.5" fill="#494e59">${yv}%</text>`;
    }
    svg += `<line x1="${sx(0.5)}" y1="${pad.t}" x2="${sx(0.5)}" y2="${pad.t + ph}" stroke="#8c8f99" stroke-dasharray="4,3"/>`;
    // Flat OLS trend line illustrating lack of correlation between standalone AUC and model weight
    svg += `<line x1="${sx(xL).toFixed(1)}" y1="${sy(bInter + bSlope * xL).toFixed(1)}" x2="${sx(xR).toFixed(1)}" y2="${sy(bInter + bSlope * xR).toFixed(1)}" stroke="#7e6fb2" stroke-width="1.6" stroke-dasharray="5,4" opacity="0.75"/>`;
    svg += `<rect x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}" fill="none" stroke="#333740"/>`;
    svg += `<text x="${pad.l + pw / 2}" y="${H - 8}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#181a1f">${xLabel}</text>`;
    svg += `<text x="14" y="${pad.t + ph / 2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#181a1f" transform="rotate(-90 14 ${pad.t + ph / 2})">Learned Model Weight (%)</text>`;
    svg += `<text x="${pad.l}" y="${pad.t - 7}" font-size="9.6" font-family="var(--font-mono)" font-weight="600" fill="#464b56">${corrBanner}</text>`;

    for (const it of items) {
      const cx = sx(clip(it[xKey], xmin, xmax));
      const cy = sy(it.weight_full53);
      const active = STATE.activeItems.has(it.id);
      const isHi = STATE.highlightedAtlasItem === it.id;
      if (isHi) {
        svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="9.5" fill="none" stroke="#0a1f4d" stroke-width="2"/>`;
      }
      svg += `<circle class="atlas-dot" data-iid="${it.id}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isHi ? 6.2 : 5.2}" fill="${isHi ? "#0a1f4d" : active ? "#7e6fb2" : "#cbd5e1"}" stroke="#181a1f" stroke-width="0.9" style="cursor:pointer;"/>`;
    }
    svg += `</svg>`;
    const scWrap = document.getElementById("atlas-scatter-svg");
    scWrap.innerHTML = svg;

    scWrap.querySelectorAll(".atlas-dot").forEach((el) => {
      const iid = Number(el.getAttribute("data-iid"));
      const it = items.find((x) => x.id === iid);
      el.addEventListener("mousemove", (evt) => {
        showTooltip(
          evt,
          `<strong>${it.name}</strong><br/>` +
            `Manual AUC: <strong>${it.manual_auc.toFixed(2)}</strong> &middot; Kinematic AUC: <strong>${it.kinematic_auc.toFixed(2)}</strong><br/>` +
            `Full-cohort reliability weight: <strong>${it.weight_full53.toFixed(2)}%</strong><br/>` +
            `Mean score (with apraxia): <strong>${it.mean_apraxic.toFixed(2)} / 3</strong>`
        );
      });
      el.addEventListener("mouseleave", hideTooltip);
      el.addEventListener("click", () => {
        STATE.highlightedAtlasItem = STATE.highlightedAtlasItem === iid ? null : iid;
        renderAtlas();
        if (STATE.highlightedAtlasItem !== null) {
          const rowEl = document.querySelector(`#atlas-tbody tr[data-iid="${iid}"]`);
          if (rowEl) rowEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
      });
    });

    // Table
    const q = STATE.atlasSearch.trim().toLowerCase();
    const filtered = items
      .filter(
        (it) =>
          !q ||
          it.name.toLowerCase().includes(q) ||
          it.motion_type.toLowerCase().includes(q) ||
          it.hand_posture.toLowerCase().includes(q) ||
          it.key_motion.toLowerCase().includes(q)
      )
      .sort((a, b) => {
        const va = a[STATE.atlasSortKey];
        const vb = b[STATE.atlasSortKey];
        if (typeof va === "string") return STATE.atlasSortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
        return STATE.atlasSortAsc ? va - vb : vb - va;
      });

    const tbody = document.getElementById("atlas-tbody");
    tbody.innerHTML = filtered
      .map(
        (it) => `
      <tr data-iid="${it.id}" style="${STATE.highlightedAtlasItem === it.id ? "background:#eef2fb;" : ""} cursor:pointer;">
        <td><strong>${it.name}</strong></td>
        <td style="color:var(--text-secondary);">${it.motion_type.replace(/_/g, " ")}</td>
        <td class="num-col">${it.manual_auc.toFixed(2)}</td>
        <td class="num-col">${it.kinematic_auc.toFixed(2)}</td>
        <td class="num-col">${it.weight_full53.toFixed(2)}%</td>
        <td class="num-col">${it.mean_apraxic !== null ? it.mean_apraxic.toFixed(2) : "—"}</td>
        <td style="font-size:0.76rem; color:var(--text-secondary);">
          <strong>Hand:</strong> ${it.hand_posture}; <strong>Arm:</strong> ${it.arm_posture}
        </td>
      </tr>`
      )
      .join("");

    tbody.querySelectorAll("tr[data-iid]").forEach((trEl) => {
      trEl.addEventListener("click", () => {
        const iid = Number(trEl.getAttribute("data-iid"));
        STATE.highlightedAtlasItem = STATE.highlightedAtlasItem === iid ? null : iid;
        renderAtlas();
      });
    });
  }

  // ========================================================================
  // 9. MASTER UPDATE & EVENT WIRING
  // ========================================================================

  function clearActivePresetHighlight() {
    document.querySelectorAll(".preset-bar .preset-chip").forEach((b) => b.classList.remove("active"));
  }

  function applyPreset(presetName, resetScope = false) {
    STATE.blendItemWeight = 0.5;
    STATE.alpha = 10.0;
    STATE.cutoff = CLINICAL_CUTOFF;
    document.getElementById("slider-blend").value = "50";
    document.getElementById("slider-alpha").value = "3";
    document.getElementById("slider-cutoff").value = String(CLINICAL_CUTOFF);

    if (resetScope) {
      STATE.classifyIncludeControls = false;
      document.querySelectorAll("[data-scope]").forEach((b) =>
        b.classList.toggle("active", b.getAttribute("data-scope") === "stroke")
      );
    }

    STATE.activeFeatures = new Set();
    STATE.activeItems = new Set(STATE.data.items.map((it) => it.id));

    if (presetName === "full") {
      STATE.data.features.forEach((f) => STATE.activeFeatures.add(f.index));
    } else if (presetName === "top8") {
      STATE.data.features.filter((f) => f.in_top8_train).forEach((f) => STATE.activeFeatures.add(f.index));
    } else if (presetName === "screening") {
      STATE.data.features.filter((f) => f.in_top8_train).forEach((f) => STATE.activeFeatures.add(f.index));
      STATE.activeItems = new Set(
        STATE.data.items.filter((it) => COMPACT_12_ITEM_NAMES.has(it.name)).map((it) => it.id)
      );
    } else if (presetName === "hand_only") {
      STATE.data.features.filter((f) => f.family === "Hand posture").forEach((f) => STATE.activeFeatures.add(f.index));
    } else if (presetName === "arm_only") {
      STATE.data.features.filter((f) => f.family === "Arm posture & trajectory").forEach((f) => STATE.activeFeatures.add(f.index));
    } else if (presetName === "amp_only") {
      STATE.data.features.filter((f) => f.family === "Amplitude & timing").forEach((f) => STATE.activeFeatures.add(f.index));
    } else if (presetName === "no_hand") {
      STATE.data.features.filter((f) => f.family !== "Hand posture").forEach((f) => STATE.activeFeatures.add(f.index));
    }

    document.querySelectorAll(".preset-bar .preset-chip").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-preset") === presetName);
    });
    updateAll();
  }

  let _pendingRaf = 0;
  function updateAll() {
    const partPct = Math.round((1 - STATE.blendItemWeight) * 100);
    const itemPct = Math.round(STATE.blendItemWeight * 100);
    const inclCtrl = STATE.classifyIncludeControls;
    document.getElementById("val-blend").textContent = `${partPct}% Part. / ${itemPct}% Item`;
    document.getElementById("val-alpha").textContent = `\u03b1 = ${STATE.alpha}`;
    document.getElementById("val-cutoff").textContent = STATE.cutoff.toFixed(2);
    document.getElementById("active-split-caption").textContent =
      STATE.split === "full53"
        ? "53 LOPO folds"
        : STATE.split === "train41"
        ? "41 LOPO folds"
        : "Trained on 41 → 12 unseen";
    document.getElementById("active-scope-caption").textContent = inclCtrl
      ? "Controls in Specificity"
      : "Controls excluded";

    const featIdx = Array.from(STATE.activeFeatures).sort((a, b) => a - b);
    const itemArr = Array.from(STATE.activeItems).sort((a, b) => a - b);
    const key = `${STATE.split}|${STATE.alpha}|${featIdx.join(",")}|${itemArr.join(",")}`;
    const isCached = STATE.pathwayCache.has(key);

    const runRender = () => {
      const res = evaluateActivePipeline();
      STATE.lastResult = res;

      // Refresh exact double-precision baseline whenever canonical full-model pipeline is evaluated
      if (
        STATE.alpha === 10.0 &&
        STATE.activeFeatures.size === STATE.data.features.length &&
        STATE.activeItems.size === STATE.data.items.length
      ) {
        const canon50 = combineWithCalibration(res.foldOutputs, res.trueByPid, 0.5);
        STATE.baselineMetrics[`${STATE.split}|stroke`] = computeMetrics(
          canon50.blendPred,
          res.trueByPid,
          CLINICAL_CUTOFF,
          false
        );
        STATE.baselineMetrics[`${STATE.split}|all`] = computeMetrics(
          canon50.blendPred,
          res.trueByPid,
          CLINICAL_CUTOFF,
          true
        );
      }

      // Ensure selectedParticipant exists in active result before rendering scatter ring
      const availPids = Object.keys(res.blendPred);
      if (availPids.length > 0 && !(STATE.selectedParticipant in res.blendPred)) {
        const stAprax = availPids
          .sort((a, b) => res.trueByPid[a] - res.trueByPid[b])
          .find((p) => p.startsWith("ST") && res.trueByPid[p] < CLINICAL_CUTOFF);
        STATE.selectedParticipant = stAprax || availPids[0];
      }

      const mPart = computeMetrics(res.partPred, res.trueByPid, STATE.cutoff, inclCtrl);
      const mItem = computeMetrics(res.itemPred, res.trueByPid, STATE.cutoff, inclCtrl);
      const mBlend = computeMetrics(res.blendPred, res.trueByPid, STATE.cutoff, inclCtrl);
      const base = STATE.baselineMetrics[`${STATE.split}|${inclCtrl ? "all" : "stroke"}`];

      document.getElementById("kpi-r").textContent = mBlend.r.toFixed(3);
      document.getElementById("sub-r").textContent = `Spearman \u03c1 = ${mBlend.rho.toFixed(3)}`;
      formatDeltaBadge(document.getElementById("delta-r"), mBlend.r, base.r, true, 3);

      document.getElementById("lbl-auc").textContent = inclCtrl ? "Overall AUC" : "Stroke AUC";
      document.getElementById("kpi-auc").textContent = mBlend.auc.toFixed(3);
      document.getElementById("sub-auc").textContent = inclCtrl
        ? `${mBlend.nClassEval} participants (incl. ${mBlend.nControls} ctrl)`
        : `${mBlend.nClassEval} stroke patients`;
      formatDeltaBadge(document.getElementById("delta-auc"), mBlend.auc, base.auc, true, 3);

      document.getElementById("kpi-mae").textContent = mBlend.mae.toFixed(3);
      document.getElementById("sub-mae").textContent = `RMSE = ${mBlend.rmse.toFixed(3)}`;
      formatDeltaBadge(document.getElementById("delta-mae"), mBlend.mae, base.mae, false, 3);

      document.getElementById("kpi-sens").textContent = mBlend.sens.toFixed(2);
      document.getElementById("sub-sens").textContent = inclCtrl
        ? `${mBlend.tp}/${mBlend.tp + mBlend.fn} with apraxia`
        : `${mBlend.tp}/${mBlend.tp + mBlend.fn} stroke w/ apraxia`;
      formatDeltaBadge(document.getElementById("delta-sens"), mBlend.sens, base.sens, true, 2);

      document.getElementById("kpi-spec").textContent = mBlend.spec.toFixed(2);
      if (inclCtrl) {
        document.getElementById("sub-spec").textContent = `${mBlend.tn}/${mBlend.tn + mBlend.fp} w/o apraxia (incl. ctrl)`;
      } else if (mBlend.ctrlFp > 0) {
        document.getElementById("sub-spec").textContent = `${mBlend.tn}/${mBlend.tn + mBlend.fp} stroke (+${mBlend.ctrlFp} ctrl < ${STATE.cutoff.toFixed(2)})`;
      } else {
        document.getElementById("sub-spec").textContent = `${mBlend.tn}/${mBlend.tn + mBlend.fp} stroke w/o apraxia`;
      }
      formatDeltaBadge(document.getElementById("delta-spec"), mBlend.spec, base.spec, true, 2);

      document.getElementById("pathway-hint").innerHTML = inclCtrl
        ? "Agreement (<em>r</em>), overall AUC (incl. controls), and MAE"
        : "Agreement (<em>r</em>), stroke AUC, and MAE per pathway";
      document.getElementById("roc-title").textContent = inclCtrl ? "Overall ROC" : "Stroke ROC";
      document.getElementById("cm-hint").textContent = inclCtrl
        ? `At ${STATE.cutoff.toFixed(2)} (incl. ${mBlend.nControls} controls)`
        : mBlend.ctrlFp > 0
        ? `Stroke at ${STATE.cutoff.toFixed(2)} (${mBlend.ctrlFp}/${mBlend.nControls} ctrl < cutoff)`
        : `Stroke only at ${STATE.cutoff.toFixed(2)}`;

      document.getElementById("compute-status").textContent =
        `${STATE.activeFeatures.size}/46 features · ${STATE.activeItems.size}/39 tools · computed in ${res.elapsedMs.toFixed(1)} ms`;

      renderScatter(res);
      renderPathwayBars(mPart, mItem, mBlend);
      renderConfusionAndRoc(mBlend);
      renderFamilyStackedBar(res);
      renderFeatureControls(res);
      renderItemControls();
      renderParticipantInspector(res);
      renderAtlas();
    };

    if (isCached) {
      if (_pendingRaf) cancelAnimationFrame(_pendingRaf);
      runRender();
    } else {
      document.getElementById("compute-status").textContent = "Computing cross-validated Ridge folds…";
      if (_pendingRaf) cancelAnimationFrame(_pendingRaf);
      _pendingRaf = requestAnimationFrame(() => {
        _pendingRaf = requestAnimationFrame(runRender);
      });
    }
  }

  function wireEvents() {
    // Presets
    document.querySelectorAll(".preset-bar .preset-chip").forEach((btn) => {
      btn.addEventListener("click", () => applyPreset(btn.getAttribute("data-preset"), false));
    });
    document.getElementById("btn-reset-model").addEventListener("click", () => applyPreset("full", true));

    // Split buttons
    document.querySelectorAll("[data-split]").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.split = btn.getAttribute("data-split");
        document.querySelectorAll("[data-split]").forEach((b) => b.classList.toggle("active", b === btn));
        updateAll();
      });
    });

    // Classification scope buttons (Stroke Only vs All + Controls)
    document.querySelectorAll("[data-scope]").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.classifyIncludeControls = btn.getAttribute("data-scope") === "all";
        document.querySelectorAll("[data-scope]").forEach((b) => b.classList.toggle("active", b === btn));
        updateAll();
      });
    });

    // Sliders
    document.getElementById("slider-blend").addEventListener("input", (e) => {
      STATE.blendItemWeight = Number(e.target.value) / 100.0;
      clearActivePresetHighlight();
      updateAll();
    });
    document.getElementById("slider-alpha").addEventListener("input", (e) => {
      STATE.alpha = ALPHA_STEPS[Number(e.target.value)] || 10.0;
      clearActivePresetHighlight();
      updateAll();
    });
    document.getElementById("slider-cutoff").addEventListener("input", (e) => {
      STATE.cutoff = Number(e.target.value);
      clearActivePresetHighlight();
      updateAll();
    });

    // Selector Tabs (Features vs Tool Battery)
    const tabFeat = document.getElementById("tab-btn-features");
    const tabItem = document.getElementById("tab-btn-items");
    tabFeat.addEventListener("click", () => {
      tabFeat.classList.add("active");
      tabItem.classList.remove("active");
      document.getElementById("pane-features").style.display = "";
      document.getElementById("pane-items").style.display = "none";
    });
    tabItem.addEventListener("click", () => {
      tabItem.classList.add("active");
      tabFeat.classList.remove("active");
      document.getElementById("pane-items").style.display = "";
      document.getElementById("pane-features").style.display = "none";
    });

    document.getElementById("search-features").addEventListener("input", (e) => {
      STATE.featureSearch = e.target.value;
      if (STATE.lastResult) renderFeatureControls(STATE.lastResult);
    });
    document.getElementById("search-items").addEventListener("input", (e) => {
      STATE.itemSearch = e.target.value;
      renderItemControls();
    });

    document.getElementById("btn-feat-all").addEventListener("click", () => {
      STATE.data.features.forEach((f) => STATE.activeFeatures.add(f.index));
      clearActivePresetHighlight();
      updateAll();
    });
    document.getElementById("btn-feat-top8").addEventListener("click", () => {
      STATE.activeFeatures = new Set(STATE.data.features.filter((f) => f.in_top8_train).map((f) => f.index));
      clearActivePresetHighlight();
      updateAll();
    });
    document.getElementById("btn-item-all").addEventListener("click", () => {
      STATE.activeItems = new Set(STATE.data.items.map((it) => it.id));
      clearActivePresetHighlight();
      updateAll();
    });
    document.getElementById("btn-item-top12").addEventListener("click", () => {
      STATE.activeItems = new Set(
        STATE.data.items.filter((it) => COMPACT_12_ITEM_NAMES.has(it.name)).map((it) => it.id)
      );
      clearActivePresetHighlight();
      updateAll();
    });
    document.getElementById("btn-item-prune6").addEventListener("click", () => {
      STATE.activeItems = new Set(
        STATE.data.items.filter((it) => !LOWEST_6_ITEM_NAMES.has(it.name)).map((it) => it.id)
      );
      clearActivePresetHighlight();
      updateAll();
    });

    // Participant dropdown & quick-pick clinical examples
    document.getElementById("select-participant").addEventListener("change", (e) => {
      STATE.selectedParticipant = e.target.value;
      if (STATE.lastResult) {
        renderScatter(STATE.lastResult);
        renderParticipantInspector(STATE.lastResult);
      }
    });
    document.querySelectorAll(".quick-pid-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetPid = btn.getAttribute("data-pid");
        STATE.selectedParticipant = targetPid;
        if (STATE.lastResult && !(targetPid in STATE.lastResult.blendPred)) {
          STATE.split = "full53";
          document.querySelectorAll("[data-split]").forEach((b) =>
            b.classList.toggle("active", b.getAttribute("data-split") === "full53")
          );
          updateAll();
        } else if (STATE.lastResult) {
          renderScatter(STATE.lastResult);
          renderParticipantInspector(STATE.lastResult);
        }
      });
    });

    // 3D Traces controls
    document.querySelectorAll("[data-trace-item]").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.traceItem = btn.getAttribute("data-trace-item");
        document.querySelectorAll("[data-trace-item]").forEach((b) => b.classList.toggle("active", b === btn));
        build3DCards();
      });
    });
    document.getElementById("chk-trace-wrist").addEventListener("change", (e) => {
      if (!e.target.checked && !STATE.showIndex && !STATE.showThumb) {
        e.target.checked = true;
        return;
      }
      STATE.showWrist = e.target.checked;
      draw3DCanvases();
    });
    document.getElementById("chk-trace-index").addEventListener("change", (e) => {
      STATE.showIndex = e.target.checked;
      draw3DCanvases();
    });
    document.getElementById("chk-trace-thumb").addEventListener("change", (e) => {
      STATE.showThumb = e.target.checked;
      draw3DCanvases();
    });
    document.getElementById("btn-reset-3d").addEventListener("click", () => {
      STATE.rotElev = 18;
      STATE.rotAzim = -62;
      draw3DCanvases();
    });
    const traceSlider = document.getElementById("slider-trace-time");
    traceSlider.addEventListener("input", (e) => {
      STATE.traceTimePct = Number(e.target.value);
      document.getElementById("val-trace-time").textContent = `${Math.round(STATE.traceTimePct)}%`;
      draw3DCanvases();
      updateTracePlayheadsOnly();
    });

    const playBtn = document.getElementById("btn-play-trace");
    playBtn.addEventListener("click", () => {
      STATE.playingTrace = !STATE.playingTrace;
      playBtn.innerHTML = STATE.playingTrace ? "&#10074;&#10074; Pause" : "&#9654; Play";
      if (STATE.playingTrace) {
        if (STATE.traceTimePct >= 99.5) STATE.traceTimePct = 0;
        const stepAnim = () => {
          if (!STATE.playingTrace) return;
          STATE.traceTimePct = Math.min(100, STATE.traceTimePct + 0.85);
          traceSlider.value = String(STATE.traceTimePct);
          document.getElementById("val-trace-time").textContent = `${Math.round(STATE.traceTimePct)}%`;
          draw3DCanvases();
          updateTracePlayheadsOnly();
          if (STATE.traceTimePct >= 100) {
            STATE.playingTrace = false;
            playBtn.innerHTML = "&#9654; Play";
            return;
          }
          requestAnimationFrame(stepAnim);
        };
        requestAnimationFrame(stepAnim);
      }
    });

    // Atlas controls
    const btnManualAuc = document.getElementById("btn-atlas-manual-auc");
    const btnKinAuc = document.getElementById("btn-atlas-kin-auc");
    btnManualAuc.addEventListener("click", () => {
      STATE.atlasXMode = "manual_auc";
      btnManualAuc.classList.add("btn-primary");
      btnKinAuc.classList.remove("btn-primary");
      renderAtlas();
    });
    btnKinAuc.addEventListener("click", () => {
      STATE.atlasXMode = "kinematic_auc";
      btnKinAuc.classList.add("btn-primary");
      btnManualAuc.classList.remove("btn-primary");
      renderAtlas();
    });
    document.getElementById("search-atlas").addEventListener("input", (e) => {
      STATE.atlasSearch = e.target.value;
      renderAtlas();
    });
    document.querySelectorAll("#atlas-table th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const key = th.getAttribute("data-sort");
        if (STATE.atlasSortKey === key) STATE.atlasSortAsc = !STATE.atlasSortAsc;
        else {
          STATE.atlasSortKey = key;
          STATE.atlasSortAsc = key === "name" || key === "motion_type";
        }
        renderAtlas();
      });
    });

    // Manuscript Figure switcher (supports docs/figures/ on GitHub Pages, ../figures/ locally, and hosted fallback)
    const figImg = document.getElementById("manuscript-fig-img");
    function setFigSrc(num) {
      figImg.onerror = () => {
        figImg.onerror = () => {
          figImg.onerror = null;
          figImg.src = `https://neural-control-and-computation-lab.github.io/tool-pantomime-paper/figures/fig${num}.png`;
        };
        figImg.src = `../figures/fig${num}.png`;
      };
      figImg.src = `figures/fig${num}.png`;
      figImg.alt = `Manuscript Figure ${num}`;
    }
    setFigSrc(1);

    document.querySelectorAll("[data-fig]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const num = btn.getAttribute("data-fig");
        document.querySelectorAll("[data-fig]").forEach((b) => b.classList.toggle("active", b === btn));
        setFigSrc(num);
      });
    });

    document.getElementById("btn-copy-cmd").addEventListener("click", (e) => {
      const txt = document.getElementById("repro-commands").textContent;
      navigator.clipboard.writeText(txt).then(() => {
        e.target.textContent = "Copied!";
        setTimeout(() => {
          e.target.textContent = "Copy";
        }, 1600);
      });
    });

    if (typeof IntersectionObserver !== "undefined") {
      const navLinks = Array.from(document.querySelectorAll(".nav-link"));
      const obs = new IntersectionObserver(
        (entries) => {
          for (const entry of entries) {
            if (entry.isIntersecting) {
              const href = `#${entry.target.id}`;
              navLinks.forEach((lnk) => lnk.classList.toggle("active", lnk.getAttribute("href") === href));
            }
          }
        },
        { rootMargin: "-22% 0px -65% 0px" }
      );
      for (const secId of ["traces-section", "sandbox-section", "inspector-section", "atlas-section", "figures-section"]) {
        const el = document.getElementById(secId);
        if (el) obs.observe(el);
      }
    }
  }

  async function init() {
    try {
      if (typeof window !== "undefined" && window.__INLINE_DATA__) {
        STATE.data = window.__INLINE_DATA__;
      } else {
        const resp = await fetch("data/explorer_data.json");
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        STATE.data = await resp.json();
      }
      STATE.fullTrueByPid = computeFullTrueByPid(STATE.data.trials);

      STATE.data.features.forEach((f) => STATE.activeFeatures.add(f.index));
      STATE.data.items.forEach((it) => STATE.activeItems.add(it.id));

      // Seed initial baseline reference metrics (< 1 ms) for both scopes; overwritten with exact double-precision on render
      const baseSpecs = [
        ["full53", "full_lopo"],
        ["train41", "train_lopo"],
        ["test12", "heldout_test"],
      ];
      for (const [spKey, field] of baseSpecs) {
        const predMap = {};
        const trueMap = {};
        for (const p of STATE.data.participants) {
          if (p[field]) {
            predMap[p.id] = p[field].blend;
            trueMap[p.id] = STATE.fullTrueByPid[p.id];
          }
        }
        STATE.baselineMetrics[`${spKey}|stroke`] = computeMetrics(predMap, trueMap, CLINICAL_CUTOFF, false);
        STATE.baselineMetrics[`${spKey}|all`] = computeMetrics(predMap, trueMap, CLINICAL_CUTOFF, true);
      }
      STATE.split = "full53";

      wireEvents();
      build3DCards();
      updateAll();
    } catch (err) {
      console.error(err);
      document.getElementById("compute-status").textContent = "Error loading dataset (serve via HTTP or GitHub Pages)";
    }
  }

  // Export testable math engine for automated Node verification
  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      CLINICAL_CUTOFF,
      computeFullTrueByPid,
      fitRidge,
      fitStandardScaler,
      fitBlendFold,
      predictFoldParticipants,
      combineWithCalibration,
      computeMetrics,
    };
  } else {
    init();
  }
})();
