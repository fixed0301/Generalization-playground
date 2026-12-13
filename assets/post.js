/* Interactive figures for the generalization post. All model math runs here; the two 3D
   surfaces read data precomputed by tools/precompute.py with the same model definitions. */
{
'use strict';
const C = { test:'#338ced', train:'#e76624', slow:'#00a888', mark:'#e24d8b', gold:'#e3b341', ink:'#ece5da', ink2:'#b1a899', ink3:'#7d7568', grid:'#2a2621', line:'#38322b', panel:'#1b1815' };

/* ---------------- numerics ---------------- */
const rng = seed => { let a = seed >>> 0; return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; };
const gauss = r => { let u = 0; while(u === 0) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); };
const median = a => { const b = [...a].sort((x, y) => x - y), h = b.length >> 1; return b.length % 2 ? b[h] : (b[h - 1] + b[h]) / 2; };
const fmt = v => !isFinite(v) ? '–' : (v >= 1e4 || (v < 1e-3 && v > 0)) ? v.toExponential(1).replace('e+', 'e') : v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toPrecision(2);
const fmtT = t => !isFinite(t) ? '–' : t < 1000 ? String(Math.round(t)) : t.toExponential(1).replace('e+', 'e').replace('.0e', 'e');
function cholSolve(K, n, y, lam){
  let jit = lam + 1e-10;
  for(let at = 0; at < 8; at++, jit *= 10){
    const L = new Float64Array(n * n); let ok = true;
    for(let i = 0; i < n && ok; i++) for(let j = 0; j <= i; j++){
      let s = K[i * n + j] + (i === j ? jit : 0);
      for(let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      if(i === j){ if(s <= 0){ ok = false; break; } L[i * n + i] = Math.sqrt(s); } else L[i * n + j] = s / L[j * n + j];
    }
    if(!ok) continue;
    const z = new Float64Array(n), c = new Float64Array(n);
    for(let i = 0; i < n; i++){ let s = y[i]; for(let k = 0; k < i; k++) s -= L[i * n + k] * z[k]; z[i] = s / L[i * n + i]; }
    for(let i = n - 1; i >= 0; i--){ let s = z[i]; for(let k = i + 1; k < n; k++) s -= L[k * n + i] * c[k]; c[i] = s / L[i * n + i]; }
    return c;
  }
  return new Float64Array(n);
}
function jacobi(Ain, m){ // symmetric eigen-decomposition; V[i*m+k] = component i of eigenvector k
  const A = Float64Array.from(Ain), V = new Float64Array(m * m);
  for(let i = 0; i < m; i++) V[i * m + i] = 1;
  for(let sw = 0; sw < 30; sw++){
    let off = 0, dia = 0; for(let i = 0; i < m; i++){ dia += A[i * m + i] ** 2; for(let j = i + 1; j < m; j++) off += A[i * m + j] ** 2; }
    if(off < 1e-30 * dia + 1e-300) break;
    for(let p = 0; p < m; p++) for(let q = p + 1; q < m; q++){
      const apq = A[p * m + q]; if(Math.abs(apq) < 1e-300) continue;
      const th = (A[q * m + q] - A[p * m + p]) / (2 * apq), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for(let k = 0; k < m; k++){ const a = A[k * m + p], b = A[k * m + q]; A[k * m + p] = c * a - s * b; A[k * m + q] = s * a + c * b; }
      for(let k = 0; k < m; k++){ const a = A[p * m + k], b = A[q * m + k]; A[p * m + k] = c * a - s * b; A[q * m + k] = s * a + c * b; }
      for(let k = 0; k < m; k++){ const a = V[k * m + p], b = V[k * m + q]; V[k * m + p] = c * a - s * b; V[k * m + q] = s * a + c * b; }
    }
  }
  const vals = new Float64Array(m); for(let i = 0; i < m; i++) vals[i] = Math.max(A[i * m + i], 0);
  return { vals, V };
}

/* ---------------- 2D charts ---------------- */
function canvasCtx(cv, h){ const d = Math.min(window.devicePixelRatio || 1, 2), w = cv.clientWidth; cv.width = Math.round(w * d); cv.height = Math.round(h * d); cv.style.height = h + 'px'; const g = cv.getContext('2d'); g.setTransform(d, 0, 0, d, 0, 0); return { g, w, h }; }
const sup = e => String(e).split('').map(ch => '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'['-0123456789'.indexOf(ch)]).join('');
const tickLabel = v => { const e = Math.round(Math.log10(v)); return Math.abs(Math.log10(v) - e) < 1e-9 && (e < 0 || e > 3) ? '10' + sup(e) : String(+v.toPrecision(3)); };
const logTicks = (lo, hi) => { const t = []; for(let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++){ const v = 10 ** e; if(v >= lo * .999 && v <= hi * 1.001) t.push(v); } return t; };
const nearest = (pts, x, log) => { let b = null, bd = Infinity; for(const p of pts){ const d = log ? Math.abs(Math.log(p[0] / x)) : Math.abs(p[0] - x); if(d < bd){ bd = d; b = p; } } return b; };

class Chart {
  constructor(cv, tip, h){ this.cv = cv; this.tip = tip; this.h = h; this.cfg = null; this.hx = null;
    cv.addEventListener('mousemove', e => this.hover(e)); cv.addEventListener('mouseleave', () => { this.hx = null; tip.style.display = 'none'; this.draw(); }); }
  set(cfg){ this.cfg = cfg; this.draw(); }
  draw(){
    const cfg = this.cfg; if(!cfg) return;
    const { g, w, h } = canvasCtx(this.cv, this.h), m = { l: 48, r: 12, t: 10, b: 34 }; this.m = m; this.w = w;
    const [x0, x1] = cfg.xlim, [y0, y1] = cfg.ylim;
    const X = v => m.l + (cfg.xlog ? Math.log(v / x0) / Math.log(x1 / x0) : (v - x0) / (x1 - x0)) * (w - m.l - m.r);
    const Y = v => { const u = Math.min(Math.max(v, y0), y1); return h - m.b - (cfg.ylog ? Math.log(u / y0) / Math.log(y1 / y0) : (u - y0) / (y1 - y0)) * (h - m.t - m.b); };
    this.invX = px => { const f = (px - m.l) / (w - m.l - m.r); return cfg.xlog ? x0 * (x1 / x0) ** f : x0 + f * (x1 - x0); };
    g.font = '11px Inter,system-ui,sans-serif'; g.lineWidth = 1; g.strokeStyle = C.grid; g.fillStyle = C.ink3;
    g.textAlign = 'right'; g.textBaseline = 'middle';
    (cfg.ylog ? logTicks(y0, y1) : cfg.yticks).forEach(v => { const y = Y(v); g.beginPath(); g.moveTo(m.l, y); g.lineTo(w - m.r, y); g.stroke(); g.fillText(cfg.ylog ? tickLabel(v) : String(v), m.l - 6, y); });
    g.textAlign = 'center'; g.textBaseline = 'top';
    (cfg.xticks || logTicks(x0, x1)).forEach(v => { const x = X(v); g.beginPath(); g.moveTo(x, m.t); g.lineTo(x, h - m.b); g.stroke(); g.fillText(cfg.xlog ? tickLabel(v) : String(v), x, h - m.b + 5); });
    g.fillStyle = C.ink2; g.fillText(cfg.xlabel, (m.l + w - m.r) / 2, h - 15);
    g.save(); g.translate(11, (m.t + h - m.b) / 2); g.rotate(-Math.PI / 2); g.textBaseline = 'middle'; g.fillText(cfg.ylabel, 0, 0); g.restore();
    (cfg.hlines || []).forEach(l => { const yy = Y(l.y); g.strokeStyle = C.ink3; g.setLineDash([3, 4]); g.beginPath(); g.moveTo(m.l, yy); g.lineTo(w - m.r, yy); g.stroke(); g.setLineDash([]); if(l.label){ g.fillStyle = C.ink2; g.textAlign = 'right'; g.textBaseline = 'bottom'; g.fillText(l.label, w - m.r - 4, yy - 3); } });
    if(cfg.shade){ const a = X(cfg.shade[0]), b = X(cfg.shade[1]); g.fillStyle = 'rgba(226,77,139,0.12)'; g.fillRect(a, m.t, b - a, h - m.t - m.b); }
    (cfg.vlines || []).forEach(v => { const x = X(v.x); g.strokeStyle = v.color; g.lineWidth = v.width || 1; g.setLineDash(v.dash ? [4, 4] : []); g.beginPath(); g.moveTo(x, m.t); g.lineTo(x, h - m.b); g.stroke(); g.setLineDash([]); g.lineWidth = 1;
      if(v.label){ g.fillStyle = v.color; g.textAlign = v.right ? 'right' : 'left'; g.textBaseline = 'top'; g.fillText(v.label, x + (v.right ? -5 : 5), m.t + 2); } });
    g.save(); g.beginPath(); g.rect(m.l, m.t - 4, w - m.l - m.r, h - m.t - m.b + 8); g.clip();
    cfg.series.forEach(s => { if(s.segColor){ g.lineWidth = s.width || 2.5; g.lineCap = 'round'; for(let k = 1; k < s.pts.length; k++){ const [x0, y0] = s.pts[k - 1], [x1, y1] = s.pts[k]; if(s.gap && x1 - x0 > s.gap) continue; g.strokeStyle = s.segColor(y0, y1); g.beginPath(); g.moveTo(X(x0), Y(y0)); g.lineTo(X(x1), Y(y1)); g.stroke(); } return; }
      g.strokeStyle = s.color; g.lineWidth = s.width || 2; g.setLineDash(s.dash ? [5, 4] : []); g.lineJoin = 'round'; g.beginPath(); let on = false, px = null;
      s.pts.forEach(([x, y]) => { if(!isFinite(y) || (px !== null && s.gap && x - px > s.gap)){ on = false; } const X1 = X(x), Y1 = Y(y); if(isFinite(y)){ on ? g.lineTo(X1, Y1) : g.moveTo(X1, Y1); on = true; } px = x; });
      g.stroke(); g.setLineDash([]); });
    g.restore();
    (cfg.dots || []).forEach(d => { g.fillStyle = d.color; g.strokeStyle = C.panel; g.lineWidth = 2; g.beginPath(); g.arc(X(d.x), Y(d.y), d.r || 5, 0, 7); g.fill(); g.stroke(); g.lineWidth = 1;
      if(d.label){ g.fillStyle = C.ink; g.textAlign = d.right ? 'right' : 'left'; g.textBaseline = 'middle'; g.fillText(d.label, X(d.x) + (d.right ? -10 : 10), Y(d.y) + (d.dy || 0)); } });
    if(this.hx !== null){ const x = X(this.hx); g.strokeStyle = C.ink3; g.setLineDash([2, 3]); g.beginPath(); g.moveTo(x, m.t); g.lineTo(x, h - m.b); g.stroke(); g.setLineDash([]); }
  }
  hover(e){
    const cfg = this.cfg; if(!cfg || !cfg.series[0].pts.length) return; const r = this.cv.getBoundingClientRect(), px = e.clientX - r.left;
    if(px < this.m.l || px > this.w - this.m.r){ this.hx = null; this.tip.style.display = 'none'; this.draw(); return; }
    const xv = this.invX(px), ref = nearest(cfg.series[0].pts, xv, cfg.xlog); if(!ref) return; this.hx = ref[0]; this.draw();
    let html = `<div style="color:${C.ink2}">${cfg.xname} = ${cfg.xfmt ? cfg.xfmt(ref[0]) : ref[0]}</div>`;
    cfg.series.forEach(s => { const p = nearest(s.pts, ref[0], cfg.xlog); if(p) html += `<div><span class="sw" style="background:${s.color}"></span>${s.name}: ${fmt(p[1])}</div>`; });
    this.tip.innerHTML = html; this.tip.style.display = 'block';
    const tw = this.tip.offsetWidth; this.tip.style.left = (px + 14 + tw > this.w ? px - tw - 14 : px + 14) + 'px'; this.tip.style.top = (this.cv.offsetTop + e.clientY - r.top - 10) + 'px';
  }
}

function drawFit(cv, h, xs, ys, pred, opt){
  opt = typeof opt === 'object' && opt ? opt : {};
  const { g, w } = canvasCtx(cv, h), m = { l: 30, r: 8, t: 8, b: 22 };
  const X = x => m.l + x * (w - m.l - m.r), Y = v => h - m.b - (Math.max(-60, Math.min(60, v)) + 3.2) / 6.4 * (h - m.t - m.b);
  g.font = '11px Inter,system-ui,sans-serif'; g.strokeStyle = C.grid; g.fillStyle = C.ink3; g.textAlign = 'right'; g.textBaseline = 'middle';
  [-3, -2, -1, 0, 1, 2, 3].forEach(v => { g.beginPath(); g.moveTo(m.l, Y(v)); g.lineTo(w - m.r, Y(v)); g.stroke(); if(v % 3 === 0) g.fillText(v, m.l - 5, Y(v)); });
  g.textAlign = 'center'; g.textBaseline = 'top'; [0, .5, 1].forEach(v => g.fillText(v, X(v), h - m.b + 5));
  g.save(); g.beginPath(); g.rect(m.l, m.t, w - m.l - m.r, h - m.t - m.b); g.clip();
  if(pred && opt.shade){ // the gap between the model and the true curve is the test error
    g.fillStyle = 'rgba(226,77,139,0.22)'; g.beginPath();
    for(let i = 0; i <= NT; i++){ const v = Y(pred[i % NT]); i ? g.lineTo(X(i / NT), v) : g.moveTo(X(0), v); }
    for(let i = NT; i >= 0; i--) g.lineTo(X(i / NT), Y(YT[i % NT]));
    g.closePath(); g.fill();
  }
  g.strokeStyle = C.ink3; g.lineWidth = 1.5; g.setLineDash([4, 3]); g.beginPath(); for(let i = 0; i <= NT; i++){ const yv = YT[i % NT]; i ? g.lineTo(X(i / NT), Y(yv)) : g.moveTo(X(0), Y(yv)); } g.stroke(); g.setLineDash([]);
  if(pred){ g.strokeStyle = C.test; g.lineWidth = 2.2; g.shadowColor = 'rgba(51,140,237,0.6)'; g.shadowBlur = opt.shade ? 8 : 0; g.beginPath(); for(let i = 0; i <= NT; i++){ const v = Y(pred[i % NT]); i ? g.lineTo(X(i / NT), v) : g.moveTo(X(0), v); } g.stroke(); g.shadowBlur = 0; }
  g.strokeStyle = C.panel; g.lineWidth = 2;
  for(let i = 0; i < xs.length; i++){
    const age = opt.age ? opt.age[i] : 1, col = opt.colors ? opt.colors[i] : C.train;
    if(age < 1){ g.strokeStyle = col; g.globalAlpha = 1 - age; g.lineWidth = 2; g.beginPath(); g.arc(X(xs[i]), Y(ys[i]), 5 + 7 * age, 0, 7); g.stroke(); g.globalAlpha = 1; g.strokeStyle = C.panel; }
    g.fillStyle = col; g.beginPath(); g.arc(X(xs[i]), Y(ys[i]), age < 1 ? 4 + 3 * (1 - age) : 4, 0, 7); g.fill(); g.stroke();
  }
  g.restore();
}

/* ---------------- model 1: Fourier features on [0,1) ----------------
   phi_0 = 1, phi_{2m-1} = cos(2πmx)/m^0.75, phi_{2m} = sin(2πmx)/m^0.75
   target f(x) = Σ_{m=1..60} sin(2πmx + 2.39996m)/m  (no finite p represents it exactly) */
const ALPHA = 0.75, MT = 60, GA = 2.399963229728653, NT = 256, PMAX = 600;
const target = x => { let s = 0; for(let m = 1; m <= MT; m++) s += Math.sin(2 * Math.PI * m * x + GA * m) / m; return s; };
const XT = Array.from({ length: NT }, (_, i) => i / NT), YT = XT.map(target);
const feat = (x, k) => { if(k === 0) return 1; const m = (k + 1) >> 1; return (k % 2 ? Math.cos(2 * Math.PI * m * x) : Math.sin(2 * Math.PI * m * x)) * m ** -ALPHA; };
const FT = Array.from({ length: PMAX }, (_, k) => Float64Array.from(XT, x => feat(x, k)));   // test features, k-major
function stream(seed, nmax){ // fixed sample stream: adding data appends points; noise scales a fixed draw
  const r = rng(seed * 7919 + 17), x = [], f = [], e = [];
  for(let i = 0; i < nmax; i++){ const xi = r(); x.push(xi); f.push(target(xi)); e.push(gauss(r)); }
  return { x, f, e, ys: noise => f.map((v, i) => v + noise * e[i]) };
}
function featMat(xs, P){ const F = []; for(let k = 0; k < P; k++) F.push(Float64Array.from(xs, x => feat(x, k))); return F; } // k-major
const pToSlider = (p, lo, hi) => Math.round(1000 * Math.log(p / lo) / Math.log(hi / lo));
const sliderToP = (v, lo, hi) => Math.round(lo * (hi / lo) ** (v / 1000));
const testMSE = pred => { let s = 0; for(let t = 0; t < NT; t++) s += (pred[t] - YT[t]) ** 2; return s / NT; };

/* ---------- experiment 1: grow p, n = 40 ---------- */
function exp1(){
  const N = 40, NOISE = 0.15, DRAWS = 8, cvF = document.getElementById('w1fit'), sl = document.getElementById('w1p');
  const chart = new Chart(document.getElementById('w1err'), document.getElementById('w1tip'), 280);
  const test = new Float64Array(PMAX + 1), train = new Float64Array(PMAX + 1), pred0 = [], seen = new Uint8Array(PMAX + 1);
  const runs = [];
  for(let d = 0; d < DRAWS; d++){
    const s = stream(11 + d, N), y = s.ys(NOISE), F = featMat(s.x, PMAX), K = new Float64Array(N * N), Kt = new Float64Array(NT * N), te = [], tr = [];
    for(let k = 0; k < PMAX; k++){
      const f = F[k], ft = FT[k];
      for(let i = 0; i < N; i++){ const a = f[i]; for(let j = 0; j < N; j++) K[i * N + j] += a * f[j]; }
      for(let t = 0; t < NT; t++){ const a = ft[t]; for(let j = 0; j < N; j++) Kt[t * N + j] += a * f[j]; }
      const p = k + 1; if(p < 2) continue;
      const c = cholSolve(K, N, y, 0), pr = new Float64Array(NT);
      for(let t = 0; t < NT; t++){ let v = 0; for(let j = 0; j < N; j++) v += Kt[t * N + j] * c[j]; pr[t] = v; }
      let trs = 0; for(let i = 0; i < N; i++){ let v = 0; for(let j = 0; j < N; j++) v += K[i * N + j] * c[j]; trs += (v - y[i]) ** 2; }
      te[p] = testMSE(pr); tr[p] = trs / N; if(d === 0) pred0[p] = pr;
    }
    runs.push({ te, tr, s, y, F });
  }
  for(let p = 2; p <= PMAX; p++){ test[p] = median(runs.map(r => r.te[p])); train[p] = median(runs.map(r => r.tr[p])); }
  const r0 = runs[0]; let last = null;
  function update(){
    const p = sliderToP(+sl.value, 2, PMAX); document.getElementById('w1p-o').textContent = p;
    if(last === null) seen[p] = 1; else for(let q = Math.min(last, p); q <= Math.max(last, p); q++) seen[q] = 1; last = p;
    drawFit(cvF, 280, r0.s.x, r0.y, pred0[p], { shade: true });
    const tp = [], rp = []; for(let q = 2; q <= PMAX; q++) if(seen[q]){ tp.push([q, test[q]]); rp.push([q, Math.max(train[q], 1e-4)]); }
    chart.set({ xlog: true, ylog: true, xlim: [2, PMAX], ylim: [1e-3, 1e6], xticks: [2, 5, 10, 20, 40, 100, 200, 600], xlabel: 'features p', ylabel: 'MSE', xname: 'p',
      series: [{ name: 'test error', color: C.test, pts: tp, gap: 1.5 }, { name: 'train error', color: C.train, dash: true, pts: rp }],
      vlines: [{ x: N, color: C.mark, dash: true, label: 'p = n' }, { x: p, color: '#dfe5ec', width: 1.5 }] });
    // smallest non-zero singular value of the feature matrix for the shown draw
    const K = new Float64Array(N * N); for(let k = 0; k < p; k++){ const f = r0.F[k]; for(let i = 0; i < N; i++){ const a = f[i]; for(let j = 0; j < N; j++) K[i * N + j] += a * f[j]; } }
    const ev = [...jacobi(K, N).vals].sort((a, b) => b - a), smin = Math.sqrt(ev[Math.min(p, N) - 1]);
    const best = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20].reduce((b, q) => test[q] < test[b] ? q : b, 2);
    document.getElementById('w1read').innerHTML = `<span>p = <b>${p}</b>, n = <b>${N}</b></span><span>train error <b>${fmt(train[p])}</b></span><span>test error <b>${fmt(test[p])}</b></span><span>σ<sub>min</sub> <b>${fmt(smin)}</b></span>` + (seen[400] ? `<span>best small model (p = ${best}): <b>${fmt(test[best])}</b> · p = 400: <b>${fmt(test[400])}</b></span>` : '');
  }
  sl.addEventListener('input', update); window.addEventListener('resize', update); update();
}

/* ---------- experiment 2: grow n, p = 60 ---------- */
function exp2(){
  const P = 60, NOISE = 0.15, NMAX = 200, DRAWS = 6, sl = document.getElementById('w2n');
  const chart = new Chart(document.getElementById('w2err'), document.getElementById('w2tip'), 280);
  const FTt = Array.from({ length: NT }, (_, t) => Float64Array.from({ length: P }, (_, k) => FT[k][t])); // test rows
  const test = new Float64Array(NMAX + 1), seen = new Uint8Array(NMAX + 1), pred0 = [], runs = [];
  for(let d = 0; d < DRAWS; d++){
    const s = stream(51 + d, NMAX), y = s.ys(NOISE), R = s.x.map(x => Float64Array.from({ length: P }, (_, k) => feat(x, k)));
    const A = new Float64Array(P * P), b = new Float64Array(P), te = [];
    for(let n = 1; n <= NMAX; n++){
      const f = R[n - 1]; for(let i = 0; i < P; i++){ b[i] += f[i] * y[n - 1]; for(let j = 0; j < P; j++) A[i * P + j] += f[i] * f[j]; }
      if(n < 10) continue;
      let a;
      if(n >= P) a = cholSolve(A, P, b, 0);
      else { const K = new Float64Array(n * n); for(let i = 0; i < n; i++) for(let j = 0; j < n; j++){ let v = 0; for(let k = 0; k < P; k++) v += R[i][k] * R[j][k]; K[i * n + j] = v; }
        const c = cholSolve(K, n, y.slice(0, n), 0); a = new Float64Array(P); for(let i = 0; i < n; i++) for(let k = 0; k < P; k++) a[k] += R[i][k] * c[i]; }
      const pr = new Float64Array(NT); for(let t = 0; t < NT; t++){ let v = 0; for(let k = 0; k < P; k++) v += FTt[t][k] * a[k]; pr[t] = v; }
      te[n] = testMSE(pr); if(d === 0) pred0[n] = pr;
    }
    runs.push({ te, s, y });
  }
  for(let n = 10; n <= NMAX; n++) test[n] = median(runs.map(r => r.te[n]));
  const r0 = runs[0]; let last = null, prevN = null, curN = 10, raf2 = null; const born = new Float64Array(NMAX + 1).fill(-1e9);
  const colOf = i => i < 10 ? C.train : C.gold;   // the first 10 points in orange, every point added after them in yellow
  function drawPts(){ const now = performance.now(), n = curN, age = Array.from({ length: n }, (_, i) => Math.min(1, (now - born[i]) / 450));
    drawFit(document.getElementById('w2fit'), 280, r0.s.x.slice(0, n), r0.y.slice(0, n), pred0[n], { colors: Array.from({ length: n }, (_, i) => colOf(i)), age });
    if(age.some(a => a < 1)){ if(!raf2) raf2 = requestAnimationFrame(() => { raf2 = null; drawPts(); }); } }
  function update(){
    const n = +sl.value; curN = n; document.getElementById('w2n-o').textContent = n;
    if(last === null) seen[n] = 1; else for(let q = Math.min(last, n); q <= Math.max(last, n); q++) seen[q] = 1; last = n;
    const now = performance.now(); if(prevN !== null && n > prevN) for(let q = prevN; q < n; q++) born[q] = now; prevN = n; drawPts();
    const pts = []; for(let q = 10; q <= NMAX; q++) if(seen[q]) pts.push([q, test[q]]);
    chart.set({ xlog: false, ylog: true, xlim: [10, NMAX], ylim: [1e-2, 1e6], xticks: [10, 60, 100, 150, 200], xlabel: 'samples n', ylabel: 'test MSE', xname: 'n',
      series: [{ name: 'test error', color: C.slow, pts, gap: 1.5, width: 3, segColor: (a, b) => b > a ? C.mark : C.slow }], vlines: [{ x: P, color: C.mark, dash: true, label: 'n = p' }, { x: n, color: '#dfe5ec', width: 1.5 }] });
    document.getElementById('w2read').innerHTML = `<span>n = <b>${n}</b>, p = <b>${P}</b></span><span>test error <b>${fmt(test[n])}</b></span>` + (seen[20] && seen[60] ? `<span>n = 20: <b>${fmt(test[20])}</b> · n = 60: <b>${fmt(test[60])}</b>${seen[200] ? ` · n = 200: <b>${fmt(test[200])}</b>` : ''}</span>` : '');
  }
  sl.addEventListener('input', update); window.addEventListener('resize', update); update();
}

/* ---------- section 03: the curve-fitting model trained by gradient descent (n = 40), shared by the game and Fig. 3b ---------- */
const TOY = { N: 40, NOISE: 0.15, ETA: 0.02, cache: {} };   // step size 0.02/λmax: slow enough that the descent is visible
function toyModel(p){
  if(TOY.cache[p]) return TOY.cache[p];
  const N = TOY.N, s0 = TOY.s0 || (TOY.s0 = stream(11, N)), y = TOY.y || (TOY.y = s0.ys(TOY.NOISE)), F = TOY.F || (TOY.F = featMat(s0.x, PMAX));
  const K = new Float64Array(N * N), Kt = new Float64Array(NT * N);
  for(let k = 0; k < p; k++){ const f = F[k], ft = FT[k]; for(let i = 0; i < N; i++){ const a = f[i]; for(let j = 0; j < N; j++) K[i * N + j] += a * f[j]; } for(let t = 0; t < NT; t++){ const a = ft[t]; for(let j = 0; j < N; j++) Kt[t * N + j] += a * f[j]; } }
  const { vals, V } = jacobi(K, N), order = [...vals.keys()].sort((a, b) => vals[b] - vals[a]), lmax = vals[order[0]], eta = TOY.ETA / lmax;
  const shapes = order.map(k => {
    const u = Array.from({ length: N }, (_, i) => V[i * N + k]), lam = vals[k];
    const curve = new Float64Array(NT); for(let q = 0; q < NT; q++){ let v = 0; for(let j = 0; j < N; j++) v += Kt[q * N + j] * u[j]; curve[q] = v / Math.max(lam, 1e-300); }
    let py = 0; for(let i = 0; i < N; i++) py += u[i] * y[i];
    return { lam, u, curve, atPts: Math.max(...u.map(Math.abs)), py, fast: lam > lmax * 1e-3 };   // fast: mostly learned within about 100,000 steps
  });
  const learnedAt = (sh, t) => sh.lam > 1e-300 ? 1 - (1 - eta * sh.lam) ** t : 0;
  const at = t => { // the model after t steps: its curve split into fast and slow parts, and its errors
    const fastC = new Float64Array(NT), slowC = new Float64Array(NT), fastP = new Float64Array(N), slowP = new Float64Array(N);
    shapes.forEach(sh => { const a = learnedAt(sh, t) * sh.py, C1 = sh.fast ? fastC : slowC, P1 = sh.fast ? fastP : slowP;
      if(a === 0) return; for(let q = 0; q < NT; q++) C1[q] += a * sh.curve[q]; for(let i = 0; i < N; i++) P1[i] += a * sh.u[i]; });
    const tot = fastC.map((v, q) => v + slowC[q]); let tr = 0; for(let i = 0; i < N; i++) tr += (fastP[i] + slowP[i] - y[i]) ** 2;
    return { fastC, slowC, tot, fastP, slowP, test: testMSE(tot), train: tr / N };
  };
  const TS = Array.from({ length: 801 }, (_, i) => 10 ** (i / 100)), errs = TS.map(t => { const r = at(t); return { test: r.test, train: r.train }; });
  return TOY.cache[p] = { p, s0, y, shapes, eta, at, learnedAt, TS, errs };
}

function stopGame(){
  const $ = id => document.getElementById(id); if(!$('wgame')) return;
  const T = toyModel(40), M = T.TS.length, test = T.errs.map(e => e.test), train = T.errs.map(e => e.train), TS = T.TS;
  const chart = new Chart($('gcv'), $('gtip'), 280), noiseVar = TOY.NOISE ** 2;
  const bestI = test.reduce((b, v, i) => v < test[b] ? i : b, 0), best = test[bestI], end = test[M - 1];
  let state = 'ready', i = 0, stopI = null, raf = null;
  function draw(){
    const shown = state === 'ready' ? 0 : Math.floor(i), sl = (arr, a, b) => TS.slice(a, b + 1).map((t, k) => [t, arr[a + k]]), series = [], dots = [];
    if(state === 'done'){
      series.push({ name: 'test', color: C.test, width: 2.5, pts: sl(test, 0, stopI) }, { name: 'test after you stopped', color: '#6d6458', width: 2.5, pts: sl(test, stopI, shown) }, { name: 'train', color: C.train, dash: true, pts: sl(train, 0, shown) });
      dots.push({ x: TS[stopI], y: test[stopI], color: '#fff', label: 'you stopped', dy: -14, right: stopI > 560 });
      if(shown >= M - 1) dots.push({ x: TS[bestI], y: best, color: C.gold, label: 'best possible', dy: 16, right: bestI > 560 });
    } else if(state === 'running'){
      series.push({ name: 'test', color: C.test, width: 2.5, pts: sl(test, 0, shown) }, { name: 'train', color: C.train, dash: true, pts: sl(train, 0, shown) });
      dots.push({ x: TS[shown], y: test[shown], color: C.test, r: 4 });
    } else series.push({ name: 'test', color: C.test, pts: [] });
    chart.set({ xlog: true, ylog: false, xlim: [1, 1e8], ylim: [0, 1], yticks: [0, 0.25, 0.5, 0.75, 1], xticks: [1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8], xlabel: 'training steps', ylabel: 'error (MSE)', xname: 'step', xfmt: fmtT,
      series, dots, hlines: [{ y: noiseVar, label: 'noise level' }] });
    const k = state === 'done' ? stopI : shown, r = T.at(TS[k]);
    drawFit($('gfit'), 280, T.s0.x, T.y, state === 'ready' ? null : r.tot);
    $('gstep').textContent = state === 'ready' ? '0' : fmtT(TS[k]); $('gtrain').textContent = state === 'ready' ? '–' : fmt(train[k]); $('gtest').textContent = state === 'ready' ? '–' : fmt(test[k]);
  }
  function verdict(){
    const mine = test[stopI], L = Math.log, score = Math.max(0, Math.min(100, Math.round(100 * best / mine)));
    const why = mine < best * 1.15 ? 'You stopped right at the best moment.' : stopI < bestI ? 'You stopped while test error was still falling.' : train[stopI] < noiseVar ? 'You stopped after train error had dropped below the noise level, so the model had started fitting noise.' : 'You stopped after test error had started to rise.';
    const bar = (name, v, cls) => { const off = v > 1, wpc = Math.min(v, 1) * 100; return `<div class="cbar ${cls}"><span class="nm">${name}</span><span class="tr"><i style="width:${wpc.toFixed(1)}%"></i></span><span class="vl">${fmt(v)}${off ? ' <em>off the chart</em>' : ''}</span></div>`; };
    $('gscore').innerHTML = `<div class="score"><b>${score}</b><span>/ 100 &nbsp;·&nbsp; best possible ÷ yours</span></div>
      <div class="cbars">${bar('best possible', best, 'best')}${bar('you', mine, 'you')}${bar('to the end', end, 'end')}</div>
      <p>${why} <a href="#w3b">See the model you kept, taken apart, below.</a></p>`;
    $('gscore').style.display = ''; $('gbtn').textContent = '↺  Play again'; $('gbtn').className = 'btn bigbtn again'; $('gbtn').style.display = '';
    if(window.__showToy) window.__showToy(stopI);
  }
  function reveal(){ const step = () => { i = Math.min(M - 1, i + 14); draw(); if(i < M - 1) raf = requestAnimationFrame(step); else verdict(); }; raf = requestAnimationFrame(step); }
  function run(){ let t0 = null; const i0 = i; const step = now => { if(state !== 'running') return; if(t0 === null) t0 = now; i = Math.max(0, Math.min(M - 1, i0 + (now - t0) / 1000 * 60)); draw();
    if(i >= M - 1){ stopI = M - 1; state = 'done'; $('ghint').textContent = ''; draw(); verdict(); } else raf = requestAnimationFrame(step); }; raf = requestAnimationFrame(step); }
  $('gbtn').addEventListener('click', () => {
    if(state === 'ready'){ state = 'running'; $('gbtn').textContent = '■  Stop here'; $('gbtn').className = 'btn bigbtn stop'; $('ghint').textContent = 'Training… press Stop when the blue curve looks closest to the dashed one.'; run(); }
    else if(state === 'running'){ cancelAnimationFrame(raf); state = 'done'; stopI = Math.floor(i); $('gbtn').style.display = 'none'; $('ghint').textContent = ''; reveal(); }
    else { cancelAnimationFrame(raf); state = 'ready'; i = 0; stopI = null; $('gscore').style.display = 'none'; $('gbtn').textContent = '▶  Start training'; $('gbtn').className = 'btn bigbtn go'; $('ghint').textContent = 'Press start. The training will run by itself until you stop it.'; draw(); }
  });
  window.addEventListener('resize', draw);
  $('gscore').style.display = 'none'; draw();
}

/* ---------- Fig. 3b: the model at any step, taken apart into fast and slow shapes ---------- */
function spectrumFig(){
  const root = document.getElementById('w3b'); if(!root) return;
  const SHOW = [1, 2, 4, 8, 16, 24, 32, 40], tIn = document.getElementById('sbt'), pIn = document.getElementById('sbp'), tiles = document.getElementById('sbtiles');
  tiles.innerHTML = SHOW.map(k => `<div class="tile"><p>Shape ${k} <em></em></p><canvas data-k="${k}"></canvas><div class="bar"><i></i></div></div>`).join('');
  let tilesFor = null, youI = null;
  function drawTiles(T){
    tiles.querySelectorAll('canvas').forEach(cv => {
      const sh = T.shapes[+cv.dataset.k - 1], { g, w, h } = canvasCtx(cv, 64), sc = 1 / sh.atPts, Y = v => h / 2 - Math.max(-3.2, Math.min(3.2, v * sc)) * (h / 2 - 4) / 3.2;
      g.strokeStyle = C.grid; g.beginPath(); g.moveTo(0, h / 2); g.lineTo(w, h / 2); g.stroke();
      g.strokeStyle = sh.fast ? C.slow : C.mark; g.lineWidth = 1.5; g.beginPath(); for(let q = 0; q <= NT; q++){ const v = Y(sh.curve[q % NT]); q ? g.lineTo(q / NT * w, v) : g.moveTo(0, v); } g.stroke();
      g.fillStyle = C.train; T.s0.x.forEach((x, i) => { g.beginPath(); g.arc(x * w, Y(sh.u[i]), 2, 0, 7); g.fill(); });
      const em = cv.parentElement.querySelector('em'); em.textContent = sh.fast ? 'fast' : 'slow'; em.style.color = sh.fast ? C.slow : C.mark;
    }); tilesFor = T.p;
  }
  function panel(id, curve, color, dots, ref, R){ // one curve against reference points (and optionally the true curve); R: half-height of the y range
    const cv = document.getElementById(id), h = 150, { g, w } = canvasCtx(cv, h), m = { l: 34, r: 8, t: 6, b: 6 };
    const X = x => m.l + x * (w - m.l - m.r), Y = v => h - m.b - (Math.max(-1.1 * R, Math.min(1.1 * R, v)) + R) / (2 * R) * (h - m.t - m.b);
    g.font = '11px Inter,system-ui,sans-serif'; g.strokeStyle = C.grid; g.fillStyle = C.ink3; g.textAlign = 'right'; g.textBaseline = 'middle';
    [-R, 0, R].forEach(v => { g.beginPath(); g.moveTo(m.l, Y(v)); g.lineTo(w - m.r, Y(v)); g.stroke(); g.fillText(v, m.l - 5, Y(v)); });
    g.save(); g.beginPath(); g.rect(m.l, m.t, w - m.l - m.r, h - m.t - m.b); g.clip();
    const line = (arr, col, lw, dash) => { g.strokeStyle = col; g.lineWidth = lw; g.setLineDash(dash || []); g.beginPath(); for(let q = 0; q <= NT; q++){ const v = Y(arr[q % NT]); q ? g.lineTo(X(q / NT), v) : g.moveTo(X(0), v); } g.stroke(); g.setLineDash([]); };
    if(ref) line(ref, C.ink3, 1.5, [4, 3]);
    line(curve, color, 2);
    g.fillStyle = C.train; g.strokeStyle = C.panel; g.lineWidth = 2; dots.x.forEach((x, i) => { g.beginPath(); g.arc(X(x), Y(dots.y[i]), 3.5, 0, 7); g.fill(); g.stroke(); });
    g.restore();
  }
  function draw(){
    const p = +pIn.value ? 400 : 40, T = toyModel(p); if(tilesFor !== p) drawTiles(T);
    const ti = +tIn.value, t = 10 ** (ti / 100), r = T.at(t), x = T.s0.x;
    panel('sbfast', r.fastC, C.slow, { x, y: T.y }, YT, 3);
    panel('sbslow', r.slowC, C.mark, { x, y: T.y.map((v, i) => v - r.fastP[i]) }, null, 0.6);
    tiles.querySelectorAll('.tile').forEach((el, i) => { el.querySelector('i').style.width = (100 * T.learnedAt(T.shapes[SHOW[i] - 1], t)).toFixed(1) + '%'; });
    const yours = youI !== null && p === 40 && ti === youI, ban = document.getElementById('sbnote');
    if(youI === null) ban.innerHTML = 'Play the game above and the model you keep will appear here.';
    else ban.innerHTML = yours ? `<b>This is the model you kept in the game</b>, stopped at step ${fmtT(T.TS[youI])} with test error ${fmt(T.errs[youI].test)}.` : `Showing step ${fmtT(t)}. <button class="btn" id="sbback">Back to your model (step ${fmtT(toyModel(40).TS[youI])})</button>`;
    ban.classList.toggle('mine', yours); const bk = document.getElementById('sbback'); if(bk) bk.onclick = () => window.__showToy(youI);
    const mk = document.getElementById('sbmark'); if(mk){ mk.style.display = youI === null ? 'none' : ''; if(youI !== null) mk.style.left = `calc(${(youI / 800 * 100).toFixed(2)}% + ${(8 - youI / 800 * 16).toFixed(1)}px)`; }
    document.getElementById('sbt-o').textContent = fmtT(t); document.getElementById('sbp-o').textContent = p;
    document.getElementById('sbread').innerHTML = `<span>step <b>${fmtT(t)}</b></span><span>slow shapes <b>${T.shapes.filter(s => !s.fast).length}</b> of 40</span><span>train error <b>${fmt(r.train)}</b></span><span>test error <b>${fmt(r.test)}</b></span>`;
  }
  window.__showToy = i => { youI = i; pIn.value = 0; tIn.value = i; draw(); };
  tIn.addEventListener('input', draw); pIn.addEventListener('input', draw); window.addEventListener('resize', () => { tilesFor = null; draw(); }); draw();
}

/* ---------- Fig. 4a: weight space of a 3-weight model; each training point is a plane of exact fits ---------- */
function planesFig(){
  const el = document.getElementById('planes3d'); if(!el || !window.THREE) return;
  const T = THREE, nIn = document.getElementById('pln'), eIn = document.getElementById('ple');
  // rows of the feature matrix; the third is nearly a mix of the first two, so the planes are close to parallel
  const A = [[1, 0.25, 0.1], [0.15, 1, 0.3], [0.62, 0.72, 0.27], [0.3, -0.4, 1]];
  const wTrue = [0.6, 0.5, 0.4], eps = [0.15, -0.2, 0.35, -0.25];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const solve3 = (M, b) => { // Cramer's rule
    const det = m => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    const D = det(M); return [0, 1, 2].map(c => det(M.map((r, i) => r.map((v, j) => j === c ? b[i] : v))) / D); };
  function solution(n, noise){
    const rows = A.slice(0, n), ys = rows.map((a, i) => dot(a, wTrue) + noise * eps[i]);
    if(n <= 3){ // minimum-norm exact fit: w = Aᵀ (A Aᵀ)⁻¹ y
      const G = rows.map(a => rows.map(b => dot(a, b))); let c;
      if(n === 1) c = [ys[0] / G[0][0]];
      else if(n === 2){ const d = G[0][0] * G[1][1] - G[0][1] * G[1][0]; c = [(G[1][1] * ys[0] - G[0][1] * ys[1]) / d, (G[0][0] * ys[1] - G[1][0] * ys[0]) / d]; }
      else c = solve3(G, ys);
      return { w: [0, 1, 2].map(j => rows.reduce((s, a, i) => s + a[j] * c[i], 0)), ys, exact: true };
    }
    const AtA = [0, 1, 2].map(i => [0, 1, 2].map(j => rows.reduce((s, a) => s + a[i] * a[j], 0))), Aty = [0, 1, 2].map(i => rows.reduce((s, a, k) => s + a[i] * ys[k], 0));
    return { w: solve3(AtA, Aty), ys, exact: false };
  }
  const renderer = new T.WebGLRenderer({ antialias: true, alpha: true }); renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2)); el.prepend(renderer.domElement);
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(35, 1, 0.1, 100);
  const S = 0.9; // world units per weight unit
  const W = v => new T.Vector3(v[0] * S, v[2] * S, -v[1] * S); // weight (w1,w2,w3) → world (x, up, depth)
  const axMat = new T.LineBasicMaterial({ color: 0x5a5146 });
  [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach(d => scene.add(new T.Line(new T.BufferGeometry().setFromPoints([W(d.map(v => -2 * v)), W(d.map(v => 2 * v))]), axMat)));
  const cols = [0x3fb8a9, 0xe3b341, 0xe24d8b, 0x338ced];
  const planes = A.map((a, i) => { const m = new T.Mesh(new T.PlaneGeometry(3.2, 3.2), new T.MeshBasicMaterial({ color: cols[i], transparent: true, opacity: 0.22, side: T.DoubleSide, depthWrite: false })); scene.add(m);
    const edge = new T.LineSegments(new T.EdgesGeometry(m.geometry), new T.LineBasicMaterial({ color: cols[i], transparent: true, opacity: 0.7 })); m.add(edge); return m; });
  const dotMesh = new T.Mesh(new T.SphereGeometry(0.06, 24, 16), new T.MeshBasicMaterial({ color: 0xffffff })); scene.add(dotMesh);
  const origin = new T.Mesh(new T.SphereGeometry(0.035, 16, 12), new T.MeshBasicMaterial({ color: 0x9a9084 })); scene.add(origin);
  const normLine = new T.Line(new T.BufferGeometry(), new T.LineDashedMaterial({ color: 0xffffff, dashSize: 0.06, gapSize: 0.05 })); scene.add(normLine);
  const solLine = new T.Line(new T.BufferGeometry(), new T.LineBasicMaterial({ color: 0xffffff })); scene.add(solLine);
  const labels = []; const lab = (t, p, cls) => { const d = document.createElement('div'); d.className = 'lbl ' + (cls || 'ax'); d.textContent = t; el.appendChild(d); const L = { d, p }; labels.push(L); return L; };
  lab('w₁', W([2.1, 0, 0])); lab('w₂', W([0, 2.1, 0])); lab('w₃', W([0, 0, 2.1])); const solLab = lab('', new T.Vector3(), 'hi');
  let theta = -0.8, phi = 0.38, auto = true, drag = null, raf = null, cur = null, target = null, camR = null, camL = null;
  function place(n, noise){
    const sol = solution(n, noise); target = sol;
    planes.forEach((m, i) => { m.visible = i < n; if(!m.visible) return; const a = A[i], na = Math.hypot(...a), nrm = W(a).normalize();
      // the plane {w : a·w = y}; centre it at the point of the plane closest to the current solution
      const wv = sol.w, off = (dot(a, wv) - sol.ys[i]) / (na * na), c = [wv[0] - off * a[0], wv[1] - off * a[1], wv[2] - off * a[2]];
      m.position.copy(W(c)); m.lookAt(W(c).add(nrm)); });
    if(n === 2){ const d = [A[0][1] * A[1][2] - A[0][2] * A[1][1], A[0][2] * A[1][0] - A[0][0] * A[1][2], A[0][0] * A[1][1] - A[0][1] * A[1][0]], L = Math.hypot(...d) || 1, u = d.map(v => v / L * 2.2);
      solLine.geometry.setFromPoints([W(sol.w.map((v, j) => v - u[j])), W(sol.w.map((v, j) => v + u[j]))]); solLine.visible = true; } else solLine.visible = false;
    const nrmW = Math.hypot(...sol.w);
    document.getElementById('pln-o').textContent = n; document.getElementById('ple-o').textContent = noise.toFixed(2);
    document.getElementById('plread').innerHTML = `<span>${n} training point${n > 1 ? 's' : ''}, 3 weights</span><span>${n < 3 ? 'many exact fits; the smallest is shown' : n === 3 ? 'exactly one exact fit' : 'no exact fit; least squares'}</span><span>size of the weights <b>${nrmW.toFixed(2)}</b></span>`;
    solLab.d.textContent = n < 3 ? 'smallest fit' : n === 3 ? 'only fit' : 'least squares';
    kick();
  }
  function frame(){
    raf = null; const w = el.clientWidth, h = el.clientHeight; if(!w) return;
    renderer.setSize(w, h, false); renderer.domElement.style.width = w + 'px'; renderer.domElement.style.height = h + 'px'; camera.aspect = w / h; camera.updateProjectionMatrix();
    if(auto && !drag) theta += 0.003;
    if(!cur) cur = target.w.slice(); let moving = false; cur = cur.map((v, j) => { const d = target.w[j] - v; if(Math.abs(d) > 1e-4) moving = true; return v + d * 0.18; });
    const pos = W(cur); dotMesh.position.copy(pos); normLine.geometry.setFromPoints([new T.Vector3(0, 0, 0), pos]); normLine.computeLineDistances(); solLab.p = pos.clone().add(new T.Vector3(0, 0.22, 0));
    // keep both the origin and the solution in view
    const len = pos.length(), wantR = (5.6 + 1.5 * len) * Math.max(1, 1.2 / camera.aspect), look = pos.clone().multiplyScalar(0.5);
    camR = camR ? camR + (wantR - camR) * 0.15 : wantR; camL = camL ? camL.lerp(look, 0.15) : look; if(Math.abs(camR - wantR) > 1e-3) moving = true;
    camera.position.set(camL.x + camR * Math.cos(phi) * Math.sin(theta), camL.y + camR * Math.sin(phi), camL.z + camR * Math.cos(phi) * Math.cos(theta)); camera.lookAt(camL);
    renderer.render(scene, camera);
    labels.forEach(L => { const q = L.p.clone().project(camera); L.d.style.left = ((q.x + 1) / 2 * w) + 'px'; L.d.style.top = ((1 - q.y) / 2 * h) + 'px'; L.d.style.display = q.z < 1 ? '' : 'none'; });
    if(auto || moving || drag) raf = requestAnimationFrame(frame);
  }
  const kick = () => { if(!raf) raf = requestAnimationFrame(frame); };
  el.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY, th: theta, ph: phi, touch: e.pointerType === 'touch' }; kick(); });
  window.addEventListener('pointermove', e => { if(!drag) return; theta = drag.th - (e.clientX - drag.x) * 0.008; if(!drag.touch) phi = Math.max(-0.2, Math.min(1.3, drag.ph + (e.clientY - drag.y) * 0.006)); kick(); });
  window.addEventListener('pointerup', () => { drag = null; kick(); });
  new ResizeObserver(kick).observe(el);
  const upd = () => place(+nIn.value, +eIn.value); nIn.addEventListener('input', upd); eIn.addEventListener('input', upd); upd();
}

/* ---------- small looping concept animations ---------- */
function loopCanvas(cv, h, paint){ // repeats forever; draws only while the canvas is on screen
  if(!cv) return; let t0 = null;
  const frame = now => { if(t0 === null) t0 = now; const r = cv.getBoundingClientRect();
    if(r.bottom > 0 && r.top < (window.innerHeight || 800) && r.width > 0){ const { g, w } = canvasCtx(cv, h); paint(g, w, h, (now - t0) / 1000); }
    requestAnimationFrame(frame); };
  requestAnimationFrame(frame);
}
const ease = u => u < 0 ? 0 : u > 1 ? 1 : u * u * (3 - 2 * u);
function cards(){
  // A. a curve is a weighted sum of features
  loopCanvas(document.getElementById('cardA'), 150, (g, w, h, s) => {
    const feats = [x => 1, x => Math.cos(2 * Math.PI * x), x => Math.sin(2 * Math.PI * x), x => Math.cos(4 * Math.PI * x) / 1.68, x => Math.sin(4 * Math.PI * x) / 1.68];
    const wts = [-0.1, 0.35, -0.8, 0.45, 0.3], cols = [C.ink2, C.test, C.slow, C.gold, C.mark], cyc = 7, u = (s % cyc) / cyc;
    const lw = w * 0.42, rx = w * 0.5, rh = h - 16, rowH = rh / feats.length;
    g.font = '11px Inter,system-ui,sans-serif'; g.textBaseline = 'middle';
    feats.forEach((f, k) => { const on = ease(u * 6.5 - k), cy = 8 + rowH * (k + .5);
      g.strokeStyle = cols[k]; g.globalAlpha = 0.35 + 0.65 * on; g.lineWidth = 1.5; g.beginPath();
      for(let i = 0; i <= 60; i++){ const x = i / 60, v = cy - f(x) * rowH * 0.38; i ? g.lineTo(28 + x * (lw - 28), v) : g.moveTo(28, v); } g.stroke(); g.globalAlpha = 1;
      g.fillStyle = C.ink2; g.fillText(`${(wts[k] * on).toFixed(2)}×`, 0, cy); });
    g.strokeStyle = C.grid; g.beginPath(); g.moveTo(rx, 8 + rh / 2); g.lineTo(w, 8 + rh / 2); g.stroke();
    g.fillStyle = C.ink2; g.fillText('sum', rx, 12);
    g.strokeStyle = C.test; g.lineWidth = 2.5; g.beginPath();
    for(let i = 0; i <= 120; i++){ const x = i / 120; let v = 0; feats.forEach((f, k) => v += wts[k] * ease(u * 6.5 - k) * f(x)); const Y = 8 + rh / 2 - v * rh * 0.32; i ? g.lineTo(rx + x * (w - rx), Y) : g.moveTo(rx, Y); } g.stroke();
  });
  // B. after t steps, a component is learned by 1 − (1 − ηλ)^t : large λ fast, small λ slow
  loopCanvas(document.getElementById('cardB'), 150, (g, w, h, s) => {
    const cyc = 8, u = (s % cyc) / cyc, L = 8 * Math.min(1, u * 1.15), t = 10 ** L, lams = [[0.05, 'large λ (fast)', C.slow], [5e-6, 'small λ (slow)', C.mark]];
    const m = { l: 34, r: 10, t: 8, b: 22 }, X = e => m.l + e / 8 * (w - m.l - m.r), Y = v => h - m.b - v * (h - m.t - m.b);
    g.font = '11px Inter,system-ui,sans-serif'; g.strokeStyle = C.grid; g.fillStyle = C.ink3; g.textAlign = 'center'; g.textBaseline = 'top';
    [0, 2, 4, 6, 8].forEach(e => { g.beginPath(); g.moveTo(X(e), m.t); g.lineTo(X(e), h - m.b); g.stroke(); g.fillText(e < 3 ? String(10 ** e) : '10' + sup(e), X(e), h - m.b + 4); });
    g.textAlign = 'right'; g.textBaseline = 'middle'; g.fillText('0', m.l - 5, Y(0)); g.fillText('1', m.l - 5, Y(1));
    lams.forEach(([lam, name, col]) => { g.strokeStyle = col; g.lineWidth = 2; g.beginPath();
      for(let i = 0; i <= 160; i++){ const e = i / 20; if(e > L) break; const v = 1 - (1 - lam) ** (10 ** e); i ? g.lineTo(X(e), Y(v)) : g.moveTo(X(e), Y(v)); } g.stroke();
      const v = 1 - (1 - lam) ** t; g.fillStyle = col; g.beginPath(); g.arc(X(L), Y(v), 4, 0, 7); g.fill();
      g.textAlign = 'left'; g.fillText(name, X(lam > 1e-3 ? 2.3 : 5.6), Y(lam > 1e-3 ? 0.9 : 0.35)); });
  });
  // C. two lines meet where both equations hold; nearly parallel lines move their meeting point far for the same nudge
  loopCanvas(document.getElementById('cardC'), 170, (g, w, h, s) => {
    const nudge = 0.22 * Math.sin(s * 1.6), half = w / 2;
    [[0.9, 'lines at a wide angle'], [0.12, 'nearly parallel lines']].forEach(([ang, label], k) => {
      const ox = k * half, cx = ox + half / 2, cy = h / 2 + 6, S = Math.min(half, h) * 0.3;
      const P = (x, y) => [cx + x * S, cy - y * S];
      g.save(); g.beginPath(); g.rect(ox + 4, 0, half - 8, h); g.clip();
      g.strokeStyle = C.grid; g.beginPath(); g.moveTo(...P(-3, 0)); g.lineTo(...P(3, 0)); g.moveTo(...P(0, -3)); g.lineTo(...P(0, 3)); g.stroke();
      // line 1: y = 0 ; line 2 through (0, nudge) at angle ang:  y = nudge + tan(ang) x
      g.strokeStyle = C.slow; g.lineWidth = 2; g.beginPath(); g.moveTo(...P(-3, 0)); g.lineTo(...P(3, 0)); g.stroke();
      const m2 = Math.tan(ang); g.strokeStyle = C.gold; g.beginPath(); g.moveTo(...P(-3, nudge - 3 * m2)); g.lineTo(...P(3, nudge + 3 * m2)); g.stroke();
      const xi = -nudge / m2, [px, py] = P(Math.max(-2.6, Math.min(2.6, xi)), 0);
      g.fillStyle = '#fff'; g.beginPath(); g.arc(px, py, 5, 0, 7); g.fill(); g.restore();
      g.font = '12px Inter,system-ui,sans-serif'; g.fillStyle = C.ink2; g.textAlign = 'center'; g.textBaseline = 'top'; g.fillText(label, cx, 2);
      g.fillStyle = C.ink3; g.textBaseline = 'bottom'; g.fillText(`solution moves ${Math.abs(xi).toFixed(2)}`, cx, h - 2);
    });
  });
}


/* contents rail: highlight the section being read */
function scrollSpy(){
  const links = [...document.querySelectorAll('.side a')], secs = links.map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);
  if(!secs.length || !('IntersectionObserver' in window)) return;
  const set = id => links.forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#' + id));
  const io = new IntersectionObserver(es => { const vis = es.filter(e => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top); if(vis.length) set(vis[0].target.id); }, { rootMargin: '-20% 0px -70% 0px' });
  secs.forEach(s => io.observe(s));
}

/* play buttons: sweep a slider from its minimum to its maximum */
function playButton(btnId, inputId, ms){
  const b = document.getElementById(btnId), el = document.getElementById(inputId); if(!b || !el) return;
  let raf = null;
  const halt = () => { cancelAnimationFrame(raf); raf = null; b.textContent = '▶ Play'; };
  b.addEventListener('click', () => {
    if(raf){ halt(); return; }
    const lo = +el.min, hi = +el.max; let t0 = null; b.textContent = '❚❚ Pause';
    const step = now => { if(t0 === null) t0 = now; const u = Math.max(0, Math.min(1, (now - t0) / ms)), e = u < .5 ? 2 * u * u : 1 - (-2 * u + 2) ** 2 / 2; el.value = Math.round(lo + (hi - lo) * e); el.dispatchEvent(new Event('input')); if(u < 1) raf = requestAnimationFrame(step); else halt(); };
    raf = requestAnimationFrame(step);
  });
  el.addEventListener('pointerdown', halt);
}

/* ---------------- 3D surfaces ---------------- */
const RAMP = ['#123a73', '#1757ac', '#2370cd', '#338ced', '#6aabf1', '#9dc8f7', '#eaf3fe'].map(h => [1, 3, 5].map(i => parseInt(h.substr(i, 2), 16) / 255));
const rampAt = f => { f = Math.max(0, Math.min(1, f)) * (RAMP.length - 1); const i = Math.min(RAMP.length - 2, Math.floor(f)), u = f - i; return RAMP[i].map((a, k) => a + (RAMP[i + 1][k] - a) * u); };

class Surface {
  // grid nx × ny; z values in [zmin, zmax] (already log10 if wanted). x → screen right, y → depth.
  constructor(el, o){
    this.el = el; this.o = o; this.nx = o.nx; this.ny = o.ny; this.theta = o.theta ?? -0.7; this.phi = o.phi ?? 0.55; this.auto = !!o.auto; this.dirty = true; this.visible = false;
    const T = THREE; this.renderer = new T.WebGLRenderer({ antialias: true, alpha: true }); this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    el.prepend(this.renderer.domElement); this.scene = new T.Scene(); this.camera = new T.PerspectiveCamera(32, 1, 0.1, 100);
    this.scene.add(new T.AmbientLight(0xffffff, 0.62)); const dl = new T.DirectionalLight(0xffffff, 0.75); dl.position.set(1.5, 3, 2); this.scene.add(dl);
    const n = this.nx * this.ny, pos = new Float32Array(n * 3), col = new Float32Array(n * 3), idx = [], lidx = [];
    for(let j = 0; j < this.ny; j++) for(let i = 0; i < this.nx; i++){ const v = j * this.nx + i; pos[v * 3] = -1 + 2 * i / (this.nx - 1); pos[v * 3 + 2] = 0.75 - 1.5 * j / (this.ny - 1); }
    for(let j = 0; j < this.ny - 1; j++) for(let i = 0; i < this.nx - 1; i++){ const a = j * this.nx + i, b = a + 1, c = a + this.nx, d = c + 1; idx.push(a, c, b, b, c, d); }
    for(let j = 0; j < this.ny; j++) for(let i = 0; i < this.nx - 1; i++) if(j % (o.lineEveryY || 2) === 0) lidx.push(j * this.nx + i, j * this.nx + i + 1);
    for(let i = 0; i < this.nx; i++) for(let j = 0; j < this.ny - 1; j++) if(i % (o.lineEveryX || 3) === 0) lidx.push(j * this.nx + i, (j + 1) * this.nx + i);
    this.geo = new T.BufferGeometry(); this.posAttr = new T.BufferAttribute(pos, 3); this.colAttr = new T.BufferAttribute(col, 3);
    this.geo.setAttribute('position', this.posAttr); this.geo.setAttribute('color', this.colAttr); this.geo.setIndex(idx);
    this.scene.add(new T.Mesh(this.geo, new T.MeshLambertMaterial({ vertexColors: true, side: T.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 })));
    const lg = new T.BufferGeometry(); lg.setAttribute('position', this.posAttr); lg.setIndex(lidx);
    this.scene.add(new T.LineSegments(lg, new T.LineBasicMaterial({ color: 0x0b0d10, transparent: true, opacity: 0.35 })));
    // floor frame
    const fr = new T.BufferGeometry().setFromPoints([[-1, 0.75], [1, 0.75], [1, -0.75], [-1, -0.75], [-1, 0.75]].map(([x, z]) => new T.Vector3(x, 0, z)));
    this.scene.add(new T.Line(fr, new T.LineBasicMaterial({ color: 0x4a4339 })));
    const zax = new T.BufferGeometry().setFromPoints([new T.Vector3(-1, 0, -0.75), new T.Vector3(-1, 1, -0.75)]); this.scene.add(new T.Line(zax, new T.LineBasicMaterial({ color: 0x4a4339 })));
    this.hl = new T.Line(new T.BufferGeometry(), new T.LineBasicMaterial({ color: 0xe24d8b, linewidth: 2 })); this.scene.add(this.hl);
    this.labels = []; if(!o.bare) this.mkLabels(); el._surface = this;
    if(o.scrollTilt) window.addEventListener('scroll', () => { const f = Math.min(1, window.scrollY / Math.max(1, el.clientHeight)); this.phi = o.phi + f * 0.5; this.dirty = true; this.loop(); }, { passive: true });
    // interaction
    let drag = null;
    el.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY, th: this.theta, ph: this.phi, touch: e.pointerType === 'touch' }; this.auto = false; this.visible = true; this.loop(); });
    window.addEventListener('pointermove', e => { if(!drag) return; this.theta = drag.th - (e.clientX - drag.x) * 0.008; if(!drag.touch) this.phi = Math.max(0.08, Math.min(1.35, drag.ph + (e.clientY - drag.y) * 0.006)); this.dirty = true; this.loop(); });
    window.addEventListener('pointerup', () => { if(drag && o.auto){ this.auto = true; this.loop(); } drag = null; });
    new ResizeObserver(() => { this.dirty = true; this.loop(); }).observe(el);
    if('IntersectionObserver' in window) new IntersectionObserver(es => { this.visible = es[0].isIntersecting; if(this.visible) this.loop(); }).observe(el); else { this.visible = true; this.loop(); }
  }
  mkLabels(){
    const add = (cls, text, p) => { const d = document.createElement('div'); d.className = 'lbl ' + cls; d.textContent = text; this.el.appendChild(d); this.labels.push({ d, p: new THREE.Vector3(...p) }); };
    const o = this.o;
    (o.xTicks || []).forEach(t => add('', t.t, [-1 + 2 * t.f, 0, 0.88]));
    (o.yTicks || []).forEach(t => add('', t.t, [1.12, 0, 0.75 - 1.5 * t.f]));
    (o.zTicks || []).forEach(t => add('', t.t, [-1.08, (t.v - o.zmin) / (o.zmax - o.zmin), -0.75]));
    add('ax', o.xLabel, [0, 0, 1.08]); add('ax', o.yLabel, [1.15, 0, -1.0]); add('ax', o.zLabel, [-1, 1.1, -0.75]);
    if(o.hlLabel){ const d = document.createElement('div'); d.className = 'lbl hi'; d.textContent = o.hlLabel; this.el.appendChild(d); this.hlLbl = { d, p: new THREE.Vector3() }; }
  }
  setZ(fn){ // fn(i, j) → z
    const o = this.o, pos = this.posAttr.array, col = this.colAttr.array;
    for(let j = 0; j < this.ny; j++) for(let i = 0; i < this.nx; i++){ const v = j * this.nx + i, z = Math.max(o.zmin, Math.min(o.zmax, fn(i, j))), f = (z - o.zmin) / (o.zmax - o.zmin); pos[v * 3 + 1] = f; const c = rampAt(f); col[v * 3] = c[0]; col[v * 3 + 1] = c[1]; col[v * 3 + 2] = c[2]; }
    this.posAttr.needsUpdate = true; this.colAttr.needsUpdate = true; this.geo.computeVertexNormals(); this.geo.computeBoundingSphere(); this.dirty = true; if(this.visible) this.loop();
  }
  setHighlight(pts){ // [[fx (0..1), fy (0..1), zValue]]
    const o = this.o; const v = pts.map(([fx, fy, z]) => new THREE.Vector3(-1 + 2 * fx, (Math.max(o.zmin, Math.min(o.zmax, z)) - o.zmin) / (o.zmax - o.zmin) + 0.012, 0.75 - 1.5 * fy));
    this.hl.geometry.setFromPoints(v); if(this.hlLbl && v.length) this.hlLbl.p.copy(v[v.length - 1]).add(new THREE.Vector3(0, 0.08, 0)); this.dirty = true; if(this.visible) this.loop();
  }
  loop(){ if(this.raf) return; const step = () => { this.raf = null; if(!this.visible) return; if(this.auto){ this.theta += 0.0025; this.dirty = true; } if(this.dirty) this.render(); if(this.auto || this.dirty) this.raf = requestAnimationFrame(step); }; this.raf = requestAnimationFrame(step); }
  render(){
    const w = this.el.clientWidth, h = this.el.clientHeight; if(!w || !h) return; this.dirty = false;
    this.renderer.setSize(w, h, false); this.renderer.domElement.style.width = w + 'px'; this.renderer.domElement.style.height = h + 'px';
    this.camera.aspect = w / h; const r = (this.o.dist || 4.4) * Math.max(1, 1.3 / this.camera.aspect); this.camera.updateProjectionMatrix();
    this.camera.position.set(r * Math.cos(this.phi) * Math.sin(this.theta), 0.35 + r * Math.sin(this.phi), r * Math.cos(this.phi) * Math.cos(this.theta)); this.camera.lookAt(this.camera.aspect > 1.1 ? (this.o.lookX || 0) : 0, 0.3, 0);
    this.renderer.render(this.scene, this.camera);
    const put = L => { const q = L.p.clone().project(this.camera); L.d.style.left = ((q.x + 1) / 2 * w) + 'px'; L.d.style.top = ((1 - q.y) / 2 * h) + 'px'; L.d.style.display = q.z < 1 ? '' : 'none'; };
    this.labels.forEach(put); if(this.hlLbl) put(this.hlLbl);
  }
}

/* landscape: test error over (p, n) for noise × λ, interpolated between precomputed grids */
function landscape(el, o){
  const L = window.LAND, ps = L.ps, ns = L.ns, nx = ps.length, ny = ns.length;
  const fx = p => { for(let j = 0; j < nx - 1; j++) if(p >= ps[j] && p <= ps[j + 1]) return (j + Math.log(p / ps[j]) / Math.log(ps[j + 1] / ps[j])) / (nx - 1); return null; };
  const s = new Surface(el, { nx, ny, zmin: -1.6, zmax: 3, auto: o.auto, theta: o.theta, phi: o.phi, lineEveryX: 3, lineEveryY: 2, hlLabel: 'p = n',
    xLabel: 'features p', yLabel: 'samples n', zLabel: 'test error',
    xTicks: [2, 10, 50, 200, 600].map(p => ({ f: fx(p), t: String(p) })), yTicks: [10, 60, 120].map(n => ({ f: (n - 10) / 110, t: String(n) })),
    zTicks: [{ v: -1, t: '0.1' }, { v: 1, t: '10' }, { v: 3, t: '1000+' }] });
  const lg = L.grids.map(a => a.map(b => b.map(r => r.map(v => Math.log10(Math.max(v, 1e-6))))));
  s.set = (noise, lamIdx) => {
    const a = Math.min(noise / 0.1, L.noises.length - 1.0001), ai = Math.floor(a), au = a - ai, b = Math.min(lamIdx, L.lams.length - 1.0001), bi = Math.floor(b), bu = b - bi;
    const z = (i, j) => (1 - au) * ((1 - bu) * lg[ai][bi][j][i] + bu * lg[ai][bi + 1][j][i]) + au * ((1 - bu) * lg[ai + 1][bi][j][i] + bu * lg[ai + 1][bi + 1][j][i]);
    s.setZ(z);
    const line = []; ns.forEach((n, j) => { const f = fx(n); if(f === null) return; const ii = f * (nx - 1), i0 = Math.min(nx - 2, Math.floor(ii)), u = ii - i0; line.push([f, j / (ny - 1), (1 - u) * z(i0, j) + u * z(i0 + 1, j)]); });
    s.setHighlight(line);
  };
  return s;
}

function initLandscapes(){
  if(!window.THREE || !window.LAND) return;
    const s = landscape(document.getElementById('land3d'), { auto: false, theta: -0.6, phi: 0.55 });
  const nIn = document.getElementById('w4noise'), lIn = document.getElementById('w4lam');
  const upd = () => { const noise = +nIn.value, li = +lIn.value; document.getElementById('w4noise-o').textContent = noise.toFixed(2);
    const L = window.LAND.lams, i = Math.floor(Math.min(li, 6.999)), u = li - i, lam = li === 0 ? 0 : i === 0 ? L[1] * u : Math.exp((1 - u) * Math.log(L[i]) + u * Math.log(L[i + 1]));
    document.getElementById('w4lam-o').textContent = lam === 0 ? '0' : lam.toExponential(0).replace('e', 'e'); s.set(noise, li); };
  nIn.addEventListener('input', upd); lIn.addEventListener('input', upd); upd();
}

/* ---------------- real data: handwritten digits (assets/data-real.js, made by tools/real_digits.py) ---------------- */
const b64 = str => Uint8Array.from(atob(str), ch => ch.charCodeAt(0));
function initHero(){
  if(!window.THREE || !window.REAL) return;
  const R = window.REAL, ps = R.ps2, ns = R.ns2, nx = ps.length, ny = ns.length, G = R.grids['0.0'];
  const el = document.getElementById('hero3d');
  const s = new Surface(el, { nx, ny, zmin: 0, zmax: 70, auto: true, theta: -0.75, phi: 0.42, bare: true, scrollTilt: true, dist: 3.9, lookX: -0.35, lineEveryX: 2, lineEveryY: 1 });
  s.setZ((i, j) => G[j][i]);
  const fx = p => { for(let j = 0; j < nx - 1; j++) if(p >= ps[j] && p <= ps[j + 1]) return (j + Math.log(p / ps[j]) / Math.log(ps[j + 1] / ps[j])) / (nx - 1); return null; };
  const line = []; ns.forEach((n, j) => { const f = fx(n); if(f === null) return; const ii = f * (nx - 1), i0 = Math.min(nx - 2, Math.floor(ii)), u = ii - i0; line.push([f, j / (ny - 1), (1 - u) * G[j][i0] + u * G[j][i0 + 1]]); });
  s.setHighlight(line);
}
function realExp(){
  const R = window.REAL; if(!R) return;
  const key = z => z === 0 ? '0.0' : String(z);
  const ps = R.ps1, NTE = R.ntest, labels = b64(R.labels), imgs = b64(R.imgs), preds = {}; R.noises.forEach(z => preds[key(z)] = b64(R.preds[key(z)]));
  const pIn = document.getElementById('rp'), nIn = document.getElementById('rnoise'), cv = document.getElementById('rgrid');
  const chart = new Chart(document.getElementById('rcurve'), document.getElementById('rtip'), 260);
  const seen = {}; R.noises.forEach(z => seen[key(z)] = new Uint8Array(ps.length)); let last = {};
  function grid(k, z){
    const w = cv.parentElement.clientWidth - 16, tile = w < 520 ? 2 : 3, cell = 8 * tile + 2, cols = Math.max(10, Math.floor(w / cell)), rows = Math.ceil(NTE / cols), W = cols * 9, H = rows * 9;
    const off = document.createElement('canvas'); off.width = W; off.height = H; const g = off.getContext('2d'), im = g.createImageData(W, H), P = preds[z];
    let wrong = 0;
    for(let i = 0; i < NTE; i++){
      const bad = P[k * NTE + i] !== labels[i]; if(bad) wrong++;
      const ox = (i % cols) * 9, oy = Math.floor(i / cols) * 9, c = bad ? [226, 77, 139] : [205, 198, 186];
      for(let py = 0; py < 8; py++) for(let px = 0; px < 8; px++){ const v = imgs[i * 64 + py * 8 + px] / 16, o = ((oy + py) * W + ox + px) * 4; im.data[o] = c[0] * v + 24 * (1 - v); im.data[o + 1] = c[1] * v + 22 * (1 - v); im.data[o + 2] = c[2] * v + 20 * (1 - v); im.data[o + 3] = 255; }
    }
    g.putImageData(im, 0, 0);
    const d = Math.min(window.devicePixelRatio || 1, 2), CW = cols * cell, CH = rows * cell; cv.width = CW * d; cv.height = CH * d; cv.style.height = CH + 'px'; cv.style.width = CW + 'px';
    const c2 = cv.getContext('2d'); c2.setTransform(d, 0, 0, d, 0, 0); c2.imageSmoothingEnabled = false; c2.fillStyle = '#131110'; c2.fillRect(0, 0, CW, CH);
    c2.drawImage(off, 0, 0, W, H, 0, 0, cols * 9 * cell / 9, rows * 9 * cell / 9);
    return wrong / NTE * 100;
  }
  function update(){
    const v = +pIn.value, target = 10 * 400 ** (v / 1000);
    let k = 0; ps.forEach((p, i) => { if(Math.abs(Math.log(p / target)) < Math.abs(Math.log(ps[k] / target))) k = i; });
    const z = [0, 0.1, 0.2, 0.3][+nIn.value], kz = key(z), sn = seen[kz];
    if(last[kz] === undefined) sn[k] = 1; else for(let q = Math.min(last[kz], k); q <= Math.max(last[kz], k); q++) sn[q] = 1; last[kz] = k;
    document.getElementById('rp-o').textContent = ps[k]; document.getElementById('rnoise-o').textContent = Math.round(z * 100) + '%';
    const e1 = grid(k, kz), cur = R.curves[kz], tr = R.train[kz];
    const pts = [], tpts = []; ps.forEach((p, i) => { if(sn[i]){ pts.push([p, cur[i]]); tpts.push([p, tr[i]]); } });
    chart.set({ xlog: true, ylog: false, xlim: [10, 4000], ylim: [0, 100], yticks: [0, 25, 50, 75, 100], xticks: [10, 30, 100, 400, 1000, 4000], xlabel: 'hidden units p', ylabel: 'error %', xname: 'p',
      series: [{ name: 'test error', color: C.test, pts, gap: 1e9 }, { name: 'train error', color: C.train, dash: true, pts: tpts }], vlines: [{ x: 400, color: C.mark, dash: true, label: 'p = n' }, { x: ps[k], color: '#dfe5ec', width: 1.5 }] });
    document.getElementById('rread').innerHTML = `<span>p = <b>${ps[k]}</b>, n = <b>400</b>, label noise <b>${Math.round(z * 100)}%</b></span><span>this network misclassifies <b>${e1.toFixed(1)}%</b> of test digits</span><span>median of 5 networks <b>${cur[k].toFixed(1)}%</b></span><span>train error <b>${tr[k].toFixed(1)}%</b></span>`;
  }
pIn.addEventListener('input', update); nIn.addEventListener('input', update); window.addEventListener('resize', update); update();
}

const safe = f => { try { f(); } catch(e){ console.error(e); } };
const start = () => { safe(initHero); safe(exp1); safe(exp2); safe(realExp); safe(spectrumFig); safe(stopGame); safe(cards); safe(scrollSpy); safe(() => playButton('rplay', 'rp', 10000)); safe(() => playButton('plplay', 'pln', 6000)); safe(planesFig); safe(() => playButton('sbplay', 'sbt', 12000)); safe(() => playButton('w3play', 'w3t', 12000)); safe(() => playButton('w1play', 'w1p', 9000)); safe(() => playButton('w2play', 'w2n', 9000)); };
document.readyState === 'loading' ? document.addEventListener('DOMContentLoaded', start) : start();
}
