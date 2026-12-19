/* 极简 canvas 折线图：双 Y 轴、对数刻度、悬停读数。不引外部库，离线可用。 */

(function () {
  const PAD = { top: 12, right: 54, bottom: 26, left: 58 };

  // series 默认取 row[key]；带 get(row) 的（例如 lr 要乘自适应系数 d）走自定义取值。
  function val(row, ser) {
    return typeof ser.get === 'function' ? ser.get(row) : row[ser.key];
  }

  function niceTicks(min, max, count) {
    if (!isFinite(min) || !isFinite(max)) return { ticks: [0], lo: 0, hi: 1 };
    if (min === max) {
      const d = Math.abs(min) * 0.1 || 1;
      min -= d; max += d;
    }
    const span = max - min;
    const raw = span / Math.max(1, count);
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / mag;
    let step = mag;
    if (norm >= 7.5) step = mag * 10;
    else if (norm >= 3.5) step = mag * 5;
    else if (norm >= 1.5) step = mag * 2;
    const lo = Math.floor(min / step) * step;
    const hi = Math.ceil(max / step) * step;
    const ticks = [];
    for (let v = lo; v <= hi + step * 0.5; v += step) ticks.push(v);
    return { ticks, lo, hi };
  }

  function logTicks(lo, hi) {
    const ticks = [];
    const a = Math.floor(Math.log10(lo));
    const b = Math.ceil(Math.log10(hi));
    for (let e = a; e <= b; e++) {
      for (const m of [1, 3]) {
        const v = m * Math.pow(10, e);
        if (v >= lo * 0.95 && v <= hi * 1.05) ticks.push(v);
      }
    }
    return ticks.length ? ticks : [lo, hi];
  }

  function fmtTick(v, span) {
    const a = Math.abs(v);
    if (a === 0) return '0';
    if (a >= 1e5 || a < 1e-3) return v.toExponential(1).replace('e+', 'e');
    if (span < 1) return v.toFixed(span < 0.02 ? 4 : span < 0.2 ? 3 : 2);
    if (a >= 1000) return (v / 1000).toFixed(a >= 10000 ? 0 : 1) + 'k';
    return v.toFixed(a < 10 ? 2 : 0);
  }

  class DanluChart {
    constructor(canvas, opts) {
      this.cv = canvas;
      this.ctx = canvas.getContext('2d');
      this.opts = Object.assign({ series: [], xKey: 'step', emptyEl: null, yFormat: null }, opts);
      this.rows = [];
      this.hover = null;
      this.dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      if (typeof ResizeObserver !== 'undefined') {
        this.ro = new ResizeObserver(() => this.draw());
        this.ro.observe(canvas.parentElement || canvas);
      }
      this.xView = null;
      this.drag = null;
      canvas.style.cursor = 'crosshair';
      this._onMove = (e) => this.onMove(e);
      this._onLeave = () => { if (this.drag) return; this.hover = null; this.draw(); };
      this._onWheel = (e) => this.onWheel(e);
      this._onDown = (e) => this.onDown(e);
      this._onUp = () => this.onUp();
      this._onDbl = () => this.resetZoom();
      canvas.addEventListener('mousemove', this._onMove);
      canvas.addEventListener('mouseleave', this._onLeave);
      canvas.addEventListener('dblclick', this._onDbl);
      canvas.addEventListener('wheel', this._onWheel, { passive: false });
      canvas.addEventListener('mousedown', this._onDown);
      window.addEventListener('mouseup', this._onUp);
      this.draw();
    }

    // 历史页每切一次 run 就重建一次图表：不摘监听、不停 ResizeObserver，
    // 旧 canvas 上的监听会一直挂着。定时清理是显式的，别指望 GC。
    destroy() {
      if (this.ro) {
        this.ro.disconnect();
        this.ro = null;
      }
      if (this.cv) {
        this.cv.removeEventListener('mousemove', this._onMove);
        this.cv.removeEventListener('mouseleave', this._onLeave);
        this.cv.removeEventListener('dblclick', this._onDbl);
        this.cv.removeEventListener('wheel', this._onWheel);
        this.cv.removeEventListener('mousedown', this._onDown);
      }
      window.removeEventListener('mouseup', this._onUp);
      this.drag = null;
      this.xView = null;
      this.rows = [];
    }

    setTheme(theme) {
      this.opts.theme = theme;
      this.draw();
    }

    setData(rows) {
      this.rows = Array.isArray(rows) ? rows : [];
      const ref = this.opts.emptyEl;
      if (ref) {
        const el = typeof ref === 'string' ? document.querySelector(ref) : ref;
        if (el) el.hidden = this.rows.length > 0;
      }
      this.draw();
    }

    geometry() {
      const rect = (this.cv.parentElement || this.cv).getBoundingClientRect();
      const w = Math.max(120, Math.floor(rect.width));
      const h = Math.max(90, Math.floor(rect.height));
      if (this.cv.width !== w * this.dpr || this.cv.height !== h * this.dpr) {
        this.cv.width = w * this.dpr;
        this.cv.height = h * this.dpr;
      }
      return { w, h };
    }

    seriesValues(s, tail) {
      const rows = tail > 0 ? this.rows.slice(-tail) : this.rows;
      const out = [];
      for (const r of rows) {
        const v = val(r, s);
        if (typeof v === 'number' && isFinite(v)) out.push(v);
      }
      return out;
    }

    draw() {
      const { w, h } = this.geometry();
      const ctx = this.ctx;
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const rows = this.rows;
      if (!rows.length) return;

      const T = Object.assign({
        grid: 'rgba(255,208,168,0.07)',
        tick: '#736459',
        hover: 'rgba(255,171,110,0.4)',
        tipBg: 'rgba(10,7,5,0.94)',
        tipLine: 'rgba(255,208,168,0.22)',
        tipDim: '#a4948a',
        tipFg: '#f3ebe0',
        font: '"Cascadia Mono", Consolas, monospace',
      }, this.opts.theme || {});

      const hasRight = this.opts.series.some((s) => s.axis === 'r');
      const padRight = hasRight ? PAD.right : 14;
      const x0 = PAD.left, x1 = w - padRight;
      const y0 = PAD.top, y1 = h - PAD.bottom;

      const rng0 = this.xRange(rows);
      if (!rng0) return;
      const xMin = rng0.lo, xMax = rng0.hi;

      const axis = (side) => {
        const series = this.opts.series.filter((s) => (s.axis || 'l') === side);
        const tail = side === 'l' ? Number(this.opts.yWindow) || 0 : 0;
        const vals = [];
        for (const s of series) for (const v of this.seriesValues(s, tail)) vals.push(s.log ? Math.log10(Math.max(v, 1e-12)) : v);
        if (!vals.length) return null;
        // loss 常被开头的尖峰撑开，所以范围取 P2–P98、缩放锚点取中位数，
        // 这样放大时盯着的是数据最密的地方，而不是把主体挤出视野。
        const sorted = vals.slice().sort((a, b) => a - b);
        const pick = (f) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(f * (sorted.length - 1))))];
        const robust = sorted.length >= 20;
        let lo = robust ? pick(0.02) : sorted[0];
        let hi = robust ? pick(0.98) : sorted[sorted.length - 1];
        if (side === 'l') {
          this.lastMedian = pick(0.5);
          this.lastSpread = { lo: sorted[0], hi: sorted[sorted.length - 1] };
        }
        if (hi === lo) { hi = lo + (Math.abs(lo) * 0.1 || 1); lo -= (Math.abs(lo) * 0.1 || 1); }
        const margin = (hi - lo) * 0.08;
        lo -= margin; hi += margin;
        if (!series[0].log) {
          const nice = niceTicks(lo, hi, 4);
          if (side === 'l') this.lastAutoLeft = { lo: nice.lo, hi: nice.hi };
          const k = side === 'l' ? Number(this.opts.yZoom) : NaN;
          const count = (a, b) => vals.reduce((n, v) => n + (v < a || v > b ? 1 : 0), 0);
          if (Number.isFinite(k) && k > 1.01) {
            const c0 = side === 'l' && Number.isFinite(this.lastMedian)
              ? this.lastMedian
              : (nice.lo + nice.hi) / 2;
            const half = (nice.hi - nice.lo) / k / 2;
            const lo2 = c0 - half;
            const hi2 = c0 + half;
            if (side === 'l') this.lastOob = count(lo2, hi2);
            return { lo: lo2, hi: hi2, ticks: niceTicks(lo2, hi2, 4).ticks, log: false };
          }
          if (side === 'l') this.lastOob = count(nice.lo, nice.hi);
          return { lo: nice.lo, hi: nice.hi, ticks: nice.ticks, log: false };
        }
        return { lo, hi, ticks: logTicks(Math.pow(10, lo), Math.pow(10, hi)).map((v) => Math.log10(v)), log: true };
      };

      const left = axis('l');
      const right = axis('r');
      this.lastLeft = left;
      const sx = (v) => x0 + ((v - xMin) / (xMax - xMin)) * (x1 - x0);
      const sy = (v, ax) => {
        if (!ax) return y1;
        const t = (ax.log ? Math.log10(Math.max(v, 1e-12)) : v) - ax.lo;
        return y1 - (t / (ax.hi - ax.lo)) * (y1 - y0);
      };
      // 刻度在对数轴上已经是 log10 空间的值，不能再取一次 log（以前右轴对数刻度因此画不出来）
      const syTick = (t, ax) => (ax ? y1 - ((t - ax.lo) / (ax.hi - ax.lo)) * (y1 - y0) : y1);

      // 网格
      ctx.strokeStyle = T.grid;
      ctx.lineWidth = 1;
      ctx.font = '10px ' + T.font;
      ctx.fillStyle = T.tick;
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'right';
      if (left) {
        const span = left.hi - left.lo;
        for (const t of left.ticks) {
          const y = syTick(t, left);
          if (y < y0 - 1 || y > y1 + 1) continue;
          ctx.beginPath();
          ctx.moveTo(x0, Math.round(y) + 0.5);
          ctx.lineTo(x1, Math.round(y) + 0.5);
          ctx.stroke();
          ctx.fillText(fmtTick(left.log ? Math.pow(10, t) : t, span), x0 - 8, y);
        }
      }
      if (right) {
        ctx.textAlign = 'left';
        for (const t of right.ticks) {
          const y = syTick(t, right);
          if (y < y0 - 1 || y > y1 + 1) continue;
          ctx.fillStyle = T.rightTick || T.tick;
          // 右轴不一定是 log：write 幅度这种线性量以前被按 log 解释，
          // 5.5 会被写成 3.2e5，看着像天文数字。
          ctx.fillText(fmtTick(right.log ? Math.pow(10, t) : t, right.log ? 1 : 0.05), x1 + 8, y);
        }
      }

      // x 轴刻度
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillStyle = T.tick;
      const xSpan = xMax - xMin;
      const xCount = Math.max(2, Math.min(7, Math.floor((x1 - x0) / 120)));
      const xt = niceTicks(xMin, xMax, xCount);
      let lastXLabel = null;
      for (const v of xt.ticks) {
        if (v < xMin - 1e-6 || v > xMax + 1e-6) continue;
        const label = Math.round(v).toLocaleString('en-US');
        if (label === lastXLabel) continue; // 步数区间窄时 1.2/1.5 会被舍成同一个 1
        lastXLabel = label;
        ctx.fillText(label, sx(v), y1 + 8);
      }

      // 数据线
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      // 两点连线与某条水平边界的交点：放大后让线走到边上就停，而不是整段丢掉。
      const cross = (a, b, yTarget) => {
        const dy = b[1] - a[1];
        if (Math.abs(dy) < 1e-9) return [b[0], yTarget];
        const f = (yTarget - a[1]) / dy;
        return [a[0] + (b[0] - a[0]) * f, yTarget];
      };
      for (const s of this.opts.series) {
        const ax = (s.axis || 'l') === 'r' ? right : left;
        if (!ax) continue;
        const base = typeof s.alpha === 'number' ? s.alpha : 1;
        if (s.style === 'dots') {
          // 逐点噪声画成点：连成线会变成一堵竖线墙，把趋势盖掉
          ctx.globalAlpha = base;
          ctx.fillStyle = s.color;
          const rad = s.radius || 1.5;
          for (const r of rows) {
            const xv = Number(r[this.opts.xKey]);
            const yv = val(r, s);
            if (!isFinite(xv) || typeof yv !== 'number' || !isFinite(yv) || (yv <= 0 && s.log)) continue;
            const px = sx(xv);
            const py = sy(yv, ax);
            if (py < y0 || py > y1 || px < x0 || px > x1) continue;
            ctx.beginPath();
            ctx.arc(px, py, rad, 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.globalAlpha = 1;
          continue;
        }
        if (s.style === 'band') {
          // 波动带：loKey / hiKey 两列围成的区域
          const up = [];
          const dn = [];
          for (const r of rows) {
            const xv = Number(r[this.opts.xKey]);
            const lo = Number(r[s.loKey]);
            const hi = Number(r[s.hiKey]);
            if (!isFinite(xv) || !isFinite(lo) || !isFinite(hi)) continue;
            const px = sx(xv);
            if (px < x0 || px > x1) continue;
            up.push([px, Math.min(y1, Math.max(y0, sy(hi, ax)))]);
            dn.push([px, Math.min(y1, Math.max(y0, sy(lo, ax)))]);
          }
          if (up.length > 1) {
            ctx.globalAlpha = base;
            ctx.fillStyle = s.color;
            ctx.beginPath();
            up.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
            for (let k = dn.length - 1; k >= 0; k--) ctx.lineTo(dn[k][0], dn[k][1]);
            ctx.closePath();
            ctx.fill();
            ctx.globalAlpha = 1;
          }
          continue;
        }
        const runs = [];
        let run = null;
        let prev = null;
        for (const r of rows) {
          const xv = Number(r[this.opts.xKey]);
          const yv = val(r, s);
          if (!isFinite(xv) || typeof yv !== 'number' || !isFinite(yv) || (yv <= 0 && s.log)) {
            // 稀疏序列（验证 loss 这种每 N 步才落一个点的）跨过缺失行继续连；
            // 真正的缺数据才断笔。
            if (!s.sparse) { run = null; prev = null; }
            continue;
          }
          const pt = [sx(xv), sy(yv, ax)];
          const out = pt[1] < y0 ? y0 : pt[1] > y1 ? y1 : null;
          if (out === null) {
            if (!run) {
              run = [];
              runs.push(run);
              // 上一笔是从界外冲进来的，先把线接回边界。
              if (prev) run.push(cross(prev, pt, prev[1] < y0 ? y0 : y1));
            }
            run.push(pt);
          } else if (run) {
            // 这一点在界外：把线画到边界为止，然后断开。
            run.push(cross(run[run.length - 1], pt, out));
            run = null;
          }
          prev = pt;
        }
        if (!runs.length) continue;

        ctx.globalAlpha = base;
        ctx.strokeStyle = s.color;
        ctx.lineWidth = s.width || 1.8;
        ctx.setLineDash(Array.isArray(s.dash) ? s.dash : s.dash ? [5, 4] : []);
        for (const rr of runs) {
          if (rr.length === 1) {
            // 只剩孤立点时画个 2px 方块，否则什么都看不见
            ctx.fillStyle = s.color;
            ctx.fillRect(rr[0][0] - 1, rr[0][1] - 1, 2, 2);
            continue;
          }
          ctx.beginPath();
          rr.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
          ctx.stroke();
        }
        ctx.setLineDash([]);

        if (s.fill) {
          const tail = runs[runs.length - 1];
          ctx.beginPath();
          ctx.globalAlpha = base;
          const grd = ctx.createLinearGradient(0, y0, 0, y1);
          grd.addColorStop(0, typeof s.fill === "string" ? s.fill : s.color + "33");
          grd.addColorStop(1, 'rgba(0,0,0,0)');
          tail.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
          ctx.lineTo(tail[tail.length - 1][0], y1);
          ctx.lineTo(tail[0][0], y1);
          ctx.closePath();
          ctx.fillStyle = grd;
          ctx.fill();
        }
        ctx.globalAlpha = 1;
      }

      // 悬停
      if (this.hover != null && this.hover >= 0 && this.hover < rows.length) {
        const r = rows[this.hover];
        const xv = Number(r[this.opts.xKey]);
        const x = sx(xv);
        ctx.strokeStyle = T.hover;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(x, y0);
        ctx.lineTo(x, y1);
        ctx.stroke();
        ctx.setLineDash([]);

        const lines = [`step ${Math.round(xv).toLocaleString('en-US')}`];
        for (const s of this.opts.series) {
          if (s.style === 'band') continue;
          const ax = (s.axis || 'l') === 'r' ? right : left;
          const v = val(r, s);
          if (typeof v !== 'number' || !isFinite(v) || !ax) continue;
          const y = sy(v, ax);
          if (y >= y0 - 2 && y <= y1 + 2) {
            ctx.beginPath();
            ctx.arc(x, y, 3, 0, Math.PI * 2);
            ctx.fillStyle = s.color;
            ctx.fill();
          }
          lines.push(`${s.label} ${fmtTick(v, Math.abs(v) < 1 ? 0.05 : 1)}`);
        }

        ctx.font = '11px ' + T.font;
        const bw = Math.max(...lines.map((t) => ctx.measureText(t).width)) + 18;
        const bh = lines.length * 16 + 10;
        let bx = x + 12;
        if (bx + bw > x1) bx = x - bw - 12;
        const by = Math.min(Math.max(y0 + 4, y0 + 4), y1 - bh);
        ctx.fillStyle = T.tipBg;
        ctx.strokeStyle = T.tipLine;
        ctx.beginPath();
        ctx.roundRect(bx, by, bw, bh, 6);
        ctx.fill();
        ctx.stroke();
        ctx.textAlign = 'left';
        ctx.textBaseline = 'top';
        lines.forEach((t, i) => {
          ctx.fillStyle = i === 0 ? T.tipDim : T.tipFg;
          ctx.fillText(t, bx + 9, by + 6 + i * 16);
        });
      }
    }

    // 纵轴缩放的入口在卡片顶部的滑条（opts.yZoom）。这里只负责双击复位。
    resetZoom() {
      const had = this.opts.yZoom != null || this.xView != null;
      this.opts.yZoom = null;
      this.xView = null;
      if (!had) return;
      this.draw();
      this.cv.dispatchEvent(new CustomEvent('yzoom', { detail: null }));
    }

    // 横轴可视范围：用户缩放 > 调用方给的 xMin/xMax > 数据实际范围。
    // 最后一种就是 ai-toolkit 的手感 —— 只有 5 个点就画满 5 个点，右边不留空白。
    xRange(rows) {
      const list = rows || this.rows;
      const xs = list.map((r) => Number(r[this.opts.xKey])).filter((v) => isFinite(v));
      if (!xs.length) return null;
      const dLo = Math.min(...xs), dHi = Math.max(...xs);
      let lo, hi;
      if (this.xView) { lo = this.xView.lo; hi = this.xView.hi; }
      else if (Number.isFinite(this.opts.xMin)) {
        lo = this.opts.xMin;
        hi = Number.isFinite(this.opts.xMax) ? this.opts.xMax : dHi;
      } else { lo = dLo; hi = dHi; }
      if (!isFinite(lo) || !isFinite(hi)) { lo = dLo; hi = dHi; }
      if (!(hi > lo)) {
        const pad = Math.max(Math.abs(lo) * 0.02, 1);
        lo -= pad;
        hi += pad;
      }
      return { lo, hi, dLo, dHi };
    }

    plotBox() {
      const rect = (this.cv.parentElement || this.cv).getBoundingClientRect();
      const hasRight = this.opts.series.some((s) => s.axis === 'r');
      const x0 = PAD.left;
      const x1 = Math.max(x0 + 20, Math.floor(rect.width) - (hasRight ? PAD.right : 14));
      return { x0, x1 };
    }

    // 滚轮缩放横轴，锚点是鼠标所在的那一刻（与 ai-toolkit 的图表一致）
    onWheel(e) {
      if (!this.rows.length) return;
      const rng = this.xRange(this.rows);
      if (!rng) return;
      e.preventDefault();
      const { x0, x1 } = this.plotBox();
      const rect = this.cv.getBoundingClientRect();
      const t = Math.min(1, Math.max(0, (e.clientX - rect.left - x0) / Math.max(1, x1 - x0)));
      const span = rng.hi - rng.lo;
      const k = e.deltaY < 0 ? 0.78 : 1.28;
      const anchor = rng.lo + t * span;
      let lo = anchor - (anchor - rng.lo) * k;
      let hi = anchor + (rng.hi - anchor) * k;
      const full = rng.dHi - rng.dLo;
      const minSpan = Math.max(4, full / 400);
      if (hi - lo <= minSpan) return;
      const pad = Math.max(full * 0.02, 1);
      lo = Math.max(rng.dLo - pad, lo);
      hi = Math.min(rng.dHi + pad, hi);
      if (!(hi > lo)) return;
      this.xView = { lo, hi };
      this.hover = null;
      this.draw();
      this.cv.dispatchEvent(new CustomEvent('xzoom', { detail: { lo, hi } }));
    }

    onDown(e) {
      if (e.button !== 0 || !this.rows.length) return;
      const rng = this.xRange(this.rows);
      if (!rng) return;
      this.drag = { x: e.clientX, lo: rng.lo, hi: rng.hi, moved: false };
      this.cv.style.cursor = 'grabbing';
    }

    onUp() {
      if (!this.drag) return;
      this.drag = null;
      this.cv.style.cursor = 'crosshair';
    }

    onMove(e) {
      const rect = this.cv.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const rows = this.rows;
      if (!rows.length) return;
      const { x0, x1 } = this.plotBox();
      if (this.drag) {
        const span = this.drag.hi - this.drag.lo;
        const shift = -((e.clientX - this.drag.x) / Math.max(1, x1 - x0)) * span;
        if (Math.abs(e.clientX - this.drag.x) > 2) this.drag.moved = true;
        this.xView = { lo: this.drag.lo + shift, hi: this.drag.hi + shift };
        this.hover = null;
        this.draw();
        this.cv.dispatchEvent(new CustomEvent('xzoom', { detail: this.xView }));
        return;
      }
      const rng = this.xRange(rows);
      if (!rng) return;
      const xMin = rng.lo, xMax = rng.hi;
      if (x < x0 - 4 || x > x1 + 4) { if (this.hover !== null) { this.hover = null; this.draw(); } return; }
      const t = (x - x0) / Math.max(1, x1 - x0);
      const target = xMin + t * (xMax - xMin);
      let best = 0, bestD = Infinity;
      rows.forEach((r, i) => {
        const d = Math.abs(Number(r[this.opts.xKey]) - target);
        if (d < bestD) { bestD = d; best = i; }
      });
      // 空白区（数据还没走到的地方）不吸附，否则压缩横轴后右边全是假点。
      const lastX = Number(rows[rows.length - 1][this.opts.xKey]);
      if (target > lastX + (xMax - xMin) * 0.01) {
        if (this.hover !== null) { this.hover = null; this.draw(); }
        return;
      }
      if (this.hover !== best) { this.hover = best; this.draw(); }
    }
  }

  window.DanluChart = DanluChart;
})();
