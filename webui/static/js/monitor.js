/* 丹炉 · 监控视图（只读）
 *
 * 算法整段移植自旧 webui/static/monitor.js：lossSeries / lrSeries / lrEff / decorate /
 * lossShapeStats / lossShapeVerdict / streamSeries / renderStream / renderProgress /
 * renderSpec / renderGpu / renderSamples / pullLog / renderLog / squashBar(TQDM) /
 * renderPhase / poll / announceFail 的判据一个字都没重推，只把 DOM 构建换成 App.el、
 * 取色换成 App.cssVar、路由与请求换成 App.*。
 *
 * 唯一的行为改动：把旧的 <input type=checkbox> 开关换成 role=switch 按钮（与参数页同一套
 * 组件），并给 failBox 的两个按钮补上真事件（旧版是死按钮）。
 */
(function () {
  'use strict';

  var App = window.App;
  if (!App) return;
  var el = App.el;
  var $ = function (id) { return document.getElementById(id); };

  var S = {
    lrAdapt: null,
    rel: '',
    cfg: null,
    metrics: [],
    samples: [],
    sampleSig: '',
    lbList: [],
    lbIdx: 0,
    logOff: 0,
    sampleOn: true,
    timer: 0,
    gpuTimer: 0,
    runsTimer: 0,
    total: 0,
    live: false,
    smooth: 0.98,
    fade: 0.7,
    yZoom: 1,
    yWindow: 0,
    hasVal: false,
    alertCur: '',
    alertSeen: '',
    pollFails: 0,
    activeRel: '',
    failShown: false,
    gen: 0,
    prog: null,
    gpu: null,
    perStep: NaN,
    active: false,
    hasTaskEma: false,
    logText: '',
    logMode: 'all',
    logPause: false,
    seriesOff: {}
  };

  var lossChart = null;
  var lrChart = null;
  var gradChart = null;
  var streamChart = null;

  var CHART_FONT = '"Cascadia Mono", Consolas, monospace';

  function cssVar(name, fallback) {
    var v = App.cssVar(name);
    return v || fallback;
  }

  function chartTheme() {
    return {
      grid: cssVar('--chart-grid', '#eae5da'),
      tick: cssVar('--chart-tick', '#8a8374'),
      hover: cssVar('--chart-hover', '#b0482c'),
      tipBg: cssVar('--chart-tip-bg', '#ffffff'),
      tipLine: cssVar('--chart-tip-line', '#cdc7b9'),
      tipDim: cssVar('--chart-tip-dim', '#857f70'),
      tipFg: cssVar('--chart-tip-fg', '#1d1b17'),
      font: CHART_FONT
    };
  }

  /* ============================================================ 序列定义 */

  function lossSeries() {
    var arr = [
      { key: 'loss', label: '每步 loss', style: 'dots', radius: 1.5, color: cssVar('--chart-loss', '#b0482c'), alpha: Math.min(1, 0.25 + 0.75 * S.fade) },
      { key: '_band', label: '波动带 P10–P90', style: 'band', loKey: '_p10', hiKey: '_p90', color: cssVar('--chart-loss', '#b0482c'), alpha: 0.14 },
      { key: '_ema', label: '趋势', color: cssVar('--chart-ema', '#a8a08e'), width: 2.2, alpha: 1, keepAlpha: true }
    ];
    // 插件自己算的 task_ema（α=0.05）比这里滑条推算的更贴真实趋势
    if (S.hasTaskEma) {
      arr.push({
        key: 'task_ema', label: '训练端 EMA', color: cssVar('--accent', '#b0482c'),
        width: 1.6, alpha: 0.9, keepAlpha: true, sparse: false
      });
    }
    // 验证 loss 只落在 VALIDATE_EVERY 那几行，其余行没这个键，chart.js 会断开不画
    if (S.hasVal) {
      arr.push({
        key: 'val_loss', label: '验证', color: cssVar('--chart-val', '#7b5ea7'),
        width: 2, dash: [3, 3], alpha: 1, keepAlpha: true, sparse: true
      });
    }
    return arr.filter(function (s) { return !S.seriesOff[s.key]; });
  }

  function lrEff(row) {
    var lr = Number(row.lr);
    if (!isFinite(lr)) return NaN;
    var d = Number(row.opt_d);
    return isFinite(d) && d > 0 ? lr * d : lr;
  }

  function lrSeries() {
    var adapt = S.metrics.some(function (m) { return isFinite(Number(m.opt_d)) && Number(m.opt_d) > 0; });
    return [
      {
        key: 'lr', label: adapt ? '实际步长 lr×d' : 'lr',
        color: cssVar('--chart-lr', '#8a5a00'), width: 1.8, axis: 'l',
        get: adapt ? lrEff : undefined
      }
    ];
  }

  // 梯度范数单画一张：原始值很吵，配一条 EMA 才看得出趋势
  function gradSeries() {
    var c = cssVar('--chart-grad', '#3d6b8e');
    return [
      { key: 'grad_norm', label: 'grad_norm', color: c, width: 1.1, dash: [3, 3], alpha: 0.4, log: true },
      { key: '_gema', label: '趋势 EMA', color: c, width: 2, alpha: 1, keepAlpha: true, log: true }
    ];
  }

  function fmtLr(v) {
    if (!isFinite(v) || v === 0) return '—';
    return v.toExponential(2);
  }

  function fmtNum(v, digits) {
    if (!isFinite(v)) return '—';
    return v.toFixed(digits === undefined ? 4 : digits);
  }

  function fmtDur(sec) {
    if (!isFinite(sec) || sec <= 0) return '—';
    if (sec < 60) return Math.round(sec) + ' 秒';
    if (sec < 3600) return Math.round(sec / 60) + ' 分';
    var h = Math.floor(sec / 3600);
    var m = Math.round((sec % 3600) / 60);
    return h + ' 时 ' + m + ' 分';
  }

  function fmtSignedPct(v, digits) {
    if (!isFinite(v)) return '—';
    return (v > 0 ? '+' : '') + v.toFixed(digits || 2) + '%';
  }

  /* ============================================================ 中断弹窗 */

  function announceFail(d, lastStep) {
    var act = d.activity || {};
    var total = S.total;
    var NL = String.fromCharCode(10);
    var tail = ($('logView').textContent || '').split(NL).slice(-14).join(NL).trim();
    var title = '训练中途退出了';
    var why;
    if (act.stopped) {
      title = '训练已按你的要求停止';
      why = '停在 ' + lastStep + (total ? ' / ' + total : '') + ' 步，已保存的 checkpoint 都在。';
    } else if (d.failure) {
      why = d.failure;
    } else if (act.exit_code != null) {
      why = '进程退出码 ' + act.exit_code + '，日志里没有明确的报错行。';
    } else {
      why = '进程已经不在了，日志里没有留下明确的报错。';
    }
    $('failTitle').textContent = title;
    $('failWhy').textContent = why;
    var pre = $('failTail');
    pre.textContent = act.stopped ? '' : tail;
    pre.hidden = !!act.stopped || !tail;
    // 用户自己点的停止：状态已经变成「已停」了，再弹一层「训练中断」只会让人以为出事了。
    if (!act.stopped) {
      var box = $('failBox');
      if (box && !box.open && typeof box.showModal === 'function') box.showModal();
      document.title = '训练中断 · 丹炉';
    }
    if (document.hidden && 'Notification' in window && Notification.permission === 'granted') {
      try { new Notification(title, { body: why }); } catch (e) { /* 权限/环境不给就算了 */ }
    }
  }

  // 停止按钮永远停「后端说正在跑的那条」。下拉框选中的可能是一条历史 run，
  // 拿它当 rel 去停，后端只能回「没有进程句柄」——那不是用户想要的结果。
  // 切 run / 状态变化时立刻问一次「哪条在跑」，别让按钮在首次轮询回来前灰着。
  var stopBusy = false, stopAt = 0;
  function refreshStop() {
    if (document.hidden) return;
    if (stopBusy) return;
    var now = Date.now();
    if (now - stopAt < 1500) return;
    stopAt = now;
    stopBusy = true;
    App.api('/api/queue', { timeout: 15000 }).then(function (q) {
      S.activeRel = (q && q.active) || '';
      stopBusy = false;
      syncStop();
    }).catch(function () { stopBusy = false; });
  }

  function syncStop() {
    var btn = $('monStopBtn');
    if (!btn) return;
    var liveRel = S.activeRel || (S.live ? S.rel : '');
    btn.disabled = !liveRel;
    btn.dataset.rel = liveRel || '';
    btn.title = liveRel
      ? '停掉 ' + liveRel + '（和参数页那个按钮是同一个动作）'
      : '现在没有正在跑的训练';
  }

  function setStatus(live, text, state) {
    S.live = !!live;
    App.setStatus(live ? 'run' : (state === 'error' ? 'offline' : 'idle'), text || (live ? '训练中' : '空闲'));
    syncStop();
    var box = $('runStatus');
    if (box) {
      box.dataset.state = state || (live ? 'live' : 'idle');
      App.clear(box);
      box.appendChild(el('i'));
      box.appendChild(el('span', { text: text || (live ? '训练中' : '空闲') }));
    }
  }

  /* ============================================================ 图表偏好 */

  var CHART_PREF = 'danlu.chart.v1';

  function loadChartPref() {
    var v = App.store.get(CHART_PREF, null);
    if (!v || typeof v !== 'object') return;
    if (typeof v.smooth === 'number' && isFinite(v.smooth)) S.smooth = Math.min(0.995, Math.max(0.8, v.smooth));
    if (typeof v.fade === 'number' && isFinite(v.fade)) S.fade = Math.min(1, Math.max(0.15, v.fade));
    if (typeof v.yZoom === 'number' && isFinite(v.yZoom)) S.yZoom = Math.min(8, Math.max(1, v.yZoom));
    if (typeof v.yWindow === 'number' && isFinite(v.yWindow)) S.yWindow = Math.max(0, v.yWindow);
    if (v.seriesOff && typeof v.seriesOff === 'object') {
      S.seriesOff = {};
      Object.keys(v.seriesOff).forEach(function (k) { if (v.seriesOff[k]) S.seriesOff[k] = true; });
    }
  }

  function saveChartPref() {
    App.store.set(CHART_PREF, {
      smooth: S.smooth, fade: S.fade, yZoom: S.yZoom, yWindow: S.yWindow, seriesOff: S.seriesOff
    });
  }

  function updateLossSub(rows) {
    var sub = $('lossSub');
    if (!sub) return;
    var shown = ['loss', '_band', '_ema'].concat(S.hasTaskEma ? ['task_ema'] : [], S.hasVal ? ['val_loss'] : []);
    if (shown.every(function (k) { return S.seriesOff[k]; })) {
      sub.textContent = '所有线都被图例关掉了 —— 点上面的图例恢复';
      return;
    }
    var scope = S.yWindow > 0 ? '最后 ' + S.yWindow + ' 步 · ' : '';
    // 用户自己缩过横轴时，把可见的步数区间说出来，不然看不出自己缩到哪了
    var xv = lossChart && lossChart.xView;
    if (xv) {
      sub.textContent = '横轴 ' + Math.round(xv.lo) + '–' + Math.round(xv.hi) + ' 步 · ' +
        '滚轮缩放 / 拖拽平移 / 双击复位';
      return;
    }
    var oob = lossChart && isFinite(lossChart.lastOob) ? lossChart.lastOob : 0;
    var ax = lossChart && lossChart.opts && lossChart.opts.yZoom != null ? lossChart.lastLeft : null;
    if (ax) {
      // 放大时把「有多少点被裁掉」说出来，免得用户以为曲线没了
      var cut = oob > 0 ? ' · 视野外 ' + oob + ' 点' : '';
      sub.textContent = scope + '纵轴 ' + ax.lo.toFixed(3) + '–' + ax.hi.toFixed(3) + ' · ' +
        S.yZoom.toFixed(1) + '×' + cut + '（拖右上「纵轴」滑条，双击图表复位）';
      return;
    }
    var every = rows && rows.length > 1 ? Number(rows[1].step) - Number(rows[0].step) : 1;
    var density = every > 1 ? '每 ' + every + ' 步一个点' : '每步一个点';
    sub.textContent = scope + density + ' · 纵轴自动' + (oob > 0 ? '（' + oob + ' 点超出视野）' : '');
  }

  // 纵轴范围：全部，或只看最近 N 步（纵轴随之自动贴合当前波动）
  function syncYWindow() {
    var sel = $('yWindowSel');
    if (sel) sel.value = String(S.yWindow);
    if (lossChart) {
      lossChart.opts.yWindow = S.yWindow > 0 ? S.yWindow : null;
      lossChart.xView = null;
      renderMetrics();
    } else {
      updateLossSub(S.metrics);
    }
  }

  // 纵轴缩放：1× = 自动全范围，倍数越大窗口越窄，始终围绕曲线中心收
  function syncYZoom() {
    var r = $('yZoomRange');
    if (r) r.value = String(S.yZoom);
    if (lossChart) {
      lossChart.opts.yZoom = S.yZoom > 1.01 ? S.yZoom : null;
      lossChart.draw();
    }
    refreshYZoomLabel();
  }

  function refreshYZoomLabel() {
    var v = $('yZoomVal');
    if (v) v.textContent = S.yZoom.toFixed(1) + '×';
    updateLossSub(S.metrics);
  }

  function updateLossLabels(rows) {
    updateLossSub(rows);
    var et = $('lgEmaTxt');
    if (et) et.textContent = '趋势 ' + S.smooth.toFixed(3);
    var lt = $('lgLossTxt');
    if (lt) lt.textContent = '每步 loss 点 ' + Math.round(S.fade * 100) + '%';
    var sv = $('smoothVal');
    if (sv) sv.textContent = S.smooth.toFixed(3);
    var fv = $('fadeVal');
    if (fv) fv.textContent = Math.round(S.fade * 100) + '%';
    var dot = $('lgLossDot');
    if (dot) dot.style.opacity = String(S.fade);
  }

  function toggleSeries(key) {
    if (!key) return;
    if (S.seriesOff[key]) delete S.seriesOff[key];
    else S.seriesOff[key] = true;
    syncLegend();
    if (lossChart) lossChart.opts.series = lossSeries();
    decorate(S.metrics, S.smooth);
    renderMetrics();
    saveChartPref();
  }

  // 图例的按下态与曲线一致；全关掉时给一句提示，免得以为图坏了
  function syncLegend() {
    var items = document.querySelectorAll('.chart-legend [data-key]');
    for (var i = 0; i < items.length; i++) {
      var k = items[i].getAttribute('data-key');
      items[i].setAttribute('aria-pressed', S.seriesOff[k] ? 'false' : 'true');
    }
  }

  function resetCharts() {
    S.yZoom = 1;
    var r = $('yZoomRange');
    if (r) r.value = '1';
    if (lossChart) {
      lossChart.opts.yZoom = null;
      lossChart.xView = null;
    }
    if (lrChart) lrChart.xView = null;
    if (gradChart) gradChart.xView = null;
    refreshYZoomLabel();
    renderMetrics();
    saveChartPref();
  }

  function applyChartPrefs() {
    var sr = $('smoothRange');
    var fr = $('fadeRange');
    if (sr) sr.value = String(S.smooth);
    if (fr) fr.value = String(S.fade);
    if (lossChart) lossChart.opts.series = lossSeries();
    decorate(S.metrics, S.smooth);
    renderMetrics();
  }

  function decorate(rows, alpha) {
    var ema = null;
    var gema = null;
    var a = Math.min(0.995, Math.max(0.5, Number(alpha) || 0.98));
    var W = 12;
    for (var i = 0; i < rows.length; i++) {
      var r = rows[i];
      if (isFinite(r.loss)) {
        ema = ema === null ? r.loss : ema * a + r.loss * (1 - a);
      }
      r._ema = ema;
      var g = Number(r.grad_norm);
      if (isFinite(g) && g > 0) gema = gema === null ? g : gema * 0.9 + g * 0.1;
      r._gema = gema;
      // 波动带：前后各 12 个点里 loss 的 P10–P90
      var lo = Math.max(0, i - W);
      var hi = Math.min(rows.length - 1, i + W);
      var win = [];
      for (var k = lo; k <= hi; k++) {
        var v = Number(rows[k].loss);
        if (isFinite(v)) win.push(v);
      }
      if (win.length >= 3) {
        win.sort(function (x, y) { return x - y; });
        r._p10 = win[Math.floor((win.length - 1) * 0.1)];
        r._p90 = win[Math.floor((win.length - 1) * 0.9)];
      } else {
        r._p10 = NaN;
        r._p90 = NaN;
      }
    }
    return rows;
  }

  /* ========================================================== loss 形态判定 */

  // 把曲线形状翻译成几个能直接读的数：斜率用最小二乘（不是首尾差），
  // 波动用分位数（不是标准差）—— 后者对离群尖刺太敏感。
  function lossShapeStats(rows) {
    var pts = rows
      .map(function (r) { return [Number(r.step), Number(r.loss)]; })
      .filter(function (p) { return isFinite(p[0]) && isFinite(p[1]); });
    var n = pts.length;
    if (n < 5) return null;

    var sx = 0; var sy = 0;
    for (var i = 0; i < n; i++) { sx += pts[i][0]; sy += pts[i][1]; }
    var mx = sx / n;
    var my = sy / n;
    var sxx = 0; var sxy = 0; var syy = 0;
    for (var j = 0; j < n; j++) {
      var dx = pts[j][0] - mx;
      var dy = pts[j][1] - my;
      sxx += dx * dx;
      sxy += dx * dy;
      syy += dy * dy;
    }
    var slope = sxx > 0 ? sxy / sxx : 0;
    // 拟合度：这条直线能解释多少方差。低就意味着「看到的趋势其实是抖动」。
    var r2 = sxx > 0 && syy > 0 ? (sxy * sxy) / (sxx * syy) : 0;

    var ys = pts.map(function (p) { return p[1]; }).sort(function (a, b) { return a - b; });
    var q = function (f) { return ys[Math.min(ys.length - 1, Math.max(0, Math.round(f * (ys.length - 1))))]; };
    var med = q(0.5);
    var spread = med ? ((q(0.9) - q(0.1)) / med) * 100 : 0;

    var bi = 0;
    pts.forEach(function (p, k) { if (p[1] < pts[bi][1]) bi = k; });
    var best = pts[bi][1];
    var last = pts[n - 1][1];
    var drawdown = best ? ((last - best) / best) * 100 : 0;

    // 每 100 步的变化量，按窗口均值归一 —— 不同量级的 loss 可以横着比
    var per100 = my ? ((slope * 100) / my) * 100 : 0;

    // 前后两半的中位数比，而不是首尾差：一个尖刺就能把首尾差拉出几十个百分点
    var tail = pts.slice(-10);
    var recent = NaN;
    if (tail.length >= 4) {
      var half = Math.floor(tail.length / 2);
      var medOf = function (arr) {
        var v = arr.map(function (p) { return p[1]; }).sort(function (a, b) { return a - b; });
        return v[Math.floor(v.length / 2)];
      };
      var a0 = medOf(tail.slice(0, half));
      var a1 = medOf(tail.slice(tail.length - half));
      if (a0) recent = ((a1 - a0) / a0) * 100;
    }

    return { n: n, per100: per100, recent: recent, spread: spread, drawdown: drawdown, r2: r2 * 100, bestStep: pts[bi][0] };
  }

  function lossShapeVerdict(s) {
    if (!s) return { text: '样本不足', tone: 'dim' };
    var a = Math.abs(s.per100);
    var dir = a < 0.25 ? 0 : s.per100 < 0 ? -1 : 1;
    // 拟合度低说明这条斜率解释不了多少方差：方向还能报，但得说清它不可靠
    var weak = s.r2 < 15;
    if (!dir) {
      return s.spread > 25
        ? { text: '剧烈震荡', tone: 'warn' }
        : { text: '走平', tone: 'dim' };
    }
    if (weak) {
      return dir < 0
        ? { text: '震荡下行', tone: 'ok' }
        : { text: '震荡上行', tone: 'bad' };
    }
    if (dir < 0) {
      return a >= 1 ? { text: '明显下降', tone: 'ok' } : { text: '缓慢下降', tone: 'ok' };
    }
    return a >= 1 ? { text: '明显上升', tone: 'bad' } : { text: '缓慢上升', tone: 'warn' };
  }

  function renderLossShape(rows) {
    var shape = $('shShape');
    if (!shape) return;
    var s = lossShapeStats(rows);
    var v = lossShapeVerdict(s);
    shape.textContent = v.text;
    shape.dataset.tone = v.tone;

    var put = function (id, text, tone) {
      var n = $(id);
      if (!n) return;
      n.textContent = text;
      n.dataset.tone = tone || '';
    };

    if (!s) {
      ['shSlope', 'shRecent', 'shSpread', 'shDraw', 'shBest', 'shR2'].forEach(function (id) { put(id, '—'); });
      return;
    }
    put('shSlope', fmtSignedPct(s.per100));
    put('shRecent', fmtSignedPct(s.recent), s.recent > 0.5 ? 'bad' : s.recent < -0.5 ? 'ok' : '');
    put('shSpread', s.spread.toFixed(0) + '%', s.spread > 25 ? 'warn' : '');
    put('shDraw',
      s.drawdown > 0.05 ? s.drawdown.toFixed(1) + '%' : '最优',
      s.drawdown > 8 ? 'bad' : s.drawdown > 3 ? 'warn' : 'ok');
    put('shBest', s.bestStep + ' 步');
    put('shR2', s.r2.toFixed(0) + '%', s.r2 < 20 ? 'warn' : '');
  }

  /* ============================================================ 读数 */

  function renderMetrics() {
    var rows = S.metrics;
    var total = Number(S.total || (S.cfg && S.cfg.STEPS) || 0);
    var last = rows.length ? rows[rows.length - 1] : null;
    var step = last ? Number(last.step) || 0 : 0;

    if ($('mStep')) $('mStep').textContent = String(step);
    if ($('mTotal')) $('mTotal').textContent = '/ ' + (total || 0);
    if (!lossChart || !lrChart) return;

    decorate(rows, S.smooth);
    updateLossLabels(rows);
    // 有没有 task_ema 决定「趋势」那两条线怎么配，得在 setData 之前定下来
    var hasTask = rows.some(function (r) { return isFinite(Number(r.task_ema)); });
    if (hasTask !== S.hasTaskEma) {
      S.hasTaskEma = hasTask;
      lossChart.opts.series = lossSeries();
      var box = $('lgTaskEma');
      if (box) box.hidden = !hasTask;
    }
    // 形态判定跟着图的窗口走，和眼睛看到的是同一段数据
    renderLossShape(S.yWindow > 0 ? rows.slice(-S.yWindow) : rows);

    if (last && isFinite(last.loss)) {
      $('mLoss').textContent = fmtNum(last.loss);
      var te = Number(last.task_ema);
      $('mLossEma').textContent = isFinite(te)
        ? 'ema ' + fmtNum(te)
        : isFinite(last._ema) ? 'ema ' + fmtNum(last._ema) : 'ema —';
    } else {
      $('mLoss').textContent = '—';
      $('mLossEma').textContent = 'ema —';
    }

    if (last && isFinite(last.lr)) {
      var dLast = Number(last.opt_d);
      var adaptNow = isFinite(dLast) && dLast > 0;
      $('mLr').textContent = fmtLr(adaptNow ? Number(last.lr) * dLast : last.lr);
      var sched = S.cfg && S.cfg.SCHEDULE;
      var mode = sched && sched.mode ? sched.mode : '—';
      var warm = sched && sched.warmup ? ' · warmup ' + sched.warmup : '';
      $('mLrNote').textContent = adaptNow
        ? 'lr ' + fmtLr(Number(last.lr)) + ' × d ' + dLast.toExponential(2)
        : mode + warm;
    } else {
      $('mLr').textContent = '—';
      $('mLrNote').textContent = '—';
    }

    var metricEvery = (S.cfg && S.cfg.METRICS_EVERY) || (S.cfg && S.cfg.LOG_EVERY) || 10;
    var speedNote = metricEvery > 1 ? '每 ' + metricEvery + ' 步记一行' : '按每步计时';
    var perStep = NaN;
    if (rows.length >= 3) {
      var tail = rows.slice(-12);
      var a0 = tail[0];
      var b0 = tail[tail.length - 1];
      var ds = Number(b0.step) - Number(a0.step);
      var dt = Number(b0.time) - Number(a0.time);
      if (ds > 0 && dt > 0) perStep = dt / ds;
    }
    S.perStep = perStep;
    if (isFinite(perStep)) {
      $('mSpeed').textContent = perStep.toFixed(2) + ' 秒/步';
      $('mSpeedNote').textContent = speedNote;
      var left = total ? Math.max(0, total - step) : 0;
      $('mEta').textContent = total ? (left === 0 ? '0 秒' : fmtDur(left * perStep)) : '—';
      $('mEtaNote').textContent = total && left === 0 ? '已完成' : (S.live ? '按当前速度估算' : '已停止');
    } else {
      $('mSpeed').textContent = '—';
      $('mSpeedNote').textContent = speedNote;
      var finished = total > 0 && step >= total;
      $('mEta').textContent = finished ? '0' : '—';
      $('mEtaNote').textContent = finished ? '已完成' : S.live ? '等第二行指标' : '—';
    }

    // 横轴贴着数据走：只有 5 步就画满 5 步，右侧不留空白（ai-toolkit 的手感）。
    // 想要更大的范围，用滚轮/拖拽在图上自己拉，或者选上面的「范围」。
    var lastStep = rows.length ? Number(rows[rows.length - 1].step) || 0 : 0;
    var firstStep = rows.length ? Number(rows[0].step) || 0 : 0;
    var trimmed = S.yWindow > 0 && rows.length > S.yWindow;
    var head = trimmed ? Number(rows[rows.length - S.yWindow].step) || 0 : firstStep;
    var tailStep = lastStep;
    lossChart.opts.xMin = head;
    lossChart.opts.xMax = tailStep;
    lrChart.opts.xMin = head;
    lrChart.opts.xMax = tailStep;
    if (gradChart) {
      gradChart.opts.xMin = head;
      gradChart.opts.xMax = tailStep;
    }
    lossChart.setData(rows);
    // 数据到了才知道这个 run 有没有自适应系数 d；有就把 lr 曲线换成「实际步长 lr×d」
    var adapt = rows.some(function (r) { return isFinite(Number(r.opt_d)) && Number(r.opt_d) > 0; });
    if (adapt !== S.lrAdapt) {
      S.lrAdapt = adapt;
      lrChart.opts.series = lrSeries();
      if ($('lgLrText')) $('lgLrText').textContent = adapt ? '实际步长 lr×d' : 'lr';
    }
    lrChart.setData(rows);
    if (gradChart) gradChart.setData(rows);
    renderStream(rows);
    refreshYZoomLabel();
    renderProgress(step, total);
  }

  /* ========================================================== 残差流卡片 */

  // 三个数一起看：集中度（share）、幅度（norm）、时间表（tau/weight）。
  // 光看 share 降了会骗人 —— 「把 write 幅度压小」也能让 share 掉。
  var STREAM_KEYS = ['write_share', 'write_share_max', 'write_norm', 'write_tau', 'write_w', 'grad_ratio', 'write_hinge'];

  function streamSeries(rows) {
    // 只挂真的有数的线：整个 run 都没落盘的指标会把右轴拉到无意义的量级
    var has = function (key) {
      return (rows || []).some(function (r) { return isFinite(Number(r[key])); });
    };
    var out = [
      { key: 'write_share', label: '集中度', color: cssVar('--chart-loss', '#b0482c'), width: 1.6, alpha: 1, keepAlpha: true }
    ];
    if (has('write_share_max')) {
      out.push({ key: 'write_share_max', label: '最高 writer', color: cssVar('--chart-ema', '#a8a08e'), width: 1.2, dash: [4, 3], alpha: 0.85, keepAlpha: true, axis: 'r' });
    }
    if (has('write_norm')) {
      out.push({ key: 'write_norm', label: 'write 幅度', color: cssVar('--chart-grad', '#3d6b8e'), width: 1.2, dash: [2, 4], alpha: 0.9, keepAlpha: true, axis: 'r' });
    }
    return out;
  }

  function firstLast(rows, key) {
    var a = NaN;
    var b = NaN;
    for (var i = 0; i < rows.length; i++) {
      var v = Number(rows[i][key]);
      if (!isFinite(v)) continue;
      if (!isFinite(a)) a = v;
      b = v;
    }
    return [a, b];
  }

  function pctChange(a, b) {
    if (!isFinite(a) || !isFinite(b) || a === 0) return '—';
    var d = ((b - a) / Math.abs(a)) * 100;
    return (d > 0 ? '+' : '') + d.toFixed(0) + '%';
  }

  function renderStream(rows) {
    if (!streamChart) return;
    var has = rows.some(function (r) {
      return STREAM_KEYS.some(function (k) { return isFinite(Number(r[k])); });
    });
    var card = $('streamCard');
    if (card) card.hidden = false;
    var empty = $('streamEmpty');
    if (empty) empty.hidden = has;
    if (!has) {
      streamChart.setData([]);
      var chip0 = $('streamChip');
      if (chip0) { chip0.textContent = '没开'; chip0.dataset.tone = 'dim'; }
      var diag0 = $('streamDiag');
      if (diag0) diag0.hidden = true;
      ['stShare', 'stMax', 'stNorm', 'stTau', 'stRatio'].forEach(function (id) {
        var n = $(id);
        if (n) n.textContent = '—';
      });
      return;
    }

    var last = rows[rows.length - 1];
    var num = function (k) { return Number(last[k]); };
    var sl = firstLast(rows, 'write_share');
    var s0 = sl[0]; var s1 = sl[1];
    var nl = firstLast(rows, 'write_norm');
    var n0 = nl[0]; var n1 = nl[1];
    var share = num('write_share');
    var smax = num('write_share_max');
    var norm = num('write_norm');
    var tau = num('write_tau');
    var w = num('write_w');
    var ratio = num('grad_ratio');

    $('stShare').textContent = isFinite(share) ? share.toFixed(3) : '—';
    $('stShareNote').textContent = isFinite(s0) ? '起点 ' + s0.toFixed(3) + ' · ' + pctChange(s0, s1) : '相对首行';
    $('stMax').textContent = isFinite(smax) ? smax.toFixed(3) : '—';
    $('stMaxNote').textContent = isFinite(smax) && smax > 0.99 ? 'block0 压不动（结构性）' : '最集中的那个 writer';
    $('stNorm').textContent = isFinite(norm) ? norm.toFixed(2) : '—';
    $('stNormNote').textContent = isFinite(n0) ? n0.toFixed(2) + ' → ' + norm.toFixed(2) + '（' + pctChange(n0, n1) + '）' : '相对首行';
    $('stTau').textContent = isFinite(tau) ? tau.toFixed(3) : '—';
    $('stTauNote').textContent = isFinite(w) ? 'weight ' + w.toFixed(3) : '权重未记录';
    $('stRatio').textContent = isFinite(ratio) ? ratio.toFixed(2) + '×' : '—';
    $('stRatioNote').textContent = isFinite(ratio)
      ? (ratio > 1 ? '比 task 还强' : ratio > 0.3 ? '偏强' : '正常档')
      : '开 probe 才有';

    // 每条线有没有数会随 run 变（旧 run 没有 write_*），跟着数据重建一次
    streamChart.opts.series = streamSeries(rows);
    streamChart.setData(rows);
    var lgMax = $('lgStreamMax');
    if (lgMax) lgMax.hidden = !rows.some(function (r) { return isFinite(Number(r.write_share_max)); });
    var lgNorm = $('lgStreamNorm');
    if (lgNorm) lgNorm.hidden = !rows.some(function (r) { return isFinite(Number(r.write_norm)); });

    // 判定：按「谁在起作用」排序，只报最要紧的那条
    var diag = $('streamDiag');
    var chip = $('streamChip');
    var text = '';
    var tone = 'ok';
    var dShare = isFinite(s0) && isFinite(s1) ? Math.abs((s1 - s0) / s0) * 100 : NaN;
    var dNorm = isFinite(n0) && isFinite(n1) ? Math.abs((n1 - n0) / n0) * 100 : NaN;

    if (isFinite(tau) && tau > 0.999 && rows.length > 5) {
      tone = 'warn';
      text = '<b>τ 还在 1.0：这一步没有梯度。</b>τ 是从 1 线性降到 target 的，时间表没落地（常见原因：total_steps 传的是配置文件里的 4000，而实际只跑几百步）就等于没开这项。';
    } else if (isFinite(ratio) && ratio > 1) {
      tone = 'warn';
      text = '<b>write 的梯度是 task 的 ' + ratio.toFixed(1) + ' 倍。</b>这个档位已经压过任务本身，中段最容易把构图带偏 —— 降 weight 或者把 anneal 拉长。';
    } else if (isFinite(dNorm) && isFinite(dShare) && dNorm > dShare * 1.15 && dNorm > 8) {
      tone = 'warn';
      text = '<b>幅度降了 ' + dNorm.toFixed(0) + '%，集中度只降 ' + dShare.toFixed(0) + '%。</b>说明相当一部分效果是「把 write 压小」，不是把通道摊平。这条会直接吃画风强度：出图偏灰、笔触变薄时先怀疑这里。';
    } else if (isFinite(smax) && smax > 0.99) {
      tone = 'ok';
      text = '<b>集中度在降（' + pctChange(s0, s1) + '），最高 writer 卡在 ' + smax.toFixed(3) + '。</b>那是 block 0 的 attention，残差流刚起步、任何惩罚都碰不到它 —— 这是结构性的，设计里已经把它跳过了。';
    } else if (isFinite(share) && share < 0.55) {
      tone = 'ok';
      text = '<b>已经压到目标附近（' + share.toFixed(3) + '）。</b>再往下加 weight 的边际收益很小（实测 0.25→0.5 只再降 0.014），该停手看画了。';
    } else if (isFinite(dShare) && dShare > 3) {
      tone = 'ok';
      text = '<b>集中度在降（' + pctChange(s0, s1) + '），幅度 ' + pctChange(n0, n1) + '。</b>两者同向但幅度没有超前，属于正常压通道。';
    } else {
      tone = 'dim';
      text = '数据还太少，看不出方向。跑过一两百步再看。';
    }

    if (diag) {
      // 这里的文案带 <b>，是本地常量拼出来的（不含外部输入）
      diag.innerHTML = text;
      diag.dataset.tone = tone;
      diag.hidden = false;
    }
    if (chip) {
      var on = isFinite(share) && isFinite(s0);
      chip.textContent = on ? '集中度 ' + share.toFixed(2) : '观测中';
      chip.dataset.tone = tone === 'dim' ? 'dim' : tone;
    }
  }

  /* ================================================== 进度长条与规格方框 */

  function renderProgress(step, total) {
    var pct = total ? Math.max(0, Math.min(100, (step / total) * 100)) : 0;
    var bar = $('progBar');
    if (!bar) return;
    bar.style.width = pct + '%';
    if (bar.parentElement) bar.parentElement.setAttribute('aria-valuenow', String(Math.round(pct)));

    $('progPct').textContent = !total ? '—' : pct <= 0 ? '0%' : pct >= 99.95 ? '100%' : pct.toFixed(1) + '%';
    $('progStep').textContent = total ? step + ' / ' + total + ' 步' : S.rel ? step + ' 步' : '没有训练记录';

    var done = total > 0 && step >= total;
    var eta = $('mEta').textContent;
    if (done) {
      $('progEta').textContent = '已完成';
    } else if (!eta || eta === '—') {
      $('progEta').textContent = S.live ? '还在估速' : '';
    } else {
      $('progEta').textContent = '剩余 ' + eta;
    }
  }

  function tailPath(p, depth) {
    if (!p) return '—';
    var parts = String(p).replace(/[\\/]+$/, '').split(/[\\/]+/).filter(Boolean);
    return parts.slice(-(depth || 2)).join('/') || String(p);
  }

  function renderSpec() {
    var cfg = S.cfg || {};
    var algo = String(cfg.ALGO || '').toLowerCase();
    var dim = Number(cfg.DIM) || 0;
    var factor = Number(cfg.ALGO_KWARGS && cfg.ALGO_KWARGS.factor) || 0;
    var rank = algo === 'lokr' && factor ? factor : dim;

    $('spAlgo').textContent = algo ? algo.toUpperCase() : '—';
    var opt = String(cfg.OPTIMIZER || '');
    $('spOpt').textContent = opt || '—';
    $('spOpt').title = opt === 'prodigy'
      ? 'Prodigy：自己估步长，学习率是乘数（正常应为 1.0）'
      : opt ? '优化器 ' + opt : '这次 run 没记录优化器';
    $('spRank').textContent = rank ? String(rank) : '—';
    $('spRank').title = algo === 'lokr' && factor ? 'LoKr 的实际秩：ALGO_KWARGS.factor = ' + factor : 'LoRA 的秩：DIM';
    var alpha = Number(cfg.ALPHA);
    $('spAlpha').textContent = alpha ? String(alpha) : '—';
    $('spAlpha').title = algo === 'lokr'
      ? 'LoKr 一般把 ALPHA 固定在 DIM，缩放看 factor'
      : alpha ? '缩放系数 ALPHA（通常 = RANK 的 1~4 倍）' : '这次 run 没记录 ALPHA';
    $('spStep').textContent = cfg.STEPS ? String(cfg.STEPS) : '—';

    var base = cfg.WEIGHTS || '';
    $('spBase').textContent = tailPath(base, 2);
    $('spBase').title = base || '';

    var byCount = cfg.BATCHING === 'count';
    $('spBs').textContent = cfg.BATCH_SIZE ? Number(cfg.BATCH_SIZE) + ' 张' : '—';
    $('spBs').title = byCount
      ? 'count 组批：每批固定这么多张'
      : 'tokens 组批：实际张数由 token 预算算出来，这里是训练器记下的张数';

    var tok = byCount ? 0 : Number(cfg.MAX_TOKENS) || 0;
    $('spTokens').textContent = tok ? String(tok) : '—';
    $('spTokens').title = byCount ? 'count 组批不设 token 上限' : 'tokens 组批：一个 batch 的 token 预算';
    $('spAg').textContent = cfg.GRAD_ACC ? '×' + Number(cfg.GRAD_ACC) : '—';
    $('spAg').title = '梯度累积：几个 micro-batch 才更新一次权重';

    var note = $('specNote');
    if (note) {
      // 命令行起的 run 没有 config.json，服务端会从 log.txt 首行补出算法/精度/步数
      var thin = !cfg.OPTIMIZER && !cfg.WEIGHTS;
      note.textContent = !Object.keys(cfg).length
        ? '这条 run 还没落 config.json；等训练器开始写，这里会自动填上。'
        : thin
          ? '没有 config.json，算法与步数是从日志首行读的；优化器、秩这些要等面板起的那次才会有。'
          : '取自这次 run 的 config 快照';
    }
  }

  /* ============================================================ 显卡读数 */

  var RING_C = 2 * Math.PI * 52;

  function renderGpu() {
    return App.api('/api/gpu', { timeout: 8000 }).then(function (d) {
      var g = (d && d.gpu) || {};
      S.gpu = g;
      if (!g.ok) {
        $('gpuName').textContent = g.error ? '读不到显卡' : '没有可用的 NVIDIA 显卡';
        return;
      }
      $('gpuName').textContent = String(g.name || '').replace(/^NVIDIA\s+/, '');

      var util = g.util == null ? 0 : Math.max(0, Math.min(100, g.util));
      $('gpuUtil').textContent = g.util == null ? '—' : String(Math.round(util));
      var ring = $('gpuRing');
      ring.style.strokeDasharray = String(RING_C);
      ring.style.strokeDashoffset = String(RING_C * (1 - util / 100));

      $('gpuMem').textContent = g.mem_used == null
        ? '—' : (g.mem_used / 1024).toFixed(1) + ' / ' + (g.mem_total / 1024).toFixed(0) + ' GB';
      $('gpuTemp').textContent = g.temp == null ? '—' : Math.round(g.temp) + ' °C';
      $('gpuPower').textContent = g.power == null ? '—' : Math.round(g.power) + ' W';

      var memPct = g.mem_pct == null ? 0 : g.mem_pct;
      $('gpuMemBar').style.width = memPct + '%';
      if ($('gpuMemBar').parentElement) {
        $('gpuMemBar').parentElement.setAttribute('aria-valuenow', String(Math.round(memPct)));
      }
    }).catch(function () {
      S.gpu = null;
      if ($('gpuName')) $('gpuName').textContent = '接不上后端';
    });
  }

  function startGpuTimer() {
    if (S.gpuTimer) clearInterval(S.gpuTimer);
    if (!document.hidden) S.gpuTimer = setInterval(renderGpu, 2000);
  }

  /* ============================================================ 采样图 */

  function renderSamples() {
    var wall = $('sampleWall');
    if (!wall) return;
    if (!S.sampleOn) {
      App.clear(wall);
      wall.appendChild(el('p', { class: 'empty', text: '预览已关闭，训练不受影响。' }));
      // 清掉签名，否则重新打开时 sig 没变，会直接 return 停在「预览已关闭」这句话上
      S.sampleSig = '';
      return;
    }
    var steps = S.samples || [];
    var cols = sampleCols();
    // 签名里带上文件名和列数：同一步被重新采样、张数没变时，旧的只比长度会漏掉这次更新；
    // 拖动滑块改了列数也要重排
    var sig = JSON.stringify([cols, steps.map(function (s) { return [s.step, s.files.join('|')]; })]);
    if (sig === S.sampleSig) return;
    S.sampleSig = sig;

    if (!steps.length) {
      App.clear(wall);
      wall.appendChild(el('p', {
        class: 'empty',
        text: S.rel
          ? '这个 run 还没有采样图。把采样间隔设成 100 以内的值，训练时就会出图。'
          : '还没有训练记录。先去参数页点火。'
      }));
      return;
    }

    var flat = flatSamples();
    var grid = el('div', { class: 'sample-grid' });
    grid.style.setProperty('--sample-cols', String(cols));
    flat.forEach(function (it, i) {
      var cell = el('div', { class: 'sample-cell' });
      var a = el('a', { class: 'thumb', href: it.href, role: 'button', 'aria-label': it.cap });
      a.appendChild(el('img', { src: it.href, alt: it.cap, loading: 'lazy', decoding: 'async' }));
      a.addEventListener('click', function (ev) {
        ev.preventDefault();
        openLightbox(flat, i);
      });
      cell.appendChild(a);
      var cap = el('span', { class: 'sample-cap' });
      cap.appendChild(el('b', { class: 'mono', text: 'step ' + it.step }));
      if (Number(it.step) === 0) {
        // step 0 是训练开始前用未训练权重出的原始图，标出来免得和训练中途的图混淆
        cap.appendChild(el('span', { class: 'mark', text: '训练前' }));
      }
      cell.appendChild(cap);
      grid.appendChild(cell);
    });
    App.clear(wall);
    wall.appendChild(grid);
  }

  // 一行放几张：滑块给的 4-8，存本地；越界（手改过 storage）就回 5
  function sampleCols() {
    var n = parseInt(App.store.get('sampleCols', 5), 10);
    return n >= 4 && n <= 8 ? n : 5;
  }

  /* 采样图展平成一条，最新的在前。横向网格只认「一张图一格」，不再按 step 分块，
     同一 step 的多张就靠下方的步数小字并排认。 */
  function flatSamples() {
    var out = [];
    (S.samples || []).slice().reverse().forEach(function (group) {
      group.files.forEach(function (file, i) {
        out.push({
          step: group.step,
          href: '/api/img?rel=' + encodeURIComponent(S.rel) + '&p=' +
            encodeURIComponent(group.dir + '/' + file),
          cap: 'step ' + group.step +
            (group.files.length > 1 ? ' · ' + (i + 1) + '/' + group.files.length : '')
        });
      });
    });
    return out;
  }

  function openLightbox(list, index) {
    var dlg = $('lightbox');
    if (!dlg) return;
    S.lbList = list || [];
    if (!S.lbList.length) return;
    S.lbIdx = Math.max(0, Math.min(index | 0, S.lbList.length - 1));
    showLightbox();
    if (typeof dlg.showModal === 'function') dlg.showModal();
  }

  function showLightbox() {
    var it = S.lbList && S.lbList[S.lbIdx];
    if (!it) return;
    $('lbImg').src = it.href;
    $('lbCap').textContent = it.cap || '';
  }

  // 左右箭头翻图；到头绕回去，和大部分看图器一致
  function stepLightbox(delta) {
    if (!S.lbList || S.lbList.length < 2) return;
    S.lbIdx = (S.lbIdx + delta + S.lbList.length) % S.lbList.length;
    showLightbox();
  }

  /* ============================================================ 日志 */

  function abortReqs() {
    if (S.reqCtrl) {
      try { S.reqCtrl.abort(); } catch (e) {}
      S.reqCtrl = null;
    }
  }

  function nextReqSignal() {
    if (!S.reqCtrl || S.reqCtrl.signal.aborted) {
      S.reqCtrl = typeof AbortController === 'function' ? new AbortController() : null;
    }
    return S.reqCtrl ? S.reqCtrl.signal : null;
  }

  function pullLog() {
    if (!S.rel) return Promise.resolve();
    return App.api('/api/log?rel=' + encodeURIComponent(S.rel) + '&off=' + S.logOff, {
      timeout: 15000,
      signal: nextReqSignal()
    })
      .then(function (d) {
        var box = $('logAlert');
        // 服务端每轮都会把「控制台里有、log.txt 里没有」的那几行重新算一遍，
        // 所以同一条提示会一直回来。记下用户已经收起的文本，内容变了才重新弹。
        if (d.alert) {
          if (d.alert !== S.alertSeen) {
            $('logAlertText').textContent = d.alert;
            box.hidden = false;
            S.alertCur = d.alert;
          }
        } else if (!box.hidden) {
          box.hidden = true;
          $('logAlertText').textContent = '';
          S.alertCur = '';
          S.alertSeen = '';
        }
        if (d.offset < S.logOff) {
          // 日志被轮转或截短了：服务端会从头发全量，直接追加会拼成两截
          S.logOff = 0;
          $('logView').textContent = '';
          S.logText = '';
        }
        if (!d.text) {
          S.logOff = d.offset;
          return;
        }
        S.logOff = d.offset;
        var NL = String.fromCharCode(10);
        var view = $('logView');
        var atBottom = view.scrollTop + view.clientHeight >= view.scrollHeight - 24;
        S.logText += d.text;
        // 最后一行往往是一整串粘连的 tqdm 刷新：只留最后一段，日志区才像终端那样
        // 「一行进度原地跳」，而不是几 KB 的一条看不懂的长线
        var cut = S.logText.lastIndexOf(NL) + 1;
        var squeezed = squeezeBar(S.logText.slice(cut));
        if (squeezed) S.logText = S.logText.slice(0, cut) + squeezed;
        var lines = S.logText.split(NL);
        if (lines.length > 900) S.logText = lines.slice(-900).join(NL);
        renderLog(atBottom);
      })
      .catch(function () { /* 下一轮再试 */ });
  }

  /* 日志筛选：S.logText 留原文，视图是它的一个投影。
     切筛选、暂停滚动都不改数据，切回「全部」不会少行。 */

  var LOG_RE = {
    issue: /(traceback|error|exception|failed|out of memory|cuda|assert|warn|失败|错误|警告|异常|溢出|中断)/i,
    step: /(step|loss|grad_norm|steps\/s|it\/s)/i
  };

  function renderLog(atBottom) {
    var view = $('logView');
    if (!view || S.logPause) return;
    var NL = String.fromCharCode(10);
    var all = S.logText ? S.logText.split(NL) : [];
    var text = all.join(NL);
    var hits = 0;
    if (S.logMode !== 'all') {
      var re = LOG_RE[S.logMode] || LOG_RE.issue;
      var mark = new Uint8Array(all.length);
      for (var i = 0; i < all.length; i += 1) {
        if (!re.test(all[i])) continue;
        hits += 1;
        // 命中行前后各带一行：报错的位置多半在上一行（哪一步、哪个文件）
        if (i > 0) mark[i - 1] = 1;
        mark[i] = 1;
        if (i + 1 < all.length) mark[i + 1] = 1;
      }
      var kept = [];
      for (var j = 0; j < all.length; j += 1) {
        if (mark[j]) kept.push(all[j]);
      }
      text = kept.join(NL);
      $('logNote').textContent = hits
        ? '筛出 ' + hits + ' 行 / 共 ' + all.length + ' 行'
        : '没有匹配的行（共 ' + all.length + ' 行）';
    } else {
      $('logNote').textContent = S.logPause ? '已暂停' : atBottom ? '末尾跟随' : '已暂停跟随';
    }
    if (view.textContent !== text) view.textContent = text;
    if (atBottom && !S.logPause) view.scrollTop = view.scrollHeight;
    var sr = $('logSr');
    if (sr && S.logMode === 'issue') {
      var want = hits ? '日志里有 ' + hits + ' 行问题提示' : '日志里没有报错行';
      if (sr.textContent !== want) sr.textContent = want;
    }
  }

  /* ============================================================ 当前进度 */

  /* tqdm 用 \r 原地刷新，落进文件后所有刷新粘成一整行（一次 30 步采样就是
     几 KB 的一行）。日志区里只保留最后一段，看着才像终端里那一行进度。 */
  var TQDM_RE = /([^\r\n|]{0,40}?):\s+(\d{1,3})%\|[^|]*\|\s*(\d+)\/(\d+)\s*\[[^\]]*\]/g;

  function squeezeBar(line) {
    TQDM_RE.lastIndex = 0;
    var m = null;
    var last = null;
    var count = 0;
    while ((m = TQDM_RE.exec(line)) !== null) {
      last = m[0];
      count += 1;
      if (count > 400) break;      // 病态长行别把主线程拖住
    }
    return count >= 2 ? last : null;
  }

  function resetPhase() {
    var card = $('phaseCard');
    if (!card) return;
    card.dataset.level = 'ok';
    $('phaseChip').dataset.level = 'ok';
    $('phaseChip').textContent = '—';
    $('phaseName').textContent = '—';
    $('phasePct').textContent = '—';
    $('phaseStep').textContent = '—';
    $('phaseExtra').textContent = '';
    $('phaseRate').textContent = '—';
    $('phaseNote').textContent = '采样和载入底模的细粒度进度，数字不动就是卡住了。';
    $('phaseBarBox').classList.remove('indet');
    $('phaseBar').style.width = '0';
  }

  function renderPhase(p, active) {
    var card = $('phaseCard');
    if (!card) return;
    // 进程不在了的时候，「多久没写日志」不再等于「卡住」——跑完的 run 日志本来就不动
    var live = active === undefined ? true : !!active;
    var all = Number(S.cfg && S.cfg.STEPS) || 0;
    var lastStep = S.metrics.length ? Number(S.metrics[S.metrics.length - 1].step) : 0;
    var finished = !live && all > 0 && lastStep >= all;
    var lv = live ? p.level || 'ok' : 'idle';
    var stalled = Number(p.stalled_s) || 0;
    card.dataset.level = lv;
    var chip = $('phaseChip');
    chip.dataset.level = lv;
    if (p.phase === 'idle') {
      resetPhase();
      return;
    }
    if (!live) chip.textContent = finished ? '已完成' : '已结束 · 进程不在了';
    else if (lv === 'stuck') chip.textContent = Math.round(stalled) + ' 秒没动 · 像卡住了';
    else if (lv === 'slow') chip.textContent = Math.round(stalled) + ' 秒没动 · 偏慢';
    else chip.textContent = Math.round(stalled) + ' 秒前有输出';

    var total = Number(p.total) || 0;
    var done = Number(p.done) || 0;
    var pct = total > 0 ? Math.min(100, (done / total) * 100) : 0;
    var box = $('phaseBarBox');
    var bar = $('phaseBar');
    var rateEl = $('phaseRate');
    var eta = Number(p.eta_s);
    var inSample = !!p.in_sample;
    var step = '—';
    var note = '';

    if (inSample) {
      $('phaseName').textContent = p.title || '采样出图';
      box.classList.toggle('indet', total <= 0);
      bar.style.width = total > 0 ? pct.toFixed(1) + '%' : '';
      $('phasePct').textContent = total > 0 ? pct.toFixed(0) + '%' : '刚开始';
      var batch = p.batches ? '第 ' + p.batches.done + ' / ' + p.batches.total + ' 批' : '';
      step = '第 ' + done + ' / ' + total + ' ' + (p.unit || '步') + (batch ? ' · ' + batch : '');
      rateEl.textContent =
        [p.rate, isFinite(eta) && eta > 0 ? '还剩 ' + fmtDur(eta) : ''].filter(Boolean).join(' · ') || '—';
      if (p.phase === 'encode') note = '文本编码按层推进，一层一个数字；层数不动就是卡在这一层。';
      else if (p.phase === 'decode') note = '采样结束，正在把 latent 解成图片。';
      else note = '每个 sigma 算一步；每步的耗时和 sigma 都写在右边。';
      $('phaseExtra').textContent = p.extra || '';
    } else if (p.phase === 'load') {
      $('phaseName').textContent = '载入底模';
      box.classList.add('indet');
      bar.style.width = '';
      $('phasePct').textContent = '载入中';
      step = '正在读 ' + (p.detail || '底模');
      rateEl.textContent = p.rate || '—';
      note = '读 safetensors 这段没有逐层输出，只能看秒数在不在动（9.6 GiB 一般几十秒）。';
      $('phaseExtra').textContent = '';
    } else if (p.phase === 'train') {
      var every = Number(S.cfg && S.cfg.SAMPLE_EVERY) || 0;
      $('phaseName').textContent = live ? '训练中' : (finished ? '训练已完成' : '训练已停止');
      box.classList.remove('indet');
      bar.style.width = all > 0 ? ((lastStep / all) * 100).toFixed(1) + '%' : '';
      $('phasePct').textContent = all > 0 ? ((lastStep / all) * 100).toFixed(0) + '%' : '—';
      step = '第 ' + lastStep + ' / ' + (all || '?') + ' 步';
      if (live && every > 0) {
        var next = Math.ceil((lastStep + 1) / every) * every;
        step += ' · 下次采样第 ' + next + ' 步（还差 ' + (next - lastStep) + ' 步）';
      }
      var l = p.last || {};
      // 日志里最后一段 tqdm 不一定是训练条（采样留下的 batch 1/1），它的速率当训练速度会看错
      var kind = { sample: '采样', encode: '文本编码', decode: '解码', train: '训练' }[l.kind] || '进度';
      var trainRate = isFinite(S.perStep)
        ? S.perStep.toFixed(2) + ' 秒/步'
        : (l.kind === 'train' ? l.rate : '');
      rateEl.textContent = trainRate || '—';
      note = l.desc
        ? '最近一段是' + kind + '：' + l.desc + ' ' + l.done + '/' + l.total +
          (l.pct >= 100 ? '（已完成）' : '') + (l.rate ? ' · ' + l.rate : '') +
          (l.extra ? ' · ' + l.extra : '')
        : '';
      $('phaseExtra').textContent = '';
    } else {
      $('phaseName').textContent = p.title || '—';
      box.classList.remove('indet');
      bar.style.width = '';
      $('phasePct').textContent = '—';
      rateEl.textContent = '—';
      $('phaseExtra').textContent = '';
    }
    $('phaseStep').textContent = step;
    if (note) $('phaseNote').textContent = note;
  }

  function pullPhase(gen) {
    if (!S.rel) return Promise.resolve();
    return App.api('/api/progress?rel=' + encodeURIComponent(S.rel), {
      timeout: 15000,
      signal: nextReqSignal()
    })
      .then(function (p) {
        if (gen !== S.gen) return;
        S.prog = p;
        renderPhase(p, S.active);
      })
      .catch(function () { /* 下一轮再试 */ });
  }

  /* ============================================================ 轮询 */

  function poll() {
    if (!S.rel) return Promise.resolve();
    // 代际令牌：await 期间用户可能切到别的 run。旧响应不能往新 run 里灌指标，
    // 也不能继续排下一轮 —— 否则两个轮询循环并存，步数跳、日志重复两遍
    var myGen = S.gen;
    if (S.timer) clearTimeout(S.timer);
    return App.api('/api/run?rel=' + encodeURIComponent(S.rel) + '&after=' + S.metrics.length, {
      timeout: 20000,
      signal: nextReqSignal()
    })
      .then(function (d) {
        if (myGen !== S.gen) return;
        S.pollFails = 0;
        S.cfg = d.config || S.cfg;
        S.total = Number((d.config && d.config.STEPS) || 0);
        if (d.dataset_info) S.datasetInfo = d.dataset_info;
        if (d.total < S.metrics.length) {
          S.metrics = [];
          S.logOff = 0;
          $('logView').textContent = '';
          S.logText = '';
          S.sampleSig = '';
        }
        if (Array.isArray(d.metrics) && d.metrics.length) {
          S.metrics = S.metrics.concat(d.metrics);
        }
        var hasVal = S.metrics.some(function (m) { return isFinite(Number(m.val_loss)); });
        if (hasVal !== S.hasVal) {
          S.hasVal = hasVal;
          var lg = document.querySelector('.chart-legend .lg-val');
          if (lg) lg.hidden = !hasVal;
          if (lossChart) lossChart.opts.series = lossSeries();
        }
        S.samples = (d.samples && d.samples.steps) || [];
        var active = !!(d.activity && d.activity.active);
        S.active = active;
        var label = '空闲';
        if (active) label = '训练中';
        else if (S.metrics.length) {
          var done = S.metrics[S.metrics.length - 1].step;
          var total = Number(S.cfg && S.cfg.STEPS) || 0;
          label = total && done >= total ? '已完成' : '已停止 · ' + done + (total ? '/' + total : '');
        }
        var lastStep = S.metrics.length ? S.metrics[S.metrics.length - 1].step : 0;
        var allDone = S.total > 0 && lastStep >= S.total;
        if (S.live && !active && !allDone && !S.failShown) {
          S.failShown = true;
          announceFail(d, lastStep);
        }
        if (!active) document.title = '监控 · 丹炉';
        setStatus(active, label);
        renderRunMeta();
        renderSpec();
        renderMetrics();
        renderSamples();
        return pullLog().then(function () {
          if (myGen !== S.gen) return null;
          return pullPhase(myGen);
        }).then(function () {
          if (myGen !== S.gen) return;
          S.timer = setTimeout(poll, active ? 1000 : 4000);
        });
      })
      .catch(function (e) {
        if (myGen !== S.gen || (e && e.cancelled)) return;
        // 单次请求失败多半只是网络抖一下，连着三次才算真的读不到这个 run
        S.pollFails += 1;
        if (S.pollFails >= 3) setStatus(false, '读不到这个 run', 'error');
        S.timer = setTimeout(poll, Math.min(2000 * S.pollFails, 10000));
      });
  }

  function loadRun(rel, push) {
    // 换 run：先作废在飞的旧轮询，再清掉它排下的定时器
    S.gen += 1;
    abortReqs();
    if (S.timer) clearTimeout(S.timer);
    S.timer = 0;
    document.body.classList.remove('no-run');
    var er = $('emptyRun');
    if (er) er.hidden = true;
    S.rel = rel || '';
    S.datasetInfo = null;
    S.metrics = [];
    S.samples = [];
    S.sampleSig = '';
    S.logOff = 0;
    S.logText = '';
    S.hasTaskEma = false;
    var te = $('lgTaskEma');
    if (te) te.hidden = true;
    S.failShown = false;
    S.pollFails = 0;
    S.alertSeen = '';
    S.alertCur = '';
    S.prog = null;
    refreshStop();
    resetPhase();
    document.title = '监控 · 丹炉';
    if ($('logView')) $('logView').textContent = '';
    S.logText = '';
    if (push) setUrlRun(rel);
    if (!rel) {
      renderMetrics();
      return Promise.resolve();
    }
    return poll();
  }

  // 只换地址栏里的 hash，不触发 hashchange（走 replaceState），避免整页重挂
  function setUrlRun(rel) {
    var next = '#/monitor' + (rel ? '?run=' + encodeURIComponent(rel) : '');
    try { history.replaceState(null, '', next); } catch (e) { location.hash = next; }
  }

  /* ============================================================ 起步 */

  function fillRuns(runs) {
    var sel = $('runSelect');
    App.clear(sel);
    if (!runs.length) {
      sel.appendChild(el('option', { value: '', text: '还没有训练记录' }));
      return;
    }
    runs.forEach(function (r) {
      var bits = [];
      if (r.active) bits.push('训练中');
      if (r.steps) bits.push((r.done || 0) + '/' + r.steps);
      if (r.algo) bits.push(r.algo);
      sel.appendChild(el('option', {
        value: r.rel,
        text: r.name + (bits.length ? ' · ' + bits.join(' · ') : '')
      }));
    });
  }

  function refreshRuns() {
    if (document.hidden) return Promise.resolve();
    refreshStop();
    return App.api('/api/bootstrap', { timeout: 20000 }).then(function (data) {
      var keep = S.rel;
      var runs = (data && data.runs) || [];
      fillRuns(runs);
      var sel = $('runSelect');
      var has = Array.prototype.some.call(sel.childNodes, function (o) {
        return o.nodeType === 1 && o.value === keep;
      });
      if (keep && has) {
        sel.value = keep;
      } else if (keep) {
        // 当前这条还没进列表（刚落盘），补一个占位，别让选择框跳走
        sel.appendChild(el('option', { value: keep, text: String(keep).split('/').pop() }));
        sel.value = keep;
      }
      return runs;
    }).catch(function () { return []; });
  }

  function renderRunMeta() {
    var cfg = S.cfg || {};
    var bits = [];
    if (cfg.ALGO) bits.push(String(cfg.ALGO).toUpperCase());
    if (cfg.DIM && cfg.ALGO !== 'lokr') bits.push('DIM ' + cfg.DIM);
    if (cfg.STEPS) bits.push(cfg.STEPS + ' 步');
    if (cfg.LR) bits.push('lr ' + fmtLr(Number(cfg.LR)));
    if (cfg.PRECISION) bits.push(String(cfg.PRECISION));
    if (cfg.MEMORY_PROFILE) bits.push('显存 ' + cfg.MEMORY_PROFILE);
    $('runMeta').textContent = bits.join(' · ');
  }

  /* ============================================================ DOM */

  function readoutCell(k, id, noteId, noteText) {
    return el('div', { class: 'read' }, [
      el('span', { class: 'k', text: k }),
      el('b', { class: 'mono', id: id, text: '—' }),
      el('i', { class: 'mono', id: noteId, text: noteText || '—' })
    ]);
  }

  function buildDom(host) {
    App.clear(host);
    var wrap = el('div', { class: 'mon' });

    /* 记录选择 */
    var bar = el('div', { class: 'runbar' });
    var lab = el('label', { class: 'runbar-label', for: 'runSelect' });
    lab.appendChild(el('span', { text: '训练记录' }));
    lab.appendChild(el('select', { class: 'ctl ctl-select', id: 'runSelect', 'aria-label': '选择训练记录' }));
    bar.appendChild(lab);
    bar.appendChild(el('span', { class: 'runmeta mono', id: 'runMeta' }));
    var st = el('span', { class: 'status run-status', id: 'runStatus', dataset: { state: 'idle' } });
    st.appendChild(el('i'));
    st.appendChild(el('span', { text: '空闲' }));
    bar.appendChild(st);
    var stop = el('button', {
      class: 'btn btn-danger', type: 'button', id: 'monStopBtn', text: '停止训练',
      title: '停掉这个 run（和参数页那个按钮是同一个动作）'
    });
    stop.disabled = true;
    stop.addEventListener('click', function () {
      var sel = $('runSelect');
      App.api('/api/queue', { timeout: 15000 }).then(function (q) {
        var live = (q && q.active) || '';
        var rel = live || (sel && sel.value ? String(sel.value) : '');
        return App.stopRun(rel, rel);
      }).then(function (d) {
        if (d) {
          setStatus(false, '已停', 'stopped');
          refreshRuns();
        }
      });
    });
    bar.appendChild(stop);
    wrap.appendChild(bar);

    /* 上：GPU + 规格/进度/读数 */
    var top = el('div', { class: 'mon-top' });

    var gpu = el('section', { class: 'card tile-gpu', 'aria-labelledby': 'h-gpu' });
    var gh = el('div', { class: 'card-head' });
    gh.appendChild(el('h2', { class: 'card-title', id: 'h-gpu', text: 'GPU' }));
    gh.appendChild(el('p', { class: 'card-desc', id: 'gpuName', text: '—' }));
    gpu.appendChild(gh);
    var gbody = el('div', { class: 'tile-body gpu-body' });
    var gauge = el('div', { class: 'gauge' });
    // 环用 SVG 画（纯静态标记，不放事件）
    gauge.innerHTML = '<svg viewBox="0 0 120 120" aria-hidden="true">' +
      '<circle class="ring-track" cx="60" cy="60" r="52"></circle>' +
      '<circle class="ring-fill" id="gpuRing" cx="60" cy="60" r="52"></circle></svg>';
    gauge.appendChild(el('div', { class: 'gauge-txt' }, [
      el('b', { id: 'gpuUtil', class: 'mono', text: '—' }),
      el('i', { text: '%' })
    ]));
    gbody.appendChild(gauge);
    var facts = el('dl', { class: 'facts' });
    [['显存', 'gpuMem'], ['温度', 'gpuTemp'], ['功耗', 'gpuPower']].forEach(function (p) {
      var row = el('div');
      row.appendChild(el('dt', { text: p[0] }));
      row.appendChild(el('dd', { class: 'mono', id: p[1], text: '—' }));
      facts.appendChild(row);
    });
    gbody.appendChild(facts);
    var meter = el('div', { class: 'meter', role: 'progressbar', 'aria-label': '显存占用', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': '0' });
    meter.appendChild(el('i', { id: 'gpuMemBar' }));
    gbody.appendChild(meter);
    gpu.appendChild(gbody);

    // 左列：GPU + 进度。GPU 卡内容本来就少，让它独占一列会把下面撑出 200 px 空白，
    // 所以把进度条收进来，两列高度对得上。
    var left = el('div', { class: 'mon-left' });
    left.appendChild(gpu);

    var right = el('div', { class: 'mon-right' });

    var spec = el('section', { class: 'card', 'aria-labelledby': 'h-spec' });
    var sh = el('div', { class: 'card-head' });
    sh.appendChild(el('h2', { class: 'card-title', id: 'h-spec', text: '这次训练' }));
    sh.appendChild(el('p', { class: 'card-desc', id: 'specNote', text: '取自这次 run 的 config 快照' }));
    spec.appendChild(sh);
    var specDl = el('dl', { class: 'spec' });
    [['算法', 'spAlgo', ''], ['优化器', 'spOpt', 'clip'], ['RANK', 'spRank', ''], ['ALPHA', 'spAlpha', ''],
      ['步数', 'spStep', ''], ['BS', 'spBs', ''], ['AG', 'spAg', ''], ['每批 token', 'spTokens', ''],
      ['底模', 'spBase', 'clip']].forEach(function (p) {
        var row = el('div', { class: p[2] === 'clip' ? 'wide' : '' });
        row.appendChild(el('dt', { text: p[0] }));
        row.appendChild(el('dd', { class: 'mono' + (p[2] ? ' ' + p[2] : ''), id: p[1], text: '—' }));
        specDl.appendChild(row);
      });
    spec.appendChild(el('div', { class: 'tile-body' }, [specDl]));
    right.appendChild(spec);

    var prog = el('section', { class: 'card progcard', 'aria-label': '训练进度' });
    var ptop = el('div', { class: 'prog-top' });
    ptop.appendChild(el('span', { class: 'prog-label', id: 'progLabel', text: '训练进度' }));
    ptop.appendChild(el('b', { class: 'mono', id: 'progPct', text: '0%' }));
    prog.appendChild(ptop);
    var pbarBox = el('div', {
      class: 'progress big', role: 'progressbar', 'aria-labelledby': 'progLabel',
      'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': '0'
    });
    pbarBox.appendChild(el('i', { id: 'progBar' }));
    prog.appendChild(pbarBox);
    var pfoot = el('div', { class: 'prog-foot' });
    pfoot.appendChild(el('span', { class: 'mono', id: 'progStep', text: '0 / 0 步' }));
    pfoot.appendChild(el('span', { class: 'push' }));
    pfoot.appendChild(el('span', { class: 'mono', id: 'progEta', text: '—' }));
    prog.appendChild(pfoot);
    // GPU 卡自然高度就这么点，拉到和右列一样高会在中间空一块 —— 进度条塞进左列把它补齐。
    left.appendChild(prog);

    var reads = el('div', { class: 'strip-reads', 'aria-label': '训练读数' });
    var ro = el('div', { class: 'readout' });
    var stepCell = el('div', { class: 'read' }, [
      el('span', { class: 'k', text: '步数' }),
      el('b', { class: 'mono', id: 'mStep', text: '0' }),
      el('i', { class: 'mono', id: 'mTotal', text: '/ 0' })
    ]);
    ro.appendChild(stepCell);
    ro.appendChild(readoutCell('LOSS', 'mLoss', 'mLossEma', 'ema —'));
    ro.appendChild(readoutCell('学习率', 'mLr', 'mLrNote', '—'));
    ro.appendChild(readoutCell('速度', 'mSpeed', 'mSpeedNote', '—'));
    ro.appendChild(readoutCell('剩余', 'mEta', 'mEtaNote', '—'));
    reads.appendChild(ro);

    top.appendChild(left);
    top.appendChild(right);
    wrap.appendChild(top);

    // 读数五项单独一条全宽斑：宽度铺满，每项均分，不再憋在一张 340 px 的窄卡里。
    var strip = el('section', { class: 'card mon-strip' });
    strip.appendChild(reads);
    wrap.appendChild(strip);

    /* 空状态 */
    var emptyRun = el('section', { class: 'emptyrun', id: 'emptyRun', hidden: true });
    emptyRun.appendChild(el('p', { class: 'er-title', text: '还没有训练记录' }));
    emptyRun.appendChild(el('p', {
      class: 'er-body',
      text: '去参数页填好底模和数据集，点「开始训练」，这里会实时显示 loss、学习率、GPU 和采样图。'
    }));
    var goBtn = el('button', { class: 'btn btn-primary', type: 'button', text: '去参数页点火' });
    goBtn.addEventListener('click', function () { App.go('params'); });
    emptyRun.appendChild(goBtn);
    wrap.appendChild(emptyRun);

    /* 损失曲线 */
    var lossCard = el('section', { class: 'card', 'aria-labelledby': 'h-loss' });
    var lh = el('div', { class: 'card-head' });
    lh.appendChild(el('h2', { class: 'card-title', id: 'h-loss', text: '损失曲线' }));
    lh.appendChild(el('p', { class: 'card-desc', id: 'lossSub', text: '每步一个点' }));
    var tune = el('div', { class: 'chart-tune' });
    tune.appendChild(el('label', { for: 'yWindowSel', text: '范围' }));
    var ysel = el('select', { class: 'ctl ctl-select tune-sel', id: 'yWindowSel', 'aria-label': '横轴范围' });
    [['0', '全部'], ['200', '最后 200 步'], ['100', '最后 100 步'], ['50', '最后 50 步'], ['20', '最后 20 步']]
      .forEach(function (p) { ysel.appendChild(el('option', { value: p[0], text: p[1] })); });
    tune.appendChild(ysel);

    var zl = el('label', { for: 'yZoomRange' });
    zl.appendChild(el('span', { text: '纵轴' }));
    zl.appendChild(el('b', { id: 'yZoomVal', text: '1.0×' }));
    tune.appendChild(zl);
    tune.appendChild(el('input', { id: 'yZoomRange', type: 'range', min: '1', max: '8', step: '0.5', value: '1', 'aria-label': '纵轴缩放' }));

    var sl = el('label', { for: 'smoothRange' });
    sl.appendChild(el('span', { text: '平滑' }));
    sl.appendChild(el('b', { id: 'smoothVal', text: '0.980' }));
    tune.appendChild(sl);
    tune.appendChild(el('input', { id: 'smoothRange', type: 'range', min: '0.8', max: '0.995', step: '0.005', value: '0.98', 'aria-label': '趋势平滑系数' }));

    var fl = el('label', { for: 'fadeRange' });
    fl.appendChild(el('span', { text: '细线' }));
    fl.appendChild(el('b', { id: 'fadeVal', text: '70%' }));
    tune.appendChild(fl);
    tune.appendChild(el('input', { id: 'fadeRange', type: 'range', min: '0.15', max: '1', step: '0.05', value: '0.7', 'aria-label': '每步 loss 线透明度' }));
    var resetBtn = el('button', {
      class: 'btn btn-ghost btn-sm', type: 'button', id: 'chartReset',
      title: '横轴/纵轴一起回到自动（也可以直接双击图表）', text: '复位视图'
    });
    resetBtn.addEventListener('click', resetCharts);
    tune.appendChild(resetBtn);
    lh.appendChild(tune);
    lossCard.appendChild(lh);

    var shape = el('div', { class: 'loss-shape', id: 'lossShape' });
    [['形态', 'shShape', '按当前窗口做最小二乘拟合判定方向；拟合度低时会标明是震荡'],
      ['每百步', 'shSlope', '每 100 步 loss 变化百分之几，按窗口均值归一，不同量级能横着比'],
      ['近 10 点', 'shRecent', '最近 10 个点：后半段中位数相对前半段的变化，用来看有没有刚拐头'],
      ['波动', 'shSpread', 'P10 到 P90 的跨度占中位数的比例；超过 25% 说明噪声很重'],
      ['距最优', 'shDraw', '当前 loss 比窗口内最低点高多少；超过 8% 通常意味着开始过拟合或发散'],
      ['最低点', 'shBest', '窗口内 loss 最低的那一步；停在很早的步数上而后续更高，就是训练走坏了'],
      ['拟合', 'shR2', '线性趋势能解释的方差比例；低于 15% 说明看到的斜率基本是抖动']
    ].forEach(function (p) {
      var box = el('span', { class: 'sh', title: p[2] });
      box.appendChild(el('b', { text: p[0] }));
      box.appendChild(el('i', { class: 'mono' + (p[1] === 'shShape' ? '' : ''), id: p[1], text: '—', dataset: { tone: 'dim' } }));
      shape.appendChild(box);
    });
    lossCard.appendChild(shape);

    var lbody = el('div', { class: 'card-body' });
    var legend = el('div', { class: 'chart-legend' });
    var l1 = el('span', {
      class: 'lg-loss', role: 'button', tabindex: '0', 'data-key': 'loss',
      'aria-pressed': 'true', title: '点一下隐藏这条线（再点恢复）'
    });
    l1.appendChild(el('i', { id: 'lgLossDot' }));
    l1.appendChild(el('span', { id: 'lgLossTxt', text: '每步 loss' }));
    legend.appendChild(l1);
    var lband = el('span', {
      class: 'lg-band', role: 'button', tabindex: '0', 'data-key': '_band',
      'aria-pressed': 'true', title: '前后各 12 个点里 loss 的 P10–P90 区间；点一下隐藏这条带（再点恢复）'
    });
    lband.appendChild(el('i', { class: 'band' }));
    lband.appendChild(el('span', { text: '波动带 P10–P90' }));
    legend.appendChild(lband);
    var l2 = el('span', {
      class: 'lg-ema', role: 'button', tabindex: '0', 'data-key': '_ema',
      'aria-pressed': 'true', title: '点一下隐藏这条线（再点恢复）'
    });
    l2.appendChild(el('i', { class: 'dash', id: 'lgEmaDot' }));
    l2.appendChild(el('span', { id: 'lgEmaTxt', text: '趋势 0.98' }));
    legend.appendChild(l2);
    var l3 = el('span', {
      class: 'lg-ema', id: 'lgTaskEma', hidden: true, role: 'button', tabindex: '0',
      'data-key': 'task_ema', 'aria-pressed': 'true', title: '点一下隐藏这条线（再点恢复）'
    });
    l3.appendChild(el('i', { id: 'lgTaskEmaDot' }));
    l3.appendChild(el('span', { text: '训练端 EMA' }));
    legend.appendChild(l3);
    var l4 = el('span', {
      class: 'lg-val', hidden: true, role: 'button', tabindex: '0',
      'data-key': 'val_loss', 'aria-pressed': 'true', title: '点一下隐藏这条线（再点恢复）'
    });
    l4.appendChild(el('i', { class: 'dash' }));
    l4.appendChild(el('span', { text: '验证 loss' }));
    legend.appendChild(l4);
    legend.addEventListener('click', function (ev) {
      var item = ev.target.closest('[data-key]');
      if (item) toggleSeries(item.getAttribute('data-key'));
    });
    legend.addEventListener('keydown', function (ev) {
      if (ev.key !== 'Enter' && ev.key !== ' ') return;
      var item = ev.target.closest('[data-key]');
      if (!item) return;
      ev.preventDefault();
      toggleSeries(item.getAttribute('data-key'));
    });
    syncLegend();
    lbody.appendChild(legend);

    var lwrap = el('div', { class: 'chart-wrap' });
    lwrap.appendChild(el('canvas', { id: 'lossChart' }));
    lwrap.appendChild(el('p', { class: 'empty', id: 'lossEmpty', text: '还没有指标行。训练跑起来后这里每 10 步落一行。' }));
    lbody.appendChild(lwrap);
    lossCard.appendChild(lbody);
    wrap.appendChild(lossCard);

    /* 学习率 */
    var lrCard = el('section', { class: 'card', 'aria-labelledby': 'h-lr' });
    var lrh = el('div', { class: 'card-head' });
    lrh.appendChild(el('h2', { class: 'card-title', id: 'h-lr', text: '学习率 · 梯度范数' }));
    lrh.appendChild(el('p', { class: 'card-desc', text: '两张图各自独立纵轴：学习率看日程，梯度范数看稳定性（对数刻度，突增通常意味着训练不稳）' }));
    lrCard.appendChild(lrh);
    var lrBody = el('div', { class: 'card-body' });
    var lrLegend = el('div', { class: 'chart-legend' });
    var lg1 = el('span', { class: 'lg-lr' });
    lg1.appendChild(el('i'));
    var lgLrText = el('b', { id: 'lgLrText', text: 'lr' });
    lg1.appendChild(lgLrText);
    lrLegend.appendChild(lg1);
    lrBody.appendChild(lrLegend);
    var lrWrap = el('div', { class: 'chart-wrap short' });
    lrWrap.appendChild(el('canvas', { id: 'lrChart' }));
    lrWrap.appendChild(el('p', { class: 'empty', id: 'lrEmpty', text: '等第一行指标。' }));
    lrBody.appendChild(lrWrap);

    var gradLegend = el('div', { class: 'chart-legend' });
    var gl1 = el('span', { class: 'lg-grad' });
    gl1.appendChild(el('i', { class: 'dash' }));
    gl1.appendChild(el('span', { text: 'grad_norm（对数）' }));
    gradLegend.appendChild(gl1);
    var gl2 = el('span', { class: 'lg-grad' });
    gl2.appendChild(el('i'));
    gl2.appendChild(el('span', { text: '趋势 EMA' }));
    gradLegend.appendChild(gl2);
    lrBody.appendChild(gradLegend);

    var gradWrap = el('div', { class: 'chart-wrap short' });
    gradWrap.appendChild(el('canvas', { id: 'gradChart' }));
    gradWrap.appendChild(el('p', { class: 'empty', id: 'gradEmpty', text: '等第一行指标。' }));
    lrBody.appendChild(gradWrap);
    lrCard.appendChild(lrBody);
    wrap.appendChild(lrCard);

    /* 残差流 */
    var streamCard = el('section', { class: 'card', id: 'streamCard', 'aria-labelledby': 'h-stream' });
    var sth = el('div', { class: 'card-head' });
    sth.appendChild(el('h2', { class: 'card-title', id: 'h-stream', text: '残差流' }));
    sth.appendChild(el('p', { class: 'card-desc', text: 'write 项把每个 writer 的 top-32 通道集中度压到目标值' }));
    sth.appendChild(el('span', { class: 'push' }));
    sth.appendChild(el('span', { class: 'hint', id: 'streamChip', dataset: { tone: 'dim' }, text: '没开' }));
    streamCard.appendChild(sth);
    var stBody = el('div', { class: 'card-body' });
    var stRead = el('div', { class: 'readout tight' });
    stRead.appendChild(readoutCell('集中度', 'stShare', 'stShareNote', '目标 0.50'));
    stRead.appendChild(readoutCell('最高 writer', 'stMax', 'stMaxNote', 'block0 压不动'));
    stRead.appendChild(readoutCell('write 幅度', 'stNorm', 'stNormNote', '相对首行'));
    stRead.appendChild(readoutCell('τ / 权重', 'stTau', 'stTauNote', 'τ=1 就是没出力'));
    stRead.appendChild(readoutCell('梯度比', 'stRatio', 'stRatioNote', 'write ÷ task'));
    stBody.appendChild(stRead);

    var stLegend = el('div', { class: 'chart-legend' });
    var sg1 = el('span', { class: 'lg-loss' });
    sg1.appendChild(el('i'));
    sg1.appendChild(el('span', { text: '集中度（左轴，越低越摊平）' }));
    stLegend.appendChild(sg1);
    var sg2 = el('span', { class: 'lg-ema', id: 'lgStreamMax' });
    sg2.appendChild(el('i', { class: 'dash' }));
    sg2.appendChild(el('span', { text: '最高 writer（右轴）' }));
    stLegend.appendChild(sg2);
    var sg3 = el('span', { class: 'lg-grad', id: 'lgStreamNorm' });
    sg3.appendChild(el('i', { class: 'dash' }));
    sg3.appendChild(el('span', { text: 'write 幅度（右轴）' }));
    stLegend.appendChild(sg3);
    stBody.appendChild(stLegend);

    var stWrap = el('div', { class: 'chart-wrap short' });
    stWrap.appendChild(el('canvas', { id: 'streamChart' }));
    stWrap.appendChild(el('p', {
      class: 'empty', id: 'streamEmpty',
      text: '这个 run 没有 write_* 指标 —— 残差流压制没开，或者这份日志是旧的。'
    }));
    stBody.appendChild(stWrap);
    stBody.appendChild(el('p', { class: 'diagnose', id: 'streamDiag', hidden: true }));
    streamCard.appendChild(stBody);
    wrap.appendChild(streamCard);

    /* 采样 */
    var sampleCard = el('section', { class: 'card', 'aria-labelledby': 'h-sample' });
    var smh = el('div', { class: 'card-head' });
    smh.appendChild(el('h2', { class: 'card-title', id: 'h-sample', text: '采样预览' }));
    smh.appendChild(el('p', { class: 'card-desc', text: '训练中定期出图，用来判断模型有没有学到东西' }));
    smh.appendChild(el('span', { class: 'push' }));
    var cols = sampleCols();
    var colsBox = el('label', { class: 'sample-cols', title: '一行放几张采样图' });
    colsBox.appendChild(el('span', { text: '一行' }));
    colsBox.appendChild(el('input', {
      type: 'range', id: 'sampleCols', min: '4', max: '8', step: '1',
      value: String(cols), 'aria-label': '一行显示几张采样图'
    }));
    colsBox.appendChild(el('span', { class: 'mono', id: 'sampleColsVal', text: cols + ' 张' }));
    smh.appendChild(colsBox);
    var sw = el('button', {
      class: 'switch', type: 'button', role: 'switch', id: 'sampleToggle', 'aria-checked': 'true',
      'aria-label': '显示采样图'
    });
    sw.appendChild(el('i', { class: 'switch-knob' }));
    sw.appendChild(el('span', { class: 'switch-text', text: '显示' }));
    smh.appendChild(sw);
    sampleCard.appendChild(smh);
    var sbody = el('div', { class: 'card-body' });
    var wall = el('div', { class: 'sample-wall', id: 'sampleWall' });
    wall.appendChild(el('p', {
      class: 'empty',
      text: '还没有采样图。训练开起来、采样间隔设在 100 以内，这里会按步数分组出图。'
    }));
    sbody.appendChild(wall);
    sampleCard.appendChild(sbody);
    wrap.appendChild(sampleCard);

    /* 当前进度 */
    var phaseCard = el('section', { class: 'card phase-card', id: 'phaseCard', dataset: { level: 'ok' }, 'aria-labelledby': 'h-phase' });
    var ph = el('div', { class: 'card-head' });
    ph.appendChild(el('h2', { class: 'card-title', id: 'h-phase', text: '当前进度' }));
    ph.appendChild(el('p', { class: 'card-desc', text: '采样到第几步、编码到第几层、多久没动静都在这里，不用去日志里翻' }));
    ph.appendChild(el('span', { class: 'push' }));
    ph.appendChild(el('span', { class: 'phase-chip', id: 'phaseChip', dataset: { level: 'ok' }, text: '—' }));
    phaseCard.appendChild(ph);
    var phBody = el('div', { class: 'card-body' });
    var phTop = el('div', { class: 'phase-top' });
    phTop.appendChild(el('span', { class: 'phase-name', id: 'phaseName', text: '—' }));
    phTop.appendChild(el('b', { class: 'phase-pct', id: 'phasePct', text: '—' }));
    phBody.appendChild(phTop);
    var phBarBox = el('div', { class: 'phase-bar', id: 'phaseBarBox', role: 'progressbar', 'aria-label': '当前阶段进度', 'aria-valuemin': '0', 'aria-valuemax': '100' });
    phBarBox.appendChild(el('i', { id: 'phaseBar' }));
    phBody.appendChild(phBarBox);
    var phFoot = el('div', { class: 'phase-foot' });
    phFoot.appendChild(el('span', { id: 'phaseStep', text: '—' }));
    phFoot.appendChild(el('span', { class: 'mono', id: 'phaseExtra' }));
    phFoot.appendChild(el('span', { class: 'right mono', id: 'phaseRate', text: '—' }));
    phBody.appendChild(phFoot);
    phBody.appendChild(el('p', { class: 'phase-note', id: 'phaseNote', text: '采样和载入底模的细粒度进度，数字不动就是卡住了。' }));
    phaseCard.appendChild(phBody);
    wrap.appendChild(phaseCard);

    /* 日志 */
    var logCard = el('section', { class: 'card', 'aria-labelledby': 'h-log' });
    var lgh = el('div', { class: 'card-head' });
    lgh.appendChild(el('h2', { class: 'card-title', id: 'h-log', text: '日志' }));
    lgh.appendChild(el('span', { class: 'push' }));
    var tools = el('div', { class: 'log-tools', role: 'group', 'aria-label': '日志筛选' });
    [['all', '全部'], ['issue', '只看问题'], ['step', '步数行']].forEach(function (p, i) {
      tools.appendChild(el('button', {
        class: 'log-chip' + (i === 0 ? ' is-on' : ''), type: 'button',
        dataset: { log: p[0] }, 'aria-pressed': i === 0 ? 'true' : 'false', text: p[1]
      }));
    });
    var pause = el('button', { class: 'log-chip', type: 'button', id: 'logPause', 'aria-pressed': 'false', text: '暂停滚动' });
    tools.appendChild(pause);
    lgh.appendChild(tools);
    lgh.appendChild(el('span', { class: 'hint', id: 'logNote', text: '末尾跟随' }));
    var alertBox = el('p', { class: 'log-alert', id: 'logAlert', hidden: true });
    alertBox.appendChild(el('span', { id: 'logAlertText' }));
    var alertClose = el('button', { class: 'icon-btn icon-btn-sm', type: 'button', id: 'logAlertClose', 'aria-label': '收起这条提示', text: '×' });
    alertBox.appendChild(alertClose);
    lgh.appendChild(alertBox);
    logCard.appendChild(lgh);
    var logBody = el('div', { class: 'card-body tight' });
    logBody.appendChild(el('pre', { class: 'log', id: 'logView', 'aria-live': 'off', tabindex: '0' }));
    logBody.appendChild(el('p', { class: 'sr', id: 'logSr', 'aria-live': 'polite' }));
    logCard.appendChild(logBody);
    wrap.appendChild(logCard);

    host.appendChild(wrap);

    /* 弹层：挂到 body，避免被卡片布局限制 */
    if (!$('failBox')) {
      var fail = el('dialog', { id: 'failBox', class: 'dlg fail-dialog' });
      var fh = el('div', { class: 'fail-head' });
      fh.appendChild(el('span', { class: 'fail-mark', 'aria-hidden': 'true', text: '!' }));
      fh.appendChild(el('h3', { id: 'failTitle', text: '训练中断' }));
      fail.appendChild(fh);
      fail.appendChild(el('p', { class: 'fail-why', id: 'failWhy' }));
      fail.appendChild(el('pre', { class: 'fail-tail', id: 'failTail' }));
      var ff = el('div', { class: 'dlg-act' });
      ff.appendChild(el('button', { class: 'btn', type: 'button', id: 'failLogBtn', text: '看完整日志' }));
      ff.appendChild(el('button', { class: 'btn btn-primary', type: 'button', id: 'failOkBtn', text: '知道了' }));
      fail.appendChild(ff);
      document.body.appendChild(fail);
    }
    if (!$('lightbox')) {
      var lb = el('dialog', { id: 'lightbox', class: 'lightbox' });
      lb.appendChild(el('button', { class: 'icon-btn close', type: 'button', id: 'lbClose', 'aria-label': '关闭', text: '关闭' }));
      lb.appendChild(el('img', { id: 'lbImg', alt: '' }));
      lb.appendChild(el('p', { class: 'mono cap', id: 'lbCap' }));
      document.body.appendChild(lb);
    }
  }

  function wire() {
    // 采样开关：role=switch 按钮
    $('sampleToggle').addEventListener('click', function () {
      S.sampleOn = $('sampleToggle').getAttribute('aria-checked') !== 'true';
      $('sampleToggle').setAttribute('aria-checked', S.sampleOn ? 'true' : 'false');
      App.$('.switch-text', $('sampleToggle')).textContent = S.sampleOn ? '显示' : '收起';
      S.sampleSig = '';
      renderSamples();
    });

    $('runSelect').addEventListener('change', function (ev) {
      S.sampleSig = '';
      loadRun(ev.target.value, true);
    });

    App.$$('.log-chip[data-log]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        S.logMode = btn.dataset.log;
        App.$$('.log-chip[data-log]').forEach(function (b) {
          var on = b === btn;
          b.classList.toggle('is-on', on);
          b.setAttribute('aria-pressed', on ? 'true' : 'false');
        });
        renderLog(true);
        var sr = $('logSr');
        if (sr) sr.textContent = S.logMode === 'all' ? '显示全部日志' : btn.textContent + ' 已开启';
      });
    });

    var pauseBtn = $('logPause');
    if (pauseBtn) {
      pauseBtn.addEventListener('click', function () {
        S.logPause = !S.logPause;
        pauseBtn.setAttribute('aria-pressed', S.logPause ? 'true' : 'false');
        pauseBtn.textContent = S.logPause ? '继续滚动' : '暂停滚动';
        $('logNote').textContent = S.logPause ? '已暂停（日志仍在接收）' : '末尾跟随';
        if (!S.logPause) renderLog(true);
      });
    }

    $('logAlertClose').addEventListener('click', function () {
      // 服务端每轮都会把同样的告警重新算出来，记住已收起的那条，内容变了才再弹
      S.alertSeen = S.alertCur || '';
      $('logAlert').hidden = true;
    });

    // 一行几张：拖动就重排，不重新拉接口
    var colsIn = $('sampleCols');
    if (colsIn) {
      colsIn.addEventListener('input', function () {
        var n = parseInt(this.value, 10);
        var v = n >= 4 && n <= 8 ? n : 5;
        $('sampleColsVal').textContent = v + ' 张';
        App.store.set('sampleCols', v);
        S.sampleSig = '';
        renderSamples();
      });
    }

    // 灯箱里左右箭头翻图，Esc 关窗由 dialog 自己处理
    document.addEventListener('keydown', function (ev) {
      var dlg = $('lightbox');
      if (!dlg || !dlg.open) return;
      if (ev.key === 'ArrowLeft') {
        ev.preventDefault();
        stepLightbox(-1);
      } else if (ev.key === 'ArrowRight') {
        ev.preventDefault();
        stepLightbox(1);
      }
    });

    $('lbClose').addEventListener('click', function () { $('lightbox').close(); });
    $('lightbox').addEventListener('click', function (ev) {
      if (ev.target === $('lightbox')) $('lightbox').close();
    });
    $('failOkBtn').addEventListener('click', function () { $('failBox').close(); });
    $('failLogBtn').addEventListener('click', function () {
      $('failBox').close();
      var log = $('logView');
      if (log) {
        log.scrollTop = log.scrollHeight;
        log.focus();
      }
    });

    if (!window.DanluChart) return;
    lossChart = new window.DanluChart($('lossChart'), {
      theme: chartTheme(),
      emptyEl: $('lossEmpty'),
      series: lossSeries(),
      yZoom: S.yZoom > 1.01 ? S.yZoom : null,
      yWindow: S.yWindow > 0 ? S.yWindow : null
    });
    $('lossChart').addEventListener('yzoom', function () {
      // 双击图表复位：滑条回到自动，偏好一起存下来
      S.yZoom = 1;
      saveChartPref();
      syncYZoom();
    });
    // 滚轮/拖拽改的是 chart 内部状态，副标题得靠事件跟着走，否则要等下一次轮询才更新
    $('lossChart').addEventListener('xzoom', function () {
      refreshYZoomLabel();
    });
    lrChart = new window.DanluChart($('lrChart'), {
      theme: chartTheme(), emptyEl: $('lrEmpty'), series: lrSeries()
    });
    gradChart = new window.DanluChart($('gradChart'), {
      theme: chartTheme(), emptyEl: $('gradEmpty'), series: gradSeries()
    });
    streamChart = new window.DanluChart($('streamChart'), {
      theme: chartTheme(), emptyEl: $('streamEmpty'), series: streamSeries()
    });

    loadChartPref();
    var wr = $('yWindowSel');
    if (wr) {
      wr.addEventListener('change', function (ev) {
        S.yWindow = Math.max(0, Number(ev.target.value) || 0);
        saveChartPref();
        syncYWindow();
      });
    }
    var yr = $('yZoomRange');
    if (yr) {
      yr.addEventListener('input', function (ev) {
        S.yZoom = Number(ev.target.value);
        saveChartPref();
        syncYZoom();
      });
    }
    syncYWindow();
    syncYZoom();
    var sr2 = $('smoothRange');
    var fr = $('fadeRange');
    if (sr2) {
      sr2.value = String(S.smooth);
      sr2.addEventListener('input', function (ev) {
        S.smooth = Number(ev.target.value);
        saveChartPref();
        applyChartPrefs();
      });
    }
    if (fr) {
      fr.value = String(S.fade);
      fr.addEventListener('input', function (ev) {
        S.fade = Number(ev.target.value);
        saveChartPref();
        applyChartPrefs();
      });
    }

    document.addEventListener('themechange', onTheme);
  }

  function onTheme() {
    var theme = chartTheme();
    if (lossChart) { lossChart.opts.series = lossSeries(); lossChart.setTheme(theme); }
    if (lrChart) { lrChart.opts.series = lrSeries(); lrChart.setTheme(theme); }
    if (gradChart) { gradChart.opts.series = gradSeries(); gradChart.setTheme(theme); }
    if (streamChart) { streamChart.opts.series = streamSeries(); streamChart.setTheme(theme); }
  }

  function start() {
    var r = App.currentRoute();
    var wanted = r.query.get('run') || '';
    renderGpu();
    startGpuTimer();
    if (S.runsTimer) clearInterval(S.runsTimer);
    // 面板开着的时候新起的 run 只有在刷新后才能看到；每 20 秒重拉一次列表
    S.runsTimer = setInterval(refreshRuns, 20000);

    return App.api('/api/bootstrap', { timeout: 25000 }).then(function (data) {
      var runs = (data && data.runs) || [];
      fillRuns(runs);

      var target = null;
      if (wanted) {
        // 分享出来的链接可能只有 run 名（probe-at-zero），而下拉的值是完整 rel（webui/probe-at-zero）
        var hit = null;
        runs.forEach(function (x) { if (!hit && (x.rel === wanted || x.name === wanted)) hit = x; });
        if (hit) {
          target = hit.rel;
        } else {
          $('runSelect').appendChild(el('option', {
            value: wanted, text: String(wanted).split('/').pop() + ' · 等待落盘'
          }));
          target = wanted;
        }
      } else {
        var act = null;
        runs.forEach(function (x) { if (!act && x.active) act = x; });
        target = act ? act.rel : runs[0] ? runs[0].rel : null;
      }

      if (target) {
        $('runSelect').value = target;
        return loadRun(target, false).then(function () { renderRunMeta(); });
      }
      document.body.classList.add('no-run');
      $('emptyRun').hidden = false;
      setStatus(false, '空闲');
      renderSpec();
      renderMetrics();
      $('runMeta').textContent = '没有训练记录。先回参数页点火。';
      return null;
    }).catch(function (e) {
      setStatus(false, '接不上后端', 'error');
      $('runMeta').textContent = String((e && e.message) || e);
      var er = $('emptyRun');
      if (er) er.hidden = false;
    });
  }

  function stop() {
    S.gen += 1;
    abortReqs();
    if (S.timer) clearTimeout(S.timer);
    if (S.gpuTimer) clearInterval(S.gpuTimer);
    if (S.runsTimer) clearInterval(S.runsTimer);
    S.timer = 0;
    S.gpuTimer = 0;
    S.runsTimer = 0;
  }

  App.onRoute(function (r) {
    if (r.view !== 'monitor') { stop(); return; }
    var host = document.getElementById('view');
    if (!host) return;
    var wantRun = r.query.get('run') || '';
    if (host.dataset.mounted === 'monitor') {
      // 同一视图内换 ?run=：不重挂，只换 run
      if (wantRun && wantRun !== S.rel) {
        var sel = $('runSelect');
        if (sel) {
          var has = Array.prototype.some.call(sel.childNodes, function (o) {
            return o.nodeType === 1 && o.value === wantRun;
          });
          if (!has) sel.appendChild(el('option', { value: wantRun, text: String(wantRun).split('/').pop() }));
          sel.value = wantRun;
        }
        loadRun(wantRun, false);
      }
      return;
    }
    host.dataset.mounted = 'monitor';
    buildDom(host);
    wire();
    start();
  });

  // v3 增强层只读这份状态，不再自己轮询同一批接口
  App.monState = S;
})();
