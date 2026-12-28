/* 丹炉 v3 · 监控页增强层（只加不改）
 *
 * 在 monitor.js 之上叠加：训练概览（进度 + KPI）、吞吐 / 显存曲线、训练健康、
 * 最近指标表、日志搜索、损失曲线全屏观察。不改任何已有 DOM id / class，
 * 不碰停止 / 点火等动作。
 *
 * 数据直接读 monitor.js 暴露的 App.monState —— 它已经在轮询 /api/run、/api/gpu、
 * /api/progress，这一层不再自己发请求，两边显示的也永远是同一份数字。
 */
(function () {
  'use strict';

  var App = window.App;
  if (!App || !App.el || !window.DanluChart || !App.monState) return;
  var el = App.el;
  var $ = function (id) { return document.getElementById(id); };

  var S = {
    root: null,
    rows: [],
    cfg: null,
    total: 0,
    datasetInfo: null,
    active: false,
    gpu: null,
    prog: null,
    syncTimer: 0,
    tick: 0,
    charts: null,
    query: '',
    logSig: '',
    dataSig: ''
  };

  var KPIS = [
    ['速度', 'v3Speed', 'v3SpeedNote', '最近 12 行的平均每步秒数'],
    ['吞吐', 'v3Through', 'v3ThroughNote', '最近 12 行的平均 token/s、TFLOPS 与 MFU'],
    ['LOSS', 'v3Loss', 'v3LossNote', '趋势值（EMA，和损失曲线里那条趋势线同源）；下面一行是这一步的原始 loss 与全程最低值'],
    ['梯度范数', 'v3Grad', 'v3GradNote', '趋势值（EMA）；下面一行是这一步的原始梯度范数'],
    ['显存峰值', 'v3Vram', 'v3VramNote', '这段时间里 torch 分配的峰值'],
    ['GPU', 'v3Gpu', 'v3GpuNote', '显卡利用率、温度、功耗与显存（nvidia-smi）']
  ];

  function inMonitor() {
    return document.documentElement.dataset.view === 'monitor' &&
      !!document.querySelector('.mon');
  }

  function cssVar(name, fb) {
    var v = App.cssVar(name);
    return v || fb;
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
      font: '"Cascadia Mono", Consolas, monospace'
    };
  }

  function num(v, digits) {
    var n = Number(v);
    return isFinite(n) ? n.toFixed(digits === undefined ? 3 : digits) : '—';
  }

  function fmtDur(sec) {
    var n = Number(sec);
    if (!isFinite(n) || n < 0) return '—';
    if (n < 60) return Math.round(n) + ' 秒';
    if (n < 3600) return Math.round(n / 60) + ' 分';
    var h = Math.floor(n / 3600);
    var m = Math.round((n % 3600) / 60);
    return h + ' 时 ' + m + ' 分';
  }

  function fmtClock(sec) {
    var n = Math.max(0, Math.floor(Number(sec) || 0));
    var h = Math.floor(n / 3600);
    var m = Math.floor((n % 3600) / 60);
    var s = n % 60;
    var pad = function (x) { return (x < 10 ? '0' : '') + x; };
    return (h ? h + ':' : '') + pad(m) + ':' + pad(s);
  }

  function fmtClockOfDay(ms) {
    var d = new Date(ms);
    var now = new Date();
    var pad = function (x) { return (x < 10 ? '0' : '') + x; };
    var t = pad(d.getHours()) + ':' + pad(d.getMinutes());
    var sameDay = d.getFullYear() === now.getFullYear() && d.getMonth() === now.getMonth() && d.getDate() === now.getDate();
    return sameDay ? t : (d.getMonth() + 1) + '-' + d.getDate() + ' ' + t;
  }

  // 最近 n 行的均值：单步的吞吐 / 算力跟着这一批数据抖，均值才看得出档位
  function tailMean(rows, key, n) {
    var tail = rows.slice(-(n || 12));
    var sum = 0;
    var c = 0;
    for (var i = 0; i < tail.length; i++) {
      var v = Number(tail[i][key]);
      if (isFinite(v)) { sum += v; c += 1; }
    }
    return c ? sum / c : NaN;
  }

  function setText(id, text) {
    var n = $(id);
    if (n) n.textContent = text;
  }

  function setTone(id, tone) {
    var n = $(id);
    if (n) n.dataset.tone = tone;
  }

  /* ---------------------------------------------------------- DOM */
  function card(title, desc, body) {
    var sec = el('section', { class: 'card v3-card' });
    var head = el('div', { class: 'card-head' });
    head.appendChild(el('h2', { class: 'card-title', text: title }));
    head.appendChild(el('p', { class: 'card-desc', text: desc }));
    sec.appendChild(head);
    sec.appendChild(body);
    return sec;
  }

  function chartCard(title, desc, canvasId, emptyId, note) {
    var wrap = el('div', { class: 'chart-wrap' });
    wrap.appendChild(el('canvas', { id: canvasId }));
    wrap.appendChild(el('p', { class: 'empty', id: emptyId, text: '等第一行指标。' }));
    var body = el('div', { class: 'card-body' }, [wrap]);
    if (note) body.appendChild(el('p', { class: 'v3-note', text: note }));
    return card(title, desc, body);
  }

  function build(root) {
    if (root.querySelector('.v3-hero')) { makeCharts(); return; }
    buildDom(root);
    makeCharts();
  }

  function makeCharts() {
    if (S.charts || !$('v3ThrCanvas') || !$('v3VramCanvas')) return;
    S.charts = {
      thr: new window.DanluChart($('v3ThrCanvas'), {
        theme: chartTheme(),
        emptyEl: $('v3ThrEmpty'),
        series: [
          { key: 'tokens_per_s', label: 'token/s', color: cssVar('--accent', '#b0482c'), width: 1.6, alpha: 1, keepAlpha: true },
          { key: 'step_time', label: '秒/步', color: cssVar('--chart-grad', '#3d6b8e'), width: 1.2, dash: [4, 3], axis: 'r' }
        ]
      }),
      vram: new window.DanluChart($('v3VramCanvas'), {
        theme: chartTheme(),
        emptyEl: $('v3VramEmpty'),
        series: [
          { key: 'vram_peak_alloc', label: '分配峰值', color: cssVar('--accent', '#b0482c'), width: 1.6, alpha: 1, keepAlpha: true },
          { key: 'vram_peak_reserved', label: '保留峰值', color: cssVar('--chart-ema', '#a8a08e'), width: 1.2, dash: [4, 3] },
          { key: 'vram_device', label: '设备占用', color: cssVar('--chart-grad', '#3d6b8e'), width: 1.2, axis: 'r' }
        ]
      })
    };
  }

  function fmtPass(v) {
    var n = Number(v);
    if (!isFinite(n) || n <= 0) return '0';
    if (n < 10) return n.toFixed(2).replace(/\.?0+$/, '');
    return n.toFixed(1).replace(/\.0$/, '');
  }

  function calcSamplesSeen(rows) {
    if (!rows || !rows.length) return { seen: 0, exact: false };
    var last = rows[rows.length - 1];
    var logged = Number(last && last.samples_seen);
    if (isFinite(logged) && logged > 0) return { seen: logged, exact: true };
    var sum = 0;
    var ok = false;
    for (var i = 0; i < rows.length; i++) {
      var cur = Number(rows[i].step) || 0;
      var prev = i > 0 ? (Number(rows[i - 1].step) || 0) : 0;
      var dStep = Math.max(0, cur - prev);
      var sps = Number(rows[i].samples_per_s);
      var st = Number(rows[i].step_time);
      if (dStep > 0 && isFinite(sps) && isFinite(st) && sps > 0 && st > 0) {
        sum += sps * st * dStep;
        ok = true;
      }
    }
    return { seen: ok ? sum : 0, exact: false };
  }

  function buildDom(root) {

    var hero = el('section', { class: 'v3-hero', 'aria-label': '训练概览' });
    hero.appendChild(el('div', { class: 'v3-hero-main' }, [
      el('div', { class: 'v3-hero-top' }, [
        el('span', { class: 'v3-hero-label', text: '训练进度' }),
        el('b', { class: 'mono', id: 'v3Pct', text: '0%' })
      ]),
      el('div', {
        class: 'progress big', id: 'v3BarBox', role: 'progressbar',
        'aria-label': '训练进度', 'aria-valuemin': '0', 'aria-valuemax': '100'
      }, [el('i', { id: 'v3Bar' })]),
      el('div', { class: 'v3-hero-foot' }, [
        el('span', { class: 'mono', id: 'v3Step', text: '0 / 0 步' }),
        el('span', { class: 'push' }),
        el('span', { class: 'mono', id: 'v3Eta', text: '—' })
      ]),
      el('div', { class: 'v3-hero-epoch mono', id: 'v3Epoch', hidden: true })
    ]));
    var kpis = el('div', { class: 'v3-kpis', id: 'v3Kpis' });
    KPIS.forEach(function (p) {
      kpis.appendChild(el('div', { class: 'v3-kpi', title: p[3] }, [
        el('span', { class: 'k', text: p[0] }),
        el('b', { class: 'mono', id: p[1], text: '—' }),
        el('i', { class: 'mono', id: p[2], text: '—' })
      ]));
    });
    hero.appendChild(kpis);

    var grid = el('div', { class: 'v3-grid-2' });
    grid.appendChild(chartCard('吞吐与步时', 'token/s（左轴）与每步秒数（右轴）', 'v3ThrCanvas', 'v3ThrEmpty'));
    grid.appendChild(chartCard('显存曲线', '分配峰值 / 保留峰值 / 设备占用（GiB）', 'v3VramCanvas', 'v3VramEmpty',
      '设备占用是训练进程读驱动的数（total − free，含 CUDA 上下文），和上面显卡卡片的 nvidia-smi 数字不同源。'));

    var healthBody = el('div', { class: 'card-body' });
    healthBody.appendChild(el('div', { class: 'v3-badges', id: 'v3Badges' }));
    healthBody.appendChild(el('dl', { class: 'v3-facts', id: 'v3Facts' }));
    var health = card('训练健康', '非有限步、跳步、停滞、掉速和温度都在这里', healthBody);
    var hh = health.querySelector('.card-head');
    hh.appendChild(el('span', { class: 'push' }));
    hh.appendChild(el('span', { class: 'hint', id: 'v3HealthChip', dataset: { tone: 'dim' }, text: '—' }));

    var tableBody = el('div', { class: 'card-body' });
    var tw = el('div', { class: 'v3-table-wrap' });
    var table = el('table', { class: 'v3-table' });
    var thead = el('thead');
    var hr = el('tr');
    ['步', '用时', 'loss', 'grad_norm', 'lr', '秒/步', 'token/s', '显存峰值'].forEach(function (h) {
      hr.appendChild(el('th', { text: h }));
    });
    thead.appendChild(hr);
    table.appendChild(thead);
    table.appendChild(el('tbody', { id: 'v3Rows' }));
    tw.appendChild(table);
    tableBody.appendChild(tw);
    var tableCard = card('最近指标', '最新 25 行，新的在上', tableBody);

    var top = root.querySelector('.mon-top');
    if (top) root.insertBefore(hero, top);
    else root.insertBefore(hero, root.firstChild);

    var anchor = root.querySelector('.mon-strip');
    [grid, health, tableCard].forEach(function (node) {
      if (anchor && anchor.nextSibling) root.insertBefore(node, anchor.nextSibling);
      else if (anchor) root.appendChild(node);
      else root.appendChild(node);
      anchor = node;
    });

    /* 日志搜索：只读 logView 的文本，不改它的渲染 */
    var view = root.querySelector('#logView');
    var logCard = view && view.closest('.card');
    if (logCard) {
      var lh = logCard.querySelector('.card-head');
      var box = el('label', { class: 'v3-log-search' });
      box.appendChild(el('span', { text: '搜索' }));
      var input = el('input', {
        class: 'ctl', type: 'search', id: 'v3LogQuery',
        placeholder: '关键字，例如 OOM / step / CacheMiss', 'aria-label': '搜索日志'
      });
      box.appendChild(input);
      if (lh) lh.appendChild(box);
      var result = el('pre', { class: 'log v3-log-result', id: 'v3LogResult', hidden: true });
      var lb = logCard.querySelector('.card-body');
      if (lb) lb.appendChild(result);
      input.addEventListener('input', function () {
        S.query = input.value.trim();
        renderLog();
      });
    }

    /* 「这次训练」里补一行训练分辨率（TARGET_AREA + RESOLUTION_MODE） */
    var spec = root.querySelector('.mon-right .spec');
    if (spec && !spec.querySelector('#v3Res')) {
      var resRow = el('div', { class: 'wide' });
      resRow.appendChild(el('dt', { text: '分辨率' }));
      resRow.appendChild(el('dd', { class: 'mono clip', id: 'v3Res', text: '—' }));
      spec.appendChild(resRow);
    }

  }

  /* ---------------------------------------------------------- 渲染 */
  // 和读数条同一个算法：最近 12 行首尾的时间差 ÷ 步数差，两处永远显示同一个速度
  function avgStepTime(rows) {
    var tail = rows.slice(-12);
    if (tail.length >= 2) {
      var a = tail[0];
      var b = tail[tail.length - 1];
      var ds = Number(b.step) - Number(a.step);
      var dt = Number(b.time) - Number(a.time);
      if (ds > 0 && dt > 0) return dt / ds;
    }
    var sum = 0;
    var n = 0;
    tail.forEach(function (r) {
      var v = Number(r.step_time);
      if (isFinite(v) && v > 0) { sum += v; n += 1; }
    });
    return n ? sum / n : NaN;
  }

  function renderRes() {
    var node = $('v3Res');
    if (!node) return;
    var cfg = S.cfg || {};
    var area = Number(cfg.TARGET_AREA);
    var mode = cfg.RESOLUTION_MODE ? String(cfg.RESOLUTION_MODE) : '';
    if (!isFinite(area) || area <= 0) {
      node.textContent = '—';
      node.title = '这条 run 的配置快照里没有 TARGET_AREA';
      return;
    }
    var side = Math.round(Math.sqrt(area));
    node.textContent = '≈' + side + '×' + side + '（面积 ' + Math.round(area) + '）' + (mode ? ' · ' + mode : '');
    node.title = 'TARGET_AREA=' + Math.round(area) + (mode ? '，RESOLUTION_MODE=' + mode : '') +
      '：按原图比例缩放到这个面积，实际宽高随图片比例变化';
  }

  function renderData() {
    var rows = S.rows;
    var last = rows.length ? rows[rows.length - 1] : null;
    var step = last ? Number(last.step) || 0 : 0;
    var total = Number(S.total || (S.cfg && S.cfg.STEPS) || 0);
    var pct = total ? Math.min(100, (step / total) * 100) : 0;
    var speed = avgStepTime(rows);
    var left = total ? Math.max(0, total - step) : 0;

    setText('v3Pct', total ? pct.toFixed(1) + '%' : '—');
    setText('v3Step', step + ' / ' + (total || 0) + ' 步');
    var eta = '—';
    if (isFinite(speed) && total) {
      eta = left
        ? '剩余 ' + fmtDur(left * speed) + ' · 预计 ' + fmtClockOfDay(Date.now() + left * speed * 1000)
        : '已完成';
    }
    setText('v3Eta', eta);
    var bar = $('v3Bar');
    if (bar) bar.style.width = pct + '%';
    var box = $('v3BarBox');
    if (box) box.setAttribute('aria-valuenow', String(Math.round(pct)));

    var ss = calcSamplesSeen(rows);
    var perStep = (step > 0 && ss.seen > 0) ? (ss.seen / step) : 0;
    var dsInfo = S.datasetInfo || {};
    var dsImages = Number(dsInfo.images || 0);
    var kohyaImages = Number(dsInfo.kohya_images || 0);
    var epochEl = $('v3Epoch');
    if (epochEl) {
      if (dsImages > 0 && step > 0 && ss.seen > 0) {
        var donePass = ss.seen / dsImages;
        var estPass = total > 0 ? (perStep * total / dsImages) : 0;
        var txt = (ss.exact ? '每图 ' : '每图约 ') + fmtPass(donePass)
          + (estPass > 0 ? ' / 预计 ' + fmtPass(estPass) : '')
          + ' 遍（' + dsImages + ' 张 · ' + num(perStep, 1) + ' 张/步）';
        if (kohyaImages > dsImages) {
          txt += ' · 加权 ' + fmtPass(ss.seen / kohyaImages) + ' 轮';
        }
        epochEl.textContent = txt;
        epochEl.hidden = false;
      } else if (dsImages > 0) {
        epochEl.textContent = '数据集 ' + dsImages + ' 张，等首步统计遍数';
        epochEl.hidden = false;
      } else {
        epochEl.hidden = true;
      }
    }

    setText('v3Speed', isFinite(speed) ? speed.toFixed(2) + ' 秒/步' : '—');
    setText('v3SpeedNote', rows.length > 1
      ? '最近 ' + Math.min(12, rows.length) + ' 行均值'
      : '等第二行指标');
    if (last) {
      var tok = tailMean(rows, 'tokens_per_s', 12);
      var tf = tailMean(rows, 'tflops', 12);
      var mf = tailMean(rows, 'mfu', 12);
      setText('v3Through', isFinite(tok) ? Math.round(tok) + ' token/s' : '—');
      var perStepSuffix = perStep > 0 ? ' · ' + num(perStep, 1) + ' 张/步' : '';
      setText('v3ThroughNote', isFinite(tf)
        ? num(tf, 1) + ' TFLOPS · MFU ' + (isFinite(mf) ? (mf * 100).toFixed(0) + '%' : '—') + perStepSuffix
        : (isFinite(Number(last.samples_per_s)) ? num(last.samples_per_s, 3) + ' 张/秒' + perStepSuffix : '—'));

      var best = Infinity;
      for (var i = 0; i < rows.length; i++) {
        var lv = Number(rows[i].loss);
        if (isFinite(lv) && lv < best) best = lv;
      }
      var raw = Number(last.loss);
      var ema = Number(last.task_ema);
      if (!isFinite(ema)) ema = Number(last._ema);
      setText('v3Loss', isFinite(ema) ? num(ema, 4) : (isFinite(raw) ? num(raw, 4) : '—'));
      setText('v3LossNote', isFinite(raw)
        ? '原始 ' + num(raw, 4) + (isFinite(best) ? ' · 最低 ' + num(best, 4) : '')
        : '—');

      var graw = Number(last.grad_norm);
      var gema = Number(last._gema);
      setText('v3Grad', isFinite(gema) ? num(gema, 4) : (isFinite(graw) ? num(graw, 4) : '—'));
      setText('v3GradNote', isFinite(graw)
        ? '原始 ' + num(graw, 4) + ' · loss_scale ' + num(last.loss_scale, 0)
        : 'loss_scale ' + num(last.loss_scale, 0));

      setText('v3Vram', isFinite(Number(last.vram_peak_alloc))
        ? num(last.vram_peak_alloc, 2) + ' GiB' : '—');
      setText('v3VramNote', isFinite(Number(last.vram_peak_reserved))
        ? '保留 ' + num(last.vram_peak_reserved, 2) + ' · 设备 ' + num(last.vram_device, 2)
        : '—');
    } else {
      ['v3Through', 'v3Loss', 'v3Grad', 'v3Vram'].forEach(function (id) { setText(id, '—'); });
      ['v3ThroughNote', 'v3LossNote', 'v3GradNote', 'v3VramNote'].forEach(function (id) { setText(id, '—'); });
    }

    renderRes();
    renderTable();
    if (S.charts) {
      S.charts.thr.setData(rows);
      S.charts.vram.setData(rows);
    }
  }

  function renderGpu() {
    var g = S.gpu;
    if (!g || !g.ok) {
      setText('v3Gpu', '—');
      setText('v3GpuNote', g && g.error ? '读不到显卡' : '没有可用的 NVIDIA 显卡');
      return;
    }
    setText('v3Gpu', g.util == null ? '—' : Math.round(g.util) + '%');
    setText('v3GpuNote', (g.temp == null ? '—' : Math.round(g.temp) + ' °C') + ' · ' +
      (g.power == null ? '—' : Math.round(g.power) + ' W') + ' · ' +
      (g.mem_used == null ? '—' : (g.mem_used / 1024).toFixed(1) + '/' + (g.mem_total / 1024).toFixed(0) + ' GB'));
    setTone('v3Gpu', g.temp != null && g.temp >= 85 ? 'warn' : 'ok');
  }

  function badge(text, tone) {
    return el('span', { class: 'v3-badge', dataset: { tone: tone || 'dim' }, text: text });
  }

  function renderHealth() {
    var box = $('v3Badges');
    var facts = $('v3Facts');
    if (!box || !facts) return;
    App.clear(box);
    App.clear(facts);
    var last = S.rows.length ? S.rows[S.rows.length - 1] : null;
    var worst = 'ok';

    function add(text, tone) {
      box.appendChild(badge(text, tone));
      if (tone === 'bad') worst = 'bad';
      else if (tone === 'warn' && worst !== 'bad') worst = 'warn';
    }

    if (!last) {
      add('等第一行指标', 'dim');
    } else {
      var nf = Number(last.nonfinite_steps) || 0;
      add('非有限步 ' + nf, nf > 0 ? 'bad' : 'ok');
      var sk = Number(last.skipped_steps) || 0;
      add('跳步 ' + sk, sk > 0 ? 'warn' : 'ok');
      var nfp = Number(last.nonfinite_params) || 0;
      if (nfp > 0) add('非有限参数 ' + nfp, 'bad');
      add('loss_scale ' + num(last.loss_scale, 0), 'dim');
    }
    // 进程不在了之后日志本来就不动，「多久没输出」不再等于卡住；判据跟后端自己的 level 走
    var stalled = S.active && S.prog && isFinite(Number(S.prog.stalled_s)) ? Number(S.prog.stalled_s) : null;
    if (stalled != null) {
      var lv = S.prog.level;
      if (lv === 'stuck') add('像卡住了 · ' + Math.round(stalled) + ' 秒没动', 'bad');
      else if (lv === 'slow') add('偏慢 · ' + Math.round(stalled) + ' 秒没动', 'warn');
      else add('上次输出 ' + Math.round(stalled) + ' 秒前', 'ok');
    }
    if (S.gpu && S.gpu.ok && S.gpu.temp != null) {
      add('温度 ' + Math.round(S.gpu.temp) + ' °C', S.gpu.temp >= 85 ? 'warn' : 'ok');
    }
    var lastStep = last ? Number(last.step) || 0 : 0;
    var total = Number(S.total || (S.cfg && S.cfg.STEPS) || 0);
    var finished = total > 0 && lastStep >= total;
    if (S.active) add('训练中', 'ok');
    else if (S.rows.length) add(finished ? '已完成' : '已停止', 'dim');

    var chip = $('v3HealthChip');
    if (chip) {
      chip.textContent = worst === 'bad' ? '有异常' : worst === 'warn' ? '要留意' : '正常';
      chip.dataset.tone = worst === 'bad' ? 'bad' : worst === 'warn' ? 'warn' : 'ok';
    }

    // 整条 run 都是 0 的项说明这次没用到这项功能，写「未用到」比写 0 诚实
    function unused(key) {
      if (!S.rows.length) return false;
      for (var i = 0; i < S.rows.length; i++) {
        var v = Number(S.rows[i][key]);
        if (isFinite(v) && v !== 0) return false;
      }
      return true;
    }

    function fact(label, key, text, title) {
      var off = unused(key);
      pairs.push([label, off ? '未用到' : text, off, title]);
    }

    var pairs = [];
    if (last) {
      pairs.push(['sigma 均值', num(last.sigma_mean, 3), false, '']);
      fact('H2D 传输/步', 'xfer_h2d_gb', num(last.xfer_h2d_gb, 2) + ' GB', '这一步里搬进显存的 GB');
      fact('D2H 传输/步', 'xfer_d2h_gb', num(last.xfer_d2h_gb, 2) + ' GB', '这一步里搬出显存的 GB');
      fact('offload 等待/步', 'grad_offload_wait_s', num(last.grad_offload_wait_s, 2) + ' 秒', '反传时等梯度暂存环的秒数');
      fact('缓存释放占比', 'cache_releases', (Number(last.cache_releases) * 100).toFixed(0) + '% 的步', '这段时间里显存还给驱动的步数占比');
      fact('VAE 用时/步', 'vae_time', num(last.vae_time, 2) + ' 秒', '这段时间里 VAE 占的秒数');
    }
    if (S.prog && S.prog.title) {
      pairs.push([
        S.active ? '当前阶段' : '训练结果',
        S.active ? String(S.prog.title) : (finished ? '已完成' : '已停止'),
        false,
        ''
      ]);
    }
    pairs.forEach(function (p) {
      var row = el('div');
      row.appendChild(el('dt', { text: p[0], title: p[3] || null }));
      var dd = el('dd', { class: 'mono', text: p[1] });
      if (p[2]) dd.dataset.tone = 'dim';
      row.appendChild(dd);
      facts.appendChild(row);
    });
  }

  function renderTable() {
    var body = $('v3Rows');
    if (!body) return;
    var rows = S.rows;
    var t0 = rows.length ? Number(rows[0].time) : 0;
    App.clear(body);
    rows.slice(-25).reverse().forEach(function (r) {
      var tr = el('tr');
      var cells = [
        String(r.step),
        fmtClock(Number(r.time) - t0),
        num(r.loss, 4),
        num(r.grad_norm, 4),
        isFinite(Number(r.lr)) ? Number(r.lr).toExponential(2) : '—',
        num(r.step_time, 2),
        isFinite(Number(r.tokens_per_s)) ? Math.round(Number(r.tokens_per_s)) : '—',
        num(r.vram_peak_alloc, 2)
      ];
      cells.forEach(function (c) { tr.appendChild(el('td', { class: 'mono', text: c })); });
      body.appendChild(tr);
    });
  }

  function renderLog() {
    var box = $('v3LogResult');
    if (!box) return;
    if (!S.query) {
      S.logSig = '';
      box.hidden = true;
      box.textContent = '';
      return;
    }
    // 搜整份日志（monitor.js 的 logText），不受上面「只看问题 / 步数行」筛选的影响
    var st = App.monState;
    var view = $('logView');
    var src = (st && st.logText) || (view ? view.textContent : '') || '';
    var sig = src.length + '|' + (src.length ? src.slice(-32) : '') + '|' + S.query;
    if (sig === S.logSig) return;
    S.logSig = sig;
    var q = S.query.toLowerCase();
    var hits = src.split('\n').filter(function (line) {
      return line.toLowerCase().indexOf(q) >= 0;
    });
    box.hidden = false;
    box.textContent = hits.length
      ? '命中 ' + hits.length + ' 行（整份日志）\n' + hits.slice(-400).join('\n')
      : '没有匹配「' + S.query + '」的行';
  }

  /* ---------------------------------------------------------- 全屏观察 */
  /* 损失曲线卡片整张铺满视口：图表跟着容器长高，控件、图例、形态读数都还在原位。 */
  var FS_CARD = '[aria-labelledby="h-loss"]';
  var fs = { card: null, btn: null };

  function fsLabel(open) {
    var btn = fs.btn;
    if (!btn) return;
    var span = btn.querySelector('span');
    if (span) span.textContent = open ? '退出全屏' : '全屏观察';
    btn.setAttribute('aria-pressed', open ? 'true' : 'false');
    btn.title = open ? '退出全屏（Esc）' : '全屏观察损失曲线（Esc 退出）';
  }

  function fsOpen() {
    var card = document.querySelector(FS_CARD);
    if (!card || fs.card) return;
    // 折起来的时候点全屏：先展开，不然铺满后只剩一条标题
    var fold = card.querySelector('.v3-fold');
    if (card.classList.contains('is-folded') && fold) fold.click();
    fs.card = card;
    card.classList.add('v3-is-full');
    document.body.classList.add('v3-lock-scroll');
    fsLabel(true);
    if (card.requestFullscreen) {
      try {
        var p = card.requestFullscreen();
        if (p && p.catch) p.catch(function () { /* 浏览器不给全屏就退回视口铺满 */ });
      } catch (e) { /* 同上 */ }
    }
  }

  function fsClose(fromBrowser) {
    var card = fs.card;
    if (!card) return;
    fs.card = null;
    card.classList.remove('v3-is-full');
    document.body.classList.remove('v3-lock-scroll');
    fsLabel(false);
    if (!fromBrowser && document.fullscreenElement && document.exitFullscreen) {
      try { document.exitFullscreen(); } catch (e) { /* 浏览器自己会退 */ }
    }
  }

  function addFullscreen(root) {
    var card = root.querySelector(FS_CARD);
    if (!card || card.querySelector('#v3LossFs')) return;
    var head = card.querySelector(':scope > .card-head');
    if (!head) return;
    var btn = el('button', {
      class: 'v3-btn v3-fs-btn', type: 'button', id: 'v3LossFs',
      'aria-pressed': 'false', title: '全屏观察损失曲线（Esc 退出）'
    });
    btn.innerHTML = '<svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true">' +
      '<path d="M1.5 4.5V1.5h3M7.5 1.5h3v3M10.5 7.5v3h-3M4.5 10.5h-3v-3" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/></svg>' +
      '<span>全屏观察</span>';
    btn.addEventListener('click', function () { if (fs.card) fsClose(); else fsOpen(); });
    head.appendChild(btn);
    fs.btn = btn;
  }

  document.addEventListener('keydown', function (ev) {
    if (ev.key === 'Escape' && fs.card) { ev.preventDefault(); fsClose(); }
  });

  document.addEventListener('fullscreenchange', function () {
    if (!document.fullscreenElement && fs.card) fsClose(true);
  });

  /* ---------------------------------------------------------- 折叠 */
  var FOLD_KEY = 'danlu.mon.fold.v1';
  var DEFAULT_FOLDED = ['读数条', '最近指标', '日志', '残差流'];

  function loadFold() {
    try { return JSON.parse(localStorage.getItem(FOLD_KEY) || '{}') || {}; } catch (e) { return {}; }
  }

  function saveFold(map) {
    try { localStorage.setItem(FOLD_KEY, JSON.stringify(map)); } catch (e) { /* 存不了就不存 */ }
  }

  function setFolded(item, on) {
    item.sec.classList.toggle('is-folded', !!on);
    if (item.bar) item.bar.classList.toggle('is-folded', !!on);
    item.btn.setAttribute('aria-expanded', on ? 'false' : 'true');
    item.btn.title = on ? '展开这一块' : '折叠这一块';
    var map = loadFold();
    map[item.id] = !!on;
    saveFold(map);
  }

  function setAllFolded(on) {
    (S.foldables || []).forEach(function (item) { setFolded(item, on); });
  }

  function foldify(root) {
    if (root.dataset.v3Folded === '1') return;
    root.dataset.v3Folded = '1';
    var map = loadFold();
    var sections = Array.prototype.slice.call(root.querySelectorAll(
      ':scope > .card, :scope > .v3-hero, :scope > .mon-top, :scope > .mon-strip, :scope > .v3-grid-2 > .card'
    ));
    S.foldables = [];
    sections.forEach(function (sec, i) {
      var head = sec.querySelector(':scope > .card-head');
      var title;
      var bar = null;
      var btn = el('button', { class: 'v3-fold', type: 'button', 'aria-expanded': 'true', title: '折叠这一块' });
      if (head) {
        var t = head.querySelector('.card-title');
        title = t ? t.textContent.trim() : '';
        title = title || ('区块 ' + (i + 1));
        head.appendChild(btn);
        sec.classList.add('v3-foldable');
      } else {
        title = sec.classList.contains('v3-hero') ? '训练概览'
          : sec.classList.contains('mon-top') ? '显卡与规格'
          : sec.classList.contains('mon-strip') ? '读数条'
          : ('区块 ' + (i + 1));
        bar = el('div', { class: 'v3-sec-bar' }, [
          el('span', { class: 'v3-sec-title', text: title }),
          el('span', { class: 'push' })
        ]);
        bar.appendChild(btn);
        sec.parentNode.insertBefore(bar, sec);
        sec.classList.add('v3-foldable', 'v3-fold-bar');
      }
      var id = (head ? 'card:' : 'sec:') + title;
      var item = { sec: sec, bar: bar, btn: btn, id: id, title: title };
      btn.addEventListener('click', function () {
        setFolded(item, !sec.classList.contains('is-folded'));
      });
      var on = Object.prototype.hasOwnProperty.call(map, id) ? !!map[id] : DEFAULT_FOLDED.indexOf(title) >= 0;
      setFolded(item, on);
      S.foldables.push(item);
    });

    var runbar = root.querySelector('.runbar');
    if (runbar && !runbar.querySelector('.v3-fold-all')) {
      var box = el('div', { class: 'v3-fold-all', role: 'group', 'aria-label': '折叠全部区块' });
      var all = el('button', { class: 'v3-btn', type: 'button', text: '全部折叠' });
      var none = el('button', { class: 'v3-btn', type: 'button', text: '全部展开' });
      all.addEventListener('click', function () { setAllFolded(true); });
      none.addEventListener('click', function () { setAllFolded(false); });
      box.appendChild(all);
      box.appendChild(none);
      var stop = runbar.querySelector('#monStopBtn');
      if (stop) runbar.insertBefore(box, stop);
      else runbar.appendChild(box);
    }
  }

  /* ---------------------------------------------------------- 同步 */
  // monitor.js 每轮轮询都会重画它自己的图；这里只在指标行变了的时候重画 v3 这两张，
  // 显卡与健康这类只读文字每秒刷一次就够。
  function sync() {
    if (document.hidden) return;
    var st = App.monState;
    if (!st || !inMonitor()) return;
    S.rows = st.metrics || [];
    S.cfg = st.cfg || null;
    S.total = Number(st.total || 0);
    S.datasetInfo = st.datasetInfo || null;
    S.active = !!st.active;
    S.gpu = st.gpu || null;
    S.prog = st.prog || null;
    var last = S.rows.length ? S.rows[S.rows.length - 1] : null;
    var dsSig = S.datasetInfo ? (S.datasetInfo.images + ':' + (S.datasetInfo.kohya_images || 0)) : '0';
    var sig = (st.rel || '') + '|' + S.rows.length + '|' + (last ? last.step : '') + '|' + (last ? last.time : '') + '|' + dsSig;
    if (sig !== S.dataSig) {
      S.dataSig = sig;
      renderData();
    }
    renderGpu();
    renderHealth();
    if (S.query) renderLog();
  }

  function stop() {
    fsClose();
    window.clearInterval(S.syncTimer);
    S.syncTimer = 0;
    if (S.charts) {
      Object.keys(S.charts).forEach(function (k) {
        try { S.charts[k].destroy(); } catch (e) {}
      });
      S.charts = null;
    }
    S.root = null;
  }

  function mount() {
    var root = document.querySelector('.mon');
    if (!root) return;
    if (S.root !== root) {
      stop();
      S.root = root;
      S.dataSig = '';
      build(root);
      foldify(root);
      addFullscreen(root);
      sync();
      S.syncTimer = window.setInterval(sync, 1000);
    }
  }

  App.onRoute(function (r) {
    if (r.view !== 'monitor') { stop(); return; }
    window.setTimeout(mount, 80);
    window.setTimeout(mount, 900);
  });

  document.addEventListener('themechange', function () {
    if (!S.charts) return;
    var theme = chartTheme();
    S.charts.thr.setTheme(theme);
    S.charts.vram.setTheme(theme);
  });

  S.tick = window.setInterval(function () {
    if (document.hidden) return;
    if (inMonitor()) {
      if (!S.root || !document.body.contains(S.root) || !S.root.querySelector('.v3-hero')) mount();
    } else if (S.root) {
      stop();
    }
  }, 1500);
})();
