/* 丹炉 · 历史视图（只读）
 *
 * 列表 / 详情（参数·曲线·采样·日志）/ 两条 run 对比，算法与分组定义整段移植自旧
 * webui/static/history.js：GROUP_DEFS / configDiff / flat / mergeSeries / samplePairs /
 * decorate / lrEff 未改写。改动只有五处：
 *   1. fetch → App.api；跳转到参数页改走 hash（#/params?from=）
 *   2. 挂载/卸载走 App.onRoute，图表在离开时 destroy（旧版是整页刷新，不需要）
 *   3. 图表配色从 App.cssVar 取
 *   4. 空状态按 UI.md 收敛成「一句话 + 一个按钮」
 *   5. 参数卡片改成一行一对（kv-pair）：长值整行铺开、折叠到 4 行，点「展开全文」看全部；
 *      「其他」整行铺满、多列排，展开后不再是一根 1800px 的单列
 *
 * PRD §4 边界：本页不重跑、不删 run，唯一的写动作是「用这套参数开新训练」—— 那是跳转回填。
 */
(function () {
  'use strict';

  var App = window.App;
  if (!App) return;

  var $ = function (sel) { return document.querySelector(sel); };
  var S = { runs: [], rel: '', data: null, charts: [], q: '', sort: 'time', pick: [], mode: 'single' };
  var gen = 0;   // 详情请求的代际：连点两条 run 时，先发的慢响应不许盖住后发那条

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
      font: 'Cascadia Mono, Consolas, monospace'
    };
  }

  var GROUP_DEFS = [
    { id: 'run', title: '运行', desc: '这次训练是什么', keys: ['TAG', 'RUN_NAME', 'STEPS', 'SEED', 'PRECISION', 'MEMORY_PROFILE', 'OUTPUT_DIR'] },
    { id: 'model', title: '模型', desc: '底模与精度', keys: ['WEIGHTS', 'VARIANT', 'BASE_PRECISION', 'TEXT_ENCODE', 'COMPILE', 'FP8_RECIPE', 'ADAPTER_MODE'] },
    { id: 'data', title: '数据', desc: '数据集与预处理', keys: ['DATASETS', 'TARGET_AREA', 'RESOLUTION_MODE', 'CROP', 'FLIP', 'BACKGROUND', 'OVERLONG', 'MAX_TEXT_TOKENS', 'CAPTION', 'CAPTION_VARIANTS', 'TEXT_DROP', 'LATENT_CACHE', 'TEXT_CACHE', 'CACHE_DTYPE', 'NUM_WORKERS', 'PREFETCH'] },
    { id: 'adapter', title: '适配器', desc: '决定学多大', keys: ['ALGO', 'DIM', 'ALPHA', 'ALGO_KWARGS', 'PRESET', 'DROPOUT', 'DORA', 'DORA_DETACH', 'LORAPLUS_RATIO', 'TRAIN_NORMS', 'TRAIN_TEXT_REFINER'] },
    { id: 'optim', title: '优化', desc: '学得多快', keys: ['OPTIMIZER', 'LR', 'BETAS', 'EPS', 'WEIGHT_DECAY', 'WD_RULES', 'GRAD_CLIP', 'EMA', 'SCHEDULE', 'NONFINITE_PATIENCE'] },
    { id: 'objective', title: '目标与批次', desc: '损失、噪声与打包', keys: ['BATCHING', 'MAX_TOKENS', 'BATCH_SIZE', 'TOKEN_BUDGET', 'MAX_SAMPLES', 'GRAD_ACC', 'LOSS', 'LOSS_KWARGS', 'TIMESTEP', 'TIMESTEP_KWARGS', 'WEIGHTING'] },
    { id: 'sample', title: '采样与保存', desc: '训练中出图与落盘', keys: ['SAMPLE_EVERY', 'SAMPLE_SIZE', 'SAMPLE_STEPS', 'SAMPLE_CFG', 'SAMPLE_SHIFT', 'SAMPLE_SKIP_LAYERS', 'SAMPLE_PROMPTS', 'SAMPLE_SEEDS', 'SAMPLE_NEGATIVE', 'SAVE_EVERY', 'SAVE_MINUTES', 'KEEP_LAST', 'LOG_EVERY', 'EXPORT_FORMATS', 'RESUME'] }
  ];

  /* ============================================================ 格式化 */

  function num(v) {
    if (!isFinite(v)) return String(v);
    if (Number.isInteger(v)) return String(v);
    if (Math.abs(v) >= 1e-4 && Math.abs(v) < 1e5) return String(Number(v.toFixed(6)));
    return v.toExponential(2);
  }

  function objText(o) {
    return Object.keys(o).map(function (k) { return k + '=' + scalar(o[k]); }).join(', ');
  }

  function scalar(v) {
    if (v === null || v === undefined || v === '') return '—';
    if (typeof v === 'boolean') return v ? '是' : '否';
    if (typeof v === 'number') return num(v);
    if (Array.isArray(v)) return v.map(scalar).join(', ');
    if (typeof v === 'object') return objText(v);
    return String(v);
  }

  function fmtValue(key, v) {
    if (v === null || v === undefined || v === '') return '—';
    if (key === 'DATASETS' && Array.isArray(v)) {
      return v.map(function (d) { return (d.source || 'folder') + ' · ' + (d.path || ''); }).join(' / ');
    }
    // 配置里是 (高, 宽)，原样显示成「1152, 896」会被读成宽×高
    if (key === 'SAMPLE_SIZE' && Array.isArray(v) && v.length === 2) {
      return '宽 ' + v[1] + ' × 高 ' + v[0];
    }
    if (Array.isArray(v) && v.length === 0) return '空';
    if (typeof v === 'number' && key === 'LR') return v.toExponential(2);
    return scalar(v);
  }

  function fmtTime(ts) {
    if (!ts) return '—';
    var d = new Date(ts * 1000);
    var p = function (n) { return String(n).length < 2 ? '0' + n : String(n); };
    return d.getFullYear() + '-' + p(d.getMonth() + 1) + '-' + p(d.getDate()) + ' ' + p(d.getHours()) + ':' + p(d.getMinutes());
  }

  function fmtSize(n) {
    if (!n) return '0 B';
    var u = ['B', 'KB', 'MB', 'GB'];
    var i = 0;
    var x = n;
    while (x >= 1024 && i < u.length - 1) { x /= 1024; i += 1; }
    return (x < 10 ? x.toFixed(1) : Math.round(x)) + ' ' + u[i];
  }

  // 局部 el(tag, cls, text)：整段移植代码都用这个三参数形态，保持不动
  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }

  // 一行一对：长值整行铺开（不再挤在 132px 右边的窄列里），超长的折叠到 4 行，点一下看全文
  var KV_WIDE = 40;
  var KV_CLAMP = 180;

  function kvPair(key, text, dense) {
    var pair = el('div', 'kv-pair');
    pair.appendChild(el('dt', '', key));
    pair.appendChild(el('dd', '', text));
    var n = String(text).length;
    if (n <= KV_WIDE) return pair;
    pair.classList.add('is-wide');
    // 多列排的卡片一列只有 200px 出头，4 行放不下 180 字
    if (n <= (dense ? KV_CLAMP / 2 : KV_CLAMP)) return pair;
    pair.classList.add('is-clamp');
    var btn = el('button', 'kv-toggle', '展开全文');
    btn.type = 'button';
    btn.title = '这条值有 ' + n + ' 个字符';
    btn.setAttribute('aria-expanded', 'false');
    btn.addEventListener('click', function () {
      var open = pair.classList.toggle('is-open');
      btn.setAttribute('aria-expanded', open ? 'true' : 'false');
      btn.textContent = open ? '收起' : '展开全文';
      repackFrom(pair);
    });
    pair.appendChild(btn);
    return pair;
  }

  // 卡片高矮差很多：按实测高度折成行数，交给网格的 dense 排布塞进空当，矮卡下面不再留一大块空白。
  // 窗口尺寸变了、折叠区开合、长值展开都得重量一次。
  var KV_ROW = 4;
  var KV_GAP = 16;

  function packCards(grid) {
    if (!grid || !grid.offsetParent) return;
    var cards = Array.prototype.slice.call(grid.children);
    if (!cards.length) return;
    grid.classList.add('is-packed');
    cards.forEach(function (c) {
      c.style.gridRowEnd = 'span ' + Math.max(1, Math.ceil((c.offsetHeight + KV_GAP) / KV_ROW));
    });
  }

  function repackFrom(node) {
    var grid = node && node.closest ? node.closest('.kv-grid') : null;
    if (grid) packCards(grid);
  }

  var packTimer = 0;
  window.addEventListener('resize', function () {
    window.clearTimeout(packTimer);
    packTimer = window.setTimeout(function () { packCards(document.querySelector('.kv-grid')); }, 120);
  });

  /* ============================================================ 列表 */

  function renderList() {
    var list = $('#runList');
    if (!list) return;
    list.textContent = '';
    var hint = $('#pickHint');
    if (hint) hint.textContent = S.pick.length ? '已选 ' + S.pick.length + ' / 2 · 再点一次取消' : '点每条右侧「比」，选两次 run 对比';
    var q = S.q.trim().toLowerCase();
    var rows = S.runs.filter(function (r) {
      if (!q) return true;
      return (String(r.name) + ' ' + String(r.algo) + ' ' + String(r.precision)).toLowerCase().indexOf(q) >= 0;
    });
    if (S.sort === 'step') rows = rows.slice().sort(function (a, b) { return b.step - a.step; });
    if (S.sort === 'loss') rows = rows.slice().sort(function (a, b) {
      var x = a.loss == null ? 9e9 : a.loss;
      var y = b.loss == null ? 9e9 : b.loss;
      return x - y;
    });

    $('#count').textContent = rows.length ? rows.length + ' 次训练' : '还没有训练记录';
    if (!rows.length) {
      if (S.runs.length) {
        list.appendChild(el('li', 'run-empty', '没有匹配的记录'));
      } else {
        var li0 = el('li', 'run-empty');
        li0.appendChild(el('p', '', '一次训练都还没有。'));
        var go = el('button', 'btn btn-primary', '去参数页点火');
        go.type = 'button';
        go.addEventListener('click', function () { App.go('params'); });
        li0.appendChild(go);
        list.appendChild(li0);
        showEmptyDetail();
      }
      return;
    }

    rows.forEach(function (r) {
      var on = r.rel === S.rel && !S.pick.length;
      var picked = S.pick.indexOf(r.rel) >= 0;
      var li = el('li', 'run-item' + (on ? ' is-on' : '') + (picked ? ' is-pick' : ''));
      li.dataset.rel = r.rel;
      var head = el('div', 'run-item-head');
      head.appendChild(el('b', '', r.name));
      var dot = el('i', 'dot');
      dot.dataset.state = r.active ? 'live' : r.done ? 'done' : 'idle';
      head.appendChild(dot);
      var pick = el('button', 'run-pick' + (picked ? ' is-on' : ''), picked ? '✓' : '比');
      pick.type = 'button';
      pick.title = '加入对比：连点两次 run';
      pick.setAttribute('aria-pressed', picked ? 'true' : 'false');
      pick.setAttribute('aria-label', '把 ' + r.name + ' 加入对比');
      pick.addEventListener('click', function (ev) {
        ev.stopPropagation();
        togglePick(r.rel);
      });
      head.appendChild(pick);
      li.appendChild(head);

      var meta = el('div', 'run-item-meta');
      var parts = [];
      if (r.algo) parts.push(r.algo);
      if (r.dim) parts.push('DIM ' + r.dim);
      if (r.total) parts.push(r.step + '/' + r.total);
      else if (r.step) parts.push(r.step + ' 步');
      meta.textContent = parts.join(' · ');
      li.appendChild(meta);

      var foot = el('div', 'run-item-foot');
      var loss = r.loss === null || r.loss === undefined ? '—' : num(r.loss);
      foot.appendChild(el('span', '', 'loss ' + loss));
      foot.appendChild(el('span', '', fmtTime(r.mtime)));
      li.appendChild(foot);

      li.addEventListener('click', function () { select(r.rel); });
      list.appendChild(li);
    });
  }

  function showEmptyDetail() {
    var detail = $('#detail');
    if (!detail) return;
    detail.textContent = '';
    var card = el('section', 'card placeholder');
    card.appendChild(el('h2', 'placeholder-title', '还没有训练记录'));
    card.appendChild(el('p', 'placeholder-lead', '去参数页点火一次，跑完的 run 会自动出现在左边。'));
    var act = el('div', 'placeholder-act');
    var b = el('button', 'btn btn-primary', '去参数页点火');
    b.type = 'button';
    b.addEventListener('click', function () { App.go('params'); });
    act.appendChild(b);
    card.appendChild(act);
    detail.appendChild(card);
  }

  /* ============================================================ 详情 */

  function select(rel) {
    if (S.rel === rel && !S.pick.length) return;
    if (S.pick.length) {
      // 直接点 run 行 = 退出对比，回到单条详情
      S.pick = [];
      S.mode = 'single';
      renderList();
    }
    S.rel = rel;
    var myGen = ++gen;
    renderList();
    var detail = $('#detail');
    detail.textContent = '';
    detail.appendChild(el('p', 'empty-line', '读取中…'));
    setUrlRun(rel);
    App.api('/api/history-run?rel=' + encodeURIComponent(rel), { timeout: 30000 })
      .then(function (d) {
        if (myGen !== gen) return;     // 已经切到别的 run 了，这条详情作废
        if (d && d.error) {
          detail.textContent = '';
          detail.appendChild(el('p', 'empty-line', d.error));
          return;
        }
        S.data = d;
        renderDetail(d);
      })
      .catch(function (e) {
        if (myGen !== gen) return;
        detail.textContent = '';
        detail.appendChild(el('p', 'empty-line', '读取失败：' + ((e && e.message) || e)));
      });
  }

  function setUrlRun(rel) {
    var next = '#/history' + (rel ? '?run=' + encodeURIComponent(rel) : '');
    try { history.replaceState(null, '', next); } catch (e) { /* 忽略 */ }
  }

  function renderDetail(d) {
    var wrap = $('#detail');
    if (!wrap) return;
    wrap.textContent = '';
    S.charts.forEach(function (c) { if (c.destroy) c.destroy(); });
    S.charts = [];

    var cfg = d.config || {};
    var total = Number(cfg.STEPS || 0);
    var step = Number((d.last && d.last.step) || 0);
    var state = d.activity && d.activity.active ? 'live' : total && step >= total ? 'done' : 'idle';
    var stateText = state === 'live' ? '训练中' : state === 'done' ? '已完成' : '中断';

    var head = el('section', 'card detail-head');
    var hb = el('div', 'card-body');
    var row = el('div', 'detail-title');
    row.appendChild(el('h2', '', d.name));
    var chip = el('span', 'status');
    chip.dataset.state = state;
    chip.appendChild(el('i'));
    chip.appendChild(el('span', '', stateText));
    row.appendChild(chip);
    hb.appendChild(row);

    var facts = [
      ['算法', cfg.ALGO || '—'],
      ['DIM', cfg.DIM === undefined ? '—' : cfg.DIM],
      ['精度', cfg.PRECISION || '—'],
      ['LR', cfg.LR ? Number(cfg.LR).toExponential(2) : '—'],
      ['步数', total ? step + ' / ' + total : String(step)],
      ['指标行', String(d.count || 0)]
    ];
    var factRow = el('div', 'detail-facts');
    facts.forEach(function (p) {
      var cell = el('div');
      cell.appendChild(el('span', '', p[0]));
      cell.appendChild(el('b', '', String(p[1])));
      factRow.appendChild(cell);
    });
    hb.appendChild(factRow);

    var acts = el('div', 'detail-acts');
    var bFill = el('button', 'btn btn-primary', '用这套参数开新训练');
    bFill.type = 'button';
    bFill.addEventListener('click', function () {
      location.hash = '#/params?from=' + encodeURIComponent(d.rel);
    });
    var bExport = el('button', 'btn', '导出这份参数');
    bExport.type = 'button';
    bExport.addEventListener('click', function () { exportJson(d); });
    acts.appendChild(bFill);
    acts.appendChild(bExport);
    (d.exports || []).forEach(function (f) {
      acts.appendChild(el('span', 'file-chip', f.name + ' · ' + fmtSize(f.size)));
    });
    hb.appendChild(acts);
    head.appendChild(hb);
    wrap.appendChild(head);

    // 索引
    var toc = el('nav', 'detail-toc');
    [['d-params', '参数'], ['d-curve', '曲线'], ['d-samples', '采样'], ['d-log', '日志']].forEach(function (p) {
      var a = el('button', '', p[1]);
      a.type = 'button';
      a.dataset.goto = p[0];
      a.addEventListener('click', function () {
        var t = document.getElementById(p[0]);
        if (t) t.scrollIntoView({ block: 'start', behavior: 'smooth' });
      });
      toc.appendChild(a);
    });
    wrap.appendChild(toc);

    // 参数：按组出卡，不堆成一张长表
    var pSec = el('section', 'detail-sec');
    pSec.id = 'd-params';
    var grid = el('div', 'kv-grid');
    GROUP_DEFS.forEach(function (g) {
      var rows = g.keys.filter(function (k) { return k in cfg; });
      if (!rows.length) return;
      var card = el('section', 'card kv-card');
      var h = el('div', 'card-head');
      h.appendChild(el('h2', 'card-title', g.title));
      h.appendChild(el('p', 'card-desc', g.desc));
      card.appendChild(h);
      var body = el('dl', 'kv');
      rows.forEach(function (k) {
        body.appendChild(kvPair(k, fmtValue(k, cfg[k])));
      });
      card.appendChild(body);
      grid.appendChild(card);
    });
    var extra = Object.keys(cfg).filter(function (k) {
      return !GROUP_DEFS.some(function (g) { return g.keys.indexOf(k) >= 0; });
    });
    if (extra.length) {
      var card2 = el('section', 'card kv-card is-wide');
      var h2 = el('div', 'card-head');
      h2.appendChild(el('h2', 'card-title', '其他'));
      h2.appendChild(el('p', 'card-desc', '快照里剩下的旋钮'));
      card2.appendChild(h2);
      var body2 = el('details', 'kv-more');
      var sum2 = el('summary', '', '展开 ' + extra.length + ' 项');
      body2.appendChild(sum2);
      body2.addEventListener('toggle', function () {
        sum2.textContent = (body2.open ? '收起 ' : '展开 ') + extra.length + ' 项';
        repackFrom(body2);
      });
      var dl = el('dl', 'kv is-dense');
      extra.forEach(function (k) {
        dl.appendChild(kvPair(k, fmtValue(k, cfg[k]), true));
      });
      body2.appendChild(dl);
      card2.appendChild(body2);
      grid.appendChild(card2);
    }
    pSec.appendChild(grid);
    wrap.appendChild(pSec);
    packCards(grid);

    // 曲线
    var cSec = el('section', 'detail-sec');
    cSec.id = 'd-curve';
    cSec.appendChild(chartCard('损失曲线', '每 ' + (cfg.LOG_EVERY || 10) + ' 步一个点', 'lossCanvas', 'lossEmpty'));
    cSec.appendChild(chartCard('学习率', '左轴 lr，右轴梯度范数（对数）', 'lrCanvas', 'lrEmpty'));
    wrap.appendChild(cSec);

    // 采样
    var sSec = el('section', 'detail-sec');
    sSec.id = 'd-samples';
    var sCard = el('section', 'card');
    var sh = el('div', 'card-head');
    sh.appendChild(el('h2', 'card-title', '采样图'));
    sh.appendChild(el('p', 'card-desc', '训练中按间隔出的图'));
    sCard.appendChild(sh);
    var sBody = el('div', 'card-body');
    var steps = (d.samples && d.samples.steps) || [];
    if (!steps.length) {
      sBody.appendChild(el('p', 'empty-line', '这次训练没有留下采样图。'));
    } else {
      // 一张图一格、最新的在前：原来是一步一行，每行只放一张，右边全空
      var wall = el('div', 'sample-grid');
      var cols = parseInt(App.store.get('sampleCols', 5), 10);
      wall.style.setProperty('--sample-cols', String(cols >= 4 && cols <= 8 ? cols : 5));
      steps.slice().reverse().forEach(function (g) {
        g.files.forEach(function (f, i) {
          var cell = el('div', 'sample-cell');
          var a = el('a', 'thumb');
          a.href = '#';
          var img = el('img');
          img.loading = 'lazy';
          img.alt = 'step ' + g.step + ' ' + f;
          img.src = '/api/img?rel=' + encodeURIComponent(d.rel) + '&p=' + encodeURIComponent(g.dir + '/' + f);
          a.appendChild(img);
          a.addEventListener('click', function (ev) {
            ev.preventDefault();
            openLight(img.src, img.alt);
          });
          cell.appendChild(a);
          var cap = el('div', 'sample-cap');
          cap.appendChild(el('b', 'mono', 'step ' + g.step));
          if (g.files.length > 1) cap.appendChild(el('span', '', (i + 1) + '/' + g.files.length));
          cell.appendChild(cap);
          wall.appendChild(cell);
        });
      });
      sBody.appendChild(wall);
    }
    sCard.appendChild(sBody);
    sSec.appendChild(sCard);
    wrap.appendChild(sSec);

    // 日志
    var lSec = el('section', 'detail-sec');
    lSec.id = 'd-log';
    var lCard = el('section', 'card');
    var lh = el('div', 'card-head');
    lh.appendChild(el('h2', 'card-title', '日志'));
    lh.appendChild(el('p', 'card-desc', '末尾 120 行'));
    lCard.appendChild(lh);
    var lBody = el('div', 'card-body');
    var pre = el('pre', 'log');
    pre.textContent = d.log || '没有 log.txt。';
    lBody.appendChild(pre);
    lCard.appendChild(lBody);
    lSec.appendChild(lCard);
    wrap.appendChild(lSec);

    drawCharts(d);
  }

  function chartCard(title, sub, canvasId, emptyId) {
    var card = el('section', 'card');
    var h = el('div', 'card-head');
    h.appendChild(el('h2', 'card-title', title));
    h.appendChild(el('p', 'card-desc', sub));
    card.appendChild(h);
    var body = el('div', 'card-body');
    var wrap = el('div', 'chart-wrap');
    var cv = el('canvas');
    cv.id = canvasId;
    wrap.appendChild(cv);
    var empty = el('p', 'empty');
    empty.id = emptyId;
    empty.appendChild(el('span', '', '这次训练没有指标行'));
    wrap.appendChild(empty);
    body.appendChild(wrap);
    card.appendChild(body);
    return card;
  }

  function openLight(src, alt) {
    var dlg = document.getElementById('lightbox');
    if (!dlg) {
      dlg = el('dialog', 'lightbox');
      dlg.id = 'lightbox';
      var img = el('img');
      img.id = 'lightImg';
      img.alt = '';
      dlg.appendChild(img);
      var cap = el('p', 'mono cap');
      cap.id = 'lightCap';
      dlg.appendChild(cap);
      var close = el('button', 'icon-btn close', '关闭');
      close.type = 'button';
      close.setAttribute('aria-label', '关闭');
      close.addEventListener('click', function () { dlg.close(); });
      dlg.appendChild(close);
      dlg.addEventListener('click', function (ev) { if (ev.target === dlg) dlg.close(); });
      document.body.appendChild(dlg);
    }
    document.getElementById('lightImg').src = src;
    document.getElementById('lightImg').alt = alt || '';
    if (document.getElementById('lightCap')) document.getElementById('lightCap').textContent = alt || '';
    if (typeof dlg.showModal === 'function') dlg.showModal();
  }

  /* ============================================================ 曲线 */

  function decorate(rows) {
    var ema = null;
    rows.forEach(function (r) {
      if (typeof r.loss === 'number' && isFinite(r.loss)) {
        ema = ema === null ? r.loss : ema * 0.98 + r.loss * 0.02;
        r._ema = ema;
      }
    });
    return rows;
  }

  function lrEff(row) {
    var v = Number(row.lr);
    if (!isFinite(v)) return NaN;
    var dd = Number(row.opt_d);
    return isFinite(dd) && dd > 0 ? v * dd : v;
  }

  function drawCharts(d) {
    var theme = chartTheme();
    var rows = decorate((d.series || []).map(function (p) {
      return { step: p[0], loss: p[1], lr: p[2], grad_norm: p[3], opt_d: p[4] };
    }));
    if (!window.DanluChart) return;
    var loss = new window.DanluChart($('#lossCanvas'), {
      theme: theme,
      series: [
        { key: 'loss', label: 'loss', color: cssVar('--chart-loss', '#b0482c'), width: 1.6 },
        { key: '_ema', label: 'ema 0.98', color: cssVar('--chart-ema', '#a8a08e'), width: 1.4, dash: [5, 4] }
      ],
      xKey: 'step',
      emptyEl: $('#lossEmpty')
    });
    loss.setData(rows);
    S.charts.push(loss);

    var adapt = rows.some(function (r) { return isFinite(Number(r.opt_d)) && Number(r.opt_d) > 0; });
    var lr = new window.DanluChart($('#lrCanvas'), {
      theme: theme,
      series: [
        {
          key: 'lr', label: adapt ? '实际步长 lr×d（左轴）' : 'lr（左轴）',
          color: cssVar('--chart-lr', '#8a5a00'), width: 1.6,
          get: adapt ? lrEff : undefined
        },
        { key: 'grad_norm', label: 'grad_norm（右轴，对数）', color: cssVar('--chart-grad', '#3d6b8e'), width: 1.3, dash: [4, 3], axis: 'r', log: true }
      ],
      xKey: 'step',
      emptyEl: $('#lrEmpty')
    });
    lr.setData(rows);
    S.charts.push(lr);
  }

  /* ============================================================ 两条 run 对比 */

  function togglePick(rel) {
    var i = S.pick.indexOf(rel);
    if (i >= 0) S.pick.splice(i, 1);
    else {
      S.pick.push(rel);
      if (S.pick.length > 2) S.pick.shift();
    }
    renderList();
    if (S.pick.length === 2) {
      S.mode = 'compare';
      renderCompare(S.pick[0], S.pick[1]);
      return;
    }
    S.mode = 'single';
    var d = $('#detail');
    if (S.pick.length === 1) {
      d.textContent = '';
      d.appendChild(el('p', 'empty-line', '再点一条 run 的「比」，就能把两次训练的曲线和参数摆在一起。'));
      return;
    }
    if (S.rel) {
      var r = S.rel;
      S.rel = '';
      select(r);
    }
  }

  function loadRun(rel) {
    return App.api('/api/history-run?rel=' + encodeURIComponent(rel), { timeout: 30000 });
  }

  function renderCompare(relA, relB) {
    var myGen = ++gen;
    var detail = $('#detail');
    detail.textContent = '';
    detail.appendChild(el('p', 'empty-line', '读取两次训练…'));
    Promise.all([loadRun(relA), loadRun(relB)])
      .then(function (pair) {
        var a = pair[0];
        var b = pair[1];
        if (myGen !== gen) return;
        if ((a && a.error) || (b && b.error)) {
          detail.textContent = '';
          detail.appendChild(el('p', 'empty-line', (a && a.error) || (b && b.error)));
          return;
        }
        paintCompare(a, b);
      })
      .catch(function (e) {
        if (myGen !== gen) return;
        detail.textContent = '';
        detail.appendChild(el('p', 'empty-line', '读取失败：' + ((e && e.message) || e)));
      });
  }

  function paintCompare(a, b) {
    var wrap = $('#detail');
    wrap.textContent = '';
    S.charts.forEach(function (c) { if (c.destroy) c.destroy(); });
    S.charts = [];

    // 头：两条 run 的名字、各自终点、退出按钮
    var head = el('section', 'card detail-head');
    var hb = el('div', 'card-body');
    var title = el('div', 'detail-title');
    title.appendChild(el('h2', '', '对比：' + a.name + ' vs ' + b.name));
    var acts = el('div', 'detail-acts');
    var bExit = el('button', 'btn', '退出对比');
    bExit.type = 'button';
    bExit.addEventListener('click', function () {
      S.pick = [];
      S.mode = 'single';
      renderList();
      var r = S.rel || a.rel;
      S.rel = '';
      select(r);
    });
    var bSwap = el('button', 'btn', '换个方向');
    bSwap.type = 'button';
    bSwap.addEventListener('click', function () {
      S.pick = [b.rel, a.rel];
      renderCompare(b.rel, a.rel);
    });
    acts.appendChild(bExit);
    acts.appendChild(bSwap);
    [['A', a], ['B', b]].forEach(function (p) {
      var bt = el('button', 'btn', '用 ' + p[0] + ' 的参数开新训练');
      bt.type = 'button';
      bt.addEventListener('click', function () {
        location.hash = '#/params?from=' + encodeURIComponent(p[1].rel);
      });
      acts.appendChild(bt);
    });
    hb.appendChild(title);
    hb.appendChild(acts);

    var facts = el('div', 'detail-facts');
    var line = function (k, va, vb) {
      var cell = el('div');
      cell.appendChild(el('span', '', k));
      cell.appendChild(el('b', '', va + '  /  ' + vb));
      facts.appendChild(cell);
    };
    var endLoss = function (d) {
      return d.last && isFinite(Number(d.last.loss)) ? num(Number(d.last.loss)) : '—';
    };
    var endStep = function (d) { return String((d.last && d.last.step) || 0); };
    line('步数 A / B', endStep(a), endStep(b));
    line('末点 loss A / B', endLoss(a), endLoss(b));
    line('指标行 A / B', String(a.count || 0), String(b.count || 0));
    hb.appendChild(facts);
    head.appendChild(hb);
    wrap.appendChild(head);

    // 曲线叠加：同 step 对齐，B 用虚线
    var cSec = el('section', 'detail-sec');
    var card = el('section', 'card');
    var h = el('div', 'card-head');
    h.appendChild(el('h2', 'card-title', 'loss 叠加'));
    h.appendChild(el('p', 'card-desc', '同 step 对齐；实线 A、虚线 B。抖动多半来自 σ，看趋势别看单点'));
    card.appendChild(h);
    var body = el('div', 'card-body');
    var cw = el('div', 'chart-wrap');
    var cv = el('canvas');
    cv.id = 'cmpCanvas';
    cw.appendChild(cv);
    var empty = el('p', 'empty');
    empty.id = 'cmpEmpty';
    empty.appendChild(el('span', '', '两次训练至少有一次没有指标行'));
    cw.appendChild(empty);
    body.appendChild(cw);
    card.appendChild(body);
    cSec.appendChild(card);
    wrap.appendChild(cSec);

    if (window.DanluChart) {
      var rows = mergeSeries(a.series || [], b.series || []);
      var chart = new window.DanluChart(cv, {
        theme: chartTheme(),
        series: [
          { key: 'a', label: a.name + '（A）', color: cssVar('--chart-loss', '#b0482c'), width: 1.6 },
          { key: 'b', label: b.name + '（B）', color: cssVar('--chart-grad', '#3d6b8e'), width: 1.5, dash: [5, 4] }
        ],
        xKey: 'step',
        emptyEl: empty
      });
      chart.setData(rows);
      S.charts.push(chart);
    }

    // 参数差异表：只列真正不一样的
    var dSec = el('section', 'detail-sec');
    var dCard = el('section', 'card');
    var dh = el('div', 'card-head');
    dh.appendChild(el('h2', 'card-title', '参数差异'));
    var sub = el('p', 'card-desc', '');
    dh.appendChild(sub);
    dCard.appendChild(dh);
    var dBody = el('div', 'card-body');
    var onlyDiff = { on: true };
    var table = el('div', 'cmp-table');
    dBody.appendChild(table);
    dCard.appendChild(dBody);
    dSec.appendChild(dCard);
    wrap.appendChild(dSec);

    var diffs = configDiff(a.config || {}, b.config || {});
    var render = function () {
      table.textContent = '';
      var list = onlyDiff.on ? diffs.changed : diffs.all;
      sub.textContent = onlyDiff.on
        ? diffs.changed.length + ' 项不同（共 ' + diffs.all.length + ' 项）'
        : diffs.all.length + ' 项全部列出';
      var barRow = el('div', 'cmp-bar');
      var btn = el('button', 'btn', onlyDiff.on ? '看全部参数' : '只看不同');
      btn.type = 'button';
      btn.addEventListener('click', function () {
        onlyDiff.on = !onlyDiff.on;
        render();
      });
      barRow.appendChild(btn);
      var exp = el('button', 'btn', '导出差异');
      exp.type = 'button';
      exp.addEventListener('click', function () { exportDiff(a, b, diffs.changed); });
      barRow.appendChild(exp);
      table.appendChild(barRow);
      if (!list.length) {
        table.appendChild(el('p', 'empty-line', '两次 run 的参数完全一致。'));
        return;
      }
      var grid = el('table', 'cmp-grid');
      var thead = el('thead');
      var hr = el('tr');
      ['旋钮', a.name, b.name].forEach(function (t) { hr.appendChild(el('th', '', t)); });
      thead.appendChild(hr);
      grid.appendChild(thead);
      var tb = el('tbody');
      list.forEach(function (r) {
        var tr = el('tr', r.same ? '' : 'is-diff');
        tr.appendChild(el('td', 'cmp-key', r.key));
        tr.appendChild(el('td', '', fmtValue(r.key, r.a)));
        tr.appendChild(el('td', '', fmtValue(r.key, r.b)));
        tb.appendChild(tr);
      });
      grid.appendChild(tb);
      table.appendChild(grid);
    };
    render();

    // 采样并排：同名文件才配对（同 prompt / 同 seed 才会同名）
    var pairs = samplePairs(a, b);
    if (pairs.length) {
      var sSec = el('section', 'detail-sec');
      var sCard = el('section', 'card');
      var sh2 = el('div', 'card-head');
      sh2.appendChild(el('h2', 'card-title', '采样并排'));
      sh2.appendChild(el('p', 'card-desc', '同名文件配对：同 prompt、同 seed 才同名，A 在左、B 在右'));
      sCard.appendChild(sh2);
      var sBody = el('div', 'card-body');
      pairs.forEach(function (p) {
        var row2 = el('div', 'cmp-pair');
        var cap = el('div', 'cmp-pair-cap');
        cap.textContent = 'step ' + p.step + ' · ' + p.file;
        row2.appendChild(cap);
        var imgs = el('div', 'cmp-pair-imgs');
        [[a, p.pathA], [b, p.pathB]].forEach(function (pair) {
          var d = pair[0];
          var path = pair[1];
          if (!path) {
            imgs.appendChild(el('div', 'cmp-miss', '这一侧没有这张'));
            return;
          }
          var link = el('a', 'thumb');
          link.href = '#';
          var img = el('img');
          img.loading = 'lazy';
          img.alt = d.name + ' ' + path;
          img.src = '/api/img?rel=' + encodeURIComponent(d.rel) + '&p=' + encodeURIComponent(path);
          link.appendChild(img);
          link.addEventListener('click', function (ev) {
            ev.preventDefault();
            openLight(img.src, img.alt);
          });
          imgs.appendChild(link);
        });
        row2.appendChild(imgs);
        sBody.appendChild(row2);
      });
      sCard.appendChild(sBody);
      sSec.appendChild(sCard);
      wrap.appendChild(sSec);
    }

    // 日志尾部并排
    var lSec = el('section', 'detail-sec');
    var lCard = el('section', 'card');
    var lh = el('div', 'card-head');
    lh.appendChild(el('h2', 'card-title', '日志末尾'));
    lh.appendChild(el('p', 'card-desc', '各取末尾 120 行'));
    lCard.appendChild(lh);
    var lBody = el('div', 'card-body cmp-logs');
    [a, b].forEach(function (d) {
      var box = el('div');
      box.appendChild(el('p', 'cmp-log-cap', d.name));
      var pre = el('pre', 'log');
      pre.textContent = d.log || '没有 log.txt。';
      box.appendChild(pre);
      lBody.appendChild(box);
    });
    lCard.appendChild(lBody);
    lSec.appendChild(lCard);
    wrap.appendChild(lSec);
  }

  function mergeSeries(sa, sb) {
    var map = new Map();
    var put = function (series, key) {
      (series || []).forEach(function (p) {
        var step = Number(p[0]);
        if (!isFinite(step)) return;
        var row = map.get(step) || { step: step };
        row[key] = Number(p[1]);
        map.set(step, row);
      });
    };
    put(sa, 'a');
    put(sb, 'b');
    return Array.from(map.values()).sort(function (x, y) { return x.step - y.step; });
  }

  function flat(o, prefix, out) {
    Object.keys(o || {}).forEach(function (k) {
      var key = prefix ? prefix + '.' + k : k;
      var v = o[k];
      if (v && typeof v === 'object' && !Array.isArray(v)) flat(v, key, out);
      else out[key] = v;
    });
    return out;
  }

  function configDiff(cfgA, cfgB) {
    var fa = flat(cfgA, '', {});
    var fb = flat(cfgB, '', {});
    var keys = [];
    Object.keys(fa).forEach(function (k) { if (keys.indexOf(k) < 0) keys.push(k); });
    Object.keys(fb).forEach(function (k) { if (keys.indexOf(k) < 0) keys.push(k); });

    var groupRank = {};
    GROUP_DEFS.forEach(function (g, i) {
      g.keys.forEach(function (k) { groupRank[k] = i; });
    });
    keys.sort(function (x, y) {
      var rx = groupRank[x.split('.')[0]];
      var ry = groupRank[y.split('.')[0]];
      var gx = rx === undefined ? 99 : rx;
      var gy = ry === undefined ? 99 : ry;
      return gx === gy ? x.localeCompare(y) : gx - gy;
    });

    var all = [];
    var changed = [];
    keys.forEach(function (k) {
      var a = fa[k];
      var b = fb[k];
      var same = JSON.stringify(a === undefined ? null : a) === JSON.stringify(b === undefined ? null : b);
      var row = { key: k, a: a, b: b, same: same };
      all.push(row);
      if (!same) changed.push(row);
    });
    return { all: all, changed: changed };
  }

  function samplePairs(a, b) {
    var idx = function (d) {
      var m = new Map();
      ((d.samples && d.samples.steps) || []).forEach(function (g) {
        (g.files || []).forEach(function (f) {
          m.set(g.step + '/' + f, g.dir + '/' + f);
        });
      });
      return m;
    };
    var ma = idx(a);
    var mb = idx(b);
    var out = [];
    ma.forEach(function (pathA, key) {
      var pathB = mb.get(key);
      if (!pathB) return;
      var cut = key.indexOf('/');
      out.push({ step: Number(key.slice(0, cut)), file: key.slice(cut + 1), pathA: pathA, pathB: pathB });
    });
    out.sort(function (x, y) { return x.step - y.step || x.file.localeCompare(y.file); });
    return out.slice(-24);
  }

  function exportDiff(a, b, rows) {
    var payload = {
      kind: 'danlu.compare',
      at: new Date().toISOString(),
      a: a.rel,
      b: b.rel,
      changed: rows.map(function (r) {
        return { key: r.key, a: r.a === undefined ? null : r.a, b: r.b === undefined ? null : r.b };
      })
    };
    var blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    var link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = 'danlu-diff-' + (a.name || 'a') + '-vs-' + (b.name || 'b') + '.json';
    link.click();
    setTimeout(function () { URL.revokeObjectURL(link.href); }, 4000);
  }

  /* ============================================================ 导出 */

  function exportJson(d) {
    var payload = {
      kind: 'danlu.params',
      version: 1,
      exported_at: new Date().toISOString(),
      source_run: d.rel,
      params: d.params
    };
    var blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    var a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'danlu-params-' + String(d.name || 'run').replace(/[^\w.-]+/g, '_') + '.json';
    a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); }, 4000);
  }

  /* ============================================================ DOM / 挂载 */

  function buildDom(host) {
    App.clear(host);
    var wrap = el('div', 'hist');

    var aside = el('aside', 'hist-list');
    var filter = el('div', 'hist-filter');
    var q = el('input');
    q.type = 'search';
    q.id = 'q';
    q.placeholder = '搜索 run 名 / 算法';
    q.autocomplete = 'off';
    q.className = 'ctl';
    q.setAttribute('aria-label', '搜索训练记录');
    filter.appendChild(q);
    var sort = el('select');
    sort.id = 'sortBy';
    sort.className = 'ctl ctl-select';
    sort.setAttribute('aria-label', '排序');
    [['time', '按时间'], ['step', '按步数'], ['loss', '按 loss']].forEach(function (p) {
      var o = el('option', '', p[1]);
      o.value = p[0];
      sort.appendChild(o);
    });
    filter.appendChild(sort);
    aside.appendChild(filter);
    aside.appendChild(el('p', 'hist-count', '载入中…'));
    aside.querySelector('.hist-count').id = 'count';
    aside.appendChild(el('p', 'pick-hint', ''));
    aside.querySelector('.pick-hint').id = 'pickHint';
    var ul = el('ul', 'run-list');
    ul.id = 'runList';
    aside.appendChild(ul);
    wrap.appendChild(aside);

    var detail = el('section', 'hist-detail');
    detail.id = 'detail';
    var card = el('section', 'card');
    var body = el('div', 'card-body');
    body.appendChild(el('p', 'empty-line', '左侧选一次训练，这里显示它的参数、曲线、采样图和日志。'));
    card.appendChild(body);
    detail.appendChild(card);
    wrap.appendChild(detail);

    host.appendChild(wrap);

    q.addEventListener('input', function (e) {
      S.q = e.target.value;
      renderList();
    });
    sort.addEventListener('change', function (e) {
      S.sort = e.target.value;
      renderList();
    });
  }

  var wired = false;
  App.onRoute(function (r) {
    if (r.view !== 'history') {
      S.charts.forEach(function (c) { if (c.destroy) c.destroy(); });
      S.charts = [];
      return;
    }
    var host = document.getElementById('view');
    if (!host) return;
    if (host.dataset.mounted !== 'history') {
      host.dataset.mounted = 'history';
      buildDom(host);
    }
    loadList(r.query.get('run') || '');
  });

  function loadList(wantRun) {
    $('#count').textContent = '载入中…';
    return App.api('/api/history', { timeout: 25000 }).then(function (d) {
      S.runs = (d && d.runs) || [];
      renderList();
      if (!S.runs.length) return null;
      var target = '';
      if (wantRun) {
        var hit = null;
        S.runs.forEach(function (x) { if (!hit && (x.rel === wantRun || x.name === wantRun)) hit = x; });
        target = hit ? hit.rel : wantRun;
      } else if (S.rel) {
        var keep = null;
        S.runs.forEach(function (x) { if (!keep && x.rel === S.rel) keep = x; });
        if (keep) target = S.rel;
      }
      if (!target) {
        // 默认选最近的一条（列表本身按 mtime 倒序给的）
        target = S.runs[0].rel;
      }
      S.rel = '';
      select(target);
      return null;
    }).catch(function (e) {
      $('#count').textContent = '读取失败：' + ((e && e.message) || e);
      showEmptyDetail();
      return null;
    });
  }
})();
