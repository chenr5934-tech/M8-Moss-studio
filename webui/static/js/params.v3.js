/* 丹炉 v3 · 参数页增强层（只加不改）
 *
 * 在 params.js / form.js 之上叠加：快捷预设、场景方案、只看已改、整数步进器、
 * 快捷键说明。字段渲染、校验、点火、队列、方案、历史回填全部沿用原实现，
 * 这里不改任何已有 DOM id / class，也不重渲染 #view。
 */
(function () {
  'use strict';

  var App = window.App;
  if (!App || !App.form || !App.el) return;
  var el = App.el;

  var S = {
    toolbar: null,
    onlyChanged: false,
    advOpen: false,
    observer: null,
    observed: null,
    timer: 0,
    enhanceTimer: 0,
    dsCache: {},
    dsTimer: 0,
    dsPath: '',
    dsSeq: 0,
    dsError: ''
  };

  /* 常用取值：点一下就填进控件（仍然走 App.form.setValue -> 预览 / 校验照旧） */
  var FIELD_PRESETS = {
    targetSize: ['512,512', '768,768', '896,1152', '1024,1024', '1280,1280'],
    maxTokens: [2560, 4096, 4608, 6144, 8192, 12288],
    batchSize: [1, 2, 4, 8],
    lr: [5e-5, 1e-4, 2e-4, 5e-4],
    dim: [8, 16, 32, 64, 128],
    alpha: [8, 16, 32, 64, 128],
    steps: [500, 1000, 2000, 3000, 4000, 8000],
    gradAcc: [1, 2, 4, 8],
    warmup: [0, 30, 100, 300],
    sampleEvery: [0, 50, 100, 200, 500],
    sampleSteps: [10, 20, 30, 50],
    saveEvery: [0, 100, 200, 500],
    maxTextTokens: [1024, 2048, 4096],
    sliderEpochs: [2, 12, 20],
    sliderRank: [8, 16, 32],
    sliderSaveEvery: [150, 180, 300],
    sliderSceneLimit: [0, 3, 10, 30],
    sliderGenSteps: [10, 13]
  };

  /* 滑块炼制方案：全流程 / 只准备数据 / 只导出 */
  var SLIDER_SCENARIOS = [
    {
      id: 'slider_full', label: '全流程炼制',
      desc: '按自定义样本描述：冻结底模生成正/负目标图 → 带符号 LoRA 训练 → ' +
        'ComfyUI LoRA 导出（开启空提示校准与输出头调制拟合）+ 多权重预览',
      set: {
        sliderStage: 'all', sliderDataMode: 'custom', sliderSceneLimit: 0,
        sliderEpochs: 12, sliderLr: 0.00018, sliderTextLr: 0.029, sliderInit: 0.86,
        sliderStrengths: '1', sliderSaveEvery: 180,
        sliderCalibrate: true, sliderTextGain: 1.0, sliderJointGain: 1.0,
        sliderPreviewOn: true, sliderExportName: 'MOSS_Image_Base_Slider'
      }
    },
    {
      id: 'slider_data', label: '只准备数据',
      desc: '按自定义样本描述生成正/负目标图与潜变量缓存：先检查每组正负目标图是否只差目标概念，再训练',
      set: { sliderStage: 'data', sliderDataMode: 'custom' }
    },
    {
      id: 'slider_export', label: '只导出校准',
      desc: '跳过目标图生成与训练：用「续训/导出检查点」里填的检查点只跑导出与校准',
      set: { sliderStage: 'export', sliderCalibrate: true }
    }
  ];

  /* 场景方案：一次点一串常用组合，之后仍可逐项改 */
  var SCENARIOS = [
    {
      id: 'quick', label: '快速试跑',
      desc: '200 步、每 50 步出图、不留续训快照：先看流程通不通',
      set: { steps: 200, saveEvery: 100, sampleEvery: 50, keepCheckpoints: false }
    },
    {
      id: 'vram8', label: '8 GB 稳妥',
      desc: 'minimal 档 + int8 底模 + 768² + 4608 token，文本编码器与 VAE 走离线缓存',
      set: {
        memory: 'minimal', basePrecision: 'int8', targetSize: '768,768',
        maxTokens: 4608, latentCache: 'offline', textCache: 'offline'
      }
    },
    {
      id: 'vram24', label: '24 GB 均衡',
      desc: 'balanced 档 + 1024² + 12288 token',
      set: { memory: 'balanced', targetSize: '1024,1024', maxTokens: 12288 }
    }
  ];

  var SHORTCUTS = [
    ['g 然后 p / m / h / o', '切到 参数 / 监控 / 历史 / 输出'],
    ['/', '聚焦参数搜索'],
    ['Ctrl / Cmd + Enter', '开始训练'],
    ['Esc', '清空搜索 / 收起抽屉'],
    ['点字段右侧徽标', '恢复这一项的默认值']
  ];

  function fields() {
    var s = App.state && App.state.schema;
    return (s && s.fields) || [];
  }

  function fieldOf(key) {
    var list = fields();
    for (var i = 0; i < list.length; i++) {
      if (list[i].key === key) return list[i];
    }
    return null;
  }

  function inParams() {
    return document.documentElement.dataset.view === 'params' &&
      !!document.querySelector('.params');
  }

  function rowOf(key) {
    return document.querySelector('.params .field[data-key="' + key + '"]');
  }

  function visible(field) {
    try { return App.form.visible(field); } catch (e) { return true; }
  }

  function has(key) {
    var c = (App.state && App.state.changes) || {};
    return Object.prototype.hasOwnProperty.call(c, key);
  }

  function fmtPreset(v) {
    if (typeof v === 'number') {
      if (Math.abs(v) < 0.001 && v !== 0) return v.toExponential(0).replace('e-', 'e-');
      return String(v);
    }
    return String(v).replace(',', '×');
  }

  /* ---------------------------------------------------------- 对话框 */
  function openDialog(title, bodyNode, okText) {
    var dlg = el('dialog', { class: 'dlg v3-dlg' });
    var head = el('div', { class: 'v3-dlg-head' }, [el('h3', { text: title })]);
    var close = el('button', {
      class: 'icon-btn icon-btn-sm', type: 'button', 'aria-label': '关闭', text: '×'
    });
    head.appendChild(close);
    dlg.appendChild(head);
    dlg.appendChild(bodyNode);
    var act = el('div', { class: 'dlg-act' });
    var ok = el('button', { class: 'btn btn-primary', type: 'button', text: okText || '知道了' });
    act.appendChild(ok);
    dlg.appendChild(act);
    document.body.appendChild(dlg);
    function shut() {
      try { dlg.close(); } catch (e) {}
      dlg.remove();
    }
    close.addEventListener('click', shut);
    ok.addEventListener('click', shut);
    dlg.addEventListener('cancel', function (ev) { ev.preventDefault(); shut(); });
    if (typeof dlg.showModal === 'function') dlg.showModal();
    return dlg;
  }

  /* ---------------------------------------------------------- 工具条 */
  function buildToolbar() {
    var bar = el('div', { class: 'v3-toolbar', role: 'toolbar', 'aria-label': '调参工具' });

    var group = el('div', { class: 'v3-tb-group' });
    var filter = el('button', {
      class: 'v3-btn', type: 'button', 'data-act': 'filter', 'aria-pressed': 'false',
      title: '只显示你改过的字段', text: '只看已改'
    });
    var adv = el('button', {
      class: 'v3-btn', type: 'button', 'data-act': 'adv',
      title: '展开 / 收起所有分组里的「高级」折叠', text: '展开高级'
    });
    var reset = el('button', {
      class: 'v3-btn', type: 'button', 'data-act': 'reset',
      title: '清空所有改动，回到层默认值', text: '重置全部'
    });
    var help = el('button', {
      class: 'v3-btn', type: 'button', 'data-act': 'help', text: '快捷键'
    });
    group.appendChild(filter);
    group.appendChild(adv);
    group.appendChild(reset);
    group.appendChild(help);
    bar.appendChild(group);

    var scen = el('div', { class: 'v3-tb-group v3-scenarios v3-lora-scenarios' });
    scen.appendChild(el('span', { class: 'v3-tb-label', text: '场景方案' }));
    SCENARIOS.forEach(function (sc) {
      var b = el('button', {
        class: 'v3-btn v3-btn-accent', type: 'button', 'data-scenario': sc.id,
        title: sc.desc, text: sc.label
      });
      scen.appendChild(b);
    });
    bar.appendChild(scen);

    var sscen = el('div', { class: 'v3-tb-group v3-scenarios v3-slider-scenarios', hidden: 'hidden' });
    sscen.appendChild(el('span', { class: 'v3-tb-label', text: '滑块方案' }));
    SLIDER_SCENARIOS.forEach(function (sc) {
      var b = el('button', {
        class: 'v3-btn v3-btn-accent', type: 'button', 'data-scenario': sc.id,
        title: sc.desc, text: sc.label
      });
      sscen.appendChild(b);
    });
    bar.appendChild(sscen);

    bar.addEventListener('click', onToolbarClick);
    return bar;
  }

  function ensureToolbar() {
    var main = document.querySelector('.params .params-main');
    if (!main) return null;
    var bar = main.querySelector('.v3-toolbar');
    if (bar) return bar;
    bar = buildToolbar();
    var toc = main.querySelector('.toc-bar');
    if (toc && toc.nextSibling) main.insertBefore(bar, toc.nextSibling);
    else if (toc) main.appendChild(bar);
    else main.insertBefore(bar, main.firstChild);
    return bar;
  }

  function onToolbarClick(ev) {
    var btn = ev.target.closest('button');
    if (!btn) return;
    var act = btn.getAttribute('data-act');
    var sc = btn.getAttribute('data-scenario');
    if (act === 'filter') {
      S.onlyChanged = !S.onlyChanged;
      btn.setAttribute('aria-pressed', S.onlyChanged ? 'true' : 'false');
      applyFilter();
    } else if (act === 'adv') {
      S.advOpen = !S.advOpen;
      btn.textContent = S.advOpen ? '收起高级' : '展开高级';
      document.querySelectorAll('.params details.adv').forEach(function (d) { d.open = S.advOpen; });
    } else if (act === 'reset') {
      confirmReset();
    } else if (act === 'help') {
      showShortcuts();
    } else if (sc) {
      applyScenario(sc);
    }
  }

  function applyFilter() {
    var root = document.querySelector('.params');
    if (!root) return;
    root.classList.toggle('v3-only-changed', S.onlyChanged);
    if (S.onlyChanged) {
      document.querySelectorAll('.params details.adv').forEach(function (d) { d.open = true; });
      document.querySelectorAll('.params .group.is-folded').forEach(function (g) {
        var fold = g.querySelector('.fold');
        if (fold) fold.click();
      });
    }
  }

  function confirmReset() {
    var n = Object.keys((App.state && App.state.changes) || {}).length;
    if (!n) {
      App.toast('现在没有改动', '');
      return;
    }
    var body = el('div', { class: 'v3-dlg-body' }, [
      el('p', { text: '会清空当前 ' + n + ' 项改动，全部回到层默认值。已保存的方案和正在跑的训练不受影响。' })
    ]);
    var dlg = openDialog('重置全部改动？', body, '清空改动');
    var ok = dlg.querySelector('.btn-primary');
    ok.addEventListener('click', function () {
      App.form.reset(null);
      sync();
    });
  }

  function showShortcuts() {
    var body = el('div', { class: 'v3-dlg-body' });
    var dl = el('dl', { class: 'v3-keys' });
    SHORTCUTS.forEach(function (p) {
      dl.appendChild(el('dt', { class: 'mono', text: p[0] }));
      dl.appendChild(el('dd', { text: p[1] }));
    });
    body.appendChild(dl);
    openDialog('快捷键', body, '知道了');
  }

  function sliderModeOn() {
    try { return String(App.form.value('trainMode')) === 'slider'; } catch (e) { return false; }
  }

  function syncSliderScenarios() {
    var on = sliderModeOn();
    document.querySelectorAll('.params .v3-scenarios').forEach(function (box) {
      var isSlider = box.classList.contains('v3-slider-scenarios');
      box.hidden = isSlider ? !on : on;
    });
  }

  function applyScenario(id) {
    var sc = null;
    SCENARIOS.concat(SLIDER_SCENARIOS).forEach(function (s) { if (s.id === id) sc = s; });
    if (!sc) return;
    var body = el('div', { class: 'v3-dlg-body' });
    body.appendChild(el('p', { text: sc.desc }));
    var ul = el('ul', { class: 'v3-scen-list' });
    var applied = [];
    Object.keys(sc.set).forEach(function (key) {
      var f = fieldOf(key);
      if (!f || !visible(f)) return;
      applied.push([key, sc.set[key]]);
      ul.appendChild(el('li', {}, [
        el('b', { text: f.label }),
        el('span', { class: 'mono', text: ' → ' + App.form.fmtValue(f, sc.set[key]) })
      ]));
    });
    if (!applied.length) {
      body.appendChild(el('p', { text: '当前条件下这些字段都不可见，没有可套用的项。' }));
    } else {
      body.appendChild(ul);
    }
    body.appendChild(el('p', { class: 'v3-note', text: '套用后仍可逐项修改；预览和校验会照常重算。' }));
    var dlg = openDialog('套用「' + sc.label + '」？', body, '套用');
    var ok = dlg.querySelector('.btn-primary');
    ok.addEventListener('click', function () {
      applied.forEach(function (p) { App.form.setValue(p[0], p[1]); });
      sync();
      App.toast('已套用「' + sc.label + '」', 'ok');
    });
  }

  /* ---------------------------------------------------------- 改动高亮 */

  function markRows() {
    document.querySelectorAll('.params .group, .params details.adv').forEach(function (g) {
      g.classList.remove('v3-has-change');
    });
    document.querySelectorAll('.params .field[data-key]').forEach(function (row) {
      var on = has(row.dataset.key);
      row.classList.toggle('is-changed', on);
      if (!on) return;
      var adv = row.closest('details.adv');
      if (adv) adv.classList.add('v3-has-change');
      var group = row.closest('.group');
      if (group) group.classList.add('v3-has-change');
    });
  }

  /* ---------------------------------------------------------- 预设 / 步进器 */
  function enhanceRows() {
    if (!inParams()) return;
    fields().forEach(function (f) {
      var row = rowOf(f.key);
      if (!row) return;
      var ctl = row.querySelector('.field-ctl');
      if (!ctl) return;
      var presets = FIELD_PRESETS[f.key];
      if (presets && !ctl.querySelector('.v3-presets')) {
        var box = el('div', { class: 'v3-presets', role: 'group', 'aria-label': f.label + ' 常用值' });
        presets.forEach(function (v) {
          var b = el('button', { class: 'v3-chip', type: 'button', text: fmtPreset(v), title: '填入 ' + String(v) });
          b.addEventListener('click', function () { App.form.setValue(f.key, v); });
          box.appendChild(b);
        });
        ctl.appendChild(box);
      }
      var input = ctl.querySelector('input[type="number"]');
      if (f.type === 'int' && input && !ctl.querySelector('.v3-step')) {
        ctl.classList.add('v3-has-step');
        var minus = el('button', { class: 'v3-step', type: 'button', 'aria-label': '减小', text: '−' });
        var plus = el('button', { class: 'v3-step', type: 'button', 'aria-label': '增大', text: '+' });
        minus.addEventListener('click', function () { step(input, f, -1); });
        plus.addEventListener('click', function () { step(input, f, 1); });
        ctl.insertBefore(minus, input);
        ctl.insertBefore(plus, input.nextSibling);
      }
    });
  }

  function step(input, f, dir) {
    var cur = Number(input.value);
    if (!isFinite(cur)) {
      var d = Number(App.form.defaultValue(f));
      cur = isFinite(d) ? d : 0;
    }
    var st = f.step != null ? Number(f.step) : 1;
    if (!isFinite(st) || st <= 0) st = 1;
    var next = cur + dir * st;
    if (f.min != null) next = Math.max(Number(f.min), next);
    if (f.max != null) next = Math.min(Number(f.max), next);
    next = Math.round(next);
    input.value = String(next);
    input.dispatchEvent(new Event('input', { bubbles: true }));
  }

  function fmtPass(v) {
    var n = Number(v);
    if (!isFinite(n) || n <= 0) return '0';
    if (n < 10) return n.toFixed(2).replace(/\.?0+$/, '');
    return n.toFixed(1).replace(/\.0$/, '');
  }

  function formVal(key, fb) {
    try {
      var v = App.form.value(key);
      return (v === undefined || v === null || v === '') ? fb : v;
    } catch (e) {
      return fb;
    }
  }

  function parseArea(raw) {
    if (typeof raw === 'number' && isFinite(raw) && raw > 0) return raw;
    if (Array.isArray(raw) && raw.length === 2) {
      var aw = Number(raw[0]);
      var ah = Number(raw[1]);
      if (isFinite(aw) && isFinite(ah) && aw > 0 && ah > 0) return aw * ah;
    }
    var text = String(raw || '').trim().toLowerCase().replace('x', ',');
    if (text && /^\d+(?:\.\d+)?$/.test(text)) {
      var n = Number(text);
      if (isFinite(n) && n > 0) return n;
    }
    var parts = text.split(',').map(function (x) { return x.trim(); }).filter(Boolean);
    if (parts.length === 2) {
      var w = Number(parts[0]);
      var h = Number(parts[1]);
      if (isFinite(w) && isFinite(h) && w > 0 && h > 0) return w * h;
    }
    return 1024 * 1024;
  }

  function ensureStepsEst() {
    var row = rowOf('steps');
    if (!row) return null;
    var ctl = row.querySelector('.field-ctl');
    if (!ctl) return null;
    var box = ctl.querySelector('.v3-steps-est');
    if (!box) {
      box = el('p', { class: 'v3-steps-est', id: 'v3StepsEst', role: 'status', 'aria-live': 'polite' });
      ctl.appendChild(box);
    }
    return box;
  }

  var DS_CACHE_TTL_MS = 60000;

  function cachedDs(path) {
    var entry = S.dsCache[path];
    if (!entry) return null;
    if (Date.now() - entry.ts > DS_CACHE_TTL_MS) {
      delete S.dsCache[path];
      return null;
    }
    return entry.info;
  }

  function probeDatasetForSteps(path) {
    if (!path) {
      S.dsPath = '';
      S.dsError = '';
      renderStepsEst();
      return;
    }
    if (cachedDs(path)) {
      S.dsPath = path;
      S.dsError = '';
      renderStepsEst();
      return;
    }
    if (S.dsPath === path && S.dsTimer) return;
    S.dsPath = path;
    S.dsError = '';
    window.clearTimeout(S.dsTimer);
    var seq = ++S.dsSeq;
    S.dsTimer = window.setTimeout(function () {
      S.dsTimer = 0;
      App.api('/api/probe?dataset=' + encodeURIComponent(path), { timeout: 15000 }).then(function (d) {
        if (seq !== S.dsSeq) return;
        var ds = (d && d.dataset) || null;
        if (ds) S.dsCache[path] = { info: ds, ts: Date.now() };
        S.dsError = '';
        renderStepsEst();
      }, function () {
        if (seq !== S.dsSeq) return;
        S.dsError = '暂未读到数据集图数';
        renderStepsEst();
      });
    }, 450);
  }

  function renderStepsEst() {
    if (!inParams()) return;
    var box = ensureStepsEst();
    if (!box) return;
    var dsPath = String(formVal('dataset', '')).trim();
    if (!dsPath) {
      box.textContent = '填好数据集路径后自动估算每张图训练遍数';
      box.dataset.state = 'idle';
      return;
    }
    var info = cachedDs(dsPath);
    if (!info) {
      box.textContent = S.dsError || '正在统计数据集图数…';
      box.dataset.state = S.dsError ? 'warn' : 'idle';
      return;
    }
    if (!info.exists || !info.images) {
      box.textContent = info.exists ? '当前数据集目录里没找到图片' : '找不到这个数据集目录';
      box.dataset.state = 'warn';
      return;
    }
    var source = String(formVal('source', 'folder'));
    var kohyaUnique = Number(info.kohya_unique || 0);
    var kohyaImages = Number(info.kohya_images || 0);
    var uniqueImages = (source === 'kohya' && kohyaUnique > 0) ? kohyaUnique : Number(info.images || 0);
    var steps = Math.max(0, Math.round(Number(formVal('steps', 0)) || 0));
    if (!steps || !uniqueImages) {
      box.textContent = '共 ' + uniqueImages + ' 张图，填好步数后自动估算遍数';
      box.dataset.state = 'idle';
      return;
    }
    var gradAcc = Math.max(1, Math.round(Number(formVal('gradAcc', 1)) || 1));
    var batching = String(formVal('batching', 'tokens'));
    var isCount = batching === 'count';
    var effPerStep;
    var detail;
    if (isCount) {
      var bs = Math.max(1, Math.round(Number(formVal('batchSize', 1)) || 1));
      effPerStep = bs * gradAcc;
      detail = uniqueImages + ' 张 · ' + effPerStep + ' 张/步，共 ' + (steps * effPerStep) + ' 张次';
    } else {
      var area = parseArea(formVal('targetSize', '1024,1024'));
      var imgTok = Math.max(1, Math.round(area / 256));
      var cpt = Math.max(0.5, Number(formVal('textCharsPerToken', 3.5)) || 3.5);
      var overheadRaw = formVal('textOverheadTokens', 12);
      var overhead = isFinite(Number(overheadRaw)) ? Number(overheadRaw) : 12;
      var capAvg = Number(info.cap_avg || 0);
      var txtTok = capAvg > 0 ? Math.max(1, Math.round(capAvg / cpt) + overhead) : 64;
      var maxTokens = Math.max(256, Number(formVal('maxTokens', 4608)) || 4608);
      var perMicro = Math.max(1, Math.floor(maxTokens / (imgTok + txtTok)));
      var maxSamples = Math.max(0, Math.round(Number(formVal('maxSamples', 0)) || 0));
      if (maxSamples > 0) perMicro = Math.min(perMicro, maxSamples);
      effPerStep = perMicro * gradAcc;
      var side = Math.round(Math.sqrt(area));
      detail = uniqueImages + ' 张 · 约 ' + effPerStep + ' 张/步（按 ' + side + '² 与字幕估）';
    }
    var totalSeen = steps * effPerStep;
    var passes = totalSeen / uniqueImages;
    var text = (info.truncated ? '前 20000 项内：' : '')
      + '预计每张图' + (isCount ? ' ' : '约 ') + fmtPass(passes) + ' 遍（' + detail + '）';
    if (source === 'kohya' && kohyaImages > uniqueImages) {
      text += ' · 加权 1 轮 ' + kohyaImages + ' 次（约 ' + fmtPass(totalSeen / kohyaImages) + ' 轮）';
    }
    box.textContent = text;
    box.dataset.state = 'ok';
  }

  function syncStepsEst() {
    if (!inParams()) return;
    ensureStepsEst();
    var dsPath = String(formVal('dataset', '')).trim();
    if (dsPath !== S.dsPath || (dsPath && !cachedDs(dsPath))) {
      probeDatasetForSteps(dsPath);
    } else {
      renderStepsEst();
    }
  }

  /* ---------------------------------------------------------- 同步 */
  function sync() {
    if (!inParams()) return;
    S.toolbar = ensureToolbar();
    markRows();
    enhanceRows();
    syncStepsEst();
    syncSliderScenarios();
  }

  function schedule() {
    window.clearTimeout(S.enhanceTimer);
    S.enhanceTimer = window.setTimeout(sync, 180);
  }

  function unwatch() {
    if (S.observer) {
      try { S.observer.disconnect(); } catch (e) {}
      S.observer = null;
      S.observed = null;
    }
  }

  function watch() {
    var groups = document.getElementById('groups');
    if (!groups) { unwatch(); return; }
    if (S.observer && S.observed === groups) return;
    unwatch();
    S.observer = new MutationObserver(function (muts) {
      for (var i = 0; i < muts.length; i++) {
        if (muts[i].type === 'childList') { schedule(); break; }
      }
    });
    S.observed = groups;
    S.observer.observe(groups, { childList: true, subtree: true });
  }

  function tick() {
    if (document.hidden || !inParams()) return;
    S.toolbar = ensureToolbar();
    markRows();
    watch();
  }

  App.onRoute(function (r) {
    if (r.view !== 'params') {
      unwatch();
      window.clearTimeout(S.enhanceTimer);
      window.clearTimeout(S.dsTimer);
      S.dsTimer = 0;
      return;
    }
    window.setTimeout(function () { sync(); watch(); }, 60);
    window.setTimeout(sync, 900);
  });

  ['input', 'change'].forEach(function (type) {
    document.addEventListener(type, function (ev) {
      if (!inParams()) return;
      if (ev.target && ev.target.closest && ev.target.closest('.params')) schedule();
    }, true);
  });
  document.addEventListener('click', function (ev) {
    if (!inParams()) return;
    var t = ev.target;
    if (t && t.closest && t.closest('.params button, .params input, .params select, .params textarea, .params summary, .params [role="switch"], .params [role="radio"], .params [role="option"]')) {
      schedule();
    }
  }, true);

  S.timer = window.setInterval(tick, 700);
  window.setTimeout(sync, 300);
})();
