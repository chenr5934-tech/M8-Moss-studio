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
    timer: 0,
    enhanceTimer: 0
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
    maxTextTokens: [1024, 2048, 4096]
  };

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

    var scen = el('div', { class: 'v3-tb-group v3-scenarios' });
    scen.appendChild(el('span', { class: 'v3-tb-label', text: '场景方案' }));
    SCENARIOS.forEach(function (sc) {
      var b = el('button', {
        class: 'v3-btn v3-btn-accent', type: 'button', 'data-scenario': sc.id,
        title: sc.desc, text: sc.label
      });
      scen.appendChild(b);
    });
    bar.appendChild(scen);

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

  function applyScenario(id) {
    var sc = null;
    SCENARIOS.forEach(function (s) { if (s.id === id) sc = s; });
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

  /* ---------------------------------------------------------- 同步 */
  function sync() {
    if (!inParams()) return;
    S.toolbar = ensureToolbar();
    markRows();
    enhanceRows();
  }

  function schedule() {
    window.clearTimeout(S.enhanceTimer);
    S.enhanceTimer = window.setTimeout(sync, 180);
  }

  function watch() {
    var groups = document.getElementById('groups');
    if (!groups || S.observer) return;
    S.observer = new MutationObserver(function (muts) {
      for (var i = 0; i < muts.length; i++) {
        if (muts[i].type === 'childList') { schedule(); break; }
      }
    });
    S.observer.observe(groups, { childList: true, subtree: true });
  }

  function tick() {
    if (!inParams()) return;
    S.toolbar = ensureToolbar();
    markRows();
    watch();
  }

  App.onRoute(function (r) {
    if (r.view !== 'params') return;
    window.setTimeout(function () { sync(); watch(); }, 60);
    window.setTimeout(sync, 900);
  });

  ['input', 'change', 'click'].forEach(function (type) {
    document.addEventListener(type, function () { if (inParams()) schedule(); }, true);
  });

  S.timer = window.setInterval(tick, 700);
  window.setTimeout(sync, 300);
})();
