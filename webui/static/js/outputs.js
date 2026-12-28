/* 丹炉 · 输出视图
 *
 * 职责（PRD §4 / P1-1 / P1-2）：所有 run 的导出按 run 分成文件夹（默认收起，点开看文件，
 * 步数倒序）；
 * 选中若干条复制到面板级统一目录（默认 runs/_exports），复制前算总体积并二次确认。
 * 只复制文件 —— 本页不改任何训练配置、不删文件、不改文件名（AUDIT C 边界）。
 *
 * 接口：GET /api/outputs -> {items[{rel,path,name,run,run_dir,step,format,size,mtime,time}], total, bytes, unified{dir,count,bytes}}
 *      POST /api/outputs/copy {rel[], dir} -> {ok, copied[], skipped[], dir, bytes, count}
 *      POST /api/outputs/reveal {rel[]} -> {ok, opened[], skipped[]}（在文件管理器里定位选中文件）
 * 没有「打开所在文件夹」的接口，所以只显示路径文本 + 复制路径，不造接口。
 */
(function () {
  'use strict';

  var App = window.App;
  if (!App) return;
  var el = App.el;
  var $ = function (id) { return document.getElementById(id); };

  var OPEN_KEY = 'danlu.out.open.v1';

  function loadOpen() {
    try { return JSON.parse(localStorage.getItem(OPEN_KEY) || '{}') || {}; } catch (e) { return {}; }
  }

  function saveOpen() {
    try { localStorage.setItem(OPEN_KEY, JSON.stringify(S.open)); } catch (e) { /* 存不了就不存 */ }
  }

  var S = {
    items: [],
    bytes: 0,
    unified: { dir: '', count: 0, bytes: 0 },
    picked: {},        // rel -> true
    open: loadOpen(),  // run 名 -> 文件夹是否展开
    format: '',
    run: '',
    q: '',
    loading: false,
    dir: ''            // 目标目录（空 = 后端默认 runs/_exports）
  };

  function fmtSize(n) {
    var v = Number(n) || 0;
    if (!v) return '0 B';
    var u = ['B', 'KB', 'MB', 'GB'];
    var i = 0;
    var x = v;
    while (x >= 1024 && i < u.length - 1) { x /= 1024; i += 1; }
    return (x < 10 ? x.toFixed(1) : Math.round(x)) + ' ' + u[i];
  }

  function fmtTime(v) {
    if (!v) return '—';
    var d = (typeof v === 'string') ? new Date(v) : new Date(Number(v) * 1000);
    if (isNaN(d.getTime())) return String(v);
    var p = function (x) { return x < 10 ? '0' + x : String(x); };
    return d.getFullYear() + '-' + p(d.getMonth() + 1) + '-' + p(d.getDate()) + ' ' +
      p(d.getHours()) + ':' + p(d.getMinutes());
  }

  function nameOf(it) { return String(it.name || it.file || (it.rel || '').split('/').pop() || '—'); }
  function runOf(it) { return String(it.run || (it.run_dir || '').split(/[\\/]/).pop() || '—'); }

  function copyText(text, okText) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () {
        App.toast(okText, 'ok');
      }).catch(function () { App.toast('复制失败，请手动选中', 'err'); });
    } else {
      App.toast('这个浏览器不支持剪贴板', 'warn');
    }
  }

  function folderOf(it) {
    return String(it.path || it.rel || '').replace(/\\/g, '/').replace(/\/[^/]*$/, '');
  }

  // 导出文件在磁盘上就是「一个 run 一个文件夹」，列表按这个结构分组，默认收起
  function groupRows(rows) {
    var groups = [];
    var index = {};
    rows.forEach(function (it) {
      var key = runOf(it);
      var g = index[key];
      if (!g) {
        g = index[key] = { key: key, items: [], bytes: 0, latest: it, folder: folderOf(it) };
        groups.push(g);
      }
      g.items.push(it);
      g.bytes += Number(it.size) || 0;
    });
    groups.forEach(function (g) {
      // 服务端给的是文件夹自己的创建时间；旧面板没有这个字段，用最早那个文件的写入时间顶上
      var exact = Number(g.items[0].dir_created);
      if (exact > 0) { g.created = exact; return; }
      var oldest = Math.min.apply(null, g.items.map(function (x) { return Number(x.mtime) || Infinity; }));
      g.created = isFinite(oldest) ? oldest : 0;
    });
    return groups;
  }

  function toggleGroup(key) {
    if (S.open[key]) delete S.open[key];
    else S.open[key] = true;
    saveOpen();
    renderTable();
  }

  function pickedList() {
    return S.items.filter(function (x) { return S.picked[x.rel]; });
  }

  function pickedBytes() {
    return pickedList().reduce(function (a, x) { return a + (Number(x.size) || 0); }, 0);
  }

  /* ============================================================ 过滤与渲染 */

  function filtered() {
    var q = S.q.trim().toLowerCase();
    return S.items.filter(function (x) {
      if (S.format && String(x.format || '') !== S.format) return false;
      if (S.run && runOf(x) !== S.run) return false;
      if (q) {
        var hay = (nameOf(x) + ' ' + runOf(x) + ' ' + String(x.format || '')).toLowerCase();
        if (hay.indexOf(q) < 0) return false;
      }
      return true;
    });
  }

  function renderHead() {
    var stats = $('outStats');
    if (!stats) return;
    var sel = pickedList();
    App.clear(stats);
    stats.appendChild(el('span', { text: '共 ' }));
    stats.appendChild(el('b', { text: String(S.items.length) }));
    stats.appendChild(el('span', { text: ' 个文件 · ' + fmtSize(S.bytes) }));
    if (sel.length) {
      stats.appendChild(el('span', {
        class: 'out-pick',
        text: '已选 ' + sel.length + ' 个 · ' + fmtSize(pickedBytes())
      }));
    }
    var uni = $('outUnified');
    if (uni) {
      uni.textContent = S.unified.dir
        ? '统一目录 ' + S.unified.dir + ' · 已有 ' + (S.unified.count || 0) + ' 个 / ' + fmtSize(S.unified.bytes)
        : '';
      uni.title = S.unified.dir || '';
    }
    var copyBtn = $('outCopy');
    if (copyBtn) {
      copyBtn.disabled = S.loading || !sel.length;
      copyBtn.textContent = sel.length ? '复制 ' + sel.length + ' 个到统一目录' : '复制到统一目录';
      copyBtn.title = sel.length
        ? '把这 ' + sel.length + ' 个文件复制到统一目录，不改任何训练配置'
        : '先勾选要复制的文件';
    }
    var revealBtn = $('outReveal');
    if (revealBtn) {
      revealBtn.disabled = S.loading || !sel.length;
      revealBtn.title = sel.length
        ? '在文件管理器里打开这 ' + sel.length + ' 个文件所在的文件夹'
        : '先勾选要定位的文件';
    }
    var clearBtn = $('outClearPick');
    if (clearBtn) clearBtn.disabled = !sel.length;
  }

  function renderFilters() {
    var fsel = $('outFormat');
    if (fsel) {
      var formats = {};
      S.items.forEach(function (x) { if (x.format) formats[x.format] = 1; });
      var keys = Object.keys(formats).sort();
      App.clear(fsel);
      fsel.appendChild(el('option', { value: '', text: '全部格式' }));
      keys.forEach(function (k) {
        fsel.appendChild(el('option', { value: k, text: k }));
      });
      fsel.value = keys.indexOf(S.format) >= 0 ? S.format : '';
      if (fsel.value !== S.format) S.format = '';
    }
    var rsel = $('outRun');
    if (rsel) {
      var runs = {};
      S.items.forEach(function (x) { runs[runOf(x)] = 1; });
      var names = Object.keys(runs).sort();
      App.clear(rsel);
      rsel.appendChild(el('option', { value: '', text: '全部 run' }));
      names.forEach(function (k) { rsel.appendChild(el('option', { value: k, text: k })); });
      rsel.value = names.indexOf(S.run) >= 0 ? S.run : '';
      if (rsel.value !== S.run) S.run = '';
    }
  }

  function itemRow(it) {
    var rel = String(it.rel || '');
    var tr = el('tr', { dataset: { rel: rel } });
    if (S.picked[rel]) tr.classList.add('is-pick');

    var tdChk = el('td', { class: 'out-chk' });
    var box = el('input', { type: 'checkbox', 'aria-label': '选择 ' + nameOf(it) });
    box.checked = !!S.picked[rel];
    box.addEventListener('change', function () {
      if (box.checked) S.picked[rel] = true;
      else delete S.picked[rel];
      renderHead();
      renderTable();
    });
    tdChk.appendChild(box);
    tr.appendChild(tdChk);

    var tdName = el('td', { class: 'out-name' });
    tdName.appendChild(el('code', { text: nameOf(it), title: String(it.path || it.rel || '') }));
    tr.appendChild(tdName);

    tr.appendChild(el('td', { class: 'num out-step', text: it.step == null ? '—' : String(it.step) }));
    tr.appendChild(el('td', { class: 'out-fmt' }, [
      el('span', { class: 'fmt-chip', text: String(it.format || '—') })
    ]));
    tr.appendChild(el('td', { class: 'num out-size', text: fmtSize(it.size) }));
    tr.appendChild(el('td', { class: 'out-time mono', text: fmtTime(it.time || it.mtime) }));

    var tdPath = el('td', { class: 'out-path' });
    var pathText = String(it.path || it.rel || '');
    var cp = el('button', {
      class: 'btn btn-sm btn-ghost', type: 'button', text: '复制路径',
      title: pathText, 'aria-label': '复制 ' + nameOf(it) + ' 的完整路径'
    });
    cp.addEventListener('click', function () { copyText(pathText, '已复制路径'); });
    tdPath.appendChild(cp);
    tr.appendChild(tdPath);
    return tr;
  }

  // 文件夹行和表头逐列对齐：勾选框 / 文件（名字 + 个数）/ 步数（最新）/ 格式 / 体积 / 时间（创建）/ 路径
  function folderRow(g) {
    var open = !!S.open[g.key];
    var tr = el('tr', { class: 'out-group', dataset: { run: g.key } });

    var tdChk = el('td', { class: 'out-chk' });
    var all = el('input', {
      type: 'checkbox', title: '全选本组',
      'aria-label': '全选 ' + g.key + ' 里的 ' + g.items.length + ' 个文件'
    });
    var every = g.items.every(function (x) { return S.picked[x.rel]; });
    all.checked = every;
    all.indeterminate = !every && g.items.some(function (x) { return S.picked[x.rel]; });
    all.addEventListener('change', function () {
      g.items.forEach(function (x) { if (all.checked) S.picked[x.rel] = true; else delete S.picked[x.rel]; });
      renderHead();
      renderTable();
    });
    tdChk.appendChild(all);
    tr.appendChild(tdChk);

    var tdName = el('td', { class: 'out-name' });
    var btn = el('button', {
      class: 'out-group-toggle', type: 'button',
      'aria-expanded': open ? 'true' : 'false',
      title: open ? '收起这个文件夹' : '展开这个文件夹'
    });
    btn.appendChild(el('i', { class: 'out-caret', 'aria-hidden': 'true' }));
    var ico = el('span', { class: 'out-folder-ico', 'aria-hidden': 'true' });
    ico.innerHTML = '<svg width="15" height="13" viewBox="0 0 15 13" fill="none">' +
      '<path d="M1 2.4c0-.8.6-1.4 1.4-1.4h3.1L7 2.6h5.6c.8 0 1.4.6 1.4 1.4v6.6c0 .8-.6 1.4-1.4 1.4H2.4c-.8 0-1.4-.6-1.4-1.4V2.4Z" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/></svg>';
    btn.appendChild(ico);
    btn.appendChild(el('b', { text: g.key }));
    btn.addEventListener('click', function () { toggleGroup(g.key); });
    tdName.appendChild(btn);
    tdName.appendChild(el('span', { class: 'out-group-count', text: g.items.length + ' 个' }));
    tr.appendChild(tdName);

    tr.appendChild(el('td', {
      class: 'num out-step', title: '这个文件夹里最新的 step',
      text: '最新 ' + (g.latest.step == null ? '—' : g.latest.step)
    }));

    var fmts = {};
    g.items.forEach(function (x) { if (x.format) fmts[x.format] = 1; });
    var tdFmt = el('td', { class: 'out-fmt' });
    Object.keys(fmts).sort().forEach(function (f) {
      tdFmt.appendChild(el('span', { class: 'fmt-chip', text: f }));
    });
    tr.appendChild(tdFmt);

    tr.appendChild(el('td', { class: 'num out-size', text: fmtSize(g.bytes) }));
    tr.appendChild(el('td', { class: 'out-time mono', text: '创建 ' + fmtTime(g.created) }));

    var tdPath = el('td', { class: 'out-path' });
    tdPath.appendChild(el('span', { class: 'out-group-path mono', text: g.folder, title: g.folder }));
    var cp = el('button', {
      class: 'btn btn-sm btn-ghost', type: 'button', text: '复制路径',
      title: g.folder, 'aria-label': '复制文件夹 ' + g.key + ' 的完整路径'
    });
    cp.addEventListener('click', function () { copyText(g.folder, '已复制文件夹路径'); });
    tdPath.appendChild(cp);
    tr.appendChild(tdPath);
    return tr;
  }

  function renderTable() {
    var body = $('outBody');
    if (!body) return;
    App.clear(body);
    var rows = filtered();

    if (!S.items.length) {
      var tr = el('tr');
      var td = el('td', { colspan: '7', class: 'out-empty' });
      td.appendChild(el('p', { text: '还没有导出文件。训练跑到保存间隔（或跑完收尾）就会有。' }));
      var go = el('button', { class: 'btn btn-primary', type: 'button', text: '去参数页点火' });
      go.addEventListener('click', function () { App.go('params'); });
      td.appendChild(go);
      tr.appendChild(td);
      body.appendChild(tr);
      renderHead();
      return;
    }
    if (!rows.length) {
      var tr2 = el('tr');
      tr2.appendChild(el('td', { colspan: '7', class: 'out-empty', text: '当前筛选下没有文件。' }));
      body.appendChild(tr2);
      renderHead();
      return;
    }

    var allOn = rows.every(function (x) { return S.picked[x.rel]; });
    var head = $('outCheckAll');
    if (head) {
      head.checked = allOn;
      head.indeterminate = !allOn && rows.some(function (x) { return S.picked[x.rel]; });
    }

    groupRows(rows).forEach(function (g) {
      body.appendChild(folderRow(g));
      var open = !!S.open[g.key];
      g.items.forEach(function (it) {
        var tr = itemRow(it);
        if (!open) tr.hidden = true;
        body.appendChild(tr);
      });
    });
    renderHead();
  }

  /* ============================================================ 复制 */

  function copySelected() {
    var sel = pickedList();
    if (!sel.length) return;
    var bytes = pickedBytes();
    var box = el('div');
    box.appendChild(el('p', { text: '把这 ' + sel.length + ' 个文件（共 ' + fmtSize(bytes) + '）复制到：' }));
    box.appendChild(el('p', { class: 'dlg-mono', text: S.dir || S.unified.dir || 'runs/_exports' }));
    var ul = el('ul', { class: 'dlg-list' });
    sel.slice(0, 6).forEach(function (x) { ul.appendChild(el('li', { text: nameOf(x) })); });
    if (sel.length > 6) ul.appendChild(el('li', { text: '…还有 ' + (sel.length - 6) + ' 个' }));
    box.appendChild(ul);
    box.appendChild(el('p', { class: 'dlg-note', text: '只复制文件，不改任何训练配置；目标已有同名文件会跳过。' }));

    var dirInput = el('input', {
      class: 'ctl', type: 'text', placeholder: '目标目录（留空 = runs/_exports）',
      'aria-label': '目标目录', value: S.dir || ''
    });
    box.appendChild(dirInput);

    App.confirm({ title: '复制到统一目录？', body: box, ok: '开始复制' }).then(function (ok) {
      if (!ok) return;
      S.dir = String(dirInput.value || '').trim();
      var btn = $('outCopy');
      if (btn) { btn.disabled = true; btn.textContent = '正在复制…'; }
      App.api('/api/outputs/copy', {
        method: 'POST',
        timeout: 300000,
        body: { rel: sel.map(function (x) { return x.rel; }), dir: S.dir }
      }).then(function (d) {
        var data = d || {};
        if (data.ok === false) {
          App.toast('复制失败：' + String(data.error || '未知原因'), 'err');
          renderHead();
          return;
        }
        var n = (data.copied || []).length;
        var skip = (data.skipped || []).length;
        App.toast('已复制 ' + n + ' 个（' + fmtSize(data.bytes) + '）' + (skip ? '，跳过 ' + skip + ' 个' : ''), skip ? 'warn' : 'ok');
        if (skip) {
          var detail = (data.skipped || []).map(function (s) {
            return (String(s.rel || '').split('/').pop() || s.rel) + '：' + s.reason;
          }).join('；');
          App.toast('跳过原因：' + detail, 'warn');
        }
        S.picked = {};
        load();
      }).catch(function (e) {
        App.toast('复制失败：' + ((e && e.message) || e), 'err');
        renderHead();
      });
    });
  }

  function revealSelected() {
    var sel = pickedList();
    if (!sel.length) return;
    var btn = $('outReveal');
    if (btn) btn.disabled = true;
    App.api('/api/outputs/reveal', {
      method: 'POST',
      timeout: 20000,
      body: { rel: sel.map(function (x) { return x.rel; }) }
    }).then(function (d) {
      var data = d || {};
      var n = (data.opened || []).length;
      if (!n) {
        var why = data.error || ((data.skipped || [])[0] || {}).reason || '未知原因';
        App.toast('打不开文件夹：' + String(why), 'err');
        return;
      }
      App.toast('已在文件管理器里打开 ' + n + ' 个文件夹', 'ok');
      if ((data.skipped || []).length) App.toast('跳过 ' + data.skipped.length + ' 个不在导出目录里的路径', 'warn');
    }).catch(function (e) {
      // 旧面板没有这个接口：404 就是「还没重启」
      var why = (e && e.status === 404) ? '面板需要重启一次才生效' : String((e && e.message) || e);
      App.toast('打不开文件夹：' + why, 'err');
    }).then(function () { renderHead(); });
  }

  /* ============================================================ DOM */

  function buildDom(host) {
    App.clear(host);
    var wrap = el('div', { class: 'out' });

    var head = el('section', { class: 'card out-head' });
    var hh = el('div', { class: 'card-head' });
    hh.appendChild(el('h2', { class: 'card-title', text: 'LoRA 输出' }));
    hh.appendChild(el('p', { class: 'card-desc', text: '一个 run 一个文件夹，点开看里面的导出（步数倒序）' }));
    hh.appendChild(el('span', { class: 'push' }));
    hh.appendChild(el('p', { class: 'out-stats', id: 'outStats' }));
    head.appendChild(hh);

    var bar = el('div', { class: 'out-bar' });
    var filters = el('div', { class: 'out-filters', 'aria-label': '筛选导出文件' });
    var fsel = el('select', { class: 'ctl ctl-select', id: 'outFormat', 'aria-label': '按格式过滤' });
    fsel.addEventListener('change', function (e) { S.format = e.target.value; renderTable(); });
    var rsel = el('select', { class: 'ctl ctl-select', id: 'outRun', 'aria-label': '按 run 过滤' });
    rsel.addEventListener('change', function (e) { S.run = e.target.value; renderTable(); });
    var search = el('input', {
      class: 'ctl', id: 'outSearch', type: 'search', placeholder: '搜索文件名 / run',
      'aria-label': '搜索导出文件', autocomplete: 'off'
    });
    search.addEventListener('input', function (e) { S.q = e.target.value; renderTable(); });
    var refresh = el('button', { class: 'btn btn-sm', type: 'button', text: '刷新' });
    refresh.addEventListener('click', function () { load(); });

    var formatField = el('label', { class: 'out-filter' });
    formatField.appendChild(el('span', { text: '格式' }));
    formatField.appendChild(fsel);
    filters.appendChild(formatField);
    var runField = el('label', { class: 'out-filter' });
    runField.appendChild(el('span', { text: '训练记录' }));
    runField.appendChild(rsel);
    filters.appendChild(runField);
    var searchField = el('label', { class: 'out-filter out-search' });
    searchField.appendChild(el('span', { text: '搜索' }));
    searchField.appendChild(search);
    filters.appendChild(searchField);
    filters.appendChild(refresh);

    var actions = el('div', { class: 'out-actions', 'aria-label': '对已选文件执行操作' });
    actions.appendChild(el('span', { class: 'out-action-title', text: '所选文件' }));
    var clearPick = el('button', { class: 'btn btn-sm btn-ghost', type: 'button', id: 'outClearPick', text: '取消选择' });
    clearPick.addEventListener('click', function () {
      S.picked = {};
      renderTable();
    });
    var copyBtn = el('button', { class: 'btn btn-primary', type: 'button', id: 'outCopy', text: '复制到统一目录' });
    copyBtn.addEventListener('click', copySelected);
    var revealBtn = el('button', { class: 'btn btn-sm', type: 'button', id: 'outReveal', text: '打开所在文件夹' });
    revealBtn.addEventListener('click', revealSelected);
    actions.appendChild(clearPick);
    actions.appendChild(revealBtn);
    actions.appendChild(copyBtn);
    bar.appendChild(filters);
    bar.appendChild(actions);
    head.appendChild(bar);
    head.appendChild(el('p', { class: 'out-unified', id: 'outUnified' }));
    wrap.appendChild(head);

    var tableCard = el('section', { class: 'card out-table-card' });
    var t = el('table', { class: 'out-table' });
    var thead = el('thead');
    var hr = el('tr');
    var thChk = el('th', { class: 'out-chk' });
    var all = el('input', { type: 'checkbox', id: 'outCheckAll', 'aria-label': '全选当前筛选结果' });
    all.addEventListener('change', function () {
      var rows = filtered();
      if (all.checked) rows.forEach(function (x) { S.picked[x.rel] = true; });
      else rows.forEach(function (x) { delete S.picked[x.rel]; });
      renderTable();
    });
    thChk.appendChild(all);
    hr.appendChild(thChk);
    ['文件', '步数', '格式', '体积', '时间', '路径'].forEach(function (name, i) {
      hr.appendChild(el('th', { class: i === 1 || i === 3 ? 'num' : '', text: name }));
    });
    thead.appendChild(hr);
    t.appendChild(thead);
    var tb = el('tbody', { id: 'outBody' });
    t.appendChild(tb);
    tableCard.appendChild(t);
    wrap.appendChild(tableCard);

    host.appendChild(wrap);
  }

  function load() {
    S.loading = true;
    renderHead();
    return App.api('/api/outputs', { timeout: 30000 }).then(function (d) {
      var data = d || {};
      S.items = Array.isArray(data.items) ? data.items : [];
      S.bytes = Number(data.bytes) || 0;
      S.unified = data.unified || { dir: '', count: 0, bytes: 0 };
      // 清掉已经不存在的选择
      var alive = {};
      S.items.forEach(function (x) { alive[x.rel] = 1; });
      Object.keys(S.picked).forEach(function (k) { if (!alive[k]) delete S.picked[k]; });
      S.loading = false;
      renderFilters();
      renderTable();
      return data;
    }).catch(function (e) {
      S.loading = false;
      var body = $('outBody');
      if (body) {
        App.clear(body);
        var tr = el('tr');
        tr.appendChild(el('td', {
          colspan: '8', class: 'out-empty is-err',
          text: '读不到导出清单：' + ((e && e.message) || e)
        }));
        body.appendChild(tr);
      }
      renderHead();
      return null;
    });
  }

  App.onRoute(function (r) {
    if (r.view !== 'outputs') return;
    var host = document.getElementById('view');
    if (!host) return;
    if (host.dataset.mounted !== 'outputs') {
      host.dataset.mounted = 'outputs';
      buildDom(host);
    }
    load();
  });
})();
