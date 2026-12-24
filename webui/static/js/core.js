/* 丹炉 · 前端内核（window.App）
 *
 * 四件基础设施：api / store / dom / router，外加 toast + confirm + 数字格式化。
 * 刻意不引任何库：面板要能在断网的机器上开着跑。
 *
 * 全局契约（其它模块只准用这些，别再造第二套）：
 *   App.api(path, {method, body, timeout}) -> Promise<JSON>，非 2xx 抛 Error（带 .status/.data）
 *   App.state  {schema, changes, view, env, preview, busy}
 *   App.store  {get, set, del}         localStorage，值自动 JSON 化，读旧裸字符串也能容错
 *   App.el / frag / clear / $ / $$     DOM 构造与查询
 *   App.toast(text, kind)              kind: 'ok' | 'warn' | 'err' | ''
 *   App.confirm({title, body, ok, danger}) -> Promise<bool>   （body 可传 Node，用来内嵌输入框）
 *   App.route() / App.onRoute(fn)      hash 路由；fn({view, path, query})
 *   App.fmt.{num, lr, dur, bytes, time, pct}
 *   App.cssVar(name)
 *   App.form                         由 form.js 填充
 */
(function () {
  'use strict';

  var App = (window.App = window.App || {});

  var VIEWS = { params: '参数', monitor: '监控', history: '历史', outputs: '输出', updates: '更新' };
  var VIEW_KEYS = ['params', 'monitor', 'history', 'outputs', 'updates'];

  /* ============================================================ state */

  App.state = {
    schema: null,
    changes: {},        // 只存用户显式改过的 key
    view: 'params',
    env: {},            // {online, info, error}
    preview: null,
    busy: false
  };

  /* ============================================================ api */

  function api(path, opts) {
    opts = opts || {};
    var method = String(opts.method || 'GET').toUpperCase();
    var timeout = opts.timeout == null ? 20000 : Number(opts.timeout);
    var init = { method: method, headers: {}, cache: 'no-store' };
    if (opts.body !== undefined) {
      init.headers['Content-Type'] = 'application/json';
      init.body = JSON.stringify(opts.body);
    }
    var ctrl = typeof AbortController === 'function' ? new AbortController() : null;
    var timer = 0;
    var timedOut = false;
    var extSig = opts.signal || null;
    var onExtAbort = null;
    if (ctrl) {
      init.signal = ctrl.signal;
      if (extSig) {
        if (extSig.aborted) {
          try { ctrl.abort(); } catch (e) {}
        } else if (typeof extSig.addEventListener === 'function') {
          onExtAbort = function () { try { ctrl.abort(); } catch (e) {} };
          extSig.addEventListener('abort', onExtAbort, { once: true });
        }
      }
      timer = window.setTimeout(function () {
        timedOut = true;
        try { ctrl.abort(); } catch (e) {}
      }, timeout);
    }
    function cleanup() {
      if (timer) window.clearTimeout(timer);
      timer = 0;
      if (extSig && onExtAbort && typeof extSig.removeEventListener === 'function') {
        extSig.removeEventListener('abort', onExtAbort);
      }
    }
    return fetch(path, init).then(function (res) {
      cleanup();
      return res.text().then(function (text) {
        var data = null;
        var bad = false;
        if (text) {
          try { data = JSON.parse(text); } catch (e) { bad = true; }
        }
        if (!res.ok) {
          var msg = (data && (data.output || data.error || data.message)) || ('HTTP ' + res.status);
          var err = new Error(String(msg));
          err.status = res.status;
          err.data = data;
          throw err;
        }
        if (bad) {
          var err2 = new Error('后端返回的不是 JSON');
          err2.status = res.status;
          err2.data = null;
          throw err2;
        }
        return data;
      });
    }, function (e) {
      cleanup();
      var aborted = !!(e && e.name === 'AbortError');
      var cancelled = aborted && !timedOut && !!(extSig && extSig.aborted);
      var err = new Error(cancelled
        ? '请求已取消'
        : (aborted
          ? '请求超时（' + Math.round(timeout / 1000) + ' 秒没应答）'
          : '连不上面板后端'));
      err.status = 0;
      err.offline = !aborted;
      err.cancelled = cancelled;
      err.cause = e;
      throw err;
    });
  }

  /* ============================================================ store */

  // 读的时候容错：theme.js 写的是裸字符串（"ink"），这里写的是 JSON；
  // 两种都认，免得一个模块改了写法就把另一个模块的设置读丢。
  var store = {
    get: function (key, dflt) {
      var raw = null;
      try { raw = localStorage.getItem(key); } catch (e) { return dflt; }
      if (raw == null) return dflt;
      try { return JSON.parse(raw); } catch (e) { return raw; }
    },
    set: function (key, val) {
      try { localStorage.setItem(key, JSON.stringify(val)); return true; } catch (e) { return false; }
    },
    del: function (key) {
      try { localStorage.removeItem(key); } catch (e) {}
    }
  };

  /* ============================================================ dom */

  function append(node, children) {
    if (children == null || children === false) return node;
    if (Array.isArray(children)) {
      for (var i = 0; i < children.length; i++) append(node, children[i]);
      return node;
    }
    // 鸭子判定而不是 instanceof Node：跨 realm（iframe / 垫片环境）时 instanceof 会假失败
    if (typeof children === 'object' && children.nodeType) {
      node.appendChild(children);
      return node;
    }
    node.appendChild(document.createTextNode(String(children)));
    return node;
  }

  function el(tag, attrs, children) {
    var node = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        var v = attrs[k];
        if (v == null || v === false) return;
        if (k === 'class' || k === 'className') node.className = String(v);
        else if (k === 'text') node.textContent = String(v);
        else if (k === 'dataset') {
          Object.keys(v).forEach(function (d) { node.dataset[d] = String(v[d]); });
        } else if (k === 'style' && v && typeof v === 'object') {
          Object.keys(v).forEach(function (s) { node.style.setProperty(s, String(v[s])); });
        } else if (k === 'value') {
          node.value = v;
        } else if (v === true) {
          node.setAttribute(k, '');
        } else {
          node.setAttribute(k, String(v));
        }
      });
    }
    return append(node, children);
  }

  function frag() { return document.createDocumentFragment(); }
  function clear(node) { if (node) node.replaceChildren(); return node; }
  function $(sel, root) { return (root || document).querySelector(sel); }
  function $$(sel, root) {
    return Array.prototype.slice.call((root || document).querySelectorAll(sel));
  }
  function svg(markup, cls) {
    var wrap = document.createElement('span');
    wrap.className = 'icon' + (cls ? ' ' + cls : '');
    wrap.setAttribute('aria-hidden', 'true');
    wrap.innerHTML = markup;
    return wrap;
  }

  /* ============================================================ toast */

  var TOAST_MAX = 4;
  function toast(text, kind) {
    var root = document.getElementById('toastRoot');
    if (!root) return;
    var node = el('div', { class: 'toast' + (kind ? ' toast-' + kind : ''), role: 'status' }, [
      el('span', { class: 'toast-text', text: String(text == null ? '' : text) })
    ]);
    root.appendChild(node);
    while (root.children.length > TOAST_MAX) root.removeChild(root.firstChild);
    var life = kind === 'err' ? 5200 : 3200;
    window.setTimeout(function () {
      node.classList.add('is-out');
      window.setTimeout(function () { if (node.parentNode) node.remove(); }, 140);
    }, life);
  }

  /* ============================================================ confirm */

  function confirmBox(opts) {
    opts = opts || {};
    return new Promise(function (resolve) {
      var root = document.getElementById('modalRoot') || document.body;
      // 同一时刻只留一层：前一个当成取消
      var old = root.querySelector('dialog.dlg');
      if (old) {
        try { old.close(); } catch (e) {}
        old.remove();
      }
      var dlg = el('dialog', { class: 'dlg' + (opts.danger ? ' is-danger' : '') });
      var settled = false;
      var done = function (val) {
        if (settled) return;
        settled = true;
        try { dlg.close(); } catch (e) {}
        dlg.remove();
        resolve(!!val);
      };

      var head = el('h2', { class: 'dlg-title', text: String(opts.title || '确认') });
      dlg.appendChild(head);

      var body = el('div', { class: 'dlg-body' });
      if (opts.body && typeof opts.body === 'object' && opts.body.nodeType) body.appendChild(opts.body);
      else if (opts.body != null) body.appendChild(el('p', { text: String(opts.body) }));
      if (body.childNodes.length) dlg.appendChild(body);

      var act = el('div', { class: 'dlg-act' });
      var cancel = el('button', { class: 'btn', type: 'button', text: String(opts.cancel || '取消') });
      var ok = el('button', {
        class: 'btn ' + (opts.danger ? 'btn-danger-solid' : 'btn-primary'),
        type: 'button',
        text: String(opts.ok || '确定')
      });
      cancel.addEventListener('click', function () { done(false); });
      ok.addEventListener('click', function () { done(true); });
      act.appendChild(cancel);
      act.appendChild(ok);
      dlg.appendChild(act);

      dlg.addEventListener('cancel', function (ev) { ev.preventDefault(); done(false); });
      dlg.addEventListener('keydown', function (ev) {
        if (ev.key === 'Escape') { ev.preventDefault(); done(false); }
      });

      root.appendChild(dlg);
      try { dlg.showModal(); } catch (e) { dlg.setAttribute('open', ''); }
      ok.focus();
    });
  }

  /* ============================================================ stop */

  // 停训练。参数页和监控页都走这一个函数，确认框、请求、提示三处完全一致，
  // 不存在「这边停了那边还在跑」的第二种实现。
  function stopRun(rel, label) {
    rel = rel ? String(rel) : '';
    if (!rel) {
      toast('现在没有正在跑的训练', 'warn');
      return Promise.resolve(false);
    }
    var body = (label ? '正在跑：' + label + '。' : '')
      + '停止会立刻结束这次训练的进程（这一步的进度不保存），队列里的下一条会自动接上。';
    return confirmBox({
      title: '停止这次训练？',
      body: body,
      ok: '停止训练',
      danger: true
    }).then(function (ok) {
      if (!ok) return false;
      return api('/api/stop', { method: 'POST', body: { rel: rel }, timeout: 30000 })
        .then(function (d) {
          var out = (d && d.output) || '已停止训练';
          toast(out, d && d.ok === false ? 'err' : 'ok');
          return d;
        }, function (e) {
          toast('停止失败：' + e.message, 'err');
          return false;
        });
    });
  }

  /* ============================================================ fmt */

  function numFmt(v, digits) {
    if (v === null || v === undefined || v === '') return '—';
    var n = Number(v);
    if (!isFinite(n)) return '—';
    var d = digits;
    if (d == null) {
      var a = Math.abs(n);
      if (Number.isInteger(n) || a >= 1000) d = 0;
      else if (a >= 10) d = 1;
      else if (a >= 1) d = 2;
      else d = 4;
    }
    return n.toLocaleString('zh-CN', { minimumFractionDigits: 0, maximumFractionDigits: d });
  }

  var fmt = {
    num: numFmt,
    lr: function (v) {
      var n = Number(v);
      if (v === null || v === undefined || v === '' || !isFinite(n)) return '—';
      if (n === 0) return '0';
      var a = Math.abs(n);
      if (a >= 0.001 && a < 1000) return String(Number(n.toPrecision(4)));
      return n.toExponential(1);
    },
    dur: function (v) {
      var s = Number(v);
      if (!isFinite(s) || s < 0) return '—';
      if (s < 60) return Math.round(s) + ' 秒';
      var m = s / 60;
      if (m < 60) return Math.floor(m) + ' 分 ' + Math.round(s % 60) + ' 秒';
      var hh = Math.floor(m / 60);
      return hh + ' 小时 ' + Math.round(m % 60) + ' 分';
    },
    bytes: function (v) {
      var n = Number(v);
      if (v === null || v === undefined || v === '' || !isFinite(n)) return '—';
      var unit = ['B', 'KB', 'MB', 'GB', 'TB'];
      var i = 0;
      var x = Math.abs(n);
      while (x >= 1024 && i < unit.length - 1) { x /= 1024; i++; }
      return (i === 0 ? String(Math.round(x)) : x.toFixed(x >= 10 ? 0 : 1)) + ' ' + unit[i];
    },
    time: function (v) {
      if (v === null || v === undefined || v === '') return '—';
      var d;
      if (typeof v === 'string' && !/^\d+(\.\d+)?$/.test(v)) d = new Date(v);
      else {
        var n = Number(v);
        if (!isFinite(n)) return '—';
        d = new Date(n < 1e11 ? n * 1000 : n);
      }
      if (!d || isNaN(d.getTime())) return '—';
      var p2 = function (x) { return x < 10 ? '0' + x : String(x); };
      return p2(d.getMonth() + 1) + '-' + p2(d.getDate()) + ' ' + p2(d.getHours()) + ':' + p2(d.getMinutes());
    },
    pct: function (v, digits) {
      var n = Number(v);
      if (!isFinite(n)) return '—';
      var d = digits == null ? 0 : digits;
      var x = Math.abs(n) <= 1 ? n * 100 : n;
      return x.toFixed(d) + '%';
    }
  };

  function cssVar(name) {
    var v = getComputedStyle(document.documentElement).getPropertyValue(name);
    return (v || '').trim();
  }

  /* ============================================================ router */

  var listeners = [];
  var routed = false;

  function entryView() {
    var p = (location.pathname || '/').toLowerCase().replace(/\/+$/, '');
    if (p === '' || p === '/') return 'params';
    var map = {
      '/params': 'params', '/params.html': 'params', '/index.html': 'params',
      '/monitor': 'monitor', '/monitor.html': 'monitor',
      '/history': 'history', '/history.html': 'history',
      '/outputs': 'outputs', '/outputs.html': 'outputs',
      '/updates': 'updates', '/updates.html': 'updates'
    };
    return map[p] || 'params';
  }

  // 服务端把各视图路由都交给同一份 index.html：
  // 这里把 pathname 折成 hash，并把旧 query 原样透传（/monitor?run=x -> #/monitor?run=x）
  function normalizeEntry() {
    var hash = location.hash || '';
    if (hash.length > 1) return;              // 已经有 hash，尊重它
    var view = entryView();
    var search = location.search || '';
    var next = '#/' + view + search;
    try {
      history.replaceState(null, '', location.pathname + search + next);
    } catch (e) {
      location.hash = next;
    }
  }

  function currentRoute() {
    var hash = String(location.hash || '').replace(/^#/, '');
    var path = '/params';
    var qs = '';
    if (hash) {
      var i = hash.indexOf('?');
      path = i < 0 ? hash : hash.slice(0, i);
      qs = i < 0 ? '' : hash.slice(i + 1);
    }
    var view = String(path || '/params').replace(/^\/+|\/+$/g, '') || 'params';
    if (VIEW_KEYS.indexOf(view) < 0) view = 'params';
    var query;
    try { query = new URLSearchParams(qs); } catch (e) { query = new URLSearchParams(''); }
    return { view: view, path: '/' + view, query: query, search: qs };
  }

  function syncShell(r) {
    document.documentElement.dataset.view = r.view;
    var title = document.getElementById('viewTitle');
    if (title) title.textContent = VIEWS[r.view] || '参数';
    document.title = (VIEWS[r.view] || '参数') + ' · 丹炉';
    $$('.rail-link').forEach(function (a) {
      if (a.dataset.view === r.view) a.setAttribute('aria-current', 'page');
      else a.removeAttribute('aria-current');
    });
    var railBtn = document.getElementById('railBtn');
    if (railBtn) railBtn.hidden = r.view !== 'params';
    if (r.view !== 'params') setDrawer(false);
  }

  function route() {
    var r = currentRoute();
    App.state.view = r.view;
    syncShell(r);
    routed = true;
    for (var i = 0; i < listeners.length; i++) {
      try { listeners[i](r); } catch (e) { console.error('[route]', e); }
    }
    var main = document.getElementById('view');
    if (main) {
      try { main.focus({ preventScroll: true }); } catch (e) { main.focus(); }
    }
  }

  function onRoute(fn) {
    if (typeof fn !== 'function') return;
    listeners.push(fn);
    // 注册得晚了（脚本在首次 route 之后才加载）也补一次
    if (routed) {
      try { fn(currentRoute()); } catch (e) { console.error('[route:late]', e); }
    }
  }

  function go(view) {
    if (VIEW_KEYS.indexOf(view) < 0) return;
    var next = '#/' + view;
    if (location.hash === next) { route(); return; }
    location.hash = next;
  }

  /* ============================================================ 顶栏 */

  function setDirty(n, note) {
    var chip = document.getElementById('dirtyChip');
    var c = document.getElementById('dirtyCount');
    var count = Number(n) || 0;
    if (c) c.textContent = String(count);
    if (chip) {
      chip.hidden = count <= 0;
      chip.title = note || ('已改动 ' + count + ' 项；未改动的字段不会写进 config.py');
    }
    App.state.dirty = count;
  }

  var STATUS_CLASS = { idle: 'is-idle', run: 'is-run', offline: 'is-offline', ok: 'is-idle' };
  function setStatus(kind, text) {
    var box = document.getElementById('statusLight');
    var t = document.getElementById('statusText');
    if (t) t.textContent = String(text || '');
    if (box) {
      box.className = 'status ' + (STATUS_CLASS[kind] || 'is-idle');
      box.title = String(text || '');
    }
  }

  function pollStatus() {
    api('/api/ping', { timeout: 6000 }).then(function (info) {
      App.state.env.online = true;
      App.state.env.info = info || {};
      App.state.env.error = '';
      return api('/api/run', { timeout: 8000 }).then(function (run) {
        if (App.state.statusLock) return;
        var act = (run && run.activity) || null;
        if (act && act.active) {
          var cfg = (run && run.config) || {};
          var rows = (run && run.metrics) || [];
          var step = 0;
          if (rows.length) {
            var last = rows[rows.length - 1] || {};
            step = Number(last.step || last.STEP || 0) || 0;
          }
          var total = Number(cfg.STEPS || 0) || 0;
          setStatus('run', '训练中 · ' + numFmt(step) + (total ? ' / ' + numFmt(total) : ''));
        } else {
          setStatus('idle', '空闲');
        }
      }).catch(function () {
        if (!App.state.statusLock) setStatus('idle', '空闲');
      });
    }).catch(function (e) {
      App.state.env.online = false;
      App.state.env.error = e && e.message ? e.message : '未知错误';
      if (!App.state.statusLock) setStatus('offline', '后端未就绪');
    });
  }

  /* ============================================================ 抽屉 */

  function setDrawer(open) {
    var on = !!open;
    document.body.classList.toggle('drawer-open', on);
    var btn = document.getElementById('railBtn');
    if (btn) btn.setAttribute('aria-expanded', on ? 'true' : 'false');
    var scrim = document.getElementById('drawerScrim');
    if (scrim) scrim.hidden = !on;
  }

  /* ============================================================ 键盘 */

  var gPending = 0;
  function onKey(ev) {
    var tag = (ev.target && ev.target.tagName) || '';
    var typing = /^(INPUT|TEXTAREA|SELECT)$/.test(tag) || (ev.target && ev.target.isContentEditable);
    if (ev.defaultPrevented) return;
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;

    if (ev.key === 'g' && !typing) {
      gPending = Date.now();
      return;
    }
    if (gPending && Date.now() - gPending < 900 && !typing) {
      var map = { p: 'params', m: 'monitor', h: 'history', o: 'outputs', u: 'updates' };
      var target = map[String(ev.key).toLowerCase()];
      if (target) {
        ev.preventDefault();
        gPending = 0;
        go(target);
        return;
      }
    }
    gPending = 0;

    if (ev.key === '/' && !typing) {
      var search = document.getElementById('paramSearch');
      if (search) {
        ev.preventDefault();
        search.focus();
        search.select();
        return;
      }
    }
    if (ev.key === 'Escape') {
      if (document.body.classList.contains('drawer-open')) {
        setDrawer(false);
        var b = document.getElementById('railBtn');
        if (b) b.focus();
      }
    }
  }

  /* ============================================================ boot */

  function boot() {
    normalizeEntry();
    window.addEventListener('hashchange', route);
    document.addEventListener('keydown', onKey);

    var railBtn = document.getElementById('railBtn');
    if (railBtn) {
      railBtn.addEventListener('click', function () {
        setDrawer(!document.body.classList.contains('drawer-open'));
      });
    }
    var scrim = document.getElementById('drawerScrim');
    if (scrim) scrim.addEventListener('click', function () { setDrawer(false); });

    route();
    pollStatus();
    window.setInterval(function () {
      if (document.hidden) return;
      pollStatus();
    }, 15000);
  }

  /* ============================================================ 导出 */

  App.api = api;
  App.store = store;
  App.el = el;
  App.frag = frag;
  App.clear = clear;
  App.$ = $;
  App.$$ = $$;
  App.svg = svg;
  App.append = append;
  App.toast = toast;
  App.confirm = confirmBox;
  App.stopRun = stopRun;
  App.fmt = fmt;
  App.cssVar = cssVar;
  App.route = route;
  App.onRoute = onRoute;
  App.go = go;
  App.currentRoute = currentRoute;
  App.setDirty = setDirty;
  App.setStatus = setStatus;
  App.setDrawer = setDrawer;
  App.views = VIEWS;
  App.form = App.form || {};

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
