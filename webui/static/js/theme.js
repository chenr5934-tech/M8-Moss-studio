/* 丹炉 · 主题管理：六套预设 + 跟随系统 + 强调色色相 + 自定义背景。
 *
 * 这个文件被 <head> 同步加载，第一段（主题）必须在解析样式前落地 data-theme / --h，
 * 否则刷新会闪一下默认配色。所以这里不依赖任何 DOM，也不等 DOMContentLoaded。
 * 面板 UI 与背景图层在第二段里，等 DOM 就绪再插。
 *
 * localStorage 分工（沿用旧键名，都存裸字符串/JSON，不走 App.store）：
 *   danlu.theme  主题键（auto/paper/slate/solarized/ink/forest/amber）
 *   danlu.hue    强调色色相 0-360
 *   danlu.look   背景图与虚化/压暗/玻璃：{url,name,blur,dim,glass,sat,bri}
 */
(function () {
  'use strict';

  var THEME_KEY = 'danlu.theme';
  var HUE_KEY = 'danlu.hue';
  var root = document.documentElement;

  // 外观面板里的 DOM 引用。必须在首帧 apply() 之前就存在 —— apply 会调 paintTheme()，
  // 靠 var 提升拿到的是 undefined，会直接把整段初始化打断（首帧主题就落不下来了）。
  var el = {};

  var THEMES = [
    { key: 'auto', name: '跟随系统', scheme: '' },
    { key: 'paper', name: '纸墨', scheme: 'light' },
    { key: 'slate', name: '雾蓝', scheme: 'light' },
    { key: 'solarized', name: '暖阳', scheme: 'light' },
    { key: 'ink', name: '墨池', scheme: 'dark' },
    { key: 'forest', name: '深林', scheme: 'dark' },
    { key: 'amber', name: '炭珀', scheme: 'dark' }
  ];
  var BY = {};
  THEMES.forEach(function (t) { BY[t.key] = t; });

  // 12 个色块：青 / 蓝 / 靛 / 紫 / 品红 / 红 / 橙 / 黄 / 黄绿 / 绿 / 青绿 / 蓝绿
  var HUES = [188, 212, 235, 265, 292, 330, 8, 28, 44, 78, 108, 148];
  var HUE_DEF = 168;

  function readRaw(key) {
    try { return localStorage.getItem(key); } catch (e) { return null; }
  }
  function writeRaw(key, val) {
    try { localStorage.setItem(key, String(val)); } catch (e) { /* 隐私模式下写不进去，忽略 */ }
  }
  function systemDark() {
    return !!(window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
  }
  // 旧版本只存了 light/dark，映射到新主题
  function migrate(raw) {
    if (raw === 'light') return 'paper';
    if (raw === 'dark') return 'ink';
    return BY[raw] ? raw : 'auto';
  }
  function resolve(pref) {
    return pref === 'auto' ? (systemDark() ? 'ink' : 'paper') : pref;
  }

  var hue = HUE_DEF;
  function readHue() {
    var n = Number(readRaw(HUE_KEY));
    if (!isFinite(n)) return HUE_DEF;
    return Math.max(0, Math.min(360, Math.round(n)));
  }
  function applyHue(h, persist) {
    hue = Math.max(0, Math.min(360, Math.round(Number(h) || 0)));
    root.style.setProperty('--h', String(hue));
    root.setAttribute('data-hue', String(hue));
    if (persist) writeRaw(HUE_KEY, hue);
    paintHue();
    emit();
  }

  var listeners = [];
  function emit() {
    var detail = {
      theme: root.dataset.theme,
      pref: root.dataset.pref,
      scheme: root.dataset.scheme,
      hue: hue
    };
    for (var i = 0; i < listeners.length; i++) {
      try { listeners[i](detail); } catch (e) { /* 一个订阅者出错不影响其它 */ }
    }
    try { document.dispatchEvent(new CustomEvent('themechange', { detail: detail })); } catch (e) {}
  }

  function apply(pref, persist) {
    var want = migrate(pref);
    var meta = BY[resolve(want)] || BY.ink;
    root.dataset.pref = want;
    root.dataset.theme = meta.key;
    root.dataset.scheme = meta.scheme;
    root.style.colorScheme = meta.scheme;
    if (persist) writeRaw(THEME_KEY, want);
    paintTheme();
    emit();
  }

  // ---------------------------------------------------------------- 首帧
  apply(migrate(readRaw(THEME_KEY)), false);
  applyHue(readHue(), false);

  // 跟随系统时，系统切换跟着变
  if (window.matchMedia) {
    var mq = window.matchMedia('(prefers-color-scheme: dark)');
    var onSys = function () { if (root.dataset.pref === 'auto') apply('auto', false); };
    if (mq.addEventListener) mq.addEventListener('change', onSys);
    else if (mq.addListener) mq.addListener(onSys);
  }

  /* ============================================================ 外观面板 */
  var openState = false;

  function h(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = String(text);
    return n;
  }

  function svgSwatch(hueVal) {
    var b = h('button', 'hue-swatch');
    b.type = 'button';
    b.setAttribute('role', 'radio');
    b.setAttribute('aria-label', '色相 ' + hueVal);
    b.dataset.hue = String(hueVal);
    b.style.background = 'hsl(' + hueVal + ' 60% 54%)';
    return b;
  }

  function paintTheme() {
    if (!el.themes) return;
    var cur = root.dataset.pref;
    Array.prototype.forEach.call(el.themes.children, function (b) {
      var on = b.dataset.themeKey === cur;
      b.setAttribute('aria-checked', on ? 'true' : 'false');
      b.classList.toggle('is-on', on);
    });
  }

  function paintHue() {
    if (el.swatches) {
      Array.prototype.forEach.call(el.swatches.children, function (b) {
        var on = Number(b.dataset.hue) === hue;
        b.setAttribute('aria-checked', on ? 'true' : 'false');
        b.classList.toggle('is-on', on);
      });
    }
    if (el.hueRange) el.hueRange.value = String(hue);
    if (el.hueOut) el.hueOut.textContent = String(hue);
    if (el.hueBar) el.hueBar.style.setProperty('--h', String(hue));
  }

  function buildThemeSection() {
    var wrap = h('section', 'pop-sec');
    wrap.appendChild(h('h3', null, '主题'));
    var grid = h('div', 'theme-grid');
    grid.setAttribute('role', 'radiogroup');
    grid.setAttribute('aria-label', '主题');
    THEMES.forEach(function (t) {
      var b = h('button', 'theme-chip');
      b.type = 'button';
      b.setAttribute('role', 'radio');
      b.setAttribute('aria-checked', 'false');
      b.dataset.themeKey = t.key;
      b.appendChild(h('i', 'theme-dot theme-dot-' + t.key));
      b.appendChild(document.createTextNode(t.name));
      grid.appendChild(b);
    });
    wrap.appendChild(grid);
    el.themes = grid;
    return wrap;
  }

  function buildHueSection() {
    var wrap = h('section', 'pop-sec');
    wrap.appendChild(h('h3', null, '强调色'));
    var sw = h('div', 'hue-swatches');
    sw.setAttribute('role', 'radiogroup');
    sw.setAttribute('aria-label', '强调色');
    HUES.forEach(function (x) { sw.appendChild(svgSwatch(x)); });
    wrap.appendChild(sw);
    el.swatches = sw;

    var row = h('div', 'hue-row');
    var lab = h('label', 'hue-label');
    lab.appendChild(document.createTextNode('色相'));
    var out = h('b', 'hue-out', String(hue));
    lab.appendChild(out);
    el.hueOut = out;
    var bar = h('div', 'hue-bar');
    el.hueBar = bar;
    var range = document.createElement('input');
    range.type = 'range';
    range.min = '0';
    range.max = '360';
    range.step = '1';
    range.value = String(hue);
    range.setAttribute('aria-label', '强调色色相');
    el.hueRange = range;
    row.appendChild(lab);
    row.appendChild(bar);
    row.appendChild(range);
    wrap.appendChild(row);
    wrap.appendChild(h('p', 'pop-hint', '色块与滑块是同一个值；刷新后保留。'));
    return wrap;
  }

  /* ============================================================ 背景 */
  var LOOK_KEY = 'danlu.look';
  var LOOK_DEF = { url: '', name: '', blur: 14, dim: 46, glass: 1, sat: 100, bri: 100 };
  var look = {};
  var layer = null;
  var scrim = null;

  function lookLoad() {
    look = {};
    Object.keys(LOOK_DEF).forEach(function (k) { look[k] = LOOK_DEF[k]; });
    var raw = null;
    try { raw = JSON.parse(readRaw(LOOK_KEY) || '{}'); } catch (e) { raw = null; }
    if (raw && typeof raw === 'object') {
      if (typeof raw.url === 'string') look.url = raw.url;
      if (typeof raw.name === 'string') look.name = raw.name;
      ['blur', 'dim', 'glass', 'sat', 'bri'].forEach(function (k) {
        var v = Number(raw[k]);
        if (isFinite(v)) look[k] = v;
      });
    }
    look.glass = Math.max(0, Math.min(2, Math.round(look.glass)));
  }
  function lookSave() {
    try { localStorage.setItem(LOOK_KEY, JSON.stringify(look)); } catch (e) {}
  }
  function lookApply() {
    var on = !!look.url;
    root.classList.toggle('has-bg', on);
    for (var n = 0; n < 3; n++) root.classList.toggle('glass-' + n, on && look.glass === n);
    root.style.setProperty('--bg-blur', (look.url ? look.blur : 0) + 'px');
    root.style.setProperty('--bg-dim', (look.dim / 100).toFixed(3));
    root.style.setProperty('--bg-sat', (look.sat / 100).toFixed(3));
    root.style.setProperty('--bg-bri', (look.bri / 100).toFixed(3));
    if (layer) layer.style.backgroundImage = on ? 'url("' + look.url + '")' : 'none';
    lookSync();
  }

  function lookMount() {
    if (document.getElementById('bgLayer')) return;
    scrim = h('div');
    scrim.id = 'bgScrim';
    scrim.setAttribute('aria-hidden', 'true');
    layer = h('div');
    layer.id = 'bgLayer';
    layer.setAttribute('aria-hidden', 'true');
    // #bgLayer 要在 #bgScrim 下面：先插 scrim，再插 layer 到它前面
    document.body.insertBefore(scrim, document.body.firstChild);
    document.body.insertBefore(layer, scrim);
    lookApply();
  }

  function rangeRow(key, label, min, max, step, unit) {
    var row = h('div', 'look-row');
    var lab = h('label');
    lab.appendChild(document.createTextNode(label));
    var out = h('b', null, String(look[key]) + unit);
    lab.appendChild(out);
    var input = document.createElement('input');
    input.type = 'range';
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    input.value = String(look[key]);
    input.setAttribute('aria-label', label);
    input.addEventListener('input', function () {
      look[key] = Number(input.value);
      out.textContent = String(look[key]) + unit;
      lookApply();
    });
    input.addEventListener('change', lookSave);
    row.appendChild(lab);
    row.appendChild(input);
    el['look_' + key] = { input: input, out: out, unit: unit };
    return row;
  }

  function buildLookSection() {
    var wrap = h('section', 'pop-sec');
    wrap.appendChild(h('h3', null, '背景图'));
    wrap.appendChild(h('p', 'pop-hint', '图片存在本机服务上；虚化与压暗只影响这台浏览器。'));

    var thumb = h('div', 'look-thumb');
    var img = document.createElement('img');
    img.alt = '';
    var name = h('span', null, '还没选图');
    thumb.appendChild(img);
    thumb.appendChild(name);
    wrap.appendChild(thumb);
    el.Limg = img;
    el.Lname = name;

    wrap.appendChild(rangeRow('blur', '虚化', 0, 60, 1, ' px'));
    wrap.appendChild(rangeRow('dim', '压暗', 0, 92, 1, ' %'));
    wrap.appendChild(rangeRow('glass', '玻璃', 0, 2, 1, ' 级'));

    var file = document.createElement('input');
    file.type = 'file';
    file.accept = 'image/png,image/jpeg,image/webp,image/gif,image/avif';
    file.hidden = true;
    file.setAttribute('aria-label', '选择背景图片');
    el.Lfile = file;

    var act = h('div', 'look-act');
    var pick = h('button', 'btn', '选择图片');
    pick.type = 'button';
    pick.addEventListener('click', function () { file.click(); });
    var clear = h('button', 'btn btn-danger', '清除');
    clear.type = 'button';
    clear.addEventListener('click', function () { lookClear(); });
    act.appendChild(pick);
    act.appendChild(clear);
    wrap.appendChild(act);
    wrap.appendChild(file);

    var status = h('p', 'look-status', '');
    status.setAttribute('role', 'status');
    el.Lstatus = status;
    wrap.appendChild(status);

    file.addEventListener('change', function () {
      var f = file.files && file.files[0];
      file.value = '';
      if (!f) return;
      if (f.size > 12 * 1024 * 1024) {
        lookSay('图片 ' + (f.size / 1048576).toFixed(1) + ' MB，超过 12 MB', 'err');
        return;
      }
      lookSay('正在上传…', '');
      var reader = new FileReader();
      reader.onload = function () {
        var dataUrl = String(reader.result || '');
        measureLuma(dataUrl, function (luma) {
          fetch('/api/look/bg', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name: f.name, data: dataUrl })
          }).then(function (r) {
            return r.json().then(function (j) { return { ok: r.ok, j: j }; });
          }).then(function (res) {
            var j = res.j || {};
            if (!res.ok || !j.ok || !j.url) {
              lookSay(j.error || '上传失败', 'err');
              return;
            }
            look.url = j.url;
            look.name = j.name || f.name;
            // 亮底图必须压得更暗，否则正文糊在背景里
            if (luma > 0.6 && look.dim < 55) look.dim = 55;
            lookApply();
            lookSave();
            lookSay('已设为背景', 'ok');
          }).catch(function () { lookSay('上传失败：连不上后端', 'err'); });
        });
      };
      reader.onerror = function () { lookSay('这个文件读不出来', 'err'); };
      reader.readAsDataURL(f);
    });

    return wrap;
  }

  // 取图片平均亮度（0-1）：只采样 16×16，足够判断亮底图
  function measureLuma(dataUrl, cb) {
    var img = new Image();
    img.onload = function () {
      try {
        var c = document.createElement('canvas');
        c.width = 16;
        c.height = 16;
        var ctx = c.getContext('2d');
        ctx.drawImage(img, 0, 0, 16, 16);
        var px = ctx.getImageData(0, 0, 16, 16).data;
        var sum = 0;
        for (var i = 0; i < px.length; i += 4) {
          sum += (0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]) / 255;
        }
        cb(sum / (px.length / 4));
      } catch (e) {
        cb(0);
      }
    };
    img.onerror = function () { cb(0); };
    img.src = dataUrl;
  }

  function lookSay(text, level) {
    if (!el.Lstatus) return;
    el.Lstatus.textContent = text || '';
    if (level) el.Lstatus.dataset.level = level;
    else delete el.Lstatus.dataset.level;
  }

  function lookSync() {
    if (!el.Limg) return;
    var on = !!look.url;
    ['blur', 'dim', 'glass'].forEach(function (k) {
      var c = el['look_' + k];
      if (!c) return;
      c.input.value = String(look[k]);
      c.out.textContent = String(look[k]) + c.unit;
    });
    if (on) el.Limg.src = look.url;
    else el.Limg.removeAttribute('src');
    el.Lname.textContent = on ? (look.name || '背景图') : '还没选图';
  }

  function lookClear() {
    fetch('/api/look/bg', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ clear: true })
    }).catch(function () {}).then(function () {
      look.url = '';
      look.name = '';
      lookApply();
      lookSave();
      lookSay('已清除', '');
    });
  }

  /* ============================================================ 面板装配 */
  function buildPopover() {
    var wrap = document.getElementById('appearanceWrap');
    var btn = document.getElementById('appearanceBtn');
    if (!wrap || !btn) return;
    if (document.getElementById('appearancePop')) return;

    var pop = h('div', 'pop');
    pop.id = 'appearancePop';
    pop.setAttribute('role', 'dialog');
    pop.setAttribute('aria-label', '外观设置');
    pop.hidden = true;
    pop.appendChild(buildThemeSection());
    pop.appendChild(buildHueSection());
    pop.appendChild(buildLookSection());
    document.body.appendChild(pop);

    el.pop = pop;
    el.btn = btn;

    btn.addEventListener('click', function () { setOpen(!openState); });

    el.themes.addEventListener('click', function (ev) {
      var b = ev.target.closest('.theme-chip');
      if (!b) return;
      apply(b.dataset.themeKey, true);
    });
    el.swatches.addEventListener('click', function (ev) {
      var b = ev.target.closest('.hue-swatch');
      if (!b) return;
      applyHue(Number(b.dataset.hue), true);
    });
    el.hueRange.addEventListener('input', function () { applyHue(el.hueRange.value, false); });
    el.hueRange.addEventListener('change', function () { applyHue(el.hueRange.value, true); });

    document.addEventListener('keydown', function (ev) {
      if (ev.key === 'Escape' && openState) { setOpen(false); btn.focus(); }
    });
    document.addEventListener('click', function (ev) {
      if (!openState) return;
      if (pop.contains(ev.target) || btn.contains(ev.target)) return;
      setOpen(false);
    });
    window.addEventListener('resize', function () { if (openState) position(); });

    paintTheme();
    paintHue();
    lookSync();
  }

  function position() {
    var btn = el.btn;
    var pop = el.pop;
    if (!btn || !pop) return;
    var r = btn.getBoundingClientRect();
    pop.style.top = Math.round(r.bottom + 8) + 'px';
    pop.style.right = Math.max(12, Math.round(window.innerWidth - r.right)) + 'px';
    var maxH = Math.max(220, window.innerHeight - r.bottom - 24);
    pop.style.maxHeight = Math.round(maxH) + 'px';
  }

  function setOpen(on) {
    openState = !!on;
    if (!el.pop || !el.btn) return;
    el.pop.hidden = !openState;
    el.btn.setAttribute('aria-expanded', openState ? 'true' : 'false');
    el.btn.classList.toggle('is-on', openState);
    if (openState) {
      position();
      paintHue();
      paintTheme();
      lookSync();
      var first = el.pop.querySelector('button');
      if (first) first.focus();
    }
  }

  function boot() {
    lookLoad();
    lookMount();
    buildPopover();
    // 另一台机器存过图：本机没记 url 时问服务端要一份（点过「清除」就不再捡回来）
    if (!look.url) {
      fetch('/api/look/bg').then(function (r) { return r.json(); }).then(function (j) {
        if (!j || !j.url) return;
        try { if (localStorage.getItem(LOOK_KEY + '.cleared') === '1') return; } catch (e) {}
        look.url = j.url;
        look.name = j.name || '';
        lookApply();
        lookSave();
      }).catch(function () {});
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();

  /* ============================================================ 对外接口 */
  window.DanluTheme = {
    list: function () { return THEMES.slice(); },
    hues: function () { return HUES.slice(); },
    current: function () { return root.dataset.theme; },
    pref: function () { return root.dataset.pref; },
    isDark: function () { return root.dataset.scheme === 'dark'; },
    hue: function () { return hue; },
    setHue: function (v) { applyHue(v, true); },
    apply: apply,
    onChange: function (fn) { if (typeof fn === 'function') listeners.push(fn); },
    open: function () { setOpen(true); }
  };

  window.DanluLook = {
    state: function () {
      var out = {};
      Object.keys(look).forEach(function (k) { out[k] = look[k]; });
      return out;
    },
    set: function (patch) {
      if (patch && typeof patch === 'object') {
        Object.keys(patch).forEach(function (k) { look[k] = patch[k]; });
      }
      lookApply();
      lookSave();
    },
    open: function () { setOpen(true); }
  };
})();
