/* 丹炉 · 表单渲染器：schema -> DOM
 *
 * 一份真相在后端：这里不写任何默认值、选项、范围。所有展示都从 field 读：
 *   field = {key, knob, group, label, type, advanced, required, writer, default,
 *            layer_defaults, source, help, show_if, min, max, step, choices, dict_key, ...}
 *
 * 值存 App.state.changes，只放用户显式改过的 key：
 *   value(key) = key in changes ? changes[key] : 该字段的默认（数组型默认按类型取值）
 *
 * 用法（params.js 分 10 组渲染，第一次传 reset:true 清掉上一次的登记表）：
 *   App.form.render(box, schema, {group:'model', exclude:['weights'], reset:true, onChange, onRefresh})
 *
 * 类型映射：str/text/path/size/pair/betas/csv_int/tags/int/float/bool/enum/multienum/kv
 * 没有对应控件类型时退化为文本输入，并在 hint 里标「未识别的控件类型」——不静默吞掉。
 */
(function () {
  'use strict';

  var App = window.App;
  if (!App) return;

  var SCHEMA = null;
  var FIELDS = [];
  var BY = {};
  var CTL = [];        // 已渲染控件，按渲染顺序（跨多次 render 累积）
  var CUR = {};        // key -> control
  var HOOK = { onChange: null, onRefresh: null };

  /* ============================================================ schema 取值 */

  function setSchema(schema) {
    SCHEMA = schema || null;
    FIELDS = (schema && schema.fields) || [];
    BY = {};
    FIELDS.forEach(function (f) { BY[f.key] = f; });
  }

  // 同一个 knob + writer 的字段共享一个数组默认值（例：SAMPLE_SIZE -> sampleW/sampleH）
  function slotIndex(f) {
    if (!f.knob) return 0;
    var n = 0;
    for (var i = 0; i < FIELDS.length; i++) {
      var g = FIELDS[i];
      if (g.knob === f.knob && g.writer === f.writer && Array.isArray(g.default)) {
        if (g.key === f.key) return n;
        n++;
      }
    }
    return 0;
  }

  /**
   * 把一个字段的默认值折成「面板能显示的一个值」。
   * 后端 schema 里 DATASETS / VALIDATION 的默认是一组数据集描述，SAMPLE_SIZE 是 [w,h]，
   * 面板只暴露其中一格，其余保持原样（数组/对象）。
   */
  function defaultValue(f) {
    if (!f) return undefined;
    var d = f.default;
    if (!Array.isArray(d)) return d;
    if (!d.length) return d;
    var first = d[0];
    if (first && typeof first === 'object' && !Array.isArray(first)) {
      if (f.type === 'path') return typeof first.path === 'string' ? first.path : '';
      if (f.type === 'enum') {
        if (typeof first.source === 'string') return first.source;
        var ks = Object.keys(first);
        return ks.length ? first[ks[0]] : '';
      }
      return '';
    }
    if (typeof first === 'number' || typeof first === 'string') {
      if (f.type === 'int' || f.type === 'float') {
        var i = slotIndex(f);
        var v = d[i];
        return v === undefined ? d[0] : v;
      }
      return d.slice();
    }
    return d.slice();
  }

  function hasOwn(obj, key) {
    return Object.prototype.hasOwnProperty.call(obj, key);
  }

  function value(key) {
    var changes = App.state.changes || {};
    if (hasOwn(changes, key)) return changes[key];
    return defaultValue(BY[key]);
  }

  /* ============================================================ 条件显示 */

  function eqLoose(a, b) {
    if (a === b) return true;
    if (a === null || a === undefined || b === null || b === undefined) {
      return (a === null || a === undefined || a === '') && (b === null || b === undefined || b === '');
    }
    if (typeof a === 'number' || typeof b === 'number') return Number(a) === Number(b);
    if (typeof a === 'boolean' || typeof b === 'boolean') return String(a) === String(b);
    return String(a) === String(b);
  }

  function isEmpty(x) {
    if (x === null || x === undefined || x === '') return true;
    if (Array.isArray(x)) return x.length === 0;
    if (typeof x === 'object') return Object.keys(x).length === 0;
    return false;
  }

  function evalCond(c) {
    if (!c) return true;
    if (Array.isArray(c.all)) return c.all.every(evalCond);
    if (Array.isArray(c.any)) return c.any.some(evalCond);
    if (!c.key) return true;
    var v = value(c.key);
    var op = c.op || 'eq';
    switch (op) {
      case 'eq': return eqLoose(v, c.value);
      case 'ne': return !eqLoose(v, c.value);
      case 'in': return Array.isArray(c.value) && c.value.some(function (x) { return eqLoose(v, x); });
      case 'gt': return Number(v) > Number(c.value);
      case 'truthy': return !isEmpty(v) && v !== false;
      case 'empty': return isEmpty(v);
      default: return true;
    }
  }

  // 求值失败一律当隐藏：宁可少显示一格，也不要显示一个后端认为不存在的字段
  function visible(f) {
    if (!f || !f.show_if) return true;
    try { return !!evalCond(f.show_if); } catch (e) { return false; }
  }

  /* ============================================================ 格式化 */

  function fmtValue(f, v) {
    if (v === null || v === undefined) return '（不写）';
    if (typeof v === 'boolean') return v ? '开' : '关';
    if (Array.isArray(v)) {
      if (!v.length) return '（空）';
      if (v[0] && typeof v[0] === 'object') {
        return v.map(function (x) {
          if (!x) return '—';
          return x.path || x.source || JSON.stringify(x);
        }).join('、');
      }
      return v.map(function (x) { return String(x); }).join('、');
    }
    if (typeof v === 'object') {
      var ks = Object.keys(v);
      if (!ks.length) return '（空）';
      return ks.map(function (k) { return k + '=' + v[k]; }).join('、');
    }
    if (v === '') return '（空）';
    return String(v);
  }

  function srcShort(src) {
    if (!src) return '默认层';
    if (src === 'script') return '训练器脚本';
    if (src === 'panel') return '面板';
    var s = String(src).split(/[\\/]/).pop() || String(src);
    return s.replace(/\.py$/, '');
  }

  function defaultHint(f) {
    return '默认 ' + fmtValue(f, defaultValue(f)) + '（来自 ' + srcShort(f.source) + '）';
  }

  /* ============================================================ 提交改动 */

  function commit(key, val) {
    var f = BY[key];
    if (!f) return;
    App.state.changes[key] = val;
    // 开关是 <button>，值只存在 changes 里；不回写的话视觉要等后端预览回来才动，
    // 手快连点就会觉得「点了没反应」。这里立刻同步一次。
    if (f.type === 'bool') {
      var ctl = CUR[key];
      if (ctl && ctl.write) {
        try { ctl.write(val); } catch (e) { console.error('[form.commit.write]', e); }
      }
    }
    syncBadge(key);
    refreshVisibility();
    if (HOOK.onChange) {
      try { HOOK.onChange(key, val, f); } catch (e) { console.error('[form.onChange]', e); }
    }
    if (HOOK.onRefresh) {
      try { HOOK.onRefresh(key); } catch (e) { console.error('[form.onRefresh]', e); }
    }
  }

  function unset(key) {
    var f = BY[key];
    if (!f) return;
    delete App.state.changes[key];
    var c = CUR[key];
    if (c) c.write(defaultValue(f));
    syncBadge(key);
    refreshVisibility();
    if (HOOK.onChange) {
      try { HOOK.onChange(key, defaultValue(f), f); } catch (e) { console.error('[form.onChange]', e); }
    }
    if (HOOK.onRefresh) {
      try { HOOK.onRefresh(key); } catch (e) { console.error('[form.onRefresh]', e); }
    }
  }

  /* ============================================================ 控件工厂 */

  function baseAttrs(f, extra) {
    var a = {
      class: 'ctl',
      id: 'f-' + f.key,
      'aria-labelledby': 'lab-' + f.key,
      'aria-describedby': 'hint-' + f.key
    };
    if (extra) Object.keys(extra).forEach(function (k) { a[k] = extra[k]; });
    return a;
  }

  function busyNode(text) {
    return App.el('p', { class: 'field-busy', text: text });
  }

  // 数字显示：null 用空串，避免出现 "null" 字样
  function numText(v) {
    if (v === null || v === undefined) return '';
    if (typeof v === 'string' && v.trim() === '') return '';
    var n = Number(v);
    return isFinite(n) ? String(n) : '';
  }

  /* ---- int / float ------------------------------------------------------ */
  function ctlNumber(f) {
    var step = f.step != null ? f.step : (f.type === 'float' ? 'any' : '1');
    var inp = App.el('input', baseAttrs(f, {
      type: 'number',
      inputmode: f.type === 'float' ? 'decimal' : 'numeric',
      step: String(step),
      min: f.min != null ? String(f.min) : null,
      max: f.max != null ? String(f.max) : null
    }));
    inp.value = numText(value(f.key));
    inp.addEventListener('input', function () {
      var raw = inp.value.trim();
      if (raw === '') return;                    // 清空中：等失焦再决定
      var n = Number(raw);
      if (!isFinite(n)) return;
      commit(f.key, n);
    });
    inp.addEventListener('blur', function () {
      if (inp.value.trim() === '') unset(f.key);  // 清空 = 回到默认
    });
    return {
      node: inp,
      labelable: true,
      focus: function () { inp.focus(); },
      read: function () { return Number(inp.value); },
      write: function (v) { inp.value = numText(v); }
    };
  }

  /* ---- bool ------------------------------------------------------------- */
  function ctlBool(f) {
    var on = !!value(f.key);
    var btn = App.el('button', {
      type: 'button',
      class: 'switch',
      id: 'f-' + f.key,
      role: 'switch',
      'aria-checked': on ? 'true' : 'false',
      'aria-labelledby': 'lab-' + f.key,
      'aria-describedby': 'hint-' + f.key
    }, [App.el('i', { class: 'switch-knob' })]);
    btn.appendChild(App.el('span', { class: 'switch-text', text: on ? '开' : '关' }));
    btn.addEventListener('click', function () {
      var next = btn.getAttribute('aria-checked') !== 'true';
      commit(f.key, next);
    });
    return {
      node: btn,
      labelable: false,
      focus: function () { btn.focus(); },
      read: function () { return btn.getAttribute('aria-checked') === 'true'; },
      write: function (v) {
        btn.setAttribute('aria-checked', v ? 'true' : 'false');
        App.$('.switch-text', btn).textContent = v ? '开' : '关';
      }
    };
  }

  /* ---- enum ------------------------------------------------------------- */
  function ctlEnum(f) {
    var choices = (f.choices || []).slice();
    var sel = App.el('select', baseAttrs(f, { class: 'ctl ctl-select' }));
    var v = value(f.key);
    var needEmpty = f.default === null;
    if (needEmpty) {
      sel.appendChild(App.el('option', { value: '', text: '（不写，用默认）' }));
    }
    var labels = f.choice_labels || {};
    choices.forEach(function (c) {
      sel.appendChild(App.el('option', {
        value: String(c),
        text: String(labels[c] != null ? labels[c] : (labels[String(c)] != null ? labels[String(c)] : c))
      }));
    });
    // 当前值不在选项里（默认是对象/数组、或后端新加了枚举）时，补一格占位，避免静默错位
    var sv = v === null || v === undefined || typeof v === 'object' ? '' : String(v);
    var known = choices.some(function (c) { return String(c) === sv; });
    if (!known && sv !== '') {
      sel.insertBefore(App.el('option', { value: '', text: '（当前值 ' + sv + ' 不在选项内）' }), sel.firstChild);
    }
    sel.value = known || sv === '' ? sv : '';
    sel.addEventListener('change', function () {
      commit(f.key, sel.value === '' ? null : sel.value);
    });
    return {
      node: sel,
      labelable: true,
      focus: function () { sel.focus(); },
      read: function () { return sel.value === '' ? null : sel.value; },
      write: function (nv) {
        var s = nv === null || nv === undefined ? '' : String(nv);
        if (s === '' || choices.some(function (c) { return String(c) === s; })) sel.value = s;
      }
    };
  }

  /* ---- multienum -------------------------------------------------------- */
  function ctlMulti(f) {
    var choices = (f.choices || []).slice();
    var cur = value(f.key);
    var picked = Array.isArray(cur) ? cur.map(String) : [];
    var box = App.el('div', {
      class: 'chips',
      role: 'group',
      id: 'f-' + f.key,
      'aria-labelledby': 'lab-' + f.key,
      'aria-describedby': 'hint-' + f.key
    });
    var btns = {};
    choices.forEach(function (c) {
      var on = picked.indexOf(String(c)) >= 0;
      var b = App.el('button', {
        type: 'button',
        class: 'chip-btn',
        'aria-pressed': on ? 'true' : 'false',
        dataset: { value: String(c) },
        text: String(c)
      });
      b.addEventListener('click', function () {
        var next = b.getAttribute('aria-pressed') !== 'true';
        b.setAttribute('aria-pressed', next ? 'true' : 'false');
        commit(f.key, readSel());
      });
      btns[String(c)] = b;
      box.appendChild(b);
    });
    function readSel() {
      var out = [];
      choices.forEach(function (c) {
        var b = btns[String(c)];
        if (b && b.getAttribute('aria-pressed') === 'true') out.push(c);
      });
      return out;
    }
    return {
      node: box,
      labelable: false,
      focus: function () { var k = Object.keys(btns)[0]; if (k) btns[k].focus(); },
      read: readSel,
      write: function (v) {
        var arr = Array.isArray(v) ? v.map(String) : [];
        choices.forEach(function (c) {
          var b = btns[String(c)];
          if (b) b.setAttribute('aria-pressed', arr.indexOf(String(c)) >= 0 ? 'true' : 'false');
        });
      }
    };
  }

  /* ---- text/str --------------------------------------------------------- */
  function ctlText(f) {
    var isList = Array.isArray(f.default);
    var v = value(f.key);
    if (isList) {
      var ta = App.el('textarea', baseAttrs(f, { class: 'ctl ctl-area', rows: '2' }));
      ta.value = Array.isArray(v) ? v.join('\n') : String(v == null ? '' : v);
      ta.placeholder = '一行一条';
      ta.addEventListener('input', function () {
        var lines = ta.value.split('\n').map(function (s) { return s.trim(); }).filter(Boolean);
        commit(f.key, lines);
      });
      return {
        node: ta,
        labelable: true,
        focus: function () { ta.focus(); },
        read: function () {
          return ta.value.split('\n').map(function (s) { return s.trim(); }).filter(Boolean);
        },
        write: function (nv) { ta.value = Array.isArray(nv) ? nv.join('\n') : String(nv == null ? '' : nv); }
      };
    }
    var inp = App.el('input', baseAttrs(f, { type: 'text' }));
    inp.value = v == null ? '' : String(v);
    inp.addEventListener('input', function () { commit(f.key, inp.value); });
    return {
      node: inp,
      labelable: true,
      focus: function () { inp.focus(); },
      read: function () { return inp.value; },
      write: function (nv) { inp.value = nv == null ? '' : String(nv); }
    };
  }

  /* ---- path ------------------------------------------------------------- */
  // 多行提示词：空行分隔多条，单换行属于同一条（后端 _split_prompts 负责切）。
  // 这里不自己切——切错了语义就变了，只负责把原文原样交出去。
  function ctlPrompts(f) {
    var v = value(f.key);
    var text = Array.isArray(v) ? v.join('\n\n') : String(v == null ? '' : v);
    var ta = App.el('textarea', baseAttrs(f, {
      class: 'ctl ctl-area ctl-prompts', rows: '4', spellcheck: 'false',
      placeholder: '第一条提示词\n\n第二条提示词（空行分隔 = 各出一张图）'
    }));
    ta.value = text;
    var fire = function () { commit(f.key, ta.value); };
    ta.addEventListener('input', fire);
    ta.addEventListener('blur', fire);
    return {
      node: ta,
      labelable: true,
      focus: function () { ta.focus(); },
      read: function () { return ta.value; },
      write: function (nv) { ta.value = Array.isArray(nv) ? nv.join('\n\n') : String(nv == null ? '' : nv); }
    };
  }

  function ctlPath(f) {
    var wrap = App.el('div', { class: 'ctl-line' });
    var inp = App.el('input', baseAttrs(f, {
      type: 'text',
      class: 'ctl ctl-path',
      spellcheck: 'false',
      autocomplete: 'off',
      placeholder: '路径'
    }));
    var v = value(f.key);
    inp.value = v == null || typeof v === 'object' ? '' : String(v);
    inp.addEventListener('input', function () { commit(f.key, inp.value); });

    // kind: auto = comfy 形态选文件，其余选目录
    var kind = 'dir';
    if (f.key === 'weights') kind = 'auto';
    else if (f.key === 'vaeFile') kind = 'auto';
    else if (f.key === 'sliderSceneFile') kind = 'file';
    var btn = App.el('button', {
      class: 'btn btn-pick',
      type: 'button',
      dataset: { pick: kind, target: f.key },
      title: '在本机选一个' + (kind === 'dir' ? '目录' : '路径'),
      'aria-label': '浏览' + f.label
    }, '浏览…');
    wrap.appendChild(inp);
    wrap.appendChild(btn);
    return {
      node: wrap,
      labelable: true,
      focusEl: inp,
      focus: function () { inp.focus(); },
      read: function () { return inp.value; },
      write: function (nv) { inp.value = nv == null || typeof nv === 'object' ? '' : String(nv); }
    };
  }

  /* ---- size（两个数字框，训练器只收面积） ------------------------------- */
  // 字段默认值是面积 / "宽,高" / [宽,高] 三种写法都见过；这里统一折成面积。
  // 原来直接写死 1048576（1024²），于是 8 GB 档的 TARGET_AREA=589824（768²）
  // 在面板上显示成 1024×1024，用户一提交就把 768² 覆盖成 1024² → 爆显存。
  function sizeArea(v) {
    if (Array.isArray(v) && v.length >= 2) {
      var aw = Number(v[0]), ah = Number(v[1]);
      if (aw > 0 && ah > 0) return aw * ah;
    }
    var str = String(v == null ? '' : v).trim();
    var parts = str.split(/[,x\u00d7\s]+/);
    if (parts.length >= 2) {
      var pw = Number(parts[0]), ph = Number(parts[1]);
      if (pw > 0 && ph > 0) return pw * ph;
    }
    var n = Number(str);
    return isFinite(n) && n > 0 ? n : 0;
  }

  function sizePair(v) {
    if (Array.isArray(v) && v.length >= 2) {
      var aw = Number(v[0]), ah = Number(v[1]);
      if (aw > 0 && ah > 0) return [aw, ah];
    }
    var str = String(v == null ? '' : v).trim();
    var parts = str.split(/[,x\u00d7\s]+/);
    if (parts.length >= 2) {
      var pw = Number(parts[0]), ph = Number(parts[1]);
      if (pw > 0 && ph > 0) return [pw, ph];
    }
    var n = Number(str);
    if (!isFinite(n) || n <= 0) return null;
    var w = Math.max(1, Math.round(Math.sqrt(n)));
    return [w, Math.max(1, Math.round(n / w))];
  }

  function ctlSize(f) {
    var pair = sizePair(value(f.key)) || sizePair(f.default) || [1024, 1024];
    var w = pair[0], h = pair[1];

    var wrap = App.el('div', { class: 'ctl-pair' });
    var iw = App.el('input', baseAttrs(f, {
      type: 'number', class: 'ctl ctl-num', step: '8', min: '8',
      'aria-label': f.label + ' 宽'
    }));
    var ih = App.el('input', baseAttrs(f, {
      type: 'number', class: 'ctl ctl-num', step: '8', min: '8', id: 'f-' + f.key + '-h',
      'aria-label': f.label + ' 高'
    }));
    iw.removeAttribute('aria-describedby');
    ih.removeAttribute('aria-describedby');
    iw.value = String(w);
    ih.value = String(h);
    wrap.appendChild(iw);
    wrap.appendChild(App.el('span', { class: 'pair-x', text: '×' }));
    wrap.appendChild(ih);
    var note = App.el('span', { class: 'pair-note num' });
    wrap.appendChild(note);
    function sync() {
      var pw = Number(iw.value) || 0, ph = Number(ih.value) || 0;
      var a = pw * ph;
      note.textContent = a ? '面积 ' + a.toLocaleString('zh-CN') + ' px' : '';
      return [pw, ph];
    }
    function onEdit() {
      var p = sync();
      if (p[0] > 0 && p[1] > 0) commit(f.key, p[0] + ',' + p[1]);
    }
    iw.addEventListener('input', onEdit);
    ih.addEventListener('input', onEdit);
    sync();
    return {
      node: wrap,
      labelable: false,
      focus: function () { iw.focus(); },
      read: function () { return (Number(iw.value) || 0) + ',' + (Number(ih.value) || 0); },
      write: function (nv) {
        var p = sizePair(nv) || [1024, 1024];
        iw.value = String(p[0]);
        ih.value = String(p[1]);
        sync();
      }
    };
  }

  /* ---- pair / betas（两个数字框） --------------------------------------- */
  function parsePair(v) {
    if (Array.isArray(v) && v.length >= 2) {
      var a0 = Number(v[0]), a1 = Number(v[1]);
      if (isFinite(a0) && isFinite(a1)) return [a0, a1];
    }
    var parts = String(v == null ? '' : v).split(/[,，\s]+/).filter(function (s) { return s !== ''; });
    if (parts.length >= 2) {
      var b0 = Number(parts[0]), b1 = Number(parts[1]);
      if (isFinite(b0) && isFinite(b1)) return [b0, b1];
    }
    return null;
  }

  function ctlPair(f, labels) {
    var v = value(f.key);
    var arr = parsePair(v) || [0, 0];
    var wrap = App.el('div', { class: 'ctl-pair' });
    var i1 = App.el('input', baseAttrs(f, { type: 'number', class: 'ctl ctl-num', step: 'any' }));
    var i2 = App.el('input', baseAttrs(f, {
      type: 'number', class: 'ctl ctl-num', step: 'any', id: 'f-' + f.key + '-2',
      'aria-label': f.label + '（第二格）'
    }));
    i1.removeAttribute('aria-describedby');
    i2.removeAttribute('aria-describedby');
    i1.setAttribute('step', 'any');
    i2.setAttribute('step', 'any');
    i1.value = numText(arr[0]);
    i2.value = numText(arr[1]);
    if (labels) {
      i1.setAttribute('aria-label', f.label + ' ' + labels[0]);
      i2.setAttribute('aria-label', f.label + ' ' + labels[1]);
    }
    wrap.appendChild(i1);
    wrap.appendChild(App.el('span', { class: 'pair-x', text: '，' }));
    wrap.appendChild(i2);
    function push() {
      var a = Number(i1.value);
      var b = Number(i2.value);
      if (!isFinite(a) || !isFinite(b)) return;
      commit(f.key, [a, b]);
    }
    i1.addEventListener('input', push);
    i2.addEventListener('input', push);
    return {
      node: wrap,
      labelable: false,
      focus: function () { i1.focus(); },
      read: function () { return [Number(i1.value), Number(i2.value)]; },
      write: function (nv) {
        var a = parsePair(nv) || [0, 0];
        i1.value = numText(a[0]);
        i2.value = numText(a[1]);
      }
    };
  }

  /* ---- csv_int ---------------------------------------------------------- */
  function ctlCsvInt(f) {
    var v = value(f.key);
    var inp = App.el('input', baseAttrs(f, {
      type: 'text', class: 'ctl ctl-num', placeholder: '逗号分隔，例如 22, 24'
    }));
    inp.value = Array.isArray(v) ? v.join(', ') : String(v == null ? '' : v);
    inp.addEventListener('input', function () {
      var parts = inp.value.split(/[,，\s]+/).map(function (s) { return s.trim(); }).filter(Boolean);
      var nums = [];
      for (var i = 0; i < parts.length; i++) {
        var n = Number(parts[i]);
        if (!isFinite(n)) return;      // 打到一半（"-" 或 "1e"）先不提交
        nums.push(Math.round(n));
      }
      commit(f.key, nums);
    });
    return {
      node: inp,
      labelable: true,
      focus: function () { inp.focus(); },
      read: function () { return String(inp.value); },
      write: function (nv) { inp.value = Array.isArray(nv) ? nv.join(', ') : String(nv == null ? '' : nv); }
    };
  }

  /* ---- tags ------------------------------------------------------------- */
  function ctlTags(f) {
    var v = value(f.key);
    var inp = App.el('input', baseAttrs(f, {
      type: 'text', class: 'ctl', placeholder: '逗号分隔，例如 artist, style'
    }));
    inp.value = Array.isArray(v) ? v.join(', ') : String(v == null ? '' : v);
    inp.addEventListener('input', function () {
      var parts = inp.value.split(/[,，]/).map(function (s) { return s.trim(); }).filter(Boolean);
      commit(f.key, parts);
    });
    return {
      node: inp,
      labelable: true,
      focus: function () { inp.focus(); },
      read: function () { return inp.value; },
      write: function (nv) { inp.value = Array.isArray(nv) ? nv.join(', ') : String(nv == null ? '' : nv); }
    };
  }

  /* ---- kv（键值行） ----------------------------------------------------- */
  function ctlKv(f) {
    var valid = Array.isArray(f.kv_keys) ? f.kv_keys.slice() : null;
    var box = App.el('div', { class: 'kv', role: 'group', id: 'f-' + f.key, 'aria-labelledby': 'lab-' + f.key });
    var rowsBox = App.el('div', { class: 'kv-rows' });
    var empty = App.el('p', { class: 'kv-empty', text: '还没有自定义键' });
    var addBtn = App.el('button', { class: 'btn btn-sm', type: 'button', text: '添加一行' });
    box.appendChild(rowsBox);
    box.appendChild(empty);
    box.appendChild(addBtn);

    function coerce(raw) {
      var s = String(raw == null ? '' : raw).trim();
      if (s === '') return '';
      if (/^(true|false)$/i.test(s)) return s.toLowerCase() === 'true';
      if (/^-?\d+(\.\d+)?$/.test(s)) return Number(s);
      if (s.charAt(0) === '{' || s.charAt(0) === '[') {
        try {
          var parsed = JSON.parse(s);
          if (parsed && typeof parsed === 'object') return parsed;
        } catch (e) {}
      }
      return s;
    }

    function readObj() {
      var out = {};
      App.$$('.kv-row', rowsBox).forEach(function (row) {
        var k = App.$('.kv-k', row).value.trim();
        var val = App.$('.kv-v', row).value;
        if (!k) return;
        out[k] = coerce(val);
      });
      return out;
    }

    function sync(commitIt) {
      empty.hidden = App.$$('.kv-row', rowsBox).length > 0;
      if (commitIt) commit(f.key, readObj());
    }

    function addRow(k, v) {
      var row = App.el('div', { class: 'kv-row' });
      var keyNode;
      if (valid && valid.length) {
        keyNode = App.el('select', { class: 'ctl ctl-select kv-k', 'aria-label': '键' });
        keyNode.appendChild(App.el('option', { value: '', text: '选一个键' }));
        valid.forEach(function (x) { keyNode.appendChild(App.el('option', { value: x, text: x })); });
        if (k) keyNode.value = k;
      } else {
        keyNode = App.el('input', {
          class: 'ctl kv-k', type: 'text', placeholder: '键', spellcheck: 'false',
          autocomplete: 'off', 'aria-label': '键'
        });
        keyNode.value = k || '';
      }
      var valNode = App.el('input', {
        class: 'ctl kv-v', type: 'text', placeholder: '值', spellcheck: 'false',
        autocomplete: 'off', 'aria-label': '值'
      });
      valNode.value = v == null ? '' : (typeof v === 'object' ? JSON.stringify(v) : String(v));
      var del = App.el('button', {
        class: 'icon-btn icon-btn-sm', type: 'button', title: '删掉这一行', 'aria-label': '删掉这一行'
      }, ['×']);
      keyNode.addEventListener('input', function () { sync(true); });
      keyNode.addEventListener('change', function () { sync(true); });
      valNode.addEventListener('input', function () { sync(true); });
      del.addEventListener('click', function () {
        row.remove();
        sync(true);
      });
      row.appendChild(keyNode);
      row.appendChild(valNode);
      row.appendChild(del);
      rowsBox.appendChild(row);
    }

    addBtn.addEventListener('click', function () {
      addRow('', '');
      sync(true);
      var last = App.$$('.kv-row', rowsBox).pop();
      if (last) App.$('.kv-k', last).focus();
    });

    function write(nv) {
      rowsBox.replaceChildren();
      var obj = nv && typeof nv === 'object' && !Array.isArray(nv) ? nv : {};
      Object.keys(obj).forEach(function (k) { addRow(k, obj[k]); });
      empty.hidden = Object.keys(obj).length > 0;
    }

    var cur = value(f.key);
    if (cur && typeof cur === 'object' && !Array.isArray(cur) && Object.keys(cur).length) {
      write(cur);
    } else {
      empty.hidden = false;
    }

    return {
      node: box,
      labelable: false,
      focus: function () { addBtn.focus(); },
      read: readObj,
      write: write
    };
  }

  /* ============================================================ 组装一行 */

  function buildControl(f) {
    switch (f.type) {
      case 'int':
      case 'float': return ctlNumber(f);
      case 'bool': return ctlBool(f);
      case 'enum': return ctlEnum(f);
      case 'multienum': return ctlMulti(f);
      case 'path': return ctlPath(f);
      case 'size': return ctlSize(f);
      case 'pair': return ctlPair(f, ['下限', '上限']);
      case 'betas': return ctlPair(f, ['β₁', 'β₂']);
      case 'csv_int': return ctlCsvInt(f);
      case 'tags': return ctlTags(f);
      case 'kv': return ctlKv(f);
      case 'prompts': return ctlPrompts(f);
      case 'text':
      case 'str':
      case undefined: return ctlText(f);
      default: {
        var c = ctlText(f);
        return {
          node: App.el('div', { class: 'ctl-line' }, [c.node]),
          labelable: c.labelable,
          focus: c.focus,
          read: c.read,
          write: c.write,
          warn: App.el('span', { class: 'field-warn', text: '未知控件类型 ' + String(f.type) + '，按文本处理' })
        };
      }
    }
  }

  function buildField(f) {
    var row = App.el('div', { class: 'field', dataset: { key: f.key, group: f.group || '' } });
    var line = App.el('div', { class: 'field-row' });

    var ctl = buildControl(f);
    var focusNode = ctl.focusEl || (ctl.labelable ? ctl.node : null);
    var labId = 'lab-' + f.key;
    var single = focusNode && /^(INPUT|SELECT|TEXTAREA)$/.test(focusNode.tagName) && focusNode.id;
    var lab;
    if (single) {
      lab = App.el('label', { class: 'field-label', id: labId, for: focusNode.id });
    } else if (ctl.labelable && ctl.node.id && /^(INPUT|SELECT|TEXTAREA)$/.test(ctl.node.tagName)) {
      lab = App.el('label', { class: 'field-label', id: labId, for: ctl.node.id });
    } else {
      lab = App.el('span', { class: 'field-label', id: labId });
    }
    lab.appendChild(App.el('span', { text: f.label }));
    if (f.required) lab.appendChild(App.el('b', { class: 'req', title: '必填', 'aria-label': '必填' }, ['*']));

    var ctlBox = App.el('div', { class: 'field-ctl' }, [ctl.node]);
    if (ctl.warn) ctlBox.appendChild(ctl.warn);

    var badge = App.el('span', { class: 'field-badge' });

    var hint = App.el('p', { class: 'field-hint', id: 'hint-' + f.key });
    var defTxt = App.el('span', { class: 'hint-def', text: defaultHint(f) });
    hint.appendChild(defTxt);
    if (f.knob) hint.appendChild(App.el('code', { class: 'hint-knob', text: f.knob }));
    if (f.help) hint.appendChild(App.el('span', { class: 'hint-help', text: f.help }));

    line.appendChild(lab);
    line.appendChild(ctlBox);
    line.appendChild(badge);
    row.appendChild(line);
    row.appendChild(hint);

    var c = {
      key: f.key,
      field: f,
      row: row,
      node: ctl.node,
      label: lab,
      badge: badge,
      hintDef: defTxt,
      read: ctl.read,
      write: ctl.write,
      focus: ctl.focus,
      adv: !!f.advanced
    };

    badge.addEventListener('click', function () {
      if (!hasOwn(App.state.changes, f.key)) return;
      unset(f.key);
      App.toast('已恢复 ' + f.label + ' 的默认值', '');
    });
    badge.addEventListener('keydown', function (ev) {
      if (ev.key !== 'Enter' && ev.key !== ' ') return;
      if (!hasOwn(App.state.changes, f.key)) return;
      ev.preventDefault();
      unset(f.key);
      App.toast('已恢复 ' + f.label + ' 的默认值', '');
    });

    CTL.push(c);
    CUR[f.key] = c;
    return row;
  }

  function syncBadge(key) {
    var c = CUR[key];
    if (!c) return;
    var f = c.field;
    var explicit = hasOwn(App.state.changes, key);
    var def = defaultValue(f);
    var b = c.badge;
    b.className = 'field-badge';
    if (!explicit) {
      b.textContent = '默认';
      b.title = '跟随默认，不会写进 config.py';
      b.setAttribute('role', 'note');
      b.removeAttribute('tabindex');
      return;
    }
    var same = eqLoose(App.state.changes[key], def);
    b.textContent = same ? '显式 = 默认' : '已改';
    b.classList.add(same ? 'badge-explicit' : 'badge-dirty');
    b.setAttribute('role', 'button');
    b.setAttribute('tabindex', '0');
    b.title = same
      ? '值恰好等于默认，但已显式填写；点一下恢复跟随默认'
      : '点一下恢复默认';
  }

  function refreshVisibility() {
    for (var i = 0; i < CTL.length; i++) {
      var c = CTL[i];
      var on = visible(c.field);
      c.row.hidden = !on;
    }
  }

  function refresh() {
    for (var i = 0; i < CTL.length; i++) {
      var c = CTL[i];
      var f = c.field;
      c.row.hidden = !visible(f);
      c.hintDef.textContent = defaultHint(f);
      syncBadge(c.key);
    }
    if (HOOK.onRefresh) {
      try { HOOK.onRefresh(null); } catch (e) { console.error('[form.refresh]', e); }
    }
  }

  /* ============================================================ render */

  function resetRegistry() {
    CTL = [];
    CUR = {};
  }

  function render(container, schema, opts) {
    opts = opts || {};
    if (schema && schema.fields) setSchema(schema);
    if (!FIELDS.length) {
      container.appendChild(busyNode('还没有 schema：等后端给出字段表'));
      return;
    }
    if (opts.reset || !CTL.length) resetRegistry();
    if (typeof opts.onChange === 'function') HOOK.onChange = opts.onChange;
    if (typeof opts.onRefresh === 'function') HOOK.onRefresh = opts.onRefresh;

    var list = opts.fields ? opts.fields.slice() : FIELDS.slice();
    if (opts.group) list = list.filter(function (f) { return f.group === opts.group; });
    if (opts.exclude) {
      list = list.filter(function (f) { return opts.exclude.indexOf(f.key) < 0; });
    }
    list = list.filter(function (f) { return !f.ui_hidden; });

    var basic = [];
    var adv = [];
    list.forEach(function (f) { (f.advanced ? adv : basic).push(f); });

    var basicBox = App.el('div', { class: 'fields' });
    basic.forEach(function (f) { basicBox.appendChild(buildField(f)); });
    container.appendChild(basicBox);

    if (adv.length) {
      var det = App.el('details', { class: 'adv', dataset: { group: opts.group || '' } });
      det.appendChild(App.el('summary', { class: 'adv-sum' }, [
        App.el('span', { text: '高级（' + adv.length + ' 项）' })
      ]));
      var advBox = App.el('div', { class: 'fields fields-adv' });
      adv.forEach(function (f) { advBox.appendChild(buildField(f)); });
      det.appendChild(advBox);
      det.addEventListener('toggle', function () {
        if (HOOK.onRefresh) {
          try { HOOK.onRefresh('adv'); } catch (e) {}
        }
      });
      container.appendChild(det);
    }

    refreshVisibility();
    list.forEach(function (f) { syncBadge(f.key); });
    return list.length;
  }

  /* ============================================================ 对外 */

  App.form = {
    render: render,
    setSchema: setSchema,
    collect: function () {
      return JSON.parse(JSON.stringify(App.state.changes || {}));
    },
    setValue: function (key, v) {
      if (!BY[key]) return;
      if (v === undefined) { unset(key); return; }
      App.state.changes[key] = v;
      var c = CUR[key];
      if (c) c.write(v);
      syncBadge(key);
      refreshVisibility();
      if (HOOK.onChange) {
        try { HOOK.onChange(key, v, BY[key]); } catch (e) {}
      }
    },
    reset: function (key) {
      if (key == null) {
        Object.keys(App.state.changes).forEach(function (k) { delete App.state.changes[k]; });
      } else {
        unset(key);
        return;
      }
      CTL.forEach(function (c) { c.write(defaultValue(c.field)); syncBadge(c.key); });
      refreshVisibility();
      if (HOOK.onRefresh) {
        try { HOOK.onRefresh(null); } catch (e) {}
      }
    },
    dirtyCount: function () { return Object.keys(App.state.changes || {}).length; },
    value: value,
    defaultValue: defaultValue,
    fmtValue: fmtValue,
    defaultHint: defaultHint,
    visible: visible,
    refresh: refresh,
    focus: function (key) {
      var c = CUR[key];
      if (c && c.focus) c.focus();
    },
    count: function () { return CTL.length; },
    visibleCount: function () {
      return CTL.filter(function (c) { return !c.row.hidden; }).length;
    },
    unknownTypes: function () {
      var seen = {};
      FIELDS.forEach(function (f) {
        if (!f.type) return;
        if (['int', 'float', 'bool', 'enum', 'multienum', 'path', 'size', 'pair',
          'betas', 'csv_int', 'tags', 'kv', 'text', 'str'].indexOf(f.type) < 0) {
          seen[f.type] = true;
        }
      });
      return Object.keys(seen);
    }
  };
})();
