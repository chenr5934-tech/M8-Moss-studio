/* 丹炉 · 参数页
 *
 * 唯一能生成配置、唯一能点火的视图（PRD §4）。三块：
 *   左：权重与形态卡 → 10 个分组卡 → 队列卡 → 方案条，底部吸底动作条
 *   右：吸顶预览（config.py / 仅差异 / 生效值 + 三级校验）
 *   上：吸顶索引 + 搜索
 *
 * 三条硬规则：
 *   1. 只发 changes：没改过的字段一个字都不提交（后端按 schema 默认补齐）
 *   2. 点火门只认后端 checks：前端不自己判必填（本地只补一条「缺底模/数据集」的说明）
 *   3. 校验结果只渲染后端返回的 checks，隐藏字段的 error 由后端放进 suppressed
 */
(function () {
  'use strict';

  var App = window.App;
  if (!App) return;

  var S = App.state;
  var el = App.el;
  var $ = App.$;
  var $$ = App.$$;

  var K_PARAMS = 'danlu.params.v4';
  var K_UI = 'danlu.ui.v4';
  var K_SCHEMES = 'danlu.schemes.v1';
  var K_V3 = 'danlu.params.v3';
  var K_V3_BANNER = 'danlu.v3banner.v1';

  var STACK_KEYS = ['algo', 'precision', 'memory', 'variant'];
  var TOP_OFFSET = 108;
  var MODES = ['pipeline', 'comfy'];
  var TIERS = ['simple', 'advanced'];
  var TIER_NAME = { simple: '简单', advanced: '高级' };
  var MODE_HELP = {
    pipeline: '完整官方目录：内含 transformer/ text_encoder/ vae/',
    comfy: '把 diffusion model / clip / vae 三个 .safetensors 放进 comfymodels 下的一个子文件夹（clip 旁边还要 config.json 和词表），这里直接选那个文件夹'
  };
  var MODE_NAME = { pipeline: 'pipeline 目录', comfy: 'Comfy 单文件', transformer: '只有 DiT', unknown: '认不出形态' };
  function modeLabel(d) {
    return d && d.bundle ? 'Comfy 文件夹' : (MODE_NAME[str(d && d.mode)] || '认不出形态');
  }
  function baseName(p) {
    return str(p).split(/[\\/]/).pop();
  }

  var D = {};                 // DOM 引用
  var ui = null;              // 折叠 / 高级 / 页签 / 视图
  var mounted = false;
  var lastFrom = '';
  var previewState = { loading: false, deep: false, data: null, error: '' };
  var probeCache = {};
  var probeSeq = 0;
  var probeTimer = 0;
  var previewTimer = 0;
  var previewSeq = 0;
  var saveTimer = 0;
  var schemaTimer = 0;
  var queueItems = [];
  var queueTimer = 0;
  var currentGroup = '';

  /* ============================================================ 小工具 */

  function reduced() {
    try { return window.matchMedia('(prefers-reduced-motion: reduce)').matches; } catch (e) { return false; }
  }
  function str(v) {
    return v == null ? '' : String(v);
  }
  function schemaReady() {
    return !!(S.schema && S.schema.fields && S.schema.fields.length);
  }
  function fieldOf(key) {
    var s = S.schema;
    if (!s || !s.fields) return null;
    for (var i = 0; i < s.fields.length; i++) if (s.fields[i].key === key) return s.fields[i];
    return null;
  }
  function isSliderMode() {
    var v = null;
    if (App.form && App.form.value) v = App.form.value('trainMode');
    if (v == null && S.changes) v = S.changes.trainMode;
    return str(v) === 'slider';
  }
  function groupMode(g) {
    if (!g) return 'lora';
    if (g.mode === 'slider' || g.mode === 'lora') return g.mode;
    return String(g.key || '').indexOf('slider_') === 0 ? 'slider' : 'lora';
  }
  function hasOwn(obj, key) {
    return Object.prototype.hasOwnProperty.call(obj, key);
  }
  // 简单档清单由后端随 schema 下发；旧服务端没有这份清单时一律按高级档渲染
  function simpleSpec() {
    var s = S.schema && S.schema.simple;
    return s && Array.isArray(s.groups) && s.groups.length ? s : null;
  }
  function sliderSimpleSpec() {
    var s = S.schema && S.schema.simple;
    var sl = s && s.slider;
    return sl && Array.isArray(sl.groups) && sl.groups.length ? sl : null;
  }
  function simpleSpecForMode() {
    return isSliderMode() ? sliderSimpleSpec() : simpleSpec();
  }
  function tier() {
    return simpleSpecForMode() && ui && ui.tier === 'simple' ? 'simple' : 'advanced';
  }
  function loadUi() {
    var raw = App.store.get(K_UI, null);
    ui = raw && typeof raw === 'object' ? raw : {};
    if (!ui.folded || typeof ui.folded !== 'object') ui.folded = {};
    if (!ui.adv || typeof ui.adv !== 'object') ui.adv = {};
    if (['code', 'diff', 'eff'].indexOf(ui.tabs) < 0) ui.tabs = 'code';
    if (TIERS.indexOf(ui.tier) < 0) ui.tier = 'simple';
  }
  function saveUi() {
    if (ui) App.store.set(K_UI, ui);
  }
  function note(text, level) {
    if (!D.note) return;
    D.note.textContent = text || '';
    // 底栏只显示两行，超出的部分靠悬停看全
    D.note.title = text || '';
    D.note.className = 'action-note' + (level ? ' is-' + level : '');
  }
  function flash(node, cls) {
    if (!node) return;
    var c = cls || 'is-flash';
    node.classList.add(c);
    window.setTimeout(function () { node.classList.remove(c); }, 1200);
  }

  /* ============================================================ 骨架 */

  function buildSkeleton(host) {
    App.clear(host);

    var wrap = el('div', { class: 'params' });
    var main = el('div', { class: 'params-main' });

    /* ---- 滑块炼制开关（醒目置顶） ---- */
    main.appendChild(buildSliderSwitch());

    /* ---- 档位切换（简单 / 高级） ---- */
    main.appendChild(buildTierBar());

    /* ---- 权重与形态 ---- */
    var weightCard = el('section', { class: 'card weights', 'aria-labelledby': 'weightsTitle' });
    var wHead = el('header', { class: 'card-head' });
    var wTitle = el('h2', { class: 'card-title', id: 'weightsTitle', text: '权重与形态' });
    var wDesc = el('p', { class: 'card-desc', text: '决定读哪个底模、哪种形态；切换不清空已填值' });
    wHead.appendChild(wTitle);
    wHead.appendChild(wDesc);
    weightCard.appendChild(wHead);

    var seg = el('div', { class: 'seg', role: 'radiogroup', 'aria-label': '权重形态' });
    [['pipeline', 'pipeline 目录'], ['comfy', 'Comfy 单文件']].forEach(function (p) {
      var b = el('button', {
        class: 'seg-btn', type: 'button', role: 'radio',
        'aria-checked': 'false', dataset: { mode: p[0] }, text: p[1]
      });
      b.addEventListener('click', function () {
        App.form.setValue('weightMode', p[0]);
        paintWeights();
        onFieldChange('weightMode');
      });
      seg.appendChild(b);
    });
    weightCard.appendChild(seg);
    weightCard.appendChild(el('p', { class: 'seg-help', id: 'modeHelp' }));

    var wRow = el('div', { class: 'weight-row' });
    var wLab = el('label', { class: 'field-label', for: 'weightsPath', id: 'lab-weights' });
    wLab.appendChild(el('span', { text: '底模路径' }));
    wLab.appendChild(el('b', { class: 'req', title: '必填' }, ['*']));
    var wLine = el('div', { class: 'ctl-line' });
    var wInput = el('input', {
      class: 'ctl ctl-path', id: 'weightsPath', type: 'text', spellcheck: 'false',
      autocomplete: 'off', 'aria-labelledby': 'lab-weights', placeholder: 'pipeline：完整目录；Comfy：comfymodels 下的子文件夹'
    });
    wInput.addEventListener('input', function () {
      App.form.setValue('weights', wInput.value);
      onFieldChange('weights');
    });
    var wPick = el('button', {
      class: 'btn btn-pick', type: 'button', dataset: { pick: 'auto', target: 'weights' }, text: '浏览…',
      'aria-label': '浏览底模路径'
    });
    wLine.appendChild(wInput);
    wLine.appendChild(wPick);
    wRow.appendChild(wLab);
    wRow.appendChild(wLine);
    weightCard.appendChild(wRow);

    var probeLine = el('p', { class: 'probe-line', id: 'probeLine', role: 'status', dataset: { state: 'idle' } });
    weightCard.appendChild(probeLine);

    main.appendChild(weightCard);

    /* ---- 吸顶索引 + 搜索 ---- */
    var bar = el('div', { class: 'toc-bar' });
    var toc = el('nav', { class: 'toc', 'aria-label': '分组索引' });
    var search = el('div', { class: 'search' });
    var sInput = el('input', {
      class: 'ctl', id: 'paramSearch', type: 'search', placeholder: '搜索参数（按 / 聚焦）',
      'aria-label': '搜索参数', autocomplete: 'off'
    });
    sInput.addEventListener('input', function () { applySearch(sInput.value); });
    sInput.addEventListener('keydown', function (ev) {
      if (ev.key === 'Escape') { sInput.value = ''; applySearch(''); ev.stopPropagation(); }
    });
    var sInfo = el('span', { class: 'search-info', id: 'searchInfo', 'aria-live': 'polite' });
    search.appendChild(sInput);
    search.appendChild(sInfo);
    bar.appendChild(toc);
    bar.appendChild(search);
    main.appendChild(bar);

    /* ---- 分组卡容器 ---- */
    var groups = el('div', { class: 'groups', id: 'groups' });
    main.appendChild(groups);

    /* ---- 队列 ---- */
    var queueCard = el('section', { class: 'card queue', 'aria-labelledby': 'queueTitle' });
    var qHead = el('header', { class: 'card-head' });
    qHead.appendChild(el('h2', { class: 'card-title', id: 'queueTitle', text: '队列' }));
    qHead.appendChild(el('p', { class: 'card-desc', text: '一条跑完自动点下一条；关掉页面也照跑' }));
    var qClear = el('button', { class: 'btn btn-sm btn-ghost', type: 'button', text: '清掉已结束' });
    qClear.addEventListener('click', function () { clearQueue(); });
    qHead.appendChild(qClear);
    queueCard.appendChild(qHead);
    var qBox = el('div', { class: 'queue-body', id: 'queueBody', role: 'list' });
    qBox.appendChild(el('p', { class: 'empty-inline', text: '队列加载中…' }));
    queueCard.appendChild(qBox);
    main.appendChild(queueCard);

    /* ---- 缓存进度（常驻，编完自己消失） ---- */
    var cacheBar = el('div', { class: 'cache-bar', id: 'cacheBar', role: 'status', hidden: 'hidden' });
    var cacheLabel = el('span', { class: 'cache-label', text: '建缓存' });
    var cacheTrack = el('div', { class: 'cache-track' });
    var cacheFill = el('div', { class: 'cache-fill' });
    cacheTrack.appendChild(cacheFill);
    var cacheMeta = el('span', { class: 'cache-meta' });
    cacheBar.appendChild(cacheLabel);
    cacheBar.appendChild(cacheTrack);
    cacheBar.appendChild(cacheMeta);
    main.appendChild(cacheBar);

    /* ---- 动作条 ---- */
    var actionbar = el('div', { class: 'actionbar', role: 'group', 'aria-label': '动作' });
    var count = el('p', { class: 'action-count' });
    var noteEl = el('p', { class: 'action-note', role: 'status' });
    var stopBtn = el('button', {
      class: 'btn btn-danger', type: 'button', id: 'stopBtn', text: '停止训练',
      title: '停掉正在跑的那个 run（和监控页那个按钮是同一个动作）'
    });
    var validateBtn = el('button', { class: 'btn', type: 'button', id: 'validateBtn', text: '校验配置' });
    var fireBtn = el('button', { class: 'btn btn-primary', type: 'button', id: 'fireBtn', text: '开始训练' });
    var queueBtn = el('button', { class: 'btn', type: 'button', id: 'queueBtn', text: '加入队列' });
    stopBtn.addEventListener('click', onStop);
    validateBtn.addEventListener('click', function () { runPreview(true); });
    fireBtn.addEventListener('click', onFire);
    queueBtn.addEventListener('click', onEnqueue);
    var actRight = el('div', { class: 'action-btns' }, [stopBtn, validateBtn, fireBtn, queueBtn]);
    actionbar.appendChild(count);
    actionbar.appendChild(noteEl);
    actionbar.appendChild(actRight);
    main.appendChild(actionbar);

    /* ---- 方案条 ---- */
    main.appendChild(buildSchemeBar());

    wrap.appendChild(main);

    /* ---- 右栏 ---- */
    wrap.appendChild(buildInspector());

    host.appendChild(wrap);

    D.wrap = wrap;
    D.main = main;
    D.weightTitle = wTitle;
    D.weightDesc = wDesc;
    D.seg = seg;
    D.modeHelp = $('#modeHelp', weightCard);
    D.wpath = wInput;
    D.probeLine = probeLine;
    D.toc = toc;
    D.search = sInput;
    D.searchInfo = sInfo;
    D.groups = groups;
    D.queueBody = qBox;
    D.cacheBar = cacheBar;
    D.cacheLabel = cacheLabel;
    D.cacheFill = cacheFill;
    D.cacheMeta = cacheMeta;
    D.count = count;
    D.note = noteEl;
    D.stopBtn = stopBtn;
    D.validateBtn = validateBtn;
    D.fireBtn = fireBtn;
    D.queueBtn = queueBtn;

    D.main.addEventListener('click', onMainClick);
    if (!buildSkeleton.bound) {
      buildSkeleton.bound = true;
      window.addEventListener('scroll', onScroll, { passive: true });
      document.addEventListener('keydown', onKey);
    }
  }

  function buildSliderSwitch() {
    var card = el('section', {
      class: 'card slider-switch', id: 'sliderSwitchCard', 'aria-labelledby': 'sliderSwitchTitle'
    });
    var head = el('div', { class: 'slider-switch-head' });
    var textBox = el('div', { class: 'slider-switch-text' });
    var titleRow = el('div', { class: 'slider-switch-title-row' });
    titleRow.appendChild(el('h2', { class: 'card-title', id: 'sliderSwitchTitle', text: '滑块炼制' }));
    titleRow.appendChild(el('span', { class: 'slider-pill', text: '通用概念 · 配对带符号 LoRA' }));
    textBox.appendChild(titleRow);
    textBox.appendChild(el('p', {
      class: 'card-desc',
      text: '开启后整套参数页切换为滑块炼制：样本与目标图 → 带符号 LoRA 训练 → 标准 ComfyUI LoRA 导出；任意成对概念（年龄 / 质感 / 表情等）。关闭回到 LoRA 炼制页。'
    }));
    var btn = el('button', {
      class: 'slider-toggle', type: 'button', role: 'switch', id: 'sliderToggle',
      'aria-checked': 'false', 'aria-label': '滑块炼制开关'
    });
    var track = el('span', { class: 'slider-toggle-track', 'aria-hidden': 'true' });
    track.appendChild(el('span', { class: 'slider-toggle-thumb' }));
    btn.appendChild(track);
    btn.appendChild(el('span', { class: 'slider-toggle-text', id: 'sliderToggleText', text: 'LoRA 炼制' }));
    btn.addEventListener('click', function () {
      if (!fieldOf('trainMode')) return;
      App.form.setValue('trainMode', isSliderMode() ? 'lora' : 'slider');
    });
    head.appendChild(textBox);
    head.appendChild(btn);
    card.appendChild(head);
    card.appendChild(el('p', { class: 'slider-switch-state', id: 'sliderSwitchState', role: 'status' }));
    D.sliderToggle = btn;
    return card;
  }

  function paintSliderMode() {
    var on = isSliderMode();
    if (D.sliderToggle) {
      D.sliderToggle.setAttribute('aria-checked', on ? 'true' : 'false');
      D.sliderToggle.classList.toggle('is-on', on);
      var toggleText = document.getElementById('sliderToggleText');
      if (toggleText) toggleText.textContent = on ? '滑块炼制' : 'LoRA 炼制';
    }
    var state = document.getElementById('sliderSwitchState');
    if (state) {
      state.textContent = on
        ? '已开启：下面全部是滑块炼制参数（样本与数据 / 训练 / 预览 / 导出校准）。简单档只留常用项，切到高级档看全部；关闭开关即可回到 LoRA 炼制页。'
        : '未开启：当前是 LoRA 炼制页。打开开关后，参数页会整体切换成滑块炼制参数。';
      state.classList.toggle('is-on', on);
    }
    if (D.main) D.main.classList.toggle('is-slider-mode', on);
    if (D.weightTitle) {
      D.weightTitle.textContent = on
        ? '滑块底模'
        : ((ui && ui.tier === 'simple') ? '权重格式' : '权重与形态');
    }
    if (D.weightDesc) {
      D.weightDesc.textContent = on
        ? '滑块炼制读取的底模；与 LoRA 共用同一个路径输入框，需要完整 pipeline 目录'
        : '决定读哪个底模、哪种形态；切换不清空已填值';
    }
    if (D.seg) D.seg.hidden = on;
    if (D.modeHelp) {
      if (on) {
        D.modeHelp.textContent = '滑块炼制需要完整 pipeline 目录（含 transformer/ text_encoder/ vae/），统一用这个底模路径';
      } else {
        var mode = str(App.form.value('weightMode')) || 'pipeline';
        D.modeHelp.textContent = MODE_HELP[mode] || '';
      }
    }
    if (D.wpath) {
      D.wpath.placeholder = on
        ? '完整 pipeline 目录：含 transformer/ text_encoder/ vae/'
        : 'pipeline：完整目录；Comfy：comfymodels 下的子文件夹';
    }
    if (D.tierSeg) paintTier();
  }

  function buildSchemeBar() {
    var bar = el('section', { class: 'card scheme-bar', 'aria-label': '参数方案' });
    var sel = el('select', { class: 'ctl ctl-select', id: 'schemeSel', 'aria-label': '参数方案' });
    sel.addEventListener('change', function () { syncSchemeButtons(); });

    var file = el('input', { type: 'file', accept: 'application/json,.json', hidden: true, 'aria-label': '导入方案文件' });
    file.addEventListener('change', function () {
      var f = file.files && file.files[0];
      file.value = '';
      if (f) importScheme(f);
    });

    var save = el('button', { class: 'btn btn-sm', type: 'button', text: '保存' });
    var del = el('button', { class: 'btn btn-sm btn-danger', type: 'button', text: '删除' });
    var exp = el('button', { class: 'btn btn-sm', type: 'button', text: '导出 JSON' });
    var imp = el('button', { class: 'btn btn-sm', type: 'button', text: '导入 JSON' });
    save.addEventListener('click', onSchemeSave);
    del.addEventListener('click', onSchemeDel);
    exp.addEventListener('click', onSchemeExport);
    imp.addEventListener('click', function () { file.click(); });

    bar.appendChild(el('span', { class: 'scheme-label', text: '方案' }));
    bar.appendChild(sel);
    bar.appendChild(save);
    bar.appendChild(del);
    bar.appendChild(exp);
    bar.appendChild(imp);
    bar.appendChild(file);

    D.schemeSel = sel;
    D.schemeDel = del;
    return bar;
  }

  function buildInspector() {
    var aside = el('aside', { class: 'inspector', id: 'inspector', 'aria-label': '配置预览' });
    var head = el('header', { class: 'card-head inspector-head' });
    head.appendChild(el('h2', { class: 'card-title', text: '配置预览' }));
    var copy = el('button', { class: 'btn btn-sm btn-ghost', type: 'button', text: '复制' });
    copy.addEventListener('click', function () {
      var text = previewState.data && previewState.data.config;
      if (!text) { App.toast('还没有可复制的配置', 'warn'); return; }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(function () {
          App.toast('已复制 config.py', 'ok');
        }).catch(function () { App.toast('复制失败，请手动选中', 'err'); });
      } else {
        App.toast('这个浏览器不支持剪贴板，请手动选中', 'warn');
      }
    });
    head.appendChild(copy);
    aside.appendChild(head);

    var tabs = el('div', { class: 'tabs', role: 'tablist', 'aria-label': '预览视图' });
    [['code', 'config.py'], ['diff', '仅差异'], ['eff', '生效值']].forEach(function (p) {
      var b = el('button', {
        class: 'tab', type: 'button', role: 'tab', id: 'tab-' + p[0],
        'aria-controls': 'pane-' + p[0], 'aria-selected': 'false', dataset: { tab: p[0] }, text: p[1]
      });
      b.addEventListener('click', function () { setTab(p[0]); });
      tabs.appendChild(b);
    });
    aside.appendChild(tabs);

    var body = el('div', { class: 'inspector-body' });
    var code = el('div', { class: 'code', id: 'pane-code', role: 'tabpanel', 'aria-labelledby': 'tab-code', tabindex: '0' });
    var diff = el('div', { class: 'diff', id: 'pane-diff', role: 'tabpanel', 'aria-labelledby': 'tab-diff', tabindex: '0' });
    var eff = el('div', { class: 'eff', id: 'pane-eff', role: 'tabpanel', 'aria-labelledby': 'tab-eff', tabindex: '0' });
    body.appendChild(code);
    body.appendChild(diff);
    body.appendChild(eff);
    aside.appendChild(body);

    var checks = el('div', { class: 'checks', id: 'checks', 'aria-label': '校验结果' });
    aside.appendChild(checks);

    D.tabs = tabs;
    D.code = code;
    D.diff = diff;
    D.eff = eff;
    D.checks = checks;
    D.copyBtn = copy;
    D.inspector = aside;

    aside.addEventListener('click', onDiffClick);
    return aside;
  }

  /* ============================================================ 事件 */

  function onMainClick(ev) {
    var pick = ev.target.closest('[data-pick]');
    if (pick) {
      ev.preventDefault();
      pickPath(pick);
      return;
    }
    var fold = ev.target.closest('.fold');
    if (fold) {
      var card = fold.closest('.group');
      if (card) toggleFold(card, fold);
      return;
    }
    var goto = ev.target.closest('[data-goto]');
    if (goto) {
      ev.preventDefault();
      scrollToGroup(goto.dataset.goto);
      return;
    }
    var qact = ev.target.closest('[data-qact]');
    if (qact) {
      ev.preventDefault();
      queueAct(qact.dataset.qact, qact.dataset.id);
      return;
    }
    var qrow = ev.target.closest('.queue-row.is-link');
    if (qrow && qrow.dataset.rel && !ev.target.closest('.q-acts')) {
      ev.preventDefault();
      var qrel = qrow.dataset.rel;
      App.go('monitor');
      window.setTimeout(function () {
        location.hash = '#/monitor?run=' + encodeURIComponent(qrel);
      }, 0);
      return;
    }
    var resetBtn = ev.target.closest('[data-reset]');
    if (resetBtn) {
      ev.preventDefault();
      App.form.reset(resetBtn.dataset.reset);
      return;
    }
  }

  function onKey(ev) {
    if (S.view !== 'params') return;
    if (ev.defaultPrevented) return;
    var typing = /^(INPUT|TEXTAREA|SELECT)$/.test((ev.target && ev.target.tagName) || '');
    if (!typing && (ev.key === 'Enter' && (ev.metaKey || ev.ctrlKey))) {
      ev.preventDefault();
      onFire();
    }
    if (!typing && ev.key === 'Escape') {
      if (document.body.classList.contains('drawer-open')) App.setDrawer(false);
    }
  }

  function onScroll() {
    if (S.view !== 'params' || !D.groups) return;
    if (onScroll.raf) return;
    onScroll.raf = window.requestAnimationFrame(function () {
      onScroll.raf = 0;
      spy();
    });
  }

  function spy() {
    var cards = $$('.group', D.groups);
    var best = '';
    for (var i = 0; i < cards.length; i++) {
      var top = cards[i].getBoundingClientRect().top;
      if (top - TOP_OFFSET <= 8) best = cards[i].dataset.group;
      else break;
    }
    if (best && best !== currentGroup) setCurrentGroup(best);
  }

  function setCurrentGroup(key) {
    currentGroup = key;
    $$('.toc-link', D.toc).forEach(function (b) {
      if (b.dataset.goto === key) b.setAttribute('aria-current', 'true');
      else b.removeAttribute('aria-current');
    });
  }

  function scrollToGroup(key) {
    var card = document.getElementById('g-' + key);
    if (!card) return;
    var y = card.getBoundingClientRect().top + window.scrollY - TOP_OFFSET;
    window.scrollTo({ top: Math.max(0, y), behavior: reduced() ? 'auto' : 'smooth' });
    setCurrentGroup(key);
  }

  function toggleFold(card, btn) {
    var folded = !card.classList.contains('is-folded');
    card.classList.toggle('is-folded', folded);
    btn.setAttribute('aria-expanded', folded ? 'false' : 'true');
    var key = card.dataset.group;
    if (key) {
      if (folded) ui.folded[key] = 1;
      else delete ui.folded[key];
      saveUi();
    }
  }

  function setFolded(card, btn, folded) {
    card.classList.toggle('is-folded', !!folded);
    btn.setAttribute('aria-expanded', folded ? 'false' : 'true');
  }

  /* ============================================================ schema */

  function stackQuery() {
    var q = new URLSearchParams();
    STACK_KEYS.forEach(function (k) {
      var v = App.form.value(k);
      if (v != null && v !== '') q.set(k, String(v));
    });
    return q.toString();
  }

  function stackFromSaved(saved) {
    var q = new URLSearchParams();
    var values = (saved && saved.values) || {};
    STACK_KEYS.forEach(function (k) {
      if (!Object.prototype.hasOwnProperty.call(values, k)) return;
      var cell = values[k];
      var v = cell && typeof cell === 'object' && 'v' in cell ? cell.v : cell;
      if (v != null && v !== '') q.set(k, String(v));
    });
    return q.toString();
  }

  function fetchSchema(qs, restore) {
    var url = '/api/schema' + (qs ? '?' + qs : '');
    return App.api(url, { timeout: 40000 }).then(function (schema) {
      applySchema(schema, restore);
      return schema;
    });
  }

  function loadSchema() {
    var saved = App.store.get(K_PARAMS, null);
    var qs = saved && saved.values ? stackFromSaved(saved) : stackQuery();
    if (D.groups) App.clear(D.groups).appendChild(el('p', { class: 'busy-line', text: '正在读取参数表…' }));
    return fetchSchema(qs, saved).catch(function (err) {
      showOffline(err);
      throw err;
    });
  }

  function applySchema(schema, saved) {
    var first = !S.schema || S.schema.schema_hash !== (schema && schema.schema_hash);
    S.schema = schema || null;
    App.form.setSchema(schema);

    if (saved && saved.values) {
      var sameHash = !!(saved.schema_hash && schema.schema_hash && saved.schema_hash === schema.schema_hash);
      var keys = (schema.fields || []).map(function (f) { return f.key; });
      var restored = 0;
      var dropped = 0;
      Object.keys(saved.values).forEach(function (k) {
        var cell = saved.values[k];
        var v = cell && typeof cell === 'object' && 'v' in cell ? cell.v : cell;
        if (keys.indexOf(k) < 0) { dropped++; return; }
        S.changes[k] = v;
        restored++;
      });
      if (restored && !sameHash) {
        App.toast('参数表变了：按字段名恢复 ' + restored + ' 项' + (dropped ? '，' + dropped + ' 项回落默认' : ''), 'warn');
      }
    }

    enforceTier();
    paintTier();
    paintSliderMode();
    paintWeights();
    renderToc();
    renderGroups();
    if (first) scheduleProbe(true);
    schedulePreview();
    updateCounts();
    syncFireState();
    syncSchemeSelect();
  }

  function refetchSchema() {
    if (!schemaReady()) return;
    fetchSchema(stackQuery(), null).then(function () {
      App.toast('默认值已跟着切换更新（已改动的值保留）', '');
    }).catch(function (e) {
      App.toast('重新取默认值失败：' + e.message, 'err');
    });
  }

  /* ============================================================ 权重卡 */

  // 形态只剩两种：旧值（如 transformer）落回 pipeline
  function fixWeightMode() {
    var changes = S.changes || {};
    if (!Object.prototype.hasOwnProperty.call(changes, 'weightMode')) return;
    if (MODES.indexOf(str(changes.weightMode)) < 0) changes.weightMode = 'pipeline';
  }

  function paintWeights() {
    if (!D.seg) return;
    fixWeightMode();
    if (isSliderMode()) {
      if (D.wpath && document.activeElement !== D.wpath) D.wpath.value = str(App.form.value('weights'));
      var pickS = $('[data-pick][data-target="weights"]', D.main);
      if (pickS) pickS.dataset.pick = 'dir';
      paintSliderMode();
      return;
    }
    var mode = str(App.form.value('weightMode')) || 'pipeline';
    $$('.seg-btn', D.seg).forEach(function (b) {
      var on = b.dataset.mode === mode;
      b.setAttribute('aria-checked', on ? 'true' : 'false');
      b.classList.toggle('is-on', on);
    });
    if (D.modeHelp) D.modeHelp.textContent = MODE_HELP[mode] || '';
    if (D.wpath && document.activeElement !== D.wpath) {
      D.wpath.value = str(App.form.value('weights'));
    }
    var pickBtn = $('[data-pick][data-target="weights"]', D.main);
    if (pickBtn) pickBtn.dataset.pick = 'dir';
  }

  function scheduleProbe(now) {
    window.clearTimeout(probeTimer);
    var path = str(App.form.value('weights')).trim();
    if (!path) {
      paintProbeIdle();
      return;
    }
    probeTimer = window.setTimeout(function () { runProbe(path); }, now ? 0 : 400);
  }

  function paintProbeIdle() {
    if (!D.probeLine) return;
    D.probeLine.dataset.state = 'idle';
    App.clear(D.probeLine);
    D.probeLine.appendChild(el('span', { class: 'probe-tag', text: '未探测' }));
    D.probeLine.appendChild(el('span', { class: 'probe-text', text: '填了底模路径后会自动判定形态' }));
  }

  function runProbe(path) {
    if (probeCache[path]) { applyProbe(probeCache[path], path, true); return; }
    var seq = ++probeSeq;
    D.probeLine.dataset.state = 'loading';
    App.clear(D.probeLine);
    D.probeLine.appendChild(el('span', { class: 'probe-tag', text: '探测中' }));
    D.probeLine.appendChild(el('span', { class: 'probe-text', text: path }));
    App.api('/api/weights/probe?path=' + encodeURIComponent(path), { timeout: 30000 })
      .then(function (d) {
        if (seq !== probeSeq) return;
        probeCache[path] = d || {};
        applyProbe(d || {}, path, false);
      })
      .catch(function (e) {
        if (seq !== probeSeq) return;
        D.probeLine.dataset.state = 'err';
        App.clear(D.probeLine);
        D.probeLine.appendChild(el('span', { class: 'probe-tag', text: '探测失败' }));
        D.probeLine.appendChild(el('span', { class: 'probe-text', text: e.message }));
      });
  }

  function applyProbe(d, path, cached) {
    if (!D.probeLine) return;
    var mode = str(d.mode) || 'unknown';
    var parts = d.parts || {};
    var problems = Array.isArray(d.problems) ? d.problems : [];
    var ready = d.ready !== false && !problems.length;
    D.probeLine.dataset.state = ready ? 'ok' : 'warn';

    App.clear(D.probeLine);
    D.probeLine.appendChild(el('span', {
      class: 'probe-tag', dataset: { mode: mode }, text: modeLabel(d)
    }));
    [['transformer', 'transformer'], ['text_encoder', 'text_encoder'], ['vae', 'vae']].forEach(function (p) {
      var ok = !!parts[p[0]];
      D.probeLine.appendChild(el('span', {
        class: 'probe-part' + (ok ? ' is-ok' : ' is-miss'),
        text: (ok ? '✓ ' : '✗ ') + p[1]
      }));
    });
    if (d.bundle) {
      D.probeLine.appendChild(el('span', {
        class: 'probe-files',
        text: ['transformer', 'text_encoder', 'vae'].map(function (k) {
          return parts[k] ? k + ' = ' + baseName(parts[k]) : k + ' = ?';
        }).join('   ')
      }));
    }
    D.probeLine.appendChild(el('span', {
      class: 'probe-text',
      text: cached ? '（同一路径的结论，未重复探测）' : path
    }));

    // 形态与实际目录不一致：只提示，不静默改用户的选择
    var chosen = str(App.form.value('weightMode'));
    if (mode !== 'unknown' && chosen && mode !== chosen) {
      D.probeLine.appendChild(el('span', {
        class: 'probe-flag',
        text: '目录看起来是「' + modeLabel(d) + '」，当前选的是「' + (MODE_NAME[chosen] || chosen) + '」'
      }));
    }

    // clip 与 VAE 由后端从底模文件夹解析：表单里不留旧值
    var changes = S.changes || {};
    delete changes.textEncoder;
    delete changes.vaeFile;
    problems.forEach(function (p) {
      D.probeLine.appendChild(el('span', { class: 'probe-problem', text: p }));
    });
  }

  /* ============================================================ 档位（简单 / 高级） */

  function buildTierBar() {
    var bar = el('div', { class: 'tier-bar' });
    var seg = el('div', { class: 'tier-seg', role: 'radiogroup', 'aria-label': '面板档位' });
    seg.appendChild(el('span', { class: 'tier-thumb', 'aria-hidden': 'true' }));
    TIERS.forEach(function (t) {
      var b = el('button', {
        class: 'tier-btn', type: 'button', role: 'radio', 'aria-checked': 'false',
        dataset: { tier: t }, text: TIER_NAME[t]
      });
      b.addEventListener('click', function () { setTier(t); });
      seg.appendChild(b);
    });
    var note = el('p', { class: 'tier-note', id: 'tierNote' });
    bar.appendChild(el('span', { class: 'tier-label', text: '面板档位' }));
    bar.appendChild(seg);
    bar.appendChild(note);
    D.tierBar = bar;
    D.tierSeg = seg;
    D.tierNote = note;
    return bar;
  }

  function paintTier() {
    if (!D.tierSeg) return;
    var slider = isSliderMode();
    if (D.tierBar) D.tierBar.hidden = false;
    if (D.seg) D.seg.hidden = slider;
    var t = ui && TIERS.indexOf(ui.tier) >= 0 ? ui.tier : 'simple';
    D.tierSeg.dataset.tier = t;
    $$('.tier-btn', D.tierSeg).forEach(function (b) {
      var on = b.dataset.tier === t;
      b.setAttribute('aria-checked', on ? 'true' : 'false');
      b.classList.toggle('is-on', on);
    });
    if (D.tierNote) {
      var spec = simpleSpecForMode();
      D.tierNote.textContent = !schemaReady()
        ? '正在读取参数表…'
        : (t === 'simple' && spec
          ? '只留常用的 ' + tierFieldCount(t) + ' 项，其余' + (slider ? '滑块' : '') +
            '参数在高级档里；锁死项和默认值已填好，切换档位不丢值'
          : '全部 ' + tierFieldCount(t) + ' 项参数');
    }
    if (!slider) {
      if (D.weightTitle) D.weightTitle.textContent = t === 'simple' ? '权重格式' : '权重与形态';
      if (D.seg) {
        $$('.seg-btn', D.seg).forEach(function (b) {
          var comfy = b.dataset.mode === 'comfy';
          b.textContent = t === 'simple'
            ? (comfy ? 'C · Comfy 文件夹' : 'P · pipeline 目录')
            : (comfy ? 'Comfy 单文件' : 'pipeline 目录');
        });
      }
    }
  }

  function setTier(next) {
    if (TIERS.indexOf(next) < 0 || next === ui.tier) return;
    ui.tier = next;
    saveUi();
    enforceTier();
    paintTier();
    if (!schemaReady()) return;
    renderToc();
    renderGroups();
    updateCounts();
    syncFireState();
    scheduleSave();
    schedulePreview();
    playTierSwap();
    App.toast(next === 'simple' ? '已切到简单档：只留常用参数' : '已切到高级档：全部参数', '');
  }

  // 换挡动画：档位条不动，下面的卡片依次滑入；系统开了「减少动态效果」就跳过
  function playTierSwap() {
    if (reduced() || !D.main) return;
    var nodes = Array.prototype.slice.call(D.main.children);
    nodes.forEach(function (node, i) {
      if (node === D.tierBar || typeof node.animate !== 'function') return;
      node.animate(
        [
          { opacity: 0, transform: 'translateY(12px) scale(.985)' },
          { opacity: 1, transform: 'translateY(0) scale(1)' }
        ],
        {
          duration: 320,
          delay: Math.min(i, 7) * 36,
          easing: 'cubic-bezier(.2, .8, .2, 1)',
          fill: 'backwards'
        }
      );
    });
  }

  // 简单档的三件事：锁死项、没动过的项落到简单档默认、run 名与导出前缀合一
  function enforceTier() {
    var spec = simpleSpecForMode();
    if (!spec || tier() !== 'simple') return;
    var changes = S.changes;
    Object.keys(spec.locks || {}).forEach(function (k) {
      if (!hasOwn(changes, k) || changes[k] !== spec.locks[k]) App.form.setValue(k, spec.locks[k]);
    });
    Object.keys(spec.defaults || {}).forEach(function (k) {
      if (!hasOwn(changes, k)) App.form.setValue(k, spec.defaults[k]);
    });
    adoptMirror();
  }

  // run 名有值就同步给导出前缀；只有导出前缀有值（高级档里单独填过）时反过来当成 run 名
  function adoptMirror() {
    var pairs = mirrorPairs();
    var changes = S.changes;
    Object.keys(pairs).forEach(function (src) {
      var dst = pairs[src];
      if (!hasOwn(changes, src) && hasOwn(changes, dst) && str(changes[dst]).trim()) {
        App.form.setValue(src, changes[dst]);
      }
      if (hasOwn(changes, src)) changes[dst] = changes[src];
      else delete changes[dst];
    });
  }

  // 用户改了 run 名（或把它恢复默认）时跟着改导出前缀；改导出前缀本身不动 run 名
  function syncMirror(key) {
    var pairs = mirrorPairs();
    if (!hasOwn(pairs, key)) return;
    var dst = pairs[key];
    if (hasOwn(S.changes, key)) S.changes[dst] = S.changes[key];
    else delete S.changes[dst];
  }

  function mirrorPairs() {
    var spec = simpleSpecForMode();
    return (spec && tier() === 'simple' && spec.mirror) || {};
  }

  // 简单档里的字段：按清单收窄选项、换叫法，全部当基础字段（不再折进「高级」）
  function simpleField(key) {
    var f = fieldOf(key);
    if (!f) return null;
    var spec = simpleSpecForMode();
    var out = Object.assign({}, f);
    out.advanced = false;
    if (spec.choices && spec.choices[key]) out.choices = spec.choices[key].slice();
    if (spec.labels && spec.labels[key]) out.label = spec.labels[key];
    if (spec.help && spec.help[key]) out.help = spec.help[key];
    return out;
  }

  // 锁死项：控件只读展示（值由 enforceTier 写）
  function lockRows(box, spec) {
    Object.keys((spec && spec.locks) || {}).forEach(function (k) {
      var row = $('.field[data-key="' + k + '"]', box);
      if (!row) return;
      row.classList.add('is-locked');
      $$('input, select, textarea, button', row).forEach(function (n) { n.disabled = true; });
    });
  }

  function activeGroups() {
    var want = isSliderMode() ? 'slider' : 'lora';
    if (tier() === 'simple') {
      var spec = want === 'slider' ? sliderSimpleSpec() : simpleSpec();
      if (spec) return spec.groups.slice().sort(function (a, b) { return (a.order || 0) - (b.order || 0); });
    }
    return sortedGroups().filter(function (g) { return groupMode(g) === want; });
  }

  function isSimpleField(key) {
    var spec = simpleSpecForMode();
    if (!spec) return false;
    if (key === 'weightMode' || key === 'weights') return true;
    return spec.groups.some(function (g) { return (g.fields || []).indexOf(key) >= 0; });
  }

  function tierFieldCount(t) {
    if (t === 'simple') {
      var spec = simpleSpecForMode();
      if (spec) {
        var n = 2;   // 顶部那张卡里的权重格式与底模路径
        spec.groups.forEach(function (g) { n += (g.fields || []).length; });
        return n;
      }
    }
    var slider = isSliderMode();
    return ((S.schema && S.schema.fields) || []).filter(function (f) {
      return slider ? (f.mode === 'slider' || f.mode === 'both') : f.mode !== 'slider';
    }).length;
  }

  /* ============================================================ 分组渲染 */

  function renderToc() {
    App.clear(D.toc);
    activeGroups().forEach(function (g) {
      var b = el('button', {
        class: 'toc-link', type: 'button', dataset: { goto: g.key }, text: g.name
      });
      D.toc.appendChild(b);
    });
  }

  function sortedGroups() {
    var gs = (S.schema && S.schema.groups) || [];
    return gs.slice().sort(function (a, b) { return (a.order || 0) - (b.order || 0); });
  }

  function renderGroups() {
    var prevFocus = document.activeElement && document.activeElement.id;
    App.clear(D.groups);
    var slider = isSliderMode();
    var simple = tier() === 'simple' && (slider ? !!sliderSimpleSpec() : !!simpleSpec());
    var spec = simple ? (slider ? sliderSimpleSpec() : simpleSpec()) : null;
    var gs = activeGroups();
    gs.forEach(function (g, i) {
      var card = el('section', {
        class: 'card group', id: 'g-' + g.key, dataset: { group: g.key },
        'aria-labelledby': 'g-' + g.key + '-h'
      });
      var head = el('header', { class: 'group-head' });
      head.appendChild(el('h2', { class: 'group-title', id: 'g-' + g.key + '-h', text: g.name }));
      if (g.desc) head.appendChild(el('p', { class: 'group-desc', text: g.desc }));
      head.appendChild(el('span', { class: 'group-count', dataset: { count: g.key } }));
      var fold = el('button', {
        class: 'fold', type: 'button', 'aria-expanded': 'true', 'aria-controls': 'g-' + g.key + '-body',
        'aria-label': '折叠「' + g.name + '」', title: '折叠/展开'
      });
      fold.appendChild(App.svg('<svg width="14" height="14" viewBox="0 0 14 14" fill="none">' +
        '<path d="M3.4 5.4 7 9l3.6-3.6" stroke="currentColor" stroke-width="1.6" ' +
        'stroke-linecap="round" stroke-linejoin="round"/></svg>'));
      head.appendChild(fold);
      var body = el('div', { class: 'group-body', id: 'g-' + g.key + '-body' });
      card.appendChild(head);
      card.appendChild(body);
      D.groups.appendChild(card);

      if (simple) {
        // 简单档：按清单给的顺序渲染，锁死项显示成只读
        var list = (g.fields || []).map(simpleField).filter(Boolean);
        App.form.render(body, S.schema, {
          fields: list,
          reset: i === 0,
          onChange: onFieldChange,
          onRefresh: onFormRefresh
        });
        lockRows(body, spec);
      } else {
        App.form.render(body, S.schema, {
          group: g.key,
          reset: i === 0,
          exclude: (!slider && g.key === 'model')
            ? ['trainMode', 'weightMode', 'weights', 'textEncoder', 'vaeFile'] : null,
          onChange: onFieldChange,
          onRefresh: onFormRefresh
        });
      }

      setFolded(card, fold, !!ui.folded[g.key]);
    });
    restoreFocus(prevFocus);
    syncGroupCounts();
    applySearch(D.search ? D.search.value : '');
  }

  function restoreFocus(id) {
    if (!id) return;
    var node = document.getElementById(id);
    if (node && typeof node.focus === 'function') {
      try { node.focus({ preventScroll: true }); } catch (e) { node.focus(); }
    }
  }

  function syncGroupCounts() {
    if (!D.groups) return;
    $$('.group', D.groups).forEach(function (card) {
      var all = $$('.field', card);
      var visibleCount = 0;
      var changed = 0;
      all.forEach(function (row) {
        if (!row.hidden) visibleCount++;
        if (Object.prototype.hasOwnProperty.call(S.changes, row.dataset.key)) changed++;
      });
      var box = $('.group-count', card);
      if (box) box.textContent = visibleCount + ' 项 · 已改 ' + changed;
      card.classList.toggle('has-change', changed > 0);
    });
  }

  /* ============================================================ 搜索 */

  function applySearch(q) {
    if (!D.groups) return;
    var needle = str(q).trim().toLowerCase();
    var hitTotal = 0;
    $$('.group', D.groups).forEach(function (card) {
      var hits = 0;
      $$('.field', card).forEach(function (row) {
        var f = fieldOf(row.dataset.key);
        var on = App.form.visible(f);
        var hit = true;
        if (needle) {
          var hay = [f ? f.label : '', f ? f.key : '', f ? f.knob : '', f ? f.help : ''].join(' ').toLowerCase();
          hit = hay.indexOf(needle) >= 0;
        }
        var show = on && hit;
        row.hidden = !show;
        row.classList.toggle('is-hit', !!needle && hit);
        if (show) hits++;
      });
      card.hidden = needle ? hits === 0 : false;
      if (needle && hits) {
        card.classList.add('is-open-search');
        var det = $('.adv', card);
        if (det) det.open = true;
      } else {
        card.classList.remove('is-open-search');
      }
      hitTotal += hits;
    });
    syncGroupCounts();
    if (D.searchInfo) {
      var info = needle ? ('命中 ' + hitTotal + ' 项') : '';
      if (needle && !hitTotal && tier() === 'simple') info = '简单档没有这一项（高级档里有）';
      D.searchInfo.textContent = info;
    }
  }

  /* ============================================================ 变更 */

  function onFieldChange(key) {
    if (window.SliderEditor && typeof window.SliderEditor.onFieldChange === 'function') {
      try { window.SliderEditor.onFieldChange(key); } catch (e) {}
    }
    if (key === 'trainMode') {
      paintSliderMode();
      renderToc();
      renderGroups();
      paintWeights();
      updateCounts();
      syncFireState();
      scheduleSave();
      schedulePreview();
      if (window.SliderEditor && typeof window.SliderEditor.sync === 'function') {
        try { window.SliderEditor.sync(); } catch (e) {}
      }
      return;
    }
    syncMirror(key);
    updateCounts();
    syncGroupCounts();
    syncFireState();
    paintWeightsIfNeeded(key);
    scheduleSave();
    schedulePreview();

    if (STACK_KEYS.indexOf(key) >= 0) {
      window.clearTimeout(schemaTimer);
      schemaTimer = window.setTimeout(refetchSchema, 260);
    }
  }

  function paintWeightsIfNeeded(key) {
    if (key === 'weightMode' || key === 'weights') {
      // 换了形态就重探一次：同一路径在不同形态下的结论与建议不一样，缓存不能复用
      probeCache = {};
      paintWeights();
      scheduleProbe();
    }
  }

  function onFormRefresh(key) {
    if (key === 'adv') {
      // 高级折叠开关：记住状态
      $$('.adv', D.groups).forEach(function (det) {
        ui.adv[det.dataset.group || ''] = det.open ? 1 : 0;
      });
      saveUi();
      return;
    }
    enforceTier();
    updateCounts();
    syncGroupCounts();
    syncFireState();
    paintWeights();
    scheduleSave();
    schedulePreview();
    scheduleRefilter();
  }

  // form.refresh() 会把每个字段行的 hidden 按 show_if 重算，搜索过滤会被冲掉；
  // 有搜索词时补一次过滤，否则用户一边打字一边改值就看不见筛选了。
  var refilterTimer = 0;
  function scheduleRefilter() {
    if (!D.search) return;
    var q = str(D.search.value).trim();
    if (!q) return;
    window.clearTimeout(refilterTimer);
    refilterTimer = window.setTimeout(function () { applySearch(q); }, 60);
  }

  function updateCounts() {
    var n = Object.keys(S.changes).length;
    App.setDirty(n);
    if (D.count) {
      var sup = previewState.data && Array.isArray(previewState.data.suppressed)
        ? previewState.data.suppressed.length : 0;
      App.clear(D.count);
      D.count.appendChild(el('span', { text: '已改动 ' }));
      D.count.appendChild(el('b', { text: String(n) }));
      D.count.appendChild(el('span', { text: ' 项' }));
      if (sup) {
        D.count.appendChild(el('span', { class: 'action-sup', text: '另有 ' + sup + ' 项当前不生效' }));
      }
    }
  }

  function scheduleSave() {
    window.clearTimeout(saveTimer);
    saveTimer = window.setTimeout(saveNow, 400);
  }

  function saveNow() {
    if (!schemaReady()) return;
    var values = {};
    Object.keys(S.changes).forEach(function (k) {
      values[k] = { v: S.changes[k], explicit: 1 };
    });
    App.store.set(K_PARAMS, {
      version: 4,
      schema_hash: S.schema.schema_hash || '',
      savedAt: new Date().toISOString(),
      values: values
    });
  }

  /* ============================================================ 预览 */

  function schedulePreview() {
    window.clearTimeout(previewTimer);
    previewTimer = window.setTimeout(function () { runPreview(false); }, 600);
  }

  function runPreview(deep) {
    if (!schemaReady()) return Promise.resolve(null);
    var seq = ++previewSeq;
    previewState.loading = true;
    previewState.deep = !!deep;
    if (D.validateBtn) {
      D.validateBtn.disabled = true;
      D.validateBtn.dataset.busy = '1';
      D.validateBtn.textContent = deep ? '深度校验中…' : '校验中…';
    }
    note(deep ? '正在做深度校验（读磁盘、看显存，慢一点）…' : '正在生成 config.py…', '');
    syncFireState();
    return App.api('/api/preview', {
      method: 'POST',
      timeout: 90000,
      body: { schema_hash: S.schema.schema_hash, changes: S.changes, deep: !!deep }
    }).then(function (d) {
      if (seq !== previewSeq) return null;
      previewState.loading = false;
      if (d && d.ok === false) {
        previewState.data = null;
        previewState.error = str(d.output || d.error) || ('生成失败（' + d.stage + '）');
      } else {
        previewState.data = d || null;
        previewState.error = '';
      }
      S.preview = previewState.data;
      if (D.validateBtn) {
        D.validateBtn.disabled = false;
        delete D.validateBtn.dataset.busy;
        D.validateBtn.textContent = '校验配置';
      }
      paintPreview();
      updateCounts();
      syncFireState();
      return previewState.data;
    }, function (err) {
      if (seq !== previewSeq) return null;
      previewState.loading = false;
      previewState.data = null;
      previewState.error = err.message || '预览失败';
      if (D.validateBtn) {
        D.validateBtn.disabled = false;
        delete D.validateBtn.dataset.busy;
        D.validateBtn.textContent = '校验配置';
      }
      paintPreview();
      syncFireState();
      return null;
    });
  }

  function checks() {
    var d = previewState.data;
    return d && Array.isArray(d.checks) ? d.checks : [];
  }
  function byLevel(level) {
    return checks().filter(function (c) { return c.level === level; });
  }

  function setTab(name) {
    if (['code', 'diff', 'eff'].indexOf(name) < 0) return;
    ui.tabs = name;
    saveUi();
    paintTabs();
  }

  function paintTabs() {
    if (!D.tabs) return;
    $$('.tab', D.tabs).forEach(function (b) {
      var on = b.dataset.tab === ui.tabs;
      b.setAttribute('aria-selected', on ? 'true' : 'false');
      b.classList.toggle('is-on', on);
      b.setAttribute('tabindex', on ? '0' : '-1');
    });
    if (D.code) D.code.hidden = ui.tabs !== 'code';
    if (D.diff) D.diff.hidden = ui.tabs !== 'diff';
    if (D.eff) D.eff.hidden = ui.tabs !== 'eff';
  }

  function paintPreview() {
    paintTabs();
    if (!D.code) return;

    if (previewState.error) {
      App.clear(D.code);
      D.code.appendChild(el('p', { class: 'empty-note is-err', text: previewState.error }));
      App.clear(D.diff);
      D.diff.appendChild(el('p', { class: 'empty-note is-err', text: '拿不到差异清单：' + previewState.error }));
      App.clear(D.eff);
      D.eff.appendChild(el('p', { class: 'empty-note is-err', text: '拿不到生效值：' + previewState.error }));
      paintChecks();
      return;
    }
    if (!previewState.data) {
      var msg = previewState.loading ? '正在生成…' : '还没有预览结果';
      App.clear(D.code);
      D.code.appendChild(el('p', { class: 'empty-note', text: msg }));
      App.clear(D.diff);
      D.diff.appendChild(el('p', { class: 'empty-note', text: msg }));
      App.clear(D.eff);
      D.eff.appendChild(el('p', { class: 'empty-note', text: msg }));
      paintChecks();
      return;
    }

    var d = previewState.data;
    var diffList = Array.isArray(d.diff) ? d.diff : [];
    var lineMap = {};
    diffList.forEach(function (x) {
      var n = Number(x && x.line);
      if (n > 0) lineMap[n] = x;
    });

    /* --- config.py --- */
    App.clear(D.code);
    var text = str(d.config);
    if (!text) {
      D.code.appendChild(el('p', { class: 'empty-note', text: '后端没给出 config.py（零改动时可能为空）' }));
    } else {
      var f1 = App.frag();
      var lines = text.split('\n');
      for (var i = 0; i < lines.length; i++) {
        var n = i + 1;
        var hit = lineMap[n];
        var row = el('div', {
          class: 'cline' + (hit ? ' is-diff' : ''),
          dataset: { line: String(n), field: hit ? hit.field : '' }
        });
        row.appendChild(el('span', { class: 'ln', text: String(n) }));
        row.appendChild(el('span', { class: 'ct', text: lines[i] === '' ? ' ' : lines[i] }));
        if (hit) row.title = str(hit.knob || hit.field) + ' → ' + String(hit.value);
        f1.appendChild(row);
      }
      D.code.appendChild(f1);
    }

    /* --- 仅差异 --- */
    App.clear(D.diff);
    if (!diffList.length) {
      D.diff.appendChild(el('p', {
        class: 'empty-note',
        text: '零改动：所有字段都跟着官方默认，config.py 里不会多写一行'
      }));
    } else {
      var f2 = App.frag();
      f2.appendChild(el('p', { class: 'diff-head', text: '共 ' + diffList.length + ' 项会写进 config.py' }));
      diffList.forEach(function (x) {
        var row = el('button', {
          class: 'diff-row', type: 'button',
          dataset: { diffField: str(x.field), diffLine: String(Number(x.line) || 0) },
          title: '跳到 config.py 第 ' + (x.line || '?') + ' 行'
        });
        row.appendChild(el('span', { class: 'diff-label', text: str(x.label || x.field) }));
        row.appendChild(el('code', { class: 'diff-knob', text: str(x.knob || '') }));
        row.appendChild(el('span', { class: 'diff-arrow', text: '→' }));
        row.appendChild(el('span', { class: 'diff-value', text: App.form.fmtValue(fieldOf(x.field), x.value) }));
        row.appendChild(el('span', { class: 'diff-line', text: 'L' + (x.line || '?') }));
        f2.appendChild(row);
      });
      D.diff.appendChild(f2);
    }

    /* --- 生效值 --- */
    App.clear(D.eff);
    var eff = d.effective || {};
    if (!Object.keys(eff).length) {
      D.eff.appendChild(el('p', { class: 'empty-note', text: '后端没给出生效值' }));
    } else {
      D.eff.appendChild(jsonTree(eff, 0));
      if (d.stack && d.stack.length) {
        var st = el('p', { class: 'eff-stack' });
        st.appendChild(el('span', { text: '层叠顺序：' }));
        st.appendChild(el('code', { text: d.stack.join(' → ') }));
        D.eff.appendChild(st);
      }
    }

    paintChecks();
  }

  function paintChecks() {
    if (!D.checks) return;
    App.clear(D.checks);
    var errs = byLevel('error');
    var warns = byLevel('warn');
    var infos = byLevel('info');
    var d = previewState.data;
    var sup = d && Array.isArray(d.suppressed) ? d.suppressed : [];

    var head = el('div', { class: 'checks-head' });
    head.appendChild(el('b', { text: '校验' }));
    head.appendChild(el('span', {
      class: 'checks-tally',
      text: errs.length + ' error · ' + warns.length + ' warn · ' + infos.length + ' info'
    }));
    D.checks.appendChild(head);

    if (previewState.error) {
      D.checks.appendChild(el('p', { class: 'check-row is-error', text: previewState.error }));
    }
    if (!errs.length && !warns.length && !infos.length && !previewState.error) {
      D.checks.appendChild(el('p', {
        class: 'check-row is-ok',
        text: previewState.loading ? '校验中…' : '没有发现问题'
      }));
    }
    errs.forEach(function (c) { D.checks.appendChild(checkRow('error', c)); });
    warns.forEach(function (c) { D.checks.appendChild(checkRow('warn', c)); });
    infos.forEach(function (c) { D.checks.appendChild(checkRow('info', c)); });

    if (sup.length) {
      var det = el('details', { class: 'checks-sup' });
      det.appendChild(el('summary', { text: '另有 ' + sup.length + ' 项当前不生效，已忽略' }));
      sup.forEach(function (x) {
        det.appendChild(el('p', {
          class: 'check-row is-sup',
          text: str(x.field) + '：' + str(x.text || '') + (x.reason ? '（' + x.reason + '）' : '')
        }));
      });
      D.checks.appendChild(det);
    }
  }

  function checkRow(level, c) {
    var row = el('div', { class: 'check-row is-' + level });
    row.appendChild(el('span', { class: 'check-level', text: level }));
    var box = el('div', { class: 'check-text' });
    box.appendChild(el('p', { text: str(c.text || '') }));
    if (c.fix) box.appendChild(el('p', { class: 'check-fix', text: '改哪里：' + str(c.fix) }));
    if (c.pure === false) box.appendChild(el('p', { class: 'check-pure', text: '（这一条跟本机环境有关）' }));
    row.appendChild(box);
    if (c.field) {
      var b = el('button', {
        class: 'check-goto', type: 'button', text: '定位', dataset: { diffField: str(c.field), diffLine: '0' },
        'aria-label': '定位到 ' + str(c.field)
      });
      row.appendChild(b);
    }
    return row;
  }

  function jsonTree(v, depth) {
    if (v === null) return el('span', { class: 'j-null', text: 'null' });
    if (typeof v === 'boolean') return el('span', { class: 'j-bool', text: v ? 'true' : 'false' });
    if (typeof v === 'number') return el('span', { class: 'j-num', text: String(v) });
    if (typeof v === 'string') {
      return el('span', { class: 'j-str', text: v === '' ? '""' : v });
    }
    var isArr = Array.isArray(v);
    var keys = isArr ? v.map(function (_, i) { return String(i); }) : Object.keys(v);
    if (!keys.length) return el('span', { class: 'j-null', text: isArr ? '[]' : '{}' });
    if (depth >= 6) {
      return el('span', { class: 'j-null', text: isArr ? '[…]' : '{…}' });
    }
    var det = el('details', { class: 'j-node', open: depth < 2 });
    det.appendChild(el('summary', {
      class: 'j-sum',
      text: (isArr ? '[' + keys.length + ']' : '{' + keys.length + '}')
    }));
    var box = el('div', { class: 'j-children' });
    keys.forEach(function (k) {
      var row = el('div', { class: 'j-row' });
      row.appendChild(el('span', { class: 'j-key', text: k }));
      row.appendChild(el('span', { class: 'j-colon', text: ':' }));
      row.appendChild(jsonTree(v[k], depth + 1));
      box.appendChild(row);
    });
    det.appendChild(box);
    return det;
  }

  function scrollToLine(n) {
    if (!D.code || !n) return;
    var row = $('.cline[data-line="' + n + '"]', D.code);
    if (!row) return;
    var top = row.offsetTop - D.code.clientHeight / 2;
    D.code.scrollTo({ top: Math.max(0, top), behavior: reduced() ? 'auto' : 'smooth' });
    flash(row);
  }

  function onDiffClick(ev) {
    var node = ev.target.closest('[data-diff-field]');
    if (!node) return;
    var key = node.dataset.diffField;
    var line = Number(node.dataset.diffLine || 0);
    if (line) {
      setTab('code');
      scrollToLine(line);
    }
    var fieldRow = D.groups ? $('.field[data-key="' + key + '"]', D.groups) : null;
    if (fieldRow) {
      fieldRow.scrollIntoView({ block: 'center', behavior: reduced() ? 'auto' : 'smooth' });
      flash(fieldRow, 'is-flash-field');
      var card = fieldRow.closest('.group');
      if (card && card.classList.contains('is-folded')) {
        var fold = $('.fold', card);
        if (fold) toggleFold(card, fold);
      }
    } else if (tier() === 'simple' && !isSimpleField(key)) {
      App.toast('这一项在简单档不显示，切到高级档能看到；值已保留', 'warn');
    } else {
      App.toast('这个字段当前不显示（被条件隐藏了），值已保留', 'warn');
    }
  }

  /* ============================================================ 点火 */

  function datasetPath() {
    var v = App.form.value('dataset');
    if (typeof v === 'string') return v.trim();
    if (Array.isArray(v)) {
      var a = v[0];
      if (typeof a === 'string') return a.trim();
      if (a && typeof a === 'object' && a.path) return str(a.path).trim();
      return '';
    }
    if (v && typeof v === 'object' && v.path) return str(v.path).trim();
    return '';
  }

  function missingCore() {
    var miss = [];
    if (!str(App.form.value('weights')).trim()) miss.push('底模路径');
    if (!isSliderMode() && !datasetPath()) miss.push('数据集路径');
    return miss;
  }

  function fullParams() {
    var out = {};
    var fields = (S.schema && S.schema.fields) || [];
    fields.forEach(function (f) {
      if (f.type === 'panel') return;
      if (!App.form.visible(f)) return;      // 条件不成立的字段不提交（后端也只会回 suppressed）
      out[f.key] = App.form.value(f.key);
    });
    return out;
  }

  // 缺缓存这类 error 面板自己能补（点「开始训练」会先编一遍），不算拦截项
  function blockingErrors() {
    return byLevel('error').filter(function (c) { return str(c.kind) !== 'cache'; });
  }

  function syncFireState() {
    if (!D.fireBtn) return;
    var miss = missingCore();
    var errs = byLevel('error');
    var blocking = blockingErrors();
    var loading = previewState.loading;
    var noPreview = !previewState.data && !previewState.error;
    // 正在建缓存时这一把点了也只会被判成 busy，不如直接把按钮按住并说清在等什么。
    var cachingJob = null;
    for (var qi = 0; qi < queueItems.length; qi++) {
      if (queueItems[qi] && queueItems[qi].status === 'caching') { cachingJob = queueItems[qi]; break; }
    }

    var disabled = !schemaReady() || loading || miss.length > 0 || blocking.length > 0
      || noPreview || !!previewState.error || !!cachingJob;
    D.fireBtn.disabled = disabled;
    D.fireBtn.textContent = loading ? '校验中…' : (cachingJob ? '缓存中…' : '开始训练');

    var reason = '';
    if (!schemaReady()) reason = '参数表还没读到，稍等';
    else if (loading) reason = '正在校验，等结果回来才能点火';
    else if (miss.length) reason = '还缺：' + miss.join('、');
    else if (blocking.length) reason = '有 ' + blocking.length + ' 条 error 挡着：' + str(blocking[0].text || '')
      + (blocking[0].fix ? '　改哪里：' + str(blocking[0].fix) : '');
    else if (previewState.error) reason = '校验没过：' + previewState.error;
    else if (noPreview) reason = '先点「校验配置」';
    else if (errs.length) {
      // 只剩缓存没建：面板点火时会自己补，这里只提醒一声，不拦
      reason = '数据集还没缓存，点「开始训练」会先编一遍再开跑（' + errs.length + ' 条待补）';
    }
    D.fireBtn.title = reason || '按当前改动生成 config.py 并开跑';
    if (D.queueBtn) {
      D.queueBtn.disabled = !schemaReady() || loading || miss.length > 0;
      D.queueBtn.title = miss.length ? ('还缺：' + miss.join('、')) : '排到队列，一条跑完自动下一条';
    }
    if (!loading) {
      if (cachingJob) {
        // 缓存文案优先于「还缺什么」：此刻唯一该看的就是编到第几条了。
        note(str(cachingJob.note || '正在建缓存') + '　编完会自动开跑，不用再点', 'ok');
      } else {
        note(reason, disabled ? (errs.length ? 'err' : '') : 'ok');
      }
    }
  }

  function onFire() {
    if (!schemaReady()) return;
    var miss = missingCore();
    if (miss.length) {
      note('还缺：' + miss.join('、'), 'err');
      App.toast('先补上' + miss.join('、'), 'warn');
      return;
    }
    var errs = blockingErrors();
    if (errs.length) {
      note('有 error 挡着，先改：' + str(errs[0].fix || errs[0].text), 'err');
      return;
    }
    var warns = byLevel('warn');
    if (warns.length) {
      var box = el('div');
      box.appendChild(el('p', { text: '下面 ' + warns.length + ' 条是提醒，不拦点火：' }));
      var ul = el('ul', { class: 'dlg-list' });
      warns.forEach(function (w) { ul.appendChild(el('li', { text: str(w.text) })); });
      box.appendChild(ul);
      App.confirm({ title: '仍然开始训练？', body: box, ok: '开始训练' }).then(function (ok) {
        if (ok) doFire();
      });
      return;
    }
    doFire();
  }

  // 现在在跑哪个 run：队列里 status=running 的那条，或者刚点火成功的那条。
  function currentRunRel() {
    // 后端说了算：面板重启过、或者这条不是从队列起的，都能认出来。
    var q = S.queue || {};
    if (q.active) return String(q.active);
    var items = q.items || [];
    for (var i = 0; i < items.length; i++) {
      if (items[i].status === 'running' && items[i].rel) return String(items[i].rel);
    }
    return S.firedRel || '';
  }

  function syncStopState() {
    if (!D.stopBtn) return;
    var rel = currentRunRel();
    D.stopBtn.disabled = !rel;
    D.stopBtn.title = rel
      ? '停掉 ' + rel + '（和监控页那个按钮是同一个动作）'
      : '现在没有正在跑的训练';
  }

  function onStop() {
    var rel = currentRunRel();
    App.stopRun(rel, rel).then(function () {
      S.firedRel = '';
      syncStopState();
      loadQueue();
      syncFireState();
    });
  }

  function doFire() {
    S.busy = true;
    if (D.fireBtn) D.fireBtn.disabled = true;
    note('正在点火…', '');
    App.api('/api/train', {
      method: 'POST',
      timeout: 180000,
      body: {
        schema_hash: S.schema.schema_hash,
        changes: App.form.collect(),
        params: fullParams()
      }
    }).then(function (d) {
      S.busy = false;
      syncFireState();
      var data = d || {};
      if (data.ok === false) {
        note('点火失败（' + str(data.stage || '未知阶段') + '）：' + str(data.output || data.error), 'err');
        App.toast('启动失败：' + str(data.stage || ''), 'err');
        return;
      }
      var warn = str(data.warning);
      if (warn) {
        App.toast(warn, 'warn');
      }
      var pending = str(data.note);
      if (pending) {
        // 数据集还没缓存：run 目录建好了但训练没开始，先别跳监控页去看空日志。
        // 要编多少条、大概多久一并报出来 —— 用户知道在等什么就不会再点一次。
        var est = str(data.estimate);
        note(pending + (est ? '　' + est : ''), 'ok');
        App.toast(est ? pending + '：' + est : pending, 'ok');
        if (data.queue) renderQueue(data.queue);
        startQueuePoll();
        return;
      }
      App.toast('已点火：' + str(data.rel || ''), 'ok');
      var rel = str(data.rel);
      S.firedRel = rel;
      syncStopState();
      if (rel) App.go('monitor');        // 先切视图，再补 run 参数
      if (rel) {
        window.setTimeout(function () {
          location.hash = '#/monitor?run=' + encodeURIComponent(rel);
        }, 0);
      }
    }, function (e) {
      S.busy = false;
      syncFireState();
      var extra = e.data && e.data.stage ? '（' + e.data.stage + '）' : '';
      note('点火失败' + extra + '：' + e.message, 'err');
      App.toast('启动失败：' + e.message, 'err');
    });
  }

  function onEnqueue() {
    if (!schemaReady()) return;
    var miss = missingCore();
    if (miss.length) {
      note('还缺：' + miss.join('、'), 'err');
      return;
    }
    note('正在排进队列…', '');
    App.api('/api/queue/add', {
      method: 'POST',
      timeout: 60000,
      body: {
        schema_hash: S.schema.schema_hash,
        changes: App.form.collect(),
        params: fullParams()
      }
    }).then(function (d) {
      var data = d || {};
      if (data.queue) renderQueue(data.queue);
      if (data.ok === false) {
        note('排队失败：' + str(data.output || data.error || '未知原因'), 'err');
        return;
      }
      var items = (data.queue && data.queue.items) || [];
      var mine = null;
      items.forEach(function (x) { if (x.id === data.id) mine = x; });
      var st = mine ? mine.status : 'waiting';
      if (st === 'running') {
        note('队列本来空着，这条直接开跑了', 'ok');
        App.toast('已开跑', 'ok');
      } else if (st === 'caching') {
        note('队列本来空着，这条的数据集还没缓存，先编一遍，编完自动开跑', 'ok');
        App.toast('正在建缓存', 'ok');
      } else if (st === 'failed') {
        note('排进去了，但立刻启动失败 —— 点队列里那条看原因', 'err');
      } else {
        var before = items.filter(function (x) {
          return x.status === 'waiting' && x.id !== data.id;
        }).length;
        note('已排队' + (before ? '，前面还有 ' + before + ' 条' : '，下一条就轮到它'), 'ok');
        App.toast('已加入队列', 'ok');
      }
      loadQueue();
    }, function (e) {
      note('排队失败：' + e.message, 'err');
    });
  }

  /* ============================================================ 队列 */

  var Q_TEXT = {
    waiting: '等待', running: '跑着', caching: '建缓存', done: '完成', failed: '失败', stopped: '已停'
  };

  // 建缓存那几十分钟里没有训练进程，监控页是空的 —— 进度只在这条上。
  // note 形如「缓存 1/1：正在编文本向量 32/293，剩 43:20」，前面的 1/1 是第几个
  // pass，后面的 32/293 才是进度，所以先把 pass 段剥掉再抓数字。
  function renderCacheBar(items) {
    if (!D.cacheBar) return;
    var job = null;
    for (var i = 0; i < items.length; i++) {
      if (items[i] && items[i].status === 'caching') { job = items[i]; break; }
    }
    if (!job) { D.cacheBar.hidden = true; return; }
    var note = str(job.note) || '正在建缓存';
    var rest = note.replace(/^缓存\s*\d+\s*\/\s*\d+\s*[:：]\s*/, '');
    var m = rest.match(/(\d+)\s*\/\s*(\d+)/);
    var done = m ? +m[1] : 0;
    var total = m ? +m[2] : 0;
    var pct = total ? Math.min(100, Math.round(done * 100 / total)) : 6;
    D.cacheBar.hidden = false;
    D.cacheLabel.textContent = '正在建缓存，别重复点';
    D.cacheFill.style.width = Math.max(pct, 2) + '%';
    var eta = (rest.match(/剩\s*([0-9:]+)/) || [])[1] || '';
    D.cacheMeta.textContent = (total ? done + '/' + total + '　' : '') + (eta ? '剩 ' + eta : '') ;
    D.cacheBar.title = note;
  }

  // 有缓存任务在编时按 1.5 秒刷，其余 5 秒 —— 队列行上的百分比是唯一能看到
  // 「到底有没有在干活」的地方，5 秒一跳太像卡死了。
  var QUEUE_POLL_MS = 5000;
  var CACHE_POLL_MS = 1500;
  function startQueuePoll() {
    stopQueuePoll();
    scheduleQueuePoll(0);
  }
  function scheduleQueuePoll(ms) {
    stopQueuePoll();
    queueTimer = window.setTimeout(pollQueue, Math.max(0, ms));
  }
  function pollQueue() {
    queueTimer = 0;
    if (S.view !== 'params' || document.hidden) { scheduleQueuePoll(QUEUE_POLL_MS); return; }
    loadQueue().then(function (snap) {
      var items = (snap && snap.items) || [];
      var busy = false;
      for (var i = 0; i < items.length; i++) {
        if (items[i] && items[i].status === 'caching') { busy = true; break; }
      }
      scheduleQueuePoll(busy ? CACHE_POLL_MS : QUEUE_POLL_MS);
    }, function () { scheduleQueuePoll(QUEUE_POLL_MS); });
  }
  function stopQueuePoll() {
    if (queueTimer) { window.clearTimeout(queueTimer); window.clearInterval(queueTimer); }
    queueTimer = 0;
  }

  function loadQueue() {
    return App.api('/api/queue', { timeout: 15000 }).then(function (d) {
      renderQueue(d || { items: [] });
      return d || { items: [] };
    }).catch(function () {
      // 拉不到就明说，别留一块空白让人以为队列里真有东西
      if (D.queueBody && !$('.queue-row', D.queueBody)) {
        App.clear(D.queueBody);
        D.queueBody.appendChild(el('p', { class: 'empty-inline', text: '读不到队列（后端未就绪）' }));
      }
      return { items: [] };
    });
  }

  function renderQueue(snap) {
    S.queue = snap || { items: [] };
    syncStopState();
    var items = (snap && snap.items) || [];
    queueItems = items;
    renderCacheBar(items);
    syncFireState();
    if (!D.queueBody) return;
    App.clear(D.queueBody);
    if (!items.length) {
      D.queueBody.appendChild(el('p', { class: 'empty-inline', text: '队列是空的。点「加入队列」可以连着排几条。' }));
      return;
    }
    items.forEach(function (it, i) {
      var rel = str(it.rel || '');
      var row = el('div', {
        class: 'queue-row' + (rel ? ' is-link' : ''),
        role: 'listitem',
        dataset: rel ? { id: str(it.id), rel: rel } : { id: str(it.id) },
        title: rel ? '点击打开监控页查看这次训练' : ''
      });
      row.appendChild(el('span', { class: 'q-idx num', text: String(i + 1) }));
      row.appendChild(el('span', {
        class: 'q-status is-' + str(it.status), text: Q_TEXT[it.status] || str(it.status)
      }));
      var rawBody = it.body || {};
      var params = (rawBody.params && typeof rawBody.params === 'object') ? rawBody.params : rawBody;
      var label = str(it.label || '').trim();
      if (!label) {
        var algo = str(params.algo || 'lora');
        var head = algo === 'lokr' ? 'LoKr' : algo.toUpperCase();
        var spec = algo === 'full'
          ? ''
          : (algo === 'lokr' ? 'factor ' + str(params.factor) : 'DIM ' + str(params.dim || 16));
        var dsName = params.dataset ? String(params.dataset).split(/[\\/]/).pop() : '';
        var runName = str(params.runName || it.run || '').trim();
        var parts = [];
        if (runName) parts.push(runName);
        parts.push(spec ? head + ' · ' + spec : head);
        if (params.steps != null) parts.push(str(params.steps) + ' 步');
        if (dsName && dsName !== runName) parts.push(dsName);
        label = parts.join(' · ');
      }
      var noteText = str(it.note || rel || '');
      row.appendChild(el('span', { class: 'q-desc', text: label, title: label }));
      row.appendChild(el('span', { class: 'q-note', text: noteText, title: noteText }));

      var acts = el('div', { class: 'q-acts' });
      var isWait = it.status === 'waiting';
      if (isWait && i > 0 && items[i - 1].status === 'waiting') {
        acts.appendChild(el('button', {
          class: 'icon-btn icon-btn-sm', type: 'button', title: '上移', 'aria-label': '上移',
          dataset: { qact: 'up', id: str(it.id) }
        }, ['↑']));
      }
      if (isWait && i < items.length - 1 && items[i + 1].status === 'waiting') {
        acts.appendChild(el('button', {
          class: 'icon-btn icon-btn-sm', type: 'button', title: '下移', 'aria-label': '下移',
          dataset: { qact: 'down', id: str(it.id) }
        }, ['↓']));
      }
      if (it.status !== 'running' && it.status !== 'caching') {
        acts.appendChild(el('button', {
          class: 'icon-btn icon-btn-sm is-danger', type: 'button', title: '移出队列', 'aria-label': '移出队列',
          dataset: { qact: 'remove', id: str(it.id) }
        }, ['×']));
      }
      row.appendChild(acts);
      D.queueBody.appendChild(row);
    });
  }

  function queueAct(act, id) {
    if (!id) return;
    if (act === 'remove') {
      App.api('/api/queue/remove', { method: 'POST', body: { id: id }, timeout: 20000 })
        .then(function (d) {
          if (d && d.queue) renderQueue(d.queue);
          if (d && d.ok === false) note(str(d.output || '没移出去'), 'err');
        })
        .catch(function (e) { note('移出失败：' + e.message, 'err'); });
      return;
    }
    var delta = act === 'up' ? -1 : 1;
    App.api('/api/queue/move', { method: 'POST', body: { id: id, delta: delta }, timeout: 20000 })
      .then(function (d) {
        if (d && d.queue) renderQueue(d.queue);
        if (d && d.ok === false) note(str(d.output || '没能挪位'), 'err');
      })
      .catch(function (e) { note('挪位失败：' + e.message, 'err'); });
  }

  function clearQueue() {
    App.confirm({
      title: '清掉已结束的队列条目？',
      body: '正在跑的那条不受影响。',
      ok: '清掉'
    }).then(function (ok) {
      if (!ok) return;
      App.api('/api/queue/clear', { method: 'POST', body: {}, timeout: 20000 })
        .then(function (d) {
          if (d && d.queue) renderQueue(d.queue);
          else loadQueue();
          App.toast('已清掉结束的条目', 'ok');
        })
        .catch(function (e) { note('清理失败：' + e.message, 'err'); });
    });
  }

  /* ============================================================ 路径选择 */

  function pickPath(btn) {
    var key = btn.dataset.target;
    var kind = btn.dataset.pick || 'dir';
    if (kind === 'auto') {
      if (key === 'weights') kind = 'dir';
      else {
        var cur = str(App.form.value(key));
        kind = /\.(safetensors|ckpt|pt|bin)$/i.test(cur) ? 'file' : 'dir';
      }
    }
    var f = fieldOf(key);
    var label = f ? f.label : key;
    var initial = str(App.form.value(key));
    btn.disabled = true;
    var body = { kind: kind, title: '选择' + label, initial: initial };
    if (key === 'weights' && str(App.form.value('weightMode')) === 'comfy' && S.schema && S.schema.comfy_root) {
      body.root = S.schema.comfy_root;
    }
    App.api('/api/pick', {
      method: 'POST',
      timeout: 300000,
      body: body
    }).then(function (d) {
      btn.disabled = false;
      var data = d || {};
      if (data.path) {
        App.form.setValue(key, data.path);
        if (key === 'weights') {
          paintWeights();
          scheduleProbe(true);
        }
      } else if (data.available === false) {
        App.toast('这台机器上开不了选择框，请直接把路径粘进来', 'warn');
      }
    }, function (e) {
      btn.disabled = false;
      App.toast('打开选择框失败：' + e.message, 'err');
    });
  }

  /* ============================================================ 方案 */

  function readSchemes() {
    var v = App.store.get(K_SCHEMES, null);
    return v && typeof v === 'object' && !Array.isArray(v) ? v : {};
  }
  function writeSchemes(obj) {
    App.store.set(K_SCHEMES, obj);
  }
  function syncSchemeSelect(keep) {
    if (!D.schemeSel) return;
    var names = Object.keys(readSchemes()).sort();
    App.clear(D.schemeSel);
    D.schemeSel.appendChild(el('option', {
      value: '', text: names.length ? '（当前表单）' : '（还没有存过方案）'
    }));
    names.forEach(function (n) {
      D.schemeSel.appendChild(el('option', { value: n, text: n }));
    });
    if (keep && names.indexOf(keep) >= 0) D.schemeSel.value = keep;
    syncSchemeButtons();
  }
  function syncSchemeButtons() {
    var on = !!(D.schemeSel && D.schemeSel.value);
    if (D.schemeDel) D.schemeDel.disabled = !on;
  }

  function applyParams(params) {
    var keys = (S.schema && S.schema.fields || []).map(function (f) { return f.key; });
    var applied = 0;
    var skipped = [];
    Object.keys(params || {}).forEach(function (k) {
      if (keys.indexOf(k) < 0) { skipped.push(k); return; }
      App.form.setValue(k, params[k]);
      applied++;
    });
    paintSliderMode();
    paintWeights();
    App.form.refresh();
    syncGroupCounts();
    updateCounts();
    syncFireState();
    scheduleSave();
    runPreview(false);
    scheduleProbe(true);
    return { applied: applied, skipped: skipped };
  }

  function onSchemeSave() {
    var input = el('input', {
      class: 'ctl', type: 'text', value: '方案 ' + new Date().toLocaleDateString('zh-CN'),
      'aria-label': '方案名称'
    });
    App.confirm({ title: '保存方案', body: input, ok: '保存' }).then(function (ok) {
      if (!ok) return;
      var name = String(input.value || '').trim();
      if (!name) { App.toast('名字不能为空', 'warn'); return; }
      var all = readSchemes();
      all[name] = App.form.collect();
      writeSchemes(all);
      syncSchemeSelect(name);
      App.toast('已保存方案：' + name, 'ok');
    });
  }

  function onSchemeDel() {
    var name = D.schemeSel ? D.schemeSel.value : '';
    if (!name) return;
    App.confirm({
      title: '删除方案「' + name + '」？',
      body: '只删这份存档，当前表单里的值不动。',
      ok: '删除',
      danger: true
    }).then(function (ok) {
      if (!ok) return;
      var all = readSchemes();
      delete all[name];
      writeSchemes(all);
      syncSchemeSelect('');
      App.toast('已删除方案：' + name, 'ok');
    });
  }

  function onSchemeExport() {
    var name = D.schemeSel ? D.schemeSel.value : '';
    var payload = {
      kind: 'danlu.params',
      version: 1,
      exported_at: new Date().toISOString(),
      name: name,
      params: App.form.collect()
    };
    var blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    var a = el('a', { href: URL.createObjectURL(blob), download: 'danlu-params-' + (name || 'untitled').replace(/[\\/:*?"<>|]+/g, '_') + '.json' });
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(function () { URL.revokeObjectURL(a.href); }, 4000);
    note('已导出 JSON', 'ok');
  }

  function importScheme(file) {
    var reader = new FileReader();
    reader.onload = function () {
      var v = null;
      try { v = JSON.parse(String(reader.result || '')); } catch (e) {
        note('导入失败：不是合法 JSON', 'err');
        return;
      }
      var params = v && v.params && typeof v.params === 'object' ? v.params : v;
      if (!params || typeof params !== 'object') {
        note('导入失败：没找到参数对象', 'err');
        return;
      }
      App.confirm({
        title: '覆盖当前表单？',
        body: '导入会用文件里的值替换当前改动过的项' + (v && v.name ? '（' + v.name + '）' : '') + '。',
        ok: '覆盖导入',
        danger: true
      }).then(function (ok) {
        if (!ok) return;
        var res = applyParams(params);
        App.toast('已导入 ' + res.applied + ' 项' + (res.skipped.length ? '，' + res.skipped.length + ' 项对不上字段' : ''), res.skipped.length ? 'warn' : 'ok');
      });
    };
    reader.onerror = function () { note('导入失败：读文件出错', 'err'); };
    reader.readAsText(file, 'utf-8');
  }

  /* ============================================================ 历史回填 */

  function backfillFrom(rel) {
    if (!rel) return;
    note('正在读取历史参数…', '');
    App.api('/api/history-run?rel=' + encodeURIComponent(rel), { timeout: 30000 }).then(function (d) {
      var data = d || {};
      if (data.error || !data.params) {
        note('回填失败：' + str(data.error || '那条 run 没有参数快照'), 'err');
        return;
      }
      var res = applyParams(data.params);
      App.toast('已回填 ' + res.applied + ' 项（来自 ' + str(data.name || rel) + '）', 'ok');
      note('已回填 ' + res.applied + ' 项；下面「已改动」显示的就是它们', 'ok');
    }).catch(function (e) {
      note('回填失败：' + e.message, 'err');
    });
  }

  /* ============================================================ 离线兜底 */

  function showOffline(err) {
    if (!D.groups) return;
    App.clear(D.groups);
    var card = el('section', { class: 'card offline' });
    card.appendChild(el('h2', { class: 'offline-title', text: '后端未就绪' }));
    card.appendChild(el('p', {
      class: 'offline-text',
      text: '面板连不上训练后端，参数表读不到，所以下面是空的。'
    }));
    card.appendChild(el('p', { class: 'offline-detail', text: str(err && err.message) }));
    var retry = el('button', { class: 'btn btn-primary', type: 'button', text: '重试' });
    retry.addEventListener('click', function () {
      App.clear(D.groups).appendChild(el('p', { class: 'busy-line', text: '正在重试…' }));
      loadSchema().catch(function () {});
    });
    card.appendChild(retry);
    D.groups.appendChild(card);
    if (D.probeLine) {
      D.probeLine.dataset.state = 'err';
      D.probeLine.textContent = '后端未就绪，权重形态无法探测';
    }
    if (D.code) {
      App.clear(D.code);
      D.code.appendChild(el('p', { class: 'empty-note is-err', text: '后端未就绪，暂无 config.py' }));
    }
    syncFireState();
    note('后端未就绪：' + str(err && err.message), 'err');
  }

  /* ============================================================ v3 banner */

  function maybeV3Banner() {
    if (App.store.get(K_V3_BANNER, '') === '1') return;
    var old = null;
    try { old = localStorage.getItem(K_V3); } catch (e) { old = null; }
    if (!old) return;
    var bar = el('div', { class: 'banner', role: 'status' });
    bar.appendChild(el('b', { text: '发现旧版存档（v3）' }));
    bar.appendChild(el('span', {
      text: '旧存档不自动迁移：字段语义变过，硬套会把值填到错的旋钮上。想复用时用下面「方案 → 导入 JSON」，或从「历史」页回填那套参数。'
    }));
    var close = el('button', { class: 'btn btn-sm btn-ghost', type: 'button', text: '知道了' });
    close.addEventListener('click', function () {
      App.store.set(K_V3_BANNER, '1');
      bar.remove();
    });
    bar.appendChild(close);
    D.main.insertBefore(bar, D.main.firstChild);
  }

  /* ============================================================ 挂载 */

  function mount(host, r) {
    loadUi();
    buildSkeleton(host);
    enforceTier();
    paintTier();
    paintSliderMode();
    paintProbeIdle();
    paintPreview();
    syncSchemeSelect();
    maybeV3Banner();
    if (S.schema && S.schema.fields) {
      // 已经取过 schema（切视图回来）：直接复原，不再请求
      renderToc();
      renderGroups();
      paintSliderMode();
      paintWeights();
      updateCounts();
      syncFireState();
    } else {
      loadSchema().catch(function () {});
    }
    startQueuePoll();
    paintTabs();
    var from = r && r.query ? r.query.get('from') : '';
    if (from) { lastFrom = from; backfillFrom(from); }
  }

  App.onRoute(function (r) {
    if (r.view !== 'params') {
      stopQueuePoll();
      return;
    }
    var host = document.getElementById('view');
    if (!host) return;
    if (host.dataset.mounted !== 'params') {
      // 首次进入，或从别的视图切回来（主区 DOM 已被那个视图替换过）
      host.dataset.mounted = 'params';
      mounted = true;
      mount(host, r);
      return;
    }
    var from = r.query.get('from') || '';
    if (from && from !== lastFrom) {
      lastFrom = from;
      backfillFrom(from);
    }
  });

  // 供下一批（监控/历史/输出）复用：把当前栈重取一次默认值
  App.params = {
    loadSchema: loadSchema,
    runPreview: runPreview,
    fullParams: fullParams,
    applyParams: applyParams,
    tier: tier,
    setTier: setTier,
    focusField: function (key) {
      var row = D.groups ? $('.field[data-key="' + key + '"]', D.groups) : null;
      if (!row) {
        if (tier() === 'simple' && !isSimpleField(key)) {
          App.toast('这一项在简单档不显示，切到高级档能看到；值已保留', 'warn');
        }
        return false;
      }
      var card = row.closest('.group');
      if (card && card.classList.contains('is-folded')) {
        var fold = $('.fold', card);
        if (fold) toggleFold(card, fold);
      }
      row.scrollIntoView({ block: 'center', behavior: reduced() ? 'auto' : 'smooth' });
      flash(row, 'is-flash-field');
      return true;
    }
  };
})();
