/* 丹炉 · 滑块样本编辑器
 *
 * 只在参数页的滑块模式下显示：直接新增/删除样本并填写 content / positive / negative，
 * 或导入文本对（JSON / JSONL / 分隔文本行），也可以从图片目录读取（可选）。
 * 保存后写成样本描述 JSON，并把「样本来源」切到自定义、把该 JSON 填进
 * 「自定义描述文件」训练参数。训练目标图仍由冻结底模按描述生成。
 */
(function () {
  'use strict';

  var App = window.App;
  if (!App || !App.form || !App.el) return;

  var el = App.el;
  var S = {
    card: null,
    rowsHost: null,
    dirInput: null,
    importBox: null,
    importInput: null,
    addBtn: null,
    importBtn: null,
    sceneLine: null,
    status: null,
    saveBtn: null,
    items: [],
    scenePath: '',
    loadedDir: '',
    loadedScene: '',
    loadedSaved: false,
    loading: false,
    loadingDir: '',
    loadingSaved: false,
    reqSeq: 0,
    saving: false,
    importing: false,
    error: '',
    dirty: false,
    dirTimer: 0,
    sceneTimer: 0,
    savedGuard: false,
    importTouched: false,
    limit: 500,
    defaultContentInput: null,
    loadError: false,
    failedDir: ''
  };

  function str(v) { return v == null ? '' : String(v); }
  function inParams() {
    return document.documentElement.dataset.view === 'params' && !!document.querySelector('.params');
  }
  function fieldValue(key, fallback) {
    try {
      var v = App.form.value(key);
      return v == null || v === '' ? (fallback || '') : v;
    } catch (e) {
      return fallback || '';
    }
  }
  function sliderMode() { return str(fieldValue('trainMode')) === 'slider'; }
  function workDir() {
    return str(fieldValue('sliderWorkDir', 'datasets/slider')).trim() || 'datasets/slider';
  }
  function currentDir() { return str(fieldValue('sliderImageDir')).trim(); }
  function currentScene() { return str(fieldValue('sliderSceneFile')).trim(); }
  function sceneDefaultPath() {
    var wd = workDir().replace(/[\\/]+$/, '');
    return wd + '/sample_pairs.json';
  }
  function sceneKey() {
    var sc = currentScene();
    if (sc) return sc.replace(/[\\/]+$/, '');
    return sceneDefaultPath();
  }
  function setField(key, val) {
    if (!App.form.setValue) return;
    try { App.form.setValue(key, val); } catch (e) { console.error('[SliderEditor.setField]', e); }
  }
  function setStatus(text, level) {
    if (!S.status) return;
    S.status.textContent = text || '';
    S.status.dataset.level = level || '';
  }
  function normalizeItem(it) {
    var row = it && typeof it === 'object' ? it : {};
    return {
      image: str(row.image),
      path: str(row.path),
      size: Number(row.size) || 0,
      content: str(row.content),
      positive: str(row.positive),
      negative: str(row.negative),
      landscape: !!row.landscape,
      contentDefaulted: !!row.contentDefaulted
    };
  }
  function isTextItem(item) { return !str(item && item.image).trim(); }
  function defaultContentValue() {
    var v = S.defaultContentInput ? str(S.defaultContentInput.value).trim() : '';
    return v || 'detailed illustration, natural lighting';
  }
  function filledCount() {
    return S.items.filter(function (it) {
      return str(it.content).trim() && str(it.positive).trim() && str(it.negative).trim();
    }).length;
  }
  function progressText() {
    return '已填完整 ' + filledCount() + '/' + S.items.length + ' 条';
  }
  function textRowsKey(items) {
    return (items || []).filter(isTextItem).map(function (it) {
      return [str(it.content), str(it.positive), str(it.negative), !!it.landscape].join('\u0001');
    }).join('\u0002');
  }

  function paintSceneLine() {
    if (!S.sceneLine) return;
    var scene = currentScene() || S.scenePath || sceneDefaultPath();
    var text = '保存到的样本描述文件：' + scene;
    if (S.error) text += ' · ' + S.error;
    S.sceneLine.textContent = text;
    S.sceneLine.dataset.state = S.error ? 'err' : '';
  }

  function ensureCard() {
    if (!inParams()) { S.card = null; return null; }
    var main = document.querySelector('.params .params-main');
    if (!main) return null;
    if (!S.card || !document.body.contains(S.card)) {
      buildCard();
      var groups = main.querySelector('#groups');
      if (groups) main.insertBefore(S.card, groups);
      else main.appendChild(S.card);
    }
    S.card.hidden = !sliderMode();
    return S.card;
  }

  function buildCard() {
    var card = el('section', {
      class: 'card slider-pairs', id: 'sliderPairsCard', 'aria-labelledby': 'sliderPairsTitle'
    });
    var head = el('header', { class: 'card-head' });
    head.appendChild(el('h2', { class: 'card-title', id: 'sliderPairsTitle', text: '样本编辑器' }));
    head.appendChild(el('p', {
      class: 'card-desc',
      text: '每条样本填写共同内容 content、正端 positive、负端 negative；训练时冻结底模按这些描述生成正/负目标图。' +
        '可以直接新增样本或导入文本对，也可以从图片目录读取（可选）；保存后自动写入训练参数。'
    }));
    card.appendChild(head);

    var tools = el('div', { class: 'sp-tools' });
    var addBtn = el('button', {
      class: 'btn btn-sm', type: 'button', id: 'spAddBtn', text: '＋ 新增样本'
    });
    addBtn.addEventListener('click', addItem);
    var importBtn = el('button', {
      class: 'btn btn-sm', type: 'button', id: 'spImportBtn', text: '导入文本对…',
      title: '支持 JSON / JSONL，或每行制表符 / || 分隔：positive—negative（两列）或 content—positive—negative（三列）'
    });
    importBtn.addEventListener('click', function () {
      if (S.importInput) S.importInput.click();
    });
    var fileInput = el('input', {
      type: 'file', id: 'spImportInput', accept: '.json,.jsonl,.txt,.tsv', hidden: true,
      'aria-label': '导入文本对文件'
    });
    fileInput.addEventListener('change', importPairsFile);
    tools.appendChild(addBtn);
    tools.appendChild(importBtn);
    tools.appendChild(fileInput);
    card.appendChild(tools);
    card.appendChild(el('p', {
      class: 'sp-tip',
      text: '文本对格式：JSON/JSONL 对象含 content、positive、negative；或文本每行用制表符 / || 分隔两列' +
        '（positive、negative）或三列（content、positive、negative）。两列会自动补下方默认 content，导入后会标出这些行。'
    }));
    var defWrap = el('label', { class: 'sp-default-wrap', for: 'spDefaultContent' });
    defWrap.appendChild(el('span', { class: 'sp-default-label', text: '两列文本对的默认 content' }));
    var defInp = el('input', {
      class: 'ctl', id: 'spDefaultContent', type: 'text', spellcheck: 'false',
      autocomplete: 'off', placeholder: '两列文本对缺少 content 时使用'
    });
    defInp.value = 'detailed illustration, natural lighting';
    defWrap.appendChild(defInp);
    card.appendChild(defWrap);

    var details = el('details', { class: 'sp-import', id: 'spImportBox' });
    details.appendChild(el('summary', { text: '从图片目录导入（可选）' }));
    var bar = el('div', { class: 'sp-bar' });
    bar.appendChild(el('label', { class: 'sp-dir-label', for: 'spDirInput', text: '图片目录' }));
    var inp = el('input', {
      class: 'ctl ctl-path', id: 'spDirInput', type: 'text', spellcheck: 'false',
      autocomplete: 'off', placeholder: '包含图片的文件夹（png / jpg / jpeg / webp）'
    });
    inp.addEventListener('keydown', function (ev) {
      if (ev.key === 'Enter') { ev.preventDefault(); applyDirInput(true); }
    });
    inp.addEventListener('change', function () { applyDirInput(true); });
    var pick = el('button', { class: 'btn btn-pick', type: 'button', id: 'spPickBtn', text: '浏览…' });
    pick.addEventListener('click', pickDir);
    var load = el('button', { class: 'btn', type: 'button', id: 'spLoadBtn', text: '读取图片' });
    load.addEventListener('click', function () { loadDir(); });
    bar.appendChild(inp);
    bar.appendChild(pick);
    bar.appendChild(load);
    details.appendChild(bar);
    details.appendChild(el('p', {
      class: 'sp-import-note',
      text: '导入图片只用于建立条目和对照；训练目标图仍由冻结底模按描述生成。'
    }));
    details.addEventListener('toggle', function () { S.importTouched = true; });
    card.appendChild(details);

    var sceneLine = el('p', { class: 'sp-note', id: 'spSceneLine' });
    card.appendChild(sceneLine);

    var rows = el('div', { class: 'sp-rows', id: 'spRows' });
    card.appendChild(rows);

    var foot = el('div', { class: 'sp-foot' });
    var status = el('span', { class: 'sp-status', id: 'spStatus', role: 'status', 'aria-live': 'polite' });
    var save = el('button', {
      class: 'btn btn-primary', type: 'button', id: 'spSaveBtn',
      text: '保存样本描述并作为训练参数'
    });
    save.addEventListener('click', saveItems);
    foot.appendChild(status);
    foot.appendChild(save);
    card.appendChild(foot);

    S.card = card;
    S.rowsHost = rows;
    S.dirInput = inp;
    S.importBox = details;
    S.importInput = fileInput;
    S.addBtn = addBtn;
    S.importBtn = importBtn;
    S.defaultContentInput = defInp;
    S.sceneLine = sceneLine;
    S.status = status;
    S.saveBtn = save;
    renderRows();
    paintSceneLine();
  }

  function applyDirInput(loadNow) {
    if (!S.dirInput) return;
    var value = S.dirInput.value.trim();
    setField('sliderImageDir', value);
    if (loadNow) loadDir();
  }

  function pickDir() {
    var cur = str(S.dirInput ? S.dirInput.value : currentDir()).trim();
    var btn = document.getElementById('spPickBtn');
    if (btn) btn.disabled = true;
    App.api('/api/pick', {
      method: 'POST', timeout: 300000,
      body: { kind: 'dir', title: '选择数据集图片目录', initial: cur }
    }).then(function (d) {
      if (btn) btn.disabled = false;
      var path = d && d.path ? String(d.path) : '';
      if (!path) return;
      setField('sliderImageDir', path);
      if (S.dirInput) S.dirInput.value = path;
      loadDir();
    }, function (e) {
      if (btn) btn.disabled = false;
      setStatus('浏览失败：' + e.message, 'err');
    });
  }

  function clearedState() {
    S.loadedDir = '';
    S.loadedScene = '';
    S.loadedSaved = false;
  }

  function markLoadError(key, message) {
    S.loading = false;
    S.loadingSaved = false;
    S.error = message || '载入样本失败';
    S.loadError = true;
    S.loadedScene = key;
    S.loadedSaved = true;
    if (S.saveBtn) S.saveBtn.disabled = true;
    renderRows();
    paintSceneLine();
    setStatus('样本文件读取失败，已保留当前列表并禁止保存：' + S.error, 'err');
  }

  function loadSaved() {
    if (!sliderMode()) return;
    var key = sceneKey();
    var seq = ++S.reqSeq;
    S.loading = true;
    S.loadingSaved = true;
    S.loadingDir = '';
    S.error = '';
    if (S.saveBtn) S.saveBtn.disabled = true;
    if (S.rowsHost) renderRows();
    paintSceneLine();
    setStatus('正在载入已有样本…', '');
    var qs = '?scene=' + encodeURIComponent(currentScene()) +
      '&work=' + encodeURIComponent(workDir());
    App.api('/api/slider/scenes' + qs, { timeout: 60000 }).then(function (d) {
      if (seq !== S.reqSeq) return;
      var data = d || {};
      if (!data.ok) {
        markLoadError(key, str(data.error) || '载入样本失败');
        return;
      }
      if (sceneKey() !== key) return;
      S.loading = false;
      S.loadingSaved = false;
      S.loadError = false;
      S.error = '';
      if (S.saveBtn) S.saveBtn.disabled = S.saving;
      S.scenePath = str(data.scene_path);
      S.loadedDir = '';
      S.items = (Array.isArray(data.items) ? data.items : []).map(normalizeItem);
      S.loadedScene = key;
      S.loadedSaved = true;
      S.dirty = false;
      renderRows();
      paintSceneLine();
      if (S.items.length) {
        setStatus('已载入 ' + S.items.length + ' 条已有样本；' + progressText(), '');
      } else {
        setStatus('还没有样本：点「新增样本」直接填写，或点「导入文本对」批量导入', '');
      }
    }, function (e) {
      if (seq !== S.reqSeq) return;
      markLoadError(key, e.message || '载入样本失败');
    });
  }

  function loadDir(force) {
    if (!S.dirInput) return;
    var dir = str(S.dirInput.value || currentDir()).trim();
    if (!dir) {
      S.reqSeq++;
      S.loading = false;
      S.loadingDir = '';
      S.loadingSaved = false;
      S.items = S.items.filter(isTextItem);
      S.loadedDir = '';
      S.loadedScene = sceneKey();
      S.loadedSaved = true;
      if (S.rowsHost) renderRows();
      paintSceneLine();
      setStatus('请选择包含图片的文件夹；也可以直接新增样本或导入文本对', '');
      return;
    }
    if (dir === S.loadedDir && S.items.length) {
      if (!S.dirty) return;
      if (!force) {
        App.confirm({
          title: '重新读取图片目录？',
          body: '当前有未保存的修改。重新读取会保留文字样本，但会用已保存的描述替换图片条目的修改。',
          ok: '重新读取',
          danger: true
        }).then(function (ok) { if (ok) loadDir(true); });
        return;
      }
    }
    var seq = ++S.reqSeq;
    S.failedDir = '';
    S.loading = true;
    S.loadingDir = dir;
    S.loadingSaved = false;
    S.error = '';
    if (dir !== S.loadedDir) {
      S.items = S.items.filter(isTextItem);
      S.loadedDir = '';
      if (S.rowsHost) renderRows();
    }
    setStatus('正在读取图片…', '');
    paintSceneLine();
    var qs = '?dir=' + encodeURIComponent(dir) +
      '&scene=' + encodeURIComponent(currentScene()) +
      '&work=' + encodeURIComponent(workDir());
    App.api('/api/slider/images' + qs, { timeout: 60000 }).then(function (d) {
      if (seq !== S.reqSeq || currentDir() !== dir) return;
      S.loading = false;
      S.loadingDir = '';
      var data = d || {};
      if (!data.ok) {
        S.failedDir = dir;
        var msg = str(data.error) || '读取图片失败';
        if (data.stage === 'samples') {
          markLoadError(sceneKey(), msg);
          S.failedDir = dir;
          return;
        }
        S.error = msg;
        S.loadedDir = '';
        renderRows();
        paintSceneLine();
        setStatus(S.error, 'err');
        return;
      }
      var serverItems = (Array.isArray(data.items) ? data.items : []).map(normalizeItem);
      var currentText = S.items.filter(isTextItem);
      var serverText = serverItems.filter(isTextItem);
      var keepText = currentText.length ? currentText : serverText;
      var textDirty = textRowsKey(keepText) !== textRowsKey(serverText);
      S.items = serverItems.filter(function (it) { return !isTextItem(it); }).concat(keepText);
      S.dirty = textDirty;
      S.scenePath = str(data.scene_path);
      S.loadedDir = dir;
      S.loadedScene = sceneKey();
      S.loadedSaved = true;
      S.loadError = false;
      S.failedDir = '';
      if (S.saveBtn) S.saveBtn.disabled = S.saving;
      renderRows();
      paintSceneLine();
      var imageCount = S.items.length - keepText.length;
      var extra = data.truncated ? '（目录里共 ' + data.total + ' 张，只列出前 ' + imageCount + ' 张）' : '';
      setStatus('共 ' + imageCount + ' 条图片条目' + extra +
        (keepText.length ? '；保留 ' + keepText.length + ' 条文字样本' : '') +
        '；' + progressText() + (data.scene_exists ? '；已载入已有标注' : '；还没有保存过标注'), '');
    }, function (e) {
      if (seq !== S.reqSeq || currentDir() !== dir) return;
      S.loading = false;
      S.loadingDir = '';
      S.failedDir = dir;
      S.error = e.message || '读取图片失败';
      renderRows();
      paintSceneLine();
      setStatus(S.error, 'err');
    });
  }

  function clearItems(message) {
    S.reqSeq++;
    S.loading = false;
    S.loadingDir = '';
    S.loadingSaved = false;
    S.items = [];
    clearedState();
    S.dirty = false;
    S.error = '';
    if (message) setStatus(message, '');
    if (S.rowsHost) renderRows();
    paintSceneLine();
  }

  function addItem() {
    if (S.items.length >= S.limit) {
      setStatus('样本数量已达上限 ' + S.limit + ' 条', 'err');
      return;
    }
    S.items.push(normalizeItem({}));
    S.dirty = true;
    S.loadedSaved = true;
    if (!S.loadedScene) S.loadedScene = sceneKey();
    S.error = '';
    renderRows();
    paintSceneLine();
    setStatus('已新增 1 条样本（' + progressText() + '）', 'warn');
    if (S.rowsHost) {
      var rows = S.rowsHost.querySelectorAll('.sp-row');
      var last = rows[rows.length - 1];
      if (last) {
        if (last.scrollIntoView) last.scrollIntoView({ block: 'nearest' });
        var ta = last.querySelector('textarea[data-field="content"]');
        if (ta) ta.focus();
      }
    }
  }

  function deleteItem(idx) {
    if (idx < 0 || idx >= S.items.length) return;
    S.items.splice(idx, 1);
    S.dirty = true;
    S.loadedSaved = true;
    if (!S.loadedScene) S.loadedScene = sceneKey();
    if (!S.items.length) setStatus('已删除全部样本（尚未保存）', 'warn');
    else setStatus('已删除 1 条（' + progressText() + '）', 'warn');
    renderRows();
  }

  function importPairsFile() {
    if (!S.importInput || !S.importInput.files || !S.importInput.files.length) return;
    var file = S.importInput.files[0];
    S.importInput.value = '';
    if (S.importing) return;
    if (file.size > 8 * 1024 * 1024) {
      setStatus('文件太大（最多 8 MB）', 'err');
      return;
    }
    S.importing = true;
    if (S.importBtn) S.importBtn.disabled = true;
    setStatus('正在读取文本对：' + file.name + ' …', '');
    var reader = new FileReader();
    reader.onerror = function () {
      S.importing = false;
      if (S.importBtn) S.importBtn.disabled = false;
      setStatus('读取文件失败：' + file.name, 'err');
    };
    reader.onload = function () {
      var text = str(reader.result);
      App.api('/api/slider/parse_pairs', {
        method: 'POST', timeout: 60000,
        body: { text: text, filename: file.name, default_content: defaultContentValue() }
      }).then(function (d) {
        S.importing = false;
        if (S.importBtn) S.importBtn.disabled = false;
        var data = d || {};
        if (!data.ok) {
          var err = str(data.error) || '导入失败';
          setStatus(err, 'err');
          App.toast(err, 'err');
          return;
        }
        var defaultIdx = {};
        (Array.isArray(data.defaulted_indices) ? data.defaulted_indices : []).forEach(function (i) {
          defaultIdx[i] = true;
        });
        var rows = (Array.isArray(data.items) ? data.items : []).map(function (it, i) {
          var row = normalizeItem(it);
          if (defaultIdx[i]) row.contentDefaulted = true;
          return row;
        });
        if (!rows.length) {
          setStatus('文件里没有可导入的文本对', 'err');
          return;
        }
        if (S.items.length + rows.length > S.limit) {
          setStatus('导入后超过样本上限 ' + S.limit + ' 条，未导入', 'err');
          return;
        }
        S.items = S.items.concat(rows);
        S.dirty = true;
        S.loadedSaved = true;
        if (!S.loadedScene) S.loadedScene = sceneKey();
        S.error = '';
        renderRows();
        paintSceneLine();
        var usedDefault = Number(data.defaulted || 0);
        var extra = usedDefault > 0
          ? '；其中 ' + usedDefault + ' 条缺少 content，已填默认内容「' +
            str(data.default_content || defaultContentValue()) + '」，已标出可逐条修改'
          : '';
        setStatus('已导入 ' + rows.length + ' 条文本对（' + progressText() + '）' + extra, 'ok');
        App.toast('已导入 ' + rows.length + ' 条文本对', 'ok');
      }, function (e) {
        S.importing = false;
        if (S.importBtn) S.importBtn.disabled = false;
        setStatus('导入失败：' + (e.message || '网络错误'), 'err');
      });
    };
    reader.readAsText(file, 'utf-8');
  }

  function renderRows() {
    if (!S.rowsHost) return;
    App.clear(S.rowsHost);
    if (!S.items.length) {
      var msg = (S.loading || S.loadingSaved) ? '正在读取…'
        : '还没有样本：点「新增样本」直接填写，或点「导入文本对」批量导入。';
      S.rowsHost.appendChild(el('p', { class: 'sp-empty', text: msg }));
      return;
    }
    S.items.forEach(function (item, idx) {
      var row = el('div', { class: 'sp-row', dataset: { index: String(idx) } });
      var media = el('div', { class: 'sp-media' });
      var hasImg = !!item.image && !!item.path;
      if (hasImg) {
        var img = el('img', { class: 'sp-thumb', alt: item.image || '', loading: 'lazy' });
        img.src = '/api/slider/image?path=' + encodeURIComponent(item.path);
        media.appendChild(img);
        media.appendChild(el('span', { class: 'sp-name', text: item.image, title: item.image }));
      } else {
        media.appendChild(el('div', { class: 'sp-index', text: '样本 ' + (idx + 1) }));
        if (item.image) media.appendChild(el('span', { class: 'sp-name', text: item.image, title: item.image }));
      }
      var land = el('label', { class: 'sp-land' });
      var cb = el('input', { type: 'checkbox' });
      cb.checked = !!item.landscape;
      cb.addEventListener('change', function () {
        item.landscape = cb.checked;
        S.dirty = true;
        setStatus('有未保存的修改（' + progressText() + '）', 'warn');
      });
      land.appendChild(cb);
      land.appendChild(el('span', { text: '横版目标图' }));
      media.appendChild(land);
      var del = el('button', {
        class: 'btn btn-sm btn-ghost sp-del', type: 'button', text: '删除', title: '删除这条样本'
      });
      del.addEventListener('click', function () { deleteItem(idx); });
      media.appendChild(del);
      row.appendChild(media);

      var fields = el('div', { class: 'sp-fields' });
      [['content', 'content（共同内容）', '共同内容：画风、构图、主体、服装、背景、光线；不要写目标概念词'],
       ['positive', 'positive（正端）', '正端完整描述（如：年轻 / 开心 / 磨皮 / 有丝袜）'],
       ['negative', 'negative（负端）', '负端完整描述（如：年长 / 难过 / 油皮 / 无丝袜）']
      ].forEach(function (spec) {
        var key = spec[0];
        var wrap = el('label', { class: 'sp-field' });
        var label = el('span', { class: 'sp-field-label', text: spec[1] });
        wrap.appendChild(label);
        var defTag = null;
        if (key === 'content' && item.contentDefaulted) {
          defTag = el('span', { class: 'sp-default-tag', text: '通用 content，请按该条样本修改' });
          label.appendChild(defTag);
        }
        var ta = el('textarea', {
          class: 'ctl ctl-area', rows: '2', spellcheck: 'false',
          placeholder: spec[2], dataset: { field: key }
        });
        ta.value = str(item[key]);
        ta.addEventListener('input', function () {
          item[key] = ta.value;
          S.dirty = true;
          if (key === 'content' && item.contentDefaulted) {
            item.contentDefaulted = false;
            if (defTag && defTag.parentNode) defTag.parentNode.removeChild(defTag);
            defTag = null;
          }
          if (S.error && !S.loadError) {
            S.error = '';
            paintSceneLine();
          }
          setStatus('有未保存的修改（' + progressText() + '）', 'warn');
        });
        wrap.appendChild(ta);
        fields.appendChild(wrap);
      });
      row.appendChild(fields);
      S.rowsHost.appendChild(row);
    });
  }

  function collectItems() {
    return S.items.map(function (item) {
      return {
        image: str(item.image),
        content: str(item.content).trim(),
        positive: str(item.positive).trim(),
        negative: str(item.negative).trim(),
        landscape: !!item.landscape
      };
    });
  }

  function saveItems() {
    if (S.saving) return;
    if (S.loadError) {
      setStatus('样本文件读取失败，已禁止保存；请修复文件或换一个有效的描述文件', 'err');
      App.toast('当前样本文件损坏，已禁止保存', 'err');
      return;
    }
    if (!S.items.length) {
      setStatus('还没有可保存的样本：先点「新增样本」或「导入文本对」', 'err');
      App.toast('先添加样本', 'warn');
      return;
    }
    var payload = collectItems();
    var bad = null;
    for (var i = 0; i < payload.length; i++) {
      var p = payload[i];
      if (!p.content || !p.positive || !p.negative) { bad = i; break; }
    }
    if (bad != null) {
      var name = payload[bad].image || ('#' + (bad + 1));
      setStatus('第 ' + (bad + 1) + ' 条（' + name + '）还缺 content / positive / negative', 'err');
      App.toast('还有描述没填完：' + name, 'warn');
      var row = S.rowsHost ? S.rowsHost.querySelector('.sp-row[data-index="' + bad + '"]') : null;
      if (row) {
        var missing = ['content', 'positive', 'negative'].find(function (key) {
          return !str(payload[bad][key]).trim();
        });
        var target = row.querySelector('textarea[data-field="' + missing + '"]');
        if (target) {
          row.scrollIntoView({ block: 'center', behavior: 'smooth' });
          target.focus();
        }
      }
      return;
    }
    S.saving = true;
    if (S.saveBtn) S.saveBtn.disabled = true;
    setStatus('正在保存样本描述…', '');
    App.api('/api/slider/scenes', {
      method: 'POST', timeout: 60000,
      body: { work_dir: workDir(), path: currentScene(), items: payload }
    }).then(function (d) {
      S.saving = false;
      if (S.saveBtn) S.saveBtn.disabled = S.loadError;
      var data = d || {};
      if (!data.ok) {
        S.error = str(data.error) || '保存失败';
        paintSceneLine();
        setStatus(S.error, 'err');
        App.toast(S.error, 'err');
        return;
      }
      S.error = '';
      S.loadError = false;
      S.failedDir = '';
      S.scenePath = str(data.path);
      S.dirty = false;
      S.loadedSaved = true;
      S.loadedScene = sceneKey();
      S.savedGuard = true;
      try {
        setField('sliderSceneFile', S.scenePath);
        if (str(fieldValue('sliderDataMode')) !== 'custom') setField('sliderDataMode', 'custom');
      } finally {
        S.savedGuard = false;
      }
      S.loadedScene = sceneKey();
      paintSceneLine();
      setStatus('已保存 ' + (data.count || payload.length) + ' 条样本 → ' + S.scenePath +
        '；训练参数已设为「自定义样本描述」', 'ok');
      App.toast('已保存 ' + (data.count || payload.length) + ' 条样本，并写入训练参数', 'ok');
    }, function (e) {
      S.saving = false;
      if (S.saveBtn) S.saveBtn.disabled = S.loadError;
      S.error = e.message || '保存失败';
      paintSceneLine();
      setStatus(S.error, 'err');
      App.toast(S.error, 'err');
    });
  }

  function scheduleSceneReload() {
    S.reqSeq++;
    S.loading = false;
    S.loadingDir = '';
    S.loadingSaved = false;
    S.failedDir = '';
    S.scenePath = '';
    S.dirty = false;
    if (!S.loadError) S.error = '';
    paintSceneLine();
    setStatus('样本文件已变化，正在载入…', '');
    window.clearTimeout(S.sceneTimer);
    S.sceneTimer = window.setTimeout(function () {
      if (!sliderMode() || S.dirty) return;
      if (currentDir()) {
        if (currentDir() !== S.loadedDir && currentDir() !== S.loadingDir) loadDir();
      } else {
        loadSaved();
      }
    }, 250);
  }

  function onFieldChange(key) {
    if (!inParams()) return;
    if (key === 'trainMode') {
      var card = ensureCard();
      if (card && !card.hidden) window.setTimeout(sync, 60);
      return;
    }
    if (key === 'sliderImageDir') {
      var dir = currentDir();
      if (S.importBox && dir && !S.importTouched) S.importBox.open = true;
      if (S.dirInput && document.activeElement !== S.dirInput && S.dirInput.value.trim() !== dir) {
        S.dirInput.value = dir;
      }
      window.clearTimeout(S.dirTimer);
      if (!dir) {
        S.reqSeq++;
        S.loading = false;
        S.loadingDir = '';
        S.loadingSaved = false;
        S.failedDir = '';
        S.items = S.items.filter(isTextItem);
        S.loadedDir = '';
        S.loadedScene = sceneKey();
        S.loadedSaved = true;
        if (!S.loadError) S.error = '';
        renderRows();
        paintSceneLine();
        if (S.loadError) {
          setStatus('样本文件读取失败，已保留当前列表并禁止保存：' + S.error, 'err');
        } else {
          setStatus(S.items.length
            ? '已清除图片目录；保留 ' + S.items.length + ' 条文字样本'
            : '已清除图片目录；可以直接新增样本或导入文本对', '');
        }
        return;
      }
      if (dir !== S.loadedDir && dir !== S.loadingDir) {
        S.reqSeq++;
        S.loading = false;
        S.loadingDir = '';
        S.loadingSaved = false;
        S.failedDir = '';
        S.items = S.items.filter(isTextItem);
        S.loadedDir = '';
        S.loadedScene = sceneKey();
        S.loadedSaved = true;
        if (!S.loadError) S.error = '';
        if (S.rowsHost) renderRows();
        paintSceneLine();
        setStatus('路径已变化，正在读取新目录' +
          (S.items.length ? '（保留 ' + S.items.length + ' 条文字样本）' : '') + '…', '');
      }
      S.dirTimer = window.setTimeout(function () {
        if (sliderMode() && currentDir() === dir && dir !== S.loadedDir && dir !== S.loadingDir) loadDir();
      }, 700);
      return;
    }
    if (key === 'sliderSceneFile' || key === 'sliderWorkDir') {
      paintSceneLine();
      if (S.savedGuard) return;
      if (sliderMode() && sceneKey() !== S.loadedScene && !S.dirty) scheduleSceneReload();
    }
  }

  function sync() {
    var card = ensureCard();
    if (!card || card.hidden) return;
    var dir = currentDir();
    if (S.dirInput && document.activeElement !== S.dirInput && S.dirInput.value.trim() !== dir) {
      S.dirInput.value = dir;
    }
    if (S.importBox && dir && !S.importTouched && !S.importBox.open) S.importBox.open = true;
    paintSceneLine();
    if (S.loading || S.loadingSaved || S.loadingDir) return;
    if (dir) {
      if (S.loadedDir !== dir && S.failedDir !== dir) loadDir();
      return;
    }
    if (S.dirty) return;
    var key = sceneKey();
    if (!S.loadedDir && !(S.loadError && S.loadedScene === key) &&
        (S.loadedScene !== key || !S.loadedSaved)) {
      if (S.loadedSaved && S.items.length && S.loadedScene !== key) {
        scheduleSceneReload();
      } else if (!S.loadedSaved || S.loadedScene !== key) {
        loadSaved();
      }
    }
  }

  window.SliderEditor = {
    sync: sync,
    onFieldChange: onFieldChange,
    reload: function () { if (currentDir()) loadDir(); else loadSaved(); }
  };

  if (App.onRoute) {
    App.onRoute(function (r) {
      if (r.view === 'params') window.setTimeout(sync, 120);
    });
  }
  window.setInterval(sync, 700);
  window.setTimeout(sync, 400);
})();
