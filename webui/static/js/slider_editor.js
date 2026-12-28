/* 丹炉 · 滑块样本对编辑器
 *
 * 只在参数页的滑块模式下显示：选择一个图片目录，列出每张图片，
 * 为每张图填写 content / positive / negative；保存后写成样本描述 JSON，
 * 并把「样本来源」切到自定义、把该 JSON 填进「自定义描述文件」训练参数。
 * 训练目标图仍由冻结底模按描述生成；导入的图片用于建立条目与对照。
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
    sceneLine: null,
    status: null,
    saveBtn: null,
    items: [],
    scenePath: '',
    loadedDir: '',
    loadedScene: '',
    loading: false,
    loadingDir: '',
    reqSeq: 0,
    saving: false,
    error: '',
    dirty: false,
    dirTimer: 0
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
  function setField(key, val) {
    if (!App.form.setValue) return;
    try { App.form.setValue(key, val); } catch (e) { console.error('[SliderEditor.setField]', e); }
  }
  function setStatus(text, level) {
    if (!S.status) return;
    S.status.textContent = text || '';
    S.status.dataset.level = level || '';
  }
  function filledCount() {
    return S.items.filter(function (it) {
      return str(it.content).trim() && str(it.positive).trim() && str(it.negative).trim();
    }).length;
  }
  function progressText() {
    return '已填完整 ' + filledCount() + '/' + S.items.length + ' 张';
  }

  function sceneDefaultPath() {
    var wd = workDir().replace(/[\\/]+$/, '');
    return wd + '/sample_pairs.json';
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
    head.appendChild(el('h2', { class: 'card-title', id: 'sliderPairsTitle', text: '样本对编辑器' }));
    head.appendChild(el('p', {
      class: 'card-desc',
      text: '选图片目录 → 给每张图填写 content（共同内容）、positive（正端）、negative（负端）→ ' +
        '保存后自动写成样本描述文件并填进训练参数「自定义描述文件」。训练时冻结底模按这些描述生成正/负目标图；' +
        '导入的图片用于建立条目与对照。'
    }));
    card.appendChild(head);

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
    card.appendChild(bar);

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

  function clearItems(message) {
    S.items = [];
    S.loadedDir = '';
    S.loadedScene = '';
    S.dirty = false;
    S.error = '';
    if (message) setStatus(message, '');
    if (S.rowsHost) renderRows();
    paintSceneLine();
  }

  function loadDir() {
    if (!S.dirInput) return;
    var dir = str(S.dirInput.value || currentDir()).trim();
    if (!dir) {
      S.reqSeq++;
      S.loading = false;
      S.loadingDir = '';
      clearItems('请先选择包含图片的文件夹');
      if (S.status) S.status.dataset.level = 'err';
      return;
    }
    if (dir === S.loadedDir && !S.dirty && S.items.length) {
      return;
    }
    var seq = ++S.reqSeq;
    S.loading = true;
    S.loadingDir = dir;
    S.error = '';
    if (dir !== S.loadedDir) {
      S.items = [];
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
        S.error = str(data.error) || '读取图片失败';
        S.items = [];
        S.loadedDir = '';
        renderRows();
        paintSceneLine();
        setStatus(S.error, 'err');
        return;
      }
      S.loadedDir = dir;
      S.loadedScene = currentScene();
      S.scenePath = str(data.scene_path);
      S.items = Array.isArray(data.items) ? data.items : [];
      S.dirty = false;
      renderRows();
      paintSceneLine();
      var extra = data.truncated ? '（目录里共 ' + data.total + ' 张，只列出前 ' + S.items.length + ' 张）' : '';
      setStatus('共 ' + S.items.length + ' 张图片' + extra + '；' + progressText() +
        (data.scene_exists ? '；已载入已有标注' : '；还没有保存过标注'), '');
    }, function (e) {
      if (seq !== S.reqSeq || currentDir() !== dir) return;
      S.loading = false;
      S.loadingDir = '';
      S.error = e.message || '读取图片失败';
      S.items = [];
      S.loadedDir = '';
      renderRows();
      paintSceneLine();
      setStatus(S.error, 'err');
    });
  }

  function renderRows() {
    if (!S.rowsHost) return;
    App.clear(S.rowsHost);
    if (!S.items.length) {
      var msg = S.loading ? '正在读取图片…' : (str(S.dirInput && S.dirInput.value).trim()
        ? '点「读取图片」列出目录里的图片'
        : '先选择数据集图片目录，再点「读取图片」');
      S.rowsHost.appendChild(el('p', { class: 'sp-empty', text: msg }));
      return;
    }
    S.items.forEach(function (item, idx) {
      var row = el('div', { class: 'sp-row', dataset: { index: String(idx) } });
      var media = el('div', { class: 'sp-media' });
      var img = el('img', {
        class: 'sp-thumb', alt: item.image || '', loading: 'lazy'
      });
      var srcPath = item.path || (currentDir().replace(/[\\/]+$/, '') + '/' + item.image);
      img.src = '/api/slider/image?path=' + encodeURIComponent(srcPath);
      media.appendChild(img);
      media.appendChild(el('span', { class: 'sp-name', text: item.image || ('#' + (idx + 1)), title: item.image || '' }));
      var land = el('label', { class: 'sp-land' });
      var cb = el('input', { type: 'checkbox' });
      cb.checked = !!item.landscape;
      cb.addEventListener('change', function () {
        item.landscape = cb.checked;
        S.dirty = true;
      });
      land.appendChild(cb);
      land.appendChild(el('span', { text: '横版目标图' }));
      media.appendChild(land);
      row.appendChild(media);

      var fields = el('div', { class: 'sp-fields' });
      [['content', 'content（共同内容）', '共同内容：画风、构图、主体、服装、背景、光线；不要写目标概念词'],
       ['positive', 'positive（正端）', '正端完整描述（如：年轻 / 开心 / 磨皮 / 有丝袜）'],
       ['negative', 'negative（负端）', '负端完整描述（如：年长 / 难过 / 油皮 / 无丝袜）']
      ].forEach(function (spec) {
        var key = spec[0];
        var wrap = el('label', { class: 'sp-field' });
        wrap.appendChild(el('span', { class: 'sp-field-label', text: spec[1] }));
        var ta = el('textarea', {
          class: 'ctl ctl-area', rows: '2', spellcheck: 'false',
          placeholder: spec[2], dataset: { field: key }
        });
        ta.value = str(item[key]);
        ta.addEventListener('input', function () {
          item[key] = ta.value;
          S.dirty = true;
          if (S.error) {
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
    if (!S.items.length) {
      setStatus('还没有可保存的条目：先选图片目录并点「读取图片」', 'err');
      App.toast('先读取图片目录', 'warn');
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
      setStatus('第 ' + (bad + 1) + ' 张（' + name + '）还缺 content / positive / negative', 'err');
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
      if (S.saveBtn) S.saveBtn.disabled = false;
      var data = d || {};
      if (!data.ok) {
        S.error = str(data.error) || '保存失败';
        paintSceneLine();
        setStatus(S.error, 'err');
        App.toast(S.error, 'err');
        return;
      }
      S.error = '';
      S.scenePath = str(data.path);
      S.dirty = false;
      setField('sliderSceneFile', S.scenePath);
      if (str(fieldValue('sliderDataMode')) !== 'custom') setField('sliderDataMode', 'custom');
      paintSceneLine();
      setStatus('已保存 ' + (data.count || payload.length) + ' 组样本对 → ' + S.scenePath +
        '；训练参数已设为「自定义样本描述」', 'ok');
      App.toast('已保存 ' + (data.count || payload.length) + ' 组样本对，并写入训练参数', 'ok');
    }, function (e) {
      S.saving = false;
      if (S.saveBtn) S.saveBtn.disabled = false;
      S.error = e.message || '保存失败';
      paintSceneLine();
      setStatus(S.error, 'err');
      App.toast(S.error, 'err');
    });
  }

  function onFieldChange(key) {
    if (!inParams()) return;
    if (key === 'trainMode') {
      var card = ensureCard();
      if (card && !card.hidden) {
        var nowDir = currentDir();
        if (!nowDir) {
          if (S.items.length || S.loadedDir || S.loading) {
            S.reqSeq++;
            S.loading = false;
            S.loadingDir = '';
            clearItems('请先选择包含图片的文件夹');
          }
        } else if (nowDir !== S.loadedDir && nowDir !== S.loadingDir) {
          S.reqSeq++;
          S.loading = false;
          S.loadingDir = '';
          S.items = [];
          S.loadedDir = '';
          S.dirty = false;
          S.error = '';
          if (S.rowsHost) renderRows();
          paintSceneLine();
          window.clearTimeout(S.dirTimer);
          S.dirTimer = window.setTimeout(loadDir, 80);
        }
      }
      return;
    }
    if (key === 'sliderImageDir') {
      var dir = currentDir();
      if (S.dirInput && document.activeElement !== S.dirInput && S.dirInput.value.trim() !== dir) {
        S.dirInput.value = dir;
      }
      window.clearTimeout(S.dirTimer);
      if (!dir) {
        S.reqSeq++;
        S.loading = false;
        S.loadingDir = '';
        clearItems('请先选择包含图片的文件夹');
        if (S.status) S.status.dataset.level = 'err';
        return;
      }
      if (dir !== S.loadedDir && dir !== S.loadingDir) {
        S.reqSeq++;
        S.loading = false;
        S.loadingDir = '';
        S.items = [];
        S.loadedDir = '';
        S.dirty = false;
        S.error = '';
        if (S.rowsHost) renderRows();
        paintSceneLine();
        setStatus('路径已变化，正在读取新目录…', '');
      }
      S.dirTimer = window.setTimeout(function () {
        if (sliderMode() && currentDir() && currentDir() !== S.loadedDir && currentDir() !== S.loadingDir) {
          loadDir();
        }
      }, 700);
      return;
    }
    if (key === 'sliderSceneFile' || key === 'sliderWorkDir') {
      paintSceneLine();
    }
  }

  function sync() {
    var card = ensureCard();
    if (!card || card.hidden) return;
    var dir = currentDir();
    if (S.dirInput && document.activeElement !== S.dirInput && S.dirInput.value.trim() !== dir) {
      S.dirInput.value = dir;
    }
    paintSceneLine();
    if (S.dirInput && !S.dirInput.placeholder) S.dirInput.placeholder = '包含图片的文件夹（png / jpg / jpeg / webp）';
  }

  window.SliderEditor = {
    sync: sync,
    onFieldChange: onFieldChange,
    reload: loadDir
  };

  if (App.onRoute) {
    App.onRoute(function (r) {
      if (r.view === 'params') window.setTimeout(sync, 120);
    });
  }
  window.setInterval(sync, 700);
  window.setTimeout(sync, 400);
})();
