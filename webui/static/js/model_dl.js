/* Portable package: download the pinned model from inside the panel.
 *
 * Adds one block to the weights card when bootstrap/model_manifest.json is present and
 * the model root is incomplete: a button, a progress line and a cancel. Only appends
 * nodes; existing ids, classes and handlers are untouched.
 */
(function () {
  'use strict';

  var App = window.App;
  if (!App || !App.api || !App.el || !App.onRoute) return;
  var el = App.el;

  var S = { box: null, timer: 0, status: null, busy: false, reprobed: false, probeNode: null, observer: null };

  var CSS = [
    '.model-dl { margin-top: 12px; padding: 10px 12px; border: 1px solid var(--line); border-radius: var(--r-ctl); background: var(--surface-2); }',
    '.model-dl[hidden] { display: none; }',
    '.model-dl-text { margin: 0 0 6px; font-size: 12px; color: var(--text); }',
    '.model-dl-sub { margin: 0 0 8px; font-size: 11.5px; color: var(--muted); font-family: var(--font-mono); word-break: break-all; }',
    '.model-dl-sub.model-dl-error { color: var(--err); }',
    '.model-dl-track { height: 6px; border-radius: 3px; background: var(--line); overflow: hidden; margin-bottom: 10px; }',
    '.model-dl-fill { height: 100%; width: 0; background: var(--accent); transition: width .3s linear; }'
  ].join('\n');

  function style() {
    if (document.getElementById('modelDlStyle')) return;
    var node = document.createElement('style');
    node.id = 'modelDlStyle';
    node.textContent = CSS;
    document.head.appendChild(node);
  }

  function size(bytes) {
    var n = Number(bytes) || 0;
    if (n >= 1073741824) return (n / 1073741824).toFixed(1) + ' GiB';
    return (n / 1048576).toFixed(0) + ' MiB';
  }

  function eta(seconds) {
    var s = Math.max(0, Math.floor(Number(seconds) || 0));
    if (s >= 7 * 86400) return '7 天以上';
    var h = Math.floor(s / 3600);
    var m = Math.floor((s % 3600) / 60);
    var r = s % 60;
    return (h ? h + ':' + (m < 10 ? '0' : '') : '') + m + ':' + (r < 10 ? '0' : '') + r;
  }

  function ensureBox() {
    if (S.box && document.body.contains(S.box)) return S.box;
    var card = document.querySelector('.params .card.weights');
    if (!card) return null;
    style();
    var box = el('div', { class: 'model-dl', id: 'modelDl', hidden: 'hidden' });
    var text = el('p', { class: 'model-dl-text', id: 'modelDlText' });
    var sub = el('p', { class: 'model-dl-sub', id: 'modelDlSub' });
    var track = el('div', { class: 'model-dl-track' }, [el('div', { class: 'model-dl-fill', id: 'modelDlFill' })]);
    var btn = el('button', { class: 'btn btn-primary', type: 'button', id: 'modelDlBtn', text: '下载底模' });
    btn.addEventListener('click', onClick);
    box.appendChild(text);
    box.appendChild(sub);
    box.appendChild(track);
    box.appendChild(btn);
    card.appendChild(box);
    S.box = box;
    return box;
  }

  // The probe line is the authority on "do I already have a model": follow its state.
  function watchProbe() {
    var probe = document.getElementById('probeLine');
    if (probe === S.probeNode) return;
    if (S.observer) { S.observer.disconnect(); S.observer = null; }
    S.probeNode = probe;
    if (!probe || typeof MutationObserver !== 'function') return;
    S.observer = new MutationObserver(function () { paint(S.status); });
    S.observer.observe(probe, { attributes: true, attributeFilter: ['data-state'] });
  }

  function probeOk() {
    var probe = document.getElementById('probeLine');
    return !!probe && probe.dataset.state === 'ok';
  }

  // The weights card re-probes when its path input fires; same value, fresh probe.
  function reprobe() {
    var input = document.getElementById('weightsPath');
    if (input) input.dispatchEvent(new Event('input', { bubbles: true }));
  }

  function paint(st) {
    S.status = st || null;
    var box = ensureBox();
    if (!box) return;
    watchProbe();
    if (!st || !st.available) { box.hidden = true; return; }
    var running = st.state === 'running';
    // a weights path that already probes clean needs no download, wherever it lives
    if (!running && (!st.files_missing || probeOk())) {
      box.hidden = true;
      if (st.files_missing || S.reprobed) return;
      S.reprobed = true;
      // a path that still does not probe clean was not the folder we just filled
      var probe = document.getElementById('probeLine');
      var input = document.getElementById('weightsPath');
      if (input && st.root && probe && probe.dataset.state !== 'ok') input.value = st.root;
      reprobe();
      return;
    }
    box.hidden = false;
    var text = document.getElementById('modelDlText');
    var sub = document.getElementById('modelDlSub');
    var fill = document.getElementById('modelDlFill');
    var btn = document.getElementById('modelDlBtn');
    var pct = st.bytes_total ? Math.min(100, st.bytes_done / st.bytes_total * 100) : 0;
    var missing = '包内目录还缺 ' + st.files_missing + ' / ' + st.files_total + ' 个文件';
    if (running) {
      text.textContent = '正在下载底模：' + size(st.bytes_done) + ' / ' + size(st.bytes_total) +
        '（' + pct.toFixed(1) + '%）';
      sub.textContent = (st.speed ? size(st.speed) + '/s，剩余 ' + eta(st.eta) + '　' : '') + missing;
      sub.className = 'model-dl-sub';
    } else if (st.state === 'error') {
      text.textContent = '下载失败：' + (st.message || '未知错误') + '。已下好的部分会保留，再点一次会接着下。';
      sub.textContent = missing;
      sub.className = 'model-dl-sub model-dl-error';
    } else {
      text.textContent = '包内底模还没下载（' + st.target + '）：' + size(st.bytes_total) +
        '，从 ' + (st.endpoint || 'hf-mirror') + ' 下。';
      sub.textContent = st.state === 'cancelled' ? '已取消，' + missing + '；再点一次会接着下。' : missing;
      sub.className = 'model-dl-sub';
    }
    fill.style.width = pct.toFixed(1) + '%';
    btn.textContent = running ? '取消下载' : '下载底模';
    btn.disabled = !!S.busy;
  }

  function poll() {
    return App.api('/api/model/status', { timeout: 15000 }).then(paint).catch(function () {});
  }

  function schedule() {
    window.clearTimeout(S.timer);
    var running = S.status && S.status.state === 'running';
    S.timer = window.setTimeout(function () { poll().then(schedule); }, running ? 1500 : 8000);
  }

  function onClick() {
    var running = S.status && S.status.state === 'running';
    S.busy = true;
    S.reprobed = false;
    paint(S.status);
    App.api('/api/model/download', {
      method: 'POST',
      timeout: 20000,
      body: { action: running ? 'cancel' : 'start' }
    }).then(function (d) {
      S.busy = false;
      if (d && d.ok === false) App.toast(d.error || '操作没生效', 'warn');
      return poll();
    }).catch(function (e) {
      S.busy = false;
      App.toast('下载请求失败：' + e.message, 'err');
    }).then(function () { paint(S.status); });
  }

  App.onRoute(function (r) {
    if (r.view !== 'params') return;
    S.reprobed = false;
    window.setTimeout(function () { poll().then(schedule); }, 900);
  });
})();
