/* 丹炉 · 更新视图 */
(function () {
  'use strict';

  var App = window.App;
  if (!App) return;
  var el = App.el;
  var S = { data: null, loading: false, applying: false, notice: null, serial: 0 };
  var $ = function (id) { return document.getElementById(id); };

  function make(tag, cls, text) {
    var out = el(tag, cls ? { class: cls } : {});
    if (text != null) out.textContent = String(text);
    return out;
  }

  function setText(id, value) {
    var out = $(id);
    if (out) out.textContent = value == null || value === '' ? '—' : String(value);
  }

  function prettyDate(value) {
    if (!value) return '—';
    var date = new Date(value);
    if (isNaN(date.getTime())) return String(value);
    return date.toLocaleString();
  }

  function statusOf(data) {
    if (!data) return { text: S.loading ? '正在读取' : '未读取', kind: 'muted' };
    if (data.error) return { text: '检查遇到问题', kind: 'warn' };
    if (data.mode === 'source') {
      if (!data.checked) return { text: '尚未检查远端', kind: 'muted' };
      if (data.remote_short) return { text: 'M8 最新 · ' + data.remote_short, kind: 'ok' };
      if (data.commit_error) return { text: '提交记录暂不可用', kind: 'warn' };
      return { text: '已检查 M8', kind: 'ok' };
    }
    if (data.dirty_files && data.dirty_files.length) return { text: '本地有改动', kind: 'warn' };
    if (!data.checked) return { text: '尚未检查远端', kind: 'muted' };
    if (data.has_update) return { text: '有更新 · ' + ((data.pending_files || []).length || data.behind || '若干') + ' 项', kind: 'accent' };
    return { text: '已是最新', kind: 'ok' };
  }

  function renderMeta() {
    var data = S.data;
    var badge = $('updBadge');
    if (!badge) return;
    var status = statusOf(data);
    badge.className = 'upd-badge is-' + status.kind;
    badge.textContent = status.text;
    setText('updMode', data ? (data.mode === 'source'
      ? '源码工作区 · 跟踪 M8'
      : (data.mode === 'git' ? 'Git 仓库' : '便携包')) : '—');
    var isSource = !!(data && data.mode === 'source');
    setText('updPendingTitle', isSource ? 'M8 最近提交' : '待拉取变更');
    setText('updPendingDesc', isSource
      ? '源码工作区只读跟踪 M8 仓库的发布信息，不比对或覆盖本地源码。'
      : '远端提交记录与本次涉及的文件。');
    setText('updRepo', data ? (data.repo_url || data.repo || '—') : '—');
    setText('updBranch', data ? (data.branch || '—') : '—');
    setText('updCommit', data ? (data.local_short || data.local_commit || '未知') : '—');
    setText('updBuilt', data ? prettyDate(data.built_at) : '—');

    var repo = $('updRepo');
    if (repo && data && /^https:\/\/github\.com\/[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+\/?$/.test(String(data.repo_url || ''))) {
      var link = make('a', 'upd-link', data.repo_url);
      link.href = data.repo_url;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      App.clear(repo);
      repo.appendChild(link);
    }

    var check = $('updCheck');
    if (check) check.disabled = S.loading || S.applying;
    var apply = $('updApply');
    if (apply) {
      apply.disabled = S.applying || !data || isSource || !data.can_apply || (data.checked && !data.has_update);
      apply.textContent = S.applying ? '正在拉取同步…' : (isSource ? '源码工作区 · 仅跟踪 M8' : '一键拉取同步');
      apply.title = isSource
        ? '源码工作区只跟踪 M8 仓库的发布，不会覆盖本地源码'
        : (data && data.dirty_files && data.dirty_files.length
          ? 'Git 工作区有本地修改，先提交或保存后再同步'
          : '拉取并应用可用更新');
    }
    var notice = $('updNotice');
    if (notice) {
      notice.hidden = !S.notice;
      notice.className = 'upd-notice' + (S.notice && S.notice.kind ? ' is-' + S.notice.kind : '');
      notice.textContent = S.notice ? S.notice.text : '';
    }
    var error = $('updError');
    if (error) {
      error.hidden = !data || !data.error;
      error.textContent = data && data.error ? data.error : '';
    }
  }

  function fmtCommit(commit) {
    var bits = [];
    if (commit.short) bits.push(commit.short);
    if (commit.message) bits.push(commit.message);
    if (commit.author) bits.push(commit.author);
    if (commit.date) bits.push(prettyDate(commit.date));
    return bits.join(' · ') || '未命名提交';
  }

  function renderRows() {
    var data = S.data || {};
    var commits = $('updPendingCommits');
    var files = $('updPendingFiles');
    if (!commits || !files) return;
    App.clear(commits);
    App.clear(files);

    if (!data.checked) {
      commits.appendChild(make('p', 'upd-empty', '点击「检查更新」读取远端提交记录。'));
      files.appendChild(make('p', 'upd-empty', '检查后会列出新增、修改和删除的文件。'));
      return;
    }

    var isSource = data.mode === 'source';
    var pendingCommits = Array.isArray(data.pending_commits) ? data.pending_commits : [];
    if (!pendingCommits.length && data.commit_error) {
      commits.appendChild(make('p', 'upd-empty', '提交记录暂不可用：' + data.commit_error + '。' + (isSource ? '发布信息仍可检查。' : '文件清单仍可检查。')));
    } else if (!pendingCommits.length) commits.appendChild(make('p', 'upd-empty', isSource ? '没有读取到 M8 的提交记录。' : '没有待拉取的提交。'));
    else {
      var commitList = make('ol', 'upd-list');
      pendingCommits.forEach(function (commit) { commitList.appendChild(make('li', '', fmtCommit(commit))); });
      commits.appendChild(commitList);
    }

    var pendingFiles = Array.isArray(data.pending_files) ? data.pending_files : [];
    if (isSource) files.appendChild(make('p', 'upd-empty', '源码工作区不比对便携包文件。'));
    else if (!pendingFiles.length) files.appendChild(make('p', 'upd-empty', '没有待变更文件。'));
    else {
      var fileList = make('ul', 'upd-files');
      var labels = { A: '新增', M: '修改', D: '删除' };
      pendingFiles.forEach(function (file) {
        var status = String(file.status || 'M').toUpperCase();
        var row = make('li', 'upd-file');
        row.appendChild(make('span', 'upd-file-status is-' + (status === 'A' || status === 'D' ? status.toLowerCase() : 'm'), labels[status] || '修改'));
        row.appendChild(make('code', 'upd-path', file.path || '未知路径'));
        fileList.appendChild(row);
      });
      files.appendChild(fileList);
    }
  }

  function appendInline(parent, source) {
    var text = String(source || '');
    var pattern = /`([^`]+)`/g;
    var start = 0;
    var match;
    while ((match = pattern.exec(text))) {
      if (match.index > start) parent.appendChild(document.createTextNode(text.slice(start, match.index)));
      parent.appendChild(make('code', 'upd-inline-code', match[1]));
      start = pattern.lastIndex;
    }
    if (start < text.length) parent.appendChild(document.createTextNode(text.slice(start)));
  }

  function renderMarkdown(container, source) {
    App.clear(container);
    var lines = String(source || '').replace(/\r/g, '').split('\n');
    var list = null;
    var count = 0;
    lines.forEach(function (line) {
      if (!line.trim()) { list = null; return; }
      var heading = /^(#{1,3})\s+(.+)$/.exec(line);
      if (heading) {
        list = null;
        var h = make(heading[1].length === 1 ? 'h3' : 'h4', 'upd-changelog-heading');
        appendInline(h, heading[2]);
        container.appendChild(h);
        count += 1;
        return;
      }
      var bullet = /^\s*[-*]\s+(.+)$/.exec(line);
      if (bullet) {
        if (!list) {
          list = make('ul', 'upd-list upd-changelog-list');
          container.appendChild(list);
        }
        var item = make('li', '');
        appendInline(item, bullet[1]);
        list.appendChild(item);
        count += 1;
        return;
      }
      list = null;
      var p = make('p', 'upd-changelog-p');
      appendInline(p, line);
      container.appendChild(p);
      count += 1;
    });
    if (!count) container.appendChild(make('p', 'upd-empty', '仓库没有 CHANGELOG.md 内容。'));
  }

  function renderDetails() {
    var data = S.data || {};
    renderMarkdown($('updChangelog'), data.changelog || '');
    var localWrap = $('updLocalWrap');
    var local = $('updLocalCommits');
    if (!localWrap || !local) return;
    var rows = Array.isArray(data.local_commits) ? data.local_commits : [];
    localWrap.hidden = !rows.length;
    App.clear(local);
    rows.forEach(function (commit) { local.appendChild(make('li', '', fmtCommit(commit))); });
  }

  function render() {
    renderMeta();
    renderRows();
    renderDetails();
  }

  function load(checkRemote) {
    S.loading = true;
    var serial = ++S.serial;
    renderMeta();
    return App.api('/api/updates' + (checkRemote ? '?check=1' : ''), { timeout: 60000 }).then(function (data) {
      if (serial !== S.serial) return null;
      S.data = data || {};
      S.loading = false;
      render();
      return data;
    }).catch(function (error) {
      if (serial !== S.serial) return null;
      S.loading = false;
      S.notice = { kind: 'err', text: '读取更新信息失败：' + ((error && error.message) || error) };
      renderMeta();
      return null;
    });
  }

  function dirtyConfirm(data) {
    var body = make('div', 'upd-confirm');
    body.appendChild(make('p', '', data.message || '这些本地改动会被远端版本覆盖。'));
    var modified = Array.isArray(data.modified) ? data.modified : [];
    if (modified.length) {
      var list = make('ul', 'upd-list');
      modified.slice(0, 12).forEach(function (path) { list.appendChild(make('li', '', path)); });
      body.appendChild(list);
    }
    body.appendChild(make('p', 'upd-confirm-note', '确认后会覆盖上面列出的便携包文件。'));
    return App.confirm({ title: '覆盖便携包本地改动？', body: body, ok: '覆盖并同步', danger: true });
  }

  function runApply(force) {
    S.applying = true;
    renderMeta();
    return App.api('/api/updates/apply', { method: 'POST', timeout: 180000, body: force ? { force: true } : {} })
      .then(function (data) {
        var result = data || {};
        if (result.stage === 'dirty' && S.data && S.data.mode === 'portable' && !force) {
          S.applying = false;
          renderMeta();
          return dirtyConfirm(result).then(function (ok) {
            return ok ? runApply(true) : null;
          });
        }
        S.applying = false;
        if (!result.ok) {
          S.notice = { kind: 'err', text: result.message || '同步失败。' };
          App.toast(S.notice.text, 'err');
          renderMeta();
          return result;
        }
        var message = result.message || '更新同步完成。';
        if (result.needs_restart) message += ' 请重启面板窗口，并刷新浏览器页面。';
        S.notice = { kind: result.needs_restart ? 'warn' : 'ok', text: message };
        App.toast(result.needs_restart ? '更新完成，请重启面板窗口' : '更新同步完成', result.needs_restart ? 'warn' : 'ok');
        return load(false).then(function () { renderMeta(); return result; });
      }).catch(function (error) {
        S.applying = false;
        S.notice = { kind: 'err', text: '同步失败：' + ((error && error.message) || error) };
        App.toast(S.notice.text, 'err');
        renderMeta();
        return null;
      });
  }

  function buildDom(host) {
    App.clear(host);
    var page = make('div', 'upd');

    var version = make('section', 'card upd-card');
    var head = make('div', 'card-head upd-card-head');
    var title = make('div', 'upd-title-wrap');
    title.appendChild(make('h2', 'card-title', '版本与同步'));
    title.appendChild(make('p', 'card-desc', '查看当前版本，检查远端变更并同步更新。'));
    head.appendChild(title);
    head.appendChild(make('span', 'upd-spacer'));
    head.appendChild(make('span', 'upd-badge is-muted', '未读取')).id = 'updBadge';
    version.appendChild(head);

    var meta = make('dl', 'upd-meta');
    [
      ['运行方式', 'updMode'], ['仓库地址', 'updRepo'], ['分支', 'updBranch'],
      ['当前提交', 'updCommit'], ['构建时间', 'updBuilt']
    ].forEach(function (row) {
      var line = make('div', 'upd-meta-row');
      line.appendChild(make('dt', '', row[0]));
      var dd = make('dd', '');
      dd.id = row[1];
      dd.textContent = '读取中…';
      line.appendChild(dd);
      meta.appendChild(line);
    });
    version.appendChild(meta);

    var notice = make('p', 'upd-notice');
    notice.id = 'updNotice';
    notice.hidden = true;
    version.appendChild(notice);
    var error = make('p', 'upd-error');
    error.id = 'updError';
    error.hidden = true;
    version.appendChild(error);

    var actions = make('div', 'upd-actions');
    var check = make('button', 'btn btn-sm', '检查更新');
    check.type = 'button';
    check.id = 'updCheck';
    check.addEventListener('click', function () { S.notice = null; load(true); });
    var apply = make('button', 'btn btn-primary', '一键拉取同步');
    apply.type = 'button';
    apply.id = 'updApply';
    apply.addEventListener('click', function () { S.notice = null; runApply(false); });
    actions.appendChild(check);
    actions.appendChild(apply);
    version.appendChild(actions);
    page.appendChild(version);

    var pending = make('section', 'card upd-card');
    var pendingTitle = make('h2', 'card-title', '待拉取变更');
    pendingTitle.id = 'updPendingTitle';
    pending.appendChild(pendingTitle);
    var pendingDesc = make('p', 'card-desc upd-section-desc', '远端提交记录与本次涉及的文件。');
    pendingDesc.id = 'updPendingDesc';
    pending.appendChild(pendingDesc);
    var cols = make('div', 'upd-change-grid');
    var commits = make('div', 'upd-change-col');
    commits.appendChild(make('h3', 'upd-subtitle', '提交'));
    var commitList = make('div', 'upd-list-host');
    commitList.id = 'updPendingCommits';
    commits.appendChild(commitList);
    var fileCol = make('div', 'upd-change-col');
    fileCol.appendChild(make('h3', 'upd-subtitle', '文件'));
    var fileList = make('div', 'upd-list-host');
    fileList.id = 'updPendingFiles';
    fileCol.appendChild(fileList);
    cols.appendChild(commits);
    cols.appendChild(fileCol);
    pending.appendChild(cols);
    page.appendChild(pending);

    var detail = make('section', 'card upd-card');
    detail.appendChild(make('h2', 'card-title', '更新详情'));
    detail.appendChild(make('p', 'card-desc upd-section-desc', 'CHANGELOG.md'));
    var changelog = make('div', 'upd-changelog');
    changelog.id = 'updChangelog';
    detail.appendChild(changelog);
    var localWrap = make('div', 'upd-local');
    localWrap.id = 'updLocalWrap';
    localWrap.hidden = true;
    localWrap.appendChild(make('h3', 'upd-subtitle', '本地提交'));
    var local = make('ol', 'upd-list');
    local.id = 'updLocalCommits';
    localWrap.appendChild(local);
    detail.appendChild(localWrap);
    page.appendChild(detail);
    host.appendChild(page);
  }

  App.onRoute(function (route) {
    if (route.view !== 'updates') return;
    var host = document.getElementById('view');
    if (!host) return;
    if (host.dataset.mounted !== 'updates') {
      host.dataset.mounted = 'updates';
      buildDom(host);
    }
    load(false);
  });
})();
