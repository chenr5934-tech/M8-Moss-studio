/* 丹炉 v3 · 小精灵与提示条
 *
 * 小精灵：左键播 Q 弹动画（立绘 -> 开心表情 -> 立绘），右键收纳成小图标
 * （侧栏中间或屏幕底部居中），可以拖到任意空白处；位置和收纳状态记在本地。
 * 图片在 /static/sprite/ 下。只往页面尾部追加节点，不改已有 id / class。
 */
(function () {
  'use strict';

  var App = window.App;
  if (!App || !App.el) return;
  var el = App.el;

  var SRC = {
    stand: '/static/sprite/stand.png',
    happy: '/static/sprite/happy.png',
    sticker: '/static/sprite/sticker.png'
  };
  var KEY = 'danlu.sprite.v1';
  var ASPECT = 4 / 3;
  var STOW = 46;
  var S = {
    mode: 'full', stow: 'rail', x: null, y: null,
    anim: 0, menu: null, drag: null, justDragged: 0,
    box: null, btn: null, img: null
  };

  function load() {
    try { return JSON.parse(localStorage.getItem(KEY) || '{}') || {}; } catch (e) { return {}; }
  }
  function save() {
    try {
      localStorage.setItem(KEY, JSON.stringify({ mode: S.mode, stow: S.stow, x: S.x, y: S.y }));
    } catch (e) { /* 存不了就不存 */ }
  }

  function railWidth() {
    var r = document.querySelector('.rail');
    return r ? Math.round(r.getBoundingClientRect().width) : 208;
  }

  function defaultPos() {
    var rw = railWidth();
    var w = Math.max(56, Math.min(136, Math.round(rw - 28)));
    var h = Math.round(w * ASPECT);
    return { w: w, x: Math.round((rw - w) / 2), y: Math.round(window.innerHeight - h - 18) };
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  /* ---------------------------------------------------------- 摆放 */
  function place() {
    if (!S.box) return;
    var box = S.box;
    box.classList.toggle('is-stow', S.mode === 'stow');
    if (S.mode === 'stow') {
      var x;
      var y;
      if (S.stow === 'bottom') {
        x = Math.round((window.innerWidth - STOW) / 2);
        y = window.innerHeight - STOW - 14;
      } else {
        x = Math.round((railWidth() - STOW) / 2);
        y = Math.round((window.innerHeight - STOW) / 2);
      }
      box.style.width = STOW + 'px';
      box.style.left = clamp(x, 0, window.innerWidth - STOW) + 'px';
      box.style.top = clamp(y, 0, window.innerHeight - STOW) + 'px';
      if (S.img.getAttribute('src') !== SRC.sticker) S.img.src = SRC.sticker;
      S.btn.setAttribute('aria-label', '小精灵（已收纳）：左键展开，右键更多选项');
      return;
    }
    var def = defaultPos();
    var h = Math.round(def.w * ASPECT);
    var fx = S.x == null ? def.x : S.x;
    var fy = S.y == null ? def.y : S.y;
    box.style.width = def.w + 'px';
    box.style.left = clamp(fx, 0, Math.max(0, window.innerWidth - def.w)) + 'px';
    box.style.top = clamp(fy, 0, Math.max(0, window.innerHeight - h)) + 'px';
    if (S.img.getAttribute('src') !== SRC.stand) S.img.src = SRC.stand;
    S.btn.setAttribute('aria-label', '小精灵：左键互动，右键收纳，可拖动');
  }

  /* ---------------------------------------------------------- Q 弹动画 */
  function playBounce() {
    var token = ++S.anim;
    S.box.classList.remove('is-bounce', 'is-wiggle');
    void S.box.offsetWidth;
    S.box.classList.add('is-bounce');
    S.img.src = SRC.stand;
    window.setTimeout(function () {
      if (token !== S.anim) return;
      S.img.src = SRC.happy;
    }, 190);
    window.setTimeout(function () {
      if (token !== S.anim) return;
      S.box.classList.remove('is-bounce');
      S.box.classList.add('is-wiggle');
    }, 640);
    window.setTimeout(function () {
      if (token !== S.anim) return;
      S.img.src = SRC.stand;
      S.box.classList.remove('is-wiggle');
      void S.box.offsetWidth;
      S.box.classList.add('is-bounce');
    }, 1500);
    window.setTimeout(function () {
      if (token !== S.anim) return;
      S.box.classList.remove('is-bounce');
    }, 2140);
  }

  /* ---------------------------------------------------------- 收纳 / 展开 */
  function stow(where) {
    S.mode = 'stow';
    S.stow = where;
    save();
    place();
  }

  function expand() {
    S.mode = 'full';
    save();
    place();
    playBounce();
  }

  function resetHome() {
    S.mode = 'full';
    S.x = null;
    S.y = null;
    save();
    place();
  }

  /* ---------------------------------------------------------- 右键菜单 */
  function closeMenu() {
    if (!S.menu) return;
    S.menu.remove();
    S.menu = null;
    document.removeEventListener('pointerdown', onOutside, true);
    document.removeEventListener('keydown', onMenuKey, true);
  }

  function onOutside(ev) {
    if (S.menu && !S.menu.contains(ev.target) && !(S.btn && S.btn.contains(ev.target))) closeMenu();
  }

  function onMenuKey(ev) {
    if (ev.key === 'Escape') closeMenu();
  }

  function openMenu(x, y) {
    closeMenu();
    var items = [];
    if (S.mode === 'full') {
      items.push({ text: '收纳成小图标（侧栏中间）', act: function () { stow('rail'); } });
      items.push({ text: '收纳成小图标（屏幕底部居中）', act: function () { stow('bottom'); } });
      items.push({ text: '回到侧栏空白处', act: resetHome });
    } else {
      items.push({ text: '展开小精灵', act: expand });
      items.push({
        text: S.stow === 'rail' ? '改放到屏幕底部居中' : '改放到侧栏中间',
        act: function () { stow(S.stow === 'rail' ? 'bottom' : 'rail'); }
      });
    }
    var menu = el('div', { class: 'v3-menu', role: 'menu' });
    items.forEach(function (it) {
      var b = el('button', { class: 'v3-menu-item', type: 'button', role: 'menuitem', text: it.text });
      b.addEventListener('click', function () {
        closeMenu();
        it.act();
      });
      menu.appendChild(b);
    });
    document.body.appendChild(menu);
    var mw = menu.offsetWidth;
    var mh = menu.offsetHeight;
    menu.style.left = clamp(x, 8, window.innerWidth - mw - 8) + 'px';
    menu.style.top = clamp(y, 8, window.innerHeight - mh - 8) + 'px';
    S.menu = menu;
    window.setTimeout(function () {
      document.addEventListener('pointerdown', onOutside, true);
      document.addEventListener('keydown', onMenuKey, true);
    }, 0);
  }

  /* ---------------------------------------------------------- 拖拽 */
  function onDown(ev) {
    if (ev.button !== 0) return;
    var rect = S.box.getBoundingClientRect();
    S.drag = {
      id: ev.pointerId, sx: ev.clientX, sy: ev.clientY,
      ox: rect.left, oy: rect.top, moved: false
    };
    try { S.btn.setPointerCapture(ev.pointerId); } catch (e) { /* 老浏览器没有指针捕获 */ }
    S.btn.addEventListener('pointermove', onMove);
    S.btn.addEventListener('pointerup', onUp);
    S.btn.addEventListener('pointercancel', onUp);
  }

  function onMove(ev) {
    var d = S.drag;
    if (!d || ev.pointerId !== d.id) return;
    var dx = ev.clientX - d.sx;
    var dy = ev.clientY - d.sy;
    if (!d.moved && Math.abs(dx) + Math.abs(dy) < 5) return;
    d.moved = true;
    var w = S.box.offsetWidth;
    var h = S.box.offsetHeight;
    S.x = clamp(d.ox + dx, 0, Math.max(0, window.innerWidth - w));
    S.y = clamp(d.oy + dy, 0, Math.max(0, window.innerHeight - h));
    S.box.style.left = S.x + 'px';
    S.box.style.top = S.y + 'px';
  }

  function onUp(ev) {
    var d = S.drag;
    if (!d || ev.pointerId !== d.id) return;
    S.drag = null;
    S.btn.removeEventListener('pointermove', onMove);
    S.btn.removeEventListener('pointerup', onUp);
    S.btn.removeEventListener('pointercancel', onUp);
    if (d.moved) {
      S.justDragged = Date.now();
      if (S.mode === 'stow') { S.mode = 'full'; }
      save();
    }
  }

  function onClick() {
    if (S.justDragged && Date.now() - S.justDragged < 300) {
      S.justDragged = 0;
      return;
    }
    if (S.mode === 'stow') {
      expand();
      return;
    }
    playBounce();
  }

  function onContext(ev) {
    ev.preventDefault();
    ev.stopPropagation();
    openMenu(ev.clientX, ev.clientY);
  }

  /* ---------------------------------------------------------- 提示条 */
  function addTip(sel, text) {
    var host = document.querySelector(sel);
    if (!host || host.querySelector('.v3-tip')) return;
    host.appendChild(el('div', { class: 'v3-tip' }, [el('p', { text: text })]));
  }

  function decorate() {
    addTip('.params .params-main', '没改过的字段不会写进 config.py；改过的会出现在右侧「仅差异」里。');
    addTip('.mon', '曲线可以滚轮缩放、拖拽平移，双击复位；每块右上角都能折叠，状态会记住。');
    addTip('.hist .hist-list', '点一条 run 看参数、曲线、采样和日志；选两条可以对比。');
    addTip('.out', '勾选导出的权重后，可以一键复制到指定目录。');
  }

  /* ---------------------------------------------------------- 启动 */
  function build() {
    if (S.box || document.getElementById('v3Sprite')) return;
    var box = el('div', { class: 'v3-sprite', id: 'v3Sprite' });
    var btn = el('button', {
      class: 'v3-sprite-body', type: 'button',
      'aria-label': '小精灵：左键互动，右键收纳，可拖动'
    });
    var img = el('img', { class: 'v3-sprite-img', src: SRC.stand, alt: '', draggable: 'false' });
    btn.appendChild(img);
    box.appendChild(btn);
    document.body.appendChild(box);
    S.box = box;
    S.btn = btn;
    S.img = img;
    img.draggable = false;
    btn.addEventListener('pointerdown', onDown);
    btn.addEventListener('click', onClick);
    btn.addEventListener('contextmenu', onContext);
  }

  function init() {
    var saved = load();
    if (saved.mode === 'stow') S.mode = 'stow';
    if (saved.stow === 'bottom') S.stow = 'bottom';
    if (isFinite(Number(saved.x)) && saved.x != null) S.x = Number(saved.x);
    if (isFinite(Number(saved.y)) && saved.y != null) S.y = Number(saved.y);
    Object.keys(SRC).forEach(function (k) {
      var i = new Image();
      i.src = SRC[k];
    });
    build();
    place();
    decorate();
  }

  var timer = 0;
  function schedule() {
    window.clearTimeout(timer);
    timer = window.setTimeout(function () {
      place();
      decorate();
    }, 200);
  }

  App.onRoute(schedule);
  window.addEventListener('resize', place);

  var view = document.getElementById('view');
  if (view && window.MutationObserver) {
    new MutationObserver(schedule).observe(view, { childList: true });
  }

  init();
})();
