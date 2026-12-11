/* 影境 Caption Studio · 主题设置
   8 套内置预设 + 明暗/主色/字号自定义；保存到后端 config/settings.json，
   启动时自动载入；调整实时预览，取消回滚。 */
(function (global) {
  'use strict';

  var DEFAULT = { preset: 'classic', mode: 'light', accent: '#3b6cf6',
                  accent2: '#7a5cf0', font: 17, followSystem: false };
  var FONT_MIN = 13, FONT_MAX = 24;
  var HEX = /^#[0-9a-f]{6}$/i;

  function hex2rgb(h) {
    h = String(h || '').replace('#', '');
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16),
            parseInt(h.slice(4, 6), 16)];
  }
  function rgb2hex(rgb) {
    return '#' + rgb.map(function (v) {
      var s = Math.max(0, Math.min(255, Math.round(v))).toString(16);
      return s.length === 1 ? '0' + s : s;
    }).join('');
  }
  function mix(a, b, t) {
    var x = hex2rgb(a), y = hex2rgb(b);
    t = Math.max(0, Math.min(1, Number(t) || 0));
    return rgb2hex([x[0] + (y[0] - x[0]) * t,
                    x[1] + (y[1] - x[1]) * t,
                    x[2] + (y[2] - x[2]) * t]);
  }
  function resolveMode(mode, systemDark) {
    if (mode === 'system') return systemDark ? 'dark' : 'light';
    return mode === 'dark' ? 'dark' : 'light';
  }
  function normalize(raw, presets) {
    var o = (raw && typeof raw === 'object') ? raw : {};
    var p = String(o.preset || DEFAULT.preset);
    if (presets && p !== 'custom' && !presets[p]) p = 'custom';
    var accent = String(o.accent || DEFAULT.accent).toLowerCase();
    var accent2 = String(o.accent2 || DEFAULT.accent2).toLowerCase();
    if (!HEX.test(accent)) accent = DEFAULT.accent;
    if (!HEX.test(accent2)) accent2 = DEFAULT.accent2;
    var font = parseInt(o.font, 10);
    if (isNaN(font)) font = DEFAULT.font;
    font = Math.max(FONT_MIN, Math.min(FONT_MAX, font));
    var mode = ['light', 'dark', 'system'].indexOf(o.mode) >= 0 ? o.mode : DEFAULT.mode;
    return { preset: p, mode: mode, accent: accent, accent2: accent2,
             font: font, followSystem: mode === 'system' };
  }
  function vars(t, systemDark) {
    var dark = resolveMode(t.mode, !!systemDark) === 'dark';
    return {
      mode: dark ? 'dark' : 'light',
      accentSoft: mix(t.accent, dark ? '#1b2434' : '#ffffff', dark ? .78 : .88),
      accentHover: mix(t.accent, '#000000', .14),
      bg: dark ? '#121824' : '#f4f6fa',
      panel: dark ? '#1a2231' : '#ffffff',
      baseFont: t.font + 'px'
    };
  }
  function fromPreset(pid, presets, base) {
    var p = presets[pid];
    if (!p) return normalize(base, presets);
    return normalize({ preset: pid, mode: p.mode, accent: p.accent,
                       accent2: p.accent2, font: p.font }, presets);
  }

  var core = { DEFAULT: DEFAULT, FONT_MIN: FONT_MIN, FONT_MAX: FONT_MAX,
               hex2rgb: hex2rgb, rgb2hex: rgb2hex, mix: mix,
               resolveMode: resolveMode, normalize: normalize, vars: vars,
               fromPreset: fromPreset };
  global.LexTheme = core;
  if (typeof module !== 'undefined' && module.exports) module.exports = core;
  if (typeof document === 'undefined') return;

  var $ = function (id) { return document.getElementById(id); };
  var root = document.documentElement;
  var mq = global.matchMedia ? global.matchMedia('(prefers-color-scheme: dark)') : null;
  var presets = {};
  var current = normalize(DEFAULT, {});
  var snapshot = null;
  var ready = false;

  function sysDark() { return !!(mq && mq.matches); }

  function apply(t) {
    var v = vars(t, sysDark());
    root.setAttribute('data-theme', v.mode);
    root.style.setProperty('--accent', t.accent);
    root.style.setProperty('--accent2', t.accent2);
    root.style.setProperty('--accent-soft', v.accentSoft);
    root.style.setProperty('--accent-hover', v.accentHover);
    root.style.setProperty('--bg', v.bg);
    root.style.setProperty('--panel', v.panel);
    root.style.setProperty('--base-font', v.baseFont);
    root.style.fontSize = v.baseFont;
  }

  function renderPresets() {
    var box = $('themePresets');
    if (!box) return;
    box.innerHTML = Object.keys(presets).map(function (k) {
      var p = presets[k];
      return '<button type="button" class="theme-chip" data-preset="' + k + '">' +
        '<span class="dots"><i style="background:' + p.accent + '"></i>' +
        '<i style="background:' + p.accent2 + '"></i>' +
        '<i style="background:' + (p.mode === 'dark' ? '#1a2231' : '#ffffff') +
        ';border:1px solid #ccc"></i></span>' +
        '<span class="nm">' + p.label + '</span></button>';
    }).join('');
  }

  function sync(t) {
    $('themeMode').value = t.mode;
    $('themeAccent').value = t.accent;
    $('themeAccent2').value = t.accent2;
    $('themeFont').value = String(t.font);
    $('themeFontVal').textContent = t.font + 'px';
    Array.prototype.forEach.call($('themePresets').children, function (b) {
      b.classList.toggle('active', b.getAttribute('data-preset') === t.preset);
    });
  }

  function read() {
    return normalize({ preset: 'custom', mode: $('themeMode').value,
                       accent: $('themeAccent').value,
                       accent2: $('themeAccent2').value,
                       font: $('themeFont').value }, presets);
  }

  function preview() {
    var t = read();
    $('themeFontVal').textContent = t.font + 'px';
    apply(t);
    return t;
  }

  function open() {
    snapshot = Object.assign({}, current);
    sync(current);
    $('themeMask').hidden = false;
  }
  function close(restore) {
    if (restore && snapshot) current = snapshot;
    apply(current);
    sync(current);
    $('themeMask').hidden = true;
    snapshot = null;
  }

  async function loadSettings() {
    try {
      var r = await fetch('/api/state');
      var j = await r.json();
      presets = {};
      (j.themes || []).forEach(function (t) {
        presets[t.id] = { label: t.label, mode: t.mode, accent: t.accent,
                          accent2: t.accent2, font: t.font, bg: t.bg, panel: t.panel };
      });
      current = normalize(j.settings && j.settings.theme || DEFAULT, presets);
      renderPresets();
      apply(current);
      sync(current);
      ready = true;
    } catch (e) {
      presets = presets || {};
      renderPresets();
      apply(current);
    }
  }

  async function save(t) {
    var r = await fetch('/api/settings', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ settings: { theme: t } })
    });
    var j = await r.json();
    if (!r.ok || j.ok === false) throw new Error(j.error || '保存失败');
    if (global.CaptionApp && global.CaptionApp.toast) {
      global.CaptionApp.toast('主题设置已保存，下次启动自动载入', 'ok');
    }
  }

  function bind() {
    $('btnTheme').addEventListener('click', open);
    $('themeCancel').addEventListener('click', function () { close(true); });
    $('themeApply').addEventListener('click', async function () {
      current = read();
      try { await save(current); } catch (e) {
        if (global.CaptionApp && global.CaptionApp.toast)
          global.CaptionApp.toast('主题保存失败：' + e.message, 'err');
      }
      close(false);
    });
    $('themeMask').addEventListener('click', function (e) {
      if (e.target === this) close(true);
    });
    ['themeMode', 'themeAccent', 'themeAccent2', 'themeFont'].forEach(function (id) {
      $(id).addEventListener('input', preview);
      $(id).addEventListener('change', preview);
    });
    $('themePresets').addEventListener('click', function (e) {
      var b = e.target.closest('[data-preset]');
      if (!b) return;
      var t = fromPreset(b.getAttribute('data-preset'), presets, current);
      sync(t);
      apply(t);
      current = t;
    });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && !$('themeMask').hidden) close(true);
    });
    if (mq && mq.addEventListener) {
      mq.addEventListener('change', function () {
        if (current.mode === 'system') apply(current);
      });
    }
  }

  if ($('btnTheme') && $('themeMask')) {
    bind();
    apply(current);
    loadSettings();
  }
})(typeof window !== 'undefined' ? window : globalThis);
