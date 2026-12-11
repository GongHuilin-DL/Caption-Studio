/* 主题设置纯函数回归：node tests/test_theme.js */
'use strict';
const T = require('../web/theme.js');
const fs = require('fs'), path = require('path');
const ROOT = path.resolve(__dirname, '..');
let pass = 0, fail = 0;
function ok(name, cond, extra) {
  if (cond) { pass++; console.log('  OK   ' + name); }
  else { fail++; console.log('  FAIL ' + name + (extra !== undefined
    ? '  ' + JSON.stringify(extra) : '')); }
}

/* 颜色 */
ok('hex2rgb', JSON.stringify(T.hex2rgb('#3b6cf6')) === '[59,108,246]');
ok('rgb2hex 补零', T.rgb2hex([0, 16, 255]) === '#0010ff');
ok('mix t=0', T.mix('#ff0000', '#0000ff', 0) === '#ff0000');
ok('mix t=1', T.mix('#ff0000', '#0000ff', 1) === '#0000ff');
ok('mix 中点', T.mix('#000000', '#ffffff', 0.5) === '#808080');
ok('mix 越界钳制', T.mix('#ffffff', '#000000', 99) === '#000000');

/* 明暗模式 */
ok('浅色', T.resolveMode('light', true) === 'light');
ok('深色', T.resolveMode('dark', false) === 'dark');
ok('跟随系统·系统深色', T.resolveMode('system', true) === 'dark');
ok('跟随系统·系统浅色', T.resolveMode('system', false) === 'light');

/* normalize */
const P = { classic: {}, midnight: {}, violet: {} };
const d = T.normalize({}, P);
ok('默认预设', d.preset === 'classic' && d.mode === 'light' && d.font === 17, d);
ok('非法主色回退', T.normalize({ accent: 'red' }, P).accent === '#3b6cf6');
ok('字号下钳', T.normalize({ font: 1 }, P).font === 13);
ok('字号上钳', T.normalize({ font: 99 }, P).font === 24);
ok('字号字符串', T.normalize({ font: '20' }, P).font === 20);
ok('未知预设归 custom', T.normalize({ preset: 'nope' }, P).preset === 'custom');
ok('followSystem 由 mode 推导',
   T.normalize({ mode: 'system' }, P).followSystem === true);
ok('非法 mode 回退', T.normalize({ mode: 'xxx' }, P).mode === 'light');
ok('辅助色校验', T.normalize({ accent2: 'bad' }, P).accent2 === '#7a5cf0');

/* vars */
const vLight = T.vars(T.normalize({}, P), false);
const vDarkSys = T.vars(T.normalize({ mode: 'system' }, P), true);
ok('浅色基准字号', vLight.baseFont === '17px');
ok('跟随系统深色', vDarkSys.mode === 'dark');
ok('深色柔和底色不同', vDarkSys.accentSoft !== vLight.accentSoft);
ok('悬停色更深', parseInt(vLight.accentHover.slice(1, 3), 16) <
                 parseInt('#3b6cf6'.slice(1, 3), 16));

/* fromPreset */
const presets = { midnight: { mode: 'dark', accent: '#5b8cff',
                              accent2: '#a37bff', font: 19 } };
const p = T.fromPreset('midnight', presets, d);
ok('预设填充明暗/主色/字号',
   p.preset === 'midnight' && p.mode === 'dark' &&
   p.accent === '#5b8cff' && p.font === 19, p);
ok('未知预设沿用 base 外观', (function () {
  const b = { preset: 'custom', mode: 'dark', accent: '#111111',
              accent2: '#222222', font: 20, followSystem: false };
  const r = T.fromPreset('nope', presets, b);
  return r.preset === 'custom' && r.mode === 'dark' && r.font === 20;
})());

/* 静态契约：主题是独立层，不侵入主逻辑 */
const html = fs.readFileSync(path.join(ROOT, 'web/index.html'), 'utf8');
const appjs = fs.readFileSync(path.join(ROOT, 'web/app.js'), 'utf8');
ok('主题弹窗存在', html.includes('id="themeMask"') &&
   html.includes('id="themePresets"'));
ok('内置主题由后端提供', html.includes('id="themePresets"') &&
   !html.includes('value="midnight"'));
ok('引用 theme.css / theme.js',
   html.includes('/theme.css') && html.includes('/theme.js'));
ok('app.js 不直接改主题变量', !appjs.includes('--accent-soft') &&
   !appjs.includes('data-theme'));
ok('主题支持明暗/主色/字号/取消/保存',
   ['themeMode', 'themeAccent', 'themeAccent2', 'themeFont',
    'themeCancel', 'themeApply'].every(id => html.includes('id="' + id + '"')));

console.log('\n==================================');
console.log('PASS=' + pass + '  FAIL=' + fail);
if (fail) { console.log('THEME CHECKS FAILED'); process.exit(1); }
console.log('ALL THEME CHECKS PASSED');
