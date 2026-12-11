/* 前端 core.js 纯函数回归：node tests/test_core.js */
'use strict';
const C = require('../web/core.js');
let pass = 0, fail = 0;
function ok(name, cond, extra) {
  if (cond) { pass++; console.log('  OK   ' + name); }
  else { fail++; console.log('  FAIL ' + name + (extra !== undefined
    ? '  ' + JSON.stringify(extra) : '')); }
}

/* showWhen */
const f = { key: 'temperature', showWhen: { strategy: ['sample'] } };
ok('条件显示命中', C.visible(f, { strategy: 'sample' }));
ok('条件显示不命中', !C.visible(f, { strategy: 'greedy' }));
ok('无条件的字段恒显', C.visible({ key: 'x' }, {}));

/* normalize */
const schema = [
  { key: 'maxNewTokens', type: 'int', default: 384, min: 16, max: 2048 },
  { key: 'tagThreshold', type: 'float', default: 0.35, min: 0, max: 1 },
  { key: 'localFilesOnly', type: 'bool', default: true },
  { key: 'template', type: 'select', default: 'flux',
    options: [{ value: 'flux' }, { value: 'sdxl' }] },
  { key: 'promptOverride', type: 'textarea', default: '' }
];
let n = C.normalize(schema, { maxNewTokens: '99999', tagThreshold: 'abc',
  localFilesOnly: 'false', template: 'BAD', promptOverride: 123 });
ok('int 上界裁剪', n.maxNewTokens === 2048, n.maxNewTokens);
ok('float 坏值回退', n.tagThreshold === 0.35);
ok('bool 字符串解析', n.localFilesOnly === false);
ok('select 非法值回退默认', n.template === 'flux');
ok('textarea 转字符串', n.promptOverride === '123');
ok('缺省补默认值', C.normalize(schema, {}).maxNewTokens === 384);
ok('下界裁剪', C.normalize(schema, { maxNewTokens: -5 }).maxNewTokens === 16);

/* batch 切分 */
ok('5 张 / batch 2 = 3 批', C.chunk([1,2,3,4,5], 2).length === 3);
ok('批次索引正确', JSON.stringify(C.chunk([1,2,3,4,5], 2).map(g => g.batchIndex))
   === '[0,1,2]');
ok('每批内容正确', JSON.stringify(C.chunk([1,2,3,4,5], 2)[2].items) === '[5]');
ok('batchSize 0 被钳为 1', C.chunk([1,2], 0).length === 2);
ok('空列表', C.chunk([], 4).length === 0);

/* 进度 */
const task = { total: 4, items: [
  { status: 'completed' }, { status: 'failed' },
  { status: 'running' }, { status: 'pending' }] };
ok('进度按已结束项计算', C.progress(task) === 50, C.progress(task));
ok('空任务进度 0', C.progress({ total: 0, items: [] }) === 0);

/* 排序 */
const rows = [
  { finishedAt: '2026-01-03', queueBatch: 2, modelName: 'Beta', elapsedMs: 10 },
  { finishedAt: '2026-01-01', queueBatch: 3, modelName: 'Alpha', elapsedMs: 300 },
  { finishedAt: '2026-01-02', queueBatch: 1, modelName: 'Gamma', elapsedMs: 50 }
];
ok('完成时间降序', C.sortRows(rows, 'finishedAt', true)[0].finishedAt === '2026-01-03');
ok('完成时间升序', C.sortRows(rows, 'finishedAt', false)[0].finishedAt === '2026-01-01');
ok('队列批次按数值升序', JSON.stringify(C.sortRows(rows, 'queueBatch', false)
   .map(r => r.queueBatch)) === '[1,2,3]');
ok('模型名升序', C.sortRows(rows, 'modelName', false)[0].modelName === 'Alpha');
ok('耗时降序', C.sortRows(rows, 'elapsedMs', true)[0].elapsedMs === 300);
ok('排序不改原数组', rows[0].queueBatch === 2);

/* 筛选 */
ok('按模型筛选', C.filterRows(rows, { model: 'x' }).length === 0);
ok('关键词不区分大小写', C.filterRows([
  { text: 'A CAT', name: 'p.png' }], { keyword: 'cat' }).length === 1);
ok('按图片名搜索', C.filterRows([
  { text: '', name: 'IMG_01.png' }], { keyword: 'img' }).length === 1);
ok('空条件全量', C.filterRows(rows, {}).length === 3);

/* 格式化 */
ok('毫秒', C.formatMs(500) === '500 ms');
ok('秒', C.formatMs(2500) === '2.5 s');
ok('分钟', C.formatMs(65000) === '1 min 5 s');
ok('时间格式', C.formatTime('2026-12-09T10:20:30.123+08:00') === '2026-12-09 10:20:30');
ok('空时间占位', C.formatTime('') === '—');
ok('长文本截断', C.shortText('a'.repeat(200), 20).length === 21);

/* 解码摘要 & 参数表 */
ok('greedy 摘要', C.decodeSummary({ strategy: 'greedy', repetitionPenalty: 1.2 })
   .indexOf('greedy') === 0);
ok('beam 摘要', C.decodeSummary({ strategy: 'beam', numBeams: 5 }).indexOf('beam 5') === 0);
ok('sample 摘要', C.decodeSummary({ strategy: 'sample', temperature: 0.7 })
   .indexOf('sample') === 0);
ok('无解码阶段', C.decodeSummary({}).indexOf('无解码阶段') === 0);
ok('参数表含全部键', C.paramRows({ a: 1, b: { x: 2 } }).length === 2);
ok('对象值序列化', C.paramRows({ b: { x: 2 } })[0].value === '{"x":2}');

console.log('\n==================================');
console.log('PASS=' + pass + '  FAIL=' + fail);
if (fail) { console.log('CORE CHECKS FAILED'); process.exit(1); }
console.log('ALL CORE CHECKS PASSED');
