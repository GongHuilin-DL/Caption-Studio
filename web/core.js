/* 影境 Caption Studio · 纯函数核心（浏览器 / Node 共用） */
(function (global) {
  'use strict';

  /** showWhen 条件：字段是否应显示 */
  function visible(field, values) {
    var cond = field && field.showWhen;
    if (!cond) return true;
    return Object.keys(cond).every(function (k) {
      var allowed = cond[k];
      return Array.isArray(allowed) ? allowed.indexOf(values[k]) >= 0
                                    : allowed === values[k];
    });
  }

  /** 按 schema 归一化参数值（类型 + 范围） */
  function normalize(schema, values) {
    var out = {};
    (schema || []).forEach(function (f) {
      var v = values && values[f.key] !== undefined ? values[f.key] : f.default;
      if (f.type === 'int') { v = parseInt(v, 10); if (isNaN(v)) v = f.default; }
      else if (f.type === 'float') { v = parseFloat(v); if (isNaN(v)) v = f.default; }
      else if (f.type === 'bool') { v = (v === true || v === 'true' || v === 1 || v === '1'); }
      else if (f.type === 'select') {
        var opts = (f.options || []).map(function (o) { return o.value; });
        if (opts.length && opts.indexOf(v) < 0) v = f.default;
      } else { v = String(v == null ? '' : v); }
      if (f.min !== undefined && typeof v === 'number') v = Math.max(f.min, v);
      if (f.max !== undefined && typeof v === 'number') v = Math.min(f.max, v);
      out[f.key] = v;
    });
    return out;
  }

  /** 按 batchSize 把图片切成批，返回 [{batchIndex, items}] */
  function chunk(items, batchSize) {
    var n = Math.max(1, parseInt(batchSize, 10) || 1);
    var out = [];
    for (var i = 0; i < (items || []).length; i += n) {
      out.push({ batchIndex: i / n, items: (items || []).slice(i, i + n) });
    }
    return out;
  }

  function progress(task) {
    task = task || {};
    var total = Math.max(1, task.total || (task.items || []).length || 1);
    var done = (task.items || []).filter(function (i) {
      return i.status === 'completed' || i.status === 'failed' || i.status === 'canceled';
    }).length;
    return Math.min(100, Math.round(done * 100 / total));
  }

  /** 历史排序：数字字段按数值，其余按字符串 */
  function sortRows(rows, sortBy, desc) {
    var key = sortBy || 'finishedAt';
    var numeric = ['queueBatch', 'batchIndex', 'elapsedMs', 'peakVramMb'];
    return (rows || []).slice().sort(function (a, b) {
      var x = a[key], y = b[key];
      if (numeric.indexOf(key) >= 0) { x = Number(x) || 0; y = Number(y) || 0; }
      else { x = String(x == null ? '' : x); y = String(y == null ? '' : y); }
      if (x < y) return desc ? 1 : -1;
      if (x > y) return desc ? -1 : 1;
      return 0;
    });
  }

  function filterRows(rows, opts) {
    opts = opts || {};
    var k = String(opts.keyword || '').trim().toLowerCase();
    return (rows || []).filter(function (r) {
      if (opts.model && r.modelId !== opts.model) return false;
      if (opts.queue && r.queueId !== opts.queue) return false;
      if (opts.status && r.status !== opts.status) return false;
      if (k && String(r.text || '').toLowerCase().indexOf(k) < 0 &&
          String(r.name || '').toLowerCase().indexOf(k) < 0 &&
          String(r.taskName || '').toLowerCase().indexOf(k) < 0) return false;
      return true;
    });
  }

  function formatMs(ms) {
    var n = Number(ms) || 0;
    if (n < 1000) return n + ' ms';
    if (n < 60000) return (n / 1000).toFixed(1) + ' s';
    return Math.floor(n / 60000) + ' min ' + Math.round((n % 60000) / 1000) + ' s';
  }

  function formatTime(iso) {
    var s = String(iso || '');
    return s ? s.replace('T', ' ').slice(0, 19) : '—';
  }

  function shortText(s, n) {
    var t = String(s || '').replace(/\s+/g, ' ').trim();
    return t.length > (n || 120) ? t.slice(0, n || 120) + '…' : t;
  }

  function decodeSummary(d) {
    d = d || {};
    if (!d.strategy) return '无解码阶段（判别式模型）';
    if (d.strategy === 'greedy') return 'greedy · rep ' + (d.repetitionPenalty || 1);
    if (d.strategy === 'beam') return 'beam ' + (d.numBeams || 3) +
      ' · len ' + (d.lengthPenalty || 1);
    return 'sample · T ' + (d.temperature || 0.6) + ' · p ' + (d.topP || 0.9);
  }

  /** 把参数对象渲染成可读键值（用于历史详情复原） */
  function paramRows(obj) {
    return Object.keys(obj || {}).sort().map(function (k) {
      var v = obj[k];
      return { key: k, value: typeof v === 'object' ? JSON.stringify(v) : String(v) };
    });
  }

  var api = { visible: visible, normalize: normalize, chunk: chunk,
              progress: progress, sortRows: sortRows, filterRows: filterRows,
              formatMs: formatMs, formatTime: formatTime, shortText: shortText,
              decodeSummary: decodeSummary, paramRows: paramRows };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  global.CaptionCore = api;
})(typeof window !== 'undefined' ? window : globalThis);
