/* 影境 Caption Studio · 主交互逻辑（原生 JS） */
(function () {
  'use strict';
  var C = window.CaptionCore;
  var $ = function (id) { return document.getElementById(id); };

  var S = {
    state: null, view: 'submit', images: [], modelId: '', queueId: '',
    selectedTask: null, selectedHistory: null, histRows: [],
    histDesc: true, histSeq: 0, histTotal: 0, histFilters: null,
    histQueueSig: '', histRecords: -1, pollTimer: null, busy: false
  };

  function api(path, body) {
    var opt = body === undefined ? { method: 'GET' }
      : { method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body) };
    return fetch(path, opt).then(function (r) {
      return r.json().then(function (j) {
        if (!r.ok || j.ok === false) throw new Error(j.error || ('HTTP ' + r.status));
        return j;
      });
    });
  }

  function toast(msg, kind) {
    var t = $('toast');
    t.textContent = msg;
    t.className = 'toast' + (kind ? ' ' + kind : '');
    t.hidden = false;
    clearTimeout(toast._tm);
    toast._tm = setTimeout(function () { t.hidden = true; }, 3600);
  }
  window.CaptionApp = { toast: toast };

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (m) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[m];
    });
  }
  function opt(value, label, selected) {
    return '<option value="' + esc(value) + '"' +
      (String(value) === String(selected) ? ' selected' : '') + '>' + esc(label) + '</option>';
  }
  function modelById(id) {
    return (S.state.models || []).find(function (m) { return m.id === id; });
  }
  function fieldHtml(f, value) {
    var v = value === undefined ? f.default : value;
    var h = '<div class="field' + (f.type === 'textarea' ? ' span2' : '') + '"' +
      (f.showWhen ? ' data-when=\'' + esc(JSON.stringify(f.showWhen)) + '\'' : '') + '>' +
      '<label>' + esc(f.label) + (f.unit ? '（' + esc(f.unit) + '）' : '') + '</label>';
    if (f.type === 'select') {
      h += '<select data-key="' + esc(f.key) + '">' +
        (f.options || []).map(function (o) { return opt(o.value, o.label, v); }).join('') +
        '</select>';
    } else if (f.type === 'textarea') {
      h += '<textarea data-key="' + esc(f.key) + '" rows="2" placeholder="' +
        esc(f.help || '') + '">' + esc(v) + '</textarea>';
    } else if (f.type === 'bool') {
      h += '<label class="chk"><input type="checkbox" data-key="' + esc(f.key) + '"' +
        (v ? ' checked' : '') + '> 启用</label>';
    } else {
      var t = f.type === 'int' || f.type === 'float' ? 'number' : 'text';
      h += '<input type="' + t + '" data-key="' + esc(f.key) + '" value="' + esc(v) + '"' +
        (f.min !== undefined ? ' min="' + f.min + '"' : '') +
        (f.max !== undefined ? ' max="' + f.max + '"' : '') +
        (f.step !== undefined ? ' step="' + f.step + '"' : '') + '>';
    }
    if (f.help && f.type !== 'textarea') h += '<span class="hint">' + esc(f.help) + '</span>';
    return h + '</div>';
  }
  function readForm(box, schema) {
    var vals = {};
    Array.prototype.forEach.call(box.querySelectorAll('[data-key]'), function (el) {
      vals[el.getAttribute('data-key')] =
        el.type === 'checkbox' ? el.checked : el.value;
    });
    return C.normalize(schema, vals);
  }
  function syncVisibility(box, schema, values) {
    Array.prototype.forEach.call(box.querySelectorAll('[data-when]'), function (w) {
      var f = schema.find(function (x) { return x.key === w.querySelector('[data-key]')
        .getAttribute('data-key'); });
      w.style.display = f && C.visible(f, values) ? '' : 'none';
    });
  }

  /* ── 载入状态 ─────────────────────────────────────────────────── */
  function loadState(first) {
    return api('/api/state').then(function (j) {
      S.state = j;
      $('topStats').textContent = j.stats.records + ' 条记录 · ' +
        j.queues.length + ' 队列 · ' + j.tasks.length + ' 任务 · ' +
        j.models.length + ' 模型';
      if (first) {
        initSubmit(j); initModels(j); initSettings(j); initHistoryFilters(j);
      }
      if (S.view === 'queues') renderQueues();
      if (S.view === 'models') renderModelCards();
      if (S.view === 'history' && !S.selectedHistory) renderHistory();
      return j;
    }).catch(function (e) { toast('无法连接后端：' + e.message, 'err'); });
  }

  function softRefresh() {
    api('/api/state').then(function (j) {
      var before = S.histRecords;
      S.state = j;
      S.histRecords = j.stats.records;
      $('topStats').textContent = j.stats.records + ' 条记录 · ' +
        j.queues.length + ' 队列 · ' + j.tasks.length + ' 任务 · ' +
        j.models.length + ' 模型';
      if (S.view === 'queues') renderQueues();
      if (S.state && S.view === 'history') {
        syncQueueFilter();
        // v1.1：推理刚完成 / 删除记录后自动更新历史列表，不用手动点刷新；
        // 只在记录数变化时请求，避免每 2.5 秒打断用户正在操作的下拉。
        if (before >= 0 && before !== S.histRecords) refreshHistory();
      }
    }).catch(function () {});
  }

  /* ── 视图切换 ─────────────────────────────────────────────────── */
  function switchView(v) {
    S.view = v;
    ['submit', 'queues', 'history', 'models'].forEach(function (x) {
      $('view-' + x).hidden = x !== v;
    });
    Array.prototype.forEach.call($('mainTabs').children, function (b) {
      b.classList.toggle('active', b.getAttribute('data-view') === v);
    });
    if (v === 'queues') renderQueues();
    if (v === 'history') { renderHistory(); refreshHistory(); }
    if (v === 'models') renderModelCards();
  }

  /* ── 提交任务 ─────────────────────────────────────────────────── */
  var paramSchema = [], decoderSchema = [];

  function initSubmit(j) {
    var ms = j.models.filter(function (m) { return m.enabled; });
    S.modelId = ms.length ? ms[0].id : '';
    $('modelSelect').innerHTML = ms.map(function (m) {
      return opt(m.id, m.label + (m.builtin ? '' : ' · 自定义'), m.id);
    }).join('');
    S.queueId = (j.queues[0] || {}).id || '';
    syncQueueSelect();
    $('batchSize').value = j.settings.engine.defaultBatchSize || 4;
    decoderSchema = j.decoderSchema || [];
    renderModelForms();
  }
  function syncQueueSelect() {
    var qs = (S.state.queues || []);
    if (!qs.some(function (q) { return q.id === S.queueId; }))
      S.queueId = (qs[0] || {}).id || '';
    $('queueSelect').innerHTML = qs.map(function (q) {
      return opt(q.id, q.name + '（batch ' + q.batchSize + ' · ' +
        (q.status === 'running' ? '运行中' : '已暂停') + '）', S.queueId);
    }).join('');
  }
  function renderModelForms() {
    var m = modelById(S.modelId) || {};
    $('modelNote').textContent = (m.note || '') +
      (m.repoId ? ' · 权重：' + m.repoId : '') +
      (m.gated ? ' · gated 需授权' : '');
    paramSchema = (m.paramsSchema || []).map(function (f) {
      return Object.assign({}, f, { key: f.key || f.id });
    });
    $('paramCount').textContent = paramSchema.length + ' 项';
    $('paramForm').innerHTML = paramSchema.length
      ? paramSchema.map(function (f) {
          return fieldHtml(f, (m.params || {})[f.key]); }).join('')
      : '<div class="hint span2">该模型没有额外可配置参数。</div>';
    if (m.supportsDecoder) {
      $('decoderForm').innerHTML = decoderSchema.map(function (f) {
        return fieldHtml(f, (m.decoder || {})[f.key]); }).join('');
      syncVisibility($('decoderForm'), decoderSchema, m.decoder || {});
      $('decodeSummary').textContent = '· ' + C.decodeSummary(m.decoder);
    } else {
      $('decoderForm').innerHTML =
        '<div class="hint span2">该模型为判别式标签模型（WD14），没有生成 token 阶段，解码参数不适用。</div>';
      $('decodeSummary').textContent = '· 不适用';
    }
  }

  function renderThumbs() {
    $('imgCount').textContent = S.images.length + ' 张';
    if (!S.images.length) {
      $('thumbs').innerHTML = '<div class="empty">尚未添加图片</div>';
      return;
    }
    $('thumbs').innerHTML = S.images.map(function (im, i) {
      var inner = im.dataUrl
        ? '<img src="' + im.dataUrl + '" alt="">'
        : '<div style="height:78px;display:grid;place-items:center;color:var(--muted);font-size:11px">本地路径</div>';
      return '<div class="thumb">' + inner +
        '<button class="x" data-del="' + i + '" title="移除">×</button>' +
        '<div class="cap" title="' + esc(im.name) + '">' + esc(im.name) + '</div></div>';
    }).join('');
  }
  function readFiles(fileList) {
    var files = Array.prototype.slice.call(fileList || []);
    Promise.all(files.map(function (f) {
      return new Promise(function (resolve) {
        var r = new FileReader();
        r.onload = function () { resolve({ name: f.name, dataUrl: r.result }); };
        r.onerror = function () { resolve(null); };
        r.readAsDataURL(f);
      });
    })).then(function (rows) {
      rows.filter(Boolean).forEach(function (x) { S.images.push(x); });
      renderThumbs();
      toast('已加入 ' + rows.filter(Boolean).length + ' 张图片', 'ok');
    });
  }

  function submitTask() {
    if (!S.images.length) return toast('请先添加至少一张图片', 'err');
    if (!S.modelId) return toast('请先选择一个模型', 'err');
    var m = modelById(S.modelId);
    var params = readForm($('paramForm'), paramSchema);
    var decoder = m.supportsDecoder ? readForm($('decoderForm'), decoderSchema) : {};
    var bs = Math.max(1, Math.min(64, parseInt($('batchSize').value, 10) || 4));
    var body = {
      queueId: S.queueId, name: $('taskName').value.trim(),
      modelId: S.modelId, batchSize: bs, params: params, decoder: decoder,
      images: S.images.map(function (x) {
        return x.dataUrl ? { name: x.name, dataUrl: x.dataUrl }
                         : { name: x.name, path: x.path };
      })
    };
    var btn = $('btnSubmit'); btn.disabled = true;
    $('submitHint').textContent = '正在提交…';
    api('/api/tasks/add', body).then(function (j) {
      toast('任务已入队：' + j.task.name + '（' + j.task.total + ' 张 / ' +
        C.chunk(body.images, bs).length + ' 批）', 'ok');
      S.images = []; renderThumbs();
      $('taskName').value = ''; $('submitHint').textContent = '';
      loadState(false);
      switchView('queues');
    }).catch(function (e) {
      toast('提交失败：' + e.message, 'err');
      $('submitHint').textContent = '';
    }).finally(function () { btn.disabled = false; });
  }

  /* ── 队列与任务 ───────────────────────────────────────────────── */
  function renderQueues() {
    var j = S.state; if (!j) return;
    syncQueueSelect();
    $('queueList').innerHTML = j.queues.map(function (q) {
      var n = (q.taskIds || []).length;
      var active = (q.taskIds || []).filter(function (id) {
        var t = j.tasks.find(function (x) { return x.id === id; });
        return t && ['queued', 'running'].indexOf(t.status) >= 0;
      }).length;
      return '<div class="qcard"><div class="qhead"><h3>' + esc(q.name) + '</h3>' +
        '<span class="pill ' + q.status + '">' +
        (q.status === 'running' ? '运行中' : '已暂停') + '</span></div>' +
        '<div class="qmeta">' + n + ' 个任务 · ' + active + ' 待执行 · 创建 ' +
        C.formatTime(q.createdAt) + '</div>' +
        '<div class="btn-row">' +
        '<button class="btn btn-sm" data-qact="toggle" data-qid="' + q.id + '">' +
        (q.status === 'running' ? '暂停' : '恢复') + '</button>' +
        '<button class="btn btn-sm" data-qact="rename" data-qid="' + q.id + '">改名</button>' +
        '<button class="btn btn-sm" data-qact="batch" data-qid="' + q.id + '">batch=' +
        q.batchSize + '</button>' +
        '<button class="btn btn-sm danger" data-qact="del" data-qid="' + q.id + '">删除</button>' +
        '</div></div>';
    }).join('');

    $('taskList').innerHTML = j.tasks.length ? j.tasks.slice().reverse().map(function (t) {
      var pg = C.progress(t);
      return '<div class="tcard"><div class="thead"><h3>' + esc(t.name) + '</h3>' +
        '<span class="pill ' + esc(t.status) + '">' + statusLabel(t.status) + '</span></div>' +
        '<div class="tmeta">' + esc(t.queueName) + ' · 批次 #' + t.queueBatch +
        ' · ' + esc(t.modelName) + ' · batch ' + t.batchSize + ' · ' +
        t.total + ' 张 · ' + C.formatTime(t.createdAt) + '</div>' +
        '<div class="bar"><i style="width:' + pg + '%"></i></div>' +
        '<div class="tmeta">' + pg + '% · 成功 ' + t.completed + ' / 失败 ' + t.failed +
        (t.note ? ' · ' + esc(t.note) : '') +
        (t.status === 'running' && t.phase ? ' · 阶段：' + esc(t.phase) : '') +
        '</div>' +
        '<div class="btn-row">' +
        '<button class="btn btn-sm" data-tact="detail" data-tid="' + t.id + '">查看明细</button>' +
        '<button class="btn btn-sm" data-tact="cancel" data-tid="' + t.id + '">取消</button>' +
        '<button class="btn btn-sm" data-tact="retry" data-tid="' + t.id + '">重试失败项</button>' +
        '<button class="btn btn-sm" data-tact="up" data-tid="' + t.id + '">↑ 提前</button>' +
        '<button class="btn btn-sm danger" data-tact="del" data-tid="' + t.id + '">移除</button>' +
        '</div></div>';
    }).join('') : '<div class="empty">还没有任务，去「提交任务」添加图片吧。</div>';

    if (S.selectedTask) renderTaskDetail(S.selectedTask);
  }
  function statusLabel(s) {
    return { queued: '排队中', running: '推理中', loading: '加载模型',
             completed: '已完成', failed: '失败', canceled: '已取消',
             paused: '已暂停', pending: '待处理' }[s] || s;
  }
  function queueAct(el) {
    var id = el.getAttribute('data-qid'), act = el.getAttribute('data-qact');
    var q = S.state.queues.find(function (x) { return x.id === id; });
    if (act === 'toggle') {
      api('/api/queues/update', { id: id, patch: { status: q.status === 'running'
        ? 'paused' : 'running' } }).then(function () { softRefresh(); });
    } else if (act === 'rename') {
      var n = prompt('队列名称', q.name);
      if (n) api('/api/queues/update', { id: id, patch: { name: n } })
        .then(softRefresh);
    } else if (act === 'batch') {
      var b = prompt('该队列默认 batch 大小（1–64）', q.batchSize);
      if (b) api('/api/queues/update', { id: id, patch: { batchSize: parseInt(b, 10) } })
        .then(softRefresh);
    } else if (act === 'del') {
      if (!confirm('删除队列「' + q.name + '」？未完成任务会移到其它队列。')) return;
      api('/api/queues/delete', { id: id }).then(function (r) {
        toast('已删除队列，迁移 ' + r.moved + ' 个任务', 'ok'); softRefresh();
      }).catch(function (e) { toast(e.message, 'err'); });
    }
  }
  function taskAct(el) {
    var id = el.getAttribute('data-tid'), act = el.getAttribute('data-tact');
    var t = S.state.tasks.find(function (x) { return x.id === id; });
    if (act === 'detail') { S.selectedTask = id; renderTaskDetail(id); return; }
    if (act === 'del' && !confirm('从列表移除任务「' + t.name +
        '」？（历史记录会保留；勾选同时删除请用设置里的清理）')) return;
    var url = { cancel: '/api/tasks/cancel', retry: '/api/tasks/retry',
                del: '/api/tasks/delete' }[act];
    if (!url && act !== 'up') return;
    if (act === 'up') {
      var q = S.state.queues.find(function (x) { return x.id === t.queueId; });
      var ids = (q.taskIds || []).slice();
      var i = ids.indexOf(id);
      if (i > 0) { ids.splice(i, 1); ids.unshift(id); }
      api('/api/queues/reorder', { id: q.id, taskIds: ids }).then(softRefresh);
      return;
    }
    api(url, { id: id }).then(function (r) {
      if (r.ok === false) toast(r.reason || '操作未执行', 'err');
      softRefresh();
    }).catch(function (e) { toast(e.message, 'err'); });
  }
  function renderTaskDetail(tid) {
    var t = S.state.tasks.find(function (x) { return x.id === tid; });
    if (!t) { $('taskDetail').hidden = true; return; }
    $('taskDetail').hidden = false;
    $('taskDetailTitle').textContent = t.name + ' · ' + t.modelName;
    var rows = t.items.map(function (it) {
      return '<div class="irow"><span class="nm">' + esc(it.name) + '</span>' +
        '<span class="pill ' + esc(it.status) + '">' + statusLabel(it.status) + '</span>' +
        '<span class="tx">' + esc(it.text || it.error || '—') + '</span>' +
        '<span class="hint">批 ' + ((it.batchIndex || 0) + 1) + '</span></div>';
    }).join('');
    $('taskDetailBody').innerHTML =
      '<div class="kv"><span class="k">模型</span><span class="v">' + esc(t.modelName) +
      '</span><span class="k">参数</span><span class="v">' +
      esc(JSON.stringify(t.params)) + '</span>' +
      '<span class="k">解码</span><span class="v">' +
      esc(C.decodeSummary(t.decoder)) + '</span>' +
      '<span class="k">批次</span><span class="v">#' + t.queueBatch + ' · batch ' +
      t.batchSize + '</span></div><div class="item-rows">' + rows + '</div>';
  }

  /* ── 历史 ─────────────────────────────────────────────────────── */
  function initHistoryFilters(j) {
    $('hSort').innerHTML = j.sortFields.map(function (f) {
      return opt(f.id, '按' + f.label, 'finishedAt'); }).join('');
    $('hModel').innerHTML = '<option value="">全部模型</option>' +
      j.models.map(function (m) { return opt(m.id, m.label); }).join('');
    $('egStyle').innerHTML = j.llm.styles.map(function (s) {
      return opt(s.id, s.label, j.settings.llm.defaultStyle); }).join('');
    syncQueueFilter();
  }
  function syncQueueFilter() {
    // v1.1：旧版每次 refreshHistory 都重建 hQueue 的 innerHTML，会打断正在
    // 展开的下拉、并在某些浏览器里把选中值重置为「全部队列」，于是请求里的
    // queue 参数悄悄变成空——看起来像「过滤了却没刷新」。只在队列真正变化时重建。
    var qs = (S.state && S.state.queues) || [];
    var sig = qs.map(function (q) { return q.id + ':' + q.name; }).join('|');
    if (sig === S.histQueueSig && $('hQueue').options.length === qs.length + 1) {
      return;
    }
    var cur = $('hQueue').value;
    var html = '<option value="">全部队列</option>' +
      qs.map(function (q) { return opt(q.id, q.name, cur); }).join('');
    $('hQueue').innerHTML = html;
    if (cur && qs.some(function (q) { return q.id === cur; })) {
      $('hQueue').value = cur;
    }
    S.histQueueSig = sig;
  }
  function historyQuery() {
    return '/api/history?sortBy=' + encodeURIComponent($('hSort').value) +
      '&desc=' + (S.histDesc ? 1 : 0) +
      '&model=' + encodeURIComponent($('hModel').value) +
      '&queue=' + encodeURIComponent($('hQueue').value) +
      '&status=' + encodeURIComponent($('hStatus').value) +
      '&keyword=' + encodeURIComponent($('hKeyword').value.trim());
  }
  function refreshHistory() {
    syncQueueFilter();
    var seq = ++S.histSeq;                 // 丢弃乱序返回的旧请求
    var q = historyQuery();
    return api(q).then(function (j) {
      if (seq !== S.histSeq) return j;     // 已有更新的筛选在飞，不覆盖界面
      S.histRows = j.items || [];
      S.histTotal = j.total || 0;
      S.histFilters = j.filters || null;
      S.view === 'history' && renderHistory();
      return j;
    }).catch(function (e) {
      if (seq === S.histSeq) {
        $('historySummary').textContent = '历史读取失败：' + e.message;
        toast('历史读取失败：' + e.message, 'err');
      }
    });
  }
  function renderHistory() {
    var rows = S.histRows;
    var f = S.histFilters || {};
    var active = [];
    if (f.model) active.push('模型');
    if (f.queue) active.push('队列');
    if (f.status) active.push('状态');
    if (f.keyword) active.push('关键词');
    $('historySummary').textContent = '共 ' + (S.histTotal || 0) + ' 条记录' +
      (rows.length !== S.histTotal ? '，当前显示 ' + rows.length + ' 条' : '') +
      (active.length ? ' · 已生效筛选：' + active.join(' / ') : ' · 未启用筛选') +
      ' · 排序：' + (f.sortBy || 'finishedAt') + (f.desc ? ' 降序' : ' 升序');
    $('historyList').innerHTML = rows.length ? rows.map(function (r) {
      return '<div class="hcard' + (S.selectedHistory && S.selectedHistory.id === r.id
        ? ' active' : '') + '" data-hid="' + esc(r.id) + '" data-htid="' +
        esc(r.taskId) + '"><div class="hh"><span>' + esc(r.modelName) +
        ' · 批次 #' + r.queueBatch + '</span><span>' +
        C.formatTime(r.finishedAt) + '</span></div>' +
        '<div class="ht">' + esc(C.shortText(r.text || r.error, 130)) + '</div>' +
        '<div class="hh"><span>' + esc(r.name) + ' · ' + esc(r.queueName) +
        '</span><span class="pill ' + esc(r.status) + '">' +
        statusLabel(r.status) + '</span></div></div>';
    }).join('') : '<div class="empty">暂无历史记录；执行完任务后这里会自动出现。</div>';
  }
  function selectHistory(hid, taskId) {
    api('/api/history/item?taskId=' + encodeURIComponent(taskId) +
        '&id=' + encodeURIComponent(hid)).then(function (j) {
      S.selectedHistory = j.item;
      renderHistory();
      renderDetail(j.item);
    }).catch(function (e) { toast(e.message, 'err'); });
  }
  function renderDetail(r) {
    var img = r.imagePath
      ? '<img class="detail-img" src="/api/image?path=' +
        encodeURIComponent(r.imagePath) + '" alt="原图">'
      : '<div class="empty">原图副本不可用</div>';
    var kv = C.paramRows(r.params).map(function (x) {
      return '<span class="k">' + esc(x.key) + '</span><span class="v">' +
        esc(x.value) + '</span>'; }).join('');
    var deriv = (r.derivatives || []).map(function (d) {
      return '<div class="deriv"><b>' + esc(d.label || d.kind) + '</b> · ' +
        esc(C.formatTime(d.createdAt)) + '<br>' + esc(C.shortText(d.text, 260)) +
        '</div>'; }).join('') || '<div class="hint">还没有保存的衍生文本。</div>';
    var styles = (S.state.llm.styles || []).map(function (s) {
      return opt(s.id, s.label, S.state.settings.llm.defaultStyle); }).join('');
    var acts = (S.state.llm.actions || []).map(function (a) {
      return '<button class="btn btn-sm act" data-action="' + a.id + '">' +
        esc(a.label) + '</button>'; }).join('');
    $('detailBody').innerHTML = img +
      '<div class="kv" style="margin:9px 0"><span class="k">图片</span><span class="v">' +
      esc(r.name) + '</span><span class="k">模型</span><span class="v">' +
      esc(r.modelName) + ' (' + esc(r.modelId) + ')</span>' +
      '<span class="k">权重</span><span class="v">' + esc(r.repoId || '—') +
      '</span><span class="k">队列</span><span class="v">' + esc(r.queueName) +
      ' · 批次 #' + r.queueBatch + ' · 批 ' + ((r.batchIndex || 0) + 1) +
      '</span><span class="k">时间</span><span class="v">入队 ' +
      C.formatTime(r.addedAt) + ' → 完成 ' + C.formatTime(r.finishedAt) +
      '</span><span class="k">耗时 / 显存</span><span class="v">' +
      C.formatMs(r.elapsedMs) + ' / ' + (r.peakVramMb || 0) +
      ' MB</span><span class="k">解码</span><span class="v">' +
      esc(C.decodeSummary(r.decoder)) + '</span></div>' +
      '<details class="acc"><summary>完整推理参数与解码参数（复原用）</summary>' +
      '<div class="kv">' + kv + '</div><div class="kv" style="margin-top:6px">' +
      C.paramRows(r.decoder).map(function (x) {
        return '<span class="k">' + esc(x.key) + '</span><span class="v">' +
          esc(x.value) + '</span>'; }).join('') + '</div></details>' +
      '<label class="hint">生成文本（可编辑后再交给翻译 / LLM）</label>' +
      '<textarea class="detail-text" id="detailText">' + esc(r.text) + '</textarea>' +
      '<div class="tool-row">' +
      '<button class="btn btn-sm" id="btnTrReplace">翻译并替换</button>' +
      '<button class="btn btn-sm" id="btnTrAppend">译文追加</button>' +
      '<button class="btn btn-sm ghost" id="btnCopyText">复制</button></div>' +
      '<div class="tool-row">' + acts +
      '<select id="detailStyle">' + styles + '</select>' +
      '<button class="btn btn-sm btn-primary" id="btnStyle">改写为该模型风格</button></div>' +
      '<div class="tool-row">' +
      '<button class="btn btn-sm" id="btnSaveDeriv">把当前文本存为衍生版本</button>' +
      '<button class="btn btn-sm danger" id="btnDelRecord">删除这条记录</button></div>' +
      '<div class="hint" style="margin-top:8px">已保存的衍生版本</div>' + deriv;
    bindDetail(r);
  }
  function detailText() { return ($('detailText') || {}).value || ''; }
  function setDetailText(t, append) {
    var el = $('detailText');
    el.value = append ? (el.value.trim() + '\n' + t) : t;
  }
  function annotate(kind, label, text, extra) {
    var r = S.selectedHistory;
    return api('/api/history/annotate', Object.assign({
      taskId: r.taskId, id: r.id, kind: kind, label: label, text: text
    }, extra || {})).then(function (j) {
      S.selectedHistory = j.item;
      renderDetail(j.item);
      toast('已保存到该记录的衍生版本', 'ok');
    });
  }
  function bindDetail(r) {
    $('btnTrReplace').onclick = function () {
      api('/api/translate', { text: detailText(),
        source: S.state.settings.translate.source,
        target: S.state.settings.translate.target }).then(function (j) {
        setDetailText(j.text, false);
        toast('翻译完成 · ' + j.provider + ' · ' + j.elapsedMs + ' ms', 'ok');
      }).catch(function (e) { toast('翻译失败：' + e.message, 'err'); });
    };
    $('btnTrAppend').onclick = function () {
      api('/api/translate', { text: detailText(),
        source: S.state.settings.translate.source,
        target: S.state.settings.translate.target }).then(function (j) {
        setDetailText(j.text, true);
        toast('译文已追加 · ' + j.provider, 'ok');
      }).catch(function (e) { toast('翻译失败：' + e.message, 'err'); });
    };
    $('btnCopyText').onclick = function () {
      if (navigator.clipboard) navigator.clipboard.writeText(detailText());
      toast('已复制', 'ok');
    };
    Array.prototype.forEach.call(document.querySelectorAll('#detailBody .act'),
      function (b) {
        b.onclick = function () {
          api('/api/ai', { action: b.getAttribute('data-action'),
                           text: detailText() }).then(function (j) {
            setDetailText(j.text, false);
            toast(j.actionLabel + '完成 · ' + j.provider + ' · ' +
              j.elapsedMs + ' ms', 'ok');
          }).catch(function (e) { toast('AI 处理失败：' + e.message, 'err'); });
        };
      });
    $('btnStyle').onclick = function () {
      var st = $('detailStyle').value;
      api('/api/ai', { action: 'style', style: st, text: detailText() })
        .then(function (j) {
          setDetailText(j.text, false);
          toast('已改写为 ' + j.actionLabel + ' · ' + j.provider, 'ok');
        }).catch(function (e) { toast('风格化失败：' + e.message, 'err'); });
    };
    $('btnSaveDeriv').onclick = function () {
      annotate('manual', '手动编辑 / 后处理结果', detailText())
        .catch(function (e) { toast(e.message, 'err'); });
    };
    $('btnDelRecord').onclick = function () {
      if (!confirm('删除这条历史记录及其原图副本？不可恢复。')) return;
      api('/api/history/delete', { taskId: r.taskId, id: r.id }).then(function () {
        S.selectedHistory = null;
        $('detailBody').innerHTML = '<div class="empty">记录已删除。</div>';
        refreshHistory(); toast('记录已删除', 'ok');
      });
    };
  }

  /* ── 模型 ─────────────────────────────────────────────────────── */
  function initModels(j) {
    $('nmAdapter').innerHTML = (j.adapters || []).map(function (a) {
      return opt(a.id, a.id + ' — ' + a.deps, 'qwen2vl'); }).join('');
    $('modelsHint').textContent = '内置 6 个与提示词工坊 v5.3.5 一一对应；' +
      '自定义模型写入 config/models.json，重启后仍在。不同模型可指定不同 Python 解释器。';
  }
  function renderModelCards() {
    var j = S.state; if (!j) return;
    $('modelCards').innerHTML = j.models.map(function (m) {
      return '<div class="mcard"><div class="qhead"><h3>' + esc(m.label) +
        '</h3><span class="pill ' + (m.enabled ? 'running' : 'paused') + '">' +
        (m.enabled ? '启用' : '禁用') + '</span></div>' +
        '<div class="mid">' + esc(m.id) + ' · ' + esc(m.adapter) + '</div>' +
        '<div class="hint">' + esc(m.note || '') + '</div>' +
        '<div class="mtags"><span class="mtag">' +
        (m.builtin ? '内置' : '自定义') + '</span><span class="mtag">' +
        (m.supportsDecoder ? '解码可配' : '无解码阶段') +
        '</span><span class="mtag">' + (m.paramsSchema || []).length +
        ' 参数</span><span class="mtag">python ' + esc(m.python) + '</span></div>' +
        '<div class="hint" title="' + esc(m.pythonResolved || '') + '">解释器：' +
        esc(m.pythonResolved || m.python) +
        (m.pythonSource ? '<br><span style="opacity:.75">来源：' +
          esc(m.pythonSource) + '</span>' : '') + '</div>' +
        '<div class="hint">' + esc(m.repoId || m.url || '无需权重') + '</div>' +
        '<div class="btn-row" style="margin-top:8px">' +
        '<button class="btn btn-sm" data-mact="unload" data-mid="' + esc(m.id) +
        '">卸载 worker</button>' +
        (m.builtin ? '' : '<button class="btn btn-sm danger" data-mact="del" data-mid="' +
          esc(m.id) + '">删除模型</button>') + '</div></div>';
    }).join('');
  }
  function modelAct(el) {
    var id = el.getAttribute('data-mid'), act = el.getAttribute('data-mact');
    if (act === 'unload') {
      api('/api/worker/unload', { id: id }).then(function () {
        toast('已卸载 ' + id + ' 的 worker', 'ok');
      });
    } else if (act === 'del') {
      if (!confirm('删除自定义模型 ' + id + '？')) return;
      api('/api/models/remove', { id: id }).then(function () {
        toast('模型已删除', 'ok'); loadState(false);
      });
    }
  }
  function addModel() {
    var id = $('nmId').value.trim();
    if (!id) return toast('请填写模型 id', 'err');
    var schema = [];
    if ($('nmSchema').value.trim()) {
      try { schema = JSON.parse($('nmSchema').value); }
      catch (e) { return toast('参数 schema 不是合法 JSON：' + e.message, 'err'); }
      if (!Array.isArray(schema)) return toast('参数 schema 必须是数组', 'err');
    }
    var m = {
      id: id, label: $('nmLabel').value.trim() || id,
      adapter: $('nmAdapter').value, repoId: $('nmRepo').value.trim(),
      python: $('nmPython').value.trim() || 'auto',
      url: $('nmUrl').value.trim(), revision: $('nmRevision').value.trim(),
      note: $('nmNote').value.trim(), paramsSchema: schema, enabled: true
    };
    api('/api/models/add', { model: m }).then(function () {
      toast('模型已新增：' + id, 'ok');
      $('addModelPanel').hidden = true;
      $('nmId').value = ''; $('nmLabel').value = '';
      loadState(false);
    }).catch(function (e) { toast('新增失败：' + e.message, 'err'); });
  }

  /* ── 设置 ─────────────────────────────────────────────────────── */
  function initSettings(j) {
    var st = j.settings;
    $('trProvider').innerHTML = j.translation.providers.map(function (p) {
      return opt(p.id, p.label + (p.needKey ? ' · 需 Key' : ' · 免注册'),
                 st.translate.active); }).join('');
    $('aiProvider').innerHTML = j.llm.providers.map(function (p) {
      return opt(p.id, p.label + (p.needKey ? ' · 需 Key' : ' · 本地'),
                 st.ai.active); }).join('');
    $('trSource').value = st.translate.source || 'auto';
    $('trTarget').value = st.translate.target || 'zh';
    $('egBatch').value = st.engine.defaultBatchSize;
    $('egLoad').value = st.engine.loadTimeoutSec;
    $('egInfer').value = st.engine.inferTimeoutSec;
    $('egAutoStart').checked = !!st.engine.autoStart;
    syncTrForm(); syncAiForm(); syncProxyForm(); syncHfForm();
  }
  function syncTrForm() {
    var k = $('trProvider').value;
    var p = (S.state.settings.translate.providers || {})[k] || {};
    $('trUrl').value = p.url || '';
    $('trKey').value = (p.type === 'baidu' || p.type === 'youdao')
      ? (p.secret || '') : (p.apiKey || '');
    $('trAppid').value = p.appid || '';
    var pub = (S.state.translation.providers || []).find(function (x) {
      return x.id === k; });
    $('trNote').textContent = pub ? pub.note : '';
  }
  function syncAiForm() {
    var k = $('aiProvider').value;
    var p = (S.state.settings.ai.providers || {})[k] || {};
    $('aiModel').value = p.model || '';
    $('aiBaseUrl').value = p.baseUrl || p.url || '';
    $('aiKey').value = p.apiKey || '';
    $('aiTemp').value = p.temperature != null ? p.temperature : 0.3;
    $('aiTimeout').value = p.timeoutSec || 90;
    // v1.2：新增服务的接入要点（端点 / 密钥来源 / 模型名怎么填）直接回显
    var pub = (S.state.llm.providers || []).find(function (x) {
      return x.id === k; });
    $('aiNote').textContent = pub && pub.note ? '接入提示：' + pub.note : '';
  }
  function saveSettings(patch, msg) {
    return api('/api/settings', { settings: patch }).then(function (j) {
      S.state.settings = j.settings;
      // 后端返回的是规范化后的代理配置，顺手刷新顶层摘要，避免再拉一次 state
      if (j.settings.proxy) {
        S.state.proxy = Object.assign({}, j.settings.proxy,
          { summary: proxylibFallback(j.settings.proxy) });
      }
      toast(msg || '设置已保存', 'ok');
      return j;
    }).catch(function (e) { toast('保存失败：' + e.message, 'err'); });
  }
  function saveTr() {
    var k = $('trProvider').value;
    var p = (S.state.settings.translate.providers || {})[k] || {};
    var patch = { url: $('trUrl').value.trim(), appid: $('trAppid').value.trim() };
    if (p.type === 'baidu' || p.type === 'youdao') patch.secret = $('trKey').value;
    else patch.apiKey = $('trKey').value;
    var providers = {}; providers[k] = patch;
    saveSettings({ translate: { active: k, source: $('trSource').value.trim(),
      target: $('trTarget').value.trim(), providers: providers } }, '翻译设置已保存');
  }
  function saveAi() {
    var k = $('aiProvider').value;
    var p = (S.state.settings.ai.providers || {})[k] || {};
    var patch = { model: $('aiModel').value.trim(), apiKey: $('aiKey').value,
      temperature: parseFloat($('aiTemp').value) || 0.3,
      timeoutSec: parseInt($('aiTimeout').value, 10) || 90 };
    // v1.2：rest 与 dashscope 原生协议都用 url，其余用 baseUrl。
    patch[(p.type === 'rest' || p.type === 'dashscope') ? 'url' : 'baseUrl'] =
      $('aiBaseUrl').value.trim();
    var providers = {}; providers[k] = patch;
    saveSettings({ ai: { active: k, providers: providers } }, 'AI 设置已保存');
  }
  function saveEngine() {
    saveSettings({ engine: {
      defaultBatchSize: parseInt($('egBatch').value, 10) || 4,
      loadTimeoutSec: parseInt($('egLoad').value, 10) || 300,
      inferTimeoutSec: parseInt($('egInfer').value, 10) || 900,
      autoStart: $('egAutoStart').checked },
      llm: { defaultStyle: $('egStyle').value } }, '引擎设置已保存');
  }

  /* ── 代理（v1.2）──────────────────────────────────────────────── */
  function syncProxyForm() {
    var p = (S.state && S.state.settings && S.state.settings.proxy) || {};
    $('pxEnabled').checked = !!p.enabled;
    $('pxHttpHost').value = p.httpHost || '127.0.0.1';
    $('pxHttpPort').value = p.httpPort || 7890;
    $('pxHttpsHost').value = p.httpsHost || p.httpHost || '127.0.0.1';
    $('pxHttpsPort').value = p.httpsPort || p.httpPort || 7890;
    $('pxNoProxy').value = p.noProxy || '127.0.0.1,localhost,::1';
    $('pxApplyWorker').checked = p.applyToWorker !== false;
    var s = (S.state && S.state.proxy || {}).summary || p.summary ||
      proxylibFallback(p);
    $('pxStatus').textContent = '当前：' + s;
  }
  function collectProxyDraft() {
    return {
      enabled: $('pxEnabled').checked,
      httpHost: $('pxHttpHost').value.trim(),
      httpPort: parseInt($('pxHttpPort').value, 10) || 7890,
      httpsHost: $('pxHttpsHost').value.trim(),
      httpsPort: parseInt($('pxHttpsPort').value, 10) || 7890,
      noProxy: $('pxNoProxy').value.trim(),
      applyToWorker: $('pxApplyWorker').checked
    };
  }
  function saveProxy() {
    saveSettings({ proxy: collectProxyDraft() }, '代理设置已保存').then(function (j) {
      if (!j) return;
      syncProxyForm();
      $('pxStatus').textContent = '已保存并生效：' +
        (j.settings.proxy.summary || proxylibFallback(j.settings.proxy));
    });
  }
  function proxylibFallback(p) {
    return p.enabled ? ((p.httpUrl || '') + ' / ' + (p.httpsUrl || ''))
                     : '未启用';
  }
  function testProxy() {
    var btn = $('btnTestProxy'), prev = btn.disabled;
    btn.disabled = true;
    $('pxStatus').textContent = '正在测试代理…';
    toast('正在测试代理…', '');
    api('/api/proxy/test', { draft: collectProxyDraft(),
      probeUrl: 'https://api.mymemory.translated.net/get?q=hello&langpair=en%7Czh' })
      .then(function (j) {
        $('pxStatus').textContent = j.message;
        toast((j.passed ? '✓ ' : '✗ ') + j.message, j.passed ? 'ok' : 'err');
        return j;
      }).catch(function (e) {
        $('pxStatus').textContent = '测试失败：' + e.message;
        toast('✗ 代理测试失败：' + e.message, 'err');
      }).finally(function () { btn.disabled = prev; });
  }

  /* ── HF 下载源（v1.2.1）───────────────────────────────────────── */
  function syncHfForm() {
    var h = (S.state && S.state.settings && S.state.settings.hf) || {};
    $('hfEnabled').checked = !!h.enabled;
    $('hfEndpoint').value = h.endpoint || 'https://hf-mirror.com';
    $('hfHubCache').value = h.hubCache || '';
    $('hfToken').value = h.token || '';      // 掩码值，保存时后端保留磁盘真值
    $('hfDisableXet').checked = h.disableXet !== false;
    $('hfAllowOnline').checked = !!h.allowOnline;
    $('hfOffline').checked = !!h.offline;
    var st = (S.state && S.state.hf) || {};
    var line = '当前：' + (st.summary || '未启用（沿用系统环境变量）');
    if (st.env && Object.keys(st.env).length) {
      line += ' · worker 将继承：' + Object.keys(st.env).sort().join(', ');
    }
    $('hfStatus').textContent = line;
    $('hfCommands').textContent = st.commands ||
      '# 填入镜像并保存后，这里会生成可直接复制到 PowerShell 的补下命令';
  }
  function collectHfDraft() {
    return {
      enabled: $('hfEnabled').checked,
      endpoint: $('hfEndpoint').value.trim(),
      hubCache: $('hfHubCache').value.trim(),
      token: $('hfToken').value,
      disableXet: $('hfDisableXet').checked,
      allowOnline: $('hfAllowOnline').checked,
      offline: $('hfOffline').checked
    };
  }
  function refreshHfState() {
    return api('/api/state').then(function (s) { S.state = s; syncHfForm(); });
  }
  function saveHf() {
    saveSettings({ hf: collectHfDraft() }, '下载设置已保存').then(function (j) {
      if (j) return refreshHfState();
    });
  }
  function fillHfMirror() {
    $('hfEnabled').checked = true;
    $('hfEndpoint').value = 'https://hf-mirror.com';
    $('hfDisableXet').checked = true;
    toast('已填入 HF-Mirror，点「保存下载设置」生效', 'ok');
  }
  function testHf() {
    var btn = $('btnTestHf'), prev = btn.disabled;
    btn.disabled = true;
    $('hfStatus').textContent = '正在测试下载源…';
    toast('正在测试下载源…', '');
    api('/api/hf/test', {
      draft: collectHfDraft(), proxyDraft: collectProxyDraft(),
      repo: ((S.state && S.state.hf && S.state.hf.repos) || [])[0]
    }).then(function (j) {
      $('hfStatus').textContent = j.message;
      toast((j.passed ? '✓ ' : '✗ ') + j.message, j.passed ? 'ok' : 'err');
      return j;
    }).catch(function (e) {
      $('hfStatus').textContent = '测试失败：' + e.message;
      toast('✗ 下载源测试失败：' + e.message, 'err');
    }).finally(function () { btn.disabled = prev; });
  }

  /* ── 「测试」按钮统一反馈（v1.2 修复：旧版 .then 无 .catch，
     /api/*\/test 返回 ok:false 时 api() 会 reject，界面完全静默）── */
  function collectTrDraft() {
    var k = $('trProvider').value;
    var p = (S.state.settings.translate.providers || {})[k] || {};
    var d = { url: $('trUrl').value.trim(), appid: $('trAppid').value.trim() };
    if (p.type === 'baidu' || p.type === 'youdao') d.secret = $('trKey').value;
    else d.apiKey = $('trKey').value;
    return d;
  }
  function collectAiDraft() {
    var k = $('aiProvider').value;
    var p = (S.state.settings.ai.providers || {})[k] || {};
    var d = { model: $('aiModel').value.trim(), apiKey: $('aiKey').value,
      temperature: parseFloat($('aiTemp').value) || 0.3,
      timeoutSec: parseInt($('aiTimeout').value, 10) || 90 };
    d[(p.type === 'rest' || p.type === 'dashscope') ? 'url' : 'baseUrl'] =
      $('aiBaseUrl').value.trim();
    return d;
  }
  function runServiceTest(btn, path, body, label, fmt, statusId) {
    var prev = btn.disabled;
    btn.disabled = true;
    toast('正在' + label + '…', '');
    // 长诊断（如 402 余额不足）放进常驻区，toast 几秒消失后仍能查到
    function setStatus(txt, ok) {
      if (!statusId) return;
      var el = $(statusId);
      el.hidden = false;
      el.className = 'cmd-box ' + (ok ? 'ok' : 'err');
      el.textContent = (ok ? '✓ ' : '✗ ') + txt;
    }
    if (statusId) { $(statusId).hidden = false; $(statusId).textContent = '正在' + label + '…'; }
    // api() 在 HTTP 非 2xx 或 j.ok===false 时 reject；这里 .then 处理成功、
    // .catch 处理「业务失败 + 网络失败」，两条路径都必定给可见提示。
    return api(path, body).then(function (j) {
      toast('✓ ' + fmt(j), 'ok');
      setStatus(fmt(j), true);
      return j;
    }).catch(function (e) {
      toast('✗ ' + label + '：' + e.message, 'err');
      setStatus(label + '：' + e.message, false);
    }).finally(function () { btn.disabled = prev; });
  }

  /* ── 事件绑定 ─────────────────────────────────────────────────── */
  function bind() {
    $('mainTabs').onclick = function (e) {
      var b = e.target.closest('[data-view]');
      if (b) switchView(b.getAttribute('data-view'));
    };
    $('modelSelect').onchange = function () {
      S.modelId = this.value; renderModelForms();
    };
    $('queueSelect').onchange = function () { S.queueId = this.value; };
    $('paramForm').onchange = null;
    $('decoderForm').addEventListener('input', function () {
      var m = modelById(S.modelId);
      if (m && m.supportsDecoder) {
        var v = readForm($('decoderForm'), decoderSchema);
        syncVisibility($('decoderForm'), decoderSchema, v);
        $('decodeSummary').textContent = '· ' + C.decodeSummary(v);
      }
    });
    $('fileInput').onchange = function () { readFiles(this.files); this.value = ''; };
    $('btnClearImgs').onclick = function () { S.images = []; renderThumbs(); };
    $('thumbs').onclick = function (e) {
      var x = e.target.closest('[data-del]');
      if (x) { S.images.splice(parseInt(x.getAttribute('data-del'), 10), 1);
               renderThumbs(); }
    };
    $('btnScan').onclick = function () {
      var p = $('folderPath').value.trim();
      if (!p) return toast('请填写图片文件夹绝对路径', 'err');
      api('/api/files/scan', { path: p, recursive: $('scanRecursive').checked })
        .then(function (j) {
          j.files.forEach(function (f) { S.images.push({ name: f.name, path: f.path }); });
          renderThumbs();
          toast('扫描到 ' + j.total + ' 张图片', 'ok');
        }).catch(function (e) { toast('扫描失败：' + e.message, 'err'); });
    };
    $('folderPath').onkeydown = function (e) {
      if (e.key === 'Enter') $('btnScan').click();
    };
    $('btnSubmit').onclick = submitTask;

    $('queueList').onclick = function (e) {
      var b = e.target.closest('[data-qact]'); if (b) queueAct(b);
    };
    $('taskList').onclick = function (e) {
      var b = e.target.closest('[data-tact]'); if (b) taskAct(b);
    };
    $('btnCloseDetail').onclick = function () {
      S.selectedTask = null; $('taskDetail').hidden = true;
    };
    $('btnAddQueue').onclick = function () {
      var n = prompt('新队列名称', '新队列');
      if (n) api('/api/queues/add', { name: n,
        batchSize: S.state.settings.engine.defaultBatchSize || 4 })
        .then(function () { toast('队列已创建', 'ok'); softRefresh(); });
    };
    $('btnClearCompleted').onclick = function () {
      if (!confirm('清空列表中已结束的任务？（历史记录保留）')) return;
      api('/api/tasks/clear', { withHistory: false }).then(function (r) {
        toast('已移除 ' + r.removedTasks + ' 个任务', 'ok'); softRefresh();
      });
    };
    $('btnRefresh').onclick = softRefresh;

    $('btnApplyFilter').onclick = refreshHistory;
    $('btnRefreshHistory').onclick = function () { S.selectedHistory = null;
      refreshHistory(); };
    // v1.1 修复：旧版只有「降序」和「筛选」按钮会触发刷新，四个下拉改完
    // 不会更新界面（后端其实已能正确过滤）。现在与降序保持同一交互：改即刷。
    ['hSort', 'hModel', 'hQueue', 'hStatus'].forEach(function (id) {
      $(id).onchange = function () { refreshHistory(); };
    });
    $('hDesc').onclick = function () {
      S.histDesc = !S.histDesc;
      this.textContent = S.histDesc ? '降序 ↓' : '升序 ↑';
      refreshHistory();
    };
    $('hKeyword').onkeydown = function (e) {
      if (e.key === 'Enter') refreshHistory();
    };
    $('hKeyword').onsearch = function () { refreshHistory(); };
    $('historyList').onclick = function (e) {
      var c = e.target.closest('[data-hid]');
      if (c) selectHistory(c.getAttribute('data-hid'),
                           c.getAttribute('data-htid'));
    };

    $('btnToggleAddModel').onclick = function () {
      var p = $('addModelPanel'); p.hidden = !p.hidden;
    };
    $('modelCards').onclick = function (e) {
      var b = e.target.closest('[data-mact]'); if (b) modelAct(b);
    };
    $('btnAddModel').onclick = addModel;

    $('btnSettings').onclick = function () { $('settingsMask').hidden = false; };
    $('btnCloseSettings').onclick = function () { $('settingsMask').hidden = true; };
    $('settingsMask').onclick = function (e) {
      if (e.target === this) this.hidden = true;
    };
    $('settingsTabs').onclick = function (e) {
      var b = e.target.closest('[data-tab]'); if (!b) return;
      Array.prototype.forEach.call(this.children, function (x) {
        x.classList.toggle('active', x === b); });
      ['tabTrans', 'tabAi', 'tabEngine', 'tabProxy', 'tabHf'].forEach(function (id) {
        $(id).hidden = id !== b.getAttribute('data-tab'); });
    };
    $('trProvider').onchange = syncTrForm;
    $('aiProvider').onchange = syncAiForm;
    $('btnSaveTr').onclick = saveTr;
    $('btnSaveAi').onclick = saveAi;
    $('btnSaveEngine').onclick = saveEngine;
    $('btnSaveProxy').onclick = saveProxy;
    $('btnTestProxy').onclick = testProxy;
    $('btnSaveHf').onclick = saveHf;
    $('btnTestHf').onclick = testHf;
    $('btnHfMirror').onclick = fillHfMirror;
    $('btnProxyClash').onclick = function () {
      $('pxEnabled').checked = true;
      $('pxHttpHost').value = '127.0.0.1';
      $('pxHttpPort').value = 7890;
      $('pxHttpsHost').value = '127.0.0.1';
      $('pxHttpsPort').value = 7890;
      if (!$('pxNoProxy').value.trim())
        $('pxNoProxy').value = '127.0.0.1,localhost,::1';
      toast('已填入 Clash 默认地址，点「保存代理设置」生效', 'ok');
    };
    // v1.2：带表单草稿（未保存的 Key / URL 也能测），且必定有可见反馈。
    $('btnTestTr').onclick = function () {
      runServiceTest(this, '/api/translate/test',
        { provider: $('trProvider').value, draft: collectTrDraft() },
        '测试翻译', function (j) {
          return j.provider + ' 可用 · ' + (j.sample || '') +
            ' · ' + j.elapsedMs + ' ms';
        });
    };
    $('btnTestAi').onclick = function () {
      runServiceTest(this, '/api/ai/test',
        { provider: $('aiProvider').value, draft: collectAiDraft() },
        '测试连接', function (j) {
          return j.provider + ' / ' + j.model + ' · ' + (j.sample || '') +
            ' · ' + j.elapsedMs + ' ms';
        }, 'aiStatus');
    };
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') {
        $('settingsMask').hidden = true;
      }
    });
    S.pollTimer = setInterval(softRefresh, 2500);
  }

  bind();
  renderThumbs();
  loadState(true).then(function () {
    toast('影境已就绪 · 服务仅监听 127.0.0.1', 'ok');
  });
})();
