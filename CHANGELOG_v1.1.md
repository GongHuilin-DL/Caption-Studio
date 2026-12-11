# 影境 Caption Studio · v1.1 逻辑缺陷修复清单

> ⚠️ **本清单第 3 节关于「必须 transformers>=4.49 / 必须独立 env」的定性
> 与处置已被后续修订**：v1.1.1 撤销了运行时硬断言（正确），但误判为
> 「不需要独立 env」；v1.1.2 查明旧工程 `python="auto"` 会按名字自动找
> `envs/qwen25` / `envs/joy` / `envs/wd14`，影境原本没这一步。
> 证据链见 [CHANGELOG_v1.1.1.md](CHANGELOG_v1.1.1.md) 与
> [CHANGELOG_v1.1.2.md](CHANGELOG_v1.1.2.md)。
> 其余各节（历史筛选、dtype、processor 分离、余数批、全模块走查）均有效。

> 基线：`影境_CaptionStudio_v1.0_图像反推工作台_可直接git上传.zip`
> 本轮**只修逻辑 bug**：主题框架、界面结构、六个内置模型、队列/历史/后处理的功能定义
> 一概不变；没有新增功能页、没有改模型列表、没有删字段。
> 所有修复都用本地 mock 回归，不联网、不加载真实权重。

---

## 一、实测 5 个问题的定性

### 1. 历史记录：点「降序」立刻刷新，改另外 4 个过滤条件界面不动

**定性：前端事件绑定缺失 + 下拉被无谓重建，不是后端过滤失效。**

`web/app.js` 的 `bind()` 里只给「降序」按钮、`btnApplyFilter`、`btnRefreshHistory`
和关键词回车绑了刷新；`hSort` / `hModel` / `hQueue` / `hStatus` 四个 `<select>`
完全没有 `onchange`。后端 `/api/history` 的 `model/queue/status/keyword` 过滤一直是对的，
所以请求发出去能过滤，但「改完下拉」这个动作根本没触发请求。

还有一个隐蔽的二次问题：`refreshHistory()` 每次开头都调 `syncQueueFilter()`
重建 `hQueue.innerHTML`。在部分浏览器里这会重置选中值，于是查询串里的 `queue`
又悄悄变回空——即使点了「筛选」，看起来也像没生效。

**处置**

- 四个下拉统一绑定 `change → refreshHistory()`，与「降序」一致：改即刷；
  `hKeyword` 增加 `onsearch`（点搜索框的 × 也刷新）。
- `syncQueueFilter()` 改为**只在队列签名变化时重建**，且重建后显式恢复选中值；
  不再把用户刚选的条件冲掉。
- `refreshHistory()` 加 `histSeq` 请求序号，丢弃乱序返回的旧响应，避免快速连点时
  旧结果盖掉新结果。
- 新增 `#historySummary`：「共 N 条 / 当前显示 M 条 / 已生效筛选 / 当前排序」，
  后端 `/api/history` 回传 `filters`，界面能明确显示这次到底按什么条件查的。
- 轮询 `softRefresh` 在**记录数变化**时自动刷新历史（推理刚完成、删记录后不用手动点）。
- 后端 `/api/history` 的 `limit` 非法值不再 500；GET 路由统一把 `ValueError` 归为 400。

### 2. Florence-2-large：`Input type (float) and bias type (struct c10::Half) should be the same`

**定性：dtype 不一致，不是模型/权重问题。**

`load_florence()` 用 `torch_dtype=torch.float16` 加载权重，而 `AutoProcessor`
产出的 `pixel_values` 是 `float32`。旧版 `infer_florence()` 只做 `.to(model.device)`
搬设备、不改 dtype，视觉卷积层吃到 float32 输入 / fp16 卷积核就抛这个错。
Qwen2-VL 与 JoyCaption 的推理路径有同样隐患（Joy 旧版靠一句硬编码
`pixel_values.to(torch.bfloat16)` 打补丁）。

**处置**：新增 `to_model_inputs(model, inputs)`，从 `model.parameters()` 取实际
device 与 dtype，**只把浮点张量 cast 成模型 dtype**，整型张量（`input_ids`、
`attention_mask`、Qwen 的 `image_grid_thw`）只搬设备，列表/字符串原样透传。
三个生成式 inferer 全部改用它；Florence / Qwen / Joy 解码前统一 `.detach().cpu()`。
`humanize_error()` 对该异常补中文诊断。

### 3. Qwen2-VL-2B 正常，切到 Qwen2.5-VL-3B-Instruct-AWQ 报「不认识 qwen2_5_vl」

> ⚠️ **本节定性已被 v1.1.1 推翻**：其中「必须 >=4.49 / 必须独立 env /
> 删除 AutoModelForCausalLM 回退 / check_env 版本断言」四项已全部撤销；
> 「worker 配置复用错误」「显存互斥从未生效」两条诊断成立并保留。
> 完整证据链见 [CHANGELOG_v1.1.1.md](CHANGELOG_v1.1.1.md)。

**定性（v1.1 当时，已部分推翻）：版本三角形 + worker 配置复用错误 + 显存互斥开关从未生效。**

- `qwen2_5_vl` 架构需要 `transformers>=4.49`，而 Florence-2 被钉在 4.44.2。
  用户「先跑通 Qwen2-VL 再直接切 Qwen2.5-VL」时，两者共用同一个 `auto` 解释器，
  自然撞在 4.44.2 上。注册表原先还写死 `>=4.49,<4.52` 上限，会把 4.56 等
  能正常跑的版本也排除掉。
- `load_qwen25vl()` 旧版在 `ImportError` 时**静默回退** `AutoModelForCausalLM`，
  把「缺架构」变成更难懂的加载失败。
- 引擎 `_worker_for()` 只按 `model["id"]` 复用常驻 worker；改了 `repoId` /
  `revision` / `python` / processor 来源也不重启，界面换了配置、进程还跑旧模型。
- `settings.engine.exclusiveWorker` 默认 `True`，但代码里**从未读取**。8GB 显存下
  从 Qwen2-VL 切到另一个大模型时旧权重不释放，必然 OOM。

**处置（第 1、2、5 条已在 v1.1.1 撤销）**

- ~~版本上限去掉（`>=4.49`），`require_transformers()` 在 worker 里先校验版本，
  不兼容时给可操作中文提示~~ → **v1.1.1 删除整个版本门禁**。
- ~~删除 `AutoModelForCausalLM` 静默回退~~ → **v1.1.1 恢复**，这正是旧版本
  transformers 能加载 Qwen2.5-VL-AWQ 的路径，并补了 `trust_remote_code` 重试。
- 新增 `worker_fingerprint()`：把启动时固化的 `id / adapter / repoId / revision /
  quant / python / url / processorRepoId / processorFallbackIds` 纳入指纹，配置变了
  自动卸载旧 worker 重建（`params` / `decoder` 是每次请求传入的，不触发重启）。**保留**
- `exclusiveWorker` 真正生效：切到另一个生成式模型时先卸载上一个重型 worker
  （wd14 / mock / rest 不参与互斥）。**保留**
- ~~`tools/check_env.py` 补版本断言~~ → **v1.1.1 改回只打印版本、不做断言**。

> AWQ 权重量化内核（按模型卡装 `autoawq` 或 `gptqmodel==7.3.1`）属于外部依赖，
> 与 transformers 版本无关；软件只负责在缺失时给出可复制的安装命令。

### 4/5. JoyCaption 两个模型都报 `preprocessor_config.json` 不存在

**定性：processor 与权重被绑死在同一个仓库 + 静默换权重 + 本地路径被当成 HF repo id。**

报错里那串 `Checkout 'https://huggingface.co/H:\whisper-models\hub\...'` 是典型信号：
`from_pretrained()` 把 Windows 本地 snapshot 路径当成了 repo id。根因是 NF4
量化仓（`John6666/...-nf4`）通常不带 `preprocessor_config.json`，而旧版
`load_joy()` 用同一个 `repo` 同时加载 processor 和模型权重。

更严重的是**第 5 个问题**：`joy`（Beta One）在缺 `BitsAndBytesConfig` 时会把
`repo` 改成 `altModelIds[0]`，也就是静默换成 Alpha Two NF4 的权重——所以
Beta One 的报错路径里出现的却是 `alpha-two-hf-llava-nf4`。用户选的模型被偷偷换掉了。

**处置**

- 注册表为两个 JoyCaption 模型显式声明 `processorRepoId` 与
  `processorFallbackIds`：processor 优先从 `fancyfeast/llama-joycaption-alpha-two-hf-llava`
  （或 beta-one）原版仓库加载，**权重仍严格用用户所选的 repo**。
- `load_joy()` 改为 processor / model 两条独立解析路径，带候选回退与中文诊断；
  `altModelIds` 降级为「备用仓库提示」，**绝不再自动替换权重**。
- 缺 `bitsandbytes` 时明确报错（预量化 NF4 权重也需要它），不再绕路。
- `resolve_local_dir()` 新增「真实权重门禁」：只含 `config.json` / LFS 指针的
  0.00GB 快照不再被当成完整权重；离线且未命中时不再把本地路径传给 HF。
- ~~两代模型的 `transformersPin` 统一为 `>=4.49`~~ → v1.1.1 改为 `auto`（仅提示）。

> **仍需你本机做一次**：如果原版 processor 仓库也没下过，按报错里的
> `hf download fancyfeast/llama-joycaption-alpha-two-hf-llava` 补一次（只有配置/分词器，
> 不是 18GB 权重）。软件不会替你下载权重。

---

## 二、「任务数不是 batch 整数倍」怎么处理

**结论：余数单独成一批，正常推理、正常落历史，不丢图、不补空、不报错。**

切批公式是 `batchIndex = 图片序号 // batchSize`，按 `batchIndex` 分组逐批送进
`infer_batch`。例如 5 张 / batch=2 → `[2, 2, 1]` 三批；7 张 / batch=3 →
`[3, 3, 1]`；3 张 / batch=4 → `[3]` 一批。最后一批只带实际余数张图片，
worker 返回几条结果就写几条记录，引擎会校验 `len(results) == len(batch)`。

本轮新增回归把 `n ∈ {1,2,3,4,5,7} × batch ∈ {1,2,3,4}` 共 24 种组合全部跑通，
断言每张图都 `completed`、`progress=100`、历史条数正好等于图片数，并检查
5/2 的最后一批只有 1 条记录且文本、原图副本齐全。
「提交任务」的 toast 里显示的批数用的也是同一个切分函数，前后端口径一致。

---

## 三、全模块走查发现并修复的其它逻辑 bug

用户明确要求「其它没测到的功能也仔细分析」，逐模块走查后修了以下确定性缺陷。
**这些都不改变功能定义，只让既有行为符合预期。**

### `server/engine.py`（任务调度）

| 缺陷 | 后果 | 修复 |
|---|---|---|
| 删除队列时只改任务的 `queueId`，不把 `taskId` 追加到目标队列 `taskIds` | 迁移后的任务永远遍历不到，静默变孤儿 | 迁移时同步追加 |
| `reorder_queue` 接受任意 id | 同一任务可同时挂在两条队列，被重复执行 | 只接受本来就属于本队列的 id |
| `update_task` 允许任意 `status` 字符串 | 非法状态让任务永久卡住 | 白名单校验 |
| `queueBatch = len(tasks)+1` | 删过任务后批次号重复，历史按批次排序失真 | 取现有最大值 +1 |
| `cancel_task` 只处理 `pending`，漏掉 `running` | 飞行中的批次回来后任务被重新排回 queued 却无人处理 | 同时处理 running，重算计数与进度 |
| 收尾 `completed if failed==0 else completed` | 三元两分支相同，**全失败也标「已完成」** | 全失败标 `failed`，部分失败标 `completed` + 提示 |
| 收尾 `progress = 100*completed/total` | 有失败项时进度永远到不了 100 | 按已结束项（成功+失败+取消）计算 |
| 批次开始只改内存里的 `it.status` 不落盘 | 界面长时间显示「待处理」 | 锁内更新并 `_save()` |
| 取消后迟到的推理结果仍回写 | 已取消项被复活成 completed | `_finish_item` 检测取消状态直接丢弃 |
| `copy_image` 抛异常 | 原图副本写失败会连文本结果一起丢 | 捕获并记录，结果照常落盘 |
| `_fail_task` 硬写 `failed = total` | 与真实项状态、进度不一致 | 按实际状态统计 |
| 调度线程异常 / 进程被强杀后 `running` 无超时 | 任务永久僵死 | 空闲时跑看门狗，超时自动回 queued |
| `Worker._reader` 用 `self._q` 而非启动时那一代队列 | 旧进程 EOF 把「worker 已退出」投进新进程队列，协议错位 | 开头 `q = self._q` 绑定 |
| `exclusiveWorker` 从未被读取 | 切换大模型不释放显存 | 见问题 3 |

### `server/store.py`（历史与持久化）

- `history()` 的排序键按「首个非 None 值」猜类型：记录里同时存在字符串/数字或字段
  缺失时会 `str` 与 `int` 比较抛 `TypeError`；数值字段按字符串排还会出现 `10 < 9`。
  改为数值字段统一 `(0, float(v))`、字符串字段统一 `(1, str(v))`，永不串类型。
- 关键词搜索补 `taskName` 与 `error`（前端 `core.js filterRows` 早已支持，后端漏了）。
- `taskId` / `itemId` 直接拼路径，存在 `../` 穿越风险。新增 `safe_id()` 覆盖
  `get_item` / `save_item` / `append_derivative` / `delete_item` / `delete_task` /
  `get_task_record` / `task_dir`；HTTP 层把 `ValueError` 归为 400。

### `server/http_server.py`

- `/api/settings/reset` 只重置 `settings.data`，引擎仍持有旧的超时/互斥配置。
- GET 路由没有 `ValueError → 400` 分支，非法参数一律 500。
- `/api/history?limit=abc` 直接 500；现容错为 0，并回传 `filters` 供界面回显。

### `server/services.py`（翻译 / LLM）

- 百度、有道用 `appid + secret`，却被通用 `if needKey and not apiKey` 拦下：
  **凭证填全也报「需要 API Key / appid」**。改为按服务类型分别校验。
- DeepL 自动检测源语言时传 `source_lang=AUTO`，DeepL 会拒收；现省略该字段。
- Google 免费端点返回空/异常结构会 `IndexError`；现兜底成「返回空译文」的中文错误。
- `_http` 统一捕获 `socket.timeout` / `URLError.reason` 为超时文案。

### `server/settings.py` / `server/models.py`

- `bool("false") == True`：REST 或旧配置里的字符串 `"false"` 会把开关反向打开。
  `merge_runtime`、`decode_kwargs`、worker 侧统一改用 `truthy()`。
- `_validate()` 对非法 `font` / `defaultBatchSize` 直接 `int()` 抛 500；现钳回默认值，
  并归一化 `loadTimeoutSec` / `inferTimeoutSec`，避免字符串进到推理线程的 `float()`。
- `unmask()` 补列表递归，与 `mask()` 对称。
- `set_seed()` 对非整数种子容错，不再让整批失败。
- ~~`ADAPTER_DEPS` 里的 `>=4.49` 加引号~~ → v1.1.1 直接去掉版本锁；
  `joy` 的 deps 保留 `bitsandbytes`。

### `server/vision_worker.py`

- WD14 权重定位加真实权重门禁，避免命中只有元数据的快照后报看不懂的「权重不全」。
- `fail()` 错误信息从 900 字符放宽到 1800，版本/processor 的修复命令不会被截断。
- `main()` 异常统一走 `humanize_error()`，并正确识别依赖类错误。

### `web/app.js` / `web/index.html`

- 见问题 1。另外 `softRefresh` 现在会同步队列下拉，新增/删除队列后筛选选项不会过期。

---

## 四、明确未改动

主题系统（`web/theme.js` / `theme.css` / `style.css` 的 8 套预设、变量驱动逻辑）、
四个主视图结构、六个内置模型的 id / adapter / repoId、队列与任务的功能定义、
13 项解码策略、7 家翻译 + 3 种 AI 协议 + 13 套风格、记录字段结构、
`config/settings.json` 与 `data/` 的真实数据、git 上传流程。

`web/core.js` 的纯函数（切批 / 进度 / 排序 / 归一化）本轮无需改动：
它们本身正确，问题都出在「没被调用」或「后端口径不一致」。

---

## 五、验证

```
python tests/run_all.py
  Python 191 项 / core 39 项 / theme 30 项，全部通过
  其中 tests/test_v11.py 为 v1.1 专项 55 项、tests/test_capability_gate.py
  为 v1.1.1 的 13 项、tests/test_legacy_env.py 为 v1.1.2 新增 29 项
  （详见 CHANGELOG_v1.1.1.md / CHANGELOG_v1.1.2.md）
python -m py_compile app.py server/*.py tests/*.py tools/*.py   OK
node --check web/app.js web/core.js web/theme.js                OK
```

`test_v11.py` 全部使用本地 mock：假 torch 验证 dtype cast、假 transformers 验证
processor 回退与权重不被替换、真实 `vision_worker.py` 的 mock adapter 验证 24 种
非整数倍 batch 组合、本地 HTTP mock 验证翻译与路由。不需要联网、API Key、
任何真实权重或代理软件。

---

## 六、升级方式

解压覆盖旧的 `caption-studio/` 目录后重新 `python app.py` 即可。
`config/settings.json`、`config/models.json`、`data/` 都不在包内，覆盖不会丢失
设置、自定义模型、密钥与历史记录。

> ⚠️ 下面这份清单里的「建独立 env / 升级 transformers / 核对版本是否达标」
> 已被 **v1.1.1 作废**：不需要新建 env、不需要升级或降级 transformers。
> 详见 [CHANGELOG_v1.1.1.md](CHANGELOG_v1.1.1.md)。

实际仍可能需要的**外部**配置（与 transformers 版本无关）：

1. JoyCaption 若报找不到 processor → 按报错执行
   `hf download fancyfeast/llama-joycaption-alpha-two-hf-llava`。
2. Qwen2.5-VL AWQ 若报缺量化内核 → 按模型卡装 `autoawq` 或 `gptqmodel==7.3.1`。
3. JoyCaption NF4 若报缺 `bitsandbytes` → `pip install bitsandbytes accelerate`。
4. 可选跑一次 `python tools/check_env.py` 查看解释器与依赖（只打印版本，不断言）。

你原来跑通全部六个模型的环境（例如 transformers 4.48.3）直接继续用，不需要动。
