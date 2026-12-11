# 影境 Caption Studio · 使用手册

> 面向「多模型、多队列、批量图像反推、结果可复原」的本地工作台。
> 工程总览见 [README.zh-CN.md](../README.zh-CN.md)。

---

## 1. 启动

```bash
python app.py
python app.py --add-mock-model      # 追加演示模型，零权重零依赖
python app.py --port 9000 --data-dir "H:\caption-data"
python app.py --no-browser --config-dir "H:\cfg"
```

| 参数 | 作用 |
|---|---|
| `--port` | 端口，默认 8770 |
| `--data-dir` | 任务状态、记录、原图副本目录，默认 `./data` |
| `--config-dir` | 设置与自定义模型目录，默认 `./config` |
| `--add-mock-model` | 追加 `demo-mock`（adapter=mock）用于跑通全流程 |
| `--no-browser` | 不自动弹浏览器 |

服务只监听 `127.0.0.1`；`Ctrl+C` 退出时会保存状态与设置。

### 建议第一次这样跑

```bash
python app.py --add-mock-model
```

打开界面 → 「提交任务」选「演示模型（无需权重）」→ 选 3~5 张图、batch=2 → 提交 →
「队列与任务」看进度 → 「历史记录」点开一条 → 试翻译 / 润色 / 风格化 →
「主题设置」换一套外观。全部走通后再接真实模型。

---

## 2. 真实模型准备

### 2.1 六个内置模型

| id | 权重 | 依赖环境要点 |
|---|---|---|
| `wd14` | `SmilingWolf/wd-vit-tagger-v3` | onnxruntime + onnx + Pillow + numpy；CPU 即可 |
| `florence` | `microsoft/Florence-2-large` | torch + transformers（官方建议 4.44.2 配合锁定 revision，**仅参考**） |
| `qwen` | `Qwen/Qwen2-VL-2B-Instruct` | torch + transformers + qwen-vl-utils |
| `qwen3b` | `Qwen/Qwen2.5-VL-3B-Instruct-AWQ` | torch + transformers + qwen-vl-utils + AWQ 内核 |
| `joy` | `fancyfeast/llama-joycaption-beta-one-hf-llava` | torch + transformers + bitsandbytes（gated 权重） |
| `joy-nf4` | `John6666/llama-joycaption-alpha-two-hf-llava-nf4` | 社区预量化 4bit + bitsandbytes；processor 自动从原版仓库回退 |

**v1.1.2：不设 transformers 版本门禁，但 `python="auto"` 会自动找旧工程的独立 env。**

旧工程 v5.3.5 的 `vision.config.json` 里 `transformersPin` 只是文档建议、
运行时从不校验，加载靠能力探测（JoyCaption 用
`LlavaForConditionalGeneration`）。但关键是它的 `_resolve_python()` 在
`auto` 时会**按名字主动找** `envs/qwen25`、`envs/joy`、`envs/wd14`，
并读 `PA_VISION_<模型名>_PYTHON`；只有 Florence-2 / Qwen2-VL 走主进程。
影境 v1.1.2 起沿用同一套查找规则，所以**旧的 env 还在就什么都不用改**：

```powershell
# 方案 A：不用配，影境会自动找 envs/qwen25、envs/joy（项目同级目录 / conda envs）
# 方案 B：旧 env 在别处，指一下它的上级目录
set CAPTION_MODELS_DIR=F:\旧工程\models
# 方案 C：直接沿用旧工程变量名，或只给单个模型指定
set PA_VISION_QWEN3B_PYTHON=F:\CondaData\envs\qwen25\python.exe
set CAPTION_QWEN3B_PYTHON=F:\CondaData\envs\qwen25\python.exe
set CAPTION_JOY_PYTHON=F:\CondaData\envs\joy\python.exe
```

**为什么 qwen3b 需要另一个解释器**：4.48.x 的 transformers 没有注册
`qwen2_5_vl` 架构，而 `Qwen2.5-VL-3B-Instruct-AWQ` 的 `config.json` 写明
`transformers_version: 4.49.0.dev0` 且**不带 `auto_map`**，所以
`AutoModelForCausalLM` 回退和 `trust_remote_code` 都补不齐——这不是影境的
门禁，是库本身缺实现。只给这一个模型用 `>=4.49` 的解释器即可，
其余五个保持现状。

> 模型卡片现在会直接显示**实际使用的 python.exe 与来源**（「旧工程同名 env」
> /「环境变量 XXX」/「回退：启动 app.py 的解释器」）。改完环境变量要**重启服务**；
> worker 指纹已包含解析后的解释器，换了 env 会自动卸载重建。
> 跑 `python tools/check_env.py` 可一次看清每个模型用什么解释器、缺什么能力，
> 并给出可直接复制的修复命令。
>
> `设置 → 引擎与队列` 里的「显存互斥」默认开启：切到另一个生成式模型时会先
> 释放上一个模型的显存，8GB 显卡不会因两个大模型并存而 OOM。
> Qwen2.5-VL 的 AWQ 权重可能需要量化内核（`autoawq` / `gptqmodel==7.3.1`）；
> JoyCaption NF4 需要 `bitsandbytes`，安装时请用模型卡片上显示的那个
> `python.exe -m pip install`，避免装到别的解释器里。
> 完整证据链见 `CHANGELOG_v1.1.2.md`。

### 2.2 复用已有 HF 缓存

```powershell
set HF_HUB_CACHE=H:\whisper-models\hub
set HF_HUB_OFFLINE=1          # 可选：完全离线，缺权重就明确报错
```

worker 的权重查找顺序：项目 `models/<org--repo>` → HF hub cache 的 `snapshots/`
（按 mtime 取最新且必需文件齐全的）→ 离线 `snapshot_download` → 报错。
WD14 必需 `model.onnx` + `selected_tags.csv`；生成式模型必需 `config.json`
**且**目录里存在 >1MB 的真实权重文件，避免挑到只有元数据 / LFS 指针的
0.00GB 残缺 snapshot（v1.1 新增门禁）。

> **v1.1：processor 与权重分开找**。JoyCaption 的 NF4 量化仓常缺
> `preprocessor_config.json`，所以 processor 会从
> `fancyfeast/llama-joycaption-alpha-two-hf-llava`（或 beta-one）原版仓库加载，
> **模型权重仍严格用你选中的那个 repo**，不会把 Beta One 换成 Alpha Two。
> 若本机连原版仓库的配置也没下过，按报错里的提示执行：
> `hf download fancyfeast/llama-joycaption-alpha-two-hf-llava`
> （只有配置 / 分词器，不是 18GB 权重）。
> 缺 `bitsandbytes` 时现在会直接报可操作错误，不再静默换权重。

### 2.3 自检

```bash
python tools/check_env.py
python tools/check_env.py --json
```

输出每个模型**实际解析到的 python.exe 与来源**、该解释器里的 transformers /
torch 版本、是否有 `Qwen2_5_VLForConditionalGeneration` /
`LlavaForConditionalGeneration` / `bitsandbytes`、权重缓存是否命中，
以及「就绪 / 缺 X」结论和可直接复制的修复命令（用该模型自己的解释器拼）。
它**不加载任何权重、不做版本断言**，可以在配好 env 后反复跑。

### 2.4 演示模型 / 自定义 REST

`adapter=mock` 不需要任何依赖与权重；`adapter=rest` 把图片以 base64 POST 给你自己的服务，
适合未来接入新模型。两者都不会动 GPU。

### 2.5 模型下载源（v1.2.1 新增）

「设置 → 模型下载」把 HF 相关变量**显式注入模型 worker**，不再依赖「系统
环境变量恰好被子进程继承」。

1. 勾「启用 HF 下载源设置」→ 点「填入 HF-Mirror」（或手填其它镜像）。
2. 需要指定缓存位置时填 `HF_HUB_CACHE`；gated 仓库填 `HF_TOKEN`（界面掩码，
   掩码原样保存会保留磁盘真值）。
3. 建议保留「禁用 Xet」（`HF_HUB_DISABLE_XET=1`），避开 `xet-read-token` 404。
4. 点「测试下载源」验证当前代理 + 下载源能否访问 `/api/models/<repo>`，
   结论会常驻在状态行；点「保存下载设置」立即生效，已加载 worker 自动重建。

页面下方有一整段**可直接复制到 PowerShell 的补下命令**，例如：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:HF_HUB_DISABLE_XET = "1"
python -m pip install -U huggingface_hub
hf download fancyfeast/llama-joycaption-alpha-two-hf-llava
hf download fancyfeast/llama-joycaption-beta-one-hf-llava
```

> **千万不要加 `--local-dir`**。worker 按 repo id 去
> `HF_HUB_CACHE/models--org--repo/snapshots/<hash>/` 里找文件，平铺目录不在
> 查找路径里，会出现「下了还是报找不到」。

**离线 / 在线**：worker 默认**纯离线加载**（`local_files_only=True`）。缓存缺失
时 transformers 会写成 `We couldn't connect to ... couldn't find it in the
cached files`——这是固定措辞，**不等于网络故障**，也和代理、镜像通不通无关。
两条路任选其一：

- 按上面的命令把仓库下到 HF 缓存（推荐，缓存齐了可再勾「强制离线
  HF_HUB_OFFLINE=1」，避免每次启动联网探测）；
- 勾「允许 worker 在线补下」，让 worker 自己下载缺失文件（需要代理与镜像
  都配好）。

worker 启动时会把当前 `HF_ENDPOINT` / `HF_HUB_OFFLINE` /
`HF_HUB_DISABLE_XET` / `HF_HUB_CACHE` / 查找根目录打进 stderr，
排错可直接看诊断页。`tools/check_env.py` 也会回显这些变量（`HF_TOKEN`
只显示「有」，不回显明文）。

### 2.6 JoyCaption 4bit 量化（v1.2.2）

`joy`（Beta One，运行时 NF4）与 `joy-nf4`（Alpha Two，预量化 NF4）都依赖
bitsandbytes。加载后程序会**自动修复** SigLIP vision head 的
`out_proj`：4bit 加载会把它换成 `Linear4bit`（1-D 打包 uint8），而
`torch.nn.MultiheadAttention` 直接把该权重交给 `F.linear`，会报
`mat1 and mat2 shapes cannot be multiplied (1x1152 and 1x331776)`。
修复优先用 bnb 解包保留原数值，日志会打印：

```
[caption-worker] JoyCaption vision head：已修复 vision head out_proj：
  Linear4bit → nn.Linear（embed_dim=1152，shape=(331776,)，解包保留权重）
```

**不需要改任何设置**，也不需要重下权重、调显存或换 transformers 版本。
若仍报同样错误，把上面那行与完整 stderr 一起反馈。

> 该问题在 `John6666/llama-joycaption-alpha-two-hf-llava-nf4` 的上游讨论里
> 由仓库作者本人确认过（推理脚本未正式发布）。旧工程 v5.3.5 没有
> `joy-nf4` 这个模型，它用的是原版 BF16 权重 + 运行时 NF4 量化。

**可选的彻底方案**（自动修复已够用，以下只是想完全避开上游预量化仓库时）：

1. 下原版权重（约 18GB，gated，需先在 HF 网页同意 Llama 3.1 协议并配
   `HF_TOKEN`）：
   ```powershell
   hf download fancyfeast/llama-joycaption-alpha-two-hf-llava
   ```
2. 在 `config/models.json` 增加一个自定义模型（id 不能与内置重复）：
   ```json
   {
     "version": 1,
     "models": [
       {
         "id": "joy-alpha-two-runtime-nf4",
         "label": "JoyCaption Alpha Two · 原版 + 运行时 NF4",
         "adapter": "joy",
         "repoId": "fancyfeast/llama-joycaption-alpha-two-hf-llava",
         "processorRepoId": "fancyfeast/llama-joycaption-alpha-two-hf-llava",
         "processorFallbackIds": ["fancyfeast/llama-joycaption-alpha-two-hf-llava"],
         "quant": "nf4",
         "python": "auto",
         "gated": true
       }
     ]
   }
   ```
3. 重启服务，新模型会出现在「模型」下拉里。`quant:"nf4"` 会自动构造
   `BitsAndBytesConfig`，processor 与权重同源，不再跨仓库回退。

### 2.7 WD14 opset / bitsandbytes 依赖链（v1.2.3）

**WD14 报 `ai.onnx.ml opset 4`**：旧版兼容改写依赖 `onnx` Python 包，而 WD14
的 worker env 往往只装了 `onnxruntime / numpy / pillow`；一旦 `import onnx`
失败，程序会**静默跳过改写、直接加载原模型**，界面那句「建议升级
onnxruntime 或安装 onnx」其实把「程序没改写」说成了「环境缺包」。

v1.2.3 起改为**纯标准库流式改写 protobuf**（`server/onnx_compat.py`）：
图里没用 ML 域算子就删掉 `ai.onnx.ml:4` 声明，用了就降到官方支持的 opset 3；
副本写在 `_wd14_compat/`，按「路径+大小+mtime」缓存，外部数据自动挂到副本
目录，**HF 缓存里的原模型一个字节都不动**，写后还会自检。
**不用装 onnx、不用重下权重、不用动代理**，覆盖后重启即可。后端日志：

```
[caption-worker] WD14 opset: 零依赖生成 opset 兼容副本（移除未使用声明，1 条声明，原文件未改动）
[caption-worker] WD14 就绪：xxxxx 标签 · shape=...
```

若 ORT 仍拒，把这两行贴出来（也可能是 ORT 构建过旧，升级它即可）。

**bitsandbytes「装了但导入失败」**：Windows 上 triton 由 `triton-windows`
提供，triton 3.x 移除了 `triton.ops`，部分 bnb 版本仍会 import 它。表现是：

- JoyCaption 两个模型被误报「需要 bitsandbytes，但当前 worker 解释器没装」——
  因为 `ModuleNotFoundError` 属于 `ImportError`，旧版把它当成「没装」；
- Qwen2.5-VL-AWQ 报 `Failed to import transformers.integrations.bitsandbytes
  … No module named 'triton.ops'` —— AWQ 本来不需要 bnb，却被 transformers
  的 bnb 集成连带拖崩。

**重复 `pip install bitsandbytes` 修不好**，包装了，是依赖链坏了。现在诊断会
明确写「不是没装」，并给出排查命令：

```powershell
python tools/check_env.py
"F:\CondaData\envs\multi_vlm\python.exe" -m pip show bitsandbytes triton triton-windows
"F:\CondaData\envs\multi_vlm\python.exe" -c "import bitsandbytes; print(bitsandbytes.__version__)"
```

两条路线（**不要在 6 个模型共用的 env 里乱升级 transformers**）：

- **路线 A**：把 bnb 与 triton 换成相互匹配的版本，
  `-m pip install -U --force-reinstall bitsandbytes`（以 bnb 官方文档 / 模型卡为准）。
- **路线 B（绕开）**：给 Qwen2.5-VL-AWQ 单独建一个**不装 bitsandbytes** 的
  干净 env（装 `transformers>=4.49` + autoawq / gptqmodel），设
  `set CAPTION_QWEN3B_PYTHON=<该 env 的 python.exe>` 并重启，其余五个不动。
  JoyCaption 例外，它必须依赖 bnb，只能走路线 A 或换到旧工程 bnb 完好的
  joy env（`CAPTION_JOY_PYTHON` / `CAPTION_JOY_NF4_PYTHON`）。

**auto 解释器按能力挑选**：v1.2.3 起 `python=auto` 会收集候选 env 后，对
`qwen25vl / joy / wd14` 三个最易冲突的 adapter 逐个跑极短的导入探测，挑第一个
真正能用的；来源会显示在「模型」页与 `check_env.py` 的「来源」一行。
显式填写的 `python` 绝对路径仍最高优先、不探测；Florence / Qwen2-VL 解析逻辑
不变。若你已把模型 python 显式填成了坏 env，需要手动改或清空。

---

## 3. 模型参数与解码策略

### 3.1 参数表单

「提交任务」左侧按所选模型的 `paramsSchema` 自动生成表单。类型与裁剪：

| 类型 | 行为 |
|---|---|
| `int` / `float` | 数字输入，自动按 min/max 裁剪、按 step 步进 |
| `bool` | 复选框 |
| `select` | 下拉，非法值回退默认 |
| `textarea` | 自定义指令 / 长文本 |

常用字段：`maxNewTokens`、`imageMaxSide`、`tagThreshold`、`tagMaxCount`、
`includeRating`、`template`（flux/sdxl/danbooru/plain）、`task`（Florence）、
`chinese`（Qwen2.5-VL）、`revision`、`localFilesOnly`、`promptOverride`。

### 3.2 解码策略（13 项）

| 策略 | 生效参数 |
|---|---|
| `greedy` | `max_new_tokens`、`repetition_penalty`、`no_repeat_ngram_size`、`min_new_tokens`、`seed` |
| `sample` | 上述 + `temperature`、`top_p`、`top_k`、`typical_p`、`do_sample=True` |
| `beam` | 上述 + `num_beams`、`length_penalty`、`early_stopping` |

切到某策略时只显示相关字段（标题右侧实时显示摘要）。`seed=-1` 表示不固定随机种子。
**WD14 是判别式标签模型，没有生成 token 阶段**，解码区自动隐藏，参数里也只保留阈值/数量/评分。

所有参数与解码配置都会随每条记录落盘，历史详情可折叠查看完整 JSON 快照。

---

## 4. 图片导入与 batch

两种方式，可混用：

1. **选择图片（可多选）**：浏览器读成 dataURL，提交时由后端写入 `data/uploads/`。
2. **扫描目录**：粘贴本地绝对路径 → 后端递归扫描 png/jpg/jpeg/webp/bmp/gif/tif，
   直接把路径交给 worker，**不经过浏览器上传**，几百张图也快。

`batchSize` 决定「一次 `infer_batch` 送几张」：**队列有默认 batch，单个任务可覆盖**。
5 张图 + batch=2 → 3 批，历史里 `batchIndex` 为 0/0/1/1/2。

**任务数不是 batch 的整数倍时**：余数单独成一批，正常推理、正常落历史，
不丢图、不补空、不报错。切批公式是 `batchIndex = 图片序号 // batchSize`：
7 张 / batch=3 → `[3, 3, 1]`；3 张 / batch=4 → `[3]`（只有一批）。
最后一批只带实际余数张图片，worker 返回几条就写几条记录，引擎会校验
`结果条数 == 本批图片数`，不一致才判该批失败。
v1.1 回归把 `1/2/3/4/5/7 张 × batch 1/2/3/4` 共 24 种组合全部跑通，
断言每张图都完成、进度 100%、历史条数正好等于图片数。
提交任务时 toast 里的批数也用同一个切分函数，前后端口径一致。

> 显存不够就把 batch 调小（1 最稳）；WD14/CPU 模型可适当调大。
> 生成式模型里 JoyCaption 的 LLaVA 整合权重对多图 batch 支持有限，
> worker 内部逐张推理但对外仍是同一个 batch 接口。

---

## 5. 队列与任务管理

### 队列
- 新建 / 改名 / 设默认 batch / **暂停·恢复** / 删除。
- 删除队列时，未完成任务自动移到其它队列，不会丢。
- 「↑ 提前」把任务插到队列最前；也可以直接调 `/api/queues/reorder`。
- 调度顺序：只从 `running` 队列按 `taskIds` 顺序取 `queued` 任务；一个任务执行完才取下一个。

### 任务
- 状态：`queued → running → completed`，或 `canceled` / `failed`；含进度条与成功/失败计数。
- 操作：**查看明细**（每张图的状态、批次、文本）、取消、重试失败项、从列表移除、清空已结束。
- 「从列表移除」默认**保留历史记录**；需要连历史一起删可在「历史记录」里删整个任务。
- 服务重启：中途 `running` 自动回 `queued`，下次启动继续。

### 状态文件
`data/state/queues.json`、`data/state/tasks.json` 原子写入；每次变更都刷新。

---

## 6. 历史与复原

### 每条记录包含

| 组 | 字段 |
|---|---|
| 成果 | `text`、`raw`、`tags`、`rating`、状态、错误 |
| 原图 | `sourcePath`、`imagePath`（`data/records/<taskId>/images/` 里的副本） |
| 模型 | `modelId`、`modelName`、`adapter`、`repoId`、`modelSnapshot` |
| 参数 | `params`、`decoder`、`batchSize` |
| 分组 | `queueId`、`queueName`、`queueBatch`、`batchIndex` |
| 时间/资源 | `addedAt`、`startedAt`、`finishedAt`、`elapsedMs`、`peakVramMb` |
| 后处理 | `derivatives[]`（翻译 / AI / 手动编辑的衍生版本） |

### 排序与筛选
排序字段：完成时间、添加到队列时间、推理模型名、队列批次、队列名、推理耗时、图片名；
支持升降序。筛选：模型、队列、状态、关键词（文本 / 图片名 / 任务名 / 错误信息）。
删除：单条记录（连原图副本一起删）、整个任务的历史目录。

**v1.1 交互修复**：四个筛选下拉（排序字段 / 模型 / 队列 / 状态）现在**改完立即刷新**，
与「降序」按钮同一体验，不必再点「筛选」；关键词回车或点搜索框的 × 也会刷新。
筛选栏下方新增一行汇总：`共 N 条 · 已生效筛选 · 当前排序`，后端会把这次实际生效的
条件回传，界面显示的就是后端查的条件，不会再出现「过滤了却没更新」的错觉。
快速连点时有请求序号保护，旧响应不会盖掉新结果；推理完成或删除记录后，
轮询发现记录数变化会自动刷新列表。

数值字段（队列批次、推理耗时）按**数值**排序，不会再出现 `10 排在 9 前面`；
记录里字段类型混杂或缺字段也不会再让排序崩溃。

### 复原方法
打开历史详情 → 折叠区「完整推理参数与解码参数」→ 对照 `repoId` / `revision` /
`python` 与当时的权重 → 用同一模型、同一参数重新提交即可。
翻译与 AI 结果是**衍生版本**，原始反推文本永远不被覆盖。

---

## 7. 翻译配置

「设置 → 翻译服务」选厂商、填地址/密钥、点「测试翻译」。

| 厂商 | 需要什么 | 备注 |
|---|---|---|
| MyMemory | 无（可选 email） | 匿名约 5000 字符/日 |
| LibreTranslate | 无 / 可选 key | 公共实例可能限流，可自建 |
| Google 免费端点 | 无 | 非官方端点，稳定性不保证 |
| DeepL Free | API Key | 每月 50 万字符免费 |
| 百度翻译 | appid + secret | 已实现 MD5 签名 |
| 有道翻译 | appid + secret | 已实现 SHA-256 v3 签名 |
| 自定义 REST | url + 模板 + responsePath | `{{text}}` / `{{from}}` / `{{to}}` 占位符 |

历史详情里「翻译并替换」直接改编辑框，「译文追加」保留原文换行附译文；
点「把当前文本存为衍生版本」才写回记录。

**密钥安全**：`config/settings.json` 已 gitignore；界面读回为 `********`，
把掩码原样保存会保留磁盘真值，不会被星号覆盖。

### 7.1 测试按钮的行为（v1.2 修复）

点「测试翻译」会立刻弹「正在测试翻译…」，随后必定给一条结果：
`✓ 服务可用 · 示例译文 · 耗时` 或 `✗ 测试翻译：具体原因`。
AI 服务页的「测试连接」、代理页的「测试代理」同样处理（代理页还会把结论
常驻在页面的状态行里，不会几秒后消失）。

v1.1.2 及之前，这两个按钮的 `.then()` 没有 `.catch()`：后端一返回
`ok:false`（缺 Key / 地址不通 / 限流）或 HTTP 502，Promise 被吞掉，
界面**完全没有任何提示**——不是后端没返回，是前端把失败丢了。

另外，测试现在会**直接用表单里尚未保存的值**（url / API Key / Base URL /
模型名），不用先点「保存」再试；后端用白名单合并这些草稿，界面回传的
`********` 掩码不会覆盖磁盘真值，草稿也**不会写入** `settings.json`。

---

## 8. LLM 后处理与风格改写

「设置 → AI 服务」：OpenAI 兼容协议只需改 Base URL + 模型名，覆盖
OpenAI / Groq / DeepSeek / Moonshot / **阿里云百炼** / Ollama / llama.cpp server /
LM Studio / vLLM / **Cherry Studio 统一网关**；另有 **通义千问** 的 DashScope
原生协议、Anthropic `/v1/messages` 与通用 REST（`{{prompt}}` 模板 +
`responsePath`）。选中服务后，按钮下方会显示该服务的「接入提示」。

### 8.1 v1.2 新增的三家服务

| 服务 | 默认地址 | 协议 | 填什么 |
|---|---|---|---|
| 阿里云百炼（DashScope） | `https://dashscope.aliyuncs.com/compatible-mode/v1` | OpenAI 兼容 | 百炼 API Key；模型 `qwen-plus`，可改 `qwen-max` / `qwen-turbo` / `qwen3.7-plus` 等 |
| 通义千问（DashScope 原生） | `.../api/v1/services/aigc/text2text/text-generation` | 原生 `text-generation` | 与百炼**同一把** API Key；返回 `output.text` 或 `output.choices[0].message.content` 都能解析 |
| Cherry Studio 统一网关 | `http://127.0.0.1:23333/v1` | OpenAI 兼容 | 在 Cherry Studio「设置 → 统一网关」启动后复制 URL 与**网关 API 密钥**（不是上游厂商的 Key）；模型名填网关模型列表里的 ID（如 `provider:model`） |

### 8.2 全局代理设置（v1.2 新增）

「设置 → 代理」：

1. 勾「启用代理」→ 点「填入 Clash 默认 127.0.0.1:7890」（或手填 HTTP /
   HTTPS 各自的 IP 与端口；只填 HTTP 时 HTTPS 会沿用它的主机和端口）。
2. 点「测试代理」：会分别测两个端口的 TCP 连通性，并发一个外网 GET 验证
   转发链路；结论同时弹提示和常驻状态行。端口通但转发失败时会提示检查
   Clash 规则 / 上游连通性。
3. 点「保存代理设置」立即生效，**不需要重启服务**；已加载的模型 worker
   会自动卸载重建。

作用范围：翻译 / AI 后处理；模型 worker 的 HF 权重下载与自定义 REST 适配器
（可取消「同时注入模型 worker」）。「不走代理的地址」默认
`127.0.0.1,localhost,::1`，所以开了 Clash 之后 Ollama、LM Studio、vLLM、
Cherry Studio 网关这些本机服务仍然直连——这是最容易踩的坑。支持精确
主机名、后缀、`.example.com`、`*` 与 CIDR。

代理默认关闭；关闭时程序完全沿用原来的行为（仍读系统环境变量），
**不会清除**你机器上已有的代理设置。

### 8.3 HTTP 402 / 余额不足（v1.2.1）

「测试连接」报 `HTTP 402 Insufficient Balance`，**就是账户余额不足或免费额度
已用尽**，不是 API Key 填错（401）、不是模型名错（400/404），也不是影境坏了。

阿里云百炼（OpenAI 兼容端点）与通义千问（DashScope 原生协议）**共用同一个
阿里云账号、同一把 API Key、同一份额度**，所以两家一起报 402 是预期现象，
不是两个服务同时故障。按顺序查：

1. 阿里云百炼控制台 → 费用 / 账单 → 余额：是否欠费或余额为 0；
2. 新用户免费 Token 额度是否**到期**或用完（过期后转按量计费，余额为 0
   就返回 402）；
3. Key 所属地域：`dashscope.aliyuncs.com/compatible-mode/v1` 是北京地域，
   新加坡地域是另一套 endpoint 与额度，不通用。

充值或换成有额度的 Key 后，直接再点「测试连接」即可，不用重启服务。
> 「测试连接」会真实发一条极短请求（`Reply with exactly: OK`），会产生微量
> 计费；但额度是此前用完的，不是这一次测试耗尽的。

v1.2.1 起，这类错误不再只显示一坨英文 JSON：AI 服务页会把可行动说明放进
**常驻状态区**（toast 消失后仍查得到），末尾保留厂商 `request id`，方便找
客服。401 / 403 / 429 / 404 / 400 也分别给出对应处理方向。

四个动作：**润色**（修语法不改元素）、**扩展**（补光照构图材质）、
**丰富**（视觉层次与画质词）、**中文化**（通顺中文描述）。

13 套文生图风格，程序生成改写提示语，要求保留全部视觉元素、不新增人物、
严格按目标格式只输出正文：

| 家族 | 风格 |
|---|---|
| SD 系列 | SD1.5、SDXL、SD3/3.5、Pony·Illustrious |
| FLUX 系列 | FLUX.1/2、FLUX Krea |
| 千问 | Qwen-Image（结构化中英长描述、文字渲染友好） |
| 其它主流 | HunyuanImage、Kolors、Seedream、Midjourney、Ideogram |
| 标签类 | Danbooru Tag |

---

## 9. 主题设置

点顶栏「🎨 主题设置」：8 套内置预设（经典蓝 / 午夜蓝 / 石墨灰 / 森林绿 /
樱粉 / 琥珀 / 青瓷 / 紫罗兰），另可单独设：

- 明暗模式：浅色 / 深色 / **跟随系统（Windows 深浅色）**
- 主色、辅助色（Logo 渐变）
- 基准字号 13–24px（主要文字区随 rem 缩放）

调整时**实时预览**，「取消」回滚；「保存并应用」写入 `config/settings.json`，
**下次启动自动载入**。跟随系统由 `prefers-color-scheme` 驱动，系统切换时界面实时变化。

---

## 10. 新增自定义模型

「模型 → 新增模型」填写：

| 字段 | 说明 |
|---|---|
| `id` | 唯一英文 id，不能与内置重复 |
| `adapter` | `wd14` / `florence` / `qwen2vl` / `qwen25vl` / `joy` / `mock` / `rest` |
| `repoId` | HF 权重仓库；基于内置实现换权重时填 |
| `url` | 仅 `adapter=rest` 需要 |
| `python` | `auto` 或该 conda env 的 `python.exe` 绝对路径 |
| `paramsSchema` | JSON 数组，每项含 `key/type/label/default`，可选 `min/max/step/options/help/unit` |

示例见 [README.zh-CN.md](../README.zh-CN.md#自定义模型示例)。
`rest` 服务接收 `{"image":"data:image/png;base64,...","params":{...},"decoder":{...}}`，
返回 `{"text":"...","tags":[],"rating":{}}`。

新增后立刻出现在「提交任务」下拉里，参数表单会自动生成，**不需要改任何前端代码**。
「卸载 worker」可释放显存；删除模型只删注册表，不动权重文件。

---

## 11. 常见问题

| 现象 | 处理 |
|---|---|
| 任务一直排队不动 | 看「队列与任务」队列是否暂停；`/api/diagnostics` 看调度日志 |
| `模型加载失败：worker 握手失败` | 解释器路径不对 / 缺依赖；跑 `tools/check_env.py`，错误信息里会带 stderr 尾部 |
| Windows 上 worker 秒退且 stderr 空 | 本工程已用纯 ASCII 行协议 + `PYTHONUTF8=1` 规避 GBK/UTF-8 握手问题；若仍出现，看诊断页 `[caption-worker]` |
| WD14 报 `ValidateOpsetForDomain / opset 4` | **不是缺包、不用装 onnx、不用重下权重**。v1.2.3 起用纯标准库改写 protobuf，自动删掉未使用的 `ai.onnx.ml:4` 声明（用了 ML 算子就降到 3），副本写在 `_wd14_compat/`、原模型不动。覆盖重启即可；若仍报错看 `[caption-worker] WD14 opset:` 日志。详见 2.7 |
| JoyCaption 报「需要 bitsandbytes，但当前 worker 解释器没装」＋ Qwen2.5-VL-AWQ 报 `Failed to import transformers.integrations.bitsandbytes … triton.ops` | **同一个 env 里 bnb 装了但导入失败**（Windows 上 triton 3.x 移除了 `triton.ops`），不是没装，重复 `pip install` 修不好。AWQ 本来不需要 bnb，是被 bnb 集成连带拖崩。跑 `python tools/check_env.py` 看「bnb 可 import 是/否 · triton 有/无」，按 2.7 的路线 A（修版本）或路线 B（给 AWQ 单独用不装 bnb 的 env）处理 |
| `python=auto` 明明有旧工程 env，却挑到坏环境 | v1.2.3 起 auto 会按能力探测候选 env 并挑第一个能用的，来源写在「模型」页；若你在模型配置里**显式填了** python 绝对路径，探测不会覆盖它，需手动改或清空 |
| 任务一直「推理中 0%」、后面任务「排队中」 | 引擎是单调度循环，一个任务跑完才取下一个，**排队是预期行为**；0% 多半是首次加载 2B/8B 权重。任务卡片会显示「阶段：加载模型 / 批次 N 推理中」。看门狗 v1.2.3 起用心跳判定，合法长任务不会被误重置 |
| WD14 报 `Got invalid dimensions ... index 1 Got 3 Expected 448` | 输入布局问题；worker 会按 `session.get_inputs()[0].shape` 推断 NHWC/NCHW，并在维度报错时自动换布局重试 |
| `离线模式下未找到权重` | 设 `HF_HUB_CACHE` 指向你的缓存，或取消 `HF_HUB_OFFLINE=1` 后允许下载 |
| 推理超时 | 「设置 → 引擎与队列」调大「推理超时」；加载 18GB 权重时也要调大「模型加载超时」 |
| OOM / 显存不足 | 把该任务的 batch 调成 1；`joy` 改用 `joy-nf4` 预量化权重 |
| 翻译 / AI 报 502 | 状态条给的是具体原因：缺 Key、地址不通、超时、返回空译文；先在设置页点「测试」 |
| 点「测试翻译」没有任何提示 | v1.2 已修：旧版 `.then()` 漏了 `.catch()`，失败被静默吞掉。现在正在 / 成功 / 失败三种状态都有提示，且能直接测表单里未保存的 Key |
| 报 `We couldn't connect to 'https://hf-mirror.com' ... couldn't find it in the cached files` | **这不是网络故障**。worker 默认纯离线加载，这句是 transformers 对「本地缓存没这个文件」的固定措辞。去「设置 → 模型下载」复制补下命令把原版仓库下到 HF 缓存（**不要加 `--local-dir`**），或勾「允许 worker 在线补下」 |
| `hf download` 下了仓库，JoyCaption 仍说找不到 processor | 多半用了 `--local-dir` 平铺下载，或缓存目录与 worker 的 `HF_HUB_CACHE` 不一致。worker 只找 `models--org--repo/snapshots/<hash>`；用设置页的命令重下，并在「模型下载」里显式指定缓存目录 |
| JoyCaption 报 `Converting from Tiktoken failed` / 缺 `tokenizer.model` | v1.2.1 已修：Llama 3.1 的 tokenizer 是 Tiktoken 格式，`AutoProcessor` 现在会用 `use_fast=True` 直接读 `tokenizer.json`，跳过 slow→fast 转换。若仍失败请补下带完整 tokenizer 文件的原版仓库 |
| Qwen2.5-VL 报不认识 `qwen2_5_vl` | 见下表：`F:\CondaData\envs\h2ogpt` 的 transformers 是 4.48.3，没有该架构且 AWQ 仓不带 `auto_map`。只给这一个模型指定 `>=4.49` 的解释器，其余五个不动。这是环境问题，不是影境的版本门禁 |
| 任务里三条「模型加载失败」混在一起 | 三条分别是「缓存缺失」「tokenizer 文件不全」「解释器版本不够」，彼此无因果关系。不要把它们都当成网络问题去反复调代理 |
| JoyCaption 报 `mat1 and mat2 shapes cannot be multiplied (1x1152 and 1x331776)` | **不是显存不足、不是权重没下全、不是网络或版本问题**。4bit 量化把 SigLIP vision head 的 `out_proj` 换成 `Linear4bit`（1-D 打包 uint8），`nn.MultiheadAttention` 却把它当普通矩阵用。v1.2.2 已在加载后自动修复（解包或重建），**无需改任何设置**，覆盖后重启即可。详见 2.6；若仍报错，把后端 `[caption-worker] JoyCaption vision head：` 那行贴出来 |
| 怎么确认 vision head 修复是否生效 | 后端日志会打印 `[caption-worker] JoyCaption vision head：已修复 …`；显示「修复异常」或「不是 nn.MultiheadAttention」说明本机 vision tower 结构不同，需要按实际路径调整 |
| 阿里云百炼 / 通义千问测试连接报 `HTTP 402 Insufficient Balance` | **是余额不足 / 免费额度用完了**，不是 Key 填错。两家共用同一账号、同一把 Key、同一份额度，一起报 402 正常。去百炼控制台查余额与免费额度有效期，充值后直接重测；详见 8.3 |
| AI 测试的错误提示一闪就没了 | v1.2.1 起，长诊断（含 402 指引与厂商 `request id`）会常驻在 AI 服务页的 `aiStatus` 区块，toast 消失后仍可查看 |
| 本机开了 Clash 但翻译 / 下载仍连不出去 | 「设置 → 代理」勾启用并填 `127.0.0.1` + `7890`，测试通过后保存；不需要重启服务 |
| 开代理后连不上 Ollama / Cherry Studio 网关 | 把 `127.0.0.1` 放进「不走代理的地址」（默认已包含）；本机服务不能经代理转发 |
| Cherry Studio 网关报 401 | 用的是**网关 API 密钥**，不是上游模型厂商的 Key；在 Cherry Studio「设置 → 统一网关」里复制那份 |
| 重启后历史不见了 | 检查 `--data-dir` 是否和上次一致；记录默认在 `./data/records/` |
| 历史筛选改了没反应 | v1.1 已修：四个下拉现在改完立即刷新，汇总行会显示生效条件与条数；旧版只有「降序」和「筛选」按钮会触发 |
| Florence-2 报 `Input type (float) and bias type (...Half)` | v1.1 已修：浮点图像输入在喂入前自动 cast 成模型权重的 fp16/bf16，整型张量只搬设备。无需改权重或降版本 |
| Qwen2.5-VL 报不认识 `qwen2_5_vl` | 4.48.x 没有注册该架构，且 AWQ 仓库不带 `auto_map`，回退 / `trust_remote_code` 都补不齐。**只给这一个模型**用装了 `transformers>=4.49` 的解释器：设 `CAPTION_QWEN3B_PYTHON` 或 `PA_VISION_QWEN3B_PYTHON` 指向它并重启；旧工程若有 `envs/qwen25`，v1.1.2 会自动找到，无需手填。其余五个模型不用动 |
| 报 `JoyCaption 需要 transformers >=4.49，当前解释器是 4.48.3` | v1.1 误加的硬门禁，v1.1.1 已删除。这不是环境不兼容，直接重新加载即可 |
| JoyCaption 报缺 `bitsandbytes` | 用**模型卡片上显示的那个 python.exe** 执行 `"<python.exe>" -m pip install bitsandbytes accelerate`；或把 `CAPTION_JOY_PYTHON` 指向旧工程已装好 bnb 的 `envs/joy`。装到别的解释器里会「装了仍报错」 |
| 怎么确认影境到底用了哪个解释器 | 「模型」页每张卡片都显示实际 `python.exe` 与来源；也可跑 `python tools/check_env.py`，会逐模型打印解释器、来源、transformers 版本、是否有 qwen25 / llava 类与 bnb，并给出修复命令 |
| Qwen2.5-VL AWQ 报缺量化内核 | 按模型卡装 `autoawq` 或 `gptqmodel==7.3.1`；这是权重自带格式要求的外部依赖 |
| 从 Qwen2-VL 直接切另一个大模型就 OOM | v1.1 已修：显存互斥默认开启，切换时先卸载上一个重型 worker；wd14 / mock / rest 不参与互斥 |
| JoyCaption 报 `preprocessor_config.json` 不存在 | v1.1 已修：processor 自动从原版仓库回退，权重仍用所选模型。若原版仓库也没下过，按报错执行 `hf download fancyfeast/llama-joycaption-alpha-two-hf-llava` |
| 选了 Beta One，报错里却出现 Alpha Two NF4 的路径 | v1.1 已修：旧版缺 `bitsandbytes` 时会静默把权重换成 `altModelIds[0]`；现在明确报错且绝不换权重，请补装 `bitsandbytes` |
| 全失败的任务显示「已完成」 | v1.1 已修：全失败标 `failed`，部分失败标 `completed` 并提示可用「重试失败项」补跑；进度按已结束项算到 100% |
| 点「取消」后任务又跑起来 / 卡在排队 | v1.1 已修：取消会同时处理 `running` 项，飞行中迟到的结果不再回写；另有调度看门狗把异常中断的 running 任务自动放回队列 |
| 百度 / 有道填了 appid 和密钥仍提示需要 API Key | v1.1 已修：这两个服务按 `appid + secret` 分别校验，不再走通用 `apiKey` 检查 |

---

## 12. 数据与隐私

- 服务仅监听 `127.0.0.1`；除主动调用翻译 / AI、以及模型权重按需下载外不产生对外流量。代理地址与端口只保存在本地 `config/settings.json`，不发往任何第三方。
- 原图、上传图片、任务状态、历史全部在本地 `data/`；不上传词库或图片到任何模型厂商。
- `config/settings.json` 与 `data/` 均在 `.gitignore` 中，不会进入 git 仓库。
- 不含遥测、统计、自动更新。

## 13. 回归测试

```bash
python tests/run_all.py          # 全量回归
python tools/audit.py            # 全模块逻辑巡检（18 项，不加载权重）
python tools/audit.py --json     # 机器可读结果
python tools/check_env.py        # 逐模型解释器与依赖能力自检
```

361 项 Python（含真实 worker 子进程端到端、HTTP 全路由、历史排序、密钥脱敏、
7 家翻译、13 家 LLM、13 套风格、主题设置）+ 39 项前端 core + 30 项主题，
全部用本地 mock，不需要联网、权重或 API Key。

`tools/audit.py` 是 v1.2 新增、v1.2.3 扩到 18 项的**全模块逻辑巡检**：语法与
模块导入、设置默认值与脱敏、翻译 / LLM 全分支、前端 DOM 与 API 路由契约、
四个测试按钮的反馈链路（含 402 可行动诊断）、模型 adapter 覆盖、**真实本地
代理链路（含 noProxy 绕过）实测**、HF 下载源设置与 Token 脱敏、worker 注入 /
离线三态 / 诊断，以及全路由 HTTP 冒烟（含余数批与历史复原）。按约定
**不加载真实模型权重**。

- `tests/test_v11.py`：v1.1 的专项回归（历史筛选、dtype、余数批、队列状态机等）。
- `tests/test_capability_gate.py`：v1.1.1 起，用假 transformers 4.48.3 验证
  「不做版本门禁、按能力加载」；v1.1.2 增补「仓库无 auto_map 时不做无效重试」。
- `tests/test_legacy_env.py`：v1.1.2 新增 29 项，验证旧工程命名 env 自动发现、
  `PA_VISION_*_PYTHON` 兼容、解释器来源、`/api/state` 暴露真实 python、
  remote code 检测、按能力判定的 `check_env.py`。
- `tests/test_proxy.py` / `test_llm_providers.py` / `test_audit.py`：v1.2 新增，
  覆盖代理规范化 / bypass / opener / worker 环境变量、三家新服务与 DashScope
  原生协议、未保存草稿测试且不落盘、以及各模块的静态契约。
- `tests/test_hf.py` / `test_http_errors.py`：v1.2.1 新增，覆盖 HF 下载源规范化 /
  Token 脱敏 / 离线与在线三态 / worker 显式注入 / 补下命令，以及「真实 HTTP
  402 响应 → `test_ai()` → 前端常驻状态区」的完整链路（本地 server，不联网）。
- `tests/test_vision_head.py`：v1.2.2 新增，用 fake torch / fake bnb 验证
  「1-D 打包 uint8 权重 → 解包保留数值 → 2-D nn.Linear」的四条路径、
  诊断文案与 `load_joy()` 端到端接线。
- `tests/test_onnx_compat.py` / `test_bnb_diag.py`：v1.2.3 新增，手写
  protobuf 字节模型验证「删声明 / 降到 3 / 原文件不变 / 外部数据 / 缓存 /
  损坏输入不静默」；假包与假解释器验证 bnb `missing` vs `broken`、
  能力挑选 env 与心跳契约。
- `tests/test_audit.py` 的 `TestV123Contracts`：零依赖改写模块、
  bnb 健康探测、引擎探测与心跳、前端阶段显示的静态契约。

逐文件改动见 `CHANGELOG_v1.2.3.md`；旧版证据链见 `CHANGELOG_v1.2.2.md` /
`CHANGELOG_v1.2.1.md` / `CHANGELOG_v1.2.md` / `CHANGELOG_v1.1.md` /
`CHANGELOG_v1.1.1.md` / `CHANGELOG_v1.1.2.md`。
