# 影境 Caption Studio · v1.2.1：HF 下载源显式配置、JoyCaption 缓存诊断、402 余额提示

> 接着 v1.2（代理 / 三家 LLM / 测试反馈 / 全模块巡检）继续。本轮两件事：
>
> **A. 任务 25 连续三次「模型加载失败」**——日志里三条报错看起来是一团，其实是
> 三个互不相干的问题，其中两条被错误的提示语带偏了方向。
>
> **B. 阿里云百炼 / 通义千问「测试连接」报 HTTP 402 `Insufficient Balance`**——
> 用户问「是不是额度用完了」。答案是**是**，但旧版只把原始 JSON 丢进几秒就
> 消失的 toast，看不出该去哪儿处理；本轮把这类厂商错误翻译成能照着做的中文。
>
> v1.2 的代理、13 家 LLM、测试按钮反馈链路、v1.1.2 的旧工程 env 解析等全部保留。

---

## 一、任务 25 的三条报错，逐条拆开

### 第 1 条：连不上 hf-mirror.com？其实是**本地没文件**

```
RuntimeError: JoyCaption 找不到可用的 processor（preprocessor_config.json）
最后一次错误：OSError: We couldn't connect to 'https://hf-mirror.com' to load
this file, couldn't find it in the cached files and it looks like
fancyfeast/... is not the path to a directory containing a file named config.json.
```

**这是 transformers 的固定措辞，不等于网络故障。** worker 从 v1.1 起默认
`local_files_only=True`（纯离线加载）；本地缓存找不到文件时，transformers 会把
「我没找到本地文件」写成「We couldn't connect to ... couldn't find it in the
cached files」。于是「明明配了镜像 / 开了代理却还是连不上」——因为**它压根就没
打算联网**。

真正缺的是 JoyCaption 原版仓库里的 `preprocessor_config.json`：Beta One /
Alpha Two NF4 这类整合或量化权重仓经常不带该文件，程序会按
`processorRepoId → processorFallbackIds → 原版仓库` 依次回退，权重仍严格用你
选中的仓库（v1.1 已修，绝不偷偷换成另一个模型）。

**最容易踩的坑**：用 `hf download <repo> --local-dir <目录>` 平铺下载，文件确实
在硬盘上，但 worker 是按 repo id 去 `HF_HUB_CACHE/models--org--repo/snapshots/
<hash>/` 里找的，平铺目录**不在查找路径里**，于是「下了还是报找不到」。新版
生成命令时明确写了「**不要加 --local-dir**」。

> 顺带解释第二条日志里 `hf download John6666/...-nf4` 也被列进候选：那是
> `joy-nf4` 模型的 `processorRepoId` 回退链，把它当 processor 来源去试时会失败，
> 属于诊断信息，不是让你下载量化权重来当 processor。

### 第 2 条：`Converting from Tiktoken failed` —— 缺 `tokenizer.model`

```
ValueError: Converting from Tiktoken failed, if a converter for SentencePiece
is available, provide a model path with a SentencePiece tokenizer.model file.
```

JoyCaption 基于 Llama 3.1，tokenizer 是 Tiktoken 格式（只有
`tokenizer.json`），但某些仓库快照同时缺 `tokenizer.model`。transformers 构造
`AutoProcessor` 时尝试 slow→fast 转换，转换失败就抛这个错，跟账号、额度、
网络都没关系。

**修复**：新增 `joy_load_processor()`，首次失败且错误信息含
`Converting from Tiktoken failed` / `SentencePiece` 时，用
`use_fast=True` 直接读 `tokenizer.json` 重试，绕过 slow→fast 转换。其他异常
原样抛出，不掩盖真实问题。

### 第 3 条：Qwen2.5-VL 架构未注册 —— 这是**环境**问题，不是程序 bug

```
【影境诊断】Qwen2.5-VL 架构未注册
当前 worker 解释器：F:\CondaData\envs\h2ogpt\python.exe（transformers 4.48.3）
```

4.48.x 没有内置 `qwen2_5_vl` 架构，而
`Qwen2.5-VL-3B-Instruct-AWQ` 仓库不带 `auto_map` / remote code，所以
`trust_remote_code` 和 `AutoModelForCausalLM` 回退都补不齐。v1.1.2 已经给出
精确诊断与最小改动方案，**照着做即可**，本轮不改这条逻辑：

- 只给这一个模型指定装了 `transformers>=4.49` 的解释器：
  `set CAPTION_QWEN3B_PYTHON=<那个 env 的 python.exe>` 后重启；
  或在「模型」页把该模型的 python 填成绝对路径。
- 旧工程 v5.3.5 会自动找 `envs/qwen25`，影境 v1.1.2 起也会查找；
  旧 env 不在默认位置时设 `CAPTION_MODELS_DIR` 指向它的上级目录。
- 其余五个模型不用动。

> 三条报错分别属于「缓存缺失」「tokenizer 文件不全」「解释器版本不够」，
> 彼此没有因果关系。把第 1 条当成网络问题去反复调代理，是走错方向了。

---

## 二、HF 下载源：从「靠系统环境变量恰好继承」到「设置页显式注入」

### 根因

v1.2 的代理已经能注入 worker，但 `HF_ENDPOINT` / `HF_HUB_OFFLINE` /
`HF_HUB_DISABLE_XET` / `HF_TOKEN` / `HF_HUB_CACHE` 仍只能靠
`dict(os.environ)` 继承。双击 `start.bat`、Windows 服务、改完设置没重启时
很容易丢，于是出现「明明设了 HF_ENDPOINT，worker 还是不对」。

### 新增 `server/hf.py`（零第三方依赖）

| 能力 | 说明 |
|---|---|
| `normalize()` | 清洗 endpoint（补 `https://`、去尾斜杠）、缓存路径、布尔开关 |
| `env_overrides()` | 生成标准 HF 环境变量 + `CAPTION_HF_ONLINE` 内部开关；`enabled=false` 返回空字典，**不清除**系统已有变量 |
| `public_env()` | 界面预览用的变量列表，`HF_TOKEN` 永远显示为 `********` |
| `describe()` | 一行摘要，诊断日志与界面共用 |
| `download_commands()` | 可直接粘进 PowerShell 的补下命令；**明确不要加 `--local-dir`** |

### 三个生效点

1. **设置页**新增第 5 个页签「模型下载」：镜像地址、缓存目录、Token、
   禁用 Xet、允许在线补下、强制离线、一键填入 HF-Mirror、`测试下载源`、
   `保存下载设置`，以及一段**可直接复制的补下命令**（常驻显示，不会消失）。
2. **模型 worker**：`Worker.start()` 把 `env_overrides()` 显式注入子进程；
   启动时 stderr 会打印完整 HF 环境（endpoint / offline / Xet / 缓存目录 /
   查找根目录），排错不用再猜。`hf` 配置纳入 worker 指纹，保存后自动卸载重建。
3. **离线开关**：`fp_kwargs()` 新增 `hf_online()`。默认是纯离线；勾选
   「允许 worker 在线补下」后 `local_files_only=False`，缺的文件会真正去下载。
   `HF_HUB_OFFLINE=1` 优先级最高，强制保持离线。

`/api/hf/test` 用**当前表单草稿**（不落盘）按 `HF_ENDPOINT/api/models/<repo>`
探测下载源，并把「代理 + 下载源」一起带进去测，结论写进常驻状态行。

### 诊断文案改写

`humanize_error()` 新增两类：

- `We couldn't connect to ... cached files` → **「这是缓存缺失的固定措辞，
  不等于网络故障」**，并回显当前 `HF_ENDPOINT` / `HF_HUB_CACHE` /
  `local_files_only`，给出「去设置 → 模型下载复制命令」或「开在线补下」两条路。
- `Converting from Tiktoken failed` → 说明缺 `tokenizer.model`，告知程序已改用
  fast tokenizer 重试。

`load_joy()` 失败时的汇总错误也补上了当前下载源状态与「不要加
`--local-dir`」，不再只甩一串仓库名。

`tools/check_env.py` 现在会回显 `HF_ENDPOINT` / `HF_HUB_OFFLINE` /
`HF_HUB_DISABLE_XET` / `CAPTION_HF_ONLINE`，`HF_TOKEN` 只显示「有」不回显明文。

---

## 三、HTTP 402：是额度用完了，现在能直接看懂该怎么办

### 回答用户的问题

**是的，`Insufficient Balance` 就是账户余额不足 / 免费额度已用尽。**
不是 API Key 填错（那是 401），不是模型名错（400/404），也不是影境配置坏了。

阿里云百炼（OpenAI 兼容端点）与通义千问（DashScope 原生协议）**共用同一个
阿里云账号、同一把 API Key、同一份额度**，所以两家一起报 402 完全正常，不是
两个服务同时坏了。常见三种情况：

1. 账户欠费 / 余额为 0；
2. 新用户免费 Token 额度**到期**或用完，之后转按量计费，余额为 0 就返回 402；
3. Key 所属地域与 endpoint 不匹配（北京 `dashscope.aliyuncs.com` 与新加坡是
   两套 endpoint 与额度，不通用）。

去「阿里云百炼控制台 → 费用 / 账单 → 余额」确认，充值或换成有额度的 Key 后
直接再点「测试连接」即可，不用重启服务。

> 补一句容易误会的：「测试连接」会真实发一条极短请求（`Reply with exactly: OK`）
> 并产生微量计费，但额度是**此前**用完的，不是这一次测试耗尽的。

### 产品侧修复

旧版 `_http()` 只做 `f"HTTP {code}：{body[:350]}"`，界面 toast 几秒就消失，
用户看到的是一坨英文 JSON。本轮新增 `explain_http_error()`：

| 情况 | 现在给什么 |
|---|---|
| 402 / `insufficient balance` / 欠费 | 明确「不是 Key 填错」，百炼专属指引：共用额度、控制台查余额与免费额度有效期、地域区分、充值后直接重测、测试会微量计费 |
| 401 | Key 无效 / 失效，检查是否复制完整、是否属于当前地域 |
| 403 | 模型未开通 / 未实名 / 地域不一致 |
| 429 / rate limit | 限流或配额上限，稍后重试或提配额 |
| 404 | 端点少 `/v1` 或模型 ID 不在列表里 |
| 400 | 模型名 / 温度 / 协议类型不匹配 |

原始返回（含 `request id`）保留在末尾，方便找厂商客服。

前端把长诊断放进 AI 服务页的**常驻状态区** `aiStatus`（成功 / 失败分别着色），
toast 消失后仍能查到完整说明；`runServiceTest()` 增加可选 `statusId` 参数，
翻译 / 代理 / 下载源三个测试按钮行为不变。

---

## 四、逐文件改动

| 文件 | 改动 |
|---|---|
| `server/hf.py` | **新增**：下载源规范化 / 环境变量 / 脱敏预览 / 补下命令 |
| `server/services.py` | **新增** `explain_http_error()`；`_http()` 的 HTTPError 改走可行动诊断 |
| `server/settings.py` | `defaults()` 增加 `hf` 段；`_validate()` 规范化；`hf_cfg()`；掩码 `unmask` 对 Token 生效 |
| `server/engine.py` | `Worker` / `CaptionEngine` 接受 hf 配置；`set_hf()`；注入环境变量；纳入指纹；诊断日志 |
| `server/vision_worker.py` | `hf_online()` / `fp_kwargs()` 三态；`joy_load_processor()` fast tokenizer 回退；两类新诊断；JoyCaption 汇总错误带下载源状态；启动打印 HF 环境 |
| `server/http_server.py` | `apply_settings()` 同步 hf；`state` 回传 `hf`（脱敏）；`/api/hf/test` 草稿探测；`DRAFT_ALLOWED["hf"]` |
| `web/index.html` | 设置新增第 5 页签「模型下载」；AI 页新增 `aiStatus` 常驻区 |
| `web/app.js` | `syncHfForm()` / `collectHfDraft()` / `saveHf()` / `testHf()` / `fillHfMirror()`；`runServiceTest()` 支持 `statusId`；页签与事件绑定扩展 |
| `web/style.css` | `.cmd-box` 代码块、hidden / 成功失败配色、页签换行 |
| `tools/check_env.py` | 回显 HF 下载源变量，Token 脱敏 |
| `tools/audit.py` | 反馈链路增加 402 诊断检查；两项 HF 巡检（共 16 项） |
| `config/settings.example.json` | 同步 `hf` 段 |
| `tests/test_hf.py` / `test_http_errors.py` | **新增**：下载源、离线三态、worker 注入、402 全链路 |
| `tests/test_audit.py` | DOM / 路由 / 反馈 / HF / 402 静态契约 |
| 文档 | `CHANGELOG_v1.2.1.md`、两份 README、手册、`requirements.txt` |

---

## 五、你现在怎么用（最短路径）

1. **设置 → 代理**：勾启用 →「填入 Clash 默认 127.0.0.1:7890」→ 测试 → 保存。
2. **设置 → 模型下载**：点「填入 HF-Mirror」→ 勾「启用 HF 下载源设置」
   → 如需指定缓存目录填 `HF_HUB_CACHE` → 点「测试下载源」→ 点「保存下载设置」。
3. 从「模型下载」页**复制补下命令**到 PowerShell，执行（**不要加
   `--local-dir`**），把这两个原版仓库下到 HF 缓存：
   `fancyfeast/llama-joycaption-alpha-two-hf-llava`、
   `fancyfeast/llama-joycaption-beta-one-hf-llava`。
   缓存齐了再回任务 25 重试；或者勾选「允许 worker 在线补下」让它自己下。
4. **Qwen2.5-VL** 按诊断指定 `transformers>=4.49` 的解释器（或让它自动找
   `envs/qwen25`），其余模型不动。
5. **402**：去百炼控制台确认余额 / 免费额度有效期，充值后直接重测。

升级方式：解压覆盖 `caption-studio/` 后重启 `python app.py`。HF 下载源与代理
都默认关闭，旧配置自动合并出新字段，**不需要改任何已有 Key 或环境变量**。

---

## 六、验证

全量回归：**306 项 Python + 39 项前端 core + 30 项主题全绿**；
`python tools/audit.py` → **16/16 项通过**（含真实本地代理链路、HF 下载源
设置与脱敏、worker 注入 / 离线三态、402 错误全链路、全路由 HTTP 冒烟）。
从交付包解压后独立复跑同样全绿。

**诚实边界**：按约定**没有加载任何真实模型权重**，也没有调用任何真实付费
API。JoyCaption 的 fast tokenizer 回退用 fake transformers 验证；402 诊断用
本地 HTTP server 返回真实结构的响应体验证。真机能否推理，仍取决于你的
HF 缓存是否完整、`bitsandbytes` 是否装在对的解释器里、以及显卡显存。
