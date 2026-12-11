# 影境 · Caption Studio

> **中文名：影境** ｜ **英文名：Caption Studio**
> 全称：影境 Caption Studio · 本地图像反推（图生文）工作台
> Python 3.9+ 标准库后端 + 原生 HTML/CSS/JS 单页界面，**零第三方依赖、无 npm、无构建**；服务只绑定 `127.0.0.1`。
> 英文文档：[README.md](README.md) ｜ 详细手册：[docs/USER_GUIDE.zh-CN.md](docs/USER_GUIDE.zh-CN.md)
> 修复清单：[CHANGELOG_v1.2.3.md](CHANGELOG_v1.2.3.md) ·
> [CHANGELOG_v1.2.2.md](CHANGELOG_v1.2.2.md) ·
> [CHANGELOG_v1.2.1.md](CHANGELOG_v1.2.1.md) ·
> [CHANGELOG_v1.2.md](CHANGELOG_v1.2.md) ·
> [CHANGELOG_v1.1.2.md](CHANGELOG_v1.1.2.md) ·
> [CHANGELOG_v1.1.1.md](CHANGELOG_v1.1.1.md) ·
> [CHANGELOG_v1.1.md](CHANGELOG_v1.1.md)

---

## v1.2.3：WD14 opset 零依赖改写 / bnb 误诊 / 解释器能力挑选（当前版本）

一次提交 6 个任务，看似三四种报错，其实只有**两条根因**：

- **WD14 报 `ai.onnx.ml opset 4`**：旧版兼容改写依赖 `onnx` Python 包，而
  WD14 的 worker env 往往没装它，于是**静默跳过改写、直接加载原模型**；
  界面那句「建议升级 onnxruntime 或安装 onnx」把「程序没改写」说成了
  「环境缺包」。新增 `server/onnx_compat.py`：用**纯标准库流式改写
  protobuf**，图里没用 ML 域算子就删掉该声明，用了就降到官方支持的
  opset 3；副本缓存、外部数据链接、写后自检，**原文件不动**。
  **不用装 onnx、不用重下权重、不用动代理**，覆盖重启即可。
- **两个 JoyCaption 报「缺 bitsandbytes」＋ Qwen2.5-VL-AWQ 报
  `Failed to import transformers.integrations.bitsandbytes … triton.ops`**：
  三条都指向 `F:\CondaData\envs\multi_vlm\python.exe`。bnb **装了但导入失败**
  （Windows 上 triton 3.x 移除了 `triton.ops`）；而
  `ModuleNotFoundError` 属于 `ImportError`，旧版把它当成「没装」，
  给出的 `pip install bitsandbytes` 根本修不好。AWQ 本来不需要 bnb，
  却被 transformers 的 bnb integration 连带拖崩。现在区分
  `missing` / `broken`，明确写「**不是没装，重复 pip install 不会解决**」，
  给出版本排查命令与「给 AWQ 单独用不装 bnb 的干净 env」的绕开路线。

另外：`auto` 解析解释器改为**按能力探测候选 env**（显式指定仍优先，
Florence / Qwen2-VL 不动）；`check_env.py` 输出
`bnb 可 import 是/否 · triton 有/无`；running 任务显示「阶段：…」；
看门狗改用心跳，合法长任务不再被误判僵死、重复入队。

详见 [CHANGELOG_v1.2.3.md](CHANGELOG_v1.2.3.md)。

## v1.2.2：JoyCaption 4bit 量化与 SigLIP vision head 冲突修复

```
RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x1152 and 1x331776)
  ... F.multi_head_attention_forward → linear(attn_output, out_proj_weight, ...)
```

**不是显存不足、不是权重没下全、不是网络、不是 transformers 版本，也不是参数
填错。** 这反而是进展：前几轮 JoyCaption 都卡在加载阶段（缺 processor /
`tokenizer.model` / `bitsandbytes` / 只有 LFS 指针），这次是第一次真正跑进
`generate()` 的 forward。

机理：SigLIP vision tower 的 pooling head 是 `torch.nn.MultiheadAttention`，
q/k/v 是裸 `in_proj_weight`（bnb 不动它），但 `out_proj` 是 `nn.Linear`，4bit
加载后被换成 `Linear4bit`（权重是 **1-D 打包 uint8**）。
`MultiheadAttention.forward` 把它直接交给 `F.linear`，于是 `1×1152` 乘上
`1×331776`。JoyCaption 官方 4bit 示例的做法就是把 `out_proj` 换回普通
`nn.Linear`；`John6666/...-nf4` 仓库作者本人也公开确认过这个 mat1/mat2
错误、并说明推理脚本从未正式发布。

v1.2.2 在模型加载后自动修复：检测异常权重 → 优先用 bnb 解包**保留原数值**
→ 解包不可用时重建该层（LLaVA 取 `hidden_states[-2]`，pooling head 的输出
不参与 caption，重建不影响结果）。运行时 NF4 与预量化 NF4 两条路径都覆盖，
日志打印 `[caption-worker] JoyCaption vision head：…`，并给这个错误专门的可
行动诊断。**不需要改任何设置，覆盖后重启即可。**

另如实更正：旧工程 v5.3.5 **没有 `joy-nf4` 这个模型**，它用的是原版 BF16
权重 + 运行时 NF4 量化；预量化仓库是影境额外加的内置模型，所以「旧工程所有
模型都能跑」不能为它背书。已去掉「8GB 显存主推」的误导说明，并在手册给出
可选的官方路径方案。详见 [CHANGELOG_v1.2.2.md](CHANGELOG_v1.2.2.md)。

## v1.2.1：HF 下载源 / 缓存诊断 / 402 余额提示

任务 25 连续三次「模型加载失败」看着像一团，其实是三件互不相干的事：

- **`We couldn't connect to 'https://hf-mirror.com' ... couldn't find it in
  the cached files` 不是网络故障**。worker 默认纯离线加载
  （`local_files_only=True`），transformers 把「本地没这个文件」写成这句固定
  措辞。设置新增第 5 个页签「**模型下载**」：显式把 `HF_ENDPOINT` /
  `HF_HUB_OFFLINE` / `HF_HUB_DISABLE_XET` / `HF_TOKEN` / `HF_HUB_CACHE` 注入
  worker（以前只能靠系统环境变量恰好被继承），一键填入 HF-Mirror、
  `测试下载源`、可直接复制的补下命令；命令里**明确不要加 `--local-dir`**——
  平铺目录不在 worker 查找的 `models--org--repo/snapshots/<hash>` 路径里。
  另有「允许 worker 在线补下」开关，勾选后缺文件才真正去下载。
- **`Converting from Tiktoken failed`**：JoyCaption 是 Llama 3.1（Tiktoken），
  部分快照缺 `tokenizer.model`。现在 `AutoProcessor` 会用 `use_fast=True`
  重试，跳过 slow→fast 转换。
- **Qwen2.5-VL `qwen2_5_vl` 未注册**（transformers 4.48.3）：是解释器版本
  不够，不是程序 bug。v1.1.2 已给出精确诊断，只给这一个模型指定
  `>=4.49` 的解释器即可，其余五个不动。

**HTTP 402 `Insufficient Balance` 就是账户余额不足 / 免费额度已用尽**，不是
API Key 填错（那是 401）。阿里云百炼与通义千问原生协议共用同一个账号、
同一把 Key、同一份额度，所以两家一起报 402 是预期现象。现在会给出可行动的
中文说明（控制台查余额与免费额度有效期、北京 / 新加坡地域区分、充值后直接
重测、测试会微量计费），并保留厂商 `request id`；AI 服务页新增常驻状态区，
toast 消失后仍查得到。401 / 403 / 429 / 404 / 400 同样处理。

详见 [CHANGELOG_v1.2.1.md](CHANGELOG_v1.2.1.md)。

## v1.2：代理 / 三家 LLM 服务 / 测试反馈 / 全模块巡检

- **可配置代理**：设置新增「代理」页，HTTP / HTTPS 分别填 IP 与端口（一键填入
  Clash 默认 `127.0.0.1:7890`），支持「不走代理」清单（默认绕过
  `127.0.0.1` / `localhost` / `::1`，开了代理仍能连本机 Ollama、
  LM Studio、Cherry Studio 网关）、`测试代理` 自检。同时作用于翻译 / AI
  后处理与模型 worker（HF 权重下载、自定义 REST 适配器）。默认关闭，
  升级后原有网络行为不变。
- **新增三家 LLM 服务**（共 13 家）：阿里云百炼（DashScope OpenAI 兼容）、
  通义千问（DashScope 原生 `text-generation` 协议）、Cherry Studio 统一网关。
  AI 服务页直接显示各家接入提示。
- **修复「测试翻译」无提示**：前端 `.then()` 没有 `.catch()`，后端返回
  `ok:false` / HTTP 502 时 Promise 被吞掉。现在三个测试按钮必定给可见反馈，
  并且可以**直接测表单里尚未保存的 Key / 地址**（白名单合并，不落盘）。
- **全模块逻辑巡检**：`python tools/audit.py` 跑 18 项离线检查，含真实本地
  代理链路与 `noProxy` 绕过实测、全路由 HTTP 冒烟；按约定**跳过真实模型推理**。

详见 [CHANGELOG_v1.2.md](CHANGELOG_v1.2.md)。

## v1.1.2：沿用旧工程 env

v1.1 曾把文档建议升级成 `>=4.49` 运行时硬断言，v1.1.1 已撤销——这部分是对的。
但 v1.1.1 说「不需要独立 env」是错的：旧工程 `python="auto"` 会**按名字主动找**
`envs/qwen25`、`envs/joy`、`envs/wd14`（见其 `_ENV_NAMES` / `_resolve_python`），
而影境的 `auto` 只会回退到启动服务的解释器，于是 qwen3b 落到 4.48.3（无
`qwen2_5_vl` 实现）、joy 落到没装 `bitsandbytes` 的主环境。

v1.1.2 补齐同一套查找规则、兼容 `PA_VISION_*_PYTHON`，并在模型卡片显示
**实际使用的 python.exe 与来源**；`tools/check_env.py` 升级为逐模型能力诊断。
旧的 `qwen25` / `joy` env 还在就什么都不用改。另外去掉了 v1.1.1 那个无效的
`trust_remote_code` 重试（AWQ 仓库不带 `auto_map`，重试必然二次失败）。
详见 [CHANGELOG_v1.1.2.md](CHANGELOG_v1.1.2.md)。

## v1.1.1：撤销版本硬门禁

不设运行时版本门禁、不锁 transformers 版本；撤销 v1.1 的硬断言。

## v1.1：逻辑缺陷修复（不改主题框架与功能）

- **历史筛选**：排序字段 / 模型 / 队列 / 状态四个下拉改完立即刷新，新增条数与生效条件汇总；不再出现「过滤了却没更新到界面」。
- **Florence-2**：`Input type (float) and bias type (struct c10::Half)` 是浮点图像输入与 fp16 权重 dtype 不一致，现统一在喂入前按模型参数 dtype 转换；Qwen / JoyCaption 同步修好。
- **Qwen2.5-VL**：保留 `worker` 配置指纹重建与显存互斥；v1.1 曾误加的版本硬门禁与「删除回退」已在 v1.1.1 撤销。
- **JoyCaption 两代**：`preprocessor_config.json` 从原版仓库回退加载，**权重仍严格用所选仓库**；不再因缺 `bitsandbytes` 把 Beta One 偷换成 Alpha Two NF4；v1.1.1 撤销其版本硬门禁。
- **余数批**：任务数不是 batch 整数倍时，余数单独成一批正常推理，不丢图、不补空（24 种组合已回归）。
- 另修复队列迁移丢 taskId、取消 running 项、全失败仍标「已完成」、进度算不到 100%、数值字段字典序排序、路径穿越、百度/有道凭证误拦等确定性缺陷。

详见 [CHANGELOG_v1.1.md](CHANGELOG_v1.1.md)。

---

## 一句话介绍

影境（Caption Studio）是本地图像反推工作台：内置与「提示词工坊 v5.3.5」一一对应的 6 个视觉模型，支持自定义新增模型、模型参数与解码策略可视化配置、batch 批量推理、多任务队列与队列/任务管理、历史持久化与完整参数复原、多家免费翻译、云端或本地 LLM 润色与文生图风格改写，并内置 8 套 UI 主题。

---

## 与提示词工坊 v5.3.5 的模型对照

| 模型 id | 权重仓库 | 原工程通道 | 本工程 adapter |
|---|---|---|---|
| `wd14` | `SmilingWolf/wd-vit-tagger-v3` | subprocess / ONNX CPU | `wd14` |
| `florence` | `microsoft/Florence-2-large` | inprocess（能力探测） | `florence` |
| `qwen` | `Qwen/Qwen2-VL-2B-Instruct` | inprocess（能力探测） | `qwen2vl` |
| `qwen3b` | `Qwen/Qwen2.5-VL-3B-Instruct-AWQ` | subprocess（回退 AutoModelForCausalLM） | `qwen25vl` |
| `joy` | `fancyfeast/llama-joycaption-beta-one-hf-llava` | subprocess / NF4 | `joy` |
| `joy-nf4` | `John6666/llama-joycaption-alpha-two-hf-llava-nf4` | 备选预量化权重 | `joy` |

同时继承原工程踩过的四层修复：**离线优先找 HF 缓存**、**纯 ASCII 行协议避开 Windows GBK 握手崩溃**、**WD14 `ai.onnx.ml` opset 4 兼容副本**、**WD14 NHWC/NCHW 输入布局自适应**。

> 本软件**不捆绑任何模型权重**。请复用你已有的 HF 缓存（例如设
> `HF_HUB_CACHE=H:\whisper-models\hub`），或按需 `hf download <repo>`。

---

## 快速启动

```bash
python app.py
# 先跑通全流程（追加一个无需权重/依赖的演示模型）
python app.py --add-mock-model
# 自定义数据目录 / 端口
python app.py --data-dir "H:\caption-data" --config-dir "H:\caption-config" --port 9000
```

Windows 双击 `start.bat`；Linux / macOS / WSL 用 `./start.sh`。
打开 <http://127.0.0.1:8770/>。

**真实模型前提**：不同模型的 transformers / torch 版本互斥，建议为每个模型建独立 conda env，
并在「模型」页或 `config/models.json` 里把 `python` 指向该 env 的 `python.exe`；
也可用环境变量 `CAPTION_WD14_PYTHON`、`CAPTION_JOY_PYTHON`、`CAPTION_QWEN3B_PYTHON` 等覆盖。
`python tools/check_env.py` 可一次性查看每个模型解析到哪个解释器、依赖是否齐、权重缓存是否命中。

---

## 功能一览

### 模型与参数
- **模型注册表**：6 个内置 + 任意自定义；自定义写入 `config/models.json`，重启仍在。
- **参数自动生成表单**：每个模型声明 `paramsSchema`，界面按 `int / float / bool / select / textarea` 自动渲染，按 `min/max` 裁剪。
- **解码策略可配**：`greedy / sample / beam`，以及 `temperature / top_p / top_k / typical_p / repetition_penalty / num_beams / length_penalty / early_stopping / no_repeat_ngram_size / min_new_tokens / seed` 共 13 项；按策略动态显隐。WD14 无生成阶段，自动隐藏。
- **自定义模型**：选内置 adapter 换 `repoId`，或用 `rest` 接任意新图像反推 HTTP 服务；可自定义参数 schema，无需改前端。

### 任务队列
- 多队列，分别**暂停 / 恢复 / 改名 / 设 batch / 删除 / 调整任务顺序**。
- 每个任务支持**单张或多张图片**；按 `batchSize` 自动切批，一次 `infer_batch` 送进模型。
- 每个模型一个**常驻 worker 进程**，跨任务复用，不会每批重载 18GB 权重。
- 任务可**取消 / 重试失败项 / 从列表移除 / 清空已结束**；状态与进度实时可见。
- 服务重启后 `running` 自动回 `queued`，不丢任务。

### 历史与复原
- 每张图片完成后持久化一条记录：**生成文本、原图副本、模型全快照、推理参数、解码参数、batch 序号、队列批次、入队/完成时间、耗时、显存峰值、tags、rating**。
- 支持按**完成时间 / 入队时间 / 模型名 / 队列批次 / 队列名 / 耗时 / 图片名**排序，按模型 / 队列 / 状态 / 关键词筛选，单条或整任务删除。
- 翻译与 AI 后处理的结果可**回存为衍生版本**，原始反推文本永不被覆盖。

### 后处理
- **7 家翻译**：MyMemory、LibreTranslate、Google 免费端点、DeepL Free、百度、有道、自定义 REST；可「翻译并替换 / 译文追加」。
- **LLM**：OpenAI 兼容全家桶（OpenAI / Groq / DeepSeek / Moonshot / Ollama / llama.cpp / LM Studio / vLLM）、Anthropic、通用 REST；动作有**润色 / 扩展 / 丰富 / 中文化**。
- **文生图风格改写**：SD1.5 / SDXL / SD3 / Pony·Illustrious / FLUX.1·2 / FLUX Krea / **Qwen-Image（千问）** / HunyuanImage / Kolors / Seedream / Midjourney / Ideogram / Danbooru，共 13 套；提示语由程序按目标模型格式自动生成。

### 主题与设置
- 内置 **8 套主题**：经典蓝、午夜蓝、石墨灰、森林绿、樱粉、琥珀、青瓷、紫罗兰；另可自选明暗（含**跟随系统 Windows 深浅色**）、主色、辅助色、基准字号。
- 所有设置（主题 / 翻译 / AI / 引擎参数）写入 `config/settings.json`，**启动时自动载入**；密钥界面回显掩码，原样保存不会覆盖真值。

---

## 界面四步

1. **提交任务**：选模型 → 表单里改参数与解码策略 → 选队列、设 batch → 拖入/选择图片，或粘贴本地目录路径「扫描目录」→ 提交。
2. **队列与任务**：看队列状态、进度条、每张图的批次与结果；暂停队列、取消任务、重试失败项。
3. **历史记录**：排序筛选 → 点开记录看原图、完整参数快照 → 翻译 / AI 润色 / 风格化 → 存为衍生版本。
4. **模型 / 设置**：新增自定义模型、指定独立 Python 解释器；配置翻译与 LLM 服务、主题。

---

## 自定义模型示例

在「模型 → 新增模型」里填，或直接写 `config/models.json`：

```json
{
  "id": "my-tagger", "label": "我的反推服务", "adapter": "rest",
  "repoId": "", "url": "http://127.0.0.1:9000/caption", "python": "auto",
  "paramsSchema": [
    {"key": "maxNewTokens", "type": "int", "label": "最大 token",
     "default": 384, "min": 16, "max": 2048, "step": 16},
    {"key": "detail", "type": "bool", "label": "详细模式", "default": true}
  ]
}
```

`rest` 服务会收到 `{"image":"data:image/png;base64,...","params":{...},"decoder":{...}}`，
返回 `{"text":"...","tags":[...],"rating":{...}}` 即可。
若基于内置实现换权重，把 `adapter` 设为 `qwen2vl` / `qwen25vl` / `joy` / `florence` / `wd14` 并填 `repoId`，无需写新推理代码。

---

## 测试

```bash
python -m unittest discover -s tests -p "test_*.py" -v   # 361 项
node tests/test_core.js                                   # 39 项
node tests/test_theme.js                                  # 30 项
python tests/run_all.py                                   # 一次跑完
python tools/audit.py                                      # 18 项全模块逻辑巡检
```

包含**真实 worker 子进程**端到端（batch 切分、参数穿过进程边界、记录落盘、worker 复用、加载失败处理）与全部 HTTP 路由；翻译/AI 用本地 mock，测试不需要联网、不需要权重、不需要 API Key。

`tests/test_v11.py` 是 v1.1 新增的 55 项专项回归：假 torch 验证 dtype cast、
假 transformers 验证 processor 回退与「权重不被替换」、24 种非整数倍 batch
组合、历史筛选前后端契约、worker 指纹 / 显存互斥、队列迁移 / 取消 / 全失败 /
迟到结果 / 路径穿越 / 数值排序 / 翻译凭证。

`tests/test_capability_gate.py` 是 v1.1.1 的 13 项：用假 transformers
4.48.3 验证无版本门禁、JoyCaption 直接加载、Qwen2.5-VL 回退
`AutoModelForCausalLM`，以及仓库无 `auto_map` 时不做无效重试而给精确诊断。

`tests/test_legacy_env.py` 是 v1.1.2 新增的 29 项：旧工程命名 env 自动发现、
`PA_VISION_*_PYTHON` 兼容、解释器来源、`/api/state` 暴露真实 python、
remote code 检测、按能力判定的环境自检。

`tests/test_proxy.py` / `test_llm_providers.py` / `test_audit.py` 是 v1.2 新增：
代理规范化 / bypass / opener / worker 环境变量注入、三家新服务（含 DashScope
原生请求与三种返回形态）、未保存草稿测试且不落盘，以及 DOM / 路由 / 服务分支 /
测试反馈链路的静态契约。

`tests/test_hf.py` / `test_http_errors.py` 是 v1.2.1 新增：HF 下载源规范化 /
Token 脱敏 / 离线与在线三态 / worker 显式注入 / 补下命令，以及「真实 HTTP 402
响应 → `test_ai()` → 前端常驻状态区」的完整链路（本地 server，不联网）。

`tests/test_vision_head.py` 是 v1.2.2 新增：用 fake torch / fake bnb 复现
「1-D 打包 uint8 权重 → 解包保留数值 → 2-D nn.Linear」，覆盖损坏判定、
解包失败回退、健康层跳过、诊断文案，以及 `load_joy()` 的端到端接线。

`tests/test_onnx_compat.py` / `test_bnb_diag.py` 是 v1.2.3 新增：手写
protobuf 字节模型验证「删声明 / 降到 3 / 原文件不变 / 外部数据 / 缓存 /
损坏输入不静默」；假包与假解释器验证 bnb `missing` vs `broken`、
能力挑选 env、心跳契约。`python tools/audit.py` 现为 18 项离线检查。

## 目录结构

```
caption-studio/
├── app.py                         入口
├── server/
│   ├── models.py                  6 内置模型 / 参数与解码 schema / 自定义模型
│   ├── vision_worker.py           真实推理 worker（6 adapter + mock + rest）
│   ├── engine.py                  多队列调度 / batch / worker 常驻 / 任务管理
│   ├── store.py                   历史持久化 / 排序 / 删除 / 原图副本
│   ├── services.py                7 家翻译 / 13 家 LLM / 13 套风格 / HTTP 错误诊断
│   ├── proxy.py                   统一代理配置 / noProxy / 连通性自检
│   ├── hf.py                      HF 下载源 / 环境变量注入 / 脱敏 / 补下命令
│   ├── onnx_compat.py             零依赖 ONNX opset 改写（WD14）
│   ├── settings.py                设置持久化 / 8 套主题 / 密钥脱敏
│   └── http_server.py             全部 API 与静态资源
├── web/  index.html app.js core.js theme.js style.css theme.css
├── config/settings.example.json
├── tools/check_env.py             本机逐模型能力自检
├── tools/audit.py                 全模块逻辑巡检（18 项，不加载权重）
├── tests/                         Python + Node 回归（v1.1 / 能力门禁 / 旧 env / 代理 / LLM / HF / 402 / 巡检）
├── docs/USER_GUIDE.zh-CN.md
├── CHANGELOG_v1.2.3.md            v1.2.3 opset 零依赖改写 / bnb 误诊（当前）
├── CHANGELOG_v1.2.2.md            v1.2.2 4bit vision head 修复
├── CHANGELOG_v1.2.1.md            v1.2.1 HF 下载源 / 缓存诊断 / 402
├── CHANGELOG_v1.2.md              v1.2 代理 / 三家 LLM / 测试反馈 / 巡检
├── CHANGELOG_v1.1.md              v1.1 逻辑缺陷逐文件清单
├── CHANGELOG_v1.1.1.md            撤销版本硬门禁
├── CHANGELOG_v1.1.2.md            沿用旧工程 env 解析
└── start.bat / start.sh / requirements.txt / LICENSE / NOTICE / .gitignore
```

## 许可与声明

MIT，见 [LICENSE](LICENSE)；第三方服务、数据合规与边界见 [NOTICE](NOTICE)。
上传前可把 LICENSE 里的版权署名改成你自己的姓名。

**如实说明**：本工程在本环境完成的是协议级与流程级验证——真实 worker 子进程、
batch、队列、历史、翻译/AI 请求构造与响应解析、HTTP 全路由都已跑通；
**6 个真实大模型未在本环境加载权重实跑**（需要各自的 conda env 与数 GB 权重）。
请先用 `python tools/check_env.py` 确认解释器与依赖，再用 `--add-mock-model` 跑通全流程，最后逐个启用真实模型。
