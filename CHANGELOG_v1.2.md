# 影境 Caption Studio · v1.2：代理、三家 LLM 服务、测试反馈与全模块巡检

> 对应本轮四项需求：
> 1. 本机开了 Clash（127.0.0.1:7890），但程序不能设置代理 → 需要 HTTP / HTTPS
>    分别填 IP 和端口；
> 2. 增加 阿里云 / 千问 LLM 服务 / Cherry Studio（已有这些平台的 API Key）；
> 3. 翻译服务界面点「测试翻译」没有任何提示，排查逻辑；
> 4. 整体检测各功能模块的逻辑与功能（**真实模型推理按约定不测**）。
>
> 上一版 v1.1.2 的旧工程 env 解析、精确诊断、余数批、显存互斥等修复全部保留。

---

## 一、代理：从「完全没有」到「三个入口统一生效」

### 根因

v1.1.2 及之前，全项目只有 `services._http()` 一处发对外请求，用的是
`urllib.request.urlopen(req, timeout=...)`——**它只认系统环境变量
`HTTP_PROXY` / `HTTPS_PROXY`，界面没有任何地方可配置**。Clash 开在系统层
只影响它自己接管的应用，用 `python app.py` 起的进程不会自动走 7890，
所以翻译 / AI 后处理、HF 权重下载都连不出去。

### 新增 `server/proxy.py`（零第三方依赖）

| 能力 | 说明 |
|---|---|
| `normalize()` | 清洗表单：剥掉粘进来的 `http://` / 路径 / 端口，端口限 1–65535，IPv6 自动加方括号，host 为空回退 `127.0.0.1:7890` |
| `proxy_for_url()` | 按请求 scheme 选 `httpUrl` / `httpsUrl`，支持**分别配置** |
| `bypass()` | `noProxy` 支持精确、后缀、`.example.com`、`*` 与 CIDR；默认 `127.0.0.1,localhost,::1` |
| `build_opener()` | 显式 `ProxyHandler`，**覆盖**系统环境变量，避免「设了却没生效」 |
| `env_overrides()` | 生成标准的 `HTTP_PROXY` / `http_proxy` / `HTTPS_PROXY` / `https_proxy` / `NO_PROXY` / `no_proxy` |
| `tcp_check()` / `http_probe()` | 只测端口、或真正发一个 GET 验证转发链路 |
| `describe()` | 给人看的一行摘要（诊断日志、界面状态、测试报告共用） |

**兼容性硬约束**：`enabled=false` 时 `_http()` 仍走原来的 `urlopen`，
`env_overrides()` 返回空字典、**不清除**系统已有变量。老用户升级后网络行为
一字不变。

### 三个生效点

1. **翻译 / AI 后处理** —— `services._http()` 用 `build_opener()`；
   `App.do_POST()` 每次请求都从设置刷新一次代理配置，改完立即生效。
2. **模型 worker** —— `Worker.start()` 把 `env_overrides()` 注入子进程环境。
   `huggingface_hub` / `requests` 与 worker 内的自定义 REST 适配器会自动读取。
   可在界面取消「同时注入模型 worker」。
3. **已加载的 worker** —— 代理配置纳入 `_worker_for()` 的指纹，改完代理
   自动卸载重建，不需要手动点「卸载 worker」，也不会继续跑旧进程。

### 界面

设置弹窗新增第 4 个页签「代理」：HTTP / HTTPS 各一组 IP + 端口、不走代理
地址、注入 worker 开关、一键填入 Clash 默认、`测试代理`、`保存代理设置`、
当前状态摘要。`/api/state` 回传 `proxy` 段；`/api/proxy/test` 返回两类
TCP 检查 + 可选外网探测 + 可操作结论（端口通但转发失败时会提示检查
Clash 规则 / 上游连通性）。

> 本机服务（Ollama / LM Studio / Cherry Studio 网关 / vLLM）默认在
> `noProxy` 里，避免开了 Clash 反而连不上本地端口——这是最容易踩的坑。

---

## 二、新增三家 LLM 服务（AI 服务从 10 家 → 13 家）

| id | 类型 | 默认地址 | 协议要点 |
|---|---|---|---|
| `aliyun` | `openai` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | 阿里云百炼北京地域 **OpenAI 兼容**端点；模型 `qwen-plus`，可改 `qwen-max` / `qwen-turbo` / `qwen3.7-plus` 等 [1] |
| `qwen` | `dashscope` | `https://dashscope.aliyuncs.com/api/v1/services/aigc/text2text/text-generation` | 通义千问 **DashScope 原生** text-generation 协议，与百炼共用同一把 API Key，只是协议不同 |
| `cherry` | `openai` | `http://127.0.0.1:23333/v1` | Cherry Studio → 设置 → 统一网关，启动后复制 URL 与**网关 API 密钥**（不是上游厂商的 Key）；模型名填网关模型列表里的 ID [2] |

### 协议实现

`build_ai_request()` 新增 `dashscope` 分支：

```json
{
  "model": "qwen-plus",
  "input": {"messages": [{"role":"system", ...}, {"role":"user", "content": prompt}]},
  "parameters": {"temperature": 0.3, "max_tokens": 1024,
                 "result_format": "message"}
}
```

鉴权用 `Authorization: Bearer <key>`。`ai_extract()` 同时兼容
`output.text`（老版）、`output.choices[0].message.content`（result_format
=message，含 list 形态）与 `output` 为字符串三种返回。

界面「Base URL / URL」对 `rest` 与 `dashscope` 写 `url`、其余写 `baseUrl`；
AI 服务页新增「接入提示」行，直接显示该服务的端点、密钥来源与模型名填法，
不用翻文档。

---

## 三、「测试翻译」没提示：一个静默的 Promise

### 根因（确凿）

旧代码：

```js
$('btnTestTr').onclick = function () {
  api('/api/translate/test', { provider: ... }).then(function (j) {
    toast(j.ok ? '✓ ...' : '✗ ...');
  });
};
```

`api()` 的实现是：

```js
if (!r.ok || j.ok === false) throw new Error(j.error || ('HTTP ' + r.status));
```

后端 `/api/translate/test` 在失败时返回 `{"ok": false, "error": "..."}`，
`api()` 于是 **reject**。这个 `.then()` 没有 `.catch()`，Promise  rejection
被浏览器吞掉，`toast()` 从没被调用——界面完全静默。同理，后端把
`ServiceError` 映射成 HTTP 502 时也是同一条路径。`btnTestAi` 有一模一样的
写法。所以**不是后端没返回，是前端把失败丢了**。

### 修复

- 新增 `runServiceTest()`：统一 `toast('正在…') → .then(成功) → .catch(失败)
  → .finally(恢复按钮)`，三条路径**必定**有可见反馈，按钮期间禁用防重复点击。
- 三个测试按钮（翻译 / AI / 代理）全部走这条链路；代理测试额外把结论写进
  `pxStatus` 常驻显示，不至于 3.6 秒后消失就查不到。
- **顺带修掉一个真实痛点**：测试按钮现在带上表单里尚未保存的
  `url` / `apiKey` / `baseUrl` / `model`，不用先「保存」才能试。后端用
  `with_draft()` 做**白名单合并**（`DRAFT_ALLOWED`），只允许覆盖指定字段；
  界面回传的掩码 `********` 不覆盖磁盘真值；草稿**绝不写入**
  `settings.json`。避免了「填完 Key 一点测试，其实测的还是上一次保存的空配置」。

---

## 四、全模块逻辑巡检

新增 `tools/audit.py`（`python tools/audit.py` / `--json`），14 项全离线检查，
**按约定跳过真实模型推理**：

| # | 检查项 | 结论 |
|---|---|---|
| 1 | Python / JS 语法 | 10 个 Python 模块 + 3 个 JS 模块通过 |
| 2 | 模块导入 | 8 个模块通过 |
| 3 | 设置默认值 / 脱敏 / 掩码回传 / 端口校验 | 通过 |
| 4 | 测试草稿白名单与掩码保护 | 通过 |
| 5 | 翻译服务分支 | 7 家齐全 |
| 6 | LLM 服务分支与协议 | 13 家（含 3 家新增）通过 |
| 7 | 风格与动作 | 13 套风格 + 4 个动作通过 |
| 8 | 前端 DOM / 设置页签 | 121 个 id、4 个页签通过 |
| 9 | API 路由覆盖 | 前端 18 条调用均有后端实现（共 34 条路由） |
| 10 | 测试按钮反馈链路 | 3 个按钮均有 catch / finally / 草稿 |
| 11 | 模型 adapter 覆盖 | 5 个 adapter 的 loader / inferer 完整 |
| 12 | **代理链路实测** | 请求确实经过本地代理；`noProxy` 绕过成功 |
| 13 | worker 代理环境变量 | 注入 / 关闭行为正确 |
| 14 | **全路由 HTTP 冒烟** | 含 5 张 / batch=2 余数批与历史复原 |

第 12 项不是静态断言：起了两个本地 HTTP 服务（一个当代理、一个当目标），
先验证 `libretranslate` 请求确实打到代理的绝对 URL 请求行，再把
`noProxy` 设成 `127.0.0.1` 验证请求改走直连、代理零命中。

### 新增回归

- `tests/test_proxy.py`（代理规范化 / bypass / opener / 环境变量 / 设置 /
  草稿 / HTTP 路由 / worker 注入）
- `tests/test_llm_providers.py`（三家预设 / DashScope 请求与三种返回形态 /
  未保存草稿测试 / 草稿不落盘）
- `tests/test_audit.py`（DOM 契约、路由契约、服务分支契约、反馈链路契约）

全量回归：**264 项 Python + 39 项前端 core + 30 项主题全绿**；
`python tools/audit.py` → 14/14。

---

## 五、逐文件改动

| 文件 | 改动 |
|---|---|
| `server/proxy.py` | **新增**：统一代理配置与自检 |
| `server/services.py` | `_http()` 走代理 opener；`set_proxy_spec()`；3 家新预设；`dashscope` 请求分支与返回解析 |
| `server/settings.py` | `defaults()` 增加 `proxy` 段；`_validate()` 规范化；`proxy_cfg()` |
| `server/engine.py` | `Worker` 接受 `proxy` 并注入子进程环境；`CaptionEngine.set_proxy()`；代理纳入 worker 指纹 |
| `server/http_server.py` | `apply_settings()` 统一同步；`DRAFT_ALLOWED` / `with_draft()`；三个测试路由支持草稿；`/api/proxy/test`；state 回传 `proxy` 与 LLM `note` |
| `server/vision_worker.py` | 未改（worker 通过环境变量自动继承代理） |
| `web/index.html` | 设置新增「代理」页签与表单；AI 页新增 `aiNote`；服务说明补充 |
| `web/app.js` | 代理表单读写 / 测试 / 保存；`runServiceTest()`；`collectTrDraft()` / `collectAiDraft()`；`syncAiForm()` 显示接入提示；`dashscope` 写 `url` |
| `config/settings.example.json` | 同步 13 家预设与代理段 |
| `tools/audit.py` | **新增**：全模块逻辑巡检 |
| `tests/test_proxy.py` / `test_llm_providers.py` / `test_audit.py` | **新增** |
| `CHANGELOG_v1.2.md` / 两份 README / 手册 / `requirements.txt` | 文档同步 |

---

## 六、你现在怎么用

**代理**：设置 → 代理 → 勾「启用代理」→ 点「填入 Clash 默认
127.0.0.1:7890」→ 点「测试代理」（应显示 HTTP 通 / HTTPS 通 / 外网探测通）
→ 点「保存代理设置」。若只给 HTTP 填了地址、HTTPS 留空，HTTPS 会沿用
HTTP 的主机与端口。开了代理后 Ollama / Cherry Studio 网关仍可直连，因为
默认在「不走代理」里。

**三家新服务**：设置 → AI 服务 → 选对应服务 → 填 API Key → 看「接入提示」
→ 点「测试连接」→ 保存。Cherry Studio 需要先在它自己的「设置 → 统一网关」
里启动并复制网关 URL + 网关 API 密钥，模型名填网关模型列表里的 ID。

**升级方式**：解压覆盖 `caption-studio/` 后重启 `python app.py`。代理默认
关闭，旧配置会自动合并出新字段，**不需要改任何已有 Key 或 env**。

---

[1] 阿里云百炼 OpenAI 兼容端点：`https://dashscope.aliyuncs.com/compatible-mode/v1`
（北京地域），支持 `qwen-plus` / `qwen-max` / `qwen-turbo` 等文本模型。
[2] Cherry Studio 统一网关默认 `http://127.0.0.1:23333/v1`，提供 OpenAI /
Anthropic / Gemini 兼容接口，需在客户端配置 `Authorization: Bearer <网关密钥>`。
