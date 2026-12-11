# 影境 Caption Studio · v1.2.3：WD14 opset 零依赖改写、bnb 误诊修复、解释器能力挑选

> 用户一次提交 6 个任务（6 个模型各 1 张），状态如下：
>
> | 任务 | 模型 | 状态 | 报错要点 |
> |---|---|---|---|
> | #6 | Florence-2-large | 排队中 | （等待前序任务） |
> | #5 | Qwen2-VL-2B | 推理中 0% | 无报错，首次加载权重 |
> | #4 | WD14 | 失败 | `ValidateOpsetForDomain … ai.onnx.ml opset 4` |
> | #3 | JoyCaption Alpha Two · NF4 | 失败 | 「需要 bitsandbytes，但当前 worker 解释器没装」 |
> | #2 | JoyCaption Beta One | 失败 | 同上 |
> | #1 | Qwen2.5-VL-3B-AWQ | 失败 | `Failed to import transformers.integrations.bitsandbytes … No module named 'triton.ops'` |
>
> 三个看似无关的依赖报错，其实是**两条根因**；另外两条「排队/推理中」是设计行为，
> 但暴露了看门狗的一个潜在误判。

---

## 一、任务 4：WD14 的 opset 4 —— 不是环境没装 onnx，是程序没改写

报错末尾那句「建议升级 onnxruntime 或安装 onnx」是**旧版误导**。核对 v1.2.2
的 `server/vision_worker.py`：

```python
def _wd_compat(onnx_file):
    try:
        import onnx
    except ImportError:
        return onnx_file, "未装 onnx，跳过 opset 兼容改写"   # ← 静默回退
```

影境的 WD14 worker 由独立 conda env 启动，那个 env 常常只装了
`onnxruntime / numpy / pillow`，**没有 `onnx` 这个 Python 包**。于是兼容副本根本
没生成，`model.onnx` 原样喂给 ORT，又被 `ai.onnx.ml:4` 拒掉。界面把「程序没
改写」说成了「环境缺包」，用户自然去调代理、重下权重、升级 ORT，都不对症。

### 修复：纯标准库 protobuf 改写（新增 `server/onnx_compat.py`）

ONNX `ModelProto` 就是 protobuf。`opset_import` 是顶层 field 8，每条
`OperatorSetIdProto` 里 domain 是 field 1、version 是 field 2。新模块：

- **流式**遍历顶层字段，1GB 模型不整体进内存；其它字段（含权重张量）逐字节
  原样写出；
- `domain == "ai.onnx.ml" && version > 3` 时：
  - 全文里 `ai.onnx.ml` 的出现次数 > 问题声明条数 → 认为图里真用了 ML 域节点，
    把 version 改写成官方支持的 **3**；
  - 否则（WD14 就是这种情况）**直接删掉该声明**，计算图一个字节不变；
- 副本写到 `_wd14_compat/<hash>/model.opset3.onnx`，按「路径+大小+mtime」
  缓存复用，**HF 缓存原文件不动**；
- 若有 external data 文件，在副本目录建硬链接 / 复制，避免 ORT 按相对路径找不到；
- 写完自检：副本若仍含 `>3` 的 ML 声明就丢弃、抛错。

`_wd_compat()` 改为**零依赖优先**，`onnx` 包降级为兜底；两条都失败时明确抛错，
**不再静默回退到原始模型**。ORT 仍拒时给专门诊断，要求贴
`[caption-worker] WD14 opset: …` 日志。

> 也就是说：**WD14 这次不用装任何东西**，覆盖包重启即可。

## 二、任务 1/2/3：三条报错是同一个 `multi_vlm` env 里坏掉的 bitsandbytes

三条都指向 `F:\CondaData\envs\multi_vlm\python.exe`：

| 任务 | 表面报错 | 真实含义 |
|---|---|---|
| #2 / #3 | 「需要 bitsandbytes，但当前 worker 解释器没装」 | **误诊**：`import bitsandbytes` 抛 `ModuleNotFoundError: No module named 'triton.ops'`，而 `ModuleNotFoundError` 是 `ImportError` 的子类，被旧版 `except ImportError` 当成「没装」 |
| #1 | `Failed to import transformers.integrations.bitsandbytes … No module named 'triton.ops'` | Qwen2.5-VL-AWQ 用的是 AWQ 内核，**本来不需要 bnb**；但 transformers 加载时会 import bnb integration，被这个半坏的 bnb 连带拖崩 |

所以「重复 `pip install bitsandbytes accelerate`」修不好：包装了，是**依赖链
坏了**。Windows 上 triton 由 `triton-windows` 提供，triton 3.x 移除了
`triton.ops`，而部分 bitsandbytes 版本仍会 import 它。

### 修复

1. **`bnb_status()`**：先真实 `import bitsandbytes`，再区分
   `missing`（真的没装）/ `broken`（装了但导入失败，含 triton.ops、DLL 失败）。
   检查也移到 `import torch / transformers` 之前，避免 transformers 自身先炸。
2. **`bnb_diagnosis()`**：`broken` 明确写「**不是没装，重复 pip install 不会解决**」，
   给出 `pip show bitsandbytes triton triton-windows`、版本匹配、`--force-reinstall`
   路线，以及**路线 B**——给 Qwen2.5-VL-AWQ 单独建一个不装 bnb 的干净 env，
   设 `CAPTION_QWEN3B_PYTHON` 指向它（AWQ 用 autoawq / gptqmodel）。
   JoyCaption 例外：它必须依赖 bnb，只能修依赖链或换旧工程 bnb 完好的 joy env。
3. **`humanize_error()`** 对 `Failed to import transformers.integrations.bitsandbytes`
   / `triton.ops` 给同一套可行动诊断，不再甩一截英文 traceback。

## 三、auto 解释器：从「找到第一个 env 就用」到「按能力挑」

v1.1.2 补了旧工程按名字找 `envs/qwen25`、`envs/joy`、`envs/wd14` 的规则，但
`CAPTION_VISION_PYTHON` / `CONDA_PREFIX` 这类通用变量仍会把 6 个模型一股脑指到
同一个 env —— 正是这次 `multi_vlm` 的情况。

新增 `probe_python()`：对 `qwen25vl / joy / wd14` 三个最易冲突的 adapter，在
auto 模式下收集候选后逐个跑一个极短的 `-c` 探测脚本，挑**第一个真正能 import
所需依赖**的解释器；显式指定的 `python` 仍最高优先且不探测；Florence /
Qwen2-VL 保持原解析逻辑不动。探测结果带 45 秒缓存，写进 `pythonSource`
（界面「模型」页可见）。全部候选都失败时仍用第一个，但把原因写进来源，不悄悄
换个 env。

`tools/check_env.py` 同步：不再只用 `find_spec` 判断 bnb「有」，而是真实
`import bitsandbytes`，输出 `bnb 有/无（可 import 是/否）· triton 有/无`、
导入错误，以及「装了但坏掉」的专门提示；`joy` 要求 `bitsandbytes_ok`，
`qwen25vl` 要求 `bnb_healthy`。

## 四、任务 5 / 6：串行调度是设计，但顺手修了看门狗

引擎是单调度循环：一个任务跑完才取下一个，所以「#5 推理中 0% + #6 排队中」
是**预期行为**，不是死锁；0% 多半是 Qwen2-VL-2B 首次加载权重（`loadTimeoutSec`
默认 300s）。为减少误判：

- 任务新增 `phase`（「加载模型 / 准备 worker」「批次 N 推理中」），界面任务卡片
  在 running 时显示「阶段：…」；
- 新增 `heartbeatAt`，批次开始、每张图完成、任务收尾都续心跳；
- 看门狗旧版用 `startedAt` + `load+infer+60`（约 21 分钟）判定僵死，**一个合法
  长任务跑到一半也可能被重置回队列、重复推理**。现在改用最近心跳 +
  `inferTimeout+90`，worker 仍存活且心跳新鲜就不动它。

## 五、你现在怎么做

1. **覆盖 v1.2.3 包，重启 `python app.py`**。WD14（任务 4）不需要装 onnx、
   不需要重下权重、不需要动代理——直接重提即可。后端应出现：
   ```
   [caption-worker] WD14 opset: 零依赖生成 opset 兼容副本（移除未使用声明，1 条声明，原文件未改动）
   [caption-worker] WD14 就绪：xxxxx 标签 · shape=...
   ```
   若 ORT 仍拒，把这两行贴出来。
2. 跑 `python tools/check_env.py`，重点看 `multi_vlm` 那几行的
   **「bnb 有/无（可 import 是/否）· triton 有/无」**。
3. 按结果二选一（**不要在 6 个模型共用的 env 里乱升级 transformers**）：
   - **修依赖链**：`"F:\CondaData\envs\multi_vlm\python.exe" -m pip show bitsandbytes triton triton-windows`，把 bnb 与 triton 换成相互匹配的版本，
     或 `-m pip install -U --force-reinstall bitsandbytes`；
   - **绕开**：给 Qwen2.5-VL-AWQ 单独建一个**不装 bitsandbytes** 的 env
     （装 `transformers>=4.49` + AWQ 内核），设
     `set CAPTION_QWEN3B_PYTHON=<该 env 的 python.exe>` 并重启，其余五个不动。
     JoyCaption 仍需一个 bnb 健康的 env（`CAPTION_JOY_PYTHON` /
     `CAPTION_JOY_NF4_PYTHON`）。
4. auto 能力探测会自动跳过坏 env；若你已显式把模型 `python` 填成绝对路径，
   探测不会覆盖它，需要手动改或清空。

## 六、逐文件改动

| 文件 | 改动 |
|---|---|
| `server/onnx_compat.py` | **新增**：纯标准库 protobuf 流式改写、inspect、external data 链接 |
| `server/vision_worker.py` | `_wd_compat()` 零依赖优先 + 不再静默回退；`bnb_status()` / `bnb_diagnosis()`；`humanize_error()` 两类新诊断；`load_joy()` 依赖检查前置；WD14 ORT 失败文案 |
| `server/engine.py` | `PROBE_CODE` / `probe_python()`；`resolve_python()` 候选 + 能力筛选；任务 `phase` / `heartbeatAt`；看门狗改用最近心跳 |
| `tools/check_env.py` | PROBE 真实 import bnb / 报告 triton；`REQUIRED` 加 `bitsandbytes_ok` / `bnb_healthy`；`evaluate()` 兼容旧 caps；文本输出与说明 |
| `tools/audit.py` | 新增第 18 项巡检（含真实跑一次零依赖改写） |
| `web/app.js` | running 任务显示「阶段：…」 |
| `tests/test_onnx_compat.py` / `test_bnb_diag.py` | **新增** 37 项专项回归 |
| `tests/test_audit.py` | 新增 `TestV123Contracts` 4 项静态契约 |
| 文档 | 本文件、两份 README、手册 2.7 / 常见问题、`requirements.txt` |

主题框架、视图、队列/历史功能、翻译、AI 后处理、代理、HF 下载源、v1.1.x 的
env 解析与 v1.2.2 的 vision head 修复**均未改动**。

## 七、验证

全量回归：**361 项 Python + 39 项前端 core + 30 项主题全绿**；
`python tools/audit.py` → **18/18 项通过**。从交付包解压后独立复跑同样全绿。

**诚实边界**：本环境没有真实 ONNX 权重、没有 GPU / torch / transformers /
bitsandbytes。零依赖改写用手写的 protobuf 字节模型验证「删声明 / 降到 3 /
原文件不变 / 外部数据 / 缓存 / 损坏输入」；bnb 诊断用假包与假解释器验证；
能力探测用可执行的假 python 脚本验证。**WD14 真模型能否被你的 ORT 加载、
`multi_vlm` 里 bnb 与 triton 究竟哪个版本错配，仍需你本机 `check_env.py`
与任务 4 的重试确认**——这两处软件只能把原因讲清、把能自动做的做完。
