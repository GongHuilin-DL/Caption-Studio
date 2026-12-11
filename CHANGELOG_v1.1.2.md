# 影境 Caption Studio · v1.1.2：修复「沿用旧环境却跑不起来」

> 针对两条实测失败日志：
> - 任务 16 `Qwen2.5-VL-3B-Instruct-AWQ`：`The checkpoint ... has model type
>   qwen2_5_vl but Transformers does not recognize this architecture`
> - 任务 21 `JoyCaption Beta One (LLaVA)`：`JoyCaption NF4 权重需要 bitsandbytes`
>
> **结论：v1.1.1 撤销版本硬门禁是对的，但「不需要独立 env / 不需要改环境变量」
> 这句结论下错了。真正的原因是两个工程的 `python="auto"` 语义不一样。**

---

## 一、决定性证据：旧工程的 `auto` 不是「用主进程解释器」

`提示词工坊_PromptAtelier_v5.3.5_发布版.zip` →
`backend/services/vision_backends/backends.py`：

```python
_ENV_NAMES = {"joy": "joy", "qwen3b": "qwen25", "wd14": "wd14"}

def _resolve_python(name, cfg):
    configured = cfg["models"][name].get("python") or "auto"
    if configured != "auto":
        return configured
    cands = [os.environ.get(f"PA_VISION_{name.upper()}_PYTHON"),
             modelsDir/envs/<env_name>/bin/python,
             modelsDir/envs/<env_name>/Scripts/python.exe,
             CONDA_PREFIX/...,
             ~/anaconda3/envs/<env_name>/python.exe, ...]
    cands += [sys.executable, which("python3"), which("python")]
    return 第一个真实存在的路径
```

同文件 `_probe_python()` 的探测脚本：

```python
"joy":    "import transformers, torch, bitsandbytes; print(...)",
"qwen3b": "import transformers, torch; print(...)",
```

也就是说，**旧工程在 `python="auto"` 时会主动去找名为 `qwen25` / `joy` /
`wd14` 的独立 env**，joy 的那个 env 里还明确要求装了 `bitsandbytes`。
只有 Florence-2 / Qwen2-VL 走主进程（inprocess，4.44.x）。

而影境 v1.1.1 的 `Worker._python()`：

```python
CAPTION_<ID>_PYTHON → CONDA_PREFIX → sys.executable → PATH
```

**完全没有「按名字找独立 env」这一步**，于是 `qwen3b` 和 `joy` 落到了
「启动 `app.py` 的那个解释器」上。用户以为两边是同一套环境，实际上旧工程
这两个模型跑的是它自己找到的 env，影境跑的是主解释器（4.48.3、无 bnb）。

这就是「沿用之前跑通的环境却报错」的全部原因。

## 二、Qwen2.5-VL：v1.1.1 的回退方案本身无效

查证 `Qwen/Qwen2.5-VL-3B-Instruct-AWQ` 的 `config.json`：
`model_type: "qwen2_5_vl"`、`architectures: ["Qwen2_5_VLForConditionalGeneration"]`、
`transformers_version: "4.49.0.dev0"`，**并且没有 `auto_map` 字段**。[1]

- transformers 4.48 / 4.48.1 明确报 `KeyError: 'qwen2_5_vl'` / 架构未识别，
  社区issue 与 LLaMA-Factory #6784 都有同样记录；`qwen2_5_vl` 架构在
  `>=4.49` 才注册进 `AutoConfig` 映射。[2]
- 没有 `auto_map` 时，`trust_remote_code=True` 不会去执行任何自定义代码，
  `AutoModelForCausalLM` 回退也绕不过 `AutoConfig` 对 `model_type` 的检查。
  **v1.1.1 加的「失败后带 trust_remote_code 重试」必然二次失败**，日志已印证。
- 结论：4.48.3 里没有这个架构实现，是库的事实，不是影境的版本门禁。
  任何回退都补不齐；必须让**这一个模型**用装了 `transformers>=4.49` 的解释器。

## 三、JoyCaption：bitsandbytes 确实缺，且容易装错解释器

旧工程 joy 的探测脚本要求 `import bitsandbytes`，说明它的 joy env 里装了。
影境 v1.1.1 用主解释器加载，缺 bnb 就直接失败。v1.1.1 的报错只写了
`pip install bitsandbytes accelerate`，用户很容易装到另一个 python 里，
于是「装了还是报错」。

---

## 四、本次修复

### `server/engine.py` — 让 `auto` 与旧工程对齐（核心）

- 新增 `LEGACY_ENV_NAMES`：`qwen3b → qwen25`、`joy / joy-nf4 → joy`、
  `wd14 → wd14`，与旧工程 `_ENV_NAMES` 一致。
- `Worker.resolve_python()` 返回 `(绝对路径, 来源说明)`，查找顺序：
  1. 模型配置里显式填的 `python`
  2. `CAPTION_<ID>_PYTHON`
  3. **`PA_VISION_<ID>_PYTHON`（旧工程环境变量，直接沿用）**
  4. `CAPTION_VISION_PYTHON` / `PA_VISION_PYTHON`
  5. **按名字找旧工程 env**：`CAPTION_MODELS_DIR` / `PA_VISION_MODELS_DIR` /
     项目目录树往上 3 层 / conda `envs/<name>` 下的
     `python.exe`、`bin/python`、`Scripts/python.exe`
  6. `CONDA_PREFIX` → `sys.executable`
- 每一步都校验 `Path(...).is_file()`，找不到就继续，不会瞎猜。
- `start()` 的诊断日志与 `/api/state` 都带上「为什么用这个解释器」。
- worker 指纹追加解析后的解释器路径：换了 env 会自动卸载重建，不用手动点
  「卸载 worker」。

> 效果：如果旧工程的 `envs/qwen25`、`envs/joy` 还在，**影境会自动复用它们，
> 你什么都不用改**，六个模型继续按旧工程的方式跑。

### `server/http_server.py` / `web/app.js`

`/api/state` 为每个模型回传 `pythonResolved` + `pythonSource`；模型卡片直接
显示真实 `python.exe` 与来源（「旧工程同名 env」「环境变量 XXX」「回退：启动
app.py 的解释器」）。`auto` 不再是黑盒。

### `server/vision_worker.py` — 去掉虚假希望，给精确诊断

- `load_qwen25vl()`：新增 `repo_has_remote_code()`，只有 `config.json` 真有
  `auto_map` 且对应 `.py` 文件在本地目录里，才带 `trust_remote_code=True`。
  否则架构报错直接抛 `qwen25_diagnosis()`。
- 新 `qwen25_diagnosis()`：打印**当前 worker 解释器绝对路径**、该解释器的
  transformers 版本、说明 4.48.x 缺 `qwen2_5_vl` 实现且权重仓无 auto_map、
  给出 `set CAPTION_QWEN3B_PYTHON=<旧工程 qwen25 env 的 python.exe>` 的最小改动，
  并明确「其余五个模型不用动」。`humanize_error()` 不再把这段精确诊断覆盖成
  泛化文案（识别 `【影境诊断】` 标记直接透传），失败分类归为 dependency。
- `load_joy()` 的 bnb 报错：带上 `sys.executable` 与
  `"<该 python.exe>" -m pip install bitsandbytes accelerate`，避免装错环境；
  并提示可直接把 `CAPTION_JOY_PYTHON` 指向旧工程已装好 bnb 的 joy env。

### `tools/check_env.py` — 从「打印版本」升级为「能力诊断」

不再有任何 `assert`。改为对每个模型：
- 打印实际解析到的 `python.exe` 与来源；
- 探测 transformers / torch 版本、**是否有 `Qwen2_5_VLForConditionalGeneration`**、
  是否有 `LlavaForConditionalGeneration`、`bitsandbytes`、AWQ 内核、onnxruntime；
- 按 adapter 给出「就绪 / 缺 X」结论；
- 用**该模型实际用的解释器**拼出可直接复制的 `pip install` 命令，以及
  `set CAPTION_<ID>_PYTHON=...` 的替代方案。

### 文档

- `CHANGELOG_v1.1.1.md`：修正「不需要独立 env / 不需要改环境变量」的绝对化结论。
- `requirements.txt`、手册 2.1 / 常见问题、两份 README 同步。

### 保留不动

撤销运行时版本硬门禁（v1.1.1 的核心修正）继续有效——硬门禁会在 4.56 等
新版上误报，也会把 JoyCaption 明明可用的 `LlavaForConditionalGeneration`
路径一并拦下。历史筛选、dtype 归一化、processor 分离、余数批、显存互斥、
全模块走查修复全部保留。

---

## 五、你现在可以怎么做（按省事程度排序）

**方案 A：什么都不改（推荐先试）**
解压覆盖后重启服务。v1.1.2 会自动找旧工程同名的 `envs/qwen25`、`envs/joy`。
跑一次 `python tools/check_env.py`，看 `qwen3b`、`joy` 两行的「来源」是不是
变成了「旧工程同名 env」，且「qwen25类 有 / bnb 有」。

**方案 B：旧 env 不在默认位置**
设一个环境变量指向它的上级目录，重启服务：
```powershell
set CAPTION_MODELS_DIR=F:\你的旧工程\models
```
或直接沿用旧工程的变量名：`set PA_VISION_QWEN3B_PYTHON=<python.exe>`、
`set PA_VISION_JOY_PYTHON=<python.exe>`（影境两个名字都认）。

**方案 C：只给这两个模型单独指定（其余五个不动）**
```powershell
set CAPTION_QWEN3B_PYTHON=F:\CondaData\envs\qwen25\python.exe
set CAPTION_JOY_PYTHON=F:\CondaData\envs\joy\python.exe
```
也可以在「模型」页把对应模型的 `python` 填成绝对路径，重启服务。

**方案 D：没有现成 env，最小安装**
```powershell
"<模型卡片上显示的那个 python.exe>" -m pip install bitsandbytes accelerate
```
JoyCaption 用这条即可。Qwen2.5-VL 需要 `transformers>=4.49`，**不建议升级主
解释器**（会影响 Florence-2 / Qwen2-VL 的 4.44.x 建议组合），建议为它单独
建一个 env 再按方案 C 指定。

---

## 六、验证

`tests/test_legacy_env.py`（新增）：
- `resolve_python()` 的顺序、`PA_VISION_*` 兼容、旧工程 env 名映射、
  来源说明、找不到时不误报；
- state 接口返回 `pythonResolved` / `pythonSource`；
- `repo_has_remote_code()` 对「无 auto_map」与「有 auto_map 但缺 .py」返回 False；
- Qwen2.5-VL 无 auto_map 时不再做无效 trust_remote_code 重试，并给出含
  解释器路径与 `CAPTION_QWEN3B_PYTHON` 的精确诊断；
- bnb 报错含 `sys.executable` 与 `-m pip install`；
- `check_env.PROBE` 无 assert、且探测 `Qwen2_5_VLForConditionalGeneration`。

`tests/test_legacy_env.py` 共 29 项；`test_capability_gate.py` 增补 1 项
（remote code 门禁）。

全量回归：`python tests/run_all.py` → **191 项 Python + 39 项 core +
30 项主题全绿**；`python -m py_compile` 与 `node --check` 均通过；
另有真实 HTTP 冒烟（`/api/state` 回传解释器、5 张 / batch=2 余数批、
历史筛选回显）通过。

---

[1] `Qwen/Qwen2.5-VL-3B-Instruct-AWQ` 的 `config.json`（HF 模型页）。
[2] LLaMA-Factory issue #6784（transformers 4.48 / 4.48.1 报
`KeyError: 'qwen2_5_vl'`）；社区记录的修复为 `transformers==4.51.3` /
`>=4.49`，`qwen2_5_vl` 架构在 4.49 注册。
