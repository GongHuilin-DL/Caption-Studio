# 影境 Caption Studio · v1.1.1 修订：撤销 transformers 版本硬门禁

> ⚠️ **本清单末尾「不需要独立 env / 不需要改环境变量」的结论已被 v1.1.2 修正。**
> 撤销运行时版本门禁这件事是对的，但当时漏看了旧工程
> `_resolve_python()` 的「按名字找 `envs/qwen25`、`envs/joy`」逻辑：
> 旧工程 `python="auto"` 并不等于影境 `python="auto"`，两个模型实际跑在
> 独立 env 里。详见 [CHANGELOG_v1.1.2.md](CHANGELOG_v1.1.2.md)。

> 针对反馈：「旧工程 v5.3.5 用同一套环境（transformers 4.48.3）六个模型都能
> 正常推理，v1.1 却报 `JoyCaption 需要 transformers >=4.49，当前解释器是
> 4.48.3`，不合逻辑。」
>
> **结论：反馈成立。v1.1 的硬门禁是回归，不是环境不兼容。**

---

## 一、证据链：旧工程从来没有版本门禁

对照 `提示词工坊_PromptAtelier_v5.3.5_发布版.zip` 里的源码
`backend/services/vision_backends/worker_main.py`：

```python
def load_joy() -> None:
    import torch
    from transformers import AutoProcessor, LlavaForConditionalGeneration
    ...
    STATE["processor"] = _from_pretrained(AutoProcessor, model_id)
    STATE["model"] = _from_pretrained(LlavaForConditionalGeneration, model_id, **load_kw)

def load_qwen3b() -> None:
    import torch
    from transformers import AutoProcessor
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as VL
    except ImportError:
        from transformers import AutoModelForCausalLM as VL
    ...
```

- **没有任何 `require_transformers` / 版本断言 / `satisfies` 调用**。
- `backend/services/vision.config.json` 里 `"transformersPin": ">=4.49,<4.52"`
  只是配置元数据；全工程检索确认**运行时没有一处读取它做校验**。
- 同文件 `"python": "auto"`，即默认不强制为各模型指定独立 env。
- 旧工程文档（`wsl/README-WSL.md`、`DEVELOPMENT.zh-CN.md`）里写的
  「SigLIP2 要 4.49+ / 必须独立 env」是**针对原始权重的书面建议与部署方案**，
  不是代码行为。用户用的是转换后的 `*-hf-llava` 整合权重，
  `LlavaForConditionalGeneration` 在 4.48.3 就存在，所以实测能跑通。

**因此：撤销版本硬门禁是正确修正，JoyCaption 在 4.48.3 下确实可以直接加载。**

> 但 v1.1.2 查明：旧工程 `python="auto"` 会按名字自动找 `envs/qwen25` /
> `envs/joy` / `envs/wd14`（见 `CHANGELOG_v1.1.2.md`），所以「4.48.3 单一 env
> 跑通全部六个模型」这句是当时的误判——qwen3b 与 joy 实际跑在独立 env 里。
> 4.48.x 没有 `qwen2_5_vl` 架构实现，Qwen2.5-VL-AWQ 仍需要一个 >=4.49 的解释器。

## 二、v1.1 错在哪

| v1.1 做的事 | 后果 |
|---|---|
| 把文档建议升级成运行时硬断言 `require_transformers(">=4.49", "JoyCaption")` | 直接把 4.48.3 拒绝，报出用户看到的错误 |
| 给 Qwen2.5-VL 也加同一硬断言 | 同上 |
| 把旧工程 `ImportError → AutoModelForCausalLM` 的能力探测当成「静默回退 bug」删除 | 切断旧版本下真正可用的加载路径 |
| `tools/check_env.py` 加 `assert n >= (4, 49)` | 自检把可用环境标成「依赖缺失」 |
| `transformersPin` 写成 `>=4.49`、`ADAPTER_DEPS` 锁版本 | 文档与修复命令都在暗示必须升级/隔离 |

一句话：**把「建议」当成了「前提」**。v1.1 里其余修复（历史筛选、dtype 归一化、
processor 分离、余数批、worker 指纹、显存互斥、全模块走查）与版本无关，全部保留。

## 三、本次修订

### `server/vision_worker.py`
- 删除 `require_transformers()` 函数及 `load_joy()` / `load_qwen25vl()` 里的调用；
  `satisfies()` 仅作为通用版本比较工具保留，加载路径一律能力探测。
- `load_joy()`：恢复旧工程行为，直接 `LlavaForConditionalGeneration.from_pretrained`。
  保留 processor/权重分离、缺 `bitsandbytes` 明确报错、真实权重门禁、dtype 归一化。
  bnb 报错里的 `transformers>=4.49` 改成 `pip install bitsandbytes accelerate`。
- `load_qwen25vl()`：恢复 `Qwen2_5_VLForConditionalGeneration → AutoModelForCausalLM`
  回退；首次加载若因「不认识 qwen2_5_vl」失败，再带 `trust_remote_code=True`
  重试一次（兼容权重仓 auto_map）。诊断日志记录实际使用的 loader。
- `humanize_error()`：架构未识别时不再说「需要独立 env >=4.49」，改为说明已自动
  回退、并提示检查 remote code 完整性 / 可选单独指定解释器。

### `tools/check_env.py`
- 去掉全部版本 `assert`，PROBES 统一只检查依赖能否 import 并打印 transformers 版本；
  底部提示改为「按能力探测，不预设版本门槛，同一 env 跑通全部模型是正常用法」。

### `server/models.py` / `requirements.txt`
- 六个模型的 `transformersPin` 统一改为 `auto`（仅提示，不做门禁）；
  `ADAPTER_DEPS` 去掉版本锁；说明文字写明「不锁版本」（当时还写了「不需要为
  每个模型建独立 env」，这句已被 v1.1.2 修正）。

### 文档
- 手册 / README / 依赖说明同步撤销「版本三角形」「不能共存在同一环境」
  「必须 >=4.49」「不要装进同一个 env」等表述。
- `CHANGELOG_v1.1.md` 顶部标注第 3 节已被本修订推翻。

### 保留不动
主题框架、四个主视图、六个内置模型、队列/历史/后处理功能定义、
历史筛选刷新、dtype 归一化、JoyCaption processor 分离与「不偷换权重」、
24 种非整数倍 batch、worker 指纹、显存互斥、全模块走查修复。

## 四、验证

新增 `tests/test_capability_gate.py`（本地假 transformers，不联网/不加载权重）：
- 4.48.3 且**没有** `Qwen2_5_VLForConditionalGeneration` → `load_qwen25vl()`
  回退 `AutoModelForCausalLM` 成功，不抛版本错；
- 4.48.3 → `load_joy()` 正常加载，不抛版本错；
- 静态契约：worker 中不再出现 `require_transformers(` 调用；
  `check_env.PROBES` 不含 `assert`；`transformersPin` 全为 `auto`；
- `humanize_error()` 对架构错误不再要求升级版本。

全量回归：`python tests/run_all.py` → 全绿。当前版本已累积到
**191 项 Python + 39 项 core + 30 项主题**（v1.1.2 又新增
`tests/test_legacy_env.py` 29 项，见 `CHANGELOG_v1.1.2.md`）。

## 五、升级方式（已由 v1.1.2 修正）

解压覆盖 `caption-studio/` 后重启 `python app.py`。**撤销版本硬门禁本身不需要
你升级或降级 transformers**，v1.1 那条 `>=4.49` 断言已消失。

但 v1.1.1 说「不需要独立 env、不需要改环境变量」是**错的**：4.48.3 里确实
没有 `qwen2_5_vl` 架构实现，Qwen2.5-VL-AWQ 仓库也不带 auto_map，
`AutoModelForCausalLM` + `trust_remote_code` 回退补不齐；joy 还需要
`bitsandbytes`。旧工程能跑通，是因为它会按名字去找 `envs/qwen25`、`envs/joy`。

v1.1.2 已让影境的 `auto` 沿用同一查找规则，并兼容 `PA_VISION_*_PYTHON`。
先跑 `python tools/check_env.py` 看每个模型实际用哪个解释器；若旧的
`qwen25` / `joy` env 没被自动找到，再按报错里的
`set CAPTION_<模型ID大写>_PYTHON=<python.exe>` 只给那一个模型指定即可，
其余五个保持现状。
