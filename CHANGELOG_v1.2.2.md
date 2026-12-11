# 影境 Caption Studio · v1.2.2：JoyCaption 4bit 量化与 SigLIP vision head 冲突修复

> 用户反馈：JoyCaption Alpha Two · NF4，2 张图 / batch 4，推理报
>
> ```
> RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x1152 and 1x331776)
>   ... torch/nn/functional.py:5449 in multi_head_attention_forward
>       attn_output = linear(attn_output, out_proj_weight, out_proj_bias)
> ```
>
> **先说结论：这是上游 4bit 量化权重的已知缺陷，不是显存不足、不是权重下载
> 不全、不是网络、不是 transformers 版本，也不是你的配置填错了。**
> 程序已在模型加载后自动修复，无需改任何设置。

---

## 一、先确认「进展」

到 v1.2.1 为止，JoyCaption 的失败都发生在**加载阶段**：缺 processor、
缺 tokenizer.model、缺 bitsandbytes、缓存里只有 LFS 指针。这一次报错出现在
`F.multi_head_attention_forward` —— 说明模型**已经完整加载成功、第一次真正
跑进了 `generate()` 的 forward**。前面几层的修复全部生效了，暴露的是下一层
问题。

## 二、根因：4bit 打包权重被当成普通矩阵乘

JoyCaption 的 vision tower 是 SigLIP（So400m，`hidden_size=1152`），它的
pooling head 用的是 `torch.nn.MultiheadAttention`：

| 部件 | 类型 | 4bit 加载后 |
|---|---|---|
| `in_proj_weight`（q/k/v 合并） | 裸 `nn.Parameter` | **不被 bnb 替换**，仍是 2-D 浮点 |
| `out_proj` | `nn.Linear` | 被换成 `Linear4bit`（`Params4bit`，权重是 **1-D 打包 uint8**） |

`MultiheadAttention.forward` 走 `F.multi_head_attention_forward`，直接把
`out_proj.weight` 交给 `F.linear`。它拿到的不是 `(1152, 1152)` 浮点矩阵，而是
打包后的 1-D 数据，于是：

```
mat1 = (1, 1152)          ← attention 输出的一行
mat2 = (1, 331776)        ← 打包的 4bit 权重被展平
→ shapes cannot be multiplied
```

这解释了三件事：

- 为什么**只有 out_proj 炸**：bnb 只替换 `nn.Linear` 模块，不碰裸 Parameter；
- 为什么 `331776` 这个数字看着不像模型维度：它是打包后的元素个数，不是
  `embed_dim`；
- 为什么调显存、重下权重、换镜像、升级 transformers 都解决不了。

### 上游早已确认

`John6666/llama-joycaption-alpha-two-hf-llava-nf4`（就是当前用的预量化仓库）
的讨论区里，用户报「I've tried hacking it in multiple ways but I always get
a mat1 / mat2 exception」，**仓库作者本人回复「Same here 😭 … It must be a
bug in PEFT or transformers or a problem with the original model code. So I
have not officially released the script for now. I uploaded it as a sample」**
—— 即这个预量化权重作者自己也没跑通，脚本从未正式发布。

JoyCaption 官方 4bit 示例脚本（`fpgaminer/joycaption`）给出的做法正是：

```python
# Restore the model's vision's out_proj back to using `nn.Linear` from
# `nn.Linear4bit`; it is not dynamically quantizable.
attention = llava_model.vision_tower.vision_model.head.attention
attention.out_proj = torch.nn.Linear(
    attention.embed_dim, attention.embed_dim,
    device=device, dtype=MODEL_NATIVE_DTYPE)
```

另外，transformers issue #34294 记录了同一个 SigLIP vision tower 在量化模式
下的 dtype 问题（`SiglipVisionEmbeddings` 不像 CLIP 那样 cast `pixel_values`）——
影境 v1.1 的 `to_model_inputs()` dtype 归一化已经覆盖了这一层，所以本次报的
不是 dtype 错，而是更后面的 out_proj 形态错。

## 三、必须承认的一点：这个模型是影境额外加的

对照 `提示词工坊_PromptAtelier_v5.3.5_发布版.zip` 的
`backend/services/vision.config.json`，旧工程**只有一个 `joy`**：

```json
"joy": {
  "modelId": "fancyfeast/llama-joycaption-beta-one-hf-llava",
  "altModelIds": ["John6666/llama-joycaption-alpha-two-hf-llava-nf4"],
  "quant": "nf4",
  "transformersPin": ">=4.49,<4.52"
}
```

`worker_main.py` 的 `load_joy()` 用**原版 BF16 权重 + 运行时
`BitsAndBytesConfig(load_in_4bit=True)`**，`altModelIds` 里的 NF4 仓库只在
「没装 bitsandbytes」时才作为降级备选，而且 processor 也从**同一个
model_id** 加载。

影境在 v1.0 把 `John6666/...-nf4` 单独做成了内置模型 `joy-nf4`、标成
「8GB 显存主推」，并让 processor 从另一个原版仓库回退。**这条路径旧工程
从未验证过**，所以「旧工程所有模型能跑通」不能为 `joy-nf4` 背书。本轮
如实修正模型说明，去掉「主推」字样。

> 顺带说明：`joy`（Beta One，运行时 NF4）其实也会遇到同一个 out_proj 问题
> —— 因为量化同样会替换 `nn.Linear`。v1.2.2 的修复对**两条量化路径都生效**。

## 四、v1.2.2 改了什么

### 1. `repair_vision_head_attention()`（核心，零配置自动生效）

在 `LlavaForConditionalGeneration.from_pretrained(...)` 之后、第一次
forward 之前调用：

- 定位 `model.vision_tower.vision_model.head.attention`；
- 只在它确实是 `torch.nn.MultiheadAttention` 时处理；
- 判定 `out_proj.weight` 的形态：**非 2-D / 非浮点 / 非方阵** 才认为损坏；
  形态正常直接跳过，不乱动健康模型；
- **优先用 `bitsandbytes.functional.dequantize_4bit()` 解包并 `copy_` 回
  新建的 `nn.Linear`，保留原权重**；
- 解包不可用（bnb 版本差异 / 无 `quant_state`）时回退到重建 `nn.Linear`。

> 重建不影响反推质量：LLaVA 取 `hidden_states[-2]` 作为图像特征送进
> projector，pooling head 的输出**不参与** caption 生成。这也是官方脚本
> 敢直接新建 `nn.Linear` 的原因。

修复结果写进 `STATE["headRepair"]`，并在后端日志打印
`[caption-worker] JoyCaption vision head：已修复 …`，排错一眼可查。

### 2. 运行时 NF4 量化补 `bnb_4bit_quant_storage`

官方 4bit 示例用 `bnb_4bit_quant_storage=torch.bfloat16` 让量化参数与模型同
dtype。老版本 `BitsAndBytesConfig` 不认该参数，所以用 `try/except
(TypeError, ValueError)` 回退到不带它的配置，不影响 4.44~4.48 环境。

### 3. 精确诊断

`humanize_error()` 对 `mat1 and mat2 shapes cannot be multiplied` 给出专门
说明：明确排除显存 / 权重 / 网络 / 版本因素，讲清机理，告知 v1.2.2 已自动
修复，并让用户去看后端那行 `JoyCaption vision head：`，避免又被当成别的问题
反复折腾。

### 4. 模型说明如实修正

- `joy-nf4` 去掉「8GB 显存主推」，改为注明上游作者也报告过该问题、v1.2.2
  已自动修复；
- 新增 `runtimeRepoId` 字段，作为「彻底方案」的仓库线索；
- `joy` 的 note 去掉「缺 bitsandbytes 时请改选 joy-nf4」（那个建议不成立，
  NF4 预量化同样要 bnb）。

## 五、可选的彻底方案（不强制）

自动修复已能解决当前报错。如果你希望彻底避开这个上游预量化仓库，可以改用
**原版 BF16 权重 + 运行时 NF4 量化**（JoyCaption 官方验证过的路径）。代价是
磁盘上要有约 18GB 的完整权重，且仓库是 gated（需先在 HF 网页同意 Llama 3.1
协议并配 `HF_TOKEN`）。

```powershell
hf download fancyfeast/llama-joycaption-alpha-two-hf-llava
```

然后在 `config/models.json` 增加一个自定义模型（id 不能与内置重复）：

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
      "gated": true,
      "note": "官方验证路径：原版 BF16 权重 + 运行时 NF4 量化"
    }
  ]
}
```

保存后重启服务（或用 `/api/models/add`），新模型会出现在「模型」下拉里。
`quant: "nf4"` 会让 `load_joy()` 自动构造 `BitsAndBytesConfig`；processor 与
权重同源，不再跨仓库回退。worker 指纹按 repoId / quant 区分，切换模型时会
自动重建，不会复用旧进程。

## 六、你现在怎么做

**什么都不用改。** 覆盖 v1.2.2 包、重启 `python app.py`，重新提交任务 38
即可。后端日志应出现：

```
[caption-worker] JoyCaption vision head：已修复 vision head out_proj：
  Linear4bit → nn.Linear（embed_dim=1152，shape=(331776,)，解包保留权重）
[caption-worker] JoyCaption 就绪：权重=John6666/...-nf4 · processor=fancyfeast/...
```

若仍报同样错误，把这两行和完整 stderr 一起贴出来；若显示「修复异常」或
「不是 nn.MultiheadAttention」，说明本机 transformers 的 vision tower 结构
与预期不同，需要按实际结构调整定位路径。

## 七、逐文件改动

| 文件 | 改动 |
|---|---|
| `server/vision_worker.py` | 新增 `repair_vision_head_attention()`；`load_joy()` 加载后调用并记录 `headRepair`；运行时量化补 `bnb_4bit_quant_storage`（带版本回退）；`humanize_error()` 新增 matmul 专门诊断 |
| `server/models.py` | 修正两个 JoyCaption 模型的 `note`；`joy-nf4` 新增 `runtimeRepoId` |
| `tests/test_vision_head.py` | **新增** 11 项：损坏判定 / 解包保留权重 / 解包失败重建 / 健康跳过 / 非 MHA 跳过 / 诊断文案 / `load_joy()` 端到端接线 / 模型元数据 |
| `tests/test_audit.py` | 新增 `TestVisionHeadContracts` 3 项静态契约 |
| `tools/audit.py` | 新增第 17 项巡检（含 fake torch 实跑修复） |
| `CHANGELOG_v1.2.2.md` / 两份 README / 手册 / `requirements.txt` | 文档同步 |

主题、界面、队列、历史、翻译、AI 后处理、代理、HF 下载源、v1.1.x 的 env
解析与 dtype 归一化**一行未改**。

## 八、验证

全量回归：**320 项 Python + 39 项前端 core + 30 项主题全绿**；
`python tools/audit.py` → **17/17 项通过**。从交付包解压后独立复跑同样全绿。

**诚实边界**：本环境没有 GPU、真实 torch / transformers / bitsandbytes，
也没有 JoyCaption 权重。修复逻辑用 fake torch + fake bnb + fake transformers
复现「1-D 打包 uint8 权重 → 解包 → 2-D nn.Linear」的完整路径，并端到端验证
`load_joy()` 确实调用了修复；**真机 forward 是否还有其他量化层冲突，仍需你
本机那 2 张图确认**。这也是为什么诊断里要求把 `[caption-worker] JoyCaption
vision head：` 那行贴出来 —— 它是判断修复是否真正落地的最快依据。
