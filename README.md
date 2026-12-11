# Caption Studio (影境)

> **English: Caption Studio** ｜ **中文: 影境**
> A local-first image-to-prompt workbench: Python 3.9+ standard library backend +
> a single-page HTML/CSS/JS UI, **zero third-party deps, no npm, no build**,
> bound to `127.0.0.1` only.
> 中文文档：[README.zh-CN.md](README.zh-CN.md) ｜ Guide: [docs/USER_GUIDE.zh-CN.md](docs/USER_GUIDE.zh-CN.md)
> Fixes: [CHANGELOG_v1.2.3.md](CHANGELOG_v1.2.3.md) ·
> [CHANGELOG_v1.2.2.md](CHANGELOG_v1.2.2.md) ·
> [CHANGELOG_v1.2.1.md](CHANGELOG_v1.2.1.md) ·
> [CHANGELOG_v1.2.md](CHANGELOG_v1.2.md) ·
> [CHANGELOG_v1.1.2.md](CHANGELOG_v1.1.2.md) ·
> [CHANGELOG_v1.1.1.md](CHANGELOG_v1.1.1.md) ·
> [CHANGELOG_v1.1.md](CHANGELOG_v1.1.md)

---

## v1.2.3 (current) — zero-dep WD14 opset fix, bnb misdiagnosis, capability-aware env

A six-task batch exposed two roots behind three different-looking errors:

* **WD14 `ai.onnx.ml opset 4`**: the old compat rewriter needed the `onnx`
  Python package, which the WD14 worker env often lacks; on `ImportError` it
  **silently loaded the original model** and the UI blamed "install onnx /
  upgrade onnxruntime". v1.2.3 adds `server/onnx_compat.py` — a **pure
  standard-library, streaming protobuf rewrite** that drops the unused ML
  opset declaration (or downgrades it to 3 if ML nodes exist), caches the
  copy outside the HF cache, links external data, and self-checks the result.
  **No package to install, no weight re-download.**
* **Two JoyCaption "bitsandbytes missing" + Qwen2.5-VL-AWQ
  `Failed to import transformers.integrations.bitsandbytes … triton.ops`**:
  all three came from the same `multi_vlm` env where bnb is installed but its
  `triton.ops` dependency is gone. `ModuleNotFoundError` is an `ImportError`,
  so the old check mislabeled "broken dependency chain" as "not installed".
  Now `bnb_status()` really imports bnb and distinguishes `missing` from
  `broken`; the diagnosis says **"not missing — repeating pip install won't
  fix it"** and gives version checks plus a clean-env route for the AWQ model
  (which does not need bnb at all).

Also: `auto` interpreter resolution now **probes candidate envs** for the
three conflict-prone adapters and picks the first that can actually import its
dependencies (explicit `python` still wins, Florence / Qwen2-VL untouched);
`tools/check_env.py` reports `bnb importable?` and `triton`; running tasks show
a `phase` label; the stale-task watchdog uses a heartbeat instead of total
elapsed time, so legitimate long runs are no longer requeued.
See [CHANGELOG_v1.2.3.md](CHANGELOG_v1.2.3.md).

## v1.2.2 — fix JoyCaption 4bit / SigLIP vision head crash

```
RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x1152 and 1x331776)
  ... F.multi_head_attention_forward → linear(attn_output, out_proj_weight, ...)
```

**Not OOM, not a corrupt download, not the network, not a transformers
version issue.** This was the first run that actually reached `generate()` —
all earlier JoyCaption failures were load-time (missing processor,
`tokenizer.model`, `bitsandbytes`, LFS-pointer-only snapshots).

The SigLIP vision tower's pooling head is a `torch.nn.MultiheadAttention`.
Its q/k/v are one bare `in_proj_weight` Parameter (bnb leaves it alone), but
`out_proj` is an `nn.Linear` and gets replaced by `Linear4bit` — whose weight
is **1-D packed uint8**. `MultiheadAttention.forward` hands that straight to
`F.linear`, hence `1x1152` × `1x331776`. JoyCaption's official 4bit example
restores `out_proj` to a plain `nn.Linear`; the author of the
`John6666/...-nf4` preset repo publicly reported the same mat1/mat2 failure
and never released an inference script.

v1.2.2 adds `repair_vision_head_attention()` right after loading: it detects
the malformed weight, tries `bitsandbytes.functional.dequantize_4bit()` to
**keep the original values**, and falls back to rebuilding the layer (the
pooling head output is not used by LLaVA, which takes `hidden_states[-2]`).
It applies to both quantized paths (runtime NF4 and prebuilt NF4), logs
`[caption-worker] JoyCaption vision head：...`, and gives an actionable
Chinese diagnosis for this exact error. **No settings change is required.**

Also honest: Prompt Atelier v5.3.5 has no `joy-nf4` model at all — it used the
original BF16 weights with runtime NF4 quantization. Caption Studio added the
preset repo as a built-in model, so "all models worked in the old project"
never covered this path. The misleading "8GB recommended" note is removed;
an optional fully-official-path recipe (original weights + runtime NF4) is in
[CHANGELOG_v1.2.2.md](CHANGELOG_v1.2.2.md) and the guide.

## v1.2.1 — HF download source, cache diagnostics, 402 guidance

Three "model load failed" messages that looked like one problem were actually
three unrelated ones, two of them misleading:

* **`We couldn't connect to 'https://hf-mirror.com' ... couldn't find it in
  the cached files` is NOT a network error.** The worker defaults to
  `local_files_only=True`; that is simply how transformers words "the file is
  not in the local cache". A new "Model download" settings tab now explicitly
  injects `HF_ENDPOINT` / `HF_HUB_OFFLINE` / `HF_HUB_DISABLE_XET` / `HF_TOKEN` /
  `HF_HUB_CACHE` into the worker (previously they only survived if system env
  vars happened to be inherited), offers a one-click HF-Mirror preset, a
  `测试下载源` probe and **copy-paste download commands that deliberately omit
  `--local-dir`** — a flat directory is not where the worker looks for
  `models--org--repo/snapshots/<hash>`.
* **`Converting from Tiktoken failed`**: JoyCaption is Llama 3.1 (Tiktoken),
  some snapshots lack `tokenizer.model`. `AutoProcessor` now retries with
  `use_fast=True` to skip the slow→fast conversion.
* **Qwen2.5-VL `qwen2_5_vl` unknown** on transformers 4.48.3 is an
  environment issue, not a bug — the v1.1.2 diagnosis already gives the
  minimal fix (point only that model at an interpreter with `>=4.49`).

Also: **HTTP 402 `Insufficient Balance` means the account balance / free
quota is exhausted** — not a wrong API Key. Alibaba Model Studio and the
native Qwen/DashScope protocol share one account, one Key and one quota, so
both failing together is expected. `explain_http_error()` now returns an
actionable Chinese explanation (console → balance, free-token expiry, Beijing
vs Singapore region, top up and re-test) and keeps the vendor `request id`;
the AI tab shows it in a persistent status box. 401/403/429/404/400 got
similar treatment. See [CHANGELOG_v1.2.1.md](CHANGELOG_v1.2.1.md).

## v1.2 — proxy, three more LLM providers, visible test feedback

* **Configurable HTTP/HTTPS proxy**: a new "Proxy" tab in Settings takes
  separate host + port for each scheme (one-click Clash preset `127.0.0.1:7890`),
  a `noProxy` list (loopback bypassed by default so Ollama / LM Studio /
  Cherry Studio gateways stay reachable), and a `测试代理` self-check. The proxy
  applies to translation / AI post-processing and, optionally, to model workers
  (HF downloads, custom REST adapters) via standard env vars. Disabled by
  default — upgrading does not change existing network behaviour.
* **Three new LLM providers** (13 total): Alibaba Cloud Model Studio
  (`dashscope.aliyuncs.com/compatible-mode/v1`, OpenAI-compatible),
  Qwen / 通义千问 via the native DashScope `text-generation` protocol, and
  Cherry Studio's unified API gateway (`http://127.0.0.1:23333/v1`).
* **"Test translation" was silent**: the frontend `.then()` had no `.catch()`,
  so the rejected promise (backend returns `ok:false` / HTTP 502) vanished.
  All three test buttons now always show a toast, and test **unsaved form
  drafts** through a whitelist merge that never persists to `settings.json`.
* **Full-module audit**: `python tools/audit.py` runs 14 offline checks
  (syntax, settings, all service branches, DOM/route contracts, feedback paths,
  a real local proxy chain with `noProxy` bypass, and an HTTP smoke test).
  Real model inference is intentionally skipped.
  See [CHANGELOG_v1.2.md](CHANGELOG_v1.2.md).

## v1.1.2 — reuse the legacy per-model envs

v1.1's `>=4.49` runtime gate was wrong and v1.1.1 removed it. But v1.1.1 also
claimed no separate env is needed, which was wrong for a different reason:
Prompt Atelier v5.3.5 resolves `python="auto"` through `_ENV_NAMES` — it
**actively looks for** `envs/qwen25`, `envs/joy`, `envs/wd14` and reads
`PA_VISION_*_PYTHON`. Caption Studio's `auto` only fell back to the interpreter
that started `app.py`, so qwen3b landed on 4.48.3 (no `qwen2_5_vl` architecture)
and joy on an env without `bitsandbytes`.

v1.1.2 mirrors that lookup (and accepts `PA_VISION_*_PYTHON`), shows the
**resolved python.exe and its source** on each model card, and turns
`check_env.py` into a per-model capability diagnostic. If your old `qwen25` /
`joy` envs still exist, nothing needs changing. It also drops v1.1.1's ineffective
`trust_remote_code` retry — the AWQ repo has no `auto_map`, so a retry always
failed twice. See [CHANGELOG_v1.1.2.md](CHANGELOG_v1.1.2.md).

## v1.1.1 — version gate removed

No runtime transformers version gate, no pinned version in deps.

## v1.1 (logic fixes only)

No feature or theme changes. Fixes five reported defects: history filters now
refresh on change; Florence-2 / Qwen / JoyCaption cast floating image tensors to
the model dtype (`float` vs `c10::Half`); Qwen2.5-VL gets worker config
fingerprints and working VRAM exclusivity (its v1.1 version gate was reverted in
v1.1.1); JoyCaption loads its processor from the original repo while **keeping
the selected weight repo**, and never silently swaps a model for its
`altModelIds`. Plus a full-module pass over queue migration, cancellation,
task/terminal state, history sorting, path traversal, translation credentials
and settings validation.

A task whose image count is not a multiple of `batchSize` simply gets a final
short batch — no dropped images, no padding, no error (24 combinations tested).

---

## Introduction

Caption Studio turns images into prompts locally. It ships the six vision
backends from *Prompt Atelier v5.3.5*, supports user-added models, per-model
parameter forms and decoder strategies, batch inference, multiple task queues,
persistent history with full parameter snapshots, seven free translation APIs,
cloud/local LLM rewriting, 13 text-to-image prompt styles, and eight UI themes.

---

## Quick start

```bash
python app.py
python app.py --add-mock-model      # demo model: no weights, no deps
python app.py --data-dir "H:\caption-data" --port 9000
```

Windows: `start.bat`. Linux / macOS / WSL: `./start.sh`.
Open <http://127.0.0.1:8770/>.

**No model weights are bundled.** Reuse your existing HF cache
(`HF_HUB_CACHE=H:\whisper-models\hub`) or `hf download <repo>`.
No transformers version gate is enforced, but capability is not magic:
transformers 4.48.x has no `qwen2_5_vl` implementation and the AWQ repo ships no
`auto_map`, so Qwen2.5-VL needs an interpreter with `transformers>=4.49`. Prompt
Atelier v5.3.5 solved this by auto-discovering named envs (`qwen25`, `joy`,
`wd14`); Caption Studio v1.1.2 does the same and also accepts
`PA_VISION_*_PYTHON`. If those envs exist, everything works unchanged. Model
cards show the resolved `python.exe` and why it was chosen.
Run `python tools/check_env.py` for a per-model capability report and
`python tools/audit.py` for a full offline logic audit (no weights loaded).
If you use a local proxy (Clash etc.), configure it under Settings → Proxy;
`noProxy` keeps loopback services reachable.

---

## Backend parity with Prompt Atelier v5.3.5

| id | repo | adapter |
|---|---|---|
| `wd14` | `SmilingWolf/wd-vit-tagger-v3` | `wd14` (ONNX CPU) |
| `florence` | `microsoft/Florence-2-large` | `florence` |
| `qwen` | `Qwen/Qwen2-VL-2B-Instruct` | `qwen2vl` |
| `qwen3b` | `Qwen/Qwen2.5-VL-3B-Instruct-AWQ` | `qwen25vl` |
| `joy` | `fancyfeast/llama-joycaption-beta-one-hf-llava` | `joy` |
| `joy-nf4` | `John6666/llama-joycaption-alpha-two-hf-llava-nf4` | `joy` |

Also inherited: offline-first weight lookup, pure-ASCII line protocol (Windows
GBK-safe), WD14 `ai.onnx.ml` opset-4 compatibility copy, and NHWC/NCHW
input-layout auto-detection.

---

## Features

**Models & parameters**
* 6 built-ins + unlimited custom models persisted in `config/models.json`.
* Auto-generated forms from each model's `paramsSchema` (int / float / bool /
  select / textarea, with min-max clamping).
* 13 decoder fields with `greedy / sample / beam` strategies; fields show/hide
  by strategy. WD14 (discriminative tagger) hides the decoder section.
* Add a new model by reusing a built-in adapter with a different `repoId`, or
  point `rest` at any new image-captioning HTTP endpoint — no front-end changes.

**Queues & tasks**
* Multiple queues, each pausable / resumable / renameable, with its own batch
  size and task ordering.
* A task holds one or many images; split into batches by `batchSize`.
* One persistent worker process per model, reused across tasks (no 18GB reload).
* Cancel / retry failed items / remove / clear finished; live status & progress.
* Restart recovery: `running` tasks return to `queued`.

**History & reproducibility**
* Every completed image stores text, original image copy, full model snapshot,
  inference params, decoder params, batch index, queue batch, timestamps,
  elapsed time, peak VRAM, tags and rating.
* Sort by finish time / enqueue time / model / queue batch / queue / elapsed /
  filename; filter by model / queue / status / keyword; delete one record or a
  whole task.
* Translation and AI results are stored as **derivatives** — the original
  caption is never overwritten.

**Post-processing**
* 7 translation providers: MyMemory, LibreTranslate, Google free endpoint,
  DeepL Free, Baidu, Youdao, custom REST.
* LLM: OpenAI-compatible (OpenAI / Groq / DeepSeek / Moonshot / Ollama /
  llama.cpp / LM Studio / vLLM), Anthropic, generic REST — polish / expand /
  enrich / Chinese rewrite.
* 13 prompt styles: SD1.5, SDXL, SD3, Pony·Illustrious, FLUX.1·2, FLUX Krea,
  **Qwen-Image**, HunyuanImage, Kolors, Seedream, Midjourney, Ideogram,
  Danbooru. The style prompt is generated by the program.

**Themes & settings**
* 8 presets (Classic Blue, Midnight, Graphite, Forest, Sakura, Amber, Celadon,
  Violet) plus light/dark/**follow system**, accent colors and base font size.
* All settings persist to `config/settings.json` and load on startup; secrets
  are masked on read-back.

---

## Custom model (REST)

```json
{
  "id": "my-tagger", "label": "My captioner", "adapter": "rest",
  "repoId": "", "url": "http://127.0.0.1:9000/caption", "python": "auto",
  "paramsSchema": [
    {"key": "maxNewTokens", "type": "int", "label": "Max tokens",
     "default": 384, "min": 16, "max": 2048, "step": 16}
  ]
}
```

The endpoint receives
`{"image":"data:image/png;base64,...","params":{...},"decoder":{...}}`
and should return `{"text":"...","tags":[...],"rating":{...}}`.

---

## Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v   # 361
node tests/test_core.js                                   # 39
node tests/test_theme.js                                  # 30
python tests/run_all.py                                   # all
python tools/audit.py                                      # 14-item offline audit
```

Includes a **real worker subprocess** end-to-end run (batch splitting, params
crossing the process boundary, records on disk, worker reuse, load-failure
handling) and every HTTP route. Translation/AI use a local mock: no internet,
no weights, no API key needed.

`tests/test_v11.py` (55 cases) covers the v1.1 logic fixes: history filter
front/back contract, dtype casting with a fake torch, JoyCaption processor
fallback with fake transformers, 24 non-divisible batch combinations, worker
fingerprints / VRAM exclusivity, queue migration, cancellation, all-failed
state, late results, path traversal, numeric sorting and translation credentials.
`tests/test_capability_gate.py` (13 cases) covers the v1.1.1 gate removal with
a fake transformers 4.48.3: no version assertion, `AutoModelForCausalLM`
fallback, and precise diagnosis when the repo has no `auto_map`.
`tests/test_legacy_env.py` (29 cases) covers v1.1.2: legacy named-env discovery,
`PA_VISION_*_PYTHON` compatibility, resolved-python exposure in `/api/state`,
remote-code detection and the capability-based `check_env.py` report.
`tests/test_proxy.py`, `tests/test_llm_providers.py` and `tests/test_audit.py`
cover v1.2: proxy normalization / bypass / opener / worker env injection,
the three new providers including DashScope native request and response
parsing, unsaved-form-draft tests, and static contracts for DOM, routes,
service branches and the feedback paths.
`tests/test_hf.py` and `tests/test_http_errors.py` cover v1.2.1: HF source
normalization / token masking / offline-vs-online three states / worker env
injection, and the full HTTP 402 → `test_ai()` → frontend chain with a local
server. `tests/test_vision_head.py` covers v1.2.2 with fake torch / fake bnb:
malformed 1-D packed weight detection, dequantize-preserves-values, rebuild
fallback, healthy-layer skip, and an end-to-end `load_joy()` wiring check.
`tests/test_onnx_compat.py` and `tests/test_bnb_diag.py` cover v1.2.3:
hand-built protobuf models (drop/declaration downgrade, original file
untouched, external data, cache, corrupt input), bnb `missing` vs `broken`,
capability-based interpreter selection, and heartbeat contracts.
`python tools/audit.py` now runs 18 offline checks.
See [CHANGELOG_v1.2.3.md](CHANGELOG_v1.2.3.md),
[CHANGELOG_v1.2.2.md](CHANGELOG_v1.2.2.md),
[CHANGELOG_v1.2.1.md](CHANGELOG_v1.2.1.md),
[CHANGELOG_v1.2.md](CHANGELOG_v1.2.md),
[CHANGELOG_v1.1.md](CHANGELOG_v1.1.md),
[CHANGELOG_v1.1.1.md](CHANGELOG_v1.1.1.md) and
[CHANGELOG_v1.1.2.md](CHANGELOG_v1.1.2.md) for the per-file change lists.

**Honest scope**: the six large vision models were **not loaded with real
weights in this environment** (each needs its own conda env and several GB).
Protocol, scheduling, persistence and post-processing paths are verified;
run `tools/check_env.py`, then `--add-mock-model`, then enable real models one
by one.

## License

MIT — [LICENSE](LICENSE). Third-party notes: [NOTICE](NOTICE).
You may replace the copyright holder before pushing.
