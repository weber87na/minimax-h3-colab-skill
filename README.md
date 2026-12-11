# MiniMax H3 Colab Skill

This repository is a standalone Codex skill for creating short MiniMax H3 FL2VA first-frame or Ref2VA reference-to-video clips from local images through Google Colab. It includes the skill instructions, the inference notebook, a Python runner, a shell launcher, an idempotent installer, and runner tests.

本儲存庫是可獨立使用的 Codex 技能，用於透過 Google Colab 將本機圖片製作成短篇 MiniMax H3 FL2VA 首幀或 Ref2VA 多參照影片。內容包含技能指示、推論 Notebook、Python runner、Shell 啟動器、可重複執行的安裝程式，以及 runner 測試。

## Documentation

- [繁體中文完整說明](README.zh-TW.md)
- [Full English documentation](README.en.md)

## Quick start / 快速開始

```bash
git clone https://github.com/weber87na/minimax-h3-colab-skill.git
cd minimax-h3-colab-skill
./install.sh
uv python install 3.12
uv tool install --python 3.12 google-colab-cli
colab --auth=oauth2 usage
```

The runner itself supports Python 3.11 and newer. The current Google Colab CLI
release needs Python 3.12 or newer; `uv python install` supplies it without
changing the Studio or system Python.

第一次執行 `usage` 時，Colab CLI 會引導 Google OAuth2 授權。完成授權後，可用下列命令啟動一次推論：

After OAuth2 is complete, run one inference with:

```bash
./run_colab_inference.sh \
  --image /absolute/path/reference.png \
  --prompt /absolute/path/prompt.txt \
  --quality high --duration 8 --seed 42 --timeout 10800 \
  --output /absolute/path/result.mp4
```

預設 `--mode reference` 可重複傳入 1–9 個 `--image`，順序對應 prompt 中的 `<Picture 1>` 至 `<Picture 9>`；`--mode first_frame` 則只傳一張首幀圖。可用 `--width`／`--height` 一起指定輸出尺寸（32 的倍數，總面積不超過 1344×768）。`prompt.txt` 會以 UTF-8 原文上傳並傳給 Notebook。

Repeat `--image` for 1–9 ordered references. Their order maps to `<Picture 1>` through `<Picture 9>`, and the UTF-8 prompt file is uploaded verbatim to the notebook.

The runner uses Colab compute units and remote GPU allocation. It does not run the H3 model on the local computer. See the language-specific README for prerequisites, batch manifests, session behavior, limits, and troubleshooting.

## Quality options / 品質選項

| Option | English | 繁體中文 |
| --- | --- | --- |
| `--quality fast` | Compatibility default: Turbo, 4 reference steps | 相容預設：Turbo，參照模式 4 步 |
| `--quality balanced` | Base model, 20 steps | 基礎模型，20 步 |
| `--quality high` | Base model, 50 steps, larger references, CRF 16 | 基礎模型，50 步、較大參照圖、CRF 16 |

The example above opts into `high`; the default is `fast` unless `H3_QUALITY_PRESET` is set. Start with 5–8 seconds and 1–2 shots, since `high` takes more GPU time. Add `--dry-run` to validate and preview settings without allocating Colab. Each output includes a JSON settings sidecar for A/B comparisons. All presets default to 1344 × 768; this is not a 2K output guarantee. Actual visual quality still depends on references, prompt, seed, and motion; these presets have not yet been compared on a real GPU.

上例明確選用 `high`；未指定時預設為 `fast`（可用 `H3_QUALITY_PRESET` 調整）。高品質模式消耗更多 GPU 時間，建議先試 5–8 秒、1–2 個鏡頭。加上 `--dry-run` 可驗證輸入並預覽設定，不會配置 Colab。每支影片會附上 JSON 設定紀錄，方便 A/B 比較。所有模式預設為 1344 × 768，並不保證 2K 輸出；實際畫質仍取決於參照圖、prompt、seed 與動作，目前尚未以真實 GPU 比較這三組設定。
