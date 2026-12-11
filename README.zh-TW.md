# MiniMax H3 Colab 技能

這是一個完整、可獨立使用的 Codex 技能儲存庫，能將本機圖片交給 Google Colab，製作短篇 MiniMax H3 FL2VA 首幀影片或 Ref2VA 多參照影片。使用者可以直接 clone、安裝技能、完成 Colab CLI 登入，再使用內附的 runner 或 Shell 啟動器。儲存庫包含：

- `SKILL.md`：Codex 選用此技能時讀取的指示；
- `scripts/runner.py`：管理 session、查詢用量、上傳檔案、批次執行、下載與清理的 runner；
- `assets/MiniMax_H3_Turbo_Colab.ipynb`：在遠端 Colab runtime 執行的推論 Notebook；
- `run_colab_inference.sh`：單支影片的便利啟動器；
- `install.sh`：可攜、可重複執行且預設不覆蓋舊檔的技能安裝程式；
- `tests/test_runner.py`：使用假的 Colab CLI 執行、不會消耗額度的 runner 測試。

本機電腦只負責準備與上傳輸入檔案；模型推論會在 Colab GPU 執行，完成的 MP4 再下載回指定位置。

## 需求

- 已安裝 Codex。設定 `CODEX_HOME` 時，技能會安裝到 `$CODEX_HOME/skills`；未設定時會安裝到 `~/.codex/skills`。
- Python 3.11 以上版本，用於執行內附 runner。runner 只使用 Python 標準函式庫。
- [`uv`](https://docs.astral.sh/uv/)，用來安裝 Colab CLI；也可以用其他方式讓 `colab` 出現在 `PATH`。
- [`google-colab-cli`](https://pypi.org/project/google-colab-cli/)。本 runner 已用 Colab CLI 0.7.4 驗證，使用文件所列的 `version`、`usage`、`new`、`upload`、`exec`、`download`、`stop` 指令。目前的 CLI 版本需要 Python 3.12 以上；`uv` 可以另外管理 CLI 使用的 Python，不影響 runner 的 Python 3.11 以上需求。
- 可使用 Colab compute units 且能配置 GPU 的 Google 帳號。A100 或其他高記憶體 runtime 可能需要對應的 Colab 方案與足夠餘額。

如果系統有安裝選用的 `ffprobe`，runner 會檢查下載的 MP4 是否同時包含視訊與音訊串流。沒有 `ffprobe` 時，仍會檢查檔案存在且大小不為零。

## Clone 與安裝技能

```bash
git clone https://github.com/weber87na/minimax-h3-colab-skill.git
cd minimax-h3-colab-skill
./install.sh
```

安裝程式會把必要檔案複製到：

```text
$CODEX_HOME/skills/minimax-h3-colab
```

如果沒有設定 `CODEX_HOME`，目的地是 `~/.codex/skills/minimax-h3-colab`。

需要指定其他技能目錄時（例如測試或使用不同的 Codex 設定），可以明確傳入：

```bash
./install.sh --dest /absolute/path/to/codex/skills
```

預設行為是可重複執行且不會破壞既有安裝。如果目的地已存在，安裝程式會保留原目錄並正常結束。要明確替換既有版本時才使用 `--force`；舊目錄會先移到帶時間戳記的 `.backup.*` 路徑，方便復原：

```bash
./install.sh --force
```

安裝新的技能時，程式會先寫入暫存目錄，再以原子重新命名完成安裝。安裝到 Codex 的內容只有 `SKILL.md`、`scripts/` 與 `assets/`，不會把 Git 資料、測試、README 或輸出檔複製進去。

安裝完成後，請在 Codex 開啟新的回合，或重新整理技能清單（若 Codex 用戶端會快取可用技能）。技能名稱是 `minimax-h3-colab`。

## 安裝並授權 Colab CLI

以使用者工具安裝 CLI：

```bash
uv python install 3.12
uv tool install --python 3.12 google-colab-cli
```

確認 CLI 可以使用：

```bash
colab version
```

runner 預設使用 OAuth2。第一次授權並查詢帳戶餘額：

```bash
colab --auth=oauth2 usage
```

請依照 CLI 印出的網址與驗證碼說明完成流程。Token 會由 CLI 存放在它自己的本機設定中；不要把憑證、Token 或瀏覽器狀態放進本儲存庫、prompt 或工作 manifest。如果環境已經設定 Google Application Default Credentials，可以明確指定另一種認證方式：

```bash
COLAB_AUTH=adc colab --auth=adc usage
```

runner 會把 `--auth="$COLAB_AUTH"` 傳給每一個 Colab 指令；預設值是 `oauth2`。

## 單支影片推論

先建立 UTF-8 文字檔，例如 `prompt.txt`，再執行：

```bash
./run_colab_inference.sh \
  --image /absolute/path/reference_1.png \
  --image /absolute/path/reference_2.jpg \
  --prompt /absolute/path/prompt.txt \
  --mode reference \
  --width 1344 --height 768 \
  --output /absolute/path/intro.mp4
```

`--mode` 預設為 `reference`，可改為 `first_frame`。首幀模式必須只提供一張圖片；它會以 FL2VA 首幀條件生成。批次 manifest 每個工作可設定 `inference_mode`、`width` 和 `height`，省略時分別使用 `reference`、1344 和 768。

在 `reference` 模式中，第一張圖片對應 `<Picture 1>`，第二張對應 `<Picture 2>`，依此類推；`first_frame` 模式只接受一張首幀圖。圖片必須非空白，prompt 檔案必須是非空白 UTF-8 文字，並會原封不動上傳。如果省略 `--output`，MP4 會存到第一張圖片旁邊，檔名加上 `_minimax_h3.mp4`。

預設影片長度是 12 秒；可用 `--duration`（或 `H3_DURATION_SECONDS`）設為 4–15 秒，並用 `--seed` 固定比較條件：

```bash
./run_colab_inference.sh \
  --image /absolute/path/reference.png \
  --prompt /absolute/path/prompt.txt \
  --quality high --duration 8 --seed 42 --timeout 10800
```

Shell 啟動器預設要求 A100 高記憶體 runtime。以下環境變數可以調整設定：

| 變數 | 預設值 | 說明 |
| --- | --- | --- |
| `COLAB_AUTH` | `oauth2` | Colab CLI 認證策略：`oauth2` 或 `adc` |
| `COLAB_GPU` | `A100` | 傳給 `colab new` 的 GPU 名稱 |
| `COLAB_HIGH_MEM` | `1` | 設為 `0` 以不傳入 `--high-mem` |
| `COLAB_EXEC_TIMEOUT` | `3600` | 每個 Notebook 的執行逾時秒數 |
| `COLAB_SESSION_NAME` | 自動產生 | runner 建立的可重用 session 名稱 |
| `H3_DURATION_SECONDS` | `12` | 影片長度，範圍 4–15 秒；`--duration` 優先 |
| `H3_QUALITY_PRESET` | `fast` | 單支／批次的品質設定，覆寫最外層預設；`--quality` 與工作設定優先 |

## 選擇影片品質

願意花更多 GPU 時間追求細節時，使用 `--quality high`。建議先做 5–8 秒、1–2 個簡單鏡頭的試片。為相容既有流程，未指定品質時仍使用 `fast`，不會悄悄改用較耗資源的推論方式。

| 模式 | 模型 / Turbo LoRA | 參照模式步數 / 首尾幀模式步數 | Sampler / scheduler | 參照圖處理 | MP4 CRF |
| --- | --- | --- | --- | --- | --- |
| `fast` | 基礎模型 + Turbo LoRA | 4 / 8 | `euler` / `beta` | `match` | 20 |
| `balanced` | 基礎模型，不使用 Turbo LoRA | 20 / 20 | `res_multistep` / `simple` | `match` | 18 |
| `high` | 基礎模型，不使用 Turbo LoRA | 50 / 50 | `res_multistep` / `simple` | `max` | 16 |

`match` 讓參照圖尺寸配合輸出；`max` 使用模型較大的參照圖處理上限（短邊最多 2048 像素，原圖較小時不放大），耗時也較長。較低的 CRF 可降低編碼損失，通常會增加檔案大小。基礎模型的採樣設定依循 [ComfyUI 官方 H3 教學](https://docs.comfy.org/tutorials/video/minimax/minimax-h3)，其建議起點為 20 步，也說明可提高至 50 步以追求細節。

所有模式預設為 1344 × 768。[H3 開放權重模型](https://huggingface.co/MiniMaxAI/MiniMax-H3) 使用原生 768 像素短邊；託管服務的 2K 能力不代表這個 Notebook 支援原生 2K。自訂寬高須為 32 的倍數、短邊不超過 768，且總像素不超過 1344 × 768。直式影片可用 `--width 768 --height 1344`，寬高必須一起傳入。

`high` 使用 FP16 video VAE。diffusion 權重仍預設為依硬體選擇的 `auto`，可另外覆寫。選擇 `bf16` 只影響 diffusion 權重，不代表文字編碼器或所有元件都切成完整精度。

單支與批次指令都接受以下覆寫設定：

| CLI 選項 | Manifest 欄位 | 用途 |
| --- | --- | --- |
| `--quality fast\|balanced\|high` | `quality_preset` | 選擇品質模式 |
| `--width N --height N` | `width`、`height` | 設定允許範圍內的輸出尺寸 |
| `--steps N` | `steps` | 覆寫採樣步數（整數 1–100） |
| `--crf N` | `video_crf` | 覆寫 MP4 壓縮程度（整數 0–51） |
| `--reference-image-size match\|max` | `reference_image_size` | 選擇參照圖處理尺寸 |
| `--diffusion-variant auto\|bf16\|int8_convrot\|fp8_scaled` | `diffusion_variant` | 選擇 diffusion 權重；`auto` 會自動選擇 |
| `--dry-run` | — | 驗證輸入並印出最終設定，不配置 Colab |

明確設定的欄位會覆寫品質模式的對應值。增加 Turbo 的步數不一定能改善品質；想比較細節表現，請改用基礎模型的品質模式。批次 manifest 最外層欄位是預設值；CLI 覆寫最外層預設，而各工作的明確設定優先於兩者。例如，`batch --quality high` 仍會尊重工作內的 `"quality_preset": "fast"`。切換品質模式時，其他明確指定的最外層欄位（例如 `"steps": 12`）仍然生效；請用 `--dry-run` 檢查實際結果。若設定 `H3_QUALITY_PRESET`，單支與批次指令都會用它覆寫最外層品質預設；明確的 `--quality` 優先於環境變數，各工作明確指定的品質則有最高優先序。單支影片另外支援 `--duration` 與 `--seed`。

配置 GPU 前，可先預覽高品質設定：

```bash
./run_colab_inference.sh \
  --image /absolute/path/reference.png \
  --prompt /absolute/path/prompt.txt \
  --quality high --duration 8 --seed 42 --timeout 10800 --dry-run
```

移除 `--dry-run` 才會開始產生影片。`high` 比 Turbo 耗用更多運算，可能需要更長 timeout 或更多可用 GPU 記憶體；`10800` 秒只是可用的起始預算，不保證能在時間內完成。品質模式不保證動作、肢體、身份一致性或指令遵循一定更好，目前尚未用真實 GPU 比較這三組設定。做 A/B 比較時，請固定參照圖、prompt、長度、尺寸與 seed，並觀看實際影片。每支 MP4 旁的 JSON 紀錄（`result.mp4` → `result.json`）會保存最終設定與模型版本，方便追溯比較。

輸出寬高必須是 32 的正整數倍，總像素不可超過 1344×768。首幀與參照圖片都不會自動對應成任意時間點的 keyframe。

## 批次推論

要製作多支影片，請把所有工作放在同一份 manifest，讓它們共用一個 Colab session。設定相同時可重用已載入的模型；切換品質模式或 diffusion variant 可能需要載入不同權重。`jobs.json` 範例：

```json
{
  "quality_preset": "high",
  "jobs": [
    {
      "id": "intro",
      "title": "Presenter introduction",
      "inference_mode": "reference",
      "width": 1344,
      "height": 768,
      "reference_images": [
        "/absolute/path/girl-front.png",
        "/absolute/path/girl-side.png"
      ],
      "prompt_file": "/absolute/path/intro-prompt.txt",
      "duration_seconds": 8,
      "output_name": "intro"
    },
    {
      "id": "demo",
      "title": "CLI demo",
      "quality_preset": "fast",
      "inference_mode": "first_frame",
      "width": 512,
      "height": 512,
      "reference_images": ["/absolute/path/girl-front.png"],
      "prompt": "A concise FL2VA prompt describing motion from the supplied first frame.",
      "duration_seconds": 12,
      "output_name": "demo"
    }
  ]
}
```

在 clone 下來的儲存庫中執行：

```bash
python3 scripts/runner.py batch \
  --manifest /absolute/path/jobs.json \
  --gpu A100 \
  --timeout 10800 \
  --output-dir /absolute/path/outputs \
  --progress /absolute/path/outputs/progress.json
```

加上 `--dry-run` 可以預覽整份 manifest，不會建立或重用遠端 session。runner 會在建立 session 前驗證所有本機輸入、模式、圖片數與尺寸，逐工作上傳圖片與 prompt、執行 Notebook、下載並驗證 MP4，再處理下一項。後續工作失敗時，已完成的輸出仍會保留。由批次建立的 session 在清理階段會停止，即使中途發生錯誤或逾時也會嘗試停止。若用 `--session NAME` 重用既有 session，想在佇列完成後停止它時，請加上 `--stop-on-complete`。

也可以直接執行已安裝技能中的 runner，不需要留在 clone 下來的儲存庫：

```bash
python3 "${CODEX_HOME:-$HOME/.codex}/skills/minimax-h3-colab/scripts/runner.py" \
  batch --manifest /absolute/path/jobs.json --output-dir /absolute/path/outputs
```

## Prompt 與圖片規則

- 每個工作需要 1–9 張非空白本機參照圖片。
- 圖片順序固定；`<Picture N>` 只依照 1–9 張上傳圖片的順序對應。
- prompt 檔案會以 UTF-8 讀取並作為完整 prompt 傳送；runner 不會翻譯、摘要或改寫內容。
- prompt 不可引用超過該工作的圖片數量的 `<Picture N>`。
- 每支影片長度必須是 4–15 秒。
- 撰寫新 prompt 時，將每個主體對應到參照圖，保持各鏡頭的外觀一致，每個鏡頭只安排一個主要動作。明確描述構圖、運鏡與時間，讓對白和音效對應正確動作。先用 5–8 秒、1–2 個鏡頭試片，避免互相矛盾的動作指示。使用者提供的 prompt 檔案仍維持原文。
- 其他程式需要組合導引式 prompt 時，可以使用 runner 的 `compose_ref2va_prompt` helper，產生 `subject_definitions`、`summary`、`retention_analysis`、有順序的 shot 區塊、`overall_soundscape` 與 `non_diegetic_music`。
- Prompt 寫作可參考 [MiniMax H3 Ref2VA prompt guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md)。

參照圖片用於描述人物與畫面的視覺身份，不會自動產生 shot 時間；請在 prompt 裡明確描述時間與鏡頭變化。

## 直接使用 Notebook

`assets/MiniMax_H3_Turbo_Colab.ipynb` 就是 runner 上傳並執行的 Notebook，也可以手動在 Colab 開啟來檢查或除錯。檔名雖保留 Turbo，實際已支援三種品質模式。Notebook 網頁模式預設使用 FL2VA 首幀；runner 透過環境變數選擇每個工作的模式（`first_frame`／`reference`）、遠端圖片路徑、prompt 路徑、影片長度、seed、品質、尺寸、步數、參照圖處理、diffusion 權重、編碼、輸出路徑與執行逾時。請讓本儲存庫中的 Notebook 與 runner 一起維護，以保持相容。

## 疑難排解

| 現象 | 處理方式 |
| --- | --- |
| 找不到 `colab` | 執行 `uv tool install google-colab-cli`，並確認 uv 工具的 bin 目錄在 `PATH`。 |
| OAuth 或 usage 失敗 | 互動式執行 `colab --auth=oauth2 usage`，依照印出的 Google 授權流程完成設定。 |
| GPU 配置失敗 | 檢查 Colab 方案、compute-unit 餘額、要求的 GPU 與高記憶體可用性；可嘗試 `--no-high-mem` 或其他支援的 GPU。 |
| 品質模式似乎沒生效 | 用 `--dry-run` 檢查；工作內明確設定的優先序高於 CLI 與最外層預設。 |
| 尺寸驗證失敗 | 寬高一起傳入，皆為 32 的倍數，短邊不超過 768，總像素不超過 1344 × 768。 |
| 批次逾時 | 遠端 kernel 可能仍在執行，不要直接重試。runner 會嘗試停止自己建立的 session，並在 progress state 記錄已完成工作。 |
| Prompt 圖片驗證失敗 | 讓 `<Picture N>` 對應該工作 1–9 個 `reference_images` 的 1 起始順序。 |
| 輸出存在但驗證失敗 | 安裝 `ffprobe`，檢查下載檔案是否同時包含視訊與音訊串流。 |

## 離線驗證

不需要 GPU 或 Colab session 即可執行儲存庫測試：

```bash
python3 -m unittest discover -s tests -v
python3 scripts/runner.py --help
./run_colab_inference.sh --help
```

測試會以本機 fake `colab` 與 `ffprobe` 取代真實程式，因此不會消耗 compute units，也不會存取認證資料。

## 範圍與安全

本儲存庫不包含 Google 憑證、Token、模型權重或產生的影片。Colab session 會消耗帳戶的 compute units。請不要把秘密資料放在 prompt、manifest、log 或上傳檔案中；開始真實批次前，先確認 GPU 與 timeout 設定。
