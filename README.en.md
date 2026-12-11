# MiniMax H3 Colab Skill

This repository is a complete, standalone Codex skill for creating short MiniMax H3 FL2VA first-frame or Ref2VA reference-to-video clips from local images through Google Colab. Clone it, install the skill, authenticate the Colab CLI, and invoke the included runner or shell launcher. The repository contains:

- `SKILL.md`: the instructions Codex loads when this skill is selected;
- `scripts/runner.py`: the session, usage, upload, batch, download, and cleanup runner;
- `assets/MiniMax_H3_Turbo_Colab.ipynb`: the notebook executed on the remote Colab runtime;
- `run_colab_inference.sh`: a convenient single-video launcher;
- `install.sh`: a portable, non-destructive skill installer;
- `tests/test_runner.py`: offline tests using a fake Colab CLI.

The local machine only prepares and uploads inputs. Model inference runs on the Colab GPU and the finished MP4 is downloaded back to the path you choose.

## Requirements

- A working Codex installation. The skill is installed into `$CODEX_HOME/skills` when `CODEX_HOME` is set, otherwise into `~/.codex/skills`.
- Python 3.11 or newer for the bundled runner. The runner uses only the Python standard library.
- [`uv`](https://docs.astral.sh/uv/) for installing the Colab CLI, or another supported way to put `colab` on `PATH`.
- [`google-colab-cli`](https://pypi.org/project/google-colab-cli/). The runner was validated with Colab CLI 0.7.4 and uses the documented `version`, `usage`, `new`, `upload`, `exec`, `download`, and `stop` commands. The current CLI release requires Python 3.12 or newer; `uv` can install that interpreter separately from the runner's Python 3.11+ requirement.
- A Google account with access to Colab compute units and a GPU shape that can be allocated. An A100 or equivalent high-memory runtime may require the appropriate Colab plan and available balance.

The optional `ffprobe` program is used to verify that a downloaded MP4 contains both video and audio streams. If `ffprobe` is not installed, the runner still checks that the file exists and is non-empty.

## Clone and install the skill

```bash
git clone https://github.com/weber87na/minimax-h3-colab-skill.git
cd minimax-h3-colab-skill
./install.sh
```

The installer copies the required skill files to:

```text
$CODEX_HOME/skills/minimax-h3-colab
```

When `CODEX_HOME` is unset, the destination is `~/.codex/skills/minimax-h3-colab`.

Use an explicit skills directory when testing or when your Codex configuration is elsewhere:

```bash
./install.sh --dest /absolute/path/to/codex/skills
```

The default operation is idempotent and non-destructive. If the destination already exists, the installer leaves it unchanged and exits successfully. To replace it deliberately, use `--force`; the old directory is first moved to a timestamped `.backup.*` path so it can be recovered:

```bash
./install.sh --force
```

The installer uses a temporary directory and an atomic rename for a new installation. It never copies the repository's Git metadata, tests, README files, or generated output into the installed skill; only `SKILL.md`, `scripts/`, and `assets/` are installed.

After installation, start a new Codex turn or reload the skill list if your Codex client caches available skills. The skill name is `minimax-h3-colab`.

## Install and authenticate Colab CLI

Install the CLI as a user tool:

```bash
uv python install 3.12
uv tool install --python 3.12 google-colab-cli
```

Confirm that it is available:

```bash
colab version
```

The runner defaults to OAuth2. Trigger the first authorization and inspect the account balance with:

```bash
colab --auth=oauth2 usage
```

Follow the URL and code instructions printed by the CLI. The token is stored by the CLI in its normal local configuration; do not put credentials, tokens, or browser state in this repository, a prompt, or a job manifest. If your environment already uses Google Application Default Credentials, choose the alternative provider explicitly:

```bash
COLAB_AUTH=adc colab --auth=adc usage
```

The runner passes `--auth="$COLAB_AUTH"` to every Colab command. Its default is `oauth2`.

## Single-video inference

Create a UTF-8 text file such as `prompt.txt`, then run:

```bash
./run_colab_inference.sh \
  --image /absolute/path/reference_1.png \
  --image /absolute/path/reference_2.jpg \
  --prompt /absolute/path/prompt.txt \
  --output /absolute/path/intro.mp4
```

`--mode` defaults to `reference`: pass 1–9 non-empty image files, exposed to the notebook as `<Picture 1>`, `<Picture 2>`, and so on. Use `--mode first_frame` with exactly one image for FL2VA first-frame conditioning. `--width` and `--height` must be supplied together; each is a multiple of 32 and their area may not exceed 1344×768. The prompt file must be non-empty UTF-8 text and is uploaded unchanged. If `--output` is omitted, the MP4 is written next to the first reference image with a `_minimax_h3.mp4` suffix.

The default clip length is 12 seconds. Use `--duration` (or `H3_DURATION_SECONDS`) for 4–15 seconds, and `--seed` for repeatable comparisons:

```bash
./run_colab_inference.sh \
  --image /absolute/path/reference.png \
  --prompt /absolute/path/prompt.txt \
  --quality high --duration 8 --seed 42 --timeout 10800
```

The shell launcher requests an A100 high-memory runtime by default. These environment variables change the request:

| Variable | Default | Meaning |
| --- | --- | --- |
| `COLAB_AUTH` | `oauth2` | Colab CLI auth strategy: `oauth2` or `adc` |
| `COLAB_GPU` | `A100` | GPU name passed to `colab new` |
| `COLAB_HIGH_MEM` | `1` | Set to `0` to omit `--high-mem` |
| `COLAB_EXEC_TIMEOUT` | `3600` | Per-notebook execution timeout in seconds |
| `COLAB_SESSION_NAME` | generated | Reusable session name for the runner |
| `H3_DURATION_SECONDS` | `12` | Clip duration, from 4 to 15 seconds; overridden by `--duration` |
| `H3_QUALITY_PRESET` | `fast` | Single/batch quality override for root defaults; `--quality` and per-job settings take priority |

## Choosing video quality

Use `--quality high` when you want to spend more GPU time on detail. Start with a 5–8 second clip and 1–2 simple shots. The compatibility default remains `fast`; no existing command silently switches to the heavier model path.

| Preset | Model / Turbo LoRA | Reference steps / first-last steps | Sampler / scheduler | Reference processing | MP4 CRF |
| --- | --- | --- | --- | --- | --- |
| `fast` | Base + Turbo LoRA | 4 / 8 | `euler` / `beta` | `match` | 20 |
| `balanced` | Base, no Turbo LoRA | 20 / 20 | `res_multistep` / `simple` | `match` | 18 |
| `high` | Base, no Turbo LoRA | 50 / 50 | `res_multistep` / `simple` | `max` | 16 |

`match` sizes references to the output; `max` uses the model's larger reference processing limit, up to a 2048-pixel short edge without enlarging smaller inputs, and takes more time. A lower CRF reduces encoding loss and usually increases file size. The base sampling settings follow the [official ComfyUI H3 tutorial](https://docs.comfy.org/tutorials/video/minimax/minimax-h3), which recommends 20 steps and describes increasing to 50 for detail.

All presets default to 1344 × 768. The [open-weight H3 model](https://huggingface.co/MiniMaxAI/MiniMax-H3) uses a native 768-pixel short edge; the hosted service's 2K capability does not imply native 2K support here. Custom dimensions must be multiples of 32, have a shortest edge no greater than 768, and cover no more than 1344 × 768 pixels. Use `--width 768 --height 1344` for portrait. Pass width and height together.

`high` uses the FP16 video VAE. The diffusion variant remains hardware-aware `auto` unless overridden. Choosing `bf16` applies to diffusion weights only; it does not make the text encoder or all other components full precision.

Both single and batch commands accept these optional overrides:

| CLI option | Manifest key | Purpose |
| --- | --- | --- |
| `--quality fast\|balanced\|high` | `quality_preset` | Select the preset |
| `--width N --height N` | `width`, `height` | Set an allowed output canvas |
| `--steps N` | `steps` | Override sampling steps (integer 1–100) |
| `--crf N` | `video_crf` | Override MP4 compression (integer 0–51) |
| `--reference-image-size match\|max` | `reference_image_size` | Choose reference processing size |
| `--diffusion-variant auto\|bf16\|int8_convrot\|fp8_scaled` | `diffusion_variant` | Select diffusion weights; `auto` chooses automatically |
| `--dry-run` | — | Validate inputs and print resolved settings without allocating Colab |

Explicit settings override the corresponding preset values. Extra steps on the Turbo preset are not a reliable way to improve quality; use the base-model presets for a detail-focused trial. For batches, root manifest fields are defaults; CLI overrides replace those root defaults, and each job's explicit fields take precedence over both. For example, `batch --quality high` still respects a job with `"quality_preset": "fast"`. Other explicit root settings, such as `"steps": 12`, remain overrides even when you select a different quality preset; inspect `--dry-run` for the effective result. If `H3_QUALITY_PRESET` is set, it overrides the root quality default for both commands; an explicit `--quality` overrides the environment value, and an explicit per-job quality has final priority. Single-video commands additionally accept `--duration` and `--seed`.

Preview the high-quality configuration before allocating compute:

```bash
./run_colab_inference.sh \
  --image /absolute/path/reference.png \
  --prompt /absolute/path/prompt.txt \
  --quality high --duration 8 --seed 42 --timeout 10800 --dry-run
```

Remove `--dry-run` to generate the clip. `high` is substantially more expensive than Turbo and may require a longer timeout or more available GPU memory; `10800` seconds is a starting allowance, not a completion guarantee. Presets do not guarantee better motion, anatomy, identity, or adherence. These bundled configurations have not yet been compared using real GPU renders. For a fair A/B test, keep references, prompt, duration, canvas, and seed fixed, and review the actual clips. The JSON sidecar beside each MP4 (`result.mp4` → `result.json`) records effective settings and model versions to make the comparison traceable.

## Batch inference

For several clips, keep all jobs in one manifest so they reuse one Colab session. Model weights can remain loaded when the configuration matches; changing quality or diffusion variants can require different weights. Example `jobs.json`:

```json
{
  "quality_preset": "high",
  "jobs": [
    {
      "id": "intro",
      "title": "Presenter introduction",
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

Run the batch from the cloned repository:

```bash
python3 scripts/runner.py batch \
  --manifest /absolute/path/jobs.json \
  --gpu A100 \
  --timeout 10800 \
  --output-dir /absolute/path/outputs \
  --progress /absolute/path/outputs/progress.json
```

Add `--dry-run` to inspect the full manifest without creating or reusing a remote session. The runner validates all local inputs, modes, image counts, and dimensions before starting. It uploads each job's references and prompt, executes the bundled notebook, downloads and verifies the MP4, and continues with the next job. A later failure does not delete completed outputs. A session created by the batch is stopped during cleanup, including after an error or timeout. If you pass `--session NAME` to reuse an existing session, add `--stop-on-complete` when that session should be stopped after the queue.

The installed skill can also be invoked directly without the cloned repository:

```bash
python3 "${CODEX_HOME:-$HOME/.codex}/skills/minimax-h3-colab/scripts/runner.py" \
  batch --manifest /absolute/path/jobs.json --output-dir /absolute/path/outputs
```

## Prompt and image rules

- Each job needs 1–9 non-empty local reference images.
- Image order is stable and is the only mapping used for `<Picture N>` tags.
- A prompt file is read as UTF-8 and sent as the complete prompt; the runner does not translate, summarize, or rewrite it.
- A prompt cannot refer to a picture number greater than the number of images uploaded for that job.
- Each video duration must be between 4 and 15 seconds.
- When creating a new prompt, assign each subject to its reference, preserve appearance across shots, and use one main action per shot. Specify framing, camera movement, and timing; keep dialogue and sounds attached to the correct action. Start with 1–2 shots in 5–8 seconds and avoid conflicting motion instructions. Supplied prompt files remain unchanged.
- For guided prompts in another application, use the runner's `compose_ref2va_prompt` helper to produce `subject_definitions`, `summary`, `retention_analysis`, ordered shot blocks, `overall_soundscape`, and `non_diegetic_music`.
- The reference image guide is available in the [MiniMax H3 Ref2VA prompt guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md).

Reference images describe visual identity and appearance. They do not automatically create shot timestamps; describe timing and camera changes in the prompt.

## Direct notebook use

`assets/MiniMax_H3_Turbo_Colab.ipynb` is the exact notebook the runner uploads and executes. It can also be opened manually in Colab for inspection or debugging. Despite its historical Turbo filename, it supports all three quality presets. The runner's environment variables select reference mode, remote image paths, prompt path, duration, seed, quality, dimensions, steps, reference processing, diffusion weights, encoding, output path, and execution timeout. Keep the notebook copy in this repository with the runner so the two stay compatible.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| `colab` is missing | Run `uv tool install google-colab-cli`, then ensure the uv tool bin directory is on `PATH`. |
| OAuth or usage fails | Run `colab --auth=oauth2 usage` interactively and complete the printed Google authorization flow. |
| GPU allocation fails | Check Colab plan, compute-unit balance, requested GPU, and high-memory availability. Try `--no-high-mem` or another supported GPU. |
| Quality preset appears ignored | Use `--dry-run`; explicit per-job settings take priority over CLI and root defaults. |
| Canvas is rejected | Supply width and height together; use multiples of 32, a short edge at most 768 pixels, and an area at most 1344 × 768. |
| A batch times out | Do not blindly retry while the remote kernel may still be running. The runner attempts to stop a session it owns and records completed jobs in progress state. |
| Prompt picture validation fails | Match `<Picture N>` to the 1-based order of the 1–9 `reference_images` entries. |
| Output exists but is rejected | Install `ffprobe` and inspect the downloaded file's video and audio streams. |

## Offline validation

No GPU or Colab session is needed to run the repository tests:

```bash
python3 -m unittest discover -s tests -v
python3 scripts/runner.py --help
./run_colab_inference.sh --help
```

The tests replace `colab` and `ffprobe` with local fakes, so they do not spend compute units or access credentials.

## Scope and safety

This repository does not contain Google credentials, tokens, model weights, or generated videos. Colab sessions consume the account's compute units. Do not place secrets in prompts, manifests, logs, or uploaded files. Review the requested GPU and timeout before starting a real batch.
