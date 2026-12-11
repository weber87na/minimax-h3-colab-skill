---
name: minimax-h3-colab
description: Create short MiniMax H3 first-frame or reference-to-video clips from local images through Google Colab CLI, with fast, balanced, and high quality presets. Use when a user asks for image-guided H3 video generation or a sequential batch of clips.
---

# MiniMax H3 on Colab

Use the bundled notebook and `scripts/runner.py` to generate MiniMax H3 video from local images. Jobs default to Ref2VA; choose `first_frame` for FL2VA first-frame conditioning. The Colab CLI must be installed and authenticated with an available compute-unit balance and GPU allocation.

## Workflow

1. Inspect the requested image(s) and any supplied prompt file. `reference` accepts 1–9 ordered images mapped to `<Picture 1>` through `<Picture 9>`; keep appearance consistent between shots. `first_frame` requires exactly one image and uses FL2VA first-frame conditioning.
2. If the user supplied a prompt file, pass it through unchanged. Otherwise, for `reference`, write a complete Ref2VA prompt with `subject_definitions`, `summary`, `retention_analysis`, `detailed_description` shot blocks, `overall_soundscape`, and `non_diegetic_music`. Give each shot one main action, a clear camera instruction, and timing that fits the clip; describe continuity, dialogue, and sounds without conflicting instructions. Include dialogue in its shot with `<d>[Chinese] ...</d>` when requested. Use `compose_ref2va_prompt` for structured shot input. For `first_frame`, describe motion and shots from the supplied opening image using FL2VA prompt conventions.
3. Select quality explicitly when the user expresses a preference: use `high` for best-detail attempts, `balanced` for a middle ground, or `fast` for quick drafts. Unspecified quality remains `fast` for compatibility. Explain that higher quality costs more GPU time and is not a guarantee. For a first high-quality trial, prefer 5–8 seconds and 1–2 shots; allow `--timeout 10800` and compare with the same seed, images, and prompt.
4. Put jobs in a UTF-8 JSON manifest. Run `batch --dry-run` to inspect effective settings and validate inputs without allocating Colab. Check access and balance with `python3 scripts/runner.py usage --json` before inference. Sufficient compute units do not guarantee GPU or high-memory allocation; report failures plainly.
5. Run one batch. The runner uploads each job's images and prompt, executes the notebook sequentially on the same live session, downloads each MP4 and its settings metadata, and stops the session when it created it. For an existing session, pass `--stop-on-complete` when the user wants it stopped after the batch.
6. Confirm each output exists and report its path and effective quality. Preserve completed clips if a later job fails. Do not claim a visual quality improvement from offline validation alone; inspect actual generated clips before making that claim.

## Quality controls

| Preset | Model / Turbo LoRA | Reference steps / first-last steps | Sampler / scheduler | Reference image size | Video CRF |
| --- | --- | --- | --- | --- | --- |
| `fast` (default) | Base + Turbo LoRA | 4 / 8 | `euler` / `beta` | `match` | 20 |
| `balanced` | Base, no Turbo LoRA | 20 / 20 | `res_multistep` / `simple` | `match` | 18 |
| `high` | Base, no Turbo LoRA | 50 / 50 | `res_multistep` / `simple` | `max` | 16 |

All presets default to a 1344 × 768 canvas. This open-weight model is a native 768-short-edge model, not the hosted 2K service. Width and height must be multiples of 32, have a shortest edge no greater than 768, and cover at most 1344 × 768 pixels; portrait 768 × 1344 is supported. More steps, larger references, and a lower CRF can preserve more detail, but do not guarantee better motion or identity consistency. `max` reference processing uses the model's maximum reference size (up to a 2048-pixel short edge, without enlarging smaller inputs) and is slower. `high` uses the FP16 video VAE. Diffusion weights still default to hardware-aware `auto`; selecting `bf16` affects diffusion weights only, not every model component.

Single and batch commands accept `--quality fast|balanced|high`, `--width`, `--height`, `--steps`, `--crf`, `--reference-image-size match|max`, `--diffusion-variant auto|bf16|int8_convrot|fp8_scaled`, and `--dry-run`. Supply width and height together. Single commands also accept `--duration` and `--seed`. Explicit settings override the corresponding preset values. Steps must be integers from 1–100; adding steps to Turbo is not a reliable quality upgrade. CRF ranges from 0–51. Do not force a larger output size as a substitute for better source detail.

Manifest root keys set batch defaults: `quality_preset`, `width`, `height`, `steps`, `video_crf`, `reference_image_size`, and `diffusion_variant`. Each job may override these defaults. CLI options override root defaults only; explicit job settings still win. `H3_QUALITY_PRESET` overrides the root quality default for both commands; explicit `--quality` overrides that environment value, and a job's explicit quality still wins. The JSON sidecar beside each MP4 (`result.mp4` → `result.json`) records effective settings and model versions for comparison.

Example high-quality manifest:

```json
{
  "quality_preset": "high",
  "jobs": [
    {
      "title": "intro",
      "reference_images": ["/absolute/path/girl.jpg"],
      "prompt_file": "/absolute/path/prompt.txt",
      "inference_mode": "reference",
      "width": 1344,
      "height": 768,
      "duration_seconds": 8,
      "seed": 42,
      "output_name": "intro"
    }
  ]
}
```

Omit `inference_mode` to keep the compatible `reference` default. Width and height default to 1344×768; each must be a positive multiple of 32 and their area must not exceed 1344×768 pixels. A first-frame job must have exactly one reference image.

Run from this skill directory:

```bash
python3 scripts/runner.py batch --manifest /absolute/path/jobs.json --dry-run
python3 scripts/runner.py batch --manifest /absolute/path/jobs.json --gpu A100 --timeout 10800 --output-dir /absolute/path/outputs
```

For a single FL2VA clip, pass `--mode first_frame` and one `--image` to `scripts/runner.py single`; optionally set `--width` and `--height`. The shell launcher accepts the same options.

Use `--no-high-mem` when high-memory allocation is unavailable or not desired. For a named existing session, add `--session SESSION --stop-on-complete` if the requested workflow should end that session.

On Windows hosts, run the Colab CLI and this runner inside WSL, where the CLI is installed and authenticated.

## Operational limits

- Each job requires 1–9 non-empty images, a non-empty UTF-8 prompt, and a duration from 4–15 seconds. `first_frame` requires exactly one image.
- Keep all jobs in one batch to reuse the same Colab session. Changing presets, modes, or model variants may require loading different model weights.
- Do not blindly retry a timed-out `colab exec`: the remote kernel may still be working. The runner stops sessions it owns during cleanup and records completed jobs before reporting the failure.
- Do not expose OAuth credentials or runtime tokens in prompts, manifests, browser state, or logs.
- The bundled `assets/MiniMax_H3_Turbo_Colab.ipynb` supports all three presets despite its compatibility filename.
- Presets follow the [ComfyUI H3 workflow guidance](https://docs.comfy.org/tutorials/video/minimax/minimax-h3) and [MiniMax H3 model documentation](https://huggingface.co/MiniMaxAI/MiniMax-H3). No real GPU A/B comparison of these bundled presets has been performed.
