from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import runner


FAKE_COLAB = r'''#!PYTHON_EXECUTABLE
import json, os, pathlib, shutil, sys
args = sys.argv[1:]
if args and args[0].startswith("--auth="):
    args = args[1:]
command = args[0]
args = args[1:]
root = pathlib.Path(os.environ["FAKE_COLAB_STATE_DIR"])
root.mkdir(parents=True, exist_ok=True)
log = root / "calls.jsonl"
def record(kind, **values):
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"command": kind, **values}) + "\n")
if command == "usage":
    record("usage")
    print("Current balance: 100.00 compute units")
    print("Usage rate: 0.00/hr")
    print("Active assignments: 0")
elif command == "new":
    record("new", args=args)
    print("Session created")
elif command == "stop":
    record("stop", args=args)
    print("Session stopped")
elif command == "upload":
    remote = args[-1]
    source = pathlib.Path(args[-2])
    remote_path = root / "remote" / remote.lstrip("/")
    remote_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, remote_path)
    record("upload", remote=remote, source=source.name)
elif command == "exec":
    envs = [args[i + 1] for i, value in enumerate(args[:-1]) if value == "--env"]
    values = dict(item.split("=", 1) for item in envs)
    output = values["H3_OUTPUT_PATH"]
    record(
        "exec", output=output, mode=values["H3_INFERENCE_MODE"],
        refs=json.loads(values["H3_REFERENCE_IMAGES"]) if "H3_REFERENCE_IMAGES" in values else [],
        input_image=values.get("H3_INPUT_IMAGE"), prompt=values["H3_PROMPT_FILE"],
        width=values.get("H3_WIDTH"), height=values.get("H3_HEIGHT"),
        env=values, timeout=args[args.index("--timeout") + 1],
    )
    if os.environ.get("FAKE_LONG_LOG"):
        print(os.environ["FAKE_LONG_LOG"])
        print("Prompt leak <Picture 1> should be filtered")
    if values.get("H3_OUTPUT_PREFIX") == os.environ.get("FAKE_FAIL_PREFIX"):
        print("simulated inference failure", file=sys.stderr)
        sys.exit(7)
    remote_path = root / "remote" / output.lstrip("/")
    remote_path.parent.mkdir(parents=True, exist_ok=True)
    remote_path.write_bytes(b"fake video bytes")
    metadata_path = root / "remote" / values["H3_METADATA_PATH"].lstrip("/")
    metadata_path.write_text(json.dumps({
        "seed": int(values["H3_SEED"]),
        "quality_preset": values["H3_QUALITY_PRESET"],
        "effective_diffusion_variant": "int8_convrot",
        "notebook_metadata_downloaded": True,
    }), encoding="utf-8")
elif command == "download":
    remote = args[-2]
    target = pathlib.Path(args[-1])
    source = root / "remote" / remote.lstrip("/")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    record("download", remote=remote, target=target.name)
else:
    print("unexpected fake command: " + command, file=sys.stderr)
    sys.exit(2)
'''

FAKE_FFPROBE = r'''#!PYTHON_EXECUTABLE
print('{"streams":[{"codec_type":"video"},{"codec_type":"audio"}]}')
'''


class RunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.fake_bin = self.root / "bin"
        self.fake_bin.mkdir()
        for name, content in (("colab", FAKE_COLAB), ("ffprobe", FAKE_FFPROBE)):
            path = self.fake_bin / name
            path.write_text(content.replace("PYTHON_EXECUTABLE", sys.executable), encoding="utf-8")
            path.chmod(0o755)
        self.state_dir = self.root / "state"
        self.env_patch = patch.dict(os.environ, {
            "PATH": f"{self.fake_bin}:{Path(sys.executable).parent}:/usr/bin:/bin",
            "FAKE_COLAB_STATE_DIR": str(self.state_dir),
        })
        self.env_patch.start()

    def tearDown(self) -> None:
        self.env_patch.stop()
        self.temp.cleanup()

    def manifest(self, job_count: int = 2, prompt_file: bool = False) -> Path:
        jobs = []
        for index in range(job_count):
            image = self.root / f"reference-{index}.png"
            image.write_bytes(b"fake image")
            job = {
                "id": f"job-{index}",
                "title": f"clip {index}",
                "reference_images": [str(image)],
                "prompt": f"complete prompt <Picture 1> for clip {index}",
                "duration_seconds": 8,
                "seed": 100 + index,
                "output_name": f"clip-{index}",
            }
            if prompt_file:
                prompt = self.root / f"prompt-{index}.txt"
                prompt.write_text(job.pop("prompt"), encoding="utf-8")
                job["prompt_file"] = str(prompt)
            jobs.append(job)
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
        return manifest

    def calls(self) -> list[dict[str, object]]:
        path = self.state_dir / "calls.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []

    def run_manifest(self, manifest: Path, **overrides) -> dict:
        options = dict(
            session=None, gpu="A100", high_mem=True, stop_on_complete=False,
            progress_path=None, output_dir=self.root / "outputs", exec_timeout=100,
        )
        options.update(overrides)
        return runner.run_batch(manifest, **options)

    def shell_arguments(self) -> list[str]:
        manifest = self.manifest(1, prompt_file=True)
        job = json.loads(manifest.read_text(encoding="utf-8"))["jobs"][0]
        return [
            str(Path(__file__).resolve().parents[1] / "run_colab_inference.sh"),
            "--image", job["reference_images"][0], "--prompt", job["prompt_file"],
            "--output", str(self.root / "from-shell.mp4"),
        ]

    def test_quality_presets_keep_legacy_fast_and_use_base_model_for_quality(self) -> None:
        fast = runner.resolve_render_settings({}, {})
        self.assertEqual(fast["quality_preset"], "fast")
        self.assertEqual((fast["steps"], fast["sampler"], fast["scheduler"]), (4, "euler", "beta"))
        self.assertTrue(fast["use_turbo"])
        balanced = runner.resolve_render_settings({"quality_preset": "balanced"}, {})
        high = runner.resolve_render_settings({"quality_preset": "high"}, {})
        for settings in (balanced, high):
            self.assertFalse(settings["use_turbo"])
            self.assertEqual((settings["sampler"], settings["scheduler"]), ("res_multistep", "simple"))
        self.assertEqual(balanced["steps"], 20)
        self.assertEqual((high["steps"], high["video_crf"], high["reference_image_size"]), (50, 16, "max"))

    def test_manifest_cli_and_job_settings_precedence(self) -> None:
        manifest = self.manifest(2)
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data.update(quality_preset="high", steps=40, width=1344, height=768, video_crf=19)
        data["jobs"][0].update(quality_preset="fast", steps=6, width=1024, height=576)
        manifest.write_text(json.dumps(data), encoding="utf-8")
        jobs = runner.resolve_jobs(data, self.root / "outputs")
        self.assertEqual(jobs[0]["render_settings"]["quality_preset"], "fast")
        self.assertEqual(jobs[0]["render_settings"]["steps"], 6)
        self.assertEqual(jobs[1]["render_settings"]["quality_preset"], "high")
        self.assertEqual(jobs[1]["render_settings"]["steps"], 40)
        result = subprocess.run([
            sys.executable, str(runner.SKILL_DIR / "scripts" / "runner.py"), "batch",
            "--manifest", str(manifest), "--output-dir", str(self.root / "outputs"),
            "--quality", "balanced", "--steps", "30", "--width", "768", "--height", "1344",
            "--crf", "17", "--reference-image-size", "max", "--diffusion-variant", "bf16", "--dry-run",
        ], capture_output=True, text=True, check=True, timeout=30)
        jobs = json.loads(result.stdout)["jobs"]
        first, second = (job["render_settings"] for job in jobs)
        self.assertEqual((first["quality_preset"], first["steps"], first["width"], first["height"]), ("fast", 6, 1024, 576))
        self.assertEqual((second["quality_preset"], second["steps"], second["width"], second["height"]), ("balanced", 30, 768, 1344))
        for settings in (first, second):
            self.assertEqual((settings["video_crf"], settings["reference_image_size"], settings["diffusion_variant"]), (17, "max", "bf16"))
        self.assertEqual(self.calls(), [])

    def test_invalid_render_settings_fail_before_any_colab_call(self) -> None:
        manifest = self.manifest(1)
        for invalid in (
            {"quality_preset": "ultra"}, {"quality_preset": ["high"]},
            {"steps": 0}, {"steps": 101}, {"steps": 2.5}, {"steps": True},
            {"video_crf": -1}, {"video_crf": 52}, {"reference_image_size": "original"},
            {"diffusion_variant": "fp16"}, {"width": 1345}, {"width": 1376},
            {"width": 1024, "height": 1024}, {"height": 0}, {"width": True},
        ):
            with self.subTest(settings=invalid), patch.object(runner, "call_colab") as colab:
                with self.assertRaises(ValueError):
                    self.run_manifest(manifest, render_defaults=invalid)
                colab.assert_not_called()

    def test_invalid_execution_timeout_fails_before_colab(self) -> None:
        manifest = self.manifest(1)
        for timeout in (0, -1, float("nan"), float("inf")):
            with self.subTest(timeout=timeout), patch.object(runner, "call_colab") as colab:
                with self.assertRaisesRegex(ValueError, "timeout"):
                    self.run_manifest(manifest, exec_timeout=timeout)
                colab.assert_not_called()

    def test_sidecar_cannot_overwrite_source_manifest_or_prompt(self) -> None:
        for source_kind in ("manifest", "prompt"):
            with self.subTest(source=source_kind):
                manifest = self.manifest(1, prompt_file=True)
                data = json.loads(manifest.read_text(encoding="utf-8"))
                source = manifest
                if source_kind == "prompt":
                    source = self.root / "source-prompt.json"
                    source.write_text("complete prompt for <Picture 1>", encoding="utf-8")
                    data["jobs"][0]["prompt_file"] = str(source)
                data["jobs"][0]["output_path"] = str(source.with_suffix(".mp4"))
                manifest.write_text(json.dumps(data), encoding="utf-8")
                before = source.read_bytes()
                with patch.object(runner, "call_colab") as colab:
                    with self.assertRaisesRegex(ValueError, "overwrite an input"):
                        self.run_manifest(manifest)
                    colab.assert_not_called()
                self.assertEqual(source.read_bytes(), before)
                self.assertFalse(source.with_suffix(".mp4").exists())

    def test_progress_cannot_overwrite_metadata_sidecar(self) -> None:
        manifest = self.manifest(1)
        data = json.loads(manifest.read_text(encoding="utf-8"))
        output = self.root / "final-video.mp4"
        data["jobs"][0]["output_path"] = str(output)
        manifest.write_text(json.dumps(data), encoding="utf-8")
        sidecar = output.with_suffix(".json")
        sidecar.write_bytes(b'{"existing": "settings"}')
        before = manifest.read_bytes()
        with patch.object(runner, "call_colab") as colab:
            with self.assertRaisesRegex(ValueError, "Progress path"):
                self.run_manifest(manifest, progress_path=sidecar)
            colab.assert_not_called()
        self.assertEqual(manifest.read_bytes(), before)
        self.assertEqual(sidecar.read_bytes(), b'{"existing": "settings"}')
        self.assertFalse(output.exists())

    def test_dry_run_never_looks_up_or_calls_colab(self) -> None:
        manifest = self.manifest(1)
        with patch.object(runner, "_colab_path", side_effect=AssertionError("must stay offline")) as lookup:
            result = self.run_manifest(manifest, dry_run=True, render_defaults={"quality_preset": "high"})
        lookup.assert_not_called()
        self.assertEqual(result["status"], "dry_run")
        self.assertEqual(result["jobs"][0]["seed"], 100)
        self.assertEqual(result["jobs"][0]["render_settings"]["steps"], 50)
        self.assertEqual(self.calls(), [])
        self.assertFalse(Path(result["jobs"][0]["output"]).exists())

    def test_shell_dry_run_works_without_colab_installed(self) -> None:
        arguments = self.shell_arguments()
        (self.fake_bin / "colab").unlink()
        # An isolated PATH proves the launcher does not require an installed CLI.
        for command, source in (("python3", sys.executable), ("dirname", "/usr/bin/dirname")):
            (self.fake_bin / command).symlink_to(source)
        environment = {**os.environ, "PATH": str(self.fake_bin)}
        result = subprocess.run(["/bin/bash", *arguments, "--quality", "high", "--seed", "42", "--dry-run"],
                                env=environment, capture_output=True, text=True, check=True, timeout=30)
        preview = json.loads(result.stdout)
        self.assertEqual(preview["status"], "dry_run")
        self.assertEqual(preview["jobs"][0]["seed"], 42)
        self.assertEqual(preview["jobs"][0]["render_settings"]["quality_preset"], "high")
        self.assertEqual(self.calls(), [])

    def test_shell_rejects_unpaired_dimensions_before_session_creation(self) -> None:
        result = subprocess.run([*self.shell_arguments(), "--width", "768"],
                                capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("both --width and --height", result.stderr)
        self.assertEqual(self.calls(), [])

    def test_shell_forwards_all_quality_flags_and_downloads_metadata(self) -> None:
        subprocess.run([
            *self.shell_arguments(), "--quality", "high", "--duration", "6", "--seed", "987654321",
            "--width", "768", "--height", "1344", "--steps", "48", "--crf", "15",
            "--reference-image-size", "max", "--diffusion-variant", "bf16", "--timeout", "10800",
        ], capture_output=True, text=True, check=True, timeout=30)
        call = next(call for call in self.calls() if call["command"] == "exec")
        expected_env = {
            "H3_QUALITY_PRESET": "high", "H3_DURATION_SECONDS": "6.0", "H3_SEED": "987654321",
            "H3_WIDTH": "768", "H3_HEIGHT": "1344", "H3_STEPS": "48", "H3_VIDEO_CRF": "15",
            "H3_REFERENCE_IMAGE_SIZE": "max", "H3_DIFFUSION_VARIANT": "bf16", "H3_JOB_TIMEOUT_SECONDS": "10800.0",
        }
        self.assertEqual({key: call["env"][key] for key in expected_env}, expected_env)
        self.assertEqual(float(call["timeout"]), 10800)
        metadata = json.loads((self.root / "from-shell.json").read_text(encoding="utf-8"))
        self.assertTrue(metadata["notebook_metadata_downloaded"])
        self.assertEqual(metadata["effective_diffusion_variant"], "int8_convrot")
        self.assertEqual(metadata["seed"], 987654321)
        self.assertEqual(metadata["requested_seed"], 987654321)
        self.assertEqual(metadata["requested_duration_seconds"], 6)
        self.assertEqual(metadata["requested_settings"]["steps"], 48)
        self.assertFalse(metadata["requested_settings"]["use_turbo"])
        self.assertTrue(any(call["command"] == "download" and call["target"] == "from-shell.json" for call in self.calls()))

    def test_extended_timeout_reaches_colab_cli_and_host_watchdog(self) -> None:
        with patch.object(runner, "call_colab", wraps=runner.call_colab) as colab:
            result = self.run_manifest(self.manifest(1), exec_timeout=10800)
        self.assertEqual(result["status"], "completed")
        call = next(item for item in colab.call_args_list if item.args[0][0] == "exec")
        args = call.args[0]
        self.assertEqual(float(args[args.index("--timeout") + 1]), 10800)
        self.assertIn("H3_JOB_TIMEOUT_SECONDS=10800", args)
        self.assertEqual(call.kwargs["timeout"], 10860)

    def test_usage_parser_handles_labelled_colab_cli_output(self) -> None:
        result = runner.parse_usage("Current balance: 1,234.50 compute units\nUsage rate: 12.00/hr\nActive assignments: 3\n")
        self.assertEqual(result["balance"], 1234.5)
        self.assertEqual(result["active_assignments"], 3)

    def test_usage_command_reads_colab_through_cli(self) -> None:
        result = runner.get_usage()
        self.assertEqual(result["balance"], 100.0)
        self.assertEqual(result["rate_per_hour"], 0.0)
        self.assertEqual(result["active_assignments"], 0)

    def test_guided_prompt_builds_shots_and_checks_picture_mapping(self) -> None:
        prompt = runner.compose_ref2va_prompt(
            subject_definitions="<Subject 1> is the presenter in <Picture 1>.",
            summary="A short introduction.",
            retention_analysis="<Subject 1> remains consistent across [Shot 1].",
            shots=[
                {"start_seconds": 0, "description": "Faces the camera.", "dialogue": "大家好！"},
                {"start_seconds": 4.2, "description": "Gestures toward a terminal card."},
            ],
            overall_soundscape="Quiet studio ambience.",
            non_diegetic_music="N/A",
            image_count=1,
            duration_seconds=8,
            detailed_description="Opening: a clean blue studio with a terminal card beside the presenter.",
        )
        self.assertIn("<d>[Chinese] 大家好！</d>", prompt)
        self.assertIn("[Shot 2] At 00:04.200", prompt)
        self.assertIn("Opening: a clean blue studio", prompt)
        with self.assertRaisesRegex(ValueError, "Picture"):
            runner.compose_ref2va_prompt(
                subject_definitions="<Subject 1> uses <Picture 2>.",
                summary="Summary", retention_analysis="Retention",
                shots=[{"start_seconds": 0, "description": "Faces camera."}],
                overall_soundscape="Room tone", non_diegetic_music="N/A",
                image_count=1, duration_seconds=8,
            )

    def test_batch_reuses_one_session_and_preserves_prompt_file_content(self) -> None:
        manifest = self.manifest(2, prompt_file=True)
        state_path = self.root / "progress.json"
        result = runner.run_batch(
            manifest, session=None, gpu="A100", high_mem=True, stop_on_complete=False,
            progress_path=state_path, output_dir=self.root / "outputs", exec_timeout=100,
        )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["completed_count"], 2)
        self.assertEqual(result["session_status"], "stopped")
        self.assertTrue(all(Path(item["output"]).is_file() for item in result["results"]))
        calls = self.calls()
        self.assertEqual(sum(call["command"] == "new" for call in calls), 1)
        self.assertEqual(sum(call["command"] == "exec" for call in calls), 2)
        self.assertEqual(sum(call["command"] == "stop" for call in calls), 1)
        exec_calls = [call for call in calls if call["command"] == "exec"]
        self.assertTrue(all(call["mode"] == "reference" for call in exec_calls))
        self.assertTrue(all(call["width"] == "1344" and call["height"] == "768" for call in exec_calls))
        uploads = [call for call in calls if call["command"] == "upload"]
        self.assertEqual(len({call["remote"] for call in uploads}), 4)

    def test_failed_later_job_keeps_completed_video_and_stops_session(self) -> None:
        manifest = self.manifest(2)
        with patch.dict(os.environ, {"FAKE_FAIL_PREFIX": "MiniMax_H3_job-1"}):
            result = runner.run_batch(
                manifest, session=None, gpu="A100", high_mem=False, stop_on_complete=False,
                progress_path=None, output_dir=self.root / "outputs", exec_timeout=100,
            )
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["completed_count"], 1)
        self.assertEqual(result["failed_count"], 1)
        self.assertTrue(Path(result["results"][0]["output"]).is_file())
        self.assertEqual(sum(call["command"] == "stop" for call in self.calls()), 1)

    def test_shell_launcher_accepts_multiple_local_images_and_prompt_file(self) -> None:
        image_one = self.root / "ref-one.png"
        image_two = self.root / "ref-two.jpg"
        prompt = self.root / "prompt.txt"
        output = self.root / "from-shell.mp4"
        image_one.write_bytes(b"fake png bytes")
        image_two.write_bytes(b"fake jpeg bytes")
        prompt_content = "complete prompt with <Picture 1> and <Picture 2>\n"
        prompt.write_text(prompt_content, encoding="utf-8")
        project = Path(__file__).resolve().parents[1]
        subprocess.run([
            str(project / "run_colab_inference.sh"),
            "--image", str(image_one), "--image", str(image_two),
            "--prompt", str(prompt), "--output", str(output),
        ], env=os.environ.copy(), capture_output=True, text=True, check=True, timeout=30)
        self.assertEqual(output.read_bytes(), b"fake video bytes")
        calls = self.calls()
        self.assertEqual(sum(call["command"] == "new" for call in calls), 1)
        self.assertEqual(sum(call["command"] == "exec" for call in calls), 1)
        self.assertEqual(sum(call["command"] == "stop" for call in calls), 1)
        exec_call = next(call for call in calls if call["command"] == "exec")
        self.assertEqual(len(exec_call["refs"]), 2)
        uploaded_prompt = self.state_dir / "remote" / str(exec_call["prompt"]).lstrip("/")
        self.assertEqual(uploaded_prompt.read_text(encoding="utf-8"), prompt_content)

    def test_shell_launcher_passes_first_frame_mode_and_dimensions(self) -> None:
        image = self.root / "first-frame.png"
        prompt = self.root / "prompt.txt"
        image.write_bytes(b"fake png bytes")
        prompt.write_text("A concise motion prompt.\n", encoding="utf-8")
        project = Path(__file__).resolve().parents[1]
        subprocess.run([
            str(project / "run_colab_inference.sh"),
            "--image", str(image), "--prompt", str(prompt),
            "--mode", "first_frame", "--width", "512", "--height", "512",
        ], env=os.environ.copy(), capture_output=True, text=True, check=True, timeout=30)
        exec_call = next(call for call in self.calls() if call["command"] == "exec")
        reference_upload = next(
            call for call in self.calls()
            if call["command"] == "upload" and call["remote"].endswith("_reference_1.img")
        )
        self.assertEqual(exec_call["mode"], "first_frame")
        self.assertEqual(exec_call["input_image"], reference_upload["remote"])
        self.assertEqual((exec_call["width"], exec_call["height"]), ("512", "512"))

    def test_resolve_jobs_rejects_duplicate_job_ids_and_outputs(self) -> None:
        manifest = self.manifest(2)
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["jobs"][1]["id"] = data["jobs"][0]["id"]
        with self.assertRaisesRegex(ValueError, "duplicates job id"):
            runner.resolve_jobs(data, self.root / "output")
        data["jobs"][1]["id"] = "job-1"
        data["jobs"][1]["output_path"] = str(self.root / "same.mp4")
        data["jobs"][0]["output_path"] = str(self.root / "same.mp4")
        with self.assertRaisesRegex(ValueError, "same output path"):
            runner.resolve_jobs(data, self.root / "output")

    def test_resolve_jobs_rejects_picture_tags_outside_uploaded_references(self) -> None:
        manifest = self.manifest(1)
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["jobs"][0]["prompt"] += " <Picture 2>"
        manifest.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Picture"):
            runner.resolve_jobs(data, self.root / "output")

    def test_first_frame_mode_sets_single_image_and_output_dimensions(self) -> None:
        manifest = self.manifest(1)
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["jobs"][0].update({"inference_mode": "first_frame", "width": 512, "height": 512})
        manifest.write_text(json.dumps(data), encoding="utf-8")

        result = runner.run_batch(
            manifest, session=None, gpu="A100", high_mem=False, stop_on_complete=False,
            progress_path=None, output_dir=self.root / "outputs", exec_timeout=100,
        )

        self.assertEqual(result["status"], "completed")
        exec_call = next(call for call in self.calls() if call["command"] == "exec")
        self.assertEqual(exec_call["mode"], "first_frame")
        self.assertEqual(exec_call["refs"], [])
        self.assertEqual(exec_call["input_image"], "/content/h3_job-0_reference_1.img")
        self.assertEqual((exec_call["width"], exec_call["height"]), ("512", "512"))

    def test_resolve_jobs_validates_mode_reference_count_and_dimensions(self) -> None:
        manifest = self.manifest(2)
        data = json.loads(manifest.read_text(encoding="utf-8"))
        resolved = runner.resolve_jobs(data, self.root / "output")
        self.assertEqual(resolved[0]["inference_mode"], "reference")
        self.assertEqual((resolved[0]["width"], resolved[0]["height"]), (1344, 768))

        data["jobs"][0]["inference_mode"] = "first_frame"
        data["jobs"][0]["reference_images"].append(data["jobs"][0]["reference_images"][0])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            runner.resolve_jobs(data, self.root / "output")

        data["jobs"][0]["reference_images"].pop()
        data["jobs"][0].update({"width": 1376, "height": 768})
        with self.assertRaisesRegex(ValueError, "may not exceed"):
            runner.resolve_jobs(data, self.root / "output")
        data["jobs"][0].update({"width": 513, "height": 512})
        with self.assertRaisesRegex(ValueError, "divisible by 32"):
            runner.resolve_jobs(data, self.root / "output")

    def test_notebook_code_compiles_and_applies_dimension_environment_and_limits(self) -> None:
        notebook_path = Path(__file__).resolve().parents[1] / "assets" / "MiniMax_H3_Turbo_Colab.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        code_sources = [
            (index, "".join(cell.get("source", [])))
            for index, cell in enumerate(notebook["cells"])
            if cell.get("cell_type") == "code"
        ]
        for index, source in code_sources:
            compile(source, f"{notebook_path}#cell-{index}", "exec")

        config = None
        for index, source in code_sources:
            tree = ast.parse(source)
            assigned = {
                target.id
                for node in ast.walk(tree)
                if isinstance(node, (ast.Assign, ast.AnnAssign))
                for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
                if isinstance(target, ast.Name)
            }
            assertion_names = {
                name.id
                for node in ast.walk(tree)
                if isinstance(node, ast.Assert)
                for name in ast.walk(node.test)
                if isinstance(name, ast.Name)
            }
            if {"WIDTH", "HEIGHT"} <= assigned and {"WIDTH", "HEIGHT"} <= assertion_names:
                config = (index, source)
                break
        self.assertIsNotNone(config, "Could not find the Notebook cell that assigns and validates output dimensions.")
        cell_index, config_source = config

        def execute_config(width: str, height: str) -> dict[str, object]:
            namespace: dict[str, object] = {"os": os, "INFERENCE_MODE": "first_frame"}
            with patch.dict(os.environ, {
                "H3_WIDTH": width,
                "H3_HEIGHT": height,
                "H3_DURATION_SECONDS": "5",
                "H3_SEED": "123",
            }), contextlib.redirect_stdout(io.StringIO()):
                exec(compile(config_source, f"{notebook_path}#cell-{cell_index}", "exec"), namespace)
            return namespace

        valid = execute_config("512", "512")
        self.assertEqual((valid["WIDTH"], valid["HEIGHT"]), (512, 512))
        for width, height in (("1376", "768"), ("513", "512")):
            with self.subTest(width=width, height=height), self.assertRaises(AssertionError):
                execute_config(width, height)

    def test_log_line_truncates_long_diagnostics_while_filtering_prompt_markers(self) -> None:
        manifest = self.manifest(1)
        state_path = self.root / "progress.json"
        long_Diagnostic = "AssertionError: Free disk GiB below threshold: " + ("x" * 350)
        with patch.dict(os.environ, {"FAKE_LONG_LOG": long_Diagnostic}):
            runner.run_batch(
                manifest, session=None, gpu="A100", high_mem=False, stop_on_complete=False,
                progress_path=state_path, output_dir=self.root / "outputs", exec_timeout=100,
            )
        progress = json.loads(state_path.read_text(encoding="utf-8"))
        truncated = [line for line in progress["log_tail"] if line.startswith("AssertionError:")]
        self.assertEqual(len(truncated), 1)
        self.assertEqual(len(truncated[0]), 320)
        self.assertTrue(truncated[0].endswith("..."))
        self.assertFalse(any("<Picture" in line for line in progress["log_tail"]))

    def test_install_script_defaults_to_dot_codex_skills_when_codex_home_unset(self) -> None:
        project = Path(__file__).resolve().parents[1]
        fake_home = self.root / "home"
        fake_home.mkdir()
        env = {k: v for k, v in os.environ.items() if k != "CODEX_HOME"}
        env["HOME"] = str(fake_home)
        subprocess.run(
            [str(project / "install.sh")],
            env=env, capture_output=True, text=True, check=True, timeout=30,
        )
        self.assertTrue((fake_home / ".codex" / "skills" / "minimax-h3-colab" / "SKILL.md").is_file())
        self.assertFalse((fake_home / "skills").exists())


if __name__ == "__main__":
    unittest.main()
