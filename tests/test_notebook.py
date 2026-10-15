"""Execute the notebook's configuration, graph, and export logic without a GPU.

Only external boundaries are stubbed: Torch device facts, model downloads,
ComfyUI HTTP responses, and ffprobe/git. No models or sessions are allocated.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


NOTEBOOK = Path(__file__).resolve().parents[1] / "assets" / "MiniMax_H3_Turbo_Colab.ipynb"


class NotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.counter = 0

    def cell_code(self, index: int, stop_before=None):
        tree = ast.parse("".join(self.cells[index]["source"]))
        if stop_before:
            tree.body = tree.body[:next(i for i, node in enumerate(tree.body) if stop_before(node))]
        return compile(tree, f"{NOTEBOOK.name}:cell-{index}", "exec")

    def configure(self, preset="high", mode="reference", variant="auto", cuda="13.0", capability=(8, 0), **overrides):
        environment = {
            "H3_QUALITY_PRESET": preset, "H3_INFERENCE_MODE": mode,
            "H3_DIFFUSION_VARIANT": variant, "H3_SEED": "123456789",
            **overrides,
        }
        torch = SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: True, get_device_name=lambda index: "offline test GPU",
                get_device_properties=lambda index: SimpleNamespace(total_memory=80 * 2**30),
                get_device_capability=lambda index: capability,
            ), version=SimpleNamespace(cuda=cuda),
        )
        namespace = {}
        self.counter += 1
        comfy = self.root / f"comfy-{self.counter}"
        downloads = []

        def download(repo_id, filename, local_dir):
            target = Path(local_dir) / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"offline model placeholder")
            downloads.append((repo_id, filename))
            return str(target)

        # Stop before installation paths: this still executes all real preset,
        # hardware compatibility, automatic variant, and disk-budget logic.
        setup_prefix = self.cell_code(3, lambda node: isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "COMFY" for target in node.targets))
        with patch.dict(os.environ, environment, clear=True), \
             patch.dict("sys.modules", {"torch": torch, "huggingface_hub": SimpleNamespace(hf_hub_download=download)}), \
             patch("shutil.disk_usage", return_value=SimpleNamespace(free=100 * 2**30)), \
             patch("shutil.which", return_value="/offline/executable"), \
             contextlib.redirect_stdout(io.StringIO()):
            exec(setup_prefix, namespace)
            namespace["COMFY"] = comfy
            namespace["VHS"] = comfy / "custom_nodes" / "ComfyUI-VideoHelperSuite"
            exec(self.cell_code(5), namespace)
            exec(self.cell_code(7), namespace)
        namespace["downloads"] = downloads
        return namespace

    def graph(self, namespace):
        namespace.update(PROMPT="A clear shot of <Picture 1>.", REFERENCE_IMAGE_NAMES=["reference.png"],
                         input_path=self.root / "first-frame.png")
        # Run the graph construction verbatim, stopping before the HTTP-backed
        # schema validation/submission that requires a live ComfyUI server.
        prefix = self.cell_code(14, lambda node: isinstance(node, ast.For) and
                                isinstance(node.target, ast.Name) and node.target.id == "node")
        exec(prefix, namespace)
        return namespace["graph"]

    def test_all_notebook_code_cells_compile(self) -> None:
        for index, cell in enumerate(self.cells):
            if cell["cell_type"] == "code":
                with self.subTest(cell=index):
                    self.cell_code(index)

    def test_quality_presets_bypass_turbo_download_and_model_link(self) -> None:
        for mode in ("reference", "first_frame"):
            for preset, steps, crf in (("balanced", 20, 18), ("high", 50, 16)):
                with self.subTest(mode=mode, preset=preset):
                    ns = self.configure(preset=preset, mode=mode)
                    graph = self.graph(ns)
                    self.assertFalse(ns["USE_TURBO_LORA"])
                    self.assertIsNone(ns["LORA"])
                    self.assertEqual(len(ns["downloads"]), 4)
                    self.assertFalse(any("lora" in name for repo, name in ns["downloads"]))
                    self.assertNotIn("LoraLoaderModelOnly", {node["class_type"] for node in graph.values()})
                    self.assertEqual(graph["8"]["class_type"], "BasicGuider")
                    self.assertEqual(graph["8"]["inputs"]["model"], ["1", 0])
                    self.assertEqual(graph["11"]["inputs"]["model"], ["1", 0])
                    self.assertEqual(graph["11"]["inputs"]["steps"], steps)
                    self.assertEqual(graph["10"]["inputs"]["sampler_name"], "res_multistep")
                    self.assertEqual(graph["11"]["inputs"]["scheduler"], "simple")
                    self.assertEqual(graph["15"]["inputs"]["crf"], crf)
                    self.assertEqual(graph["9"]["inputs"]["noise_seed"], 123456789)
                    if preset == "high":
                        self.assertEqual(ns["VIDEO_VAE"], "minimax_h3_video_vae_fp16.safetensors")
                    if mode == "reference":
                        self.assertEqual(graph["7"]["inputs"]["ref_image_size"], "max" if preset == "high" else "match")
                        self.assertEqual(graph["7"]["inputs"]["ref_images.ref_image_0"], ["100", 0])

    def test_fast_preserves_reference_and_first_frame_turbo_paths(self) -> None:
        for mode, steps, family in (("reference", 4, "ref2va"), ("first_frame", 8, "fl2va")):
            with self.subTest(mode=mode):
                ns = self.configure(preset="fast", mode=mode)
                graph = self.graph(ns)
                self.assertIn(f"_{family}_", ns["DIFFUSION"])
                self.assertTrue(ns["USE_TURBO_LORA"])
                self.assertEqual(len(ns["downloads"]), 5)
                self.assertEqual(graph["2"]["class_type"], "LoraLoaderModelOnly")
                self.assertEqual(graph["8"]["inputs"]["model"], ["2", 0])
                self.assertEqual(graph["11"]["inputs"]["model"], ["2", 0])
                self.assertEqual(graph["11"]["inputs"]["steps"], steps)
                self.assertEqual(graph["10"]["inputs"]["sampler_name"], "euler")
                self.assertEqual(graph["11"]["inputs"]["scheduler"], "beta")
                self.assertEqual(graph["15"]["inputs"]["crf"], 20)

    def test_auto_variant_tracks_cuda_and_gpu_and_explicit_bf16_is_honored(self) -> None:
        for cuda, capability, expected in (
            ("13.0", (8, 0), "int8_convrot"), ("13.0", (8, 9), "int8_convrot"),
            ("12.8", (8, 9), "fp8_scaled"), ("12.8", (8, 0), "bf16"),
            ("13.0", (7, 5), "bf16"),
        ):
            with self.subTest(cuda=cuda, capability=capability):
                ns = self.configure(cuda=cuda, capability=capability)
                self.assertEqual(ns["DIFFUSION_VARIANT"], expected)
                self.assertIn(f"_{expected}.safetensors", ns["DIFFUSION"])
        ns = self.configure(variant="bf16", cuda="13.0", capability=(8, 9))
        self.assertEqual(ns["DIFFUSION_VARIANT"], "bf16")
        self.assertEqual(ns["MINIMUM_FREE_DISK"], 80 * 2**30)

    def test_unsupported_forced_quantization_fails_before_download(self) -> None:
        for variant, cuda, capability in (
            ("int8_convrot", "12.8", (8, 0)), ("int8_convrot", "13.0", (7, 5)),
            ("fp8_scaled", "13.0", (8, 0)),
        ):
            with self.subTest(variant=variant, cuda=cuda, capability=capability):
                with self.assertRaisesRegex(ValueError, variant):
                    self.configure(variant=variant, cuda=cuda, capability=capability)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_config_overrides_flow_into_actual_graph(self) -> None:
        ns = self.configure(H3_WIDTH="768", H3_HEIGHT="1344", H3_STEPS="43", H3_VIDEO_CRF="14",
                            H3_REFERENCE_IMAGE_SIZE="match", H3_SEED="42", H3_DURATION_SECONDS="8")
        graph = self.graph(ns)
        self.assertEqual((graph["7"]["inputs"]["width"], graph["7"]["inputs"]["height"]), (768, 1344))
        self.assertEqual(graph["7"]["inputs"]["ref_image_size"], "match")
        self.assertEqual(graph["11"]["inputs"]["steps"], 43)
        self.assertEqual(graph["15"]["inputs"]["crf"], 14)
        self.assertEqual(graph["9"]["inputs"]["noise_seed"], 42)
        self.assertEqual(graph["7"]["inputs"]["length"] % 17, 5)

    def test_export_writes_actual_high_settings_and_respects_extended_timeout(self) -> None:
        ns = self.configure()
        self.graph(ns)
        output = ns["COMFY"] / "output" / "render.mp4"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"offline video placeholder")
        metadata = self.root / "export" / "settings.json"
        export = self.root / "export" / "video.mp4"
        history = {"test-prompt": {"outputs": {"15": {"gifs": [{"filename": "render.mp4"}]}}}}
        probe = {"streams": [{"codec_type": "video"}, {"codec_type": "audio"}]}

        def process(args, **kwargs):
            return SimpleNamespace(returncode=0, stdout=json.dumps(probe) if args[0] == "ffprobe" else "offline-commit\n")

        ns.update(json=json, shutil=shutil, CLI_MODE=True, prompt_id="test-prompt", BASE_URL="http://offline",
                  LOG_PATH=self.root / "comfy.log", subprocess=SimpleNamespace(run=process),
                  requests=SimpleNamespace(get=lambda *args, **kwargs: SimpleNamespace(json=lambda: history)),
                  time=SimpleNamespace(monotonic=Mock(side_effect=[100, 101])))
        with patch.dict(os.environ, {"H3_METADATA_PATH": str(metadata), "H3_OUTPUT_PATH": str(export),
                                     "H3_JOB_TIMEOUT_SECONDS": "10800"}, clear=True), contextlib.redirect_stdout(io.StringIO()):
            exec(self.cell_code(16), ns)
        actual = json.loads(metadata.read_text(encoding="utf-8"))
        self.assertEqual(ns["deadline"], 10900)
        self.assertEqual(export.read_bytes(), output.read_bytes())
        self.assertEqual(actual["quality_preset"], "high")
        self.assertEqual(actual["diffusion_variant_requested"], "auto")
        self.assertEqual(actual["diffusion_variant"], "int8_convrot")
        self.assertEqual(actual["video_vae"], "minimax_h3_video_vae_fp16.safetensors")
        self.assertEqual(actual["steps"], 50)
        self.assertEqual(actual["seed"], 123456789)
        self.assertEqual(actual["sampler"], "res_multistep")
        self.assertEqual(actual["video_crf"], 16)
        self.assertFalse(actual["use_turbo"])
        self.assertIsNone(actual["lora"])
        self.assertEqual(actual["comfyui_commit"], "offline-commit")


if __name__ == "__main__":
    unittest.main()
