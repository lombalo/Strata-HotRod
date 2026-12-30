"""GPU-free tests for the opt-in HotRod NemoChonk launcher.

Run: python -m unittest tools.test_nemochonk
No network, no CUDA, no model weights required.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from tools import nemochonk as n


class Launcher(unittest.TestCase):
    def test_explicit_family_only(self):
        self.assertTrue(n.family_requested(["--family", "nemochonk"]))
        self.assertTrue(n.family_requested(["--family=nemochonk"]))
        for args in ([], ["--family", "qwen"], ["--family"], ["--model", "nemochonk"]):
            self.assertFalse(n.family_requested(args))

    def test_catalog_all_five(self):
        self.assertEqual(set(n.MODELS), {"IQ3_S", "IQ3_XXS", "IQ2_S", "IQ2_XS", "IQ2_XXS"})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = {q: (4, sha) for q, (_, sha) in n.MODELS.items()}
            with patch.dict(n.MODELS, fake):
                for q in n.MODELS:
                    p = root / (n.PREFIX + q + ".gguf")
                    p.write_bytes(b"GGUF")
                    self.assertEqual(n.model_file(directory=root, quant=q), (p, q))
                    self.assertEqual(n.model_file(path=p), (p, q))
                    p.write_bytes(b"GG")
                    with self.assertRaisesRegex(ValueError, "expected 4 bytes"):
                        n.model_file(path=p)

    def test_no_download_and_no_wrong_quant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "model not found"):
                n.model_file(directory=root)
            p = root / (n.PREFIX + "IQ3_S.gguf")
            with self.assertRaisesRegex(ValueError, "matching --model"):
                n.model_file(path=p, quant="IQ2_S")
            with self.assertRaisesRegex(ValueError, "official ISTA"):
                n.model_file(path=root / "mtp-NemoChonk.gguf")

    def test_native_config(self):
        a = n.parser().parse_args(["--context", "32768", "--kv", "int8", "--pool-workers", "9",
                                  "--resident-budget-gib", "30", "--port", "8080"])
        model = Path("/models") / (n.PREFIX + "IQ3_S.gguf")
        cfg = n.make_config(a, model, "IQ3_S", Path("/build/strata-nemochonk"), Path("/tok"), Path("/state"))
        self.assertEqual(cfg["args"], ["--model", str(model), "--ctx", "32768", "--kv", "q8_0", "--cpu-experts", "9"])
        self.assertEqual(cfg["args_written"], cfg["args"])
        self.assertEqual(cfg["user_args"], ["--ram-gib", "30.0"])
        self.assertEqual(cfg["arch"], "nemochonk")
        self.assertEqual(cfg["drafting"], "off")
        self.assertEqual(cfg["sampling"]["top_k"], 64)
        self.assertNotIn("nemochonk_vision", cfg)
        self.assertNotIn("nemochonk_dmtp5", cfg)
        self.assertNotIn("--native", cfg["args"])
        self.assertNotIn("--pack", cfg["args"])
        self.assertNotIn("--mtp", cfg["args"])

    def test_network_guard_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            exe = d / "strata-nemochonk"
            exe.touch()
            path = d / "cfg.json"
            cfg = {"hotrod_nemochonk_source": n.PIN, "arch": "nemochonk",
                   "exe": str(exe), "host": "0.0.0.0", "port": 8080}
            path.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "API key|api-key"):
                n.start_config(path, Path("/python"))
            with patch("subprocess.call", return_value=0) as call:
                self.assertEqual(n.start_config(path, Path("/python"), "key"), 0)
                argv = call.call_args.args[0]
                self.assertNotIn("key", argv)
                self.assertEqual(call.call_args.kwargs["env"]["STRATA_API_KEY"], "key")
                self.assertEqual(call.call_args.kwargs["cwd"], n.SOURCE / "terminal")
                self.assertIn("serve.server", argv)

    def test_sidecars_fail_closed(self):
        self.assertIsNone(n.sidecar("dmtp5", None))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
            p.touch()
            with self.assertRaisesRegex(ValueError, "not NCX packs"):
                n.sidecar("dmtp5", p)
            with self.assertRaisesRegex(ValueError, "not cached"):
                n.download_tokenizer(Path(tmp), offline=True)

    def test_no_unknown_cuda_target(self):
        with self.assertRaisesRegex(ValueError, "unsupported CUDA architecture"):
            n.build_engine(Path("/unused"), "99", 1)

    def test_detect_arch(self):
        with patch.object(n, "run", return_value=SimpleNamespace(stdout="8.9\n")):
            self.assertEqual(n.detect_arch(0), "89")

    def test_source_pin(self):
        self.assertEqual(len(n.PIN), 40)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            with patch.object(n, "SOURCE", src):
                with self.assertRaisesRegex(ValueError, "source is missing"):
                    n.import_source(offline=True)

    def test_context_and_host_validation(self):
        with self.assertRaises(SystemExit):
            n.main(["--context", "1048577"])
        with patch.dict("os.environ", {"STRATA_API_KEY": ""}):
            with self.assertRaises(SystemExit):
                n.main(["--host", "0.0.0.0"])


if __name__ == "__main__":
    unittest.main()
