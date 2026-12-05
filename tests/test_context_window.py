"""Tests for dynamic context window allocation and server context limit enforcement.

Zero hardcoded paths:
  Model discovery uses:
    1. TINYGIANT_MODEL env var (direct path to .gguf)
    2. TINYGIANT_MODELS_DIR env var (directory containing .gguf)
    3. Sibling models directory relative to workspace root (e.g. repo.parent / "models")
"""

import json
import os
import threading
import time
import unittest
from http.client import HTTPConnection
from http.server import HTTPServer
from pathlib import Path


def discover_model_and_cache():
    """Discover GGUF model and its NWS expert cache without hardcoded paths."""
    explicit_model = os.environ.get("TINYGIANT_MODEL")
    if explicit_model and Path(explicit_model).is_file():
        m = Path(explicit_model)
        c = m.parent / "cache"
        return m, (c if c.is_dir() else None)

    search_dirs = []
    models_dir = os.environ.get("TINYGIANT_MODELS_DIR")
    if models_dir and Path(models_dir).is_dir():
        search_dirs.append(Path(models_dir))

    # Repo-relative discovery: sibling models/ folder
    repo_root = Path(__file__).resolve().parent.parent
    sibling_models = repo_root.parent / "models"
    if sibling_models.is_dir():
        search_dirs.append(sibling_models)

    for d in search_dirs:
        for f in sorted(d.glob("*.gguf")):
            c = d / "cache"
            return f, (c if c.is_dir() else None)

    return None, None


MODEL_PATH, CACHE_DIR = discover_model_and_cache()


class TestServerContextEnforcement(unittest.TestCase):
    """Test HTTP API server bounds checking on context length."""

    def setUp(self):
        import tinygiant.server as srv_mod

        # Minimal stub engine with configurable max_context
        class MockEngine:
            max_context = 512

            def reset_kv(self):
                pass

            def generate_stream(self, tokens, n_tokens=128, **kw):
                yield 42

        self.srv_mod = srv_mod
        self.orig_engine = srv_mod._engine
        self.orig_tokenizer = srv_mod._tokenizer
        self.orig_stop = srv_mod.STOP_TOKENS

        srv_mod._engine = MockEngine()
        # Mock tokenizer that returns 10 tokens for any prompt
        srv_mod._tokenizer = type("TokenizerStub", (), {
            "tokenize": staticmethod(lambda text, add_bos=True: [1] * 10),
            "detokenize": staticmethod(lambda ids: b"test response"),
            "token_eos": staticmethod(lambda: 2),
        })()
        srv_mod.STOP_TOKENS = {2}

        self.server = HTTPServer(("127.0.0.1", 0), srv_mod.Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.srv_mod._engine = self.orig_engine
        self.srv_mod._tokenizer = self.orig_tokenizer
        self.srv_mod.STOP_TOKENS = self.orig_stop

    def _post(self, path, payload):
        body = json.dumps(payload).encode("utf-8")
        conn = HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request(
            "POST", path,
            body=body,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
            },
        )
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        conn.close()
        return resp.status, data

    def test_chat_within_limit_succeeds(self):
        # 10 prompt tokens + 100 max_tokens = 110 <= 512
        status, data = self._post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 100,
        })
        self.assertEqual(status, 200)
        self.assertIn("choices", data)

    def test_chat_exceeding_limit_returns_400(self):
        # 10 prompt tokens + 505 max_tokens = 515 > 512
        status, data = self._post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 505,
        })
        self.assertEqual(status, 400)
        self.assertIn("error", data)
        self.assertEqual(data["error"].get("code"), "context_length_exceeded")
        self.assertIn("512", data["error"].get("message", ""))

    def test_paperclip_exceeding_limit_returns_400(self):
        # 10 prompt tokens + 600 max_tokens = 610 > 512
        status, data = self._post("/v1/paperclip", {
            "prompt": "write a long story",
            "max_tokens": 600,
        })
        self.assertEqual(status, 400)
        self.assertEqual(data.get("status"), "error")
        self.assertIn("context window is 512", data.get("result", ""))


class TestModelContextDynamicAllocation(unittest.TestCase):
    """Test model-driven context window detection and allocation."""

    @unittest.skipIf(MODEL_PATH is None, "No GGUF model found in environment or search paths")
    def test_detect_native_context_length_from_gguf(self):
        from gguf import GGUFReader
        reader = GGUFReader(str(MODEL_PATH))
        native_ctx = None
        for key in reader.fields:
            if "context_length" in key:
                val = reader.fields[key]
                raw = val.parts[val.data[0]]
                native_ctx = int(raw[0]) if hasattr(raw, "__len__") else int(raw)
                break

        self.assertIsNotNone(native_ctx, "GGUF model should define context_length")
        self.assertGreater(native_ctx, 0)
        # Should NOT be arbitrarily hardcoded
        print(f"\n[Test] Dynamically detected model native context length: {native_ctx}")

    @unittest.skipIf(MODEL_PATH is None or CACHE_DIR is None,
                     "Model or NWS cache directory not found")
    def test_engine_allocates_requested_context_window(self):
        from tinygiant.engine import NWSEngine
        from tinygiant._constants import N_LAYERS, N_KV_HEADS, HEAD_DIM

        test_context = 2048
        engine = NWSEngine(str(MODEL_PATH), str(CACHE_DIR), max_context=test_context)

        # 1. Context window field
        self.assertEqual(engine.max_context, test_context)
        self.assertEqual(engine.kv_max, test_context)

        # 2. RoPE table sized to test_context
        self.assertEqual(engine.rope_cos.shape[0], test_context)
        self.assertEqual(engine.rope_sin.shape[0], test_context)

        # 3. KV cache buffers sized to test_context
        for i in range(N_LAYERS):
            if engine.kv_k[i] is not None:
                self.assertEqual(engine.kv_k[i].shape, (N_KV_HEADS, test_context, HEAD_DIM))
                self.assertEqual(engine.kv_v[i].shape, (N_KV_HEADS, test_context, HEAD_DIM))

    @unittest.skipIf(MODEL_PATH is None or CACHE_DIR is None,
                     "Model or NWS cache directory not found")
    def test_engine_rejects_exceeding_native_model_context(self):
        from tinygiant.engine import NWSEngine
        # Discover model's native context length first
        from gguf import GGUFReader
        reader = GGUFReader(str(MODEL_PATH))
        native_ctx = None
        for key in reader.fields:
            if "context_length" in key:
                val = reader.fields[key]
                raw = val.parts[val.data[0]]
                native_ctx = int(raw[0]) if hasattr(raw, "__len__") else int(raw)
                break

        if native_ctx is not None:
            with self.assertRaises(ValueError) as ctx:
                NWSEngine(str(MODEL_PATH), str(CACHE_DIR), max_context=native_ctx + 1)
            self.assertIn("exceeds model supported context length", str(ctx.exception))


class TestEngineAndCliContextEnforcement(unittest.TestCase):
    """Fast unit tests for C library, NWSEngine, and CLI context limits."""

    def _make_stub_engine(self, max_context=16):
        from tinygiant.engine import NWSEngine

        eng = NWSEngine.__new__(NWSEngine)
        eng.max_context = max_context
        eng.kv_max = max_context
        eng.kv_len = 0
        eng.is_q4 = False
        eng.tg_lib = None
        eng.use_metal_attn = False
        eng.metal_ctx = None
        eng.attn_q4 = False
        eng.calls = []

        def fake_forward(token_id, pos):
            if pos < 0 or pos >= eng.max_context:
                raise ValueError(f"Position {pos} out of bounds")
            eng.calls.append((token_id, pos))
            eng.kv_len = pos + 1
            logits = [0.0] * 8
            logits[1] = 1.0
            import numpy as np
            return np.array(logits, dtype=np.float32)

        eng.forward_one_token = fake_forward
        eng.reset_kv = lambda: setattr(eng, "kv_len", 0)
        return eng

    def test_c_attention_fails_closed_past_window(self):
        import numpy as np
        from tinygiant._lib import load_tinygiant_lib

        lib = load_tinygiant_lib()
        if lib is None:
            self.skipTest("libtinygiant shared library not built")

        embed_dim, n_heads, n_kv_heads, head_dim, kv_max = 256, 32, 1, 8, 4
        q_dim = n_heads * head_dim
        kv_dim = n_kv_heads * head_dim

        wq = np.full((q_dim, embed_dim), 0.01, dtype=np.float32)
        wk = np.full((kv_dim, embed_dim), 0.01, dtype=np.float32)
        wv = np.full((kv_dim, embed_dim), 0.01, dtype=np.float32)
        wo = np.full((embed_dim, q_dim), 0.01, dtype=np.float32)
        q_norm = np.ones(head_dim, dtype=np.float32)
        k_norm = np.ones(head_dim, dtype=np.float32)
        kv_k = np.zeros((n_kv_heads, kv_max, head_dim), dtype=np.float32)
        kv_v = np.zeros((n_kv_heads, kv_max, head_dim), dtype=np.float32)
        rope_cos = np.ones((kv_max, head_dim // 2), dtype=np.float32)
        rope_sin = np.zeros((kv_max, head_dim // 2), dtype=np.float32)
        inp = np.full(embed_dim, 0.05, dtype=np.float32)
        out = np.full(embed_dim, -55.0, dtype=np.float32)

        # In-window succeeds
        rc = lib.tg_attention_decode(
            wq.ctypes.data, wk.ctypes.data, wv.ctypes.data, wo.ctypes.data,
            q_norm.ctypes.data, k_norm.ctypes.data,
            kv_k.ctypes.data, kv_v.ctypes.data, kv_max - 1, kv_max,
            rope_cos.ctypes.data, rope_sin.ctypes.data,
            inp.ctypes.data, out.ctypes.data,
            embed_dim, n_heads, n_kv_heads, head_dim, kv_max - 1,
        )
        self.assertEqual(rc, 0)

        # Past kv_max fails closed without mutating output
        out[:] = -55.0
        rc = lib.tg_attention_decode(
            wq.ctypes.data, wk.ctypes.data, wv.ctypes.data, wo.ctypes.data,
            q_norm.ctypes.data, k_norm.ctypes.data,
            kv_k.ctypes.data, kv_v.ctypes.data, kv_max, kv_max,
            rope_cos.ctypes.data, rope_sin.ctypes.data,
            inp.ctypes.data, out.ctypes.data,
            embed_dim, n_heads, n_kv_heads, head_dim, kv_max,
        )
        self.assertNotEqual(rc, 0)
        self.assertTrue(np.all(out == -55.0))

        # Q4 twin: past kv_max also fails closed without mutating output
        wq_q4 = np.zeros(q_dim * (embed_dim // 256) * 144, dtype=np.uint8)
        wk_q4 = np.zeros(kv_dim * (embed_dim // 256) * 144, dtype=np.uint8)
        wv_f16 = np.zeros((kv_dim, embed_dim), dtype=np.float16)
        wo_q4 = np.zeros(embed_dim * (q_dim // 256) * 144, dtype=np.uint8)

        out[:] = -66.0
        rc = lib.tg_attention_decode_q4(
            wq_q4.ctypes.data, wk_q4.ctypes.data, wv_f16.ctypes.data, wo_q4.ctypes.data,
            q_norm.ctypes.data, k_norm.ctypes.data,
            kv_k.ctypes.data, kv_v.ctypes.data, kv_max, kv_max,
            rope_cos.ctypes.data, rope_sin.ctypes.data,
            inp.ctypes.data, out.ctypes.data,
            embed_dim, n_heads, n_kv_heads, head_dim, kv_max,
        )
        self.assertNotEqual(rc, 0)
        self.assertTrue(np.all(out == -66.0))

    def test_generate_and_stream_enforce_window_eagerly(self):
        eng = self._make_stub_engine(max_context=10)

        # Prompt + n_tokens > max_context fails before any forward_one_token call
        with self.assertRaises(ValueError):
            eng.generate([1, 2, 3, 4], n_tokens=7)
        self.assertEqual(eng.calls, [])

        # generate_stream fails eagerly at call time (before iteration)
        with self.assertRaises(ValueError):
            eng.generate_stream([1, 2, 3, 4], n_tokens=7)
        self.assertEqual(eng.calls, [])

        # Empty prompt or negative n_tokens rejected
        with self.assertRaises(ValueError):
            eng.generate([], n_tokens=1)
        with self.assertRaises(ValueError):
            eng.generate_stream([1], n_tokens=-1)

        # Exact window budget succeeds
        toks = list(eng.generate_stream([1, 2, 3, 4], n_tokens=6, temperature=0.0))
        self.assertEqual(len(toks), 6)
        self.assertEqual([pos for _, pos in eng.calls], list(range(9)))

    def test_calibrate_and_forward_one_token_bounds(self):
        from tinygiant.engine import NWSEngine
        import numpy as np

        eng = self._make_stub_engine(max_context=8)
        with self.assertRaises(ValueError):
            eng.calibrate([1, 2, 3, 4], n_tokens=5)
        self.assertEqual(eng.calls, [])

        # Real forward_one_token bounds check
        real_eng = NWSEngine.__new__(NWSEngine)
        real_eng.max_context = 4
        real_eng.kv_max = 4
        real_eng.token_embd = np.zeros((10, 4), dtype=np.float32)
        with self.assertRaises(ValueError):
            real_eng.forward_one_token(0, -1)
        with self.assertRaises(ValueError):
            real_eng.forward_one_token(0, 4)

    def test_cli_enforces_context_limit_before_engine_init(self):
        import io
        import tempfile
        from unittest import mock
        import tinygiant.cli as cli_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir)
            (cache_dir / "index.json").write_text(
                json.dumps({"layers": {str(i): {} for i in range(48)}})
            )

            argv = [
                "tinygiant",
                "--model", "dummy.gguf",
                "--cache", str(cache_dir),
                "--tokens", "10",
                "--calibrate", "0",
                "--max-context", "16",
            ]
            # 10 prompt tokens + 10 generated > 16 max_context
            with mock.patch("sys.argv", argv), \
                 mock.patch.object(cli_mod, "_tokenize", return_value=([1] * 10, None)), \
                 mock.patch("tinygiant.engine.NWSEngine") as mock_engine, \
                 mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                with self.assertRaises(SystemExit) as cm:
                    cli_mod.cmd_generate()
                self.assertEqual(cm.exception.code, 1)
                self.assertIn("context window is 16", err.getvalue())
                mock_engine.assert_not_called()

            # Calibration exceeding max_context also rejected before engine init
            argv_cal = [
                "tinygiant",
                "--model", "dummy.gguf",
                "--cache", str(cache_dir),
                "--tokens", "2",
                "--calibrate", "10",
                "--max-context", "16",
            ]
            with mock.patch("sys.argv", argv_cal), \
                 mock.patch.object(cli_mod, "_tokenize", return_value=([1] * 10, None)), \
                 mock.patch("tinygiant.engine.NWSEngine") as mock_engine, \
                 mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                with self.assertRaises(SystemExit) as cm:
                    cli_mod.cmd_generate()
                self.assertEqual(cm.exception.code, 1)
                self.assertIn("Calibration requires 20 tokens", err.getvalue())
                mock_engine.assert_not_called()

    def test_kv_cache_formula_and_ram_guard(self):
        from tinygiant.engine import check_kv_ram_budget, estimate_kv_cache_bytes

        # Default Qwen3-30B-A3B shape: 48 layers, 4 KV heads, head_dim 128, fp32
        self.assertEqual(estimate_kv_cache_bytes(4096), 768 * 1024 * 1024)
        self.assertEqual(estimate_kv_cache_bytes(8192), int(1.5 * (1024 ** 3)))
        self.assertEqual(estimate_kv_cache_bytes(262144), 48 * (1024 ** 3))

        # Parameterized model shapes scale linearly
        self.assertEqual(
            estimate_kv_cache_bytes(1024, n_layers=32, n_kv_heads=8, head_dim=64),
            2 * 32 * 8 * 64 * 4 * 1024,
        )

        # 4096 tokens (0.75 GiB) on 16 GiB RAM -> clean, no warning
        kv_gib, warn = check_kv_ram_budget(4096, ram_gib=16.0)
        self.assertAlmostEqual(kv_gib, 0.75)
        self.assertIsNone(warn)

        # 32768 tokens (6.0 GiB) on 16 GiB RAM -> >25% warning, <=50% allowed
        kv_gib, warn = check_kv_ram_budget(32768, ram_gib=16.0)
        self.assertAlmostEqual(kv_gib, 6.0)
        self.assertIsNotNone(warn)
        self.assertIn("6.00 GiB", warn)

        # 262144 tokens (48 GiB) on 16 GiB RAM -> fails closed unless overridden
        with self.assertRaises(ValueError) as ctx:
            check_kv_ram_budget(262144, ram_gib=16.0)
        self.assertIn("48.00 GiB", str(ctx.exception))
        self.assertIn("--allow-large-context", str(ctx.exception))

        kv_gib, warn = check_kv_ram_budget(
            262144, ram_gib=16.0, allow_large_context=True
        )
        self.assertAlmostEqual(kv_gib, 48.0)
        self.assertIsNotNone(warn)

    def test_cli_and_server_reject_oversize_kv_and_render_help(self):
        import contextlib
        import io
        from unittest import mock
        import tinygiant.cli as cli_mod
        import tinygiant.server as srv_mod

        # Verify argparse help formatting works (escaped %% in help strings)
        for fn in (cli_mod.cmd_generate, srv_mod.cmd_serve):
            buf = io.StringIO()
            with mock.patch("sys.argv", ["prog", "--help"]), \
                 contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as cm:
                    fn()
                self.assertEqual(cm.exception.code, 0)
            self.assertIn("--allow-large-context", buf.getvalue())
            self.assertIn("768 MiB", buf.getvalue())

        # Verify server cmd_serve rejects oversized --max-context before loading tokenizer/model
        with mock.patch("sys.argv", [
                "tinygiant-server",
                "--model", "dummy.gguf",
                "--cache", "dummy_cache",
                "--max-context", "262144",
             ]), \
             mock.patch("tinygiant.engine.probe_ram_gib", return_value=16.0), \
             mock.patch.object(srv_mod, "_init_tokenizer") as mock_tok, \
             mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            with self.assertRaises(SystemExit) as cm:
                srv_mod.cmd_serve()
            self.assertEqual(cm.exception.code, 1)
            self.assertIn("--allow-large-context", err.getvalue())
            mock_tok.assert_not_called()

        # Verify CLI cmd_generate rejects oversized --max-context before loading tokenizer/model
        with mock.patch("sys.argv", [
                "tinygiant",
                "--model", "dummy.gguf",
                "--cache", "dummy_cache",
                "--max-context", "262144",
             ]), \
             mock.patch("tinygiant.engine.probe_ram_gib", return_value=16.0), \
             mock.patch.object(cli_mod, "_tokenize") as mock_tok, \
             mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            with self.assertRaises(SystemExit) as cm:
                cli_mod.cmd_generate()
            self.assertEqual(cm.exception.code, 1)
            self.assertIn("--allow-large-context", err.getvalue())
            mock_tok.assert_not_called()


if __name__ == "__main__":
    unittest.main()
