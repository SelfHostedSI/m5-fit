import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

import m5_fit


class TestM5Fit(unittest.TestCase):
    def test_mistral5_fits_512gb_not_256gb(self):
        res = m5_fit.calculate_fit(
            params_b=422.2, active_b=24.0, quant="mxfp4", context_tokens=32768, extra_gib=15.8
        )
        by_tier = {t["tier"]: t for t in res.tiers}
        self.assertFalse(by_tier["M3/M5 Ultra 256 GB"]["fits"])
        self.assertTrue(by_tier["M5 Ultra 512 GB"]["fits"])
        self.assertGreater(by_tier["M5 Ultra 512 GB"]["headroom_gib"], 150.0)
        self.assertGreater(by_tier["M5 Ultra 512 GB"]["est_decode_ceiling_tok_s"], 20.0)

    def test_slots_scale_kv_cache_linearly(self):
        r1 = m5_fit.calculate_fit(params_b=35, active_b=3, quant="oq6", context_tokens=32768, slots=1)
        r4 = m5_fit.calculate_fit(params_b=35, active_b=3, quant="oq6", context_tokens=32768, slots=4)
        self.assertAlmostEqual(r4.kv_cache_gib, r1.kv_cache_gib * 4, places=1)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            m5_fit.calculate_fit(params_b=0)
        with self.assertRaises(ValueError):
            m5_fit.calculate_fit(params_b=10, active_b=20)
        with self.assertRaises(ValueError):
            m5_fit.calculate_fit(params_b=10, quant="unknown")
        with self.assertRaises(ValueError):
            m5_fit.calculate_fit(params_b=10, context_tokens=0)

    def test_invalid_dimensions(self):
        for key in ("layers", "kv_heads", "head_dim", "context_tokens", "slots"):
            for value in (0, -1, True, 1.5, None, "8", float("nan"), float("inf")):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    m5_fit.calculate_fit(params_b=35, **{key: value})

    def test_invalid_memory_values(self):
        for key in ("params_b", "active_b", "extra_gib", "os_reserve_gib_per_node"):
            for value in (-1, True, float("inf"), float("nan"), "1", 10 ** 400):
                opts = {"params_b": 35, key: value}
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    m5_fit.calculate_fit(**opts)

    def test_reject_unrepresentable_estimates(self):
        for opts in ({"params_b": 1e308}, {"params_b": 35, "layers": 10 ** 400},
                     {"params_b": 35, "os_reserve_gib_per_node": 1e308}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                m5_fit.calculate_fit(**opts)

    def test_dimensions_cli_fail_without_json(self):
        for flag in ("--layers", "--kv-heads", "--ctx", "--slots"):
            for value in ("0", "-1"):
                out, err = io.StringIO(), io.StringIO()
                with self.subTest(flag=flag, value=value), redirect_stdout(out), redirect_stderr(err):
                    code = m5_fit.main(["--params-b", "35", flag, value, "--json"])
                    self.assertEqual(code, 2)
                    self.assertEqual(out.getvalue(), "")
                    self.assertIn("error:", err.getvalue())

    def test_documented_example_and_smallest_dimensions(self):
        r = m5_fit.calculate_fit(params_b=35, active_b=3, quant="oq6", context_tokens=65536, slots=4)
        self.assertEqual((r.total_gib, r.kv_cache_gib), (93.98, 64.0))
        self.assertFalse(r.tiers[0]["fits"])
        small = m5_fit.calculate_fit(params_b=1, context_tokens=1, slots=1, layers=1, kv_heads=1,
                                     head_dim=1, extra_gib=0, os_reserve_gib_per_node=0)
        self.assertTrue(small.tiers[0]["fits"])

    def test_cli_json_output(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = m5_fit.main(["--params-b", "70", "--quant", "q4_k_m", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["quant"], "q4_k_m")
        self.assertEqual(len(data["tiers"]), 5)


if __name__ == "__main__":
    unittest.main()
