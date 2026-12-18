import io
import json
import unittest
from contextlib import redirect_stdout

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
