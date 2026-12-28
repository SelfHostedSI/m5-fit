"""The KV cache scales with --head-dim, and a zero dimension never produces a fit report."""
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

import m5_fit


def run(*args):
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(io.StringIO()):
        code = m5_fit.main(["--params-b", "9", "--ctx", "65536", "--json", *args])
    return code, json.loads(out.getvalue()) if code == 0 else out.getvalue()


class HeadDimTest(unittest.TestCase):
    def test_doubling_the_head_dimension_doubles_the_kv_cache(self):
        for args, kv_gib, fits_64_gb in (((), 16.0, True), (("--head-dim", "256"), 32.0, False)):
            with self.subTest(args=args):
                code, report = run(*args)
                self.assertEqual(code, 0)
                self.assertEqual(report["kv_cache_gib"], kv_gib)
                self.assertEqual(next(t["fits"] for t in report["tiers"] if " 64 GB" in t["tier"]), fits_64_gb)

    def test_zero_head_dimension_is_refused(self):
        self.assertEqual(run("--head-dim", "0"), (2, ""))


class BandwidthTest(unittest.TestCase):
    def test_m5_ultra_uses_its_own_bandwidth(self):
        """Apple lists 1.2 TB/s for the M5 Ultra and 819 GB/s for the M3 Ultra. Mixed tiers keep the slower chip."""
        bandwidth = {name: gb_s for name, _, gb_s, _, _ in m5_fit.APPLE_TIERS}
        self.assertEqual(bandwidth["M5 Ultra 512 GB"], 1200.0)
        self.assertEqual(bandwidth["2x M5 Ultra 1024 GB (TB5)"], 1200.0)
        self.assertEqual(bandwidth["M3/M5 Ultra 256 GB"], 819.0)


if __name__ == "__main__":
    unittest.main()
