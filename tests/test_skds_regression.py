"""Offline contract regression for the public entry point."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

PROBE = "import m5_fit as m, json,io,contextlib\ndef run(args):\n    with contextlib.redirect_stdout(io.StringIO()) as o,contextlib.redirect_stderr(io.StringIO()):\n        try: rc=m.main(['--params-b','9','--ctx','65536','--json']+args)\n        except SystemExit as exc:rc=exc.code\n    if rc:return [rc]\n    d=json.loads(o.getvalue())\n    return [d['kv_cache_gib'],next(k['fits'] for k in d['tiers'] if ' 64 GB' in k['tier']),d.get('head_dim')]\nprint(json.dumps([run([]),run(['--head-dim','256']),run(['--head-dim','0'])]))\n"
EXPECTED = [[16.0, True, 128], [32.0, False, 256], [2]]


class EntryPointRegression(unittest.TestCase):
    def test_contract(self):
        outcome = subprocess.run(
            [sys.executable, "-B", "-c", PROBE],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=45,
        )
        self.assertEqual(outcome.returncode, 0, outcome.stderr)
        self.assertEqual(json.loads(outcome.stdout), EXPECTED)


if __name__ == "__main__":
    unittest.main()
