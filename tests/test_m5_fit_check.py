import io
import json
import os
import secrets
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import m5_fit
from m5fit.ed25519 import L, public_key, sign, verify
from m5fit.gate import (
    EXIT_GREEN,
    EXIT_INVALID_SIGNATURE,
    EXIT_RED,
    EXIT_YELLOW,
    build_receipt,
    evaluate_checks,
    verify_receipt_for_purchase,
)
from m5fit.probes import SystemFacts, _run_quiet
from m5fit.wire import PIILeakError, assert_zero_pii_payload, signing_message

TEST_PRIV = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
TEST_PUB = public_key(TEST_PRIV)
TEST_PUB_HEX = TEST_PUB.hex()
TEST_PRIV_HEX = TEST_PRIV.hex()

TEN_GIB = 10 * 1024**3


def _sample_profile(target: str = "apple-native") -> dict:
    prof = {
        "profile_version": 1,
        "release_id": "verification-1.0.0",
        "target": target,
        "supported_os_builds": ["26C62", "27.3"],
        "supported_arch": ["arm64"] if target == "apple-native" else ["x86_64"],
        "runtime_digest": "a" * 64,
        "model_digest": "b" * 64,
        "peak_ram_bytes": 48 * 1024**3,
        "peak_gpu_bytes": 48 * 1024**3,
        "installed_bytes": 20 * 1024**3,
        "scratch_bytes": 4 * 1024**3,
        "fixture_digest": "c" * 64,
    }
    prof["signature_ed25519"] = sign(TEST_PRIV, signing_message(prof)).hex()
    return prof


def _sample_facts(
    *,
    target: str = "apple-native",
    os_name: str = "darwin",
    os_build: str = "26C62",
    os_version: str = "27.3",
    arch: str = "arm64",
    is_rosetta: bool = False,
    is_root: bool = False,
    avail_ram: int = 64 * 1024**3,
    vram_avail: int = 64 * 1024**3,
    disk_free: int = 60 * 1024**3,
    offline_present: bool = True,
) -> SystemFacts:
    return SystemFacts(
        target=target,
        os_name=os_name,
        os_version=os_version,
        os_build=os_build,
        arch=arch,
        is_rosetta=is_rosetta,
        is_root=is_root,
        physical_ram_bytes=128 * 1024**3,
        available_ram_bytes=avail_ram,
        gpu_available=True,
        gpu_name="Apple M5 Ultra",
        vram_total_bytes=128 * 1024**3,
        vram_available_bytes=vram_avail,
        disk_free_bytes=disk_free,
        python_version=(3, 13, 1),
        native_ml_runtime_ok=True,
        docker_ok=(target == "linux-nvidia"),
        compose_v2_ok=(target == "linux-nvidia"),
        nvidia_runtime_ok=(target == "linux-nvidia"),
        offline_bundle_present=offline_present,
        input_readonly_ok=True,
        output_writable_ok=True,
        fixture_ok=True,
        network_isolation_ok=True,
        rollback_ready=True,
    )


class TestM5FitCheck(unittest.TestCase):
    def test_ed25519_rfc8032_and_malleability_rejected(self):
        # RFC 8032 Section 7.1 TEST 1
        rfc_pk1 = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
        rfc_sig1 = bytes.fromhex(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        )
        self.assertEqual(TEST_PUB, rfc_pk1)
        sig = sign(TEST_PRIV, b"")
        self.assertEqual(sig, rfc_sig1)
        self.assertTrue(verify(rfc_pk1, b"", rfc_sig1))
        self.assertFalse(verify(rfc_pk1, b"tampered", rfc_sig1))

        # RFC 8032 Section 7.1 TEST 2
        rfc_sk2 = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
        rfc_pk2 = bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
        rfc_sig2 = bytes.fromhex(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
            "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
        )
        self.assertEqual(public_key(rfc_sk2), rfc_pk2)
        self.assertEqual(sign(rfc_sk2, b"\x72"), rfc_sig2)
        self.assertTrue(verify(rfc_pk2, b"\x72", rfc_sig2))

        # Non-canonical S == L and S + L must be rejected
        non_canon_l = sig[:32] + L.to_bytes(32, "little")
        self.assertFalse(verify(TEST_PUB, b"", non_canon_l))
        s_orig = int.from_bytes(sig[32:], "little")
        if s_orig + L < (1 << 256):
            non_canon_s_plus_l = sig[:32] + (s_orig + L).to_bytes(32, "little")
            self.assertFalse(verify(TEST_PUB, b"", non_canon_s_plus_l))

        # Small-order public key (identity point) must be rejected
        identity_pk = b"\x01" + b"\x00" * 31
        self.assertFalse(verify(identity_pk, b"", rfc_sig1))

    def test_apple_unified_memory_counted_once(self):
        # 64 GiB available satisfies max(48, 48) = 48 GiB * 1.25 = 60 GiB
        # Naive double-counting (48+48=96) would falsely fail.
        prof = _sample_profile("apple-native")
        facts = _sample_facts(avail_ram=64 * 1024**3, vram_avail=64 * 1024**3)
        status, code, checks, metrics = evaluate_checks(prof, facts, offline=False)
        self.assertEqual(status, "GREEN")
        self.assertEqual(code, EXIT_GREEN)
        self.assertEqual(checks["F05"], "PASS")
        self.assertEqual(checks["F06"], "PASS")
        self.assertTrue(metrics["unified_memory_single_counted"])

    def test_disk_formula_exact_boundary(self):
        prof = _sample_profile("apple-native")
        # 2 * 20 GiB + 4 GiB + 10 GiB = 54 GiB
        req = 2 * prof["installed_bytes"] + prof["scratch_bytes"] + TEN_GIB
        _, code_ok, checks_ok, _ = evaluate_checks(prof, _sample_facts(disk_free=req), offline=False)
        self.assertEqual(code_ok, EXIT_GREEN)
        self.assertEqual(checks_ok["F07"], "PASS")

        _, code_bad, checks_bad, _ = evaluate_checks(prof, _sample_facts(disk_free=req - 1), offline=False)
        self.assertEqual(code_bad, EXIT_RED)
        self.assertEqual(checks_bad["F07"], "RED")

    def test_yellow_on_minor_os_build_or_offline_warning(self):
        prof = _sample_profile("apple-native")
        facts = _sample_facts(os_build="26D99", os_version="27.4")
        status, code, checks, _ = evaluate_checks(prof, facts, offline=False)
        self.assertEqual(status, "YELLOW")
        self.assertEqual(code, EXIT_YELLOW)
        self.assertEqual(checks["F02"], "YELLOW")

    def test_rosetta_and_root_rejected_red(self):
        prof = _sample_profile("apple-native")
        _, code_ros, checks_ros, _ = evaluate_checks(prof, _sample_facts(is_rosetta=True), offline=False)
        self.assertEqual(code_ros, EXIT_RED)
        self.assertEqual(checks_ros["F03"], "RED")

        _, code_root, checks_root, _ = evaluate_checks(prof, _sample_facts(is_root=True), offline=False)
        self.assertEqual(code_root, EXIT_RED)
        self.assertEqual(checks_root["F08"], "RED")

    def test_tampered_profile_and_placeholder_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p_path = Path(tmp) / "profile.json"
            prof = _sample_profile("apple-native")
            prof["peak_ram_bytes"] = 999
            p_path.write_text(json.dumps(prof), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = m5_fit.main(["--check", "--profile", str(p_path), "--pubkey-hex", TEST_PUB_HEX, "--json"])
            self.assertEqual(rc, EXIT_INVALID_SIGNATURE)

            # Signed placeholder zeros must return RED (20)
            bad_prof = _sample_profile("apple-native")
            bad_prof["installed_bytes"] = 0
            bad_prof["signature_ed25519"] = sign(TEST_PRIV, signing_message(bad_prof)).hex()
            p_path.write_text(json.dumps(bad_prof), encoding="utf-8")
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = m5_fit.main(["--check", "--profile", str(p_path), "--pubkey-hex", TEST_PUB_HEX, "--json"])
            self.assertEqual(rc2, EXIT_RED)

    def test_receipt_zero_pii_and_tamper_exit_30(self):
        checks = {f"F{i:02d}": "PASS" for i in range(1, 16)}
        nonce = secrets.token_hex(32)
        rcpt = build_receipt(
            target="apple-native",
            release_id="verification-1.0.0",
            profile_digest_hex="a" * 64,
            tool_digest_hex="b" * 64,
            status="GREEN",
            checks=checks,
            challenge_nonce=nonce,
            issued_utc=1800000000,
            issuer_privkey_hex=TEST_PRIV_HEX,
        )
        assert_zero_pii_payload(rcpt)
        allowed, code, _ = verify_receipt_for_purchase(
            rcpt, pubkey_hex=TEST_PUB_HEX, now_utc=1800000010, expected_challenge=nonce
        )
        self.assertTrue(allowed)
        self.assertEqual(code, EXIT_GREEN)

        # Tamper profile_digest -> exit 30
        rcpt_tampered = dict(rcpt)
        rcpt_tampered["profile_digest"] = "0" * 64
        allowed_t, code_t, _ = verify_receipt_for_purchase(
            rcpt_tampered, pubkey_hex=TEST_PUB_HEX, now_utc=1800000010, expected_challenge=nonce
        )
        self.assertFalse(allowed_t)
        self.assertEqual(code_t, EXIT_INVALID_SIGNATURE)

        # PII guard catches hostname/user/IP
        with self.assertRaises(PIILeakError):
            assert_zero_pii_payload({"hostname": "dev-mac"})
        with self.assertRaises(PIILeakError):
            assert_zero_pii_payload({"note": "192.168.1.5:8080"})
        with self.assertRaises(PIILeakError):
            assert_zero_pii_payload({"path": "/" + "Users" + "/alice/docs"})

        # Future-issued receipts beyond clock-skew tolerance must fail
        allowed_fut, code_fut, reason_fut = verify_receipt_for_purchase(
            rcpt, pubkey_hex=TEST_PUB_HEX, now_utc=1800000000 - 600, expected_challenge=nonce
        )
        self.assertFalse(allowed_fut)
        self.assertEqual(code_fut, EXIT_RED)
        self.assertEqual(reason_fut, "RECEIPT_EXPIRED")

        # Invalid/PII challenge_nonce must be rejected
        with self.assertRaises(ValueError):
            build_receipt(
                target="apple-native",
                release_id="verification-1.0.0",
                profile_digest_hex="a" * 64,
                tool_digest_hex="b" * 64,
                status="GREEN",
                checks=checks,
                challenge_nonce="invalid nonce with spaces!",
            )

    def test_probe_subprocess_scrubs_issuer_privkey_env(self):
        with patch.dict(os.environ, {"M5_FIT_ISSUER_PRIVKEY_HEX": "deadbeef" * 8}):
            rc, out = _run_quiet([sys.executable, "-c", "import os; print(os.environ.get('M5_FIT_ISSUER_PRIVKEY_HEX', 'SCRUBBED'))"])
        self.assertEqual(rc, 0)
        self.assertEqual(out, "SCRUBBED")

    def test_cli_check_end_to_end_cross_platform(self):
        with tempfile.TemporaryDirectory() as tmp:
            rcpt_file = Path(tmp) / "rcpt_mock.json"
            buf = io.StringIO()
            facts = _sample_facts(
                avail_ram=80 * 1024**3,
                vram_avail=80 * 1024**3,
                disk_free=160 * 1024**3,
            )
            with patch("m5fit.gate.collect_system_facts", return_value=facts):
                with redirect_stdout(buf):
                    rc = m5_fit.main(["--check", "--target", "apple-native", "--json", "--receipt-out", str(rcpt_file)])
            self.assertEqual(rc, EXIT_GREEN)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["status"], "GREEN")
            self.assertEqual(len(data["checks"]), 15)
            self.assertTrue(all(v == "PASS" for v in data["checks"].values()))
            self.assertTrue(rcpt_file.exists())

    @unittest.skipUnless(sys.platform == "darwin", "Live Apple Silicon host probe requires macOS")
    def test_live_check_cli_apple_native_green_zero_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            rcpt_file = Path(tmp) / "rcpt.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = m5_fit.main(["--check", "--target", "apple-native", "--json", "--receipt-out", str(rcpt_file)])
            self.assertEqual(rc, EXIT_GREEN)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["status"], "GREEN")
            self.assertEqual(len(data["checks"]), 15)
            self.assertTrue(all(v == "PASS" for v in data["checks"].values()))
            self.assertTrue(rcpt_file.exists())


if __name__ == "__main__":
    unittest.main()
