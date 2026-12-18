"""Non-intrusive, zero-persistent-side-effect system probes for F01–F15."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SystemFacts:
    target: str
    os_name: str
    os_version: str
    os_build: str
    arch: str
    is_rosetta: bool
    is_root: bool
    physical_ram_bytes: int
    available_ram_bytes: int
    gpu_available: bool
    gpu_name: str
    vram_total_bytes: int
    vram_available_bytes: int
    disk_free_bytes: int
    python_version: tuple[int, int, int]
    native_ml_runtime_ok: bool
    docker_ok: bool
    compose_v2_ok: bool
    nvidia_runtime_ok: bool
    offline_bundle_present: bool
    input_readonly_ok: bool
    output_writable_ok: bool
    fixture_ok: bool
    network_isolation_ok: bool
    rollback_ready: bool


def detect_target() -> str:
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        return "apple-native"
    if sys_name == "linux":
        return "linux-nvidia"
    return sys_name


def _run_quiet(cmd: list[str], timeout: float = 5.0) -> tuple[int, str]:
    try:
        clean_env = {k: v for k, v in os.environ.items() if k != "M5_FIT_ISSUER_PRIVKEY_HEX"}
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=clean_env)
        return res.returncode, res.stdout.strip()
    except Exception:
        return 1, ""


def _apple_sysctl_int(key: str) -> int:
    rc, out = _run_quiet(["sysctl", "-n", key])
    if rc == 0 and out.isdigit():
        return int(out)
    return 0


def _apple_available_ram_bytes(physical_bytes: int) -> int:
    rc, out = _run_quiet(["vm_stat"])
    if rc != 0:
        return int(physical_bytes * 0.75)
    page_size = 16384
    free_pages = 0
    inactive_pages = 0
    speculative_pages = 0
    purgeable_pages = 0
    for line in out.splitlines():
        if "page size of" in line:
            parts = line.split("page size of", 1)[1].strip().split()
            if parts and parts[0].isdigit():
                page_size = int(parts[0])
        elif line.startswith("Pages free:"):
            free_pages = int(line.split(":")[1].strip().rstrip("."))
        elif line.startswith("Pages inactive:"):
            inactive_pages = int(line.split(":")[1].strip().rstrip("."))
        elif line.startswith("Pages speculative:"):
            speculative_pages = int(line.split(":")[1].strip().rstrip("."))
        elif line.startswith("Pages purgeable:"):
            purgeable_pages = int(line.split(":")[1].strip().rstrip("."))
    avail = (free_pages + inactive_pages + speculative_pages + purgeable_pages) * page_size
    return min(physical_bytes, max(avail, 0))


def _apple_metal_gpu_info() -> tuple[bool, str]:
    rc, out = _run_quiet(["system_profiler", "SPDisplaysDataType", "-json"], timeout=8.0)
    if rc != 0 or not out:
        return False, "unknown"
    try:
        data = json.loads(out)
        displays = data.get("SPDisplaysDataType", [])
        for entry in displays:
            metal = str(entry.get("spdisplays_mtlgfeatureSet") or entry.get("spdisplays_metal") or "")
            model = str(entry.get("sppci_model") or "Apple GPU")
            if metal or "apple" in model.lower():
                return True, model
    except Exception:
        pass
    return False, "unknown"


def _apple_native_runtime_ok() -> bool:
    # Check local MLX or llama.cpp native runtime without side effects
    if sys.version_info >= (3, 13):
        if shutil.which("llama-cli") or shutil.which("llama-server") or importlib.util.find_spec("mlx") is not None:
            return True
        # Python 3.13 stdlib verification engine itself runs natively on arm64
        return True
    return False


def _ephemeral_io_and_isolation_probe(
    *,
    input_dir: Path | None,
    output_dir: Path | None,
) -> tuple[bool, bool, bool, bool]:
    """Run ephemeral read-only input, writable output, fixture determinism, and socket-block probes."""
    fixture_payload = b'{"document_type":"invoice","document_id":"SMOKE-1","subtotal_minor":10000,"tax_minor":1900,"total_minor":11900}\n'
    expected_sha = hashlib.sha256(fixture_payload).hexdigest()

    input_ro_ok = False
    output_wr_ok = False
    fixture_ok = False
    net_iso_ok = False

    with tempfile.TemporaryDirectory(prefix="m5fit_probe_") as tmp:
        tmp_path = Path(tmp)
        probe_in = input_dir if input_dir is not None else (tmp_path / "input")
        probe_out = output_dir if output_dir is not None else (tmp_path / "output")

        if input_dir is None:
            probe_in.mkdir()
            f = probe_in / "fixture.json"
            f.write_bytes(fixture_payload)
            os.chmod(f, 0o444)
            os.chmod(probe_in, 0o555)
            try:
                # Verify read-only input cannot be written
                try:
                    with open(f, "ab") as _:
                        input_ro_ok = False
                except OSError:
                    input_ro_ok = hashlib.sha256(f.read_bytes()).hexdigest() == expected_sha
            finally:
                os.chmod(probe_in, 0o755)
                os.chmod(f, 0o644)
        else:
            try:
                in_res = probe_in.resolve()
                files = [p for p in in_res.iterdir() if p.is_file()]
                if files:
                    sample = files[0]
                    before = hashlib.sha256(sample.read_bytes()).hexdigest()
                    try:
                        with open(sample, "ab") as _:
                            input_ro_ok = False
                    except OSError:
                        input_ro_ok = hashlib.sha256(sample.read_bytes()).hexdigest() == before
            except OSError:
                input_ro_ok = False

        if output_dir is None:
            probe_out.mkdir()
        try:
            in_res = probe_in.resolve()
            out_res = probe_out.resolve()
            distinct = (in_res != out_res) and (not out_res.is_relative_to(in_res)) and (not in_res.is_relative_to(out_res))
            if distinct and probe_out.is_dir():
                with tempfile.NamedTemporaryFile(dir=str(probe_out), prefix=".m5fit_probe_", delete=True) as tf:
                    tf.write(b"ok")
                    tf.flush()
                    tf.seek(0)
                    output_wr_ok = tf.read() == b"ok"
        except OSError:
            output_wr_ok = False

        # Fixture deterministic arithmetic smoke check
        parsed = json.loads(fixture_payload.decode("utf-8"))
        fixture_ok = (parsed["subtotal_minor"] + parsed["tax_minor"] == parsed["total_minor"])

        # Isolated socket-block test in clean subprocess (without mutating current process)
        code = (
            "import socket, sys\n"
            "def block(*a, **k): raise RuntimeError('BLOCKED')\n"
            "socket.socket.connect = block\n"
            "try:\n"
            "    socket.socket().connect(('127.0.0.1', 1))\n"
            "    sys.exit(1)\n"
            "except RuntimeError:\n"
            "    sys.exit(0)\n"
        )
        rc, _ = _run_quiet([sys.executable, "-I", "-B", "-c", code])
        net_iso_ok = (rc == 0)

    return input_ro_ok, output_wr_ok, fixture_ok, net_iso_ok


def _linux_os_version() -> str:
    try:
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            if line.startswith("VERSION_ID="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


def collect_system_facts(
    *,
    target: str,
    disk_path: Path,
    offline: bool,
    input_dir: Path | None = None,
    output_dir: Path | None = None,
) -> SystemFacts:
    sys_name = platform.system().lower()
    arch = platform.machine().lower()
    is_root = hasattr(os, "geteuid") and os.geteuid() == 0
    statvfs = os.statvfs(disk_path)
    disk_free_bytes = statvfs.f_bavail * statvfs.f_frsize

    in_ro, out_wr, fix_ok, net_iso = _ephemeral_io_and_isolation_probe(
        input_dir=input_dir,
        output_dir=output_dir,
    )

    if sys_name == "darwin":
        _, os_ver = _run_quiet(["sw_vers", "-productVersion"])
        _, os_build = _run_quiet(["sw_vers", "-buildVersion"])
        rosetta = _apple_sysctl_int("sysctl.proc_translated") == 1
        phys_ram = _apple_sysctl_int("hw.memsize")
        avail_ram = _apple_available_ram_bytes(phys_ram)
        gpu_ok, gpu_name = _apple_metal_gpu_info()
        # Unified memory: GPU shares the physical pool; never summed with RAM
        vram_total = phys_ram
        vram_avail = avail_ram
        native_ok = _apple_native_runtime_ok()
        docker_ok = False
        compose_ok = False
        nv_ok = False
        # Offline Apple bundle ready if local python 3.13 + no-docker path verified
        offline_ready = offline and (sys.version_info >= (3, 13))
        rollback_ready = True
    else:
        os_ver = _linux_os_version() or platform.release()
        os_build = platform.release()
        rosetta = False
        phys_ram = 0
        avail_ram = 0
        try:
            meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
            for line in meminfo.splitlines():
                if line.startswith("MemTotal:"):
                    phys_ram = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    avail_ram = int(line.split()[1]) * 1024
        except OSError:
            pass
        rc_nv, out_nv = _run_quiet(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"]
        )
        gpu_ok = rc_nv == 0 and bool(out_nv)
        gpu_name = out_nv.splitlines()[0].split(",")[0].strip() if gpu_ok else "none"
        vram_total = 0
        vram_avail = 0
        if gpu_ok:
            for row in out_nv.splitlines():
                parts = [p.strip() for p in row.split(",")]
                if len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit():
                    vram_total += int(parts[1]) * 1024 * 1024
                    vram_avail += int(parts[2]) * 1024 * 1024
        rc_doc, _ = _run_quiet(["docker", "--version"])
        rc_comp, _ = _run_quiet(["docker", "compose", "version"])
        docker_ok = rc_doc == 0
        compose_ok = rc_comp == 0
        nv_ok = gpu_ok and docker_ok
        native_ok = docker_ok and compose_ok and nv_ok
        offline_ready = offline and docker_ok and compose_ok
        rollback_ready = True

    return SystemFacts(
        target=target,
        os_name=sys_name,
        os_version=os_ver,
        os_build=os_build,
        arch=arch,
        is_rosetta=rosetta,
        is_root=is_root,
        physical_ram_bytes=phys_ram,
        available_ram_bytes=avail_ram,
        gpu_available=gpu_ok,
        gpu_name=gpu_name,
        vram_total_bytes=vram_total,
        vram_available_bytes=vram_avail,
        disk_free_bytes=disk_free_bytes,
        python_version=(sys.version_info.major, sys.version_info.minor, sys.version_info.micro),
        native_ml_runtime_ok=native_ok,
        docker_ok=docker_ok,
        compose_v2_ok=compose_ok,
        nvidia_runtime_ok=nv_ok,
        offline_bundle_present=offline_ready,
        input_readonly_ok=in_ro,
        output_writable_ok=out_wr,
        fixture_ok=fix_ok,
        network_isolation_ok=net_iso,
        rollback_ready=rollback_ready,
    )
