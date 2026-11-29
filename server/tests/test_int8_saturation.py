"""The float Whisper decoder on x86 CPUs without AVX-512 VNNI (``options.float_decoder_without_vnni``), and pulls
that repair a copy made on a CPU with VNNI.

On an AMD EPYC 7763 (AVX2, no VNNI) sherpa-onnx's int8 whisper-large-v3-turbo decoder turned Telugu, Bengali and
Tamil into nonsense, while the same files gave the right text on Intel Xeons with AVX-512 VNNI and on ARM; with the
float32 decoder the EPYC gave the right text. The CPU is mocked here, so these hold on any machine.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from bolo import hardware
from bolo.catalog import Catalog, ModelSpec
from bolo.core import source_here
from bolo.engines.sherpa import whisper_decoder
from bolo.store import ModelStore, Source
from test_hardware import FakeHost

EPYC = hardware.Cpu(architecture="x86_64", features=["sse4.2", "avx", "avx2", "fma", "f16c"])
XEON = hardware.Cpu(architecture="x86_64", features=["avx2", "avx512", "avx512_vnni"])
M4 = hardware.Cpu(architecture="arm64", features=["neon", "dotprod", "fp16"])


def test_which_cpus_may_saturate_int8_products() -> None:
    assert hardware.int8_may_saturate(EPYC)
    assert not hardware.int8_may_saturate(XEON)
    assert not hardware.int8_may_saturate(M4)
    # AVX-VNNI alone (no AVX-512) is not trusted, and an x86 CPU that cannot be read counts as one that may
    assert hardware.int8_may_saturate(hardware.Cpu(architecture="x86_64", features=["avx2", "avx_vnni"]))
    assert hardware.int8_may_saturate(hardware.Cpu(architecture="x86_64"))


def test_an_intel_mac_reports_avx512_vnni() -> None:
    host = FakeHost(
        system="darwin",
        commands={
            "sysctl -n machdep.cpu.features": "FPU SSE4.2 AVX1.0",
            "sysctl -n machdep.cpu.leaf7_features": "AVX2 AVX512F AVX512VNNI",
        },
    )
    cpu, _ = hardware.detect_cpu(host)
    assert "avx512_vnni" in (cpu.features or []) and not hardware.int8_may_saturate(cpu)


@pytest.fixture
def turbo(tmp_path: Path) -> Path:
    for name in ("turbo-encoder.int8.onnx", "turbo-decoder.int8.onnx", "turbo-decoder.onnx", "turbo-tokens.txt"):
        (tmp_path / name).write_bytes(b"x")
    return tmp_path


OPTIONS = {"float_decoder_without_vnni": "*-decoder.onnx"}


def test_the_float_decoder_is_loaded_where_int8_may_saturate(turbo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hardware, "this_cpu", lambda: EPYC)
    assert Path(whisper_decoder(turbo, OPTIONS)).name == "turbo-decoder.onnx"
    # an entry without the option keeps its int8 decoder everywhere
    assert Path(whisper_decoder(turbo, {})).name == "turbo-decoder.int8.onnx"
    for cpu in (XEON, M4):
        monkeypatch.setattr(hardware, "this_cpu", lambda cpu=cpu: cpu)
        assert Path(whisper_decoder(turbo, OPTIONS)).name == "turbo-decoder.int8.onnx"


def test_a_copy_pulled_without_the_float_decoder_says_how_to_get_it(
    turbo: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    (turbo / "turbo-decoder.onnx").unlink()
    monkeypatch.setattr(hardware, "this_cpu", lambda: EPYC)
    with caplog.at_level(logging.WARNING, logger="bolo.engines.sherpa"):
        assert Path(whisper_decoder(turbo, OPTIONS)).name == "turbo-decoder.int8.onnx"
    assert "bolo pull" in caplog.text and "AVX-512 VNNI" in caplog.text


def test_the_float_decoder_is_downloaded_only_where_it_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = Catalog.load().resolve("whisper-large-v3-turbo")
    assert spec is not None and spec.source is not None
    assert spec.options.get("float_decoder_without_vnni") == "*-decoder.onnx"
    monkeypatch.setattr(hardware, "this_cpu", lambda: EPYC)
    assert source_here(spec).include == [*spec.source.include, "*-decoder.onnx"]
    for cpu in (XEON, M4):
        monkeypatch.setattr(hardware, "this_cpu", lambda cpu=cpu: cpu)
        assert source_here(spec).include == spec.source.include
    # an entry without the option is pulled as it is
    other = Catalog.load().resolve("whisper-tiny")
    assert other is not None and source_here(other) is other.source


TURBO_INT8 = ["turbo-encoder.int8.onnx", "turbo-decoder.int8.onnx", "turbo-tokens.txt"]


def _installed_with_vnni(data_dir: Path) -> ModelSpec:
    """whisper-large-v3-turbo as a CPU with AVX-512 VNNI pulls it: the int8 decoder only."""
    spec = Catalog.load().resolve("whisper-large-v3-turbo")
    assert spec is not None and spec.source is not None
    store = ModelStore(data_dir)
    mdir = store.model_dir(spec.id)
    mdir.mkdir(parents=True)
    for name in TURBO_INT8:
        (mdir / name).write_bytes(b"x")
    manifest = {
        "id": spec.id,
        "source": spec.source.to_dict(),
        "files": [{"path": n, "size": 1} for n in TURBO_INT8],
        "size_bytes": 3,
        "complete": True,
    }
    (mdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return spec


def test_bolo_pull_fetches_the_float_decoder_a_vnni_copy_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The copy from a CPU with VNNI on a CPU without: `bolo pull` said "already installed" while loading it warned
    to run `bolo pull`. It now fetches the float decoder (the store keeps the files in place)."""
    from bolo.cli import main

    monkeypatch.setenv("BOLO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("BOLO_AUTO_PULL", "0")
    spec = _installed_with_vnni(tmp_path / "data")
    pulled: list[Source] = []

    def fake_pull(self: ModelStore, model_id: str, source: Source, **_: Any) -> dict[str, Any]:
        pulled.append(source)
        return {"size_bytes": 1, "files": []}

    monkeypatch.setattr(ModelStore, "pull", fake_pull)
    monkeypatch.setattr(hardware, "this_cpu", lambda: XEON)
    assert main(["pull", spec.id]) == 0
    assert "already installed" in capsys.readouterr().out and not pulled
    monkeypatch.setattr(hardware, "this_cpu", lambda: EPYC)
    assert main(["pull", spec.id]) == 0
    out = capsys.readouterr().out
    assert "installed without files this machine needs; fetching *-decoder.onnx" in out
    assert len(pulled) == 1 and "*-decoder.onnx" in pulled[0].include


async def test_the_api_and_a_load_repair_it_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /api/v1/models/pull (Bolo.start_pull) and the pull on first use (with auto_pull) fetch what the copy
    lacks; with auto_pull off a load goes ahead with what is there (and the decoder warning says what to run)."""
    from bolo.config import Settings
    from bolo.core import Bolo

    spec = _installed_with_vnni(tmp_path / "data")
    monkeypatch.setattr(hardware, "this_cpu", lambda: EPYC)
    pulled: list[Source] = []

    def fake_pull(self: ModelStore, model_id: str, source: Source, **_: Any) -> dict[str, Any]:
        pulled.append(source)
        return {"size_bytes": 1, "files": []}

    monkeypatch.setattr(ModelStore, "pull", fake_pull)
    core = Bolo(Settings(data_dir=tmp_path / "data", fake_engine=True, auto_pull=True))
    assert core.manager.lacks(spec) == ["*-decoder.onnx"]
    job = await core.pull_and_wait(spec.id)
    assert job.state == "done" and len(pulled) == 1 and "*-decoder.onnx" in pulled[0].include
    await core.ensure_installed(spec)  # what a load runs first when the copy lacks a file
    assert len(pulled) == 2
    core.settings.auto_pull = False
    await core.ensure_installed(spec)
    assert len(pulled) == 2  # nothing fetched, and no error: the copy loads as it is
    monkeypatch.setattr(hardware, "this_cpu", lambda: XEON)
    assert core.manager.lacks(spec) == [] and (await core.pull_and_wait(spec.id)).state == "done"
    assert len(pulled) == 2


async def test_a_load_fetches_what_an_installed_copy_lacks(core: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Loading a model whose copy lacks a file this machine needs asks for it first (the pull on first use); when
    that fails (offline, gated without a token) the copy loads as it is."""
    from bolo.errors import DownloadError

    asked: list[str] = []

    async def ensure(spec: ModelSpec) -> None:
        asked.append(spec.id)
        if len(asked) > 1:
            raise DownloadError("offline")

    monkeypatch.setattr(core.manager, "_ensure_installed", ensure)
    monkeypatch.setattr(core.manager, "lacks", lambda spec: ["*-decoder.onnx"] if spec.id == "fake-stt" else [])
    assert (await core.manager.load("fake-stt")).spec.id == "fake-stt" and asked == ["fake-stt"]
    await core.manager.unload("fake-stt", reason="test")
    assert (await core.manager.load("fake-stt")).spec.id == "fake-stt" and asked == ["fake-stt", "fake-stt"]
