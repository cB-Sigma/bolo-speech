"""Inworld Voice Isolator (bolo.engines.voice_isolator) with stand-in graphs: the STFT round trip and the 8 s windows
of the offline checkpoint, and the realtime checkpoint's stream (state carried from step to step, the 6 s windows
with their second lane, the output held back and returned aligned), and the catalog entries."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bolo.catalog import Catalog
from bolo.engines import voice_isolator as vi
from bolo.engines.base import LoadOptions

RNG = np.random.default_rng(3)


def _speechlike(seconds: float) -> np.ndarray:
    n = int(seconds * vi.RATE)
    t = np.arange(n) / vi.RATE
    return (0.2 * np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32) + (
        0.01 * RNG.standard_normal(n)
    ).astype(np.float32)


class Change:
    """The offline graph's stand-in: ``change`` = ``gain`` x the spectrum it is given."""

    def __init__(self, gain: float) -> None:
        self.gain = gain
        self.frames: list[int] = []

    def run(self, _: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        spec = feeds["spec"]
        assert spec.shape[:2] == (1, 1025) and spec.shape[3] == 2
        self.frames.append(spec.shape[2])
        return [self.gain * spec]


def _offline(gain: float) -> vi.VoiceIsolatorOffline:
    model = vi.VoiceIsolatorOffline.__new__(vi.VoiceIsolatorOffline)
    model._session, model.sample_rate, model._lock = Change(gain), vi.RATE, threading.Lock()
    model.chunk, model.overlap = int(vi.CHUNK_S * vi.RATE), int(vi.OVERLAP_S * vi.RATE)
    return model


@pytest.mark.parametrize("seconds", [0.01, 3.0, 19.3])
def test_offline_round_trip_and_windows(seconds: float) -> None:
    x = _speechlike(seconds)
    keep = _offline(0.0)
    assert np.allclose(keep.denoise(x), x, atol=1e-5)  # no change: the voice is the input
    gone = _offline(-1.0)
    y = gone.denoise(x)
    assert len(y) == len(x) and np.abs(y).max() < 1e-4  # the change takes the whole spectrum away
    if seconds > vi.CHUNK_S:  # 8 s windows (801 frames each), overlapping by 2 s
        assert set(gone._session.frames) == {801} and len(gone._session.frames) == 3  # type: ignore[attr-defined]
    assert not keep.live and len(keep.denoise(np.zeros(0, np.float32))) == 0


def _step_graph(path: Path, mask: float) -> Path:
    """A step graph with the realtime export's inputs and outputs: ``raw`` holds a constant mask (real part
    atanh(mask / 2), so the correction multiplies the spectrum by ``mask``) and the states come back unchanged."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    f = TensorProto.FLOAT
    inputs = [
        helper.make_tensor_value_info("spec", f, [1, 1025, "F", 2]),
        helper.make_tensor_value_info("lookahead_index", TensorProto.INT64, [1]),
        helper.make_tensor_value_info("past_len", TensorProto.INT64, [1]),
    ]
    outputs = [helper.make_tensor_value_info("raw", f, [1, 1025, "F", 4])]
    nodes = [
        helper.make_node("Mul", ["spec", "zero"], ["zeros"]),
        helper.make_node("Add", ["zeros", "maskconst"], ["masked"]),
        helper.make_node("Concat", ["masked", "zeros"], ["raw"], axis=3),
    ]
    states = [(f"past_key.{i}", f"present_key.{i}") for i in range(vi.ATTENTION_BLOCKS)]
    states += [(f"past_value.{i}", f"present_value.{i}") for i in range(vi.ATTENTION_BLOCKS)]
    states += [(f"conv_state.{j}", f"conv_state_out.{j}") for j in range(vi.MAMBA_BLOCKS)]
    states += [(f"ssm_state.{j}", f"ssm_state_out.{j}") for j in range(vi.MAMBA_BLOCKS)]
    for name, out in states:
        inputs.append(helper.make_tensor_value_info(name, f, None))
        outputs.append(helper.make_tensor_value_info(out, f, None))
        nodes.append(helper.make_node("Identity", [name], [out]))
    inits = [
        helper.make_tensor("zero", f, [], [0.0]),
        helper.make_tensor("maskconst", f, [2], [float(np.arctanh(mask / 2)), 0.0]),
    ]
    graph = helper.make_graph(nodes, "step", inputs, outputs, inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    file = path / "model.onnx"
    onnx.save(model, str(file))
    return file


@pytest.fixture
def small_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stand-in graph passes the states through whatever their shape: keep them small."""
    for name, value in (("BANDS", 2), ("HEADS", 1), ("HEAD_DIM", 2), ("INNER", 3)):
        monkeypatch.setattr(vi, name, value)


@pytest.mark.parametrize("mask", [1.0, 0.0])
def test_realtime_stream_returns_aligned_audio(tmp_path: Path, small_state: None, mask: float) -> None:
    pytest.importorskip("onnxruntime")
    _step_graph(tmp_path, mask)
    model = vi.VoiceIsolatorRealtime(tmp_path, {"model": "model.onnx", "block_frames": 8}, LoadOptions(threads=1))
    x = _speechlike(13.0)  # past two 6 s attention windows: the second lane takes over twice
    whole = model.denoise(x)
    assert len(whole) == len(x)
    # mask 1: the correction is the spectrum itself, so the output is twice the input; 0: the input unchanged
    assert np.allclose(whole, (1 + mask) * x, atol=1e-4)
    stream = model.create_stream()
    sizes = RNG.integers(1, 5000, size=400)
    pieces, given, out = [], 0, []
    for size in sizes:
        if given >= len(x):
            break
        piece = x[given : given + int(size)]
        pieces.append(piece)
        given += len(piece)
        got = stream.process(piece)
        out.append(got)
        assert sum(len(o) for o in out) <= given  # never ahead of the input
    if given < len(x):
        out.append(stream.process(x[given:]))
    held = len(x) - sum(len(o) for o in out)
    assert 0 < held <= vi.N_FFT + vi.HOP * model.lookahead + 8 * vi.HOP  # 63 ms plus at most one step
    out.append(stream.finish())
    live = np.concatenate(out)
    assert len(live) == len(x) and np.allclose(live, whole, atol=1e-4)
    with pytest.raises(RuntimeError):
        stream.process(x[:10])


def test_realtime_options_are_checked(tmp_path: Path, small_state: None) -> None:
    pytest.importorskip("onnxruntime")
    _step_graph(tmp_path, 0.0)
    with pytest.raises(ValueError, match="lookahead_frames"):
        vi.VoiceIsolatorRealtime(tmp_path, {"lookahead_frames": 3}, LoadOptions(threads=1))


def test_catalog_entries() -> None:
    catalog = Catalog.load()
    for model_id, kind in (
        ("inworld-voice-isolator", "voice_isolator_onnx"),
        ("inworld-voice-isolator-fp16", "voice_isolator_onnx"),
        ("inworld-voice-isolator-realtime", "voice_isolator_realtime_onnx"),
    ):
        spec = catalog.resolve(model_id)
        assert spec is not None and spec.task == "denoise" and spec.engine == "onnxruntime" and spec.kind == kind
        assert spec.license == "Apache-2.0" and spec.sample_rate == 48000 and spec.source is not None
        assert all(u.get("sha256") for u in spec.source.urls)
    realtime = catalog.resolve("inworld-voice-isolator-realtime")
    assert realtime is not None and "NEEDS A GPU" in realtime.description
