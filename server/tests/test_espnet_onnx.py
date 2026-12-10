"""ESPnet CTC recognisers in ONNX Runtime (bolo.engines.espnet_onnx), with a stand-in session: the NumPy front end,
the character detokenisation, the recogniser and the catalog entries."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from bolo.catalog import Catalog
from bolo.engines import espnet_onnx as es
from bolo.engines.base import LoadOptions, STTRequest

TOKENS = ["<blank>", "<unk>", "<space>", "न", "म", "स", "्", "त", "े", "<sos/eos>"]


def test_window_is_torch_periodic_hann_centred() -> None:
    w = es.hann_window(400, 512)
    assert w.shape == (512,) and not w[:56].any() and not w[456:].any()
    assert np.allclose(w[56:456], np.hanning(401)[:-1])  # torch.hann_window(400), periodic


def test_power_spectrum_frames_and_values() -> None:
    sr = 16000
    t = np.arange(sr) / sr
    x = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    p = es.power_spectrum(x)
    assert p.shape == (1 + len(x) // 160, 257) and p.dtype == np.float32
    assert int(np.argmax(p[50])) == 32  # 1000 Hz at 31.25 Hz per bin
    # one frame by hand: reflect padding of 256 samples, the window, |rfft|^2
    padded = np.pad(x.astype(np.float64), 256, mode="reflect")
    frame = padded[10 * 160 : 10 * 160 + 512] * es.hann_window(400, 512)
    assert np.allclose(p[10], np.abs(np.fft.rfft(frame)) ** 2, rtol=1e-4, atol=1e-6)
    assert es.power_spectrum(np.zeros(100, np.float32)).shape[1] == 257  # shorter than the reflect padding


def test_detokenize_chars() -> None:
    assert es.detokenize_chars([3, 4, 5, 6, 8, 2, 3, 4, 7, 8], TOKENS) == "नमस्े नमते"
    assert es.detokenize_chars([2, 1, 3, 9, 2, 2, 4, 0, 2], TOKENS) == "न म"  # control tokens dropped, spaces collapsed
    assert es.is_control("<sos/eos>") and not es.is_control("<space>") and not es.is_control("<")


def test_frontend_settings(tmp_path: Any) -> None:
    assert es.read_frontend(None, {}) == es.FRONTEND
    f = tmp_path / "frontend.json"
    f.write_text(json.dumps({"n_fft": 400, "win_length": 400, "hop_length": 100, "window": "hann"}))
    assert es.read_frontend(f, {"frontend": {"hop_length": 160}}) == {
        "sample_rate": 16000, "n_fft": 400, "win_length": 400, "hop_length": 160,
    }  # fmt: skip
    f.write_text(json.dumps({"n_fft": 256}))
    with pytest.raises(ValueError):
        es.read_frontend(f, {})


class Graph:
    """Returns a fixed best path; checks what the recogniser feeds it."""

    def __init__(self) -> None:
        self.shapes: list[tuple[int, ...]] = []

    def run(self, _: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        power = feeds["power"]
        self.shapes.append(power.shape)
        assert power.dtype == np.float32 and power.shape[2] == 257
        out = np.full((1, 6, len(TOKENS)), -9.0, np.float32)
        for t, i in enumerate([3, 0, 4, 2, 5, 9]):
            out[0, t, i] = 0.0
        return [out]


def test_recogniser(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "tokens.txt").write_text("".join(f"{t} {i}\n" for i, t in enumerate(TOKENS)), encoding="utf-8")
    (tmp_path / "frontend.json").write_text(json.dumps({"n_fft": 512, "win_length": 400, "hop_length": 160}))
    graph = Graph()
    monkeypatch.setattr(es, "_session", lambda *a: graph)
    model = es.EspnetCtc(tmp_path, {"language": "mai"}, LoadOptions(device="cpu", threads=1))
    r = model.transcribe([STTRequest(np.zeros(16000, np.float32)), STTRequest(np.zeros(0, np.float32))])
    assert r[0].text == "नम स" and r[0].language == "mai" and r[1].text == ""
    assert graph.shapes == [(1, 101, 257)]
    model.transcribe([STTRequest(np.zeros(10, np.float32))])  # padded to the shortest input the graph takes
    assert graph.shapes[-1] == (1, 1 + es.MIN_SAMPLES // 160, 257)


def test_engine_loads_kind(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    from bolo.engines.onnx_turn import OnnxRuntimeEngine

    (tmp_path / "tokens.txt").write_text("".join(f"{t} {i}\n" for i, t in enumerate(TOKENS)), encoding="utf-8")
    monkeypatch.setattr(es, "_session", lambda *a: Graph())
    engine = OnnxRuntimeEngine()
    assert "espnet_ctc" in engine.kinds
    model = engine.load("espnet_ctc", "stt", tmp_path, {"language": "bho"}, LoadOptions(device="cpu", threads=1))
    assert isinstance(model, es.EspnetCtc) and model.frontend == es.FRONTEND


def test_catalog_entries() -> None:
    catalog = Catalog.load(None)
    for lang in ("mai", "mag", "bho"):
        spec = catalog.resolve(f"respin-ebf-{lang}-onnx")
        assert spec is not None and spec.task == "stt" and spec.kind == "espnet_ctc" and spec.languages == [lang]
        assert spec.engine == "onnxruntime" and spec.license == "CC-BY-4.0" and spec.validated == "cpu"
        assert spec.options["language"] == lang and spec.commercial_use
        # offered by name; the IndicConformer models stay the defaults (better outside RESPIN's domain)
        assert spec.not_recommended(lang) and "RESPIN" in str(spec.not_recommended(lang))
        assert set(spec.source.include) == {"model.int8.onnx", "tokens.txt", "frontend.json", "espnet_onnx.json"}
        assert spec.source.repo == f"codebucketsolutions/respin-ebf-{lang}-onnx" and len(spec.source.revision) == 40
        m = spec.measured
        assert 0 < m["wer"] < 1 and 0 < m["cer"] < m["wer"] and m["utterances"] == 120 and m["threads"] == 2
