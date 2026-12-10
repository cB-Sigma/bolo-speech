"""ESPnet CTC/attention recognisers as ONNX graphs, without PyTorch (kind ``espnet_ctc``, ``onnxruntime`` engine).

The graph (``model*.onnx``: ``power [1, frames, n_fft/2 + 1]`` -> ``logprobs [1, frames', tokens]``) holds the
log-mel filterbank (the mel matrix multiply and the log), ESPnet's ``utterance_mvn`` (mean normalisation over the
utterance), the encoder and the CTC head with its log-softmax; the attention decoder is left out, so decoding is
greedy CTC. The short-time Fourier transform is here, in NumPy, as ESPnet's ``Stft`` computes it (centred, reflect
padding, a periodic Hann window of ``win_length`` zero-padded to ``n_fft``), with the settings in ``frontend.json``
(the training configuration's ``frontend_conf``). The graphs were exported with ``tools/export_espnet_onnx.py``.

Tokens are characters (``tokens.txt``, ``token id`` per line): ``<space>`` separates words, and the control tokens
(``<blank>``, ``<unk>``, ``<sos/eos>``) are dropped.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from bolo.engines.base import FloatArray, LoadOptions, STTModel, STTRequest, STTResult
from bolo.engines.speechbrain_onnx import _session, ctc_greedy, read_tokens

#: ESPnet's default front end (``espnet2.asr.frontend.default.DefaultFrontend`` at 16 kHz)
FRONTEND = {"sample_rate": 16000, "n_fft": 512, "win_length": 400, "hop_length": 160}
SPACE = "<space>"
#: the shortest input given to the graph (samples): the convolutional subsampling needs a few frames
MIN_SAMPLES = 1600


def read_frontend(file: Path | None, spec: dict[str, Any]) -> dict[str, int]:
    """The STFT settings: ESPnet's defaults, then ``frontend.json``, then the catalog entry's ``frontend`` option."""
    out = dict(FRONTEND)
    if file is not None and file.is_file():
        data = json.loads(file.read_text(encoding="utf-8"))
        out.update({k: int(data[k]) for k in FRONTEND if k in data})
    extra = spec.get("frontend")
    if isinstance(extra, dict):
        out.update({k: int(extra[k]) for k in FRONTEND if k in extra})
    if out["win_length"] > out["n_fft"]:
        raise ValueError(f"win_length {out['win_length']} is longer than n_fft {out['n_fft']}")
    return out


def hann_window(win_length: int, n_fft: int) -> Any:
    """``torch.hann_window(win_length)`` (periodic), centred in ``n_fft`` points as ``torch.stft`` pads it (float64)."""
    window = np.zeros(n_fft, dtype=np.float64)
    left = (n_fft - win_length) // 2
    window[left : left + win_length] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win_length) / win_length)
    return window


def power_spectrum(x: FloatArray, n_fft: int = 512, win_length: int = 400, hop_length: int = 160) -> FloatArray:
    """``|STFT|^2`` as ESPnet's ``Stft``: centred (reflect padding of ``n_fft // 2``), onesided; ``[frames, bins]``."""
    signal = np.asarray(x, dtype=np.float64)
    pad = n_fft // 2
    if len(signal) <= pad:  # reflect padding needs more samples than it pads
        signal = np.pad(signal, (0, pad + 1 - len(signal)))
    signal = np.pad(signal, (pad, pad), mode="reflect")
    frames = 1 + (len(signal) - n_fft) // hop_length
    index = np.arange(n_fft)[None, :] + hop_length * np.arange(frames)[:, None]
    spec = np.fft.rfft(signal[index] * hann_window(win_length, n_fft), axis=1)
    out: FloatArray = (spec.real**2 + spec.imag**2).astype(np.float32)
    return out


def is_control(token: str) -> bool:
    """``<blank>``, ``<unk>``, ``<sos/eos>`` and the like (but not the word separator)."""
    return token != SPACE and len(token) > 2 and token.startswith("<") and token.endswith(">")


def detokenize_chars(ids: list[int], tokens: list[str]) -> str:
    """Characters joined, ``<space>`` as the word separator, control tokens dropped, spaces collapsed."""
    out = []
    for i in ids:
        token = tokens[i] if 0 <= i < len(tokens) else ""
        if token == SPACE:
            out.append(" ")
        elif token and not is_control(token):
            out.append(token)
    return " ".join("".join(out).split())


class EspnetCtc(STTModel):
    """An ESPnet encoder with its CTC head for one language, greedy decoding, 16 kHz."""

    sample_rate = 16000
    max_chunk_s = 30.0

    def __init__(self, path: Path, spec: dict[str, Any], opts: LoadOptions) -> None:
        from bolo.engines.lid_onnx import _find

        self._session = _session(path, spec, opts, "model*.onnx")
        self.tokens = read_tokens(_find(path, str(spec.get("tokens") or "tokens.txt")))
        frontend = path / str(spec.get("frontend_file") or "frontend.json")
        self.frontend = read_frontend(frontend if frontend.is_file() else None, spec)
        if self.frontend["sample_rate"] != self.sample_rate:
            raise ValueError(f"the graph expects {self.frontend['sample_rate']} Hz audio; bolo gives it 16000 Hz")
        self.blank = int(spec.get("blank", 0))
        #: the one language the model knows (it cannot be told another)
        self.language = str(spec.get("language") or "") or None
        self._lock = threading.Lock()

    def logprobs(self, samples: FloatArray) -> FloatArray:
        x = np.ascontiguousarray(samples, dtype=np.float32)
        if len(x) < MIN_SAMPLES:
            x = np.pad(x, (0, MIN_SAMPLES - len(x)))
        f = self.frontend
        power = power_spectrum(x, f["n_fft"], f["win_length"], f["hop_length"])[None]
        with self._lock:
            out: FloatArray = np.asarray(self._session.run(None, {"power": power})[0], dtype=np.float32)[0]
        return out

    def transcribe(self, requests: list[STTRequest]) -> list[STTResult]:
        out = []
        for r in requests:
            ids = ctc_greedy(self.logprobs(r.samples), self.blank) if len(r.samples) else []
            out.append(STTResult(detokenize_chars(ids, self.tokens), self.language or r.language))
        return out
