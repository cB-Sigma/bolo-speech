"""Inworld Voice Isolator v1 (inworld/voice-isolator, Apache-2.0) on ONNX Runtime: 48 kHz voice isolation.

Two checkpoints, each one ONNX graph from moonbox-dev's exports, with the signal processing around it done here in
NumPy. Adapted from the ``pipeline.py`` files of moonbox-dev/voice-isolator-ONNX and
moonbox-dev/voice-isolator-realtime-ONNX (Apache-2.0; numpy ports of inworld-voice-isolation's ``enhance`` and
``streaming.Stream``):

* **offline** (kind ``voice_isolator_onnx``): ``spec`` [1, 1025, T, 2] (the STFT: n_fft 2048, hop 480, periodic Hann,
  centred) -> ``change`` [1, 1025, T, 2]; the voice is the input plus the iSTFT of the change. Every frame sees its
  whole 8 s window; longer audio runs in 8 s windows overlapping by 2 s with linear crossfades. It enhances whole
  recordings only (``live`` is False): one window takes about 5 GB of memory.
* **realtime** (kind ``voice_isolator_realtime_onnx``): one causal step of the network over F new frames with its
  state as inputs and outputs (time-attention caches of 800 frames, Mamba convolution and scan states); 20 ms of
  look-ahead (option ``lookahead_frames``: 0, 2 or 4), 6 s attention windows with a second lane started 2 s before
  each boundary and crossfaded. Output runs 63 ms behind the input; :class:`VoiceIsolatorStream` holds it back and
  returns it aligned. Each step has a large fixed cost, so ``block_frames`` (option, default 8: 80 ms) sets the
  speed; moonbox-dev measured it real-time only on a GPU with 80 ms steps.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from bolo.engines.base import DenoiseModel, DenoiseStream, FloatArray, LoadOptions

RATE = 48000
N_FFT = 2048
HOP = 480
HALF = N_FFT // 2
WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)  # torch.hann_window
CHUNK_S, OVERLAP_S = 8.0, 2.0
# the realtime network
BANDS, HEADS, HEAD_DIM, INNER, D_STATE, D_CONV = 46, 8, 64, 1024, 16, 3
ATTENTION_BLOCKS, MAMBA_BLOCKS = 4, 3
LOOKAHEADS = (0, 2, 4)  # frames; the graph's lookahead_index is the position in this tuple
CORRECTION_BOUND = 0.5
WINDOW_FRAMES, CROSSFADE_FRAMES = 600, 200
CAPACITY = WINDOW_FRAMES + CROSSFADE_FRAMES  # the attention cache one lane needs


def _session(path: Path, spec: dict[str, Any], opts: LoadOptions) -> Any:
    from bolo.engines.lid_onnx import _find, _options
    from bolo.ort_providers import create_session, providers_for

    file = _find(path, str(spec.get("model") or "*.onnx"))
    return create_session(str(file), _options(max(1, opts.threads)), providers_for(opts.device))


def stft(x: FloatArray) -> Any:
    """torch.stft(x, 2048, 480, hann, center=True): [1025, T] complex64."""
    x = np.pad(np.asarray(x, dtype=np.float32), HALF, mode="reflect" if len(x) > HALF else "constant")
    t = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(t)[:, None]
    return np.fft.rfft(x[idx] * WINDOW, axis=-1).T.astype(np.complex64)


def istft(spec: Any, length: int) -> FloatArray:
    """torch.istft(spec, 2048, 480, hann, center=True, length=length): overlap-add over the squared window."""
    frames = np.fft.irfft(spec.T, n=N_FFT, axis=-1).astype(np.float32) * WINDOW
    t = frames.shape[0]
    n = N_FFT + HOP * (t - 1)
    y = np.zeros(n, np.float32)
    env = np.zeros(n, np.float32)
    w2 = WINDOW * WINDOW
    for i in range(t):
        y[i * HOP : i * HOP + N_FFT] += frames[i]
        env[i * HOP : i * HOP + N_FFT] += w2
    y = (y[HALF : HALF + length] / np.maximum(env[HALF : HALF + length], 1e-11)).astype(np.float32)
    return np.pad(y, (0, length - len(y))) if len(y) < length else y


class VoiceIsolatorOffline(DenoiseModel):
    """The offline checkpoint (voice-isolator-v1): whole recordings, in 8 s windows."""

    live = False

    def __init__(self, path: Path, spec: dict[str, Any], opts: LoadOptions) -> None:
        self._session = _session(path, spec, opts)
        self.sample_rate = RATE
        self.chunk = int(float(spec.get("window_s", CHUNK_S)) * RATE)
        self.overlap = min(int(float(spec.get("overlap_s", OVERLAP_S)) * RATE), self.chunk // 2)
        self._lock = threading.Lock()

    def _window(self, audio: FloatArray) -> FloatArray:
        spec = stft(audio)
        ri = np.stack([spec.real, spec.imag], -1)[None].astype(np.float32)
        with self._lock:
            change = self._session.run(None, {"spec": ri})[0][0]
        return audio + istft(change[..., 0] + 1j * change[..., 1], len(audio))

    def denoise(self, samples: FloatArray) -> FloatArray:
        audio = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
        n, chunk, overlap = len(audio), self.chunk, self.overlap
        if n == 0:
            return audio
        if n <= chunk:
            return self._window(audio)
        out = np.zeros(n, np.float32)
        weight = np.zeros(n, np.float32)
        starts = [*range(0, n - chunk, chunk - overlap), n - chunk]
        for k, start in enumerate(starts):
            end = start + chunk
            w = np.ones(chunk, np.float32)
            if k > 0:
                fade_in = starts[k - 1] + chunk - overlap - start
                w[:fade_in] = 0.0
                if overlap > 0:
                    w[fade_in : fade_in + overlap] = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
            if overlap > 0 and end < n:
                w[-overlap:] = np.linspace(1.0, 0.0, overlap, dtype=np.float32)
            out[start:end] += self._window(audio[start:end]) * w
            weight[start:end] += w
        return (out / np.maximum(weight, 1e-6)).astype(np.float32)


def correction(raw: Any, spec: Any) -> Any:
    """VoiceIsolatorNetwork.correction: raw [..., 1025, 4], spec [..., 1025] complex -> the complex change."""
    mask = 2 * np.tanh(raw[..., :2])
    comps = np.tanh(raw[..., 2:])
    norm = np.maximum(np.sqrt((comps * comps).sum(-1, keepdims=True)), 1)
    res = comps / norm * (CORRECTION_BOUND * np.abs(spec)[..., None])
    return (spec * (mask[..., 0] + 1j * mask[..., 1]) + (res[..., 0] + 1j * res[..., 1])).astype(np.complex64)


class _Lane:
    """One lane's state: the attention caches and the time Mamba states (ONNX Runtime values), and its frame count."""

    def __init__(self, model: VoiceIsolatorRealtime, mamba: list[Any] | None = None, buffers: Any = None) -> None:
        shape = (BANDS, HEADS, CAPACITY, HEAD_DIM)
        self.attention = buffers or [(model.zeros(shape), model.zeros(shape)) for _ in range(ATTENTION_BLOCKS)]
        self.mamba = mamba or [
            (model.zeros((BANDS, INNER, D_CONV)), model.zeros((BANDS, INNER, D_STATE))) for _ in range(MAMBA_BLOCKS)
        ]
        self.frames = 0

    def second(self, model: VoiceIsolatorRealtime, buffers: Any = None) -> _Lane:
        """The lane started before a window boundary: these Mamba states (never written in place, so sharing them
        copies them) and an empty attention cache (only slots below the lane's frame count are read)."""
        return _Lane(model, list(self.mamba), buffers)


class VoiceIsolatorRealtime(DenoiseModel):
    """The realtime checkpoint (voice-isolator-v1-realtime): causal, 20 ms of look-ahead, live streams."""

    def __init__(self, path: Path, spec: dict[str, Any], opts: LoadOptions) -> None:
        import onnxruntime as ort

        self._ort = ort
        self._session = _session(path, spec, opts)
        self.sample_rate = RATE
        lookahead = int(spec.get("lookahead_frames", 2))
        if lookahead not in LOOKAHEADS:
            raise ValueError(f"lookahead_frames must be one of {LOOKAHEADS}, got {lookahead}")
        self.lookahead = lookahead
        self.block_frames = max(1, int(spec.get("block_frames", 8)))
        self._index = np.array([LOOKAHEADS.index(lookahead)], np.int64)
        self._outputs = [o.name for o in self._session.get_outputs()]
        providers = list(self._session.get_providers())
        self._device = "cuda" if providers and providers[0] == "CUDAExecutionProvider" else "cpu"
        self._lock = threading.Lock()

    def zeros(self, shape: tuple[int, ...]) -> Any:
        return self._ort.OrtValue.ortvalue_from_numpy(np.zeros(shape, np.float32), self._device, 0)

    def step(self, lane: _Lane, spectra: Any) -> Any:
        """The network over new frames (``spectra`` [F, 1025] complex) with the lane's state, which is updated:
        the decoder output [F, 1025, 4]."""
        if lane.frames + spectra.shape[0] > CAPACITY:
            raise RuntimeError(f"a lane outgrew its {CAPACITY}-frame cache")
        b = self._session.io_binding()
        spec = np.stack([spectra.real.T, spectra.imag.T], -1)[None].astype(np.float32)
        b.bind_cpu_input("spec", np.ascontiguousarray(spec))
        b.bind_cpu_input("lookahead_index", self._index)
        b.bind_cpu_input("past_len", np.array([lane.frames], np.int64))
        for i, (k, v) in enumerate(lane.attention):
            b.bind_ortvalue_input(f"past_key.{i}", k)
            b.bind_ortvalue_input(f"past_value.{i}", v)
        for j, (c, s) in enumerate(lane.mamba):
            b.bind_ortvalue_input(f"conv_state.{j}", c)
            b.bind_ortvalue_input(f"ssm_state.{j}", s)
        b.bind_output("raw", "cpu")
        for name in self._outputs[1:]:
            b.bind_output(name, self._device)
        self._session.run_with_iobinding(b)
        out = dict(zip(self._outputs, b.get_outputs(), strict=True))
        lane.attention = [(out[f"present_key.{i}"], out[f"present_value.{i}"]) for i in range(ATTENTION_BLOCKS)]
        lane.mamba = [(out[f"conv_state_out.{j}"], out[f"ssm_state_out.{j}"]) for j in range(MAMBA_BLOCKS)]
        lane.frames += spectra.shape[0]
        return out["raw"].numpy()[0].transpose(1, 0, 2)

    def denoise(self, samples: FloatArray) -> FloatArray:
        """A whole recording through the stream, in steps of 16 frames (as the export was benchmarked); the output
        does not depend on the step size beyond float rounding."""
        audio = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
        stream = VoiceIsolatorStream(self, block_frames=16)
        out = np.concatenate([stream.process(audio), stream.finish()])
        return np.ascontiguousarray(out[: len(audio)], dtype=np.float32)

    def create_stream(self) -> DenoiseStream:
        return VoiceIsolatorStream(self, self.block_frames)


class VoiceIsolatorStream(DenoiseStream):
    """inworld-voice-isolation's streaming.Stream for one stream: :meth:`process` returns the output samples that
    became final, aligned with the input (it holds back the 63 ms the model needs), :meth:`finish` the rest."""

    def __init__(self, model: VoiceIsolatorRealtime, block_frames: int) -> None:
        self.model, self.block = model, block_frames
        self.window, self.crossfade = WINDOW_FRAMES, CROSSFADE_FRAMES
        self.lookahead = model.lookahead
        self.lane: _Lane = _Lane(model)
        self.lane_b: _Lane | None = None
        self.spare: Any = None
        self.audio, self.audio_base = np.zeros(0, np.float32), 0
        self.frames = 0  # frames computed
        self.emitted = 0  # frames synthesised
        self.raw: list[Any] = []
        self.spectra: list[Any] = []
        self.pending_base = 0
        self.ola, self.env, self.ola_base = np.zeros(N_FFT, np.float32), np.zeros(N_FFT, np.float32), 0
        self.released = 0
        self.closed = False

    def _analyze(self, first: int, count: int) -> Any:
        start = first * HOP - HALF
        stop = (first + count - 1) * HOP - HALF + N_FFT
        total = self.audio_base + len(self.audio)
        lo, hi = max(start, self.audio_base), min(stop, total)
        seg = self.audio[lo - self.audio_base : hi - self.audio_base] if hi > lo else self.audio[:0]
        if hi <= lo:
            lo = hi = start
        seg = np.pad(seg, (lo - start, stop - hi))
        idx = np.arange(N_FFT)[None, :] + HOP * np.arange(count)[:, None]
        return np.fft.rfft(seg[idx] * WINDOW, axis=-1).astype(np.complex64)  # [count, 1025]

    def _next_cut(self) -> int:
        start = self.frames - self.frames % self.window
        crossfade_start = start + self.window - self.crossfade
        return crossfade_start if self.frames < crossfade_start else start + self.window

    def _run(self, spectra: Any) -> Any:
        model, frames = self.model, len(spectra)
        first = self.frames % self.window
        crossfade_start = self.window - self.crossfade
        if first >= crossfade_start and self.lane_b is None:
            self.lane_b = self.lane.second(model, self.spare)
            self.spare = None
        if first < crossfade_start or self.lane_b is None:
            return model.step(self.lane, spectra)
        raw, raw_b = model.step(self.lane, spectra), model.step(self.lane_b, spectra)
        w = np.clip(
            (np.arange(first, first + frames) - crossfade_start + 1).astype(np.float32) / self.crossfade, 0.0, 1.0
        )[:, None, None]
        raw = raw * (1 - w) + raw_b * w
        if first + frames == self.window:
            self.spare = self.lane.attention
            self.lane, self.lane_b = self.lane_b, None
        return raw

    def _synthesize(self, first: int, count: int, sources: list[int]) -> None:
        raw = np.stack([self.raw[s - self.pending_base] for s in sources])
        spec = np.stack(self.spectra[first - self.pending_base : first - self.pending_base + count])
        frames = np.fft.irfft(correction(raw, spec), n=N_FFT, axis=-1).astype(np.float32) * WINDOW
        start = first * HOP - self.ola_base
        needed = start + (count - 1) * HOP + N_FFT
        if needed > len(self.ola):
            self.ola = np.pad(self.ola, (0, needed - len(self.ola)))
            self.env = np.pad(self.env, (0, needed - len(self.env)))
        w2 = WINDOW * WINDOW
        for k in range(count):
            at = start + k * HOP
            self.ola[at : at + N_FFT] += frames[k]
            self.env[at : at + N_FFT] += w2
        self.emitted = first + count

    def _advance(self, limit: int) -> None:
        while self.frames < limit:
            count = min(self.block, limit - self.frames, self._next_cut() - self.frames)
            spectra = self._analyze(self.frames, count)
            self.raw.extend(self._run(spectra))
            self.spectra.extend(spectra)
            self.frames += count
        count = self.frames - self.lookahead - self.emitted
        if count > 0:
            first = self.emitted
            self._synthesize(first, count, list(range(first + self.lookahead, first + self.lookahead + count)))
        self._trim()

    def _trim(self) -> None:
        drop = self.emitted - self.pending_base
        self.raw, self.spectra = self.raw[drop:], self.spectra[drop:]
        self.pending_base = self.emitted
        keep_from = self.released - self.ola_base
        if keep_from > 0:
            self.ola, self.env = self.ola[keep_from:], self.env[keep_from:]
            self.ola_base = self.released
        needed_from = min(self.released, max(0, self.frames * HOP - HALF))
        if needed_from > self.audio_base:
            self.audio = self.audio[needed_from - self.audio_base :]
            self.audio_base = needed_from

    def _release(self, upto: int) -> FloatArray:
        total = self.audio_base + len(self.audio)
        start, stop = self.released, min(upto, total)
        if stop <= start:
            return np.zeros(0, np.float32)
        off = HALF - self.ola_base
        delta = self.ola[start + off : stop + off] / np.maximum(self.env[start + off : stop + off], 1e-11)
        self.released = stop
        return np.ascontiguousarray(self.audio[start - self.audio_base : stop - self.audio_base] + delta)

    def process(self, samples: FloatArray) -> FloatArray:
        if self.closed:
            raise RuntimeError("the stream was finished")
        self.audio = np.concatenate([self.audio, np.asarray(samples, np.float32).reshape(-1)])
        total = self.audio_base + len(self.audio)
        with self.model._lock:
            self._advance(max(0, (total - HALF) // HOP + 1))
        out = self._release(self.emitted * HOP - HALF)
        self._trim()
        return out

    def finish(self) -> FloatArray:
        if self.closed:
            return np.zeros(0, np.float32)
        self.closed = True
        total = self.audio_base + len(self.audio)
        with self.model._lock:
            self._advance(total // HOP + 1)
        last = self.frames - 1
        while self.emitted < self.frames:  # the last frames read the last computed frame
            i = self.emitted
            self._synthesize(i, 1, [min(i + self.lookahead, last)])
        return self._release(total)
