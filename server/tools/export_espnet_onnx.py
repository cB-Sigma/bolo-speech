#!/usr/bin/env python3
"""Export an ESPnet CTC/attention recogniser (encoder and CTC head) to the ONNX graph bolo's core runs, and check it.

    python tools/export_espnet_onnx.py SRC_DIR OUT_DIR [--checkpoint FILE] [--repo R --revision REV] [--clips a.wav ...]

``SRC_DIR`` holds the experiment's ``config.yaml`` (the training configuration, with ``token_list``) and its
checkpoint (``--checkpoint``, default the one ``*.pth`` there, e.g. ``valid.acc.ave_10best.pth``), as published in
SpireLab/spire_respin_baselines_espnet (``exp_small/exp_<lang>/asr_<lang>_...``). The checkpoint is read as a plain
state dict (``torch.load(weights_only=True)``). Needs PyTorch (CPU is enough), ``espnet`` (202412 was used),
``onnx`` and ``onnxruntime``, and bolo itself for the parity check (it decodes through bolo's own code,
``bolo.engines.espnet_onnx``). None of this is part of bolo's own dependencies.

Writes to ``OUT_DIR``:

* ``model.onnx``: ``power`` float32 ``[1, frames, n_fft/2 + 1]`` (the power spectrum, as ESPnet's ``Stft`` computes
  it) -> ``logprobs`` float32 ``[1, frames', tokens]``: the mel matrix multiply, ``log`` (floored at 1e-10), the
  utterance mean normalisation (``utterance_mvn`` with ``norm_vars: false``), the encoder, the CTC projection and
  its log-softmax. The attention decoder is not exported: decoding is greedy CTC. The weights are unchanged.
  Float weights below the smallest normal float32 are set to zero (``flush_subnormals``).
* ``model.int8.onnx``: the same graph with dynamic int8 weights for every ``MatMul`` and ``Gemm`` except the mel
  matrix multiply, whose input (the power spectrum) spans too many orders of magnitude for 8 bits: quantising it
  too took the Maithili model from 22.6 % to 72.4 % WER in our measurement.
* ``tokens.txt`` (``token id`` per line, the configuration's ``token_list``) and ``frontend.json`` (the STFT
  settings of ``frontend_conf``).
* ``parity.json``: ESPnet's own ``encode`` and CTC head against both graphs run through bolo's code, on bolo's sample
  clips, the ``--clips`` and a 29 s concatenation; ``espnet_onnx.json`` (format, source, sha256 sums).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "src" / "bolo" / "samples"
FORMAT = 1


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_clip(file: Path) -> np.ndarray:
    import soundfile as sf

    from bolo.audio.resample import resample

    x, sr = sf.read(file, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    return np.ascontiguousarray(resample(x, sr, 16000) if sr != 16000 else x, dtype=np.float32)


def load_model(config: Path, checkpoint: Path) -> Any:
    import torch
    from espnet2.tasks.asr import ASRTask

    model, train_args = ASRTask.build_model_from_file(str(config), None, "cpu")
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval(), train_args


def check_model(model: Any, train_args: Any) -> dict[str, Any]:
    """What the graph builds in must match the configuration: the default front end and utterance_mvn."""
    from espnet2.asr.frontend.default import DefaultFrontend
    from espnet2.layers.utterance_mvn import UtteranceMVN

    frontend, normalize = model.frontend, model.normalize
    if not isinstance(frontend, DefaultFrontend) or not isinstance(normalize, UtteranceMVN):
        raise SystemExit(f"unsupported front end {type(frontend).__name__} / {type(normalize).__name__}")
    if not normalize.norm_means or normalize.norm_vars:
        raise SystemExit("only utterance_mvn with norm_means true and norm_vars false is supported")
    if model.preencoder is not None or getattr(model, "postencoder", None) is not None:
        raise SystemExit("pre-encoders and post-encoders are not supported")
    stft = frontend.stft
    if not stft.center or stft.normalized or not stft.onesided or stft.window != "hann":
        raise SystemExit("the STFT must be centred, unnormalised, onesided, with a Hann window")
    logmel = frontend.logmel
    if getattr(logmel, "log_base", None) is not None:
        raise SystemExit("only the natural log is supported")
    return {
        "sample_rate": int(frontend.fs) if hasattr(frontend, "fs") else 16000,
        "n_fft": int(stft.n_fft),
        "win_length": int(stft.win_length or stft.n_fft),
        "hop_length": int(stft.hop_length),
    }


def export(model: Any, out: Path) -> Path:
    import torch

    melmat = model.frontend.logmel.melmat.detach().clone()  # (n_fft/2 + 1, n_mels), librosa's Slaney mel

    class Graph(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder, self.ctc = model.encoder, model.ctc
            self.register_buffer("melmat", melmat)

        def forward(self, power: torch.Tensor) -> torch.Tensor:
            x = torch.clamp(torch.matmul(power, self.melmat), min=1e-10).log()
            x = x - x.mean(dim=1, keepdim=True)
            lengths = torch.ones_like(x[:, :, 0]).sum(dim=1).long()
            h, _, _ = self.encoder(x, lengths)
            return self.ctc.log_softmax(h)

    path = out / "model.onnx"
    with torch.no_grad():
        torch.onnx.export(
            Graph().eval(), (torch.rand(1, 523, melmat.shape[0]),), str(path), input_names=["power"],
            output_names=["logprobs"], dynamic_axes={"power": {1: "frames"}, "logprobs": {1: "frames_out"}},
            opset_version=17, do_constant_folding=True,
        )  # fmt: skip
    return path


def flush_subnormals(path: Path) -> int:
    """Set float32 weights below the smallest normal number (1.2e-38) to zero, in place. Some checkpoints carry tens
    of thousands of them (the Magahi one: 87 000); a CPU computes with subnormal numbers many times slower, and
    ONNX Runtime ran that graph about eight times slower than the same architecture without them. Numerically the
    change is nothing: the values are below 1.2e-38."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(path))
    flushed = 0
    for init in model.graph.initializer:
        if init.data_type != onnx.TensorProto.FLOAT:
            continue
        a = numpy_helper.to_array(init)
        tiny = (a != 0) & (np.abs(a) < np.finfo(np.float32).tiny)
        if tiny.any():
            flushed += int(tiny.sum())
            init.CopyFrom(numpy_helper.from_array(np.where(tiny, np.float32(0), a).astype(np.float32), init.name))
    onnx.save(model, str(path))
    return flushed


def quantize(src: Path, dst: Path) -> list[str]:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    graph = onnx.load(str(src), load_external_data=False).graph
    mel = [n.name for n in graph.node if n.op_type == "MatMul" and "power" in n.input]
    if len(mel) != 1:
        raise SystemExit(f"expected one MatMul on the power spectrum, found {mel}")
    quantize_dynamic(
        str(src), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"], nodes_to_exclude=mel
    )
    return mel


def parity(model: Any, out: Path, graphs: list[Path], clips: dict[str, np.ndarray]) -> dict[str, Any]:
    import torch

    from bolo.engines.base import LoadOptions, STTRequest
    from bolo.engines.espnet_onnx import EspnetCtc, detokenize_chars
    from bolo.engines.speechbrain_onnx import ctc_greedy

    recognisers = {
        g.name: EspnetCtc(out, {"model": g.name}, LoadOptions(device="cpu", threads=2)) for g in graphs
    }  # fmt: skip
    tokens = next(iter(recognisers.values())).tokens
    checks: dict[str, Any] = {}
    for name, x in clips.items():
        with torch.no_grad():
            enc, _ = model.encode(torch.from_numpy(x)[None], torch.tensor([len(x)]))
            ref = model.ctc.log_softmax(enc)[0].numpy()
        row: dict[str, Any] = {"seconds": round(len(x) / 16000, 2), "espnet": detokenize_chars(ctc_greedy(ref), tokens)}
        for file, rec in recognisers.items():
            got = rec.logprobs(x)
            n = min(len(got), len(ref))
            text = rec.transcribe([STTRequest(x)])[0].text
            row[file] = {
                "frames": [len(ref), len(got)],
                "logprobs_max_abs_diff": round(float(np.max(np.abs(ref[:n] - got[:n]))), 5),
                "best_path_agreement": round(float(np.mean(ref[:n].argmax(-1) == got[:n].argmax(-1))), 4),
                "text": text, "same_text": text == row["espnet"],
            }  # fmt: skip
        checks[name] = row
    return checks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path, help="the experiment directory (config.yaml and the checkpoint)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--checkpoint", type=Path, default=None, help="default: the one *.pth in SRC")
    ap.add_argument("--repo", default="", help="the source repository, for espnet_onnx.json")
    ap.add_argument("--revision", default="", help="its revision")
    ap.add_argument("--path", default="", help="the experiment's path in the repository")
    ap.add_argument("--clips", nargs="*", type=Path, default=[], help="audio files for the parity check")
    args = ap.parse_args(argv)
    import torch

    torch.set_num_threads(2)
    checkpoint = args.checkpoint
    if checkpoint is None:
        found = sorted(args.src.glob("*.pth"))
        if len(found) != 1:
            raise SystemExit(f"expected one *.pth in {args.src}, found {[p.name for p in found]}: pass --checkpoint")
        checkpoint = found[0]
    config = args.src / "config.yaml"
    model, train_args = load_model(config, checkpoint)
    frontend = check_model(model, train_args)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tokens.txt").write_text("".join(f"{t} {i}\n" for i, t in enumerate(model.token_list)), "utf-8")
    (args.out / "frontend.json").write_text(
        json.dumps({**frontend, "window": "hann", "center": True, "pad_mode": "reflect", "input": "power"}, indent=1)
        + "\n"
    )
    fp32 = export(model, args.out)
    flushed = flush_subnormals(fp32)
    int8 = args.out / "model.int8.onnx"
    excluded = quantize(fp32, int8)
    clips = {name: read_clip(SAMPLES / name) for name in ("hi-short.wav", "en-short.wav")}
    clips.update({c.name: read_clip(c) for c in args.clips})
    joined = np.concatenate(list(clips.values()))
    reps = int(np.ceil(29 * 16000 / len(joined)))
    clips["all clips joined, 29 s"] = np.tile(joined, reps)[: 29 * 16000]
    checks = parity(model, args.out, [fp32, int8], clips)
    import espnet
    import onnxruntime as ort

    result = {
        "frontend": frontend, "int8_not_quantised": excluded, "subnormal_weights_flushed": flushed, "checks": checks,
        "versions": {"torch": torch.__version__, "espnet": espnet.__version__, "onnxruntime": ort.__version__},
    }  # fmt: skip
    (args.out / "parity.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    meta = {
        "format": FORMAT, "source": {"repo": args.repo, "revision": args.revision, "path": args.path},
        "sources_sha256": {p.name: sha256(p) for p in (config, checkpoint)},
        "graphs": {g.name: sha256(g) for g in (fp32, int8)}, "tokens": len(model.token_list),
    }  # fmt: skip
    (args.out / "espnet_onnx.json").write_text(json.dumps(meta, indent=1) + "\n")
    json.dump(checks, sys.stdout, indent=1, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
