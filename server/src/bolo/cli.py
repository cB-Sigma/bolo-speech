"""Command-line interface: ``bolo serve``, ``pull``, ``rm``, ``cp``, ``list``, ``ps``, ``load``/``run``, ``stop``,
``show``, ``models``, ``logs``, ``transcribe``, ``speak``, ``bench``, ``voices``, ``recommend`` and ``doctor``."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from bolo import __version__
from bolo.config import Settings, load_settings
from bolo.errors import BoloError, FilesInUse

_SETTING_FLAGS: list[tuple[str, str, dict[str, Any]]] = [
    ("--data-dir", "data_dir", {"help": "where models are stored (default: ~/.cache/bolo)"}),
    ("--threads", "threads", {"type": int, "help": "inference threads per worker (default: from CPU count)"}),
    ("--workers", "workers", {"type": int, "help": "worker threads per model (default: 1)"}),
    ("--max-batch", "max_batch", {"type": int, "help": "largest micro-batch (default: 8)"}),
    ("--hf-token", "hf_token", {"help": "Hugging Face token for gated models"}),
    ("--log-level", "log_level", {"help": "debug, info, warning or error"}),
]


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", help="path to a TOML configuration file")
    for flag, dest, kw in _SETTING_FLAGS:
        parser.add_argument(flag, dest=dest, default=None, **kw)
    parser.add_argument("--fake-engine", dest="fake_engine", action="store_const", const=True, default=None,
                        help="enable the deterministic fake models (for development and tests)")  # fmt: skip


def _settings(args: argparse.Namespace, extra: tuple[str, ...] = ()) -> Settings:
    names = [dest for _, dest, _ in _SETTING_FLAGS] + ["fake_engine", *extra]
    overrides = {n: getattr(args, n) for n in names if getattr(args, n, None) is not None}
    return load_settings(args.config, overrides)


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _human(n: float | None) -> str:
    if not n:
        return "-"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return "-"


def _table(rows: list[list[str]], headers: list[str]) -> str:
    widths = [max(len(str(r[i])) for r in [headers, *rows]) for i in range(len(headers))]
    lines = ["  ".join(h.ljust(w) for h, w in zip(headers, widths)).rstrip()]
    lines += ["  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows]
    return "\n".join(lines)


# -- serve ----------------------------------------------------------------
def _hostport(host: str, port: int) -> str:
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from bolo.api import create_app

    settings = _settings(
        args,
        ("host", "port", "api_key", "preload", "cors_origins", "wyoming", "wyoming_host", "wyoming_port", "auto_pull",
         "ui", "default_stt", "default_tts", "default_realtime_stt", "memory_budget_mb", "batch_wait_ms", "max_queue",
         "llm_base_url", "llm_model", "llm_api_key", "num_parallel", "gpus", "gpu_spread", "log_file", "console_port",
         "console_host", "console_api_url"),
    )  # fmt: skip
    from bolo import logs, procs

    log_file = logs.configure(settings)
    procs.install_hooks()  # from the main thread: children are stopped at exit and on SIGHUP
    from bolo.api.console import console_host, create_console_app, serve_both, servers, uvicorn_kwargs

    app = create_app(settings)
    where = f"http://{_hostport(settings.host, settings.port)}"
    mode = settings.console_mode()
    if mode == "same":
        print(f"bolo {__version__} listening on {where}  (console: {where}/  API docs: {where}/docs)", file=sys.stderr)
    elif mode == "off":
        print(f"bolo {__version__} listening on {where}  (API docs: {where}/docs; no web console)", file=sys.stderr)
    else:
        at = f"http://{_hostport(console_host(settings), int(settings.console_port or 0))}"
        api = settings.console_api_url or f"port {settings.port} of the host it is opened from"
        print(f"bolo {__version__} API listening on {where}  (API docs: {where}/docs)", file=sys.stderr)
        print(f"web console listening on {at}/  (its API: {api})", file=sys.stderr)
    if log_file is not None:
        print(f"log file: {log_file} (`bolo logs -f` follows it)", file=sys.stderr)
    if settings.host not in ("127.0.0.1", "localhost", "::1") and not settings.api_key:
        print("warning: listening on a non-loopback address without an API key", file=sys.stderr)
    config = uvicorn.Config(app, host=settings.host, port=settings.port, **uvicorn_kwargs(settings))
    logs.attach_file_handler("uvicorn", "uvicorn.error", "uvicorn.access")  # uvicorn's loggers skip the root logger
    if mode != "separate":
        uvicorn.Server(config).run()
        return 0
    console = uvicorn.Config(
        create_console_app(app.state.core),
        host=console_host(settings),
        port=int(settings.console_port or 0),
        **uvicorn_kwargs(settings),
    )
    import asyncio

    asyncio.run(serve_both(*servers(config, console)))
    return 0


# -- models ---------------------------------------------------------------
def _core(args: argparse.Namespace) -> Any:
    from bolo.core import Bolo

    settings = _settings(args)
    _setup_logging(settings.log_level if args.log_level else "warning")
    return Bolo(settings)


def _pull_pack(core: Any, args: argparse.Namespace) -> int | None:
    """``bolo pull uccharan-<pack>``: one of uccharan's language packs (None: the name is not a pack)."""
    from bolo.text import packs

    name = packs.pack_of(args.model)
    if name is None:
        return None
    pack = packs.info(name)
    assert pack is not None
    if core.components.is_installed(args.model):
        print(f"{args.model} is already installed")
        return 0
    if pack.share_alike and not args.accept_license:
        print(
            f"error: uccharan's pack '{name}' is licensed {pack.license} (it is built from share-alike data). "
            "Re-run with --accept-license to download it.",
            file=sys.stderr,
        )
        return 1
    print(f"downloading uccharan language pack '{name}' ({packs.human_size(pack.size)}, {pack.license})")
    error = core.components.install_blocking(component=args.model)
    if error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    where = packs.cache_dir() or "uccharan's cache"
    print(f"installed {args.model} (SHA-256 checked) into {where}")
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    core = _core(args)
    name = args.model
    pulled = _pull_pack(core, args)
    if pulled is not None:
        return pulled
    if name.startswith("hf:"):
        from bolo.custom import register_hf_model

        spec = register_hf_model(core, name[3:], args.kind, args.task)
        print(f"registered {name} as '{spec.id}' ({spec.engine}, kind {spec.kind})")
    elif name.startswith("piper:"):
        from bolo.piper import register_piper_voice

        try:
            spec = register_piper_voice(core, name[6:])
        except BoloError as exc:
            print(f"error: {exc.message}", file=sys.stderr)
            return 1
        print(f"registered {name} as '{spec.id}' (converted for sherpa-onnx after the download)")
    elif name.startswith("file:") or (Path(name).is_dir() and core.catalog.resolve(name) is None):
        from bolo.custom import register_local_model

        options: dict[str, Any] = {}
        for item in args.option or []:
            key, sep, value = item.partition("=")
            if not sep or not key:
                print(f"error: --option expects key=value, got {item!r}", file=sys.stderr)
                return 1
            options[key] = value
        try:
            spec = register_local_model(
                core,
                name.removeprefix("file:"),
                args.kind,
                args.task,
                name=args.name,
                languages=[x for x in (args.language or "").split(",") if x],
                options=options,
            )
        except BoloError as exc:
            print(f"error: {exc.message}", file=sys.stderr)
            return 1
        print(f"registered {name} as '{spec.id}' ({spec.engine}, kind {spec.kind})")
    else:
        spec = core.manager.resolve(name)
    lacking = core.manager.lacks(spec)  # a copy pulled on another machine, or with a file deleted since
    if core.manager.is_installed(spec) and not lacking:
        print(f"{spec.id} is already installed")
        return 0
    if lacking:
        print(f"{spec.id} is installed without files this machine needs; fetching {', '.join(lacking)}")
    try:
        spec.require_published()
    except BoloError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        return 1
    if spec.gated and not core.store.hub.token:
        print(
            f"error: {spec.id} is a gated model. Accept its terms at {spec.source_url}, then pass --hf-token "
            "or set BOLO_HF_TOKEN.",
            file=sys.stderr,
        )
        return 1
    for warning in [] if lacking else core.advisor.warnings(spec, pulling=True):
        # advice only: the download goes ahead (`hardware_warnings = false` silences it)
        print(f"warning: {warning['message']}", file=sys.stderr)
    from bolo import remote_code

    code_notice = remote_code.notice(spec, core.store.model_settings(spec.id))
    if code_notice:  # the files are downloaded either way; the code runs only after the opt-in
        print(f"warning: {code_notice}", file=sys.stderr)
    last = 0.0

    def progress(done: int, total: int) -> None:
        nonlocal last
        now = time.monotonic()
        if now - last < 0.2 and done != total:
            return
        last = now
        pct = f"{100 * done / total:5.1f}%" if total else "  ?  "
        print(f"\rpulling {spec.id}  {pct}  {_human(done)} / {_human(total)}   ", end="", file=sys.stderr, flush=True)

    from bolo.lifecycle import source_here

    manifest = core.store.pull(spec.id, source_here(spec) if spec.source else spec.source, progress=progress)
    print(file=sys.stderr)
    print(f"installed {spec.id} ({_human(manifest['size_bytes'])}, {len(manifest['files'])} files)")
    if not spec.commercial_use:
        print(f"note: licence {spec.license} restricts commercial use")
    if spec.options.get("license_note"):
        print(f"note: {spec.options['license_note']}")
    return 0


def _server(args: argparse.Namespace, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    """A request to the running server at ``--url``, or None when nothing answers there."""
    import httpx

    headers = {"Authorization": f"Bearer {args.api_key}"} if getattr(args, "api_key", None) else {}
    url = getattr(args, "url", None)
    if not url:
        return None
    try:
        return httpx.request(method, f"{url.rstrip('/')}{path}", headers=headers, json=body, timeout=5.0)
    except httpx.HTTPError:
        return None


def _error_of(r: Any) -> str:
    try:
        return str((r.json().get("error") or {}).get("message") or r.text)
    except ValueError:
        return str(r.text)


def _same_dir(a: str | os.PathLike[str], b: str | os.PathLike[str]) -> bool:
    def norm(p: str | os.PathLike[str]) -> str:
        return os.path.normcase(os.path.realpath(Path(p).expanduser()))

    return norm(a) == norm(b)


def _server_for_store(args: argparse.Namespace, data_dir: Path) -> bool:
    """Whether the server at ``--url`` keeps its models in ``data_dir``, the data directory this command resolved
    (``--data-dir``, ``BOLO_DATA_DIR``, the config file). Only then do ``rm`` and ``cp`` go through it: a server
    on another data directory would change its own store, not this one. False when nothing answers; a server
    whose /api/v1/info has no ``data_dir`` (an old one) is taken to share it."""
    r = _server(args, "GET", "/api/v1/info")
    if r is None or r.status_code != 200:
        return False
    try:
        theirs = r.json().get("data_dir")
    except ValueError:
        return False
    if theirs is None or _same_dir(theirs, data_dir):
        return True
    print(
        f"note: the server at {args.url} uses the data directory {theirs}; this command changes {data_dir} "
        "(--data-dir, BOLO_DATA_DIR or the config file), without the server",
        file=sys.stderr,
    )
    return False


def cmd_rm(args: argparse.Namespace) -> int:
    """``bolo rm <model>...``: delete a model's files (a preset: only the preset). A model the running server has
    loaded is refused unless ``--force``, which unloads it first."""
    from urllib.parse import quote

    core = _core(args)
    code = 0
    ps = _server(args, "GET", "/api/v1/ps") if _server_for_store(args, core.settings.data_dir) else None
    loaded = {m.get("name") for m in ps.json().get("models", [])} if ps is not None and ps.status_code == 200 else None
    for name in args.models:
        spec = core.catalog.resolve(name)
        if spec is None or (not spec.preset_of and not core.store.is_installed(spec.id)):
            print(f"{name}: not installed", file=sys.stderr)
            code = 1
            continue
        if loaded is not None and spec.id in loaded:
            if not args.force:
                print(
                    f"{spec.id} is loaded in the server at {args.url}: `bolo stop {spec.id}` first, or `bolo rm --force`",
                    file=sys.stderr,
                )
                code = 1
                continue
            _server(args, "POST", f"/api/v1/models/{quote(spec.id, safe='')}/unload")
        if loaded is not None:  # the server removes it, so its catalog (presets, custom models) stays right
            r = _server(args, "DELETE", f"/api/v1/models/{quote(spec.id, safe='')}")
            if r is not None and r.status_code < 300:
                print(f"removed {spec.id}" + (" (a preset: the model's files stay)" if spec.preset_of else ""))
                continue
            if r is not None:
                print(f"error: {_error_of(r)}", file=sys.stderr)
                code = 1
                continue
        try:
            removed = asyncio.run(core.remove(spec.id))
        except FilesInUse as exc:  # Windows: a file still open in another program after a few seconds of tries
            print(f"error: {exc.message}", file=sys.stderr)
            code = 1
            continue
        if not removed:
            print(f"{name}: not installed", file=sys.stderr)
            code = 1
            continue
        print(f"removed {spec.id}" + (" (a preset: the model's files stay)" if spec.preset_of else ""))
    return code


def cmd_cp(args: argparse.Namespace) -> int:
    """``bolo cp <source> <destination>``: a preset, a new name with the source's files and its own settings."""
    r = None
    if _server_for_store(args, Path(_settings(args).data_dir)):
        r = _server(args, "POST", "/api/v1/models/copy", {"source": args.source, "destination": args.destination})
    if r is not None and r.status_code != 404:
        if r.status_code >= 400:
            print(f"error: {_error_of(r)}", file=sys.stderr)
            return 1
        doc = r.json()
    else:
        core = _core(args)
        spec = core.copy_model(args.source, args.destination)
        doc = core.model_api(spec)
    print(
        f"copied {doc.get('preset_of') or args.source} to {doc['id']}; change its settings with "
        f"`bolo models config {doc['id']} --set key=value`"
    )
    return 0


def _ago(iso: str | None) -> str:
    """``2026-11-14T10:00:00Z`` -> ``3 days ago`` (Ollama's MODIFIED)."""
    if not iso:
        return "-"
    from datetime import datetime, timezone

    try:
        then = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return "-"
    secs = max(0.0, (datetime.now(timezone.utc) - then).total_seconds())
    for unit, size in (("year", 365 * 86400), ("month", 30 * 86400), ("week", 7 * 86400), ("day", 86400),
                       ("hour", 3600), ("minute", 60)):  # fmt: skip
        if secs >= size:
            n = int(secs // size)
            return f"{n} {unit}{'s' if n > 1 else ''} ago"
    return "just now"


def cmd_list(args: argparse.Namespace) -> int:
    core = _core(args)
    models = core.catalog_api(task=args.task, q=args.query, installed=None if args.all else True)
    if args.json:
        print(json.dumps({"models": models}, indent=2, ensure_ascii=False))
        return 0
    if not models:
        print("no models installed. `bolo list --all` shows the catalog; `bolo pull <id>` installs one.")
        return 0
    if not args.all:
        # downloaded models, as `ollama list` shows them: name, size on disk, when they were downloaded
        rows = [
            [
                m["id"], m["task"], m["engine"], "-" if m["cloud"] else _human(m["size_bytes"]), _ago(m.get("modified_at")),
                f"preset of {m['preset_of']}" if m.get("preset_of") else ("cloud" if m["cloud"] else m["license"]),
            ]
            for m in models
        ]  # fmt: skip
        print(_table(rows, ["ID", "TASK", "ENGINE", "SIZE", "MODIFIED", "LICENCE"]))
        return 0
    rows = [
        [
            m["id"], m["task"], m["tier"], m["engine"], ",".join(m["languages"][:4]) + ("…" if len(m["languages"]) > 4 else ""),
            _human(m["size_bytes"]), (m.get("fit") or {}).get("label") or "", "yes" if m["installed"] else "",
            "cpu" if m["validated"] == "cpu" else "", m["license"],
        ]
        for m in models
    ]  # fmt: skip
    # FIT: how the model suits this machine (advice only; `bolo recommend` has the numbers and the reasons)
    print(_table(rows, ["ID", "TASK", "TIER", "ENGINE", "LANG", "SIZE", "FIT", "INSTALLED", "VALIDATED", "LICENCE"]))
    return 0


def _phonemes_line(doc: dict[str, Any]) -> str | None:
    """The phonemiser a voice that reads phonemes uses on this installation (what is installed, the language it
    speaks, a pinned choice), and the other choices; None for a model that reads characters or a lexicon."""
    options = doc.get("phonemizers") or []
    if not options:
        return None
    chosen = next((o for o in options if o.get("default")), None)
    if chosen is None:  # pinned to one that is not installed, while another is
        pinned = (doc.get("settings") or {}).get("phonemizer")
        return (
            f"{pinned} (pinned), which is not installed: install it, or `bolo models config {doc['id']} --unset "
            "phonemizer`"
        )
    if not chosen.get("available"):
        line = f"{chosen['id']}, which is not installed ({chosen.get('note')})"
    else:
        line = str(chosen.get("note") or chosen["id"])
    others = [str(o["id"]) for o in options if o is not chosen and o.get("available")]
    if others:
        line += f"; also available: {', '.join(others)} (`bolo models config {doc['id']} --phonemizer <name>`)"
    return line


def format_show(doc: dict[str, Any]) -> str:
    """``bolo show``: the parts of :meth:`bolo.core.Bolo.show_api` a person reads, in sections."""
    out: list[str] = []

    def section(title: str, rows: list[tuple[str, Any]]) -> None:
        rows = [(k, v) for k, v in rows if v not in (None, "", [], {})]
        if not rows:
            return
        out.append(f"  {title}")
        width = max(len(k) for k, _ in rows)
        out.extend(f"    {k.ljust(width)}  {v}" for k, v in rows)
        out.append("")

    state = "loaded" if doc.get("loaded") else ("installed" if doc.get("installed") else "not installed")
    out.append(f"{doc['id']}  ({doc.get('task')}, {state})")
    if doc.get("description"):
        out.append(f"  {doc['description']}")
    out.append("")
    section("Model", [
        ("engine", f"{doc.get('engine')} (kind {doc.get('kind')})"), ("family", doc.get("family")),
        ("tier", doc.get("tier")), ("parameters", f"{doc['params']:,}" if doc.get("params") else None),
        ("sample rate", f"{doc.get('sample_rate')} Hz"), ("streaming", "yes" if doc.get("streaming") else "no"),
        ("aliases", ", ".join(doc.get("aliases") or [])), ("preset of", doc.get("preset_of")),
        ("presets", ", ".join(doc.get("presets") or [])), ("phonemes", _phonemes_line(doc)),
    ])  # fmt: skip
    section("Licence", [
        ("licence", doc.get("license")), ("url", doc.get("license_url")),
        ("commercial use", "yes" if doc.get("commercial_use") else "NO (restricted by the licence)"),
        ("gated", "yes: accept the terms on Hugging Face and set hf_token" if doc.get("gated") else "no"),
        ("cloud", "yes: audio or text leaves this server" if doc.get("cloud") else None),
        ("note", doc.get("license_note")),
    ])  # fmt: skip
    code = doc.get("remote_code") or {}
    section("Remote code", [
        ("files", ", ".join(code.get("files") or [])), ("commit", code.get("revision")),
        ("reviewed", code.get("reviewed")),
        ("allowed", ("yes (allow_remote_code = true)" if code.get("allowed") else
                     f"NO: bolo models config {doc['id']} --set allow_remote_code=true") if code else None),
    ])  # fmt: skip
    langs = doc.get("languages") or []
    voices = doc.get("voices") or []
    section("Languages and voices", [
        ("languages", ", ".join(langs[:24]) + (f" (+{len(langs) - 24})" if len(langs) > 24 else "")),
        ("voices", ", ".join(v["id"] for v in voices[:16]) + (f" (+{len(voices) - 16})" if len(voices) > 16 else "")),
    ])  # fmt: skip
    files = doc.get("files") or []
    on_disk = bool(doc.get("path"))
    section("Files", [
        ("directory", doc.get("path")), ("size", _human(doc.get("size_bytes")) if on_disk else None),
        ("modified", _ago(doc.get("modified_at")) if on_disk else None),
        *[(f["path"], _human(f.get("size"))) for f in files[:20]],
        ("…", f"{len(files) - 20} more" if len(files) > 20 else None),
    ])  # fmt: skip
    eff = doc.get("effective") or {}
    from bolo.keepalive import format_keep_alive

    section("Settings", [
        ("device", eff.get("device")), ("keep alive", format_keep_alive(eff.get("keep_alive_s"))),
        ("num_parallel", eff.get("num_parallel")), ("max_queue", eff.get("max_queue")),
        *[(f"llama {k}", v) for k, v in (eff.get("llama") or {}).items()],
        *[(f"pinned {k}", json.dumps(v)) for k, v in (doc.get("settings") or {}).items()],
    ])  # fmt: skip
    speed = doc.get("speed") or {}
    server = speed.get("server") or {}
    catalog = speed.get("catalog") or {}
    section("Speed", [
        ("expected here", f"real-time factor about {speed['expected_rtf']:g} ({speed.get('rtf_basis')})"
         if speed.get("expected_rtf") is not None else None),
        ("measured (catalog)", ", ".join(f"{k} {v}" for k, v in catalog.items() if not isinstance(v, (dict, list)))),
        ("measured (server)", f"{server.get('requests')} requests, rtf p50 {(server.get('rtf') or {}).get('p50', '-')}"
         if server.get("requests") else None),
    ])  # fmt: skip
    return "\n".join(out).rstrip()


def cmd_show(args: argparse.Namespace) -> int:
    """``bolo show <model> [--license] [--json]``: licence, files, settings, languages, voices, engine and speed."""
    core = _core(args)
    spec = core.manager.resolve(args.model)
    doc = core.show_api(spec, license_text=args.license)
    if args.json:
        print(json.dumps(doc, indent=2, ensure_ascii=False))
        return 0
    if args.license:
        print(f"{spec.id}: {spec.license}" + (f"  {spec.license_url}" if spec.license_url else ""))
        print(f"commercial use: {'yes' if spec.commercial_use else 'no'}; gated: {'yes' if spec.gated else 'no'}")
        if doc.get("license_text"):
            print()
            print(doc["license_text"].rstrip())
        elif not doc.get("installed"):
            print("(the model's files are not downloaded; its licence file, if it has one, is shown after `bolo pull`)")
        else:
            print("(no licence file among the model's files; the link above has the terms)")
        return 0
    print(format_show(doc))
    return 0


_INT_SETTINGS = ("num_parallel", "max_queue", "context_size", "batch_size")
_LIST_SETTINGS = ("wordlists", "fallback")


def _model_setting(key: str, raw: str) -> Any:
    """A ``--set key=value`` of ``bolo models config``, as the type the setting takes."""
    from bolo.keepalive import parse_keep_alive
    from bolo.llama_args import check_tuning
    from bolo.stt_options import DECODE_SETTINGS
    from bolo.stt_options import check as check_decode_options

    if key in _INT_SETTINGS:
        value: Any = int(raw)
        if value < (1 if key == "num_parallel" else 0):
            raise ValueError(f"{key}: expected a number of at least {1 if key == 'num_parallel' else 0}")
    elif key in _LIST_SETTINGS:
        value = [x.strip() for x in raw.split(",") if x.strip()]
    elif key == "keep_alive":
        parse_keep_alive(raw)
        value = raw
    elif key == "quantization":
        return raw.strip().lower()
    elif key == "allow_remote_code":
        lowered = raw.strip().lower()
        if lowered not in ("true", "false", "1", "0", "yes", "no", "on", "off"):
            raise ValueError("allow_remote_code: expected true or false")
        return lowered in ("true", "1", "yes", "on")
    elif key in DECODE_SETTINGS:
        value = json.loads(raw) if key == "vad_parameters" else raw
        return check_decode_options({key: value})[key]
    elif key == "denoise":
        from bolo.denoise import parse_denoise
        from bolo.errors import BoloError

        try:
            parse_denoise(raw)
        except BoloError as exc:
            raise ValueError(exc.message) from exc
        value = raw.strip()
    elif key == "redact":
        from bolo.errors import BoloError
        from bolo.redact import parse_redact

        try:
            parse_redact(raw)
        except BoloError as exc:
            raise ValueError(exc.message) from exc
        value = raw.strip()
    elif key == "itn":
        from bolo.errors import BoloError
        from bolo.itn import parse_itn

        try:
            parse_itn(raw)
        except BoloError as exc:
            raise ValueError(exc.message) from exc
        value = raw.strip()
    elif key == "punctuation":
        from bolo.errors import BoloError
        from bolo.punctuation import parse_punctuation

        try:
            parse_punctuation(raw)
        except BoloError as exc:
            raise ValueError(exc.message) from exc
        value = raw.strip()
    else:
        value = raw.strip().lower() if key in ("device", "flash_attention", "kv_cache_type") else raw
    check_tuning({key: value})
    return value


def cmd_models(args: argparse.Namespace) -> int:
    """``bolo models config <id> [--set key=value ...] [--unset key ...] [--phonemizer X] [--clear]``: settings
    pinned for one model (the same as ``PUT /api/v1/models/{id}/settings``)."""
    from bolo.errors import BoloError

    core = _core(args)
    spec = core.manager.resolve(args.model)
    known = core.store.MODEL_SETTINGS
    try:
        values: dict[str, Any] = {}
        if args.clear:  # every pin goes (then --set and --phonemizer, if given, pin again)
            values.update(dict.fromkeys(core.store.model_settings(spec.id)))
        if args.phonemizer:
            core.components.validate_pin(spec, args.phonemizer)
            values["phonemizer"] = args.phonemizer
        for item in args.set or []:
            key, sep, raw = item.partition("=")
            key = key.strip().replace("-", "_")
            if not sep or key not in known:
                print(
                    f"error: --set expects key=value with key one of {', '.join(known)}; got {item!r}", file=sys.stderr
                )
                return 1
            if key == "phonemizer":
                core.components.validate_pin(spec, raw)
            values[key] = _model_setting(key, raw)
        for key in args.unset or []:
            key = key.strip().replace("-", "_")
            if key not in known:
                print(f"error: unknown model setting {key!r} (one of {', '.join(known)})", file=sys.stderr)
                return 1
            values[key] = None
        if values:
            core.store.set_model_settings(spec.id, values)
    except BoloError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        return 1
    print(json.dumps({"model": spec.id, "settings": core.store.model_settings(spec.id)}, indent=2))
    return 0


def _client_get(args: argparse.Namespace, path: str) -> Any:
    import httpx

    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    return httpx.get(f"{args.url.rstrip('/')}{path}", headers=headers, timeout=10.0)


def _gb_pair(used: int | None, total: int | None) -> str:
    if total is None:
        return "memory unknown"
    gb = 1024**3
    return f"{(used or 0) / gb:.1f}/{total / gb:.1f} GB"


def format_ps(doc: dict[str, Any], verbose: bool = False) -> str:
    """``bolo ps``: a header line for the machine, then Ollama's columns (MODEL, TASK, SIZE, PROCESSOR, DEVICE, GPU,
    UNTIL); ``verbose`` adds RUNTIME (what runs the model there: "Core ML (sherpa-onnx)", "Metal (MLX)"), ACTIVE (requests and sessions using the model), QUEUED (requests waiting for it),
    PARALLEL (``num_parallel``), REQUESTS, latency and real-time factor."""
    system = doc.get("system") or {}
    head = [f"cpu {system.get('cpu_percent', 0)}%", f"rss {_human(system.get('rss_bytes'))}"]
    if system.get("ram_total_bytes"):
        total, avail = system["ram_total_bytes"], system.get("ram_available_bytes") or 0
        head.append(f"ram {_gb_pair(total - avail, total)}")
    gpus = system.get("gpus") or []
    for g in gpus:
        label = g.get("name") or g.get("vendor") or "GPU"
        if g.get("unified"):
            mem = f"unified memory {_gb_pair(g.get('used_bytes'), g.get('total_bytes'))}"
        else:
            mem = f"vram {_gb_pair(g.get('used_bytes'), g.get('total_bytes'))}"
            if g.get("process_bytes") is not None:
                mem += f" (bolo {_human(g['process_bytes'])})"
            elif g.get("own_bytes") is not None:  # Windows under WDDM: bolo's own process, as DXGI says
                mem += f" (bolo process {_human(g['own_bytes'])})"
        util = f" {g['utilization']:.0f}% busy" if g.get("utilization") is not None else ""
        skipped = " (not used: gpus setting)" if g.get("allowed") is False else ""
        head.append(f"gpu{g.get('index', 0)} {label} {mem}{util}{skipped}")
    if not gpus:
        head.append("no GPU memory readings" if system.get("device", "cpu") != "cpu" else "device cpu")
    health = system.get("gpu_health") or {}
    if health.get("lost"):
        head.append("GPU LOST")
    rows = []
    for m in doc.get("models") or []:
        gpus = m.get("gpus") or (m.get("placement") or {}).get("gpus") or []
        proc = m.get("processor", "100% CPU")
        if m.get("degraded"):
            proc = "GPU LOST"  # still placed on the lost GPU: being moved to the CPU, or failing (fallback "fail")
        elif m.get("vram_source") == "plan" and "GPU" in proc:
            proc += " ?"  # placed on the GPU; how much memory it took could not be measured
        row = [
            m["name"], m.get("task", ""), _human(m.get("size")), proc,
            m.get("device", "cpu"), ",".join(str(g) for g in gpus) or "-", m.get("until", ""),
        ]  # fmt: skip
        if verbose:
            lat = (m.get("latency_ms") or {}).get("final") or (m.get("latency_ms") or {}).get("ttfa") or {}
            row += [
                (m.get("placement") or {}).get("runtime") or "-",
                str(m.get("active", 0)), str(m.get("queued", 0)), str(m.get("num_parallel", "-")),
                str(m.get("requests", 0)), f"{lat.get('p50', '-')}", f"{(m.get('rtf') or {}).get('p50', '-')}",
                f"{m.get('idle_s', 0)}s",
            ]  # fmt: skip
        rows.append(row)
    headers = ["MODEL", "TASK", "SIZE", "PROCESSOR", "DEVICE", "GPU", "UNTIL"]
    if verbose:
        headers += ["RUNTIME", "ACTIVE", "QUEUED", "PARALLEL", "REQUESTS", "P50 MS", "RTF P50", "IDLE"]
    lines = ["  ".join(head)]
    lines.append(_table(rows, headers) if rows else "no models loaded")
    if health.get("lost"):
        lines.append(health.get("notice") or "GPU LOST: reboot to recover; bolo is using the CPU")
        if health.get("moved_to_cpu"):
            lines.append("moved to the CPU: " + ", ".join(health["moved_to_cpu"]))
    if any(m.get("vram_source") == "plan" for m in doc.get("models") or []):
        lines.append(
            "? unknown VRAM: placed on the GPU, but its memory use could not be measured"
            " (the driver does not report it, as on Windows under WDDM)"
        )
    notices = [
        f"{m['name']}: {m['placement']['notice']}"
        for m in doc.get("models") or []
        if (m.get("placement") or {}).get("notice")
    ]
    lines += [f"note: {n}" for n in notices]  # always: they say where a model really runs
    for h in system.get("plugin_gpu_held") or []:
        amount = _human(h["reserved_bytes"]) if h.get("reserved_bytes") is not None else "an unknown amount"
        lines.append(
            f"note: {h.get('plugin')} holds {amount} of GPU memory (and its CUDA context) left by the failed load of "
            f"{h.get('model')}; it is given back when the plugin's other models unload"
        )
    return "\n".join(lines)


def _ps_from_stats(stats: dict[str, Any]) -> dict[str, Any]:
    """An older server has no /api/v1/ps: the same table from /api/v1/stats."""
    models = []
    for m in stats.get("models", []):
        if not m.get("loaded"):
            continue
        ttl = m.get("ttl_s")
        left = None if ttl is None or ttl < 0 else max(0.0, ttl - (m.get("idle_s") or 0))
        from bolo.keepalive import humanize_until

        models.append({
            "name": m["id"], "task": m["task"], "size": m["memory_bytes"], "processor": m.get("processor", "100% CPU"),
            "device": m.get("device", "cpu"), "until": humanize_until(left), "active": m["active"],
            "queued": (m.get("queue") or {}).get("depth", 0), "num_parallel": (m.get("queue") or {}).get("workers"),
            "requests": m["requests"], "latency_ms": m["latency_ms"], "rtf": m.get("rtf"), "idle_s": m.get("idle_s"),
        })  # fmt: skip
    return {"models": models, "system": stats.get("system") or {}}


def cmd_ps(args: argparse.Namespace) -> int:
    import httpx

    try:
        r = _client_get(args, "/api/v1/ps")
        if r.status_code == 404:
            doc = _ps_from_stats(_client_get(args, "/api/v1/stats").raise_for_status().json())
        else:
            doc = r.raise_for_status().json()
    except httpx.HTTPError as exc:
        print(f"could not reach a bolo server at {args.url}: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(doc, indent=2))
        return 0
    print(format_ps(doc, verbose=args.verbose))
    return 0


def _post(args: argparse.Namespace, path: str, body: dict[str, Any] | None = None) -> Any:
    import httpx

    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    return httpx.post(f"{args.url.rstrip('/')}{path}", headers=headers, json=body, timeout=None)


def cmd_load(args: argparse.Namespace) -> int:
    """``bolo load <model> [--keep-alive 10m]`` (also ``bolo run``): load into a running server now."""
    from urllib.parse import quote

    import httpx

    from bolo.keepalive import format_keep_alive, parse_keep_alive

    if args.keep_alive is not None:
        parse_keep_alive(args.keep_alive)  # a typo fails here, not after a long load
    body = {"keep_alive": args.keep_alive} if args.keep_alive is not None else None
    try:
        r = _post(args, f"/api/v1/models/{quote(args.model, safe='')}/load", body)
    except httpx.HTTPError as exc:
        print(f"could not reach a bolo server at {args.url}: {exc}", file=sys.stderr)
        return 1
    doc = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    if r.status_code >= 400:
        print(f"error: {(doc.get('error') or {}).get('message') or r.text}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(doc, indent=2))
        return 0
    if not doc.get("loaded"):
        print(f"{doc.get('id', args.model)} loaded and unloaded again (keep_alive 0)")
        return 0
    keep = format_keep_alive(doc.get("keep_alive_s"))
    print(
        f"{doc['id']}: {_human(doc.get('memory_bytes'))}, {doc.get('processor', '100% CPU')} on "
        f"{doc.get('device', 'cpu')}, loaded in {doc.get('load_ms', 0) / 1000:.1f} s, keep alive {keep}"
    )
    if doc.get("notice"):
        print(f"note: {doc['notice']}")
    for w in doc.get("warnings") or []:
        print(f"warning: {w.get('message', w) if isinstance(w, dict) else w}")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    """``bolo stop <model>``: unload now (a request still using it finishes first)."""
    from urllib.parse import quote

    import httpx

    status = 0
    for name in args.models:
        try:
            r = _post(args, f"/api/v1/models/{quote(name, safe='')}/unload")
        except httpx.HTTPError as exc:
            print(f"could not reach a bolo server at {args.url}: {exc}", file=sys.stderr)
            return 1
        doc = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.status_code >= 400:
            print(f"error: {(doc.get('error') or {}).get('message') or r.text}", file=sys.stderr)
            status = 1
        elif doc.get("unloaded") is False:
            print(f"{doc.get('id', name)} was not loaded")
        else:
            print(f"unloaded {doc.get('id', name)}")
    return status


# -- one-shot inference ---------------------------------------------------
def cmd_transcribe(args: argparse.Namespace) -> int:
    from bolo.audio import decode_audio
    from bolo.itn import parse_itn
    from bolo.obs.trace import Trace
    from bolo.punctuation import parse_punctuation
    from bolo.redact import parse_entities, parse_redact
    from bolo.text.formats import to_srt, to_vtt

    core = _core(args)
    path = Path(args.file)
    samples, rate = decode_audio(path.read_bytes(), filename=path.name)

    async def run() -> int:
        await core.start()
        try:
            trace = Trace("stt", "cli", "")
            t = await core.transcribe(
                samples, rate, model=args.model, language=args.language, trace=trace,
                task="translate" if args.translate or args.target_language else "transcribe", word_timestamps=args.format == "json",
                hotwords=args.hotwords, hotword_spelling=not args.no_hotword_spelling,
                punctuation=parse_punctuation(args.punctuation, "--punctuation"),
                itn=parse_itn(args.itn, "--itn"),
                target_language=args.target_language if args.translate or args.target_language else None,
                redact=parse_redact(args.redact, "--redact"),
                redact_entities=parse_entities(args.redact_entities, "--redact-entities"),
            )  # fmt: skip
            if args.format == "srt":
                print(to_srt(t.segments))
            elif args.format == "vtt":
                print(to_vtt(t.segments))
            elif args.format == "json":
                print(json.dumps({
                    "text": t.text, "language": t.language, "duration": round(t.duration, 3), "model": t.model,
                    "segments": [{"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text} for s in t.segments],
                    "words": [w.to_dict() for w in t.words],
                    **({"hotword_spelling": t.hotword_spelling} if t.hotword_spelling is not None else {}),
                    "timing": {"total_ms": trace.total_ms, "rtf": trace.rtf, "phases": [p.to_dict() for p in trace.phases]},
                }, indent=2, ensure_ascii=False))  # fmt: skip
            else:
                print(t.text)
            if args.verbose:
                print(
                    f"[{t.model}] {t.duration:.1f}s audio in {trace.total_ms:.0f} ms (RTF {trace.rtf:.3f})",
                    file=sys.stderr,
                )
            return 0
        finally:
            await core.stop()

    return asyncio.run(run())


def cmd_align(args: argparse.Namespace) -> int:
    """``bolo align speech.wav "the text"``: each word of the text with when it is spoken (forced alignment)."""
    from bolo.audio import decode_audio
    from bolo.engines.base import Segment
    from bolo.obs.trace import Trace
    from bolo.text.formats import to_vtt

    core = _core(args)
    path = Path(args.file)
    samples, rate = decode_audio(path.read_bytes(), filename=path.name)
    text = sys.stdin.read() if args.text == "-" else args.text
    if args.text.startswith("@"):
        text = Path(args.text[1:]).read_text(encoding="utf-8")

    async def run() -> int:
        await core.start()
        try:
            trace = Trace("align", "cli", "")
            result = await core.align(samples, rate, text, language=args.language, model=args.model, trace=trace)
            words = [{"word": w.word, "start": round(w.start, 3), "end": round(w.end, 3), "score": w.score}
                     for w in result.words]  # fmt: skip
            if args.format == "json":
                print(json.dumps({"model": result.model, "duration": round(result.duration, 3), "words": words},
                                 indent=2, ensure_ascii=False))  # fmt: skip
            elif args.format == "vtt":
                print(to_vtt([Segment(w.start, w.end, w.word) for w in result.words]))
            else:
                for w in words:
                    print(f"{w['start']:8.3f} {w['end']:8.3f}  {w['word']}")
            return 0
        except BoloError as exc:
            print(f"error: {exc.message}", file=sys.stderr)
            return 1
        finally:
            await core.stop()

    return asyncio.run(run())


def cmd_denoise(args: argparse.Namespace) -> int:
    """``bolo denoise in.wav -o out.wav``: the recording with its background noise removed."""
    from bolo.audio import decode_audio
    from bolo.audio.encode import encode_audio
    from bolo.denoise import enhance, mix
    from bolo.obs.trace import Trace

    core = _core(args)
    path, out = Path(args.file), Path(args.output)
    samples, rate = decode_audio(path.read_bytes(), filename=path.name)
    fmt = args.format or (out.suffix.lstrip(".").lower() or "wav")
    if not 0.0 < args.strength <= 1.0:
        print("error: --strength must be above 0 and at most 1", file=sys.stderr)
        return 2

    async def run() -> int:
        await core.start()
        try:
            spec = core.resolve(args.model, "denoise")
            trace = Trace("denoise", "cli", spec.id)
            with trace.phase("denoise"):
                enhanced, native = await enhance(core, samples, rate, spec.id, trace)
            out.write_bytes(encode_audio(mix(samples, enhanced, args.strength), rate, fmt, args.sample_rate))
            seconds = len(samples) / rate if rate else 0.0
            print(f"wrote {out} ({seconds:.1f}s, {fmt}) with {spec.id} ({native} Hz)")
            return 0
        finally:
            await core.stop()

    return asyncio.run(run())


def cmd_classify(args: argparse.Namespace) -> int:
    """``bolo tags FILE`` / ``bolo emotion FILE``: sound-event tags or speech emotion of a recording."""
    from bolo.audio import decode_audio
    from bolo.classify import classify, emotion_body, tags_body
    from bolo.obs.trace import Trace

    task = "audio-tagging" if args.command == "tags" else "emotion"
    core = _core(args)
    path = Path(args.file)
    samples, rate = decode_audio(path.read_bytes(), filename=path.name)

    async def run() -> int:
        await core.start()
        try:
            spec = core.resolve(args.model, task)
            result = await classify(core, samples, rate, spec.id, task, Trace(task, "cli", spec.id), args.window)
            if task == "audio-tagging":
                body = tags_body(result, args.top_k or 10, args.threshold, None)
            else:
                body = emotion_body(result, args.top_k or 1000)
            if args.json:
                print(json.dumps(body, indent=2, ensure_ascii=False))
                return 0

            def line(scores: list[dict[str, Any]]) -> str:
                return ", ".join(f"{t['label']} {t['score']:.2f}" for t in scores) or "-"

            key = "tags" if task == "audio-tagging" else "emotions"
            print(f"{spec.id}: {line(body[key])}")
            for seg in body.get("segments", []):
                print(f"  {seg['start']:7.2f}-{seg['end']:7.2f}  {line(seg[key])}")
            return 0
        finally:
            await core.stop()

    return asyncio.run(run())


def cmd_intent(args: argparse.Namespace) -> int:
    """``bolo intent FILE``: the speaker's intent and its slots, straight from the audio."""
    from bolo.audio import decode_audio
    from bolo.intent import body, understand
    from bolo.obs.trace import Trace

    path = Path(args.file)
    samples, rate = decode_audio(path.read_bytes(), filename=path.name)
    core = _core(args)

    async def run() -> int:
        await core.start()
        try:
            spec = core.resolve(args.model, "intent")
            result, duration = await understand(core, samples, rate, spec.id, Trace("intent", "cli", spec.id))
            out = body(result, spec.id, duration)
            if args.json:
                print(json.dumps(out, indent=2, ensure_ascii=False))
                return 0
            print(f"{spec.id}: {out['intent'] or '(not understood)'}")
            if out["scenario"] or out["action"]:
                print(f"  scenario {out['scenario'] or '-'}, action {out['action'] or '-'}")
            for slot in out["slots"]:
                print(f"  {slot['type']}: {slot['value']}")
            if not out["intent"]:
                print(f"  model output: {out['text']}")
            return 0
        finally:
            await core.stop()

    return asyncio.run(run())


def cmd_decide(args: argparse.Namespace) -> int:
    """``bolo decide [FILE] --questions JSON | --ask QUESTION``: typed answers about a recording and/or a text."""
    from bolo.audio import decode_audio
    from bolo.decide import body, decide, parse_questions
    from bolo.errors import InvalidRequest
    from bolo.obs.trace import Trace

    raw: dict[str, Any] = {}
    if args.questions:
        text = args.questions
        if text.startswith("@"):
            text = Path(text[1:]).read_text(encoding="utf-8")
        loaded = json.loads(text)
        if not isinstance(loaded, dict):
            raise InvalidRequest("--questions must be a JSON object that maps an id to a question")
        raw.update(loaded)
    for i, question in enumerate(args.ask or [], 1):
        raw[f"q{i}"] = {"type": "yes_no", "question": question}
    questions = parse_questions(raw)
    samples, rate = (None, None)
    if args.file:
        path = Path(args.file)
        samples, rate = decode_audio(path.read_bytes(), filename=path.name)
    state = args.text
    if state and state.startswith("@"):
        state = Path(state[1:]).read_text(encoding="utf-8")
    core = _core(args)

    async def run() -> int:
        await core.start()
        try:
            spec = core.resolve(args.model, "decision")
            result = await decide(core, spec.id, state, samples, rate, questions, Trace("decision", "cli", spec.id))
            out = body(result)
            if args.json:
                print(json.dumps(out, indent=2, ensure_ascii=False))
                return 0
            print(spec.id)
            for qid, a in out["answers"].items():
                ask = questions[qid]["instructions"]
                if a["type"] == "yes_no":
                    said = f"{'yes' if a['answer'] else 'no'} (p(yes) {a['probability']:.2f})"
                elif a["type"] == "choice":
                    said = f"{a['answer']} ({a['probabilities'].get(a['answer'], 0):.2f})"
                else:
                    said = f"{a['label']} (level {a['score']:.2f} of 0-{len(a['probabilities']) - 1})"
                print(f"  {qid}: {ask} -> {said}")
            return 0
        finally:
            await core.stop()

    return asyncio.run(run())


def _class_line(scores: list[dict[str, Any]]) -> str:
    return (
        ", ".join(
            f"{t['label']} {t['score']:.2f}" + (f" (sim {t['similarity']:.2f})" if "similarity" in t else "")
            for t in scores
        )
        or "-"
    )


def cmd_zero_shot(args: argparse.Namespace) -> int:
    """``bolo classify FILE --labels "a dog barking,hold music"`` (zero-shot, CLAP) or ``bolo classify FILE
    --classifier NAME`` (a classifier trained with ``bolo classifier train``)."""
    from bolo.audio import decode_audio
    from bolo.classifiers import TASK, body, classify_request, parse_labels
    from bolo.obs.trace import Trace

    core = _core(args)
    path = Path(args.file)
    samples, rate = decode_audio(path.read_bytes(), filename=path.name)
    labels = parse_labels(list(args.labels or []))

    async def run() -> int:
        await core.start()
        try:
            result = await classify_request(
                core, samples, rate, Trace(TASK, "cli", args.classifier or args.model or ""), model=args.model,
                classifier=args.classifier, labels=labels, prompt=args.prompt, window=args.window, hop=args.hop,
            )  # fmt: skip
            out = body(result, args.top_k)
            if args.json:
                print(json.dumps(out, indent=2, ensure_ascii=False))
                return 0
            who = f"{result.classifier} (on {result.model})" if result.classifier else result.model
            print(f"{who}: {_class_line(out['scores'])}")
            for seg in out.get("segments", []):
                print(f"  {seg['start']:7.2f}-{seg['end']:7.2f}  {_class_line(seg['scores'])}")
            return 0
        finally:
            await core.stop()

    return asyncio.run(run())


_AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac", ".webm", ".aiff", ".aif", ".mka")


def _examples(spec: str) -> tuple[str, list[Path]]:
    """``LABEL=PATH``: the audio files of a folder (searched through) or one file."""
    label, sep, where = spec.partition("=")
    if not sep or not label.strip() or not where.strip():
        raise ValueError(f"--class {spec!r}: write LABEL=FOLDER (or LABEL=FILE)")
    root = Path(where.strip()).expanduser()
    if root.is_dir():
        files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _AUDIO_SUFFIXES)
    elif root.is_file():
        files = [root]
    else:
        raise ValueError(f"--class {spec!r}: {root} does not exist")
    if not files:
        raise ValueError(f"--class {spec!r}: no audio files in {root}")
    return label.strip(), files


def cmd_classifier(args: argparse.Namespace) -> int:
    """``bolo classifier train NAME --class LABEL=FOLDER ...``, ``list``, ``show NAME``, ``rm NAME``: classifiers
    trained on an encoder's embeddings from your own labelled clips, kept as local models."""
    from bolo import classifiers

    core = _core(args)
    action = "list" if args.action == "ls" else args.action
    if action in ("list", "show"):
        if action == "list":
            items = classifiers.list_classifiers(core)
        else:
            if not args.name:
                print("usage: bolo classifier show NAME", file=sys.stderr)
                return 2
            items = [classifiers.describe(core, args.name)]
        if args.json:
            print(json.dumps(items if action == "list" else items[0], indent=2, ensure_ascii=False))
            return 0
        if not items:
            print("no trained classifiers (bolo classifier train NAME --class LABEL=FOLDER --class LABEL=FOLDER)")
            return 0
        rows = [
            [
                c["id"], ", ".join(f"{k} ({v})" for k, v in c["examples"].items()), c["encoder"], c["head"],
                f"{c['cross_validation']['accuracy']:.0%}" if c.get("cross_validation") else "-",
            ]
            for c in items
        ]  # fmt: skip
        print(_table(rows, ["ID", "CLASSES (EXAMPLES)", "ENCODER", "HEAD", "CV ACCURACY"]))
        for c in items:
            for w in c.get("warnings") or []:
                print(f"warning: {c['id']}: {w}")
        return 0
    if not args.name:
        print(f"usage: bolo classifier {action} NAME", file=sys.stderr)
        return 2
    if action == "rm":

        async def remove() -> int:
            await core.start()
            try:
                await classifiers.delete(core, args.name)
            finally:
                await core.stop()
            print(f"removed classifier {args.name}")
            return 0

        return asyncio.run(remove())
    from bolo.audio import decode_audio

    try:
        groups = [_examples(spec) for spec in args.classes or []]
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if len(groups) < 2:
        print("error: give at least two classes: --class LABEL=FOLDER --class LABEL=FOLDER", file=sys.stderr)
        return 2
    examples = []
    for label, files in groups:
        for f in files:
            samples, rate = decode_audio(f.read_bytes(), filename=f.name)
            examples.append((label, samples, rate))

    async def run() -> int:
        await core.start()
        try:
            out = await classifiers.train(
                core, args.name, examples, encoder=args.encoder, kind=args.head, replace=args.replace
            )
        finally:
            await core.stop()
        if args.json:
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return 0
        cv = out.get("cross_validation")
        counts = ", ".join(f"{k} {v}" for k, v in out["examples"].items())
        print(f"trained classifier {out['id']} on {out['encoder']} embeddings ({counts} examples, {out['head']} head)")
        if cv:
            print(f"cross-validated accuracy: {cv['accuracy']:.1%} ({cv['folds']} folds); per class: "
                  + ", ".join(f"{k} {v:.0%}" for k, v in cv["per_class"].items()))  # fmt: skip
        for w in out["warnings"]:
            print(f"warning: {w}")
        print(f"use it: bolo classify FILE --classifier {out['id']}")
        return 0

    return asyncio.run(run())


def cmd_speakers(args: argparse.Namespace) -> int:
    """``bolo speakers list | enrol NAME FILE... | verify SPEAKER FILE | identify FILE | rm SPEAKER``."""
    from bolo import speakers
    from bolo.audio import decode_audio
    from bolo.voices import now_iso

    core = _core(args)
    action = args.action
    rest = list(args.args)

    def read(name: str) -> tuple[Any, int]:
        return decode_audio(Path(name).read_bytes(), filename=name)

    async def run() -> int:
        await core.start()
        try:
            model = speakers.embedder_id(core, args.model)
            if action == "list":
                for spk in core.speakers.all():
                    d = spk.to_dict()
                    print(f"{d['id']}  {d['name']}  ({len(d['clips'])} recordings, {d['seconds']:.1f} s)")
                threshold, calibrated = speakers.threshold_for(model)
                print(f"embedder {model}, threshold {threshold:g}" + ("" if calibrated else " (not measured)"))
            elif action == "enrol":
                if len(rest) < 2:
                    print("usage: bolo speakers enrol NAME FILE [FILE ...]", file=sys.stderr)
                    return 2
                clips = [speakers.prepare_clip(*read(f)) for f in rest[1:]]
                now = now_iso()
                spk = core.speakers.create(rest[0], None, None, now)
                for clip in clips:
                    core.speakers.add_clip(spk, clip, now)
                await speakers.voiceprint(core, core.speakers.get(spk.id), model)
                print(f"enrolled {spk.id} ({len(clips)} recordings)")
            elif action == "verify":
                if len(rest) != 2:
                    print("usage: bolo speakers verify SPEAKER FILE", file=sys.stderr)
                    return 2
                body = await speakers.verify(core, *read(rest[1]), core.speakers.find(rest[0]), model, args.threshold)
                verdict = "same speaker" if body["match"] else "not the same speaker"
                print(f"{verdict}: similarity {body['similarity']:.3f} (threshold {body['threshold']:g}, {model})")
                return 0 if body["match"] else 1
            elif action == "identify":
                if len(rest) != 1:
                    print("usage: bolo speakers identify FILE", file=sys.stderr)
                    return 2
                body = await speakers.identify(core, *read(rest[0]), core.speakers.all(), model, args.threshold)
                best = body["speaker"]
                print(f"{best['name']} ({best['id']})" if best else "nobody enrolled")
                for c in body["candidates"]:
                    print(f"  {c['similarity']:.3f}  {c['name']} ({c['id']})")
            elif action == "rm":
                for ref in rest:
                    spk = core.speakers.find(ref)
                    core.speakers.delete(spk.id)
                    print(f"deleted {spk.id}")
            return 0
        except BoloError as exc:
            print(f"error: {exc.message}", file=sys.stderr)
            return 1
        finally:
            await core.stop()

    return asyncio.run(run())


def cmd_wake(args: argparse.Namespace) -> int:
    """``bolo wake FILE``: the wake words or keywords a recording holds, and when."""
    from bolo.audio import decode_audio
    from bolo.audio.resample import resample
    from bolo.wake import SR, WakeModel, detect, parse_keywords, wake_body

    core = _core(args)
    path = Path(args.file)
    samples, rate = decode_audio(path.read_bytes(), filename=path.name)
    if rate != SR:
        samples = resample(samples, rate, SR)
    keywords = parse_keywords(args.keyword or None)

    async def run() -> int:
        await core.start()
        try:
            spec = core.resolve(args.model, "wake-word")
            async with core.manager.use(spec.id) as entry:
                model = entry.model
                assert isinstance(model, WakeModel)
                if keywords and not model.custom_keywords:
                    print(f"error: {spec.id} hears {', '.join(model.default_keywords)} only", file=sys.stderr)
                    return 2
                found = await asyncio.to_thread(detect, model, samples, keywords, args.threshold)
                body = wake_body(spec.id, model, keywords or model.default_keywords, found, len(samples) / SR)
            if args.json:
                print(json.dumps(body, indent=2, ensure_ascii=False))
                return 0
            print(f"{spec.id}: listening for {', '.join(body['keywords'])}")
            for d in body["detections"]:
                score = f"  ({d['score']:.2f})" if d.get("score") is not None else ""
                print(f"  {d['time']:7.2f}s  {d['keyword']}{score}")
            if not body["detections"]:
                print("  nothing heard")
            return 0
        finally:
            await core.stop()

    return asyncio.run(run())


def cmd_speak(args: argparse.Namespace) -> int:
    from bolo.audio.encode import encode_audio
    from bolo.obs.trace import Trace

    core = _core(args)
    text = args.text if args.text != "-" else sys.stdin.read()
    out = Path(args.output)
    fmt = args.format or (out.suffix.lstrip(".").lower() or "wav")

    async def run() -> int:
        await core.start()
        try:
            trace = Trace("tts", "cli", "")
            parts = []
            rate = 0
            try:
                async for chunk in core.synthesize(
                    text, model=args.model, voice=args.voice, speed=args.speed, trace=trace,
                    romanised=args.romanised, detect_language=True, instructions=args.instructions,
                    watermark=args.watermark,
                ):  # fmt: skip
                    trace.mark_ttfa()
                    parts.append(chunk.samples)
                    rate = chunk.sample_rate
            finally:
                core.complete_tts(trace)
            import numpy as np

            audio = np.concatenate(parts)
            out.write_bytes(encode_audio(audio, rate, fmt, args.sample_rate))
            from bolo.core import language_header

            chosen = language_header(trace)
            print(f"wrote {out} ({len(audio) / rate:.1f}s, {fmt})" + (f"; language: {chosen}" if chosen else ""))
            mark = trace.extra.get("watermark")
            if isinstance(mark, dict):
                if mark.get("applied"):
                    print(f"watermarked with {mark.get('model')}", file=sys.stderr)
                else:
                    print(f"warning: not watermarked: {mark.get('model')}: {mark.get('reason')}", file=sys.stderr)
            followed = str(trace.extra.get("instructions") or "")
            if followed == "ignored":
                print(f"note: {trace.model} does not follow instructions; they were ignored", file=sys.stderr)
            elif followed.startswith("ignored; "):
                print(f"note: instructions ignored: {followed[len('ignored; ') :]}", file=sys.stderr)
            elif followed.startswith("applied; "):
                print(f"note: instructions {followed[len('applied; ') :]}", file=sys.stderr)
            if args.verbose:
                print(
                    f"[{trace.model}] first audio after {trace.ttfa_ms:.0f} ms, total {trace.total_ms:.0f} ms, RTF {trace.rtf:.3f}",
                    file=sys.stderr,
                )
            return 0
        finally:
            await core.stop()

    return asyncio.run(run())


def cmd_dialogue(args: argparse.Namespace) -> int:
    from bolo.audio.encode import encode_audio
    from bolo.dialogue import parse_script, speak_dialogue
    from bolo.obs.trace import Trace

    core = _core(args)
    script = sys.stdin.read() if args.script == "-" else Path(args.script).read_text(encoding="utf-8")
    voices: dict[str, str] = {}
    for item in args.voice or []:
        name, sep, voice = item.partition("=")
        if not sep or not name.strip() or not voice.strip():
            print(f"error: --voice takes NAME=VOICE, not {item!r}", file=sys.stderr)
            return 2
        voices[name.strip()] = voice.strip()
    out = Path(args.output)
    fmt = args.format or (out.suffix.lstrip(".").lower() or "wav")

    async def run() -> int:
        await core.start()
        try:
            trace = Trace("tts", "cli", "")
            result = await speak_dialogue(
                core, parse_script(script), voices, model=args.model, mode=args.mode, pause_ms=args.pause_ms,
                instructions=args.instructions, trace=trace, watermark=args.watermark,
            )  # fmt: skip
            trace.audio_seconds = len(result.samples) / result.sample_rate
            core.complete_tts(trace)
            out.write_bytes(encode_audio(result.samples, result.sample_rate, fmt, args.sample_rate))
            how = "in one take" if result.mode == "native" else "turn by turn"
            print(
                f"wrote {out} ({trace.audio_seconds:.1f}s, {fmt}); {result.model}, {how}, "
                f"speakers: {', '.join(result.speakers)}"
            )
            return 0
        finally:
            await core.stop()

    return asyncio.run(run())


def cmd_convert(args: argparse.Namespace) -> int:
    import json as _json

    from bolo.audio.decode import decode_audio
    from bolo.audio.encode import encode_audio
    from bolo.obs.trace import Trace
    from bolo.voice_conversion import convert_voice

    core = _core(args)
    samples, rate = decode_audio(Path(args.input).read_bytes())
    reference = Path(args.reference).read_bytes() if args.reference else None
    options = _json.loads(args.options) if args.options else {}
    out = Path(args.output)
    fmt = args.format or (out.suffix.lstrip(".").lower() or "wav")

    async def run() -> int:
        await core.start()
        try:
            trace = Trace("voice-conversion", "cli", "")
            result = await convert_voice(
                core, samples, rate, model=args.model, voice=args.voice, reference=reference, options=options,
                trace=trace, watermark=args.watermark,
            )  # fmt: skip
            trace.finish("ok")
            core.traces.record(trace)
            out.write_bytes(encode_audio(result.samples, result.sample_rate, fmt, args.sample_rate))
            target = ", ".join(f"{k}={v}" for k, v in result.target.items())
            seconds = len(result.samples) / result.sample_rate
            print(f"wrote {out} ({seconds:.1f}s, {fmt}); {result.model}, target {target}")
            mark = trace.extra.get("watermark")
            if isinstance(mark, dict):
                if mark.get("applied"):
                    print(f"watermarked with {mark.get('model')}", file=sys.stderr)
                else:
                    print(f"warning: not watermarked: {mark.get('model')}: {mark.get('reason')}", file=sys.stderr)
            if args.verbose and trace.total_ms is not None:
                print(f"[{result.model}] {trace.total_ms:.0f} ms for {trace.audio_seconds:.1f} s", file=sys.stderr)
            return 0
        finally:
            await core.stop()

    return asyncio.run(run())


def cmd_bench(args: argparse.Namespace) -> int:
    from bolo.bench import run_bench

    core = _core(args)
    levels = [int(x) for x in args.concurrency.split(",") if x.strip()]

    async def run() -> dict[str, Any]:
        await core.start()
        try:
            return await run_bench(
                core, kind=args.kind, model=args.model, concurrency=levels, duration_s=args.duration,
                sample=args.sample, mode=args.mode, voice=args.voice,
            )  # fmt: skip
        finally:
            await core.stop()

    result = asyncio.run(run())
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(
        f"{result['kind']} {result['model']}  sample={result['sample']}  mode={result['mode']}  {result['duration_s']}s per level"
    )

    def q(d: dict[str, float] | None, key: str) -> str:
        return f"{d[key]:.0f}" if d else "-"

    rows = []
    for p in result["points"]:
        rtf = p["rtf"]
        rows.append([
            str(p["concurrency"]), str(p["ok"]), str(p["errors"]),
            q(p["first_partial_ms"], "p50"), q(p["first_partial_ms"], "p95"), q(p["final_ms"], "p50"), q(p["final_ms"], "p95"),
            q(p["ttfa_ms"], "p50"), q(p["ttfa_ms"], "p95"), f"{rtf['p50']:.3f}" if rtf else "-",
            f"{p['throughput_x_realtime']:.1f}", str(p.get("mean_batch", "-")),
        ])  # fmt: skip
    sim = result.get("speaker_similarity")
    if isinstance(sim, dict):
        if sim.get("similarity") is not None:
            print(
                f"speaker similarity {sim['similarity']:.3f} ({sim.get('verdict')}) against {sim.get('reference')}, "
                f"by {sim.get('embedding_model')}"
            )
        else:
            print(f"speaker similarity: not measured ({sim.get('note')})")
    print(
        _table(
            rows,
            [
                "CONC",
                "OK",
                "ERR",
                "PARTIAL P50",
                "P95",
                "FINAL P50",
                "P95",
                "TTFA P50",
                "P95",
                "RTF P50",
                "X REALTIME",
                "BATCH",
            ],
        )
    )
    return 0


def cmd_voices(args: argparse.Namespace) -> int:
    """``bolo voices list|add|show|rm|export|import|score``: the saved voices in the data directory (a running
    server sees changes at once: it reads the same folder)."""
    import getpass
    import socket

    from bolo.audio import decode_audio
    from bolo.voices import clean_reference, store_for

    settings = _settings(args)
    store = store_for(Path(settings.data_dir))
    who = {"auth": "cli", "name": getpass.getuser(), "client": socket.gethostname()}
    action = "list" if args.action == "ls" else args.action
    if action == "list":
        voices = store.all()
        if args.json:
            print(json.dumps([v.to_dict() for v in voices], indent=2, ensure_ascii=False))
            return 0
        if not voices:
            print("no saved voices (bolo voices add <name> <file> --consent self|permission)")
            return 0
        rows = [
            [
                v.id, v.name, v.language or "-", f"{v.meta.get('reference', {}).get('duration_s', 0):.1f}s",
                str((v.meta.get("consent") or {}).get("basis", "-")), v.default_model or "-",
                _ago(v.meta.get("created_at")),
            ]
            for v in voices
        ]  # fmt: skip
        print(_table(rows, ["ID", "NAME", "LANGUAGE", "REFERENCE", "CONSENT", "DEFAULT MODEL", "CREATED"]))
        return 0
    if action == "add":
        if not args.name or not args.files:
            print("usage: bolo voices add <name> <file> [<file> ...] --consent self|permission", file=sys.stderr)
            return 2
        if not args.consent:
            print(
                "error: creating a voice needs explicit consent: --consent self (this is my voice) or --consent "
                "permission (I have the speaker's permission)",
                file=sys.stderr,
            )
            return 2
        clips = [decode_audio(Path(f).read_bytes(), filename=Path(f).name) for f in args.files]
        cleaned = clean_reference(clips)
        default_model = None
        if args.default_model:
            from bolo.catalog import Catalog

            spec = Catalog.load(Path(settings.data_dir)).resolve(args.default_model)
            if spec is None or "voice-cloning" not in spec.features:
                print(f"error: '{args.default_model}' is not a model that clones voices", file=sys.stderr)
                return 1
            default_model = spec.id
        voice = store.create(
            name=args.name, cleaned=cleaned, consent=args.consent, created_by=who, voice_id=args.id,
            transcript=args.transcript, language=args.language, description=args.description,
            default_model=default_model, source="cli",
        )  # fmt: skip
        ref = voice.meta.get("reference", {})
        print(f"saved voice {voice.id} ({ref.get('duration_s')} s of reference, consent: {args.consent})")
        for w in voice.meta.get("warnings") or []:
            print(f"warning: {w}")
        print(f'use it: {{"model": "<a model that clones voices>", "voice": "{voice.id}", "input": "..."}}')
        return 0
    if action in ("show", "rm", "score") and not args.name:
        print(f"usage: bolo voices {action} <id>", file=sys.stderr)
        return 2
    if action == "show":
        print(json.dumps(store.get(args.name).to_dict(), indent=2, ensure_ascii=False))
        return 0
    if action == "rm":
        store.delete(args.name)
        print(f"removed voice {args.name}")
        return 0
    if action == "export":
        ids = ([args.name] if args.name else []) + list(args.files or [])
        out = Path(args.output or "bolo-voices.zip")
        out.write_bytes(store.export_zip(ids or None))
        print(f"wrote {out}")
        return 0
    if action == "import":
        if not args.name:
            print("usage: bolo voices import <file.zip> [--consent ...] [--replace]", file=sys.stderr)
            return 2
        added = store.import_zip(Path(args.name).read_bytes(), imported_by=who, consent=args.consent,
                                 replace=args.replace)  # fmt: skip
        print(f"imported {len(added)} voice(s): {', '.join(added) or '-'}")
        return 0
    # score: speak a test sentence with a model, in process, and compare speakers
    from bolo import similarity

    core = _core(args)

    async def run() -> dict[str, Any]:
        await core.start()
        try:
            return await similarity.score_voice(core, args.name, args.model, args.text)
        finally:
            await core.stop()

    result = asyncio.run(run())
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(
            f"{result['voice']} with {result['model']}: speaker similarity {result['similarity']:.3f} "
            f"({result['verdict']}; {result['embedding_model']}), RTF {result['rtf']}, first audio "
            f"{result['ttfa_ms']} ms"
        )
    store.record_score(args.name, result["model"], {k: v for k, v in result.items() if k not in ("voice", "text")})
    return 0


def cmd_torch(args: argparse.Namespace) -> int:
    """``bolo torch [status]`` and ``bolo torch use cuda|rocm|xpu|cpu [--dry-run] [--latest]``: the PyTorch build of
    every bolo-torch environment, and a GPU build in one step (bolo.torch_envs). With a server running at --url the
    server does it (it stops the plugin first); otherwise this command does."""
    from bolo import torch_envs

    settings = _settings(args)
    target = getattr(args, "target", None)
    if args.action == "use" and target not in torch_envs.TARGETS:
        print(f"error: name the build: bolo torch use {'|'.join(torch_envs.TARGETS)}", file=sys.stderr)
        return 1
    commands = torch_envs.plugin_commands(settings.plugins, settings.plugin_entry_points)
    envs = torch_envs.discover(commands)
    gpu = torch_envs.detect_gpu()
    where = f"{gpu.vendor} {gpu.name or ''}".strip() if gpu.vendor else "none found"
    version = (
        f", {'CUDA' if gpu.vendor == 'nvidia' else 'ROCm'} {gpu.version[0]}.{gpu.version[1]}" if gpu.version else ""
    )
    print(f"GPU: {where}{version}")
    if not envs:
        print("no environment with the bolo-torch plugin (pip install bolo-torch, or the plugins setting)")
        return 0 if args.action == "status" else 1
    for env in envs:
        info = env.to_dict(gpu)
        print(f"{', '.join(env.plugins)}: {env.python}: torch {env.torch or '-'} ({info['label']})")
    if args.action == "status":
        for line in torch_envs.doctor_lines(envs, gpu):
            print(f"  WARNING: {line}")
        return 0
    assert target is not None
    if not args.dry_run:
        r = _server(args, "POST", f"/api/v1/components/torch-{target}/install", {})
        if r is not None and r.status_code == 202:
            print(f"the server at {args.url} is installing it (it stops the plugin first)")
            return _follow_job(args, r.json()["job_id"])
        if r is not None and r.status_code not in (404, 405):
            print(f"error: {_error_of(r)}", file=sys.stderr)
            return 1
    plans = [torch_envs.plan(env, target, gpu, latest=args.latest) for env in envs]
    for p in plans:
        name = ", ".join(p.env.plugins)
        if p.error:
            print(f"{name}: cannot: {p.error}")
        elif p.done:
            print(f"{name}: nothing to do ({'; '.join(p.notes)})")
        else:
            print(f"{name}: " + " ".join(f'"{c}"' if " " in c else c for c in p.command()))
            for note in p.notes:
                print(f"  note: {note}")
    if args.dry_run:
        return 0 if all(p.error is None for p in plans) else 1
    results = torch_envs.apply(plans, progress=lambda f, what: print(f"  {what}", file=sys.stderr))
    for r in results:
        print(f"{', '.join(r['plugins'])}: {'ok' if r['ok'] else 'FAILED'}: {r['detail']}")
    return 0 if all(r["ok"] for r in results) else 1


def _follow_job(args: argparse.Namespace, job_id: str) -> int:
    """Print a server job's progress until it ends."""
    import time

    last = None
    while True:
        r = _server(args, "GET", f"/api/v1/jobs/{job_id}")
        if r is None or r.status_code != 200:
            print("error: lost the server while it was installing", file=sys.stderr)
            return 1
        job = r.json()
        state = (job.get("state"), round(float(job.get("progress") or 0) * 100))
        if state != last:
            print(f"  {state[0]} {state[1]}%", file=sys.stderr)
            last = state
        if job.get("state") in ("done", "error", "cancelled"):
            if job.get("state") != "done":
                print(f"error: {job.get('error')}", file=sys.stderr)
                return 1
            return 0
        time.sleep(1.0)


def torch_envs_requirement(torch_version: str | None) -> str | None:
    from bolo import torch_envs

    return torch_envs.triton_windows_requirement(torch_version)


def cmd_check(args: argparse.Namespace) -> int:
    """``bolo check <model> [--tiny] [--json]``: whether a model would run, without downloading its weights
    (bolo.check). ``--all`` checks every entry ``--tiny`` can build. Exit 1 when any check failed."""
    from bolo import check

    core = _core(args)
    if args.all:
        specs = [s for s in core.catalog.all() if check.supports_tiny(s) and s.status != "pending"]
    elif args.model:
        found = core.catalog.resolve(args.model)
        if found is None:
            print(f"error: no model '{args.model}' in the catalog", file=sys.stderr)
            return 1
        specs = [found]
    else:
        print("error: name a model (or --all)", file=sys.stderr)
        return 1
    reports = []
    for spec in specs:
        report = check.run_check(
            core, spec, tiny=args.tiny, install=args.install, allow_remote_code=args.allow_remote_code
        )
        reports.append(report)
        if not args.json:
            print(f"{spec.id}: {'ok' if report['ok'] else 'FAILED'}")
            for s in report["steps"]:
                print(f"  [{s['status']:<4}] {s['name']}: {s['detail']}")
    if args.json:
        print(json.dumps(reports if args.all else reports[0], indent=1))
    return 0 if all(r["ok"] for r in reports) else 1


def cmd_components(args: argparse.Namespace) -> int:
    from bolo.components import TORCH_COMPONENTS, TORCH_PREFIX, TRITON

    if getattr(args, "action", None) == "install" and args.component == TRITON:
        r = _server(args, "POST", f"/api/v1/components/{TRITON}/install", {})
        if r is not None and r.status_code == 202:
            print(f"the server at {args.url} is installing it")
            return _follow_job(args, r.json()["job_id"])
        manager = _core(args).components
        targets = manager.triton_targets()
        for t in targets:
            need = torch_envs_requirement(t["torch"])
            state = "installed" if t["triton"] else f"missing ({need or 'no series known for this torch'})"
            print(f"{t['name']}: {t['python']}: torch {t['torch']}, Triton {state}")
        if not targets:
            print("no environment with a CUDA build of torch (bolo torch use cuda, bolo components install moshi)")
            return 1
        if getattr(args, "dry_run", False):
            return 0
        problems = manager.install_triton_blocking()
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        if not problems:
            print("installed; the next start of a PyTorch model compiles its kernels (a few minutes)")
        return 1 if problems else 0
    if getattr(args, "action", None) == "install" and args.component in TORCH_COMPONENTS:
        args.target, args.action = args.component[len(TORCH_PREFIX) :], "use"
        args.dry_run = getattr(args, "dry_run", False)
        args.latest = False
        return cmd_torch(args)
    core = _core(args)
    manager = core.components
    if args.action == "list":
        for c in manager.status():
            build = f", {c['flavour']} build" if c.get("flavour") else ""
            state = f"installed ({c['source']}, {c['version']}{build})" if c["installed"] else "not installed"
            need = (
                f"built in, not needed (used by {c.get('used_by_count') or 0} catalog models)"
                if c.get("built_in")
                else f"needed by {c['required_by_count']} catalog models"
            )
            print(f"{c['id']:<12} {state:<40} {c['license']:<18} {need}")
            if c.get("built_in"):
                continue
            if c.get("available") is False:
                print(f"             unavailable here: {c['unavailable_reason']}")
            elif not c["installed"] and c.get("kind") in ("phonemizer", "language-pack"):
                flag = " --accept-license" if c["license"] not in ("Apache-2.0",) else ""
                print(f"             install: bolo components install {c['id']}{flag}   (or: {c['manual_command']})")
            elif not c["installed"]:
                print(f"             install: {c['manual_command']}")
        return 0
    from bolo import tts_runtimes
    from bolo.duplex import runtime as duplex_runtime

    listed = manager.pack_status()
    packs = tuple(c["id"] for c in listed if c["license"] != "Apache-2.0")
    installable = (
        "espeak-ng", "uccharan", *tts_runtimes.RUNTIMES, *duplex_runtime.COMPONENTS, *(c["id"] for c in listed),
    )  # fmt: skip
    if args.component not in installable:
        print(f"error: unknown component '{args.component}' (installable: {', '.join(installable)})", file=sys.stderr)
        return 1
    if args.component in duplex_runtime.COMPONENTS:
        return _install_duplex_server(manager, args.component, args.flavour)
    runtime = args.component in tts_runtimes.RUNTIMES
    unsupported = tts_runtimes.unsupported_reason(args.component) if runtime else None
    if unsupported:
        print(f"error: cannot install {args.component}: {unsupported}", file=sys.stderr)
        return 1
    built = args.component in ("llama-server", "audio.cpp")
    if args.flavour and not built:
        print(
            f"error: --flavour is for llama-server, audio.cpp, moshi and personaplex, not {args.component}",
            file=sys.stderr,
        )
        return 1
    if built and args.flavour is None:
        note = tts_runtimes.missing_build_note(args.component, manager.core.settings.device)
        if note:
            print(f"note: {note}", file=sys.stderr)
    if runtime and not manager.runtime_needs_install(args.component, args.flavour):
        if not built:
            print(f"{args.component} is already installed")
            return 0
        build = args.flavour or tts_runtimes.flavour_for(args.component, manager.core.settings.device)
        print(f"{args.component} ({build} build) is already installed")
        return 0
    if not runtime and manager.is_installed(args.component):
        print(f"{args.component} is already installed")
        return 0
    if args.component == "espeak-ng" and not args.accept_license:
        print(
            "error: eSpeak NG is licensed GPL-3.0-or-later and is not part of bolo. Re-run with --accept-license "
            "to install it into this Python environment.",
            file=sys.stderr,
        )
        return 1
    if args.component in packs and not args.accept_license:
        print(
            "error: this uccharan pack is licensed CC BY-SA 4.0 (it is built from share-alike data). Re-run with "
            "--accept-license to download it.",
            file=sys.stderr,
        )
        return 1
    if runtime:
        blocked = manager.runtime_blocked_reason(args.component, args.flavour)
        if blocked:
            print(f"error: cannot install {args.component}: {blocked}", file=sys.stderr)
            return 1
    error = manager.install_blocking(component=args.component, flavour=args.flavour)
    if error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if args.component.startswith("uccharan-xlit-"):
        print(f"installed {args.component}; romanised text for this language can now be converted")
        return 0
    if args.component.startswith("uccharan-"):
        print(f"installed {args.component} (SHA-256 checked)")
        return 0
    print(f"installed {args.component}; voices that need it are now available")
    return 0


def _install_duplex_server(manager: Any, component: str, flavour: str | None) -> int:
    """``bolo components install moshi|personaplex [--flavour pytorch|mlx|candle]``."""
    from bolo.duplex import runtime as duplex_runtime

    build = duplex_runtime.build_of(component, flavour)
    if build is not None and build.id in duplex_runtime.installed_flavours(manager.core.settings, component):
        print(f"{component} ({build.id} build) is already installed")
        return 0
    blocked = manager.duplex_blocked_reason(component, flavour)
    if blocked:
        print(f"error: cannot install {component}: {blocked}", file=sys.stderr)
        return 1
    assert build is not None
    print(f"installing the {build.id} build of {component} ({build.note}); this downloads several GB", file=sys.stderr)
    error = manager.install_blocking(component=component, flavour=build.id)
    if error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"installed {component} ({build.id} build); the full-duplex models that run on it are now available")
    return 0


def cmd_providers(args: argparse.Namespace) -> int:
    """Cloud providers from the configuration and <data_dir>/providers.json. Keys are never printed."""
    registry = _core(args).providers
    if args.action == "list":
        providers = registry.all()
        if not providers:
            print("no cloud providers are configured (docs/providers.md); nothing leaves this server")
            return 0
        for p in providers:
            state = "configured" if p.configured else "no API key"
            print(f"{p.name:<16} {p.kind:<18} {state:<12} {p.source:<9} {p.base_url}")
        return 0
    if not args.provider:
        print("error: name the provider to test", file=sys.stderr)
        return 1
    if registry.get(args.provider) is None:
        print(f"error: unknown provider '{args.provider}'", file=sys.stderr)
        return 1
    result = registry.test(args.provider)
    what = {"credentials": "key accepted", "reachability": "address reachable (the key was not proven)"}
    if result["ok"]:
        print(f"{result['name']}: {what.get(str(result['checked']), 'ok')} in {result['latency_ms']:.0f} ms")
        print(f"  {result['message']}")
        return 0
    print(f"{result['name']}: failed ({result['code']}): {result['message']}", file=sys.stderr)
    return 1


def _print_report(report: dict[str, Any]) -> None:
    caller, latency = report["caller"], report.get("latency") or {}
    verdict = "PASS" if report["passed"] else "FAIL"
    print(f"{report['scenario']}: {verdict}  ({report['provider']}, agent {report['agent']}, {report['duration_s']} s, "
          f"outcome {report.get('outcome')})")  # fmt: skip
    heard = caller.get("response_ms")
    if heard:
        print(f"  caller heard the agent after: p50 {heard['p50']:.0f} ms, max {heard['max']:.0f} ms "
              "(end of the caller's speech to the first audio at the provider)")  # fmt: skip
    parts = [(n, latency[n]["p50"]) for n in ("endpoint_ms", "stt_ms", "llm_first_token_ms", "tts_first_audio_ms",
                                              "send_ms") if isinstance(latency.get(n), dict)]  # fmt: skip
    if parts:
        print("  server breakdown (p50): " + "  ".join(f"{n[:-3]} {v:.0f} ms" for n, v in parts))
    print(f"  agent audio heard {caller['agent_audio_s']} s; barge-in clears {caller['clears']} "
          f"({caller['cleared_s']} s dropped)")  # fmt: skip
    for check in report["checks"]:
        print(f"  [{'ok' if check['ok'] else 'FAILED'}] {check['type']}: {check['detail']}")
    for line in (report.get("record") or {}).get("transcript") or []:
        print(f"    {line['t_ms'] / 1000:6.1f}s {line['speaker']:<6} {line['text']}")


def cmd_keys(args: argparse.Namespace) -> int:
    """API keys in <data_dir>/api-keys.json (bolo.keys): works with the server running or stopped."""
    from bolo.keys import KeyStore

    settings = _settings(args)
    store = KeyStore(settings.data_dir, settings.api_key)
    try:
        if args.action == "create":
            if not args.name:
                print("error: name the key: bolo keys create <name>", file=sys.stderr)
                return 1
            key, secret = store.create(
                args.name, args.scopes, rate_limit=args.rate_limit, burst=args.burst, quota=args.quota,
                quota_period=args.quota_period or "day", expires_in_days=args.expires_in_days,
            )  # fmt: skip
            if args.json:
                print(json.dumps({**key.public(), "key": secret}, indent=1))
            else:
                print(f"created {key.id} ({key.name}), scopes: {', '.join(key.scopes)}")
                print("the key is shown once; store it now:")
                print(secret)
            return 0
        if args.action in ("revoke", "delete", "update"):
            if not args.name:
                print(f"error: name the key id: bolo keys {args.action} <key_id>", file=sys.stderr)
                return 1
            if args.action == "update":
                changes: dict[str, Any] = {
                    k: getattr(args, k)
                    for k in ("scopes", "rate_limit", "burst", "quota")
                    if getattr(args, k) is not None
                }
                if args.quota_period:
                    changes["quota_period"] = args.quota_period
                for k in ("rate_limit", "burst", "quota"):  # 0 removes a limit
                    if changes.get(k) == 0:
                        changes[k] = None
                print(json.dumps(store.update(args.name, changes).public(), indent=1) if args.json else "updated")
                return 0
            store.revoke(args.name, delete=args.action == "delete")
            print(f"{args.name} {'deleted' if args.action == 'delete' else 'revoked'}")
            return 0
        keys = store.all()
        if args.json:
            print(json.dumps([k.public() for k in keys], indent=1))
            return 0
        if not keys:
            print("no stored API keys" + (" (the api_key setting is set)" if settings.api_key else
                                          "; authentication is off unless the api_key setting is set"))  # fmt: skip
            return 0
        print(
            f"{'ID':<17} {'NAME':<20} {'SCOPES':<22} {'LIMIT/MIN':>9} {'QUOTA':>14} {'USED':>8} {'STATE':<8} LAST USED"
        )
        for key in keys:
            info = key.public()
            usage = info["usage"]
            quota = f"{key.quota}/{key.quota_period}" if key.quota else "-"
            state = "revoked" if key.revoked_at else ("active" if key.active else "expired")
            print(f"{key.id:<17} {key.name[:20]:<20} {','.join(key.scopes)[:22]:<22} {key.rate_limit or '-':>9} {quota:>14} "
                  f"{usage['period_requests']:>8} {state:<8} {usage['last_used_at'] or '-'}")  # fmt: skip
        return 0
    except BoloError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        return 1
    finally:
        store.flush()


def _pipeline_file(path: str) -> Any:
    from bolo.pipelines import parse_text

    p = Path(path)
    return parse_text(p.read_text(encoding="utf-8"), p.name)


def _print_pipeline_report(report: Any) -> None:
    for e in report.errors:
        print(f"error: {e.path}: {e.message}", file=sys.stderr)
    for w in report.warnings:
        print(f"warning: {w.path}: {w.message}", file=sys.stderr)


def cmd_pipeline(args: argparse.Namespace) -> int:
    """Pipelines (docs/pipelines.md): kept in <data_dir>/pipelines, with the server running or not; ``run`` runs in
    this process."""
    from bolo.pipelines import PipelineStore, validate
    from bolo.pipelines.templates import all_templates, template

    settings = _settings(args)
    store = PipelineStore(settings.data_dir, settings.pipeline_runs_keep)
    try:
        if args.action == "templates":
            for t in all_templates():
                print(f"{t['id']:<20} {t['description']}")
            return 0
        if args.action == "secret":
            from bolo.pipelines.webhooks import secret

            print(secret(settings))
            return 0
        if args.action == "list":
            items = store.all()
            if args.json:
                print(json.dumps(items, indent=1, ensure_ascii=False))
                return 0
            if not items:
                print("no pipelines (bolo pipeline create <file> | --template <name>)")
                return 0
            print(f"{'ID':<24} {'VERSION':>7}  {'STEPS':>5}  {'UPDATED':<20} NAME")
            for p in items:
                print(f"{p['id']:<24} {p.get('version', 0):>7}  {len(p.get('steps') or []):>5}  "
                      f"{p.get('updated_at', ''):<20} {p.get('name') or ''}")  # fmt: skip
            return 0
        if args.action in ("create", "update", "validate"):
            if args.template:
                definition = template(args.template)
            elif args.target:
                definition = _pipeline_file(args.target)
            else:
                print(f"error: bolo pipeline {args.action} <file> (or --template <name>)", file=sys.stderr)
                return 1
            if not isinstance(definition, dict):
                print("error: a pipeline is an object with steps", file=sys.stderr)
                return 1
            if args.id:
                definition["id"] = args.id
            core = _core(args)
            report = validate(definition, core)
            _print_pipeline_report(report)
            if args.action == "validate":
                if args.json:
                    print(json.dumps(report.to_dict(), indent=1, ensure_ascii=False))
                else:
                    print("valid" if report.valid else f"not valid: {len(report.errors)} error(s)")
                return 0 if report.valid else 1
            if not report.valid:
                return 1
            doc = store.save(definition, create=args.action == "create")
            print(f"{'created' if doc.get('version') == 1 else 'saved'} {doc['id']} version {doc['version']}")
            return 0
        if not args.target:
            print(f"error: bolo pipeline {args.action} <id>", file=sys.stderr)
            return 1
        if args.action == "show":
            doc = store.get(args.target, args.version)
            if args.json or args.format == "json":
                print(json.dumps(doc, indent=1, ensure_ascii=False))
            else:
                import yaml

                print(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True).rstrip())
            return 0
        if args.action == "rm":
            store.delete(args.target)
            print(f"deleted {args.target}")
            return 0
        if args.action == "run":
            return _pipeline_run(args, store)
    except BoloError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        return 1
    return 1


def _pipeline_run(args: argparse.Namespace, store: Any) -> int:
    from bolo.audio import decode_audio
    from bolo.pipelines import Audio, PipelineInvalid

    target = Path(args.target)
    definition = _pipeline_file(args.target) if target.suffix in (".json", ".yaml", ".yml") and target.is_file() \
        else store.get(args.target, args.version)  # fmt: skip
    variables: dict[str, Any] = {}
    for item in args.var or []:
        if "=" not in item:
            print(f"error: --var takes name=value, not {item!r}", file=sys.stderr)
            return 1
        name, value = item.split("=", 1)
        variables[name.strip()] = value
    audio = None
    if args.input:
        path = Path(args.input)
        samples, rate = decode_audio(path.read_bytes(), filename=path.name)
        audio = Audio(samples, rate)
    if audio is None and args.text is None:
        print("error: give a recording, or --text", file=sys.stderr)
        return 1
    core = _core(args)

    async def go() -> int:
        await core.start()
        try:
            try:
                run = core.pipelines.runner.prepare(
                    definition, audio=audio, text=args.text, variables=variables,
                    filename=Path(args.input).name if args.input else None,
                )  # fmt: skip
            except PipelineInvalid as exc:
                _print_pipeline_report(exc.report)
                return 1

            def progress(r: Any) -> None:
                last = r.steps[-1] if r.steps else None
                if last and last["status"] != "running" and not args.json:
                    ms = f"{last['ms']:.0f} ms" if last.get("ms") is not None else ""
                    pad = "  " * int(last.get("depth", 0))
                    print(f"{pad}{last['id']:<20} {last['status']:<8} {last.get('model') or '':<28} {ms}",
                          file=sys.stderr)  # fmt: skip
                    if last.get("error"):
                        print(f"{pad}  {last['error']['message']}", file=sys.stderr)

            run.on_step = progress
            await core.pipelines.run(run)
            doc = run.to_dict()
            if args.json:
                print(json.dumps(doc, indent=1, ensure_ascii=False))
            else:
                for name, value in (doc.get("outputs") or {}).items():
                    shown = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=1)
                    print(f"{name}: {shown}")
                if doc.get("files"):
                    print(f"files: {run.folder}", file=sys.stderr)
            if doc["status"] != "ok":
                print(f"error: {doc['error']['step']}: {doc['error']['message']}", file=sys.stderr)
                return 1
            return 0
        finally:
            await core.stop()

    return asyncio.run(go())


def cmd_telephony(args: argparse.Namespace) -> int:
    """Phone calls (docs/telephony.md): what is configured, and the call simulator."""
    if args.action == "simulate":
        from bolo.telephony.simulator import SCENARIOS, simulate_with_server

        settings = _settings(args)
        _setup_logging(settings.log_level if args.log_level else "warning")
        names = list(SCENARIOS) if args.all else (args.scenario or ["basic"])
        reports = simulate_with_server(
            settings, names, provider=args.provider, agent=args.agent, noise_db=args.noise_db, direct=args.direct
        )
        if args.json:
            print(json.dumps(reports, indent=2, ensure_ascii=False))
        else:
            for report in reports:
                _print_report(report)
        return 0 if all(r["passed"] for r in reports) else 1
    overview = _core(args).telephony.overview()
    if args.json:
        print(json.dumps(overview, indent=2, ensure_ascii=False))
        return 0
    print(f"public_base_url: {overview['public_base_url'] or 'not set'}   "
          f"signature validation: {'on' if overview['validate_signatures'] else 'OFF'}")  # fmt: skip
    for p in overview["providers"]:
        state = "ready" if p["exposed"] and p["configured"] else "closed" if not p["exposed"] else "not configured"
        print(f"{p['label']}: {state}" + ("" if p["exposed"] else f" ({'; '.join(p['problems'])})"))
        for hook in p["webhooks"]:
            print(f"  {hook['name']}: {hook['method']} {hook['url']}")
    agents = ", ".join(a["name"] for a in overview["agents"]) or "none"
    print(f"agents: {agents}   default: {overview['default_agent'] or 'none'}")
    for number in overview["numbers"]:
        print(f"  {number['number']} -> {number['agent']}")
    return 0


# -- hardware and recommendations ---------------------------------------------------------------------
_TASK_TITLES = {
    "stt": "Speech to text", "tts": "Text to speech", "diarization": "Speaker diarization",
    "vad": "Voice-activity detection", "turn": "End-of-turn detection", "separation": "Overlapped-speech separation",
    "denoise": "Denoising", "lid": "Language identification", "speech-to-speech": "Speech to speech",
    "speaker-embedding": "Speaker embedding", "audio-tagging": "Audio tagging", "emotion": "Speech emotion",
    "audio-classify": "Zero-shot audio classification",
    "decision": "Decisions", "intent": "Spoken intent", "align": "Forced alignment",
    "punctuation": "Punctuation restoration", "itn": "Inverse text normalisation", "pii": "Personal information",
    "echo-cancellation": "Echo cancellation", "wake-word": "Wake words",
}  # fmt: skip


def _unknown(value: Any, unit: str = "") -> str:
    return "unknown" if value is None else f"{value}{unit}"


def _cores(value: float | None) -> str:
    return "unknown" if value is None else f"{value:g}"


def _server_build(entry: dict[str, Any]) -> str:
    """What ``bolo doctor`` says about a llama-server / audio.cpp build: the GPUs its ``--list-devices`` found (a
    GPU build that found none says so, rather than passing for a CPU build), else what bolo knows of the build."""
    devices = entry.get("gpu_devices")
    flavour = entry.get("flavour")
    if devices:
        return "GPU build: " + "; ".join(devices)
    if devices is not None and flavour in ("cuda", "vulkan", "rocm"):
        return f"{flavour} build, but it found no GPU"
    return {True: "GPU build", False: "CPU build", None: "GPU support unknown"}[entry.get("gpu")]


def _hardware_lines(hw: dict[str, Any]) -> list[str]:
    """This machine, as lines of text. What could not be read is printed as "unknown"."""
    from bolo.hardware import gigabytes

    cpu, mem, disk, box = hw["cpu"], hw["memory"], hw["disk"], hw["container"]
    features = "unknown" if cpu["features"] is None else (", ".join(cpu["features"]) or "none that matter")
    lines = [
        f"cpu: {_unknown(cpu['model'])} ({_unknown(cpu['architecture'])}); cores: {_unknown(cpu['physical_cores'])} "
        f"physical, {_unknown(cpu['logical_cores'])} logical, {_cores(cpu['usable_cores'])} usable; "
        f"inference threads: {_unknown(hw['threads'])}",
        f"instruction sets: {features}",
        f"memory: {gigabytes(mem['total_bytes']) or 'unknown'} total, "
        f"{gigabytes(mem['available_bytes']) or 'unknown'} available"
        + (f", limited to {gigabytes(mem['limit_bytes'])} by the container" if mem["limit_bytes"] else ""),
        f"disk: {gigabytes(disk['free_bytes']) or 'unknown'} free in {_unknown(disk['path'])}",
    ]
    if hw["gpus"]:
        for g in hw["gpus"]:
            memory = (
                "memory shared with the system"
                if g["unified_memory"] and g["vendor"] != "amd"
                else f"{gigabytes(g['vram_total_bytes']) or 'unknown'} VRAM, "
                f"{gigabytes(g['vram_free_bytes']) or 'unknown'} free"
            )
            use = f"usable through {g['backend']}" if g["backend"] else "no runtime bolo starts uses it"
            if g.get("backend") not in (None, "dml") and g.get("dml_index") is not None:
                use += f"; DirectML adapter dml:{g['dml_index']}"
            if g.get("integrated"):
                use += "; integrated graphics"
            driver = f", driver {g['driver']}" if g["driver"] else ""
            lines.append(f"gpu: {_unknown(g['name'])} ({memory}{driver}; {use})")
    else:
        lines.append("gpu: none found" if hw["gpus_known"] else "gpu: unknown (could not be detected)")
    rt = hw["runtimes"]
    parts = []
    ort = rt.get("onnxruntime", {})
    if ort.get("installed"):
        providers = "unknown" if ort.get("providers") is None else ", ".join(ort["providers"])
        parts.append(f"onnxruntime {ort.get('version') or ''} ({providers})")
    else:
        parts.append("onnxruntime not installed")
    sherpa = rt.get("sherpa-onnx", {})
    sherpa_gpu = sherpa.get("gpu")
    sherpa_gpu = "GPU build" if sherpa_gpu is True else "CPU build" if sherpa_gpu is False else "GPU build: unknown"
    parts.append(
        f"sherpa-onnx {sherpa.get('version') or ''} ({sherpa_gpu})"
        if sherpa.get("installed")
        else "sherpa-onnx not installed"
    )
    ct2 = rt.get("ctranslate2", {})
    # CTranslate2 has no GPU backend on macOS: a CUDA count of 0 there says nothing.
    ct2_devices = (
        "CPU only on macOS" if hw.get("system") == "macos" else f"CUDA devices: {_unknown(ct2.get('cuda_devices'))}"
    )
    parts.append(
        f"CTranslate2 {ct2.get('version') or ''} ({ct2_devices})"
        if ct2.get("installed")
        else "CTranslate2 not installed"
    )
    torch = rt.get("plugin:torch", {})
    if torch.get("installed"):
        extra = "".join(
            f", {label}: {'yes' if torch[key] else 'no'}"
            for key, label in (("mps", "MPS"), ("rocm", "ROCm build"))
            if torch.get(key) is not None
        )
        parts.append(f"torch plugin (device: {_unknown(torch.get('device'))}{extra})")
    else:
        parts.append("torch plugin not installed")
    wcpp = rt.get("whisper.cpp", {})
    if wcpp.get("installed"):
        backends = ", ".join(wcpp.get("backends") or []) or "CPU build"
        parts.append(f"pywhispercpp {wcpp.get('version') or ''} ({backends})".replace("  ", " "))
    mlx = rt.get("mlx", {})
    if mlx.get("installed"):
        on = "Metal" if mlx.get("metal") else "CPU only" if mlx.get("metal") is False else "Metal: unknown"
        audio = f", mlx-audio {mlx['mlx_audio']}" if mlx.get("mlx_audio") else ", mlx-audio not installed"
        parts.append(f"MLX {mlx.get('version') or ''} ({on}{audio})".replace("  ", " "))
    rocm = rt.get("rocm")
    if rocm is not None and (rocm.get("installed") or any(g["vendor"] == "amd" for g in hw["gpus"])):
        parts.append(
            f"ROCm {rocm.get('version') or ''} ({rocm.get('path')})".replace("  ", " ")
            if rocm.get("installed")
            else "ROCm not installed"
        )
    for name in ("llama-server", "audio.cpp"):
        entry = rt.get(name, {})
        if entry.get("installed"):
            parts.append(f"{name} {entry.get('version') or ''} ({_server_build(entry)})".replace("  ", " "))
        else:
            parts.append(f"{name} not installed")
    lines.append("runtimes: " + "; ".join(parts))
    for name in ("llama-server", "audio.cpp"):
        if rt.get(name, {}).get("probe_error"):
            lines.append(f"warning: {name}: {rt[name]['probe_error']}")
    where = []
    if box["detected"] is None:
        where.append("container: unknown")
    elif box["detected"]:
        where.append(f"container: {box['kind']}")
    if box["virtual_machine"]:
        where.append("virtual machine" + (f" ({box['hypervisor']})" if box["hypervisor"] else ""))
    if box["cpu_quota"] is not None:
        where.append(f"CPU quota {box['cpu_quota']} cores")
    if box["memory_limit_bytes"]:
        where.append(f"memory limit {gigabytes(box['memory_limit_bytes'])}")
    if where:
        lines.append("environment: " + ", ".join(where))
    lines += [f"note: {note}" for note in hw["notes"]]
    return lines


def _speed_line(speed: dict[str, Any]) -> str:
    return f"speed against the reference machine: {speed['factor']:.2f}x, {speed['note']}"


def _fit_cells(r: dict[str, Any]) -> list[str]:
    from bolo.hardware import gigabytes

    fit = r["fit"]
    if fit["expected_rtf"] is None:
        rtf = "-"
    else:
        lo, hi = fit["rtf_range"]
        rtf = f"{fit['expected_rtf']:g} ({lo:g}-{hi:g})"
    basis = {"measured": "measured", "estimated": "estimated"}.get(fit["rtf_basis"], "guess")
    if fit["level"] in ("cloud", "unavailable"):
        basis = "-"
    mem = fit["memory"]
    memory = "-"
    if mem and mem["needed_bytes"] is not None:
        have = gigabytes(mem["available_bytes"]) or "unknown"
        memory = f"{gigabytes(mem['needed_bytes'])} of {have}" + (" VRAM" if mem["kind"] == "vram" else "")
    q = r["quality"]
    quality = f"{q['metric'].replace('round_trip_', 'rt-').upper()} {q['value']:.1%}" if q else r["tier"]
    licence = r["license"] + ("" if r["commercial_use"] else " (non-commercial)")
    mark = "*" if r["default"] else ("+" if r["recommended"] else "")
    return [str(r["rank"]), f"{r['id']} {mark}".rstrip(), fit["label"], rtf, basis, memory, quality, licence]


def _print_ranking(answer: dict[str, Any], limit: int | None, why: bool) -> None:
    q = answer["query"]
    title = _TASK_TITLES.get(q["task"], q["task"])
    asked = [
        x
        for x in (
            q["language"],
            "commercial use only" if q["commercial"] else None,
            "local only" if q["local_only"] else None,
            {True: "real time", False: "batch"}.get(q["realtime"]),
            f"at most {q['max_size_bytes'] // (1024 * 1024)} MB" if q["max_size_bytes"] else None,
        )
        if x
    ]
    hidden = sum(answer["filtered_out"].values())
    print(
        f"{title}{' (' + ', '.join(asked) + ')' if asked else ''}: {answer['total']} models"
        + (f"; {hidden} more do not pass the filters you asked for" if hidden else "")
    )
    results = answer["results"]
    shown = results if limit is None else results[:limit]
    if not shown:
        print("  no catalog model matches.")
        return
    headers = ["#", "MODEL", "FIT", "RTF HERE (RANGE)", "BASIS", "MEMORY", "QUALITY", "LICENCE"]
    print(_table([_fit_cells(r) for r in shown], headers))
    if len(shown) < len(results):
        print(
            f"... and {len(results) - len(shown)} more, the least suitable last (--all lists every one; "
            "nothing is left out because of hardware)."
        )
    print("* default pick   + also recommended for this machine")
    if answer["note"]:
        print(answer["note"])
    for r in shown:
        if why or r["default"] or r["recommended"]:
            notes = "".join(f" Note: {n}." for n in r["fit"]["notes"])
            print(f"  {r['id']}: {r['fit']['reason']}{notes}")


def _print_overview(core: Any, language: str | None, commercial: bool, local_only: bool) -> None:
    """The default pick per task: what `bolo recommend` prints without --task, and `bolo doctor` in short."""
    from bolo.recommend import TASKS, Query

    rows = []
    for task, live in [("stt", None), ("stt", True), ("tts", None), ("tts", True), *[(t, None) for t in TASKS[2:]]]:
        answer = core.advisor.recommend(Query(task, language, commercial, local_only, live))
        by_id = {r["id"]: r for r in answer["results"]}
        pick = by_id.get(answer["default"]) if answer["default"] else None
        name = _TASK_TITLES[task] + (", live" if live else "")
        if pick is None:
            rows.append([name, "(nothing suitable)", "-", "-", "-", ""])
            continue
        cells = _fit_cells(pick)
        also = ", ".join(i for i in answer["recommended"] if i != pick["id"])
        rows.append([name, pick["id"], cells[2], cells[3], cells[4], also])
    print(_table(rows, ["FOR", "DEFAULT PICK", "FIT", "RTF HERE (RANGE)", "BASIS", "ALSO RECOMMENDED"]))


def cmd_recommend(args: argparse.Namespace) -> int:
    """``bolo recommend``: this machine, and the catalog models that suit it. Advice only: nothing is restricted."""
    from bolo.recommend import TASKS, USES, Query, normalize_task

    core = _core(args)
    advisor = core.advisor
    advisor.hardware(refresh=True, deep=True)
    if args.benchmark:
        print("running the micro-benchmark (a few seconds)...", file=sys.stderr)
        result = advisor.benchmark()
        where = "not stored: " + result["not_saved"] if "not_saved" in result else f"stored in {core.settings.data_dir}"
        print(
            f"benchmark: {result['workload']} workload, {result['threads']} threads, {result['ms']} ms per run "
            f"(reference {result['reference_ms']} ms) -> {result['speed']}x the reference machine; {where}",
            file=sys.stderr,
        )
    realtime = True if args.realtime else (False if args.batch else None)
    max_size = int(args.max_size_mb * 1024 * 1024) if args.max_size_mb else None
    task = normalize_task(args.task) if args.task else None
    if task is not None and task not in TASKS:
        print(f"error: unknown task {args.task!r}; use one of: {', '.join(TASKS)}", file=sys.stderr)
        return 1
    if args.use and args.use not in USES:
        print(f"error: unknown use {args.use!r}; use one of: {', '.join(USES)}", file=sys.stderr)
        return 1
    limit = None if args.all else args.limit
    if args.json:
        doc: dict[str, Any] = {"hardware": advisor.hardware_api()}
        if args.use:
            doc["setup"] = advisor.setup(args.use, args.language, args.commercial, not args.cloud)
        elif task:
            query = Query(task, args.language, args.commercial, args.local_only, realtime, max_size)
            doc["recommendations"] = advisor.recommend(query, limit)
        else:
            doc["recommendations"] = {
                t: advisor.recommend(Query(t, args.language, args.commercial, args.local_only, realtime, max_size), 5)
                for t in TASKS
            }
        print(json.dumps(doc, indent=2, ensure_ascii=False))
        return 0
    hw = advisor.hardware_api()
    print("this machine:")
    for line in _hardware_lines(hw):
        print(f"  {line}")
    print(f"  {_speed_line(hw['speed'])}")
    if hw["speed"]["source"] != "benchmark" and "stored benchmark" not in hw["speed"]["note"]:
        print("  (no benchmark stored: real-time factors below are rougher; run `bolo recommend --benchmark`)")
    print()
    if args.use:
        setup = advisor.setup(args.use, args.language, args.commercial, not args.cloud)
        print(f"{setup['label']}{' in ' + args.language if args.language else ''}:")
        rows = []
        for pick in setup["picks"]:
            m = pick["model"]
            name = _TASK_TITLES[pick["task"]] + (" (optional)" if pick["optional"] else "")
            if m is None:
                rows.append([name, "(nothing suitable)", "-", "-", "-", "-"])
            else:
                cells = _fit_cells(m)
                rows.append(
                    [name, m["id"], cells[2], cells[3], cells[4], "yes" if m["installed"] else _human(m["size_bytes"])]
                )
        print(_table(rows, ["FOR", "MODEL", "FIT", "RTF HERE (RANGE)", "BASIS", "INSTALLED / DOWNLOAD"]))
        if setup["pull"]:
            print(f"to install them ({_human(setup['download_bytes'])}):")
            for model_id in setup["pull"]:
                print(f"  bolo pull {model_id}")
    elif task:
        query = Query(task, args.language, args.commercial, args.local_only, realtime, max_size)
        _print_ranking(advisor.recommend(query), limit, args.why)
    else:
        print("recommended for this machine (`bolo recommend --task stt` ranks every model of a task):")
        _print_overview(core, args.language, args.commercial, args.local_only)
    print()
    print("These are recommendations, not restrictions: every catalog model can still be pulled and loaded.")
    return 0


def _doctor_hardware(args: argparse.Namespace) -> None:
    """The machine and a short recommended setup. Never fails the doctor."""
    try:
        core = _core(args)
        hw = core.advisor.hardware_api(refresh=True)
        print("this machine:")
        for line in _hardware_lines(hw):
            print(f"  {line}")
        print(f"  {_speed_line(hw['speed'])}")
        print("recommended setup for this machine (advice only; `bolo recommend` has the details):")
        from bolo.recommend import Query

        for label, task, live in (
            ("speech to text", "stt", None), ("live speech to text", "stt", True), ("text to speech", "tts", None),
            ("live text to speech", "tts", True), ("diarization", "diarization", None),
        ):  # fmt: skip
            answer = core.advisor.recommend(Query(task, realtime=live), 0)
            pick = next((r for r in answer["results"] if r["id"] == answer["default"]), None)
            if pick is None:
                print(f"  {label}: nothing in the catalog is expected to run well here")
                continue
            fit = pick["fit"]
            rtf = f", real-time factor about {fit['expected_rtf']:g}" if fit["expected_rtf"] is not None else ""
            basis = {"measured": "measured, scaled", "estimated": "estimated"}.get(fit["rtf_basis"], "a guess")
            print(f"  {label}: {pick['id']} ({fit['label']}{rtf}; {basis})")
    except Exception as exc:  # pragma: no cover - advice must never break the doctor
        print(f"this machine: could not be described ({type(exc).__name__}: {exc})")


def _doctor_providers(settings: Settings) -> None:
    from bolo.providers import ProviderRegistry

    providers = ProviderRegistry(settings).all()
    if not providers:
        print("cloud providers: none configured (nothing leaves this server)")
        return
    print("cloud providers (paid cloud APIs; `bolo providers test <name>` checks one):")
    for p in providers:
        print(f"  {p.name}: {p.kind} at {p.base_url}, {'configured' if p.configured else 'no API key'}")


def _doctor_llm(settings: Settings) -> None:
    from bolo.llm import LLMClient

    check = asyncio.run(LLMClient(settings).check())
    if not check["configured"]:
        print(
            "language model: not configured (set llm_base_url for /v1/realtime conversations and /v1/chat/completions)"
        )
        return
    if not check["reachable"]:
        print(f"language model: {check['base_url']} is NOT reachable ({check['error']})")
        return
    model = check["model"] or "(no llm_model set: the client's model name is passed through)"
    found = {True: "found", False: "NOT in the endpoint's model list", None: "not checked"}[check["model_found"]]
    print(f"language model: {check['base_url']} reachable; model {model}: {found}")


def _doctor_packs(settings: Any) -> None:
    """uccharan's language packs: each with its size, licence and whether it is on this machine."""
    from bolo.text import packs

    listed = packs.all_packs()
    if not listed:
        return
    automatic = "on" if settings.uccharan_auto_download and os.environ.get("UCCHARAN_OFFLINE") != "1" else "off"
    print(
        f"  language packs ({len(listed)}; cache {packs.cache_dir() or 'unknown'}; uccharan_auto_download {automatic}):"
    )
    for pack in listed:
        state = "installed" if packs.installed(pack.name) else "not installed"
        if pack.name in packs.BUILT_IN:
            state = "built in"
        note = "  (on request only)" if pack.share_alike else ""
        print(f"    {pack.component:<24} {packs.human_size(pack.size):>8}  {pack.license:<13} {state}{note}")


def _doctor_onnxruntime(settings: Settings) -> None:
    from bolo import ort_providers

    packages = ort_providers.installed_ort_packages()
    providers: list[str] | None = None
    if packages:
        try:
            import onnxruntime

            providers = list(onnxruntime.get_available_providers())
        except Exception as exc:
            print(f"onnxruntime: installed but cannot be loaded ({type(exc).__name__}: {exc})")
    if providers is not None:
        listed = ", ".join(f"{n} {v}" for n, v in sorted(packages.items()))
        print(f"onnxruntime: {listed}; providers {', '.join(p.removesuffix('ExecutionProvider') for p in providers)}")
    elif not packages:
        print("onnxruntime: not installed (Nemotron diarization, DiCoW, Orpheus-family voices and the end-of-turn "
              "model need it: pip install 'bolo-speech[turn]')")  # fmt: skip
    # an NVIDIA machine whose ONNX Runtime lost CUDA (uv tool upgrade put plain onnxruntime back): one loud line
    dropped = ort_providers.cuda_dropped(settings.device, shutil.which("nvidia-smi") is not None, packages, providers)
    if dropped:
        print(f"  WARNING: {dropped}")
    for problem in ort_providers.ort_problems(None if dropped else settings.device, packages, providers):
        print(f"  warning: {problem}")


def _doctor_cuda(settings: Settings) -> None:
    """With ``device = "cuda"`` (or ``auto`` and an NVIDIA GPU): load ONNX Runtime's CUDA provider and CTranslate2's
    CUDA libraries for real, and say what is missing (bolo.cuda_libs)."""
    from bolo import cuda_libs

    if cuda_libs.doctor_wants_cuda(settings.device, shutil.which("nvidia-smi") is not None):
        for line in cuda_libs.doctor_lines():
            print(line)


def _doctor_torch_build(settings: Settings) -> None:
    """Each bolo-torch environment with a CPU build of torch while the machine has a GPU it could use: one loud line
    naming the environment and the command that fixes it (bolo.torch_envs)."""
    from bolo import torch_envs

    commands = torch_envs.plugin_commands(settings.plugins, settings.plugin_entry_points)
    if not commands:
        return
    gpu = torch_envs.detect_gpu()
    if gpu.target is None:
        return
    for line in torch_envs.doctor_lines(torch_envs.discover(commands), gpu):
        print(f"  WARNING: {line}")


def _doctor_duplex_compile(settings: Settings) -> None:
    """The installed PyTorch builds of the full-duplex servers: Triton, and whether torch.compile (the speed-up)
    runs or is left off (bolo.duplex.runtime.compile_plan)."""
    from bolo.duplex import runtime as duplex_runtime

    gpu = str(settings.device or "").lower() != "cpu"
    for server in duplex_runtime.COMPONENTS:
        state = duplex_runtime.compile_state(settings, server, gpu)
        if state is None:
            continue
        triton = f"Triton {state['triton_version'] or ''}".strip() if state["triton"] else "Triton not installed"
        speed = "speed-up on (torch.compile)" if state["speed_up"] else f"speed-up off: {state['reason']}"
        print(f"{server} (pytorch build, torch {state['torch'] or '?'}): {triton}; {speed}")


def _doctor_gpu_health(settings: Settings, which: Any = None, checker: Any = None) -> None:
    """Is the NVIDIA GPU still there (bolo.gpu_health)? Asked where NVIDIA's driver tools are installed."""
    import importlib.util

    from bolo import gpu_health

    found_smi = (which or shutil.which)("nvidia-smi") is not None
    if not found_smi and importlib.util.find_spec("pynvml") is None:
        return
    device = str(settings.device or "cpu").lower().split(":", 1)[0]
    health = (checker or gpu_health.check)(expect_gpu=device in ("cuda", "gpu", "auto"))
    if health.state == "unknown" and not found_smi:
        return  # NVML's Python module without a driver: nothing to say
    health.fallback = str(settings.gpu_lost_fallback).lower()
    source = {"nvml": "NVML", "nvidia-smi": "nvidia-smi"}.get(health.source or "", health.source or "")
    if health.lost:
        print(f"gpu health: {health.notice()}")
        print(
            "  the NVIDIA driver lost the GPU (laptops can drop it on a lid, display or power change under load); "
            'only a reboot brings it back. docs/configuration.md, "A lost GPU"'
        )
    elif health.state == "ok":
        print(f"gpu health: ok ({source}: {health.gpus} NVIDIA GPU{'s' if (health.gpus or 0) != 1 else ''} answer)")
    elif health.state == "none":
        print(f"gpu health: no NVIDIA GPU found ({health.reason})")
    else:
        print(f"gpu health: unknown ({health.reason})")


def _doctor_watermark(settings: Settings) -> None:
    """Whether the watermarker the server's policy marks speech with can run."""
    from bolo.catalog import Catalog
    from bolo.store import ModelStore

    if settings.watermark == "off":
        print("watermark: off by default (the watermark setting); a request that asks for one gets it")
        return
    spec = Catalog.load(settings.data_dir).resolve(settings.watermark_model)
    if spec is None:
        print(f"watermark: WARNING the watermark_model {settings.watermark_model!r} is not in the catalog")
        return
    installed = ModelStore(settings.data_dir).is_installed(spec.id)
    which = "all speech" if settings.watermark == "all" else "speech in cloned voices"
    if installed:
        print(f"watermark: {spec.id} marks {which} ({spec.license})")
    elif settings.auto_pull:
        print(f"watermark: {spec.id} is not installed; it is pulled when {which} is first made (auto_pull)")
    else:
        print(
            f"watermark: WARNING {spec.id} is not installed and auto_pull is off: {which} goes out unmarked "
            f"(bolo pull {spec.id})"
        )


def cmd_watermark(args: argparse.Namespace) -> int:
    from bolo.audio.decode import decode_audio
    from bolo.audio.encode import encode_audio
    from bolo.watermark import detect, marker

    core = _core(args)
    samples, rate = decode_audio(Path(args.input).read_bytes())
    model = args.model or core.settings.watermark_model

    async def run() -> int:
        await core.start()
        try:
            if args.action == "detect":
                found = await detect(core, samples, rate, model)
                if args.json:
                    print(json.dumps(found.to_dict(), indent=2))
                else:
                    where = ", ".join(f"{g['start']:.1f}-{g['end']:.1f}s" for g in found.segments) or "-"
                    print(
                        f"{args.input}: {'MARKED' if found.marked else 'not marked'} by {found.model} "
                        f"(score {found.score:.2f}; payload {(found.payload or '-') if found.marked else '-'}"
                        f"{', this server' if found.ours else ''}; where {where})"
                    )
                return 0 if found.marked else 1
            if not args.output:
                print("error: watermark embed needs --output", file=sys.stderr)
                return 2
            async with marker(core, core.resolve(model, "watermark").id) as mark:
                assert mark is not None
                if not mark.active:
                    print(f"error: {mark.model} cannot run: {mark.reason}", file=sys.stderr)
                    return 1
                out = await mark.mark(samples, rate)
            path = Path(args.output)
            path.write_bytes(encode_audio(out, rate, path.suffix.lstrip(".").lower() or "wav"))
            print(f"wrote {path} (marked by {mark.model}, payload {mark.payload})")
            return 0
        finally:
            await core.stop()

    return asyncio.run(run())


def cmd_doctor(args: argparse.Namespace) -> int:
    import platform

    from bolo.audio import decode, encode
    from bolo.audio.resample import HAVE_SOXR
    from bolo.engines import EngineRegistry
    from bolo.text.phonemize import UCCHARAN_LANGUAGES, get_phonemizer, get_uccharan

    settings = _settings(args)
    print(
        f"bolo {__version__}  python {platform.python_version()}  {platform.system().lower()}-{platform.machine()}  cpus {os.cpu_count()}"
    )
    print(f"data dir: {settings.data_dir}")
    try:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(settings.data_dir)
        print(f"  free disk: {_human(usage.free)}")
    except OSError as exc:
        print(f"  not writable: {exc}")
    print("engines:")
    ok = False
    for st in EngineRegistry(include_fake=False, settings=settings).statuses():
        mark = "ok " if st.available else "-- "
        ok = ok or st.available
        print(
            f"  {mark}{st.id:<15} {st.version or ''} {'' if st.available else '(' + (st.reason or 'unavailable') + ')'}"
        )
    if not ok:
        print("  no inference engine is installed. Try: pip install 'bolo-speech[sherpa]'")
    print("audio:")
    print(f"  resampler: {'libsoxr' if HAVE_SOXR else 'built-in (install soxr for better quality)'}")
    print(
        f"  decode wav/flac/ogg/opus/mp3: libsndfile;  m4a/aac/webm: {'PyAV' if decode.have_av() else ('ffmpeg' if decode.have_ffmpeg() else 'unavailable (pip install bolo-speech[av])')}"
    )
    fmts = encode.available_formats()
    print(
        "  encode: "
        + ", ".join(f for f, v in fmts.items() if v)
        + ("" if fmts["aac"] else "  (aac needs bolo-speech[av] or ffmpeg)")
    )
    uc = get_uccharan()
    if uc:
        print(
            f"uccharan: found (version {uc.version() or 'unknown'}) - phonemiser and text normaliser for voices in "
            f"{len(UCCHARAN_LANGUAGES)} language tags"
        )
        _doctor_packs(settings)
    else:
        print(
            "uccharan: not installed (Piper, Kitten and Kokoro voices in its languages need it or espeak-ng: "
            "`pip install 'bolo-speech[uccharan]'`)"
        )
    print(f"phonemizer setting: {settings.phonemizer}")
    ph = get_phonemizer()
    if ph:
        print(f"espeak-ng: found ({ph.source}, version {ph.version() or 'unknown'}) - optional, GPL-3.0-or-later")
    else:
        print(
            "espeak-ng: not installed (optional, GPL-3.0-or-later; phoneme-based voices in languages uccharan does "
            "not cover need it: `bolo components install espeak-ng --accept-license`)"
        )
    print(f"logs: {_log_where(settings)}")
    _doctor_onnxruntime(settings)
    _doctor_gpu_health(settings)
    _doctor_cuda(settings)
    _doctor_torch_build(settings)
    _doctor_duplex_compile(settings)
    _doctor_llm(settings)
    _doctor_providers(settings)
    _doctor_watermark(settings)
    _doctor_hardware(args)
    try:
        import wyoming

        print(f"wyoming: ok {getattr(wyoming, '__version__', '')}")
    except Exception:
        print("wyoming: not installed (pip install 'bolo-speech[wyoming]')")
    if args.network:
        import httpx

        try:
            r = httpx.get(f"{settings.hf_endpoint}/api/models/csukuangfj/vad", timeout=10.0)
            print(f"hugging face: HTTP {r.status_code}")
        except httpx.HTTPError as exc:
            print(f"hugging face: unreachable ({exc})")
    return 0


def _log_where(settings: Settings, system: str | None = None, environ: dict[str, str] | None = None) -> str:
    """Where the server's log goes, for ``bolo doctor`` and ``bolo logs``, in this platform's terms (``system``:
    a ``sys.platform`` value, for tests)."""
    from bolo import logs

    name = (system or sys.platform).lower()
    path = logs.resolve_log_file(settings.log_file, environ=environ, serving=False, system=name)
    default = logs.default_log_path(environ, name)
    if path is not None:
        follow = "; `bolo logs -f` follows it" if name.startswith("win") else ""
        return f"{path} (log_file; rotated at {settings.log_max_mb} MB, {settings.log_backups} old files kept){follow}"
    found = f"; a service's log file is at {default}" if default.is_file() else ""
    if name.startswith("win"):
        return (
            "standard error of `bolo serve` (the console window it runs in; a scheduled task or a service has none)"
            f'{found}. Set log_file = "auto" (BOLO_LOG_FILE=auto) to also write {default}, which `bolo logs -f` '
            "follows; deploy/README.md has Task Scheduler, NSSM and WinSW recipes that do"
        )
    if name == "darwin":
        return (
            "standard error of `bolo serve` (the terminal; under launchd or `brew services`, the job's "
            f"StandardErrorPath, and bolo also writes {default} there by itself){found}. "
            f'Set log_file = "auto" to always write {default}; `bolo logs -f` follows it'
        )
    return (
        "standard error of `bolo serve` (journalctl -u bolo under systemd, which also gets "
        f'{default}; `docker logs` in a container){found}. Set log_file = "auto" to also write {default}'
    )


def cmd_logs(args: argparse.Namespace) -> int:
    """``bolo logs [-f] [--lines N]``: the server's log file (the running server says which; else the settings,
    else the platform's default place)."""
    from bolo import logs

    path: Path | None = None
    r = _server(args, "GET", "/api/v1/info")
    told = r is not None and r.status_code == 200
    if told and r.json().get("log_file"):
        path = Path(r.json()["log_file"])
    if path is None:
        settings = _settings(args)
        path = logs.resolve_log_file(settings.log_file, serving=False)
        if path is None and logs.default_log_path().is_file():
            path = logs.default_log_path()
        if path is None:
            who = f"the server at {args.url} writes no log file" if told else "no log file is configured"
            print(f"{who}: the log goes to {_log_where(settings)}", file=sys.stderr)
            return 1
    if not path.is_file() and not args.follow:
        print(f"no log file at {path} yet", file=sys.stderr)
        return 1
    if path.is_file():
        for line in logs.tail(path, args.lines):
            print(line)
    if args.follow:
        sys.stdout.flush()
        try:
            for line in logs.follow(path):
                print(line, flush=True)
        except KeyboardInterrupt:
            return 0
    return 0


def build_parser() -> argparse.ArgumentParser:
    from bolo.catalog import TASKS as CATALOG_TASKS

    p = argparse.ArgumentParser(prog="bolo", description="A lightweight speech server: STT, TTS and VAD.")
    p.add_argument("--version", action="version", version=f"bolo {__version__}")
    sub = p.add_subparsers(dest="command", metavar="COMMAND")

    s = sub.add_parser("serve", help="run the server")
    _common(s)
    s.add_argument("--host", default=None, help="bind address (default 127.0.0.1)")
    s.add_argument("--port", type=int, default=None, help="port (default 8000)")
    s.add_argument("--api-key", dest="api_key", default=None, help="require this bearer token")
    s.add_argument("--preload", action="append", default=None, help="load this model at startup (repeatable)")
    s.add_argument(
        "--cors-origin",
        dest="cors_origins",
        action="append",
        default=None,
        help="allowed CORS origin (repeatable, or *)",
    )
    s.add_argument("--wyoming", action="store_const", const=True, default=None, help="also serve the Wyoming protocol")
    s.add_argument("--wyoming-host", dest="wyoming_host", default=None)
    s.add_argument("--wyoming-port", dest="wyoming_port", type=int, default=None, help="default 10300")
    s.add_argument("--no-auto-pull", dest="auto_pull", action="store_const", const=False, default=None,
                   help="never download a model on first use")  # fmt: skip
    s.add_argument(
        "--no-ui", "--no-console", dest="ui", action="store_const", const=False, default=None,
        help="do not serve the web console",
    )  # fmt: skip
    s.add_argument("--console-port", dest="console_port", type=int, default=None,
                   help="serve the web console on this port and only the API on --port (0: no console)")  # fmt: skip
    s.add_argument("--console-host", dest="console_host", default=None,
                   help="bind address of the console's port (default: --host)")  # fmt: skip
    s.add_argument("--console-api-url", dest="console_api_url", default=None,
                   help="the API address the console calls (default: the console's host at --port)")  # fmt: skip
    s.add_argument("--default-stt", dest="default_stt", default=None)
    s.add_argument("--default-realtime-stt", dest="default_realtime_stt", default=None)
    s.add_argument("--default-tts", dest="default_tts", default=None)
    s.add_argument("--memory-budget-mb", dest="memory_budget_mb", type=int, default=None)
    s.add_argument("--batch-wait-ms", dest="batch_wait_ms", type=float, default=None)
    s.add_argument("--max-queue", dest="max_queue", type=int, default=None)
    s.add_argument(
        "--llm-base-url",
        dest="llm_base_url",
        default=None,
        help="OpenAI-compatible chat endpoint for voice agents, e.g. http://127.0.0.1:11434/v1",
    )
    s.add_argument("--llm-model", dest="llm_model", default=None)
    s.add_argument("--llm-api-key", dest="llm_api_key", default=None)
    s.add_argument("--num-parallel", dest="num_parallel", type=int, default=None,
                   help="requests each model works on at once (default: workers)")  # fmt: skip
    s.add_argument("--gpus", dest="gpus", default=None, help="GPUs bolo may use, e.g. 0,2 (default: all visible)")
    s.add_argument("--gpu-spread", dest="gpu_spread", action="store_const", const=True, default=None,
                   help="spread llama.cpp models over every allowed GPU")  # fmt: skip
    s.add_argument("--log-file", dest="log_file", default=None,
                   help='also write the log to this file ("auto": the platform\'s log directory; "off")')  # fmt: skip
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser(
        "pull", help="download a model (catalog id, alias or hf:<repo>), or register a local directory (./dir)"
    )
    _common(s)
    s.add_argument(
        "model", help="catalog id or alias, hf:<owner>/<repo>[@revision], or a directory (./dir, file:/path)"
    )
    s.add_argument("--kind", help="loader kind for hf: and local models when it cannot be detected")
    s.add_argument("--task", choices=["stt", "tts", "vad"], help="task for hf: and local models")
    s.add_argument("--name", help="local models: the id to register the directory under (default: local-<dirname>)")
    s.add_argument("--language", help="local models: language code(s), comma separated")
    s.add_argument("--option", action="append", help="local models: loader option key=value (repeatable)")
    s.add_argument(
        "--accept-license",
        dest="accept_license",
        action="store_true",
        help="uccharan's CC BY-SA 4.0 packs (uccharan-xlit-*, uccharan-wikipron-*, uccharan-stress-*): accept the "
        "licence",
    )
    s.set_defaults(func=cmd_pull)

    def _remote(s: argparse.ArgumentParser) -> None:
        s.add_argument("--url", default=os.environ.get("BOLO_URL", "http://127.0.0.1:8000"))
        s.add_argument("--api-key", dest="api_key", default=os.environ.get("BOLO_API_KEY"))

    s = sub.add_parser("rm", help="delete downloaded models (refused while loaded, unless --force)")
    _common(s)
    _remote(s)
    s.add_argument("models", nargs="+")
    s.add_argument("--force", "-f", action="store_true", help="unload the model from the running server first")
    s.set_defaults(func=cmd_rm)

    s = sub.add_parser("cp", help="copy a model's settings to a new name (a preset with settings of its own)")
    _common(s)
    _remote(s)
    s.add_argument("source")
    s.add_argument("destination")
    s.set_defaults(func=cmd_cp)

    s = sub.add_parser("list", aliases=["ls"], help="list installed models (--all: the whole catalog)")
    _common(s)
    s.add_argument("--all", "-a", action="store_true")
    s.add_argument("--task", choices=list(CATALOG_TASKS))
    s.add_argument("--query", "-q", help="filter by text")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_list)

    s = sub.add_parser("show", help="one model: licence, files, settings, languages, voices, engine, speed")
    _common(s)
    s.add_argument("model")
    s.add_argument("--license", "--licence", dest="license", action="store_true",
                   help="print the licence (and the licence file shipped with the model, when there is one)")  # fmt: skip
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_show)

    s = sub.add_parser("models", help="per-model settings: models config <id> --set num_parallel=2")
    _common(s)
    s.add_argument("action", choices=["config"])
    s.add_argument("model")
    s.add_argument("--phonemizer", help="auto | uccharan | uccharan:improved | espeak-ng")
    s.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="pin a setting (repeatable): device, keep_alive, num_parallel, max_queue, flash_attention, "
                   "kv_cache_type, context_size, batch_size, phonemizer, text_normalizer, wordlists, fallback, romanised")  # fmt: skip
    s.add_argument("--unset", action="append", metavar="KEY", help="remove one pinned setting (repeatable)")
    s.add_argument("--clear", action="store_true", help="remove every pinned setting")
    s.set_defaults(func=cmd_models)

    s = sub.add_parser("logs", help="print the server's log file (-f: follow it)")
    _common(s)
    _remote(s)
    s.add_argument("--follow", "-f", action="store_true", help="keep printing new lines as they are written")
    s.add_argument("--lines", "-n", type=int, default=100, help="lines to print first (default 100; 0: all)")
    s.set_defaults(func=cmd_logs)

    s = sub.add_parser("ps", help="show models loaded in a running server: size, GPU/CPU split, time left")
    _remote(s)
    s.add_argument("--json", action="store_true")
    s.add_argument("--verbose", "-v", action="store_true",
                   help="also requests active and queued per model, num_parallel, totals and latency")  # fmt: skip
    s.set_defaults(func=cmd_ps)

    for name, aliases, text in (
        ("load", ["run"], "load a model into a running server now (preload), optionally with a keep-alive"),
    ):
        s = sub.add_parser(name, aliases=aliases, help=text)
        _remote(s)
        s.add_argument("model")
        s.add_argument(
            "--keep-alive", dest="keep_alive",
            help="how long it stays loaded once idle: seconds or a duration (10m, 1h); -1 forever; 0 unload at once",
        )  # fmt: skip
        s.add_argument("--json", action="store_true")
        s.set_defaults(func=cmd_load)

    s = sub.add_parser("stop", help="unload models from a running server now")
    _remote(s)
    s.add_argument("models", nargs="+")
    s.set_defaults(func=cmd_stop)

    s = sub.add_parser("transcribe", help="transcribe an audio file")
    _common(s)
    s.add_argument("file")
    s.add_argument("--model", "-m")
    s.add_argument("--language", "-l")
    s.add_argument("--translate", action="store_true", help="translate to English (multilingual Whisper models)")
    s.add_argument(
        "--target-language",
        dest="target_language",
        help="translate into this language instead (implies --translate; Canary, Voxtral)",
    )
    s.add_argument("--format", "-f", choices=["text", "json", "srt", "vtt"], default="text")
    s.add_argument("--hotwords", help="names and terms to favour, comma separated (models that take hotwords)")
    s.add_argument(
        "--no-hotword-spelling", dest="no_hotword_spelling", action="store_true",
        help="leave the transcript's near-misses of the hotwords as heard (by default they are spelt the hotwords' way)",
    )  # fmt: skip
    s.add_argument(
        "--redact",
        help="mask personal information: on (the default_pii model, pii-presidio-patterns unless set: telephone, "
        "e-mail, card and ID numbers, not names), off, or a pii model (pii-gliner-multi or pii-presidio-spacy-en "
        "also mask names); default: the model's setting, else the `redact` setting",
    )
    s.add_argument(
        "--redact-entities",
        dest="redact_entities",
        help="only these entity types, comma separated (PERSON,PHONE_NUMBER,...)",
    )
    s.add_argument(
        "--itn",
        help="write numbers, money, dates and times as figures: on, off or an itn model (default: the model's "
        "setting, else the `itn` setting)",
    )
    s.add_argument(
        "--punctuation",
        help="restore punctuation and capital letters: auto (only if the model writes none), on, off or a "
        "punctuation model (default: the model's setting, else the `punctuation` setting)",
    )
    s.add_argument("--verbose", "-v", action="store_true")
    s.set_defaults(func=cmd_transcribe)

    s = sub.add_parser("align", help="word timestamps of a known text in an audio file (forced alignment)")
    _common(s)
    s.add_argument("file")
    s.add_argument("text", help="what is said in the audio; '-' reads it from stdin, '@file.txt' from a file")
    s.add_argument("--model", "-m", help="an alignment model (default: default_align)")
    s.add_argument("--language", "-l")
    s.add_argument("--format", "-f", choices=["text", "json", "vtt"], default="text")
    s.set_defaults(func=cmd_align)

    s = sub.add_parser("denoise", help="remove background noise from an audio file (speech enhancement)")
    _common(s)
    s.add_argument("file")
    s.add_argument("--output", "-o", required=True)
    s.add_argument("--model", "-m", help="a denoise model (default: default_denoise)")
    s.add_argument("--strength", type=float, default=1.0, help="0 to 1: the enhanced audio mixed with the original")
    s.add_argument("--format", "-f", help="default: from the output file extension")
    s.add_argument("--sample-rate", dest="sample_rate", type=int)
    s.set_defaults(func=cmd_denoise)

    for name, text in (("tags", "sound events in an audio file (music, speech, ...)"), ("emotion", "speech emotion")):
        s = sub.add_parser(name, help=text)
        _common(s)
        s.add_argument("file")
        s.add_argument("--model", "-m")
        s.add_argument("--window", type=float, help="seconds: also window by window")
        s.add_argument("--top-k", dest="top_k", type=int)
        s.add_argument("--threshold", type=float, default=0.1, help="tags: leave out tags below this probability")
        s.add_argument("--json", action="store_true")
        s.set_defaults(func=cmd_classify)

    s = sub.add_parser("decide", help="typed answers (yes/no, a choice, a score) about a recording or a text")
    _common(s)
    s.add_argument("file", nargs="?", help="an audio file (at most 30 s for d1-omni); optional with --text")
    s.add_argument("--text", help="text the questions are about (a transcript, a message); @FILE reads a file")
    s.add_argument("--questions", help='JSON object of questions, or @FILE: {"id": {"type": "choice", ...}}')
    s.add_argument("--ask", action="append", help="a yes/no question (repeatable)")
    s.add_argument("--model", "-m", help="a decision model (default: default_decision)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_decide)

    s = sub.add_parser(
        "intent", help="the speaker's intent and slots in one spoken utterance (spoken language understanding)"
    )
    _common(s)
    s.add_argument("file", help="an audio file: one utterance, at most 30 s")
    s.add_argument("--model", "-m", help="an intent model (default: default_intent)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_intent)

    s = sub.add_parser(
        "classify",
        help="classify an audio file against your own labels (zero-shot, CLAP) or with a trained classifier",
    )
    _common(s)
    s.add_argument("file")
    s.add_argument(
        "--labels", "-l", action="append",
        help='the classes in plain words, comma-separated or repeated: --labels "a dog barking,hold music,speech"',
    )  # fmt: skip
    s.add_argument("--model", "-m", help="a CLAP model (default: default_audio_classify) or a trained classifier")
    s.add_argument("--classifier", "-c", help="a classifier trained with `bolo classifier train`")
    s.add_argument(
        "--prompt", help='the sentence a label is put into, {} marking where (default "This is a sound of {}.")'
    )
    s.add_argument("--window", type=float, help="seconds: also window by window")
    s.add_argument("--hop", type=float, help="seconds between windows (default: the window)")
    s.add_argument("--top-k", dest="top_k", type=int)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_zero_shot)

    s = sub.add_parser(
        "classifier",
        help="classifiers trained from your own labelled clips: train NAME --class LABEL=FOLDER ..., list, show, rm",
        description="A small head (logistic regression or an MLP) trained in seconds on the embeddings of an encoder "
        "(a CLAP model, a speaker-embedding model or an audio tagger), saved as a local model and used with "
        "`bolo classify FILE --classifier NAME` or POST /v1/audio/classify.",
    )
    _common(s)
    s.add_argument("action", choices=["train", "list", "ls", "show", "rm"])
    s.add_argument("name", nargs="?")
    s.add_argument(
        "--class", dest="classes", action="append", metavar="LABEL=FOLDER",
        help="train: a class and the folder (or file) of its example clips; repeat per class",
    )  # fmt: skip
    s.add_argument("--encoder", "-e", help="train: the embedding model (default: default_audio_classify)")
    s.add_argument("--head", choices=["logistic", "mlp"], default="logistic")
    s.add_argument("--replace", action="store_true", help="train: overwrite a classifier with the same name")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_classifier)

    s = sub.add_parser(
        "speakers", help="enrolled speakers: list, enrol NAME FILE..., verify SPEAKER FILE, identify FILE, rm"
    )
    _common(s)
    s.add_argument("action", choices=["list", "enrol", "verify", "identify", "rm"])
    s.add_argument("args", nargs="*")
    s.add_argument("--model", "-m", help="speaker embedder (default: voice_similarity_model)")
    s.add_argument("--threshold", type=float, help="default: the embedder's measured threshold")
    s.set_defaults(func=cmd_speakers)

    s = sub.add_parser("wake", help="wake words and keywords in an audio file (and when they were said)")
    _common(s)
    s.add_argument("file")
    s.add_argument("--model", "-m", help="a wake-word model (default: the default_wake_word setting)")
    s.add_argument(
        "--keyword", "-k", action="append", help="a phrase to look for (repeatable; keyword-spotting models only)"
    )
    s.add_argument("--threshold", type=float, help="0 to 1: lower hears more, and wakes falsely more")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_wake)

    s = sub.add_parser("speak", help="synthesise speech to a file")
    _common(s)
    s.add_argument("text", help="text to speak, or - to read standard input")
    s.add_argument("--output", "-o", required=True)
    s.add_argument("--model", "-m")
    s.add_argument("--voice")
    s.add_argument("--speed", type=float, default=1.0)
    s.add_argument(
        "--instructions",
        help="direction for the delivery in plain words (style, emotion, voice), for models that follow it",
    )
    s.add_argument(
        "--watermark",
        nargs="?",
        const="on",
        metavar="MODEL",
        help="add an inaudible watermark (AudioSeal; or name a watermark model); off by default",
    )
    s.add_argument(
        "--romanised",
        "--romanized",
        choices=["off", "auto", "on"],
        help="write an Indian language typed in Latin letters in the voice's script first (default: the "
        "model's setting, else the `romanised` setting)",
    )
    s.add_argument("--format", "-f", help="default: from the output file extension")
    s.add_argument("--sample-rate", dest="sample_rate", type=int)
    s.add_argument("--verbose", "-v", action="store_true")
    s.set_defaults(func=cmd_speak)

    s = sub.add_parser("dialogue", help="speak a multi-speaker dialogue to a file")
    _common(s)
    s.add_argument("script", help="a file of 'Name: text' lines, or - to read standard input")
    s.add_argument("--output", "-o", required=True)
    s.add_argument("--model", "-m")
    s.add_argument(
        "--voice",
        action="append",
        metavar="NAME=VOICE",
        help="a speaker's voice (a voice of the model, a saved voice, or a reference clip); repeat per speaker",
    )
    s.add_argument(
        "--mode",
        choices=["auto", "native", "stitched"],
        default="auto",
        help="native: the model speaks it in one take; stitched: turn by turn (default: native when it can)",
    )
    s.add_argument("--pause-ms", dest="pause_ms", type=int, default=300, help="silence between stitched turns")
    s.add_argument(
        "--watermark",
        nargs="?",
        const="on",
        metavar="MODEL",
        help="add an inaudible watermark (AudioSeal; or name a watermark model); off by default",
    )
    s.add_argument("--instructions", help="direction for the delivery, for models that follow it")
    s.add_argument("--format", "-f", help="default: from the output file extension")
    s.add_argument("--sample-rate", dest="sample_rate", type=int)
    s.set_defaults(func=cmd_dialogue)

    s = sub.add_parser("convert", help="say the words of a recording in another voice (voice conversion)")
    _common(s)
    s.add_argument("input", help="the speech to convert (WAV, FLAC, MP3, ...)")
    s.add_argument("--output", "-o", required=True)
    s.add_argument("--model", "-m", help="a voice-conversion model (default: default_voice_conversion)")
    s.add_argument(
        "--voice", help="the target: a saved voice, a reference clip (en-short, en-long, hi-short) or a model voice"
    )
    s.add_argument("--reference", help="a recording of the target voice (instead of --voice)")
    s.add_argument(
        "--watermark",
        nargs="?",
        const="on",
        metavar="MODEL",
        help="add an inaudible watermark to the converted speech (AudioSeal; or name a watermark model)",
    )
    s.add_argument("--options", help="the model's request options as JSON, e.g. '{\"num_inference_steps\": 10}'")
    s.add_argument("--format", "-f", help="default: from the output file extension")
    s.add_argument("--sample-rate", dest="sample_rate", type=int)
    s.add_argument("--verbose", "-v", action="store_true")
    s.set_defaults(func=cmd_convert)

    s = sub.add_parser("watermark", help="find the watermark in a recording, or add one")
    _common(s)
    s.add_argument("action", choices=["detect", "embed"])
    s.add_argument("input", help="the recording")
    s.add_argument("--model", "-m", help="a watermark model (default: the watermark_model setting)")
    s.add_argument("--output", "-o", help="embed: where to write the marked recording")
    s.add_argument("--json", action="store_true", help="detect: print the result as JSON")
    s.set_defaults(func=cmd_watermark)

    s = sub.add_parser("bench", help="concurrency sweep against a model (in process)")
    _common(s)
    s.add_argument("--kind", choices=["stt", "tts"], default="stt")
    s.add_argument("--model", "-m")
    s.add_argument("--concurrency", "-c", default="1,2,4,8")
    s.add_argument("--duration", "-d", type=float, default=10.0, help="seconds per concurrency level")
    s.add_argument("--sample", help="built-in sample id (see GET /api/v1/samples)")
    s.add_argument("--mode", choices=["batch", "realtime"], default="batch")
    s.add_argument("--voice")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_bench)

    s = sub.add_parser(
        "voices",
        help="saved voices for models that clone voices: list, add, show, rm, export, import, score",
        description="Saved voices live in <data_dir>/voices. Creating one needs --consent: self (this is my voice) "
        "or permission (I have the speaker's permission).",
    )
    _common(s)
    s.add_argument("action", choices=["list", "ls", "add", "show", "rm", "export", "import", "score"])
    s.add_argument("name", nargs="?", help="add: the voice's name; show/rm/score: its id; import: the .zip")
    s.add_argument("files", nargs="*", help="add: recordings of the person; export: more ids")
    s.add_argument("--consent", choices=["self", "permission"],
                   help="required for add: self = this is my voice; permission = I have the speaker's permission")  # fmt: skip
    s.add_argument("--transcript", help="what is said in the recording (some models use it)")
    s.add_argument("--language", help="language of the voice (a code such as en)")
    s.add_argument("--description")
    s.add_argument("--default-model", dest="default_model", help="model used when a request names no model")
    s.add_argument("--id", help="add: the id (default: from the name)")
    s.add_argument("--output", "-o", help="export: the .zip to write (default bolo-voices.zip)")
    s.add_argument("--replace", action="store_true", help="import: overwrite voices with the same id")
    s.add_argument("--model", "-m", help="score: the model that speaks (default: the voice's default model)")
    s.add_argument("--text", help="score: what to say (default: a test sentence in the voice's language)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_voices)

    s = sub.add_parser(
        "components",
        help="optional components (uccharan, espeak-ng, llama-server, audio.cpp, engine plugins): list, install",
    )
    _common(s)
    s.add_argument("action", choices=["list", "install"])
    s.add_argument("component", nargs="?", default="espeak-ng")
    s.add_argument(
        "--accept-license",
        dest="accept_license",
        action="store_true",
        help="accept the component's licence (GPL-3.0-or-later)",
    )
    s.add_argument(
        "--flavour",
        choices=["cpu", "cuda", "vulkan", "rocm", "pytorch", "mlx", "candle"],
        default=None,
        help="llama-server, audio.cpp: the build to install (default: the one `device` asks for; each build has its "
        "own folder, and the one matching `device` runs); moshi: pytorch (NVIDIA GPU, the default on Linux and "
        "Windows), mlx (Apple silicon, the default there) or candle (Rust, built with cargo); personaplex: pytorch",
    )
    s.add_argument("--url", default=os.environ.get("BOLO_URL", "http://127.0.0.1:8000"))
    s.add_argument("--api-key", dest="api_key", default=os.environ.get("BOLO_API_KEY"))
    s.add_argument("--dry-run", dest="dry_run", action="store_true", help="torch-*: print what would be done")
    s.set_defaults(func=cmd_components)

    s = sub.add_parser(
        "check",
        help="whether a model would run here (and on bigger hardware), without downloading its weights",
    )
    _common(s)
    s.add_argument("model", nargs="?")
    s.add_argument("--tiny", action="store_true", help="also build it tiny (random weights) and load and run it")
    s.add_argument("--all", action="store_true", help="every catalog entry --tiny can build")
    s.add_argument("--install", action="store_true", help="install a missing full-duplex server (several GB)")
    s.add_argument(
        "--allow-remote-code", dest="allow_remote_code", action="store_true",
        help="build remote-code models tiny (their code is checked against the catalog's pins first)",
    )  # fmt: skip
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_check)

    s = sub.add_parser(
        "torch",
        help="the PyTorch build of the bolo-torch plugin's environments: status, or `use cuda` for the GPU build",
    )
    _common(s)
    s.add_argument("action", choices=["status", "use"], nargs="?", default="status")
    s.add_argument("target", nargs="?", help="use: cuda, rocm, xpu or cpu")
    s.add_argument("--dry-run", dest="dry_run", action="store_true", help="print the pip commands only")
    s.add_argument("--latest", action="store_true", help="the newest torch of the index, not the installed version")
    s.add_argument("--url", default=os.environ.get("BOLO_URL", "http://127.0.0.1:8000"))
    s.add_argument("--api-key", dest="api_key", default=os.environ.get("BOLO_API_KEY"))
    s.set_defaults(func=cmd_torch)

    s = sub.add_parser("providers", help="cloud providers (paid cloud APIs; docs/providers.md): list, test")
    _common(s)
    s.add_argument("action", choices=["list", "test"])
    s.add_argument("provider", nargs="?")
    s.set_defaults(func=cmd_providers)

    s = sub.add_parser("keys", help="API keys with scopes, rate limits and quotas: list, create, update, revoke")
    _common(s)
    s.add_argument("action", nargs="?", default="list", choices=["list", "create", "update", "revoke", "delete"])
    s.add_argument("name", nargs="?", help="create: the key's name; update, revoke, delete: its id (key_...)")
    s.add_argument("--scopes", help="comma separated: read, stt, tts, realtime, manage, admin (default: admin)")
    s.add_argument("--rate-limit", dest="rate_limit", type=float, help="requests per minute (0: no limit)")
    s.add_argument("--burst", type=int, help="requests allowed at once (default: the per-minute limit)")
    s.add_argument("--quota", type=int, help="requests per quota period (0: no quota)")
    s.add_argument("--quota-period", dest="quota_period", choices=["day", "month", "total"], help="default: day")
    s.add_argument("--expires-in-days", dest="expires_in_days", type=float)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_keys)

    s = sub.add_parser(
        "pipeline",
        aliases=["pipelines"],
        help="pipelines (docs/pipelines.md): create, list, show, validate, run, rm, templates",
    )
    _common(s)
    s.add_argument("action", choices=["create", "update", "list", "show", "validate", "run", "rm", "templates",
                                      "secret"])  # fmt: skip
    s.add_argument("target", nargs="?", help="a pipeline file (JSON or YAML) or a saved pipeline's id")
    s.add_argument("input", nargs="?", help="run: the recording")
    s.add_argument("--template", help="create, validate: start from a template (bolo pipeline templates)")
    s.add_argument("--id", help="create, update: the pipeline's id (default: the file's, else from its name)")
    s.add_argument("--version", type=int, help="show, run: an older version")
    s.add_argument("--text", help="run: a text input (input.text)")
    s.add_argument("--var", action="append", help="run: name=value, overriding the pipeline's vars (repeatable)")
    s.add_argument("--format", choices=["yaml", "json"], default="yaml", help="show: the format")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_pipeline)

    s = sub.add_parser("telephony", help="phone calls (docs/telephony.md): status, simulate")
    _common(s)
    s.add_argument("action", choices=["status", "simulate"])
    s.add_argument("--scenario", action="append", help="a built-in scenario or a JSON file (repeatable); default basic")
    s.add_argument("--all", action="store_true", help="run every built-in scenario")
    s.add_argument("--provider", default="twilio", choices=["twilio", "plivo", "telnyx", "exotel"],
                   help="whose protocol the fake provider speaks")  # fmt: skip
    s.add_argument("--agent", help="the agent to call (default: telephony.default_agent)")
    s.add_argument("--noise-db", dest="noise_db", type=float, help="background noise, as a signal-to-noise ratio in dB")
    s.add_argument("--direct", action="store_true", help="skip the webhook and WebSocket: straight into the session")
    s.add_argument("--json", action="store_true", help="print the full reports as JSON")
    s.set_defaults(func=cmd_telephony)

    s = sub.add_parser(
        "recommend",
        help="describe this machine and rank the catalog's models for it (advice only: nothing is restricted)",
    )
    _common(s)
    s.add_argument("--task", help="stt, tts, diarization, vad, turn, separation or speech-to-speech")
    s.add_argument("--language", help="only models that cover this language (a code such as en or hi)")
    s.add_argument("--commercial", action="store_true", help="only models whose licence allows commercial use")
    s.add_argument("--local-only", dest="local_only", action="store_true", help="leave cloud models out")
    s.add_argument("--realtime", action="store_true", help="rank for live speech (stricter speed levels)")
    s.add_argument("--batch", action="store_true", help="rank for files and voice-over: the most capable that keeps up")
    s.add_argument("--max-size-mb", dest="max_size_mb", type=float, help="only models with a download up to this size")
    s.add_argument("--use", help="a whole setup instead of one task: live, files or voiceover")
    s.add_argument("--cloud", action="store_true", help="with --use: let cloud models be proposed too")
    s.add_argument("--limit", type=int, default=15, help="rows to print for a task (default 15)")
    s.add_argument("--all", action="store_true", help="print every model of the task, the least suitable last")
    s.add_argument("--why", action="store_true", help="print the reason for every row, not only the recommended ones")
    s.add_argument("--benchmark", action="store_true",
                   help="first time a tiny fixed workload (a few seconds) and store the result in the data directory")  # fmt: skip
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_recommend)

    s = sub.add_parser("doctor", help="check engines, codecs, components, the language model and the data directory")
    _common(s)
    s.add_argument("--network", action="store_true", help="also check that Hugging Face is reachable")
    s.set_defaults(func=cmd_doctor)
    return p


def utf8_stdio() -> None:
    """Read and write UTF-8 on standard input, output and error on every platform. Python on Windows otherwise uses
    the legacy code page for a pipe or a file redirect (cp1252, cp437, ...), which cannot write Devanagari or other
    non-Latin text (``UnicodeEncodeError``). A Windows console is unaffected (Python writes it as UTF-16)."""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None and str(getattr(stream, "encoding", "")).lower().replace("-", "") != "utf8":
            with contextlib.suppress(Exception):  # a replaced stream (pytest's capture, an IDE) keeps its own
                reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    try:
        return int(args.func(args))
    except BoloError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
