#!/usr/bin/env python3
"""bun-serve/codec_worker.py  –  JSON-RPC tokenizer worker for bun-serve.

Reads newline-delimited JSON-RPC requests on stdin, writes responses to stdout.
Starts once at server boot; accepts ``--tokenizer-dir`` and ``--arch`` on the CLI.
"""
import argparse
import json
import signal
import sys
import os

# ------------------------------------------------------------------ imports
# The serve directory is where frontend.py lives next to server.py / conftest.py.
# We need it in order to reach ChatTemplate and _inject_qwen4_xml_hint.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "terminal", "serve"))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from strata_tokenizer import Tokenizer  # noqa: E402
from frontend import ChatTemplate, _inject_qwen4_xml_hint  # noqa: E402

# ------------------------------------------------------------------ globals
_shutdown = False
_tok = None
_tpl = None
_arch = None
_EOS_IDS: set[int] | None = None  # lazily built from tokenizer on first decode
_EOS_STRINGS = ("<|im_end|>", "<|endoftext|>")


def _signal_handler(_sig, _frame):
    global _shutdown
    _shutdown = True


def _read_line():
    line = sys.stdin.readline()
    if not line:
        return None
    return line.rstrip("\n\r")


def _send(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _rpc_encode(params):
    messages = params.get("messages")
    tools = params.get("tools")
    kwargs = params.get("kwargs", {})
    if not isinstance(messages, list) or len(messages) == 0:
        return {"error": "messages must be a non-empty array"}
    try:
        if _arch == "qwen4exp" and tools:
            _inject_qwen4_xml_hint(messages)
        prompt_text = _tpl.render(messages, tools=tools or None, add_generation_prompt=True, arch=_arch, **kwargs)
        token_ids = _tok.encode(prompt_text, parse_special=True)
        return {"tokens": token_ids, "prompt_text": prompt_text}
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def _build_eos_ids():
    """Lazily build a set of EOS token IDs from the current tokenizer."""
    global _EOS_IDS
    if _EOS_IDS is not None:
        return
    _EOS_IDS = set()
    for s in _EOS_STRINGS:
        enc = _tok.encode(s, parse_special=True)
        if len(enc) == 1:
            _EOS_IDS.add(enc[0])


def _rpc_decode(params):
    ids = params.get("ids")
    if not isinstance(ids, (list, tuple)):
        return {"error": "ids must be an array"}
    try:
        _build_eos_ids()
        # Filter out EOS / end-of-sequence token IDs before decoding
        filtered_ids = [t for t in ids if t not in _EOS_IDS]
        if not filtered_ids:
            return {"text": ""}
        text = _tok.decode(filtered_ids)
        # Also strip any residual EOS string fragments from decoded output
        for es in _EOS_STRINGS:
            text = text.replace(es, "")
        return {"text": text}
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def main():
    global _tok, _tpl, _arch, _shutdown

    parser = argparse.ArgumentParser(description="JSON-RPC tokenizer worker")
    parser.add_argument("--tokenizer-dir", required=True, help="Path to the tokenizer directory")
    parser.add_argument("--arch", default=None, help="Model architecture (e.g. qwen4exp)")
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)

    # Load tokenizer once at boot
    _tok = Tokenizer.from_dir(args.tokenizer_dir)

    # Build ChatTemplate – look for chat_template.jinja next to the tokenizer dir
    tpl_path = os.path.join(args.tokenizer_dir, "chat_template.jinja")
    if not os.path.isfile(tpl_path):
        # Fallback: use the repo's bundled template
        tpl_path = os.path.join(_ROOT, "chat_template.jinja")
    _tpl = ChatTemplate(tpl_path)
    _arch = args.arch

    # Main loop: read JSON-RPC requests line-by-line
    while not _shutdown:
        raw = _read_line()
        if raw is None:
            break  # EOF
        try:
            req = json.loads(raw)
        except json.JSONDecodeError:
            _send({"jsonrpc": "2.0", "error": {"code": -32700, "message": "invalid JSON"}, "id": None})
            continue

        method = req.get("method")
        params = req.get("params", {})
        rid = req.get("id")

        if method == "encode":
            result = _rpc_encode(params)
        elif method == "decode":
            result = _rpc_decode(params)
        else:
            result = {"error": f"unknown method: {method}"}

        _send({"jsonrpc": "2.0", "result": result, "id": rid})

    # Graceful exit on SIGTERM/SIGINT
    _send({"jsonrpc": "2.0", "result": {"status": "exiting"}, "id": None})


if __name__ == "__main__":
    main()
