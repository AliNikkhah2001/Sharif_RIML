#!/usr/bin/env python3
"""Run the Kaggle CLI with Darwin IP_BOUND_IF on Wi-Fi (en0).

Happ/utun4 is the default route; Kaggle edge-blocks that egress (HTTP 403) and
the local CONNECT proxy can drop large SaveKernel bodies. Binding sockets to
en0 with IP_BOUND_IF restores status/push/output without a userspace proxy.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

IFACE = os.environ.get("RIML_EN0_IFACE", "en0")
IP_BOUND_IF = getattr(socket, "IP_BOUND_IF", 25)
IPV6_BOUND_IF = getattr(socket, "IPV6_BOUND_IF", 125)


def _patch_ip_bound_if(iface: str) -> None:
    idx = socket.if_nametoindex(iface)
    orig = socket.create_connection

    def create_connection(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None):  # type: ignore[attr-defined]
        host, port = address
        err: OSError | None = None
        for family, socktype, proto, _, sockaddr in socket.getaddrinfo(
            host, port, type=socket.SOCK_STREAM
        ):
            if family not in (socket.AF_INET, socket.AF_INET6):
                continue
            sock = socket.socket(family, socktype, proto)
            try:
                if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:  # type: ignore[attr-defined]
                    sock.settimeout(timeout)
                if family == socket.AF_INET:
                    sock.setsockopt(socket.IPPROTO_IP, IP_BOUND_IF, idx)
                else:
                    sock.setsockopt(socket.IPPROTO_IPV6, IPV6_BOUND_IF, idx)
                sock.connect(sockaddr)
                return sock
            except OSError as e:
                err = e
                try:
                    sock.close()
                except OSError:
                    pass
        if err:
            raise err
        return orig(address, timeout, source_address)

    socket.create_connection = create_connection  # type: ignore[assignment]


def _prep_account_env(slot: str) -> None:
    home = Path.home()
    accounts = home / ".kaggle/accounts"
    os.environ.pop("KAGGLE_API_TOKEN", None)
    # Never inherit a broken local HTTPS proxy for this path.
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        os.environ.pop(k, None)

    if slot in ("tertiary", "quaternary") or (accounts / slot / "kaggle.json").is_file():
        cfg = accounts / slot
        kj = cfg / "kaggle.json"
        if not kj.is_file():
            raise FileNotFoundError(kj)
        import json

        data = json.loads(kj.read_text())
        os.environ["KAGGLE_CONFIG_DIR"] = str(cfg)
        os.environ["KAGGLE_USERNAME"] = data["username"]
        os.environ["KAGGLE_KEY"] = data["key"]
        for name in ("access_token", "access_token.txt", "mcp_access_token", "credentials.json"):
            src = home / ".kaggle" / name
            if src.is_file():
                bak = home / ".kaggle" / f"{name}.__en0_{os.getpid()}"
                src.rename(bak)
                os.environ.setdefault("RIML_EN0_SHADOW", "")
                os.environ["RIML_EN0_SHADOW"] += f"{bak}:{src};"
        return

    if slot == "secondary":
        tok = accounts / "secondary" / "access_token"
        if not tok.is_file():
            raise FileNotFoundError(tok)
        os.environ["KAGGLE_API_TOKEN"] = tok.read_text().strip()
        os.environ.pop("KAGGLE_USERNAME", None)
        os.environ.pop("KAGGLE_KEY", None)
        return

    # primary: prefer token if present else default config
    tok = accounts / "primary" / "access_token"
    if tok.is_file():
        os.environ["KAGGLE_API_TOKEN"] = tok.read_text().strip()
        os.environ.pop("KAGGLE_USERNAME", None)
        os.environ.pop("KAGGLE_KEY", None)


def _restore_shadow() -> None:
    blob = os.environ.pop("RIML_EN0_SHADOW", "")
    for pair in blob.split(";"):
        if not pair or ":" not in pair:
            continue
        bak, src = pair.split(":", 1)
        bak_p, src_p = Path(bak), Path(src)
        if bak_p.is_file() and not src_p.exists():
            bak_p.rename(src_p)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: run_kaggle_via_en0.py <slot> <kaggle-args...>", file=sys.stderr)
        return 2
    slot, kargs = args[0], args[1:]
    # Ensure www host patch.
    root = Path(__file__).resolve().parents[1]
    patch = root / "artifacts/kaggle_accounts/patch_kaggle_api_host.py"
    if patch.is_file():
        subprocess.run([sys.executable, str(patch)], check=False, capture_output=True)
    _patch_ip_bound_if(IFACE)
    try:
        _prep_account_env(slot)
        from kaggle.cli import main as kaggle_main

        sys.argv = ["kaggle", *kargs]
        try:
            kaggle_main()
            return 0
        except SystemExit as e:
            code = e.code
            return int(code) if isinstance(code, int) else (0 if code is None else 1)
    finally:
        _restore_shadow()


if __name__ == "__main__":
    raise SystemExit(main())
