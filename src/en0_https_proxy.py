#!/usr/bin/env python3
"""Tiny local HTTPS CONNECT proxy that forces outbound traffic out Wi-Fi (en0).

Happ/utun4 is the default route; Kaggle edge-blocks that datacenter egress (HTTP 403).
`source_address=` alone is not enough on macOS — destination still routes via utun4.
This proxy sets Darwin `IP_BOUND_IF` so CONNECT upstreams leave on en0.

Point HTTPS_PROXY/HTTP_PROXY at this process for the Kaggle CLI.
"""
from __future__ import annotations

import argparse
import select
import socket
import subprocess
import sys

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Darwin IP_BOUND_IF (netinet/in.h)
IP_BOUND_IF = getattr(socket, "IP_BOUND_IF", 25)


def en0_ipv4(iface: str = "en0") -> str:
    out = subprocess.check_output(["/sbin/ifconfig", iface], text=True)
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("inet ") and "inet6" not in line:
            return line.split()[1]
    raise RuntimeError(f"no IPv4 on {iface}")


def connect_via_iface(host: str, port: int, iface: str, timeout: float) -> socket.socket:
    idx = socket.if_nametoindex(iface)
    # Resolve first (system DNS); then bind socket to iface before connect.
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    last_err: OSError | None = None
    for family, socktype, proto, _, sockaddr in infos:
        if family not in (socket.AF_INET, socket.AF_INET6):
            continue
        sock = socket.socket(family, socktype, proto)
        sock.settimeout(timeout)
        try:
            if family == socket.AF_INET:
                sock.setsockopt(socket.IPPROTO_IP, IP_BOUND_IF, idx)
            else:
                # IPV6_BOUND_IF = 125 on Darwin
                sock.setsockopt(socket.IPPROTO_IPV6, getattr(socket, "IPV6_BOUND_IF", 125), idx)
            sock.connect(sockaddr)
            return sock
        except OSError as e:
            last_err = e
            try:
                sock.close()
            except OSError:
                pass
    raise OSError(f"connect_via_iface failed for {host}:{port}: {last_err}")


class _Handler(BaseHTTPRequestHandler):
    iface: str = "en0"
    timeout_s: float = 90.0

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def do_CONNECT(self) -> None:  # noqa: N802
        try:
            host, port_s = self.path.split(":")
            port = int(port_s)
        except Exception:
            self.send_error(400, "bad CONNECT target")
            return
        try:
            upstream = connect_via_iface(host, port, self.iface, self.timeout_s)
        except OSError as e:
            self.send_error(502, f"upstream connect failed: {e}")
            return
        self.send_response(200, "Connection Established")
        self.end_headers()
        self.connection.setblocking(False)
        upstream.setblocking(False)
        sockets = [self.connection, upstream]
        try:
            while True:
                r, _, x = select.select(sockets, [], sockets, self.timeout_s)
                if x or not r:
                    break
                for sock in r:
                    other = upstream if sock is self.connection else self.connection
                    try:
                        data = sock.recv(65536)
                    except OSError:
                        data = b""
                    if not data:
                        return
                    try:
                        other.sendall(data)
                    except OSError:
                        return
        finally:
            try:
                upstream.close()
            except OSError:
                pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--iface", default="en0")
    args = ap.parse_args()
    ip = en0_ipv4(args.iface)
    _Handler.iface = args.iface

    class _Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    httpd = _Server((args.bind, args.port), _Handler)
    print(
        f"en0_https_proxy listening on {args.bind}:{args.port} iface={args.iface} ip={ip}",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
