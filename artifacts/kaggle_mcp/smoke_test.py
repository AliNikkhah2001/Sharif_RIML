#!/usr/bin/env python3
"""Smoke-test official Kaggle MCP (https://www.kaggle.com/mcp)."""
from __future__ import annotations
import json, os, sys, urllib.request
from pathlib import Path

TOKEN = Path.home().joinpath(".kaggle/access_token").read_text().strip()

class KaggleMcp:
    def __init__(self):
        self.sid = None
        self.call_raw({"jsonrpc":"2.0","id":1,"method":"initialize","params":{
            "protocolVersion":"2024-11-05","capabilities":{},
            "clientInfo":{"name":"kaggle-mcp-smoke","version":"0.1"}}})
        self.call_raw({"jsonrpc":"2.0","method":"notifications/initialized"}, notify=True)

    def call_raw(self, payload, notify=False):
        data = json.dumps(payload).encode()
        req = urllib.request.Request("https://www.kaggle.com/mcp", data=data, method="POST")
        req.add_header("Authorization", f"Bearer {TOKEN}")
        req.add_header("Content-Type", "application/json")
        req.add_header("Accept", "application/json, text/event-stream")
        if self.sid:
            req.add_header("Mcp-Session-Id", self.sid)
        with urllib.request.urlopen(req, timeout=90) as r:
            sid = r.headers.get("mcp-session-id") or r.headers.get("Mcp-Session-Id")
            if sid:
                self.sid = sid
            body = r.read().decode()
        if notify:
            return None
        for line in body.splitlines():
            if line.startswith("data: "):
                return json.loads(line[6:])
        return json.loads(body) if body.strip().startswith("{") else body

    def tool(self, name, request):
        return self.call_raw({"jsonrpc":"2.0","id":10,"method":"tools/call",
                              "params":{"name":name,"arguments":{"request":request}}})

def main(argv):
    owner = argv[1] if len(argv) > 1 else "alinikkhah2001"
    slug = argv[2] if len(argv) > 2 else "reno-teacher-fresh12-0-of-2"
    mcp = KaggleMcp()
    tools = mcp.call_raw({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}})
    names = sorted(t["name"] for t in tools["result"]["tools"])
    print(f"tools: {len(names)}")
    st = mcp.tool("get_notebook_session_status", {"userName": owner, "kernelSlug": slug})
    print("status:", st)
    info = mcp.tool("get_notebook_info", {"userName": owner, "kernelSlug": slug})
    text = info["result"]["content"][0]["text"]
    meta = json.loads(text).get("metadata", {})
    print("kernel id:", meta.get("id"), "version:", meta.get("current_version_number"))
    out = mcp.tool("list_notebook_session_output", {"userName": owner, "kernelSlug": slug, "pageSize": 20, "hasPageSize": True})
    print("output:", out["result"]["content"][0]["text"][:500])
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
