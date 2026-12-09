#!/usr/bin/env python3
"""Loopback-only fixture server for an end-to-end Dreamer smoke test."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEMO = json.loads((Path(__file__).parent / "fixtures/load.json").read_text())


class Handler(BaseHTTPRequestHandler):
    def reply(self, payload, status=200):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/projects":
            self.reply({"object": "list", "data": DEMO["projects"]})
        elif self.path == "/v1/projects/prj_support/experiments":
            self.reply({"object": "list", "data": [{"experiment": r} for r in DEMO["runs"]]})
        elif self.path == "/v1/projects/prj_router/experiments":
            self.reply({"object": "list", "data": []})
        elif self.path in {"/v1/projects/prj_support/train/summary", "/v1/projects/prj_support/evals/summary"}:
            key = "train" if "/train/" in self.path else "eval"
            self.reply(DEMO[key]["data"])
        elif self.path in {"/v1/projects/prj_router/train/summary", "/v1/projects/prj_router/evals/summary"}:
            kind = "train_summary" if "/train/" in self.path else "eval_summary"
            self.reply({"object": kind, "sentences": []})
        else:
            self.reply({"error": "not found"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        if self.path != "/v1/projects/prj_support/reads" or not 0 < n < 1024:
            self.reply({"error": "unexpected request"}, 404)
            return
        read = json.loads(self.rfile.read(n))
        if read != {"operation": "trainctl_status_live", "input": {"experiment": "exp_local"}}:
            self.reply({"error": "unexpected read"}, 400)
            return
        self.reply({"object": "read_result", "envelope": {"ok": True, "result": DEMO["live"]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=14780, type=int)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Serving example API data on http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()
