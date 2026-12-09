#!/usr/bin/env python3
"""Build and install a Deyta monitor with a specific default, approved origin."""
import argparse
import ipaddress
import json
import re
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
LOOPBACK = {"localhost", "127.0.0.1", "::1"}


def origin(raw):
    parts = urlsplit(raw.strip())
    host = parts.hostname
    if (parts.scheme not in {"http", "https"} or not host or parts.path.rstrip("/")
            or any(c in raw for c in "?#@\\") or parts.username is not None):
        raise ValueError("provide a server origin, without a path, query, fragment or credentials")
    if host != "::1" and (not re.fullmatch(r"[a-z0-9.-]+", host) or
                          any(not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", label)
                              for label in host.split("."))):
        raise ValueError("unsupported hostname")
    # Only IPv4, DNS names, and IPv6 loopback are accepted by the app input.
    if ":" in host and ipaddress.ip_address(host) != ipaddress.IPv6Address("::1"):
        raise ValueError("only IPv6 loopback is supported")
    if parts.scheme == "http" and host not in LOOPBACK:
        raise ValueError("use HTTPS for remote servers or an SSH tunnel with a loopback URL")
    default = 443 if parts.scheme == "https" else 80
    port = parts.port if parts.port is not None else default
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    name = f"[{host}]" if ":" in host else host
    address = name if port == default else f"{name}:{port}"
    return f"{parts.scheme}://{address}", address


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="default Deyta server origin")
    parser.add_argument("--allow", action="append", default=[], help="approve another origin (repeatable)")
    args = parser.parse_args()
    try:
        url, address = origin(args.url)
        extra = [origin(v)[1] for v in args.allow]
    except ValueError as e:
        parser.error(str(e))
    manifest = (ROOT / "app.toml").read_text()
    approved = tomllib.loads(manifest)["net"]["hosts"]
    hosts = list(dict.fromkeys([*approved, address, *extra]))
    with tempfile.TemporaryDirectory(prefix="deyta-monitor-") as temp:
        dest = Path(temp)
        for name in ("window.yaml", "fixtures", "types", "tsconfig.json", "web"):
            source = ROOT / name
            if source.is_dir():
                shutil.copytree(source, dest / name)
            else:
                shutil.copyfile(source, dest / name)
        script = (ROOT / "app.ts").read_text()
        (dest / "app.toml").write_text(re.sub(r"^hosts = .*", f"hosts = {json.dumps(hosts)}", manifest, count=1, flags=re.M))
        (dest / "app.ts").write_text(re.sub(r"^const DEFAULT_URL = .*;", f"const DEFAULT_URL = {json.dumps(url)};", script, count=1, flags=re.M))
        return subprocess.run(["dream", "app", "install", str(dest), "--dev"], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
