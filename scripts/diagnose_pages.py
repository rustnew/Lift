#!/usr/bin/env python3
"""Collect public DNS, TLS and HTTP evidence without changing Pages settings."""
import argparse
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import urllib.error
import urllib.request
from urllib.parse import urlencode, urlsplit


def request(url, accept="text/html"):
    req = urllib.request.Request(url, headers={"User-Agent": "LIFT-connectivity-check", "Accept": accept, "Cache-Control": "no-cache"})
    return urllib.request.urlopen(req, timeout=25)


def diagnose(url):
    host = urlsplit(url).hostname
    report = {"url": url, "platform": platform.platform(), "checked_at": datetime.now(timezone.utc).isoformat()}
    try:
        report["system_dns"] = sorted({entry[4][0] for entry in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)})
    except OSError as error:
        report["system_dns_error"] = str(error)
    report["public_dns"] = {}
    addresses = set()
    for provider, endpoint in (("Google", "https://dns.google/resolve"), ("Cloudflare", "https://cloudflare-dns.com/dns-query")):
        for record_type in ("A", "AAAA"):
            key = f"{provider}/{record_type}"
            try:
                with request(endpoint + "?" + urlencode({"name": host, "type": record_type}), "application/dns-json") as response:
                    answer = json.load(response)
                rows = answer.get("Answer", [])
                report["public_dns"][key] = {"status": answer["Status"], "answers": rows}
                addresses.update(row["data"] for row in rows if row["type"] == 1)
            except (OSError, ValueError, KeyError) as error:
                report["public_dns"][key] = {"error": str(error)}
    try:
        with request(url) as response:
            body = response.read(2 * 1024 * 1024).decode("utf-8", errors="replace")
            title = re.search(r"<title>(.*?)</title>", body, re.S | re.I)
            report["http"] = {
                "status": response.status,
                "final_url": response.url,
                "title": html.unescape(title[1]) if title else None,
                "headers": {name: response.headers.get(name) for name in ("server", "cache-control", "x-github-request-id", "content-type")},
            }
    except urllib.error.HTTPError as error:
        report["http"] = {"status": error.code, "error": str(error)}
    except OSError as error:
        report["http"] = {"error": str(error)}
    report["direct_ipv4"] = {}
    for address in sorted(addresses)[:4]:
        try:
            result = subprocess.run([
                "curl", "--silent", "--show-error", "--location", "--max-time", "20",
                "--resolve", f"{host}:443:{address}", "--output", os.devnull,
                "--write-out", "%{json}", url,
            ], capture_output=True, text=True, timeout=25)
            data = json.loads(result.stdout)
            report["direct_ipv4"][address] = {key: data.get(key) for key in ("http_code", "remote_ip", "errormsg", "time_total")}
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            report["direct_ipv4"][address] = {"error": str(error)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="https://rustnew.github.io/Lift/")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if urlsplit(args.url).scheme != "https" or not urlsplit(args.url).hostname:
        raise ValueError("Expected the HTTPS Pages URL")
    report = diagnose(args.url)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if report.get("http", {}).get("status") != 200:
        raise SystemExit("The public entry point did not return HTTP 200")


if __name__ == "__main__":
    main()
