#!/usr/bin/env python3
"""Check rendered BAIR media URLs and local assets at their upload destination."""

import argparse
import concurrent.futures
import fcntl
import json
import re
import subprocess
import threading
import time
import tempfile
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

BASE = "https://bair.berkeley.edu/static/blog/"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".avif", ".ico"}


def canonical_url(value):
    parts = urlsplit(value.strip())
    if parts.hostname != "bair.berkeley.edu" or not parts.path.startswith("/static/blog/"):
        return None
    path = quote(unquote(parts.path), safe="/!$&'()*+,;=:@-._~")
    return urlunsplit(("https", "bair.berkeley.edu", path, parts.query, ""))


class Inventory:
    def __init__(self):
        self.urls = {}
        self.other_urls = set()
        self.references = []

    def add(self, value, source, role="media", local_file=None):
        if not value or value.startswith(("data:", "blob:", "#")):
            return
        if local_file is None:
            self.references.append((value, source))
        url = canonical_url(value)
        if url is None:
            self.other_urls.add(value)
            return
        entry = self.urls.setdefault(url, {"sources": set(), "roles": set()})
        entry["sources"].add(source)
        entry["roles"].add(role)
        if local_file is not None:
            entry["local_file"] = str(local_file)
            entry["expected_bytes"] = local_file.stat().st_size


class MediaParser(HTMLParser):
    def __init__(self, inventory, source):
        super().__init__(convert_charrefs=True)
        self.inventory, self.source = inventory, source

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in ("img", "video", "source", "iframe", "image"):
            for key in ("src", "poster", "href", "xlink:href"):
                role = "image" if tag in ("img", "image") or key == "poster" else "media"
                self.inventory.add(attrs.get(key), self.source, role)
            if attrs.get("srcset") and not attrs["srcset"].startswith("data:"):
                for candidate in attrs["srcset"].split(","):
                    if candidate.strip():
                        self.inventory.add(candidate.strip().split()[0], self.source, "image")
        if tag == "meta" and (
            attrs.get("property", "") in ("og:image", "og:image:url", "og:image:secure_url")
            or attrs.get("name") == "twitter:image"
        ):
            self.inventory.add(attrs.get("content"), self.source, "image")
        for value in re.findall(r"url\(['\"]?([^)'\"]+)", attrs.get("style", "")):
            self.inventory.add(value, self.source, "image")


def inventory_for(site, assets):
    inventory = Inventory()
    for page in sorted(site.rglob("*.html")):
        if "assets" not in page.relative_to(site).parts:
            MediaParser(inventory, str(page)).feed(page.read_text(errors="replace"))
    for path in sorted(assets.rglob("*")):
        if path.is_file() and path.name != ".DS_Store":
            role = "image" if path.suffix.lower() in IMAGE_EXTENSIONS else "asset"
            inventory.add(BASE + quote(path.relative_to(assets).as_posix()), str(path), role, path)
    return inventory


def new_asset_paths(assets, base):
    """Include committed, working-tree, and untracked asset changes since base."""
    tracked = subprocess.check_output(
        ["git", "diff", "--name-only", "-z", "--diff-filter=ACMR", base, "--", str(assets)]
    )
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "-z", "--", str(assets)]
    )
    return {Path(name.decode()).relative_to(assets).as_posix()
            for name in (tracked + untracked).split(b"\0")
            if name and Path(name.decode()).is_file() and Path(name.decode()).name != ".DS_Store"}


def check_reference_paths(inventory, selected):
    issues = []
    for value, source in inventory.references:
        parts = urlsplit(value)
        if parts.hostname not in (None, "bair.berkeley.edu", "bairblog.github.io", "localhost", "127.0.0.1"):
            continue
        path = unquote(parts.path)
        relative = None
        for prefix in ("/static/blog/", "/blog/assets/", "/assets/", "assets/"):
            if path.startswith(prefix):
                relative = path[len(prefix):]
                break
        if relative in selected and not (
            parts.scheme == "https" and parts.hostname == "bair.berkeley.edu"
            and path == "/static/blog/" + relative
        ):
            issues.append({"source": source, "url": value,
                           "expected": BASE + quote(relative)})
    return issues


class Pacer:
    def __init__(self, interval):
        self.interval, self.next_request = interval, 0.0
        self.lock = threading.Lock()

    def wait(self):
        while True:
            with self.lock:
                delay = self.next_request - time.monotonic()
                if delay <= 0:
                    self.next_request = time.monotonic() + self.interval
                    return
            time.sleep(min(delay, 1))

    def backoff(self, delay):
        with self.lock:
            self.next_request = max(self.next_request, time.monotonic() + delay)


def read_headers(text):
    headers = {}
    for line in text.splitlines():
        if line.startswith("HTTP/"):
            headers = {}
        elif ":" in line:
            key, value = line.split(":", 1)
            headers[key.lower()] = value.strip()
    return headers


def retry_delay(value):
    try:
        return max(60, float(value))
    except (TypeError, ValueError):
        try:
            return max(60, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError):
            return 60


def classify(status, headers, entry, error):
    if status == 429:
        return "rate_limited"
    if status == 403:
        return "forbidden"
    if status == 404:
        return "missing"
    if error or not 200 <= status < 300:
        return "request_failed"
    mime = headers.get("content-type", "").split(";", 1)[0].lower()
    if "image" in entry["roles"] and mime and not (
        mime.startswith("image/") or mime == "application/octet-stream"
    ):
        return "not_an_image"
    length = headers.get("content-length")
    if length and length.isdigit():
        if int(length) == 0:
            return "empty"
        if "expected_bytes" in entry and int(length) != entry["expected_bytes"]:
            return "size_mismatch"
    return "ok"


def check(url, entry, pacer):
    for attempt in range(2):
        pacer.wait()
        response = subprocess.run(
            ["curl", "--silent", "--show-error", "--location", "--head", "--max-time", "25",
             "--write-out", "\nCHECK_STATUS:%{http_code}", url],
            capture_output=True, text=True,
        )
        output, _, code = response.stdout.rpartition("\nCHECK_STATUS:")
        status = int(code) if code.isdigit() else 0
        headers = read_headers(output)
        error = response.stderr.strip() if response.returncode else ""
        if status == 429 and attempt == 0:
            delay = retry_delay(headers.get("retry-after"))
            print(f"Rate limited; pausing requests for {delay:.0f}s.", flush=True)
            pacer.backoff(delay)
            continue
        result = classify(status, headers, entry, error)
        return {"url": url, "result": result, "http_status": status,
                "content_type": headers.get("content-type"), "content_length": headers.get("content-length"),
                "error": error, **{k: sorted(v) if isinstance(v, set) else v for k, v in entry.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=Path("_site"))
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--report", type=Path, default=Path(".tmp-asset-check/new-assets.json"))
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--scope", choices=("new", "all"), default="new")
    parser.add_argument("--base", default="origin/production^1",
                        help="Compare asset changes against this revision (default: previous production revision).")
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    if not (args.site / "index.html").is_file() or not args.assets.is_dir():
        parser.error("Build the site first and provide the assets directory.")
    if args.interval < 0.25:
        parser.error("Use an interval of at least 0.25 seconds to avoid request bursts.")
    inventory = inventory_for(args.site, args.assets)
    if args.scope == "new":
        try:
            selected = new_asset_paths(args.assets, args.base)
        except subprocess.CalledProcessError:
            parser.error(f"Cannot compare against {args.base}; fetch production or set --base explicitly.")
        selected_urls = {BASE + quote(path) for path in selected}
        inventory.urls = {url: entry for url, entry in inventory.urls.items() if url in selected_urls}
        print(f"Scope: new/changed assets since {args.base} (not the historical archive).", flush=True)
    else:
        selected = {p.relative_to(args.assets).as_posix() for p in args.assets.rglob("*") if p.is_file()}
    path_issues = check_reference_paths(inventory, selected)
    uploads = sum("local_file" in entry for entry in inventory.urls.values())
    print(f"Checking {len(inventory.urls)} distinct BAIR-hosted URLs, including {uploads} upload files.", flush=True)
    print(f"Rendered reference paths: {len(path_issues)} issue(s).", flush=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    results = []
    started = datetime.now(timezone.utc).isoformat()

    def save(complete=False):
        report = {"started_at": started, "complete": complete, "total": len(inventory.urls),
                  "scope": args.scope, "base": args.base, "path_issues": path_issues,
                  "upload_files": uploads, "results": sorted(results, key=lambda r: r["url"]),
                  "other_references_not_checked": sorted(inventory.other_urls)}
        args.report.write_text(json.dumps(report, indent=2) + "\n")

    if args.inventory_only:
        save()
        return 0
    # Avoid duplicate scans when the terminal and an agent run this together.
    audit_lock = open(Path(tempfile.gettempdir()) / "bair-asset-audit.lock", "w")
    try:
        fcntl.flock(audit_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("An asset audit is already running; wait for that check to finish.")
    save()
    pacer = Pacer(args.interval)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(check, url, entry, pacer) for url, entry in sorted(inventory.urls.items())]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            if result["result"] != "ok":
                print(f"{result['result']}: HTTP {result['http_status']} {result['url']}", flush=True)
            if len(results) % 25 == 0:
                save()
                print(f"Checked {len(results)}/{len(futures)}; {sum(r['result'] != 'ok' for r in results)} issues.", flush=True)
    save(complete=True)
    issues = [r for r in results if r["result"] != "ok"]
    print(f"Finished: {len(results) - len(issues)} passed; {len(issues)} issues. Report: {args.report}", flush=True)
    return 1 if issues or path_issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
