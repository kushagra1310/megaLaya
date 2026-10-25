#!/usr/bin/env python3
"""Puts julia-cuda's binary and C library for this GPU in kernels/julia-cuda/dist/, from its CI or
built here. Standard library only.

    scripts/julia_cuda.py fetch [--tier sm_89]   CI artifacts of the submodule's commit
    scripts/julia_cuda.py build [--tier sm_89]   make dist in julia-cuda's nix shell

fetch needs a GitHub token that can read the repository's Actions (artifact downloads need one
even for public repositories): $GITHUB_TOKEN, or the file in $GITHUB_TOKEN_FILE. It looks for a
successful run of the submodule's exact commit, so the library matches the checked-out source;
push julia-cuda first (or build). The tier defaults to the newest this GPU runs (nvidia-smi).

Outputs: kernels/julia-cuda/dist/julia-cuda-<tier> (the CLI: --time, --check, requests) and
dist/libjulia_cuda-<tier>.so (megalaya.core.julia_cuda).
"""

import argparse
import io
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "kernels" / "julia-cuda"
DIST = SUB / "dist"


def gpu_tier():
    cap = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=compute_cap", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout.split()[0]
    major, minor = map(int, cap.split("."))
    if major >= 12:
        return "sm_120"
    if (major, minor) >= (8, 9):
        return "sm_89"
    if major >= 8:
        return "sm_80"
    if (major, minor) >= (7, 5):
        return "sm_75"
    sys.exit(f"julia-cuda needs sm_75 or newer; GPU 0 is {cap}")


def files(tier):
    return [f"julia-cuda-{tier}", f"libjulia_cuda-{tier}.so"]


def repo():
    """owner/name of the submodule's GitHub repository, from .gitmodules."""
    url = subprocess.run(["git", "config", "-f", str(ROOT / ".gitmodules"), "submodule.kernels/julia-cuda.url"],
                         capture_output=True, text=True, check=True).stdout.strip()
    m = re.search(r"github\.com[:/]([^/]+/[^/]+?)(\.git)?$", url)
    if not m:
        sys.exit(f"the julia-cuda submodule isn't on GitHub ({url})")
    return m[1]


def token():
    if os.environ.get("GITHUB_TOKEN"):
        return os.environ["GITHUB_TOKEN"].strip()
    if os.environ.get("GITHUB_TOKEN_FILE"):
        return Path(os.environ["GITHUB_TOKEN_FILE"]).expanduser().read_text().strip()
    sys.exit("fetch needs a token that can read Actions: set GITHUB_TOKEN or GITHUB_TOKEN_FILE "
             "(or use `build`)")


class _Redirect(urllib.request.HTTPRedirectHandler):
    """Follows a redirect without the token: artifact downloads redirect to blob storage, which
    rejects a request that carries GitHub's Authorization header."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).hostname != urllib.parse.urlsplit(req.full_url).hostname:
            new.remove_header("Authorization")
        return new


_open = urllib.request.build_opener(_Redirect).open


def api(url, tok, raw=False):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}",
                                               "Accept": "application/vnd.github+json",
                                               "X-GitHub-Api-Version": "2022-11-28"})
    try:
        with _open(req, timeout=120) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        sys.exit(f"GitHub: {e.code} {e.reason} for {url}")
    return data if raw else json.loads(data)


def fetch(tier):
    tok, name = token(), repo()
    sha = subprocess.run(["git", "-C", str(SUB), "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=True).stdout.strip()
    runs = api(f"https://api.github.com/repos/{name}/actions/runs?head_sha={sha}&status=success&per_page=20",
               tok)["workflow_runs"]
    if not runs:
        sys.exit(f"no successful CI run of {name}@{sha[:7]} (push it, wait for CI, or use `build`)")
    run = runs[0]
    artifacts = {a["name"]: a for a in api(run["url"] + "/artifacts?per_page=100", tok)["artifacts"]}
    DIST.mkdir(parents=True, exist_ok=True)
    for f in files(tier):
        a = artifacts.get(f)
        if a is None or a["expired"]:
            sys.exit(f"run {run['id']} of {sha[:7]} has no {'live ' if a else ''}artifact {f} "
                     f"(it has {', '.join(sorted(artifacts))})")
        data = api(a["archive_download_url"], tok, raw=True)
        if data[:2] == b"PK":  # an archived upload: the file inside the zip
            data = zipfile.ZipFile(io.BytesIO(data)).read(f)
        out = DIST / f
        out.write_bytes(data)
        out.chmod(0o755)
        print(f"{out.relative_to(ROOT)}: {len(data) / 1e6:.1f} MB from CI run {run['id']} ({sha[:7]})")


def build(tier):
    arch = tier.removeprefix("sm_")
    subprocess.run(["nix", "develop", "--command", "make", "dist", f"ARCH={arch}"], cwd=SUB, check=True)
    for f in files(tier):
        print(f"{(DIST / f).relative_to(ROOT)}: built")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("how", choices=["fetch", "build"])
    ap.add_argument("--tier", help="sm_75, sm_80, sm_89 or sm_120 (default: GPU 0's)")
    args = ap.parse_args()
    if not (SUB / "Makefile").exists():
        sys.exit("kernels/julia-cuda is empty: git submodule update --init")
    tier = args.tier or gpu_tier()
    (fetch if args.how == "fetch" else build)(tier)


if __name__ == "__main__":
    main()
