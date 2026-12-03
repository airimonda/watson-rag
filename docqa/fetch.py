"""Fetch a collection from a link: GitHub, Google Drive, or any direct download.  Always ends as one zip.

    fetch(url, dest_zip, on_progress=None) -> {"source", "bytes", "files", "name"}

Links understood
  GitHub   github.com/<owner>/<repo>                 whole repo, default branch
           github.com/<owner>/<repo>/tree/<ref>[/path] that branch/tag, only that folder
           github.com/<owner>/<repo>/blob/<ref>/<path> one file (raw)
           raw.githubusercontent.com/... and release assets: plain downloads
           Private repos: set GITHUB_TOKEN (or GH_TOKEN).
  Drive    drive.google.com/file/d/<id>/...  or  ...open?id=<id>, uc?id=<id>   one file (any size)
           drive.google.com/drive/folders/<id>     a shared folder (needs the gdown package; older
                                                   gdown versions fetch at most 50 files per folder)
           docs.google.com/document|spreadsheets|presentation/d/<id>  exported as docx / xlsx / pptx
           The file or folder must be shared as "anyone with the link".
  Other    any http(s) URL: a .zip is used as is, any other file is put into a zip.

Downloads stream to disk (never held in memory) and stop at WATSON_FETCH_MAX_BYTES (default 3 GB).
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import urllib.parse
import zipfile

import httpx

MAX_BYTES = int(os.environ.get("WATSON_FETCH_MAX_BYTES", str(3 * 1024 ** 3)))
TIMEOUT = httpx.Timeout(60.0, read=300.0)
UA = {"User-Agent": "watson-docqa/1.0"}

GH_REPO = re.compile(r"^https?://(?:www\.)?github\.com/([^/]+)/([^/#?]+?)(?:\.git)?(?:/(tree|blob)/([^/]+)(?:/(.*))?)?/?(?:[#?].*)?$")
DRIVE_FILE = re.compile(r"drive\.google\.com/(?:file/d/|open\?id=|uc\?(?:[^#]*&)?id=)([A-Za-z0-9_-]{10,})")
DRIVE_FOLDER = re.compile(r"drive\.google\.com/drive/(?:u/\d+/)?folders/([A-Za-z0-9_-]{10,})")
GDOC = re.compile(r"docs\.google\.com/(document|spreadsheets|presentation)/d/([A-Za-z0-9_-]{10,})")
GDOC_EXPORT = {"document": "docx", "spreadsheets": "xlsx", "presentation": "pptx"}


class FetchError(RuntimeError):
    pass


def describe(url):
    """What the link points at, without downloading: {"kind", "name", ...}.  Raises FetchError."""
    url = (url or "").strip()
    if not re.match(r"^https?://", url):
        raise FetchError("give a full http(s) link")
    m = GH_REPO.match(url)
    if m:
        owner, repo, mode, ref, path = m.groups()
        if mode == "blob":
            if not path:
                raise FetchError("that GitHub link names no file")
            return {"kind": "github_file", "owner": owner, "repo": repo, "ref": ref, "path": path,
                    "name": os.path.basename(path)}
        return {"kind": "github_repo", "owner": owner, "repo": repo, "ref": ref, "path": (path or "").strip("/"),
                "name": repo + ("-" + os.path.basename(path.strip("/")) if path and path.strip("/") else "")}
    m = DRIVE_FOLDER.search(url)
    if m:
        return {"kind": "drive_folder", "id": m.group(1), "name": "drive-folder"}
    m = GDOC.search(url)
    if m:
        return {"kind": "google_doc", "doc": m.group(1), "id": m.group(2), "name": m.group(1)}
    m = DRIVE_FILE.search(url)
    if m:
        return {"kind": "drive_file", "id": m.group(1), "name": "drive-file"}
    name = os.path.basename(urllib.parse.urlparse(url).path) or "download"
    return {"kind": "url", "url": url, "name": name}


def fetch(url, dest_zip, on_progress=None):
    """Download what url points at into dest_zip (a zip file).  Returns a summary dict."""
    info = describe(url)
    on_progress = on_progress or (lambda done, total: None)
    work = tempfile.mkdtemp(prefix="fetch-", dir=os.path.dirname(os.path.abspath(dest_zip)))
    try:
        kind = info["kind"]
        if kind == "github_repo":
            raw = os.path.join(work, "repo.zip")
            _get(_github_zip_url(info), raw, on_progress, headers=_github_headers(info))
            n = _subfolder_zip(raw, dest_zip, info["path"])      # also drops the archive's <repo>-<sha>/ folder
        elif kind == "github_file":
            fname = _get("https://raw.githubusercontent.com/%(owner)s/%(repo)s/%(ref)s/%(path)s" % info,
                         os.path.join(work, info["name"]), on_progress, headers=_github_headers(info))
            n = _wrap(fname, dest_zip)
        elif kind == "drive_file":
            fname = _get("https://drive.usercontent.google.com/download?id=%s&export=download&confirm=t" % info["id"],
                         os.path.join(work, "drive-file"), on_progress, name_from_header=True)
            n = _wrap_or_keep(fname, dest_zip)
        elif kind == "google_doc":
            ext = GDOC_EXPORT[info["doc"]]
            fname = _get("https://docs.google.com/%s/d/%s/export?format=%s" % (info["doc"], info["id"], ext),
                         os.path.join(work, "%s.%s" % (info["doc"], ext)), on_progress, name_from_header=True)
            n = _wrap(fname, dest_zip)
        elif kind == "drive_folder":
            n = _drive_folder(info["id"], work, dest_zip)
        else:
            fname = _get(info["url"], os.path.join(work, info["name"]), on_progress, name_from_header=True)
            n = _wrap_or_keep(fname, dest_zip)
        if n == 0:
            raise FetchError("nothing to read at that link")
        return {"source": kind, "bytes": os.path.getsize(dest_zip), "files": n, "name": info["name"]}
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------------- downloads

def _get(url, path, on_progress, headers=None, name_from_header=False):
    """Stream url to path.  Returns the final path (renamed after Content-Disposition when asked)."""
    hdrs = dict(UA, **(headers or {}))
    # IPv4 only: httpx has no happy-eyeballs fallback, and a host with a broken IPv6 route stalls for minutes
    with httpx.Client(transport=httpx.HTTPTransport(local_address="0.0.0.0", retries=2),
                      follow_redirects=True, timeout=TIMEOUT) as client:
        with client.stream("GET", url, headers=hdrs) as r:
            if r.status_code in (401, 403, 404):
                raise FetchError("the link answered %d: it is private, wrong, or needs sharing as "
                                 "'anyone with the link'" % r.status_code)
            if r.status_code >= 400:
                raise FetchError("download failed: HTTP %d" % r.status_code)
            ctype = r.headers.get("content-type", "")
            if "drive" in url and ctype.startswith("text/html"):
                raise FetchError("Google Drive sent a web page, not the file: share it as 'anyone with the link'")
            total = int(r.headers.get("content-length") or 0)
            if total > MAX_BYTES:
                raise FetchError("the download is %.1f GB; the limit is %.1f GB" % (total / 1e9, MAX_BYTES / 1e9))
            if name_from_header:
                cd = r.headers.get("content-disposition", "")
                m = re.search(r"filename\*=UTF-8''([^;]+)", cd) or re.search(r'filename="?([^";]+)"?', cd)
                if m:
                    name = os.path.basename(urllib.parse.unquote(m.group(1))).strip() or os.path.basename(path)
                    path = os.path.join(os.path.dirname(path), name)
            done = 0
            with open(path, "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    done += len(chunk)
                    if done > MAX_BYTES:
                        raise FetchError("the download passed the %.1f GB limit" % (MAX_BYTES / 1e9))
                    f.write(chunk)
                    on_progress(done, total)
    return path


def _github_headers(info):
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    return {"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json"} if token else {}


def _github_zip_url(info):
    if os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN"):       # works for private repos too
        return "https://api.github.com/repos/%s/%s/zipball/%s" % (info["owner"], info["repo"], info["ref"] or "")
    return "https://github.com/%s/%s/archive/%s.zip" % (info["owner"], info["repo"], info["ref"] or "HEAD")


def _drive_folder(folder_id, work, dest_zip):
    try:
        import gdown
    except ImportError:
        raise FetchError("Drive folders need the gdown package (pip install gdown); a single file or a zip link works")
    import inspect
    out = os.path.join(work, "folder")
    kw = {"remaining_ok": True} if "remaining_ok" in inspect.signature(gdown.download_folder).parameters else {}
    try:
        got = gdown.download_folder(id=folder_id, output=out + os.sep, quiet=True, **kw)
    except Exception as e:
        raise FetchError("could not read the Drive folder (%s); share it as 'anyone with the link'" % e)
    if not got:
        raise FetchError("the Drive folder is empty or not shared as 'anyone with the link'")
    return _zip_dir(out, dest_zip)


# ---------------------------------------------------------------------- zips

def _keep(src, dest_zip):
    if not zipfile.is_zipfile(src):
        raise FetchError("expected a zip archive")
    shutil.move(src, dest_zip)
    with zipfile.ZipFile(dest_zip) as z:
        return sum(1 for i in z.infolist() if not i.is_dir())


def _wrap(path, dest_zip):
    with zipfile.ZipFile(dest_zip, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        z.write(path, os.path.basename(path))
    return 1


def _wrap_or_keep(path, dest_zip):
    return _keep(path, dest_zip) if zipfile.is_zipfile(path) else _wrap(path, dest_zip)


def _subfolder_zip(src, dest_zip, sub):
    """A GitHub archive has one top folder (<repo>-<ref>/): drop it, and keep only <sub>/... when sub is given."""
    n = 0
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dest_zip, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zout:
        for info in zin.infolist():
            parts = info.filename.split("/", 1)
            if len(parts) < 2 or info.is_dir():
                continue
            rel = parts[1]
            if not sub or rel == sub or rel.startswith(sub + "/"):
                with zin.open(info) as f, zout.open(rel, "w", force_zip64=True) as g:
                    shutil.copyfileobj(f, g, 1 << 20)
                n += 1
    if n == 0 and sub:
        raise FetchError("the folder %r is not in that repository" % sub)
    return n


def _zip_dir(folder, dest_zip):
    n = 0
    with zipfile.ZipFile(dest_zip, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for root, _, files in os.walk(folder):
            for name in files:
                full = os.path.join(root, name)
                z.write(full, os.path.relpath(full, folder))
                n += 1
    return n
