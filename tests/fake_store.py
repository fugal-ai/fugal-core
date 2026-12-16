"""A fake public bucket for tests: `opener` stands in for urllib.request.urlopen.

No socket is ever opened. Objects are bytes by URL; a missing one is an HTTP 404; the GCS
JSON listing API is answered from the object names, paged, as the real one is.
"""
import base64
import hashlib
import io
import json
import threading
import urllib.error
import urllib.parse

GCS = "https://storage.googleapis.com"


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FakeStore:
    def __init__(self, bucket="fugal-reveals", page_size=1000):
        self.bucket, self.page_size = bucket, page_size
        self.objects = {}           # object name -> bytes
        self.requests = []          # URLs asked for, in order
        self.fail = {}              # object name -> exception to raise
        self.serve = {}             # object name -> bytes served instead (a lying store)
        self.lock = threading.Lock()
        self.on_get = None          # callable(url), e.g. to block a thread in a test

    def put(self, name, data):
        self.objects[name] = data if isinstance(data, bytes) else json.dumps(data).encode()
        return self.url(name)

    def url(self, name):
        return f"{GCS}/{self.bucket}/{name}"

    def opener(self, req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        with self.lock:
            self.requests.append(url)
        if self.on_get:
            self.on_get(url)
        listing = f"{GCS}/storage/v1/b/{self.bucket}/o"
        if url.startswith(listing):
            return _Response(self._listing(url))
        prefix = f"{GCS}/{self.bucket}/"
        if not url.startswith(prefix):
            raise urllib.error.URLError(f"unknown host in {url}")
        name = url[len(prefix):]
        if name in self.fail:
            raise self.fail[name]
        if name in self.serve:
            return _Response(self.serve[name])
        if name not in self.objects:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return _Response(self.objects[name])

    def _listing(self, url):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        prefix = q.get("prefix", [""])[0]
        start = q.get("startOffset", [""])[0]
        token = int(q.get("pageToken", ["0"])[0] or 0)
        names = sorted(n for n in self.objects if n.startswith(prefix) and n >= start)
        page = names[token:token + self.page_size]
        items = [{"name": n, "size": str(len(self.objects[n])),
                  "md5Hash": base64.b64encode(hashlib.md5(self.objects[n]).digest()).decode()}
                 for n in page]
        out = {"items": items}
        if token + self.page_size < len(names):
            out["nextPageToken"] = str(token + self.page_size)
        return json.dumps(out).encode()

    def no_network(self, *a, **k):
        raise AssertionError("no request expected")
