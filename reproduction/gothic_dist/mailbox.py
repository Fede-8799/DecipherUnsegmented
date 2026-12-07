"""Bounded artifact messages. The filesystem relay is used by the offline test."""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile

import numpy as np


MAX_BYTES = 16 * 1024 * 1024
NAME = re.compile(r"[a-z0-9-]{1,120}\Z")


class Mailbox:
    def __init__(self, scope):
        if not NAME.fullmatch(scope):
            raise ValueError("Invalid exchange scope")
        self.scope = scope
        self.url = os.environ.get("GOTHIC_RELAY_URL")
        self.path = None if self.url else Path(os.environ["GOTHIC_LOCAL_RELAY"])
        self.timing = dict(upload=0.0, wait_and_download=0.0, uploaded_bytes=0, downloaded_bytes=0)

    def request(self, method, tag, payload=None):
        name = self.scope + "-" + tag
        if not NAME.fullmatch(name):
            raise ValueError("Invalid artifact name")
        if self.path is not None:
            dest = self.path / name
            if method == "PUT":
                temp = self.path / (name + "." + str(os.getpid()))
                temp.write_bytes(payload)
                try:
                    os.link(temp, dest)
                finally:
                    temp.unlink()
            elif method == "GET":
                try:
                    return dest.read_bytes()
                except FileNotFoundError:
                    return None
            else:
                dest.unlink()
            return
        try:
            with urlopen(Request(self.url + "/" + name, data=payload, method=method), timeout=100) as response:
                data = response.read(MAX_BYTES + 1)
        except HTTPError as exc:
            if method == "GET" and exc.code == 404:
                return None
            raise RuntimeError(f"Relay {method} {name} failed with status {exc.code}") from exc
        except URLError as exc:
            raise RuntimeError(f"Relay {method} {name} unavailable") from exc
        if len(data) > MAX_BYTES:
            raise ValueError("Oversized relay response")
        return data

    def send(self, tag, **arrays):
        start = time.monotonic()
        data = io.BytesIO()
        meta = np.frombuffer(json.dumps({"scope": self.scope, "tag": tag}).encode(), dtype=np.uint8)
        np.savez(data, binding=meta, **arrays)
        payload = data.getvalue()
        frame = hashlib.sha256(payload).hexdigest().encode() + b"\n" + payload
        if len(frame) > MAX_BYTES:
            raise ValueError(f"Oversized packet {tag}")
        try:
            self.request("PUT", tag, frame)
        except RuntimeError:
            # Resolve an ambiguous upload by reading the unique name before retrying.
            for attempt in range(3):
                time.sleep(1.5)
                try:
                    published = self.request("GET", tag)
                except RuntimeError:
                    continue
                if published is not None:
                    if published != frame:
                        raise ValueError(f"Conflicting publication {tag}")
                    break
            else:
                raise
        self.timing["upload"] += time.monotonic() - start
        self.timing["uploaded_bytes"] += len(frame)

    def receive(self, tag, keys, timeout=720):
        start = time.monotonic()
        pause = 0.2 if self.path is not None else 2.5
        while time.monotonic() - start < timeout:
            try:
                frame = self.request("GET", tag)
            except RuntimeError:
                frame = None
            if frame is not None:
                break
            time.sleep(pause)
        else:
            raise TimeoutError(f"Missing packet {self.scope}/{tag}")
        self.timing["wait_and_download"] += time.monotonic() - start
        self.timing["downloaded_bytes"] += len(frame)
        digest, sep, payload = frame.partition(b"\n")
        if len(frame) > MAX_BYTES or not sep or hashlib.sha256(payload).hexdigest().encode() != digest:
            raise ValueError(f"Corrupt packet {tag}")
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            sizes = [item.file_size for item in archive.infolist()]
            if sum(sizes) > MAX_BYTES or len(sizes) != len(keys) + 1:
                raise ValueError(f"Invalid uncompressed payload {tag}")
        with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
            if set(arrays.files) != set(keys) | {"binding"}:
                raise ValueError(f"Invalid packet schema {tag}")
            if json.loads(arrays["binding"].tobytes()) != {"scope": self.scope, "tag": tag}:
                raise ValueError(f"Packet binding does not match {tag}")
            result = {key: arrays[key] for key in keys}
        for key, value in result.items():
            if value.dtype.kind not in "bifu" or not np.isfinite(value).all():
                raise ValueError(f"Invalid or nonfinite array {tag}/{key}")
        return result

    def delete(self, tag):
        self.request("DELETE", tag)
