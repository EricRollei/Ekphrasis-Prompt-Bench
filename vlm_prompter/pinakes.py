"""
Finding images with Pinakes, a separate local program that searches a picture library by meaning and likeness.

Optional: without an address in the settings (pinakes_url) nothing here is used. Results are shown in the gallery
like a folder, so everything that works on selected images works on them too.

(c) Eric Hiss. Dual license, see LICENSE.md.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

from . import config

PAGE = 500
MOST = 5000


def _ask(path: str, body: Optional[Dict[str, Any]] = None, wait: float = 180) -> Any:
    url = (config.load_settings().get("pinakes_url") or "").rstrip("/")
    if not url:
        raise ValueError("set the Pinakes address in Settings first")
    request = urllib.request.Request(url + path, None if body is None else json.dumps(body).encode("utf-8"),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=wait) as answer:
            return json.load(answer)
    except urllib.error.HTTPError as exc:
        try:
            message = json.load(exc).get("error")
        except ValueError:
            message = None
        raise ValueError(f"Pinakes: {message or exc}") from None
    except OSError:
        raise ValueError(f"Pinakes does not answer at {url} - start it with pinakes.bat") from None


def status() -> Dict[str, Any]:
    """{on, running, collections}: on = an address is set."""
    if not config.load_settings().get("pinakes_url"):
        return {"on": False, "running": False, "collections": []}
    try:
        lists = _ask("/api/collections", wait=3)
        return {"on": True, "running": True, "tray": _ask("/api/tray", wait=3)["count"],
                "collections": [{"id": c["id"], "name": c["name"], "count": c["count"], "kind": c["kind"]} for c in lists]}
    except ValueError as exc:
        return {"on": True, "running": False, "error": str(exc), "collections": []}


def find(text: str = "", like: Optional[List[str]] = None, source: str = "", limit: int = 300) -> Dict[str, Any]:
    """
    Search, or open the tray or a collection. The answer has the shape of a gallery folder; each image carries its
    own full path in "full".

    text: what to look for; "-word" avoids something
    like: files on disk the results should resemble
    source: "" = the whole library, "tray", or a collection's id
    """
    limit = max(1, min(int(limit), MOST))
    if source == "tray":                                # the tray is a list, not something to search in
        ids = _ask("/api/tray")["items"][:limit]
        cards = [c for i in range(0, len(ids), 2000) for c in _ask("/api/cards", {"items": ids[i:i + 2000]})]
        title = "Pinakes tray"
    else:
        filters: Dict[str, Any] = {"kinds": ["image", "video"]}      # pages of PDFs are not files this app can open
        if source:
            filters["collection"] = int(source)
        if not (text.strip() or like or source):
            raise ValueError("type what to look for, or select images and use 'more like selected'")
        answer = _ask("/api/search", {"text": text, "like_paths": like or [], "filters": filters, "limit": limit, "stack": True})
        cards = []
        while len(cards) < min(answer["total"], limit):
            part = _ask("/api/page?" + urllib.parse.urlencode({"result": answer["result"], "start": len(cards), "count": PAGE}))
            if not part:
                break
            cards += part
        cards = cards[:limit]
        title = "Pinakes: " + (text.strip() or (f"like {len(like)} selected" if like else "collection"))
    return {"found": True, "title": title, "cards": [c for c in cards if c.get("path") and c.get("kind") != "page" and os.path.isfile(c["path"])],
            "asked": len(cards)}
