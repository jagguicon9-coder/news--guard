"""Async and sync article extraction from HTML or a live URL using aiohttp."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
import re
from urllib.parse import urlparse

_WS = re.compile(r"\s+")
_SECOND_URL = re.compile(r"(?<![=%&])https?://", re.I)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


class UrlFetchError(RuntimeError):
    """Readable error raised when an article URL cannot be fetched or parsed."""


def sanitize_url(url: str) -> str:
    """Clean whitespace and accidental double-pasted URLs."""
    raw = (url or "").strip().strip('"').strip("'")
    if not raw:
        raise UrlFetchError("Please enter a URL.")
    if " " in raw:
        raw = next((tok for tok in raw.split() if tok.lower().startswith(("http://", "https://"))), raw.split()[0])
    # Handle accidental exact double paste: "https://site/ahttps://site/a"
    half = len(raw) // 2
    if len(raw) % 2 == 0 and raw[:half] == raw[half:]:
        raw = raw[:half]
    # Handle two concatenated URLs without separator
    matches = list(_SECOND_URL.finditer(raw))
    if len(matches) > 1 and matches[0].start() == 0:
        raw = raw[:matches[1].start()]

    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise UrlFetchError("URL must be a valid http:// or https:// link.")
    return raw


class _ArticleHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.og_title = ""
        self.title_parts = []
        self.h1_parts = []
        self.p_parts = []
        self.article_p_parts = []
        self._in_title = False
        self._in_h1 = False
        self._in_p = False
        self._article_depth = 0
        self._skip_depth = 0
        self._cur_p = []

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        attr = dict(attrs)
        if tag in {"script", "style", "noscript", "nav", "footer", "header"}:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "meta" and attr.get("property", "").lower() == "og:title" and attr.get("content"):
            self.og_title = attr["content"].strip()
        elif tag == "article":
            self._article_depth += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "h1" and not self.h1_parts:
            self._in_h1 = True
        elif tag == "p":
            self._in_p = True
            self._cur_p = []

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in {"script", "style", "noscript", "nav", "footer", "header"} and self._skip_depth:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if tag == "article" and self._article_depth:
            self._article_depth -= 1
        elif tag == "title":
            self._in_title = False
        elif tag == "h1":
            self._in_h1 = False
        elif tag == "p" and self._in_p:
            self._in_p = False
            para = _WS.sub(" ", "".join(self._cur_p)).strip()
            if len(para.split()) >= 4:
                self.p_parts.append(para)
                if self._article_depth > 0:
                    self.article_p_parts.append(para)

    def handle_data(self, data):
        if self._skip_depth:
            return
        if self._in_title:
            self.title_parts.append(data)
        elif self._in_h1:
            self.h1_parts.append(data)
        elif self._in_p:
            self._cur_p.append(data)


def extract_from_html(html_text: str) -> tuple[str, str]:
    """Return ``(title, body)`` extracted from an HTML string."""
    p = _ArticleHTMLParser()
    p.feed(html_text or "")
    p.close()
    title = (
        p.og_title
        or _WS.sub(" ", "".join(p.h1_parts)).strip()
        or _WS.sub(" ", "".join(p.title_parts)).strip()
    )
    paras = p.article_p_parts or p.p_parts
    return title, "\n\n".join(paras)


async def fetch_article_async(url: str, timeout: int = 12) -> tuple[str, str]:
    """Asynchronously download ``url`` with aiohttp and return ``(title, body)``."""
    import aiohttp

    clean_url = sanitize_url(url)
    client_timeout = aiohttp.ClientTimeout(total=timeout)
    try:
        async with aiohttp.ClientSession(timeout=client_timeout, headers=_HEADERS) as session:
            async with session.get(clean_url, allow_redirects=True) as resp:
                if resp.status in (401, 403, 429):
                    raise UrlFetchError(
                        f"This site blocked automated fetching (HTTP {resp.status}). "
                        "Open the article in your browser and paste the headline and body text below."
                    )
                if resp.status >= 400:
                    raise UrlFetchError(f"Could not load page (HTTP {resp.status}) for {clean_url}.")
                html_text = await resp.text(errors="replace")
    except UrlFetchError:
        raise
    except asyncio.TimeoutError as exc:
        raise UrlFetchError(f"Timed out after {timeout}s while fetching {clean_url}.") from exc
    except Exception as exc:  # noqa: BLE001
        raise UrlFetchError(f"Network error fetching {clean_url}: {exc}") from exc

    title, body = extract_from_html(html_text)
    if not body.strip():
        raise UrlFetchError(
            "The page loaded, but no article paragraphs could be extracted (it may rely on JavaScript). "
            "Please paste the headline and body text directly."
        )
    return title, body


def fetch_article(url: str, timeout: int = 12) -> tuple[str, str]:
    """Synchronous wrapper around ``fetch_article_async`` (safe inside running event loops)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(fetch_article_async(url, timeout=timeout))
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, fetch_article_async(url, timeout=timeout)).result()
