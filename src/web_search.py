from __future__ import annotations

from datetime import datetime
from html import unescape
from html.parser import HTMLParser
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote_plus, unquote, urljoin, urlparse
from urllib.request import Request, urlopen


USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0 Safari/537.36"
)


def search_web(query: str, max_results: int = 6, timeout: float = 8.0) -> dict[str, Any]:
    query = " ".join((query or "").split())[:200]
    if not query:
        return {
            "ok": False,
            "query": "",
            "provider": "",
            "searched_at": _now(),
            "results": [],
            "error": "请输入搜索关键词。",
        }

    providers = [
        ("DuckDuckGo", f"https://duckduckgo.com/html/?q={quote_plus(query)}&kl=cn-zh"),
        ("Bing", f"https://www.bing.com/search?q={quote_plus(query)}&setlang=zh-CN"),
    ]
    errors: list[str] = []

    for provider, url in providers:
        try:
            html = _fetch(url, timeout=timeout)
            results = _parse_results(provider, html)
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            errors.append(f"{provider}: {exc}")
            continue

        if results:
            return {
                "ok": True,
                "query": query,
                "provider": provider,
                "searched_at": _now(),
                "results": results[:max(1, max_results)],
                "error": "",
            }
        errors.append(f"{provider}: 没有解析到搜索结果")

    return {
        "ok": False,
        "query": query,
        "provider": "",
        "searched_at": _now(),
        "results": [],
        "error": "联网搜索失败，请检查网络连接后重试。" + ("；".join(errors[:2]) if errors else ""),
    }


def _fetch(url: str, timeout: float) -> str:
    request = Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        },
    )
    with urlopen(request, timeout=timeout) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        return response.read().decode(charset, errors="replace")


def _parse_results(provider: str, html: str) -> list[dict[str, str]]:
    parser = SearchResultParser(provider)
    parser.feed(html)
    parser.close()
    return _dedupe_results(parser.results)


class SearchResultParser(HTMLParser):
    def __init__(self, provider: str):
        super().__init__(convert_charrefs=True)
        self.provider = provider
        self.results: list[dict[str, str]] = []
        self._current: dict[str, str] | None = None
        self._title_chunks: list[str] = []
        self._snippet_chunks: list[str] = []
        self._in_title = False
        self._in_snippet = False
        self._bing_item_depth = 0
        self._in_bing_heading = False
        self._bing_collect_next_link = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = {key.lower(): value or "" for key, value in attrs}
        classes = set(attr.get("class", "").split())

        if self.provider == "DuckDuckGo":
            if tag == "a" and "result__a" in classes:
                self._current = {"title": "", "url": _clean_url(attr.get("href", "")), "snippet": ""}
                self._title_chunks = []
                self._in_title = True
            elif "result__snippet" in classes and self.results:
                self._snippet_chunks = []
                self._in_snippet = True
            return

        if self.provider == "Bing":
            if tag == "li" and "b_algo" in classes:
                self._current = {"title": "", "url": "", "snippet": ""}
                self._bing_item_depth = 1
                self._in_bing_heading = False
                self._bing_collect_next_link = True
                return

            if self._current is None:
                return

            if self._bing_item_depth:
                self._bing_item_depth += 1
            if tag == "h2":
                self._in_bing_heading = True
            elif tag == "a" and self._in_bing_heading and self._bing_collect_next_link and attr.get("href"):
                self._current["url"] = _clean_url(attr["href"])
                self._title_chunks = []
                self._in_title = True
                self._bing_collect_next_link = False
            elif tag == "p" and not self._current.get("snippet"):
                self._snippet_chunks = []
                self._in_snippet = True

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_chunks.append(data)
        elif self._in_snippet:
            self._snippet_chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self.provider == "DuckDuckGo":
            if tag == "a" and self._in_title and self._current is not None:
                self._current["title"] = _clean_text("".join(self._title_chunks))
                if self._is_valid_result(self._current):
                    self.results.append(self._current)
                self._current = None
                self._in_title = False
            elif self._in_snippet and tag in {"a", "div", "span"} and self.results:
                self.results[-1]["snippet"] = _clean_text("".join(self._snippet_chunks))
                self._in_snippet = False
            return

        if self.provider == "Bing":
            if tag == "a" and self._in_title and self._current is not None:
                self._current["title"] = _clean_text("".join(self._title_chunks))
                self._in_title = False
            elif tag == "p" and self._in_snippet and self._current is not None:
                self._current["snippet"] = _clean_text("".join(self._snippet_chunks))
                self._in_snippet = False

            if self._current is not None and self._bing_item_depth:
                self._bing_item_depth -= 1
                if self._bing_item_depth <= 0:
                    if self._is_valid_result(self._current):
                        self.results.append(self._current)
                    self._current = None
                    self._in_bing_heading = False
                    self._bing_collect_next_link = False
            if tag == "h2":
                self._in_bing_heading = False

    @staticmethod
    def _is_valid_result(result: dict[str, str]) -> bool:
        return bool(result.get("title") and result.get("url", "").startswith(("http://", "https://")))


def _clean_url(raw_url: str) -> str:
    if not raw_url:
        return ""

    url = unescape(raw_url.strip())
    if url.startswith("//"):
        url = "https:" + url
    elif url.startswith("/"):
        url = urljoin("https://duckduckgo.com", url)

    parsed = urlparse(url)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg", [""])[0]
        if target:
            return unquote(target)

    return url


def _clean_text(text: str) -> str:
    return " ".join(unescape(text).split())


def _dedupe_results(results: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[str] = set()
    deduped: list[dict[str, str]] = []
    for item in results:
        key = item["url"].rstrip("/")
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
