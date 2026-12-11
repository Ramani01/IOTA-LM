"""Safe multi-format text extraction engine for IOTA-ALS."""

from __future__ import annotations

import html
import json
import re
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Tuple
import urllib.parse


class SafeHTMLStripper(HTMLParser):
    """Strips scripts, styles, navigation, and boilerplate from HTML documents."""

    IGNORED_TAGS = {"script", "style", "nav", "footer", "header", "aside", "noscript", "svg"}

    def __init__(self) -> None:
        super().__init__()
        self.reset()
        self.strict = False
        self.convert_charrefs = True
        self.text_parts: list[str] = []
        self._ignore_stack: int = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if tag.lower() in self.IGNORED_TAGS:
            self._ignore_stack += 1
        elif tag.lower() in ("p", "br", "div", "h1", "h2", "h3", "h4", "li"):
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self.IGNORED_TAGS:
            self._ignore_stack = max(0, self._ignore_stack - 1)
        elif tag.lower() in ("p", "div", "h1", "h2", "h3", "h4", "li"):
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._ignore_stack == 0:
            cleaned = data.strip()
            if cleaned:
                self.text_parts.append(" " + cleaned + " ")

    def get_text(self) -> str:
        raw = "".join(self.text_parts)
        # Normalize excessive whitespace
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r"\n\s*\n+", "\n\n", raw)
        return raw.strip()


class SafeExtractor:
    """Extracts clean natural language text from raw bytes across multiple formats."""

    def __init__(self, max_output_chars: int = 1_000_000) -> None:
        self.max_output_chars = max_output_chars

    def extract(
        self,
        raw_bytes: bytes,
        content_type: str = "text/plain",
        url: str = "",
    ) -> Tuple[str, Dict[str, Any]]:
        """Extract clean text according to content type."""
        # 1. Decode UTF-8 safely
        try:
            decoded = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            decoded = raw_bytes.decode("utf-8", errors="replace")

        ctype = content_type.lower()
        metadata: Dict[str, Any] = {"original_bytes": len(raw_bytes), "format": ctype}

        # Format dispatch
        if "html" in ctype or url.endswith(".html") or url.endswith(".htm"):
            text = self._extract_html(decoded)
            metadata["format"] = "html"
        elif "json" in ctype or url.endswith(".json") or url.endswith(".jsonl"):
            text = self._extract_json(decoded)
            metadata["format"] = "json"
        elif "markdown" in ctype or url.endswith(".md"):
            text = self._extract_markdown(decoded)
            metadata["format"] = "markdown"
        elif "xml" in ctype or url.endswith(".xml"):
            text = self._extract_xml_safe(decoded)
            metadata["format"] = "xml"
        else:
            # Plain text
            text = decoded.strip()
            metadata["format"] = "plain"

        # Bounded length
        if len(text) > self.max_output_chars:
            text = text[: self.max_output_chars]
            metadata["truncated"] = True

        metadata["extracted_chars"] = len(text)
        return text, metadata

    def _extract_html(self, raw_html: str) -> str:
        stripper = SafeHTMLStripper()
        stripper.feed(raw_html)
        return stripper.get_text()

    def _extract_json(self, raw_json: str) -> str:
        """Extract clean natural language textual values from JSON or JSONL."""
        texts = []
        # Try JSONL
        for line in raw_json.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                self._collect_json_strings(obj, texts)
            except json.JSONDecodeError:
                pass

        if not texts:
            # Try full JSON object
            try:
                obj = json.loads(raw_json)
                if isinstance(obj, dict) and "extract" in obj and isinstance(obj["extract"], str):
                    # Wikimedia REST API summary format: clean title + description + extract
                    parts = []
                    title = str(obj.get("title", "")).strip()
                    desc = str(obj.get("description", "")).strip()
                    extract = obj["extract"].strip()
                    if title:
                        parts.append(f"{title}: {desc}." if desc else f"{title}.")
                    if extract:
                        parts.append(extract)
                    return "\n".join(parts).strip()
                self._collect_json_strings(obj, texts)
            except json.JSONDecodeError:
                pass

        return "\n".join(texts).strip()

    def _collect_json_strings(self, node: Any, bucket: list[str]) -> None:
        if isinstance(node, str):
            s = node.strip()
            if len(s) > 10 and " " in s and not s.startswith(("http://", "https://", "<")):
                bucket.append(s)
        elif isinstance(node, dict):
            for k, v in node.items():
                if str(k).lower() in ("extract_html", "html", "url", "urls", "content_urls", "thumbnail", "originalimage"):
                    continue
                self._collect_json_strings(v, bucket)
        elif isinstance(node, list):
            for item in node:
                self._collect_json_strings(item, bucket)

    def _extract_markdown(self, raw_md: str) -> str:
        # Strip markdown links, image tags, code fences headers
        text = re.sub(r"!\[.*?\]\(.*?\)", "", raw_md)
        text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
        text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
        text = re.sub(r"\*{1,3}(.*?)\*{1,3}", r"\1", text)
        return text.strip()

    def _extract_xml_safe(self, raw_xml: str) -> str:
        """Safe regex-based XML tag stripping preventing XXE/Billion-Laughs vulnerabilities."""
        no_tags = re.sub(r"<[^>]+>", " ", raw_xml)
        return html.unescape(no_tags).strip()

    def extract_links(self, raw_bytes: bytes, base_url: str, max_links: int = 10) -> List[str]:
        """Extract clean same-domain HTTP/HTTPS links from HTML bytes."""
        if not base_url:
            return []
        parsed_base = urllib.parse.urlparse(base_url)
        base_domain = parsed_base.netloc.lower()
        if not base_domain:
            return []
        try:
            text = raw_bytes.decode("utf-8", errors="ignore")
        except Exception:
            return []
        links: List[str] = []
        seen: set[str] = set()
        for href in re.findall(r'href=["\']([^"\'#]+)["\']', text, flags=re.IGNORECASE):
            if href.startswith(("mailto:", "javascript:", "data:")):
                continue
            resolved = urllib.parse.urljoin(base_url, href)
            p = urllib.parse.urlparse(resolved)
            if p.scheme in ("http", "https") and p.netloc.lower() == base_domain:
                clean = urllib.parse.urlunparse((p.scheme, p.netloc, p.path, "", "", ""))
                if clean not in seen and clean != base_url:
                    seen.add(clean)
                    links.append(clean)
                    if len(links) >= max_links:
                        break
        return links

