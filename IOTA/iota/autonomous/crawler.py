"""Polite, rate-limited HTTP/HTTPS crawler with SSRF defenses and quotas for IOTA-ALS."""

from __future__ import annotations

import ipaddress
import os
import socket
import time
import urllib.parse
import urllib.request
import urllib.error
import urllib.robotparser
from typing import Any, Dict, Optional, Tuple


class SSRFSecurityError(PermissionError):
    """Raised when an outbound URL resolves to a prohibited network destination."""
    pass


class QuotaExceededError(RuntimeError):
    """Raised when daily download quota or document size cap is exceeded."""
    pass


class PoliteCrawler:
    """Acquires permitted internet documents with safety verification, rate limiting, and SSRF blocks."""

    BLOCKED_NETWORKS = [
        ipaddress.ip_network("0.0.0.0/8"),
        ipaddress.ip_network("10.0.0.0/8"),
        ipaddress.ip_network("127.0.0.0/8"),
        ipaddress.ip_network("169.254.0.0/16"),       # Cloud metadata & link-local
        ipaddress.ip_network("172.16.0.0/12"),
        ipaddress.ip_network("192.168.0.0/16"),
        ipaddress.ip_network("224.0.0.0/4"),         # Multicast
        ipaddress.ip_network("240.0.0.0/4"),         # Reserved
        ipaddress.ip_network("::1/128"),             # IPv6 Loopback
        ipaddress.ip_network("fe80::/10"),           # IPv6 Link-local
        ipaddress.ip_network("fc00::/7"),            # IPv6 Unique Local
    ]

    def __init__(
        self,
        max_doc_bytes: int = 2 * 1024 * 1024,      # 2 MiB per doc
        daily_quota_bytes: int = 10 * 1024 * 1024, # 10 MiB daily cap
        timeout_seconds: float = 10.0,
        user_agent: str = "IOTA-Autonomous-Learning-Bot/1.0 (+https://github.com/iota-lm; research-agent)",
    ) -> None:
        self.max_doc_bytes = max_doc_bytes
        self.daily_quota_bytes = daily_quota_bytes
        self.timeout_seconds = timeout_seconds
        self.user_agent = user_agent
        self.bytes_downloaded_today = 0
        self.domain_last_request_time: Dict[str, float] = {}
        self._robots_cache: Dict[str, Optional[urllib.robotparser.RobotFileParser]] = {}

    def is_allowed_by_robots(self, url: str) -> bool:
        """Check cached robots.txt rules for *url*; fails open only if robots.txt is unavailable."""
        parsed = urllib.parse.urlparse(url)
        domain = parsed.netloc.lower()
        if not domain:
            return False
        if domain not in self._robots_cache:
            robots_url = f"{parsed.scheme}://{domain}/robots.txt"
            rp = urllib.robotparser.RobotFileParser()
            rp.set_url(robots_url)
            try:
                req = urllib.request.Request(robots_url, headers={"User-Agent": self.user_agent})
                with urllib.request.urlopen(req, timeout=min(self.timeout_seconds, 4.0)) as resp:
                    lines = resp.read(65536).decode("utf-8", errors="ignore").splitlines()
                rp.parse(lines)
                self._robots_cache[domain] = rp
            except Exception:
                self._robots_cache[domain] = None
        rp = self._robots_cache.get(domain)
        if rp is None:
            return True
        return rp.can_fetch(self.user_agent, url)

    def is_destination_safe(self, hostname: str) -> Tuple[bool, str]:
        """Resolve hostname and verify resolved IP does not fall in private or link-local subnets."""
        try:
            addr_info = socket.getaddrinfo(hostname, None)
            for item in addr_info:
                ip_str = item[4][0]
                ip_obj = ipaddress.ip_address(ip_str)

                # Check against blocked networks
                for blocked in self.BLOCKED_NETWORKS:
                    if ip_obj in blocked:
                        return False, f"Prohibited destination IP: {ip_str} in {blocked}"

                if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local:
                    return False, f"Private or loopback IP address prohibited: {ip_str}"

            return True, "Safe"
        except (socket.gaierror, socket.herror) as e:
            return False, f"DNS resolution failed: {e}"

    def check_rate_limit(self, domain: str, min_interval_sec: float = 1.0) -> None:
        """Enforce per-domain polite crawling delay."""
        last_time = self.domain_last_request_time.get(domain, 0.0)
        elapsed = time.time() - last_time
        if elapsed < min_interval_sec:
            time.sleep(min_interval_sec - elapsed)
        self.domain_last_request_time[domain] = time.time()

    def fetch_url(
        self,
        url: str,
        min_interval_sec: float = 1.0,
    ) -> Tuple[bytes, Dict[str, Any]]:
        """Safely fetch document bytes with SSRF check, size limit, and quota accounting."""
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Prohibited URL scheme: {parsed.scheme}")

        hostname = parsed.hostname
        if not hostname:
            raise ValueError(f"Invalid URL hostname: {url}")

        # 1. SSRF Safety Check
        safe, reason = self.is_destination_safe(hostname)
        if not safe:
            raise SSRFSecurityError(f"SSRF violation for {url}: {reason}")

        # 2. Daily Quota & robots.txt Check
        if self.bytes_downloaded_today >= self.daily_quota_bytes:
            raise QuotaExceededError(
                f"Daily download quota of {self.daily_quota_bytes/(1024*1024):.1f} MiB reached."
            )
        if not self.is_allowed_by_robots(url):
            raise PermissionError(f"Disallowed by robots.txt: {url}")

        # 3. Rate Limit
        self.check_rate_limit(hostname, min_interval_sec)

        # 4. Safe HTTP Request with streaming size cap
        req = urllib.request.Request(
            url,
            headers={"User-Agent": self.user_agent, "Accept": "text/html,text/plain,application/json"},
        )

        t_start = time.perf_counter()
        buffer = bytearray()

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                content_type = resp.headers.get("Content-Type", "text/plain")

                while True:
                    chunk = resp.read(8192)
                    if not chunk:
                        break
                    buffer.extend(chunk)

                    if len(buffer) > self.max_doc_bytes:
                        raise QuotaExceededError(
                            f"Document exceeds maximum size of {self.max_doc_bytes/(1024*1024):.1f} MiB"
                        )

            elapsed = time.perf_counter() - t_start
            raw_bytes = bytes(buffer)
            self.bytes_downloaded_today += len(raw_bytes)

            headers_dict = dict(resp.headers)
            return raw_bytes, {
                "url": url,
                "status_code": resp.status if hasattr(resp, "status") else 200,
                "content_type": content_type,
                "size_bytes": len(raw_bytes),
                "elapsed_sec": elapsed,
                "headers": headers_dict,
            }

        except urllib.error.HTTPError as e:
            return b"", {"url": url, "error": f"HTTP {e.code}: {e.reason}", "status_code": e.code}
        except urllib.error.URLError as e:
            return b"", {"url": url, "error": f"URL error: {e.reason}", "status_code": 0}

