"""Privacy and safety filtering engine for IOTA-ALS."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple


class PrivacySafetyFilter:
    """Detects and redacts PII, filters low-quality spam, and applies safety gates."""

    # PII patterns
    EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
    PHONE_PATTERN = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
    API_KEY_PATTERN = re.compile(r"\b(?:api[_-]?key|secret|token|bearer|passwd|password)\s*[:=]\s*['\"]?([A-Za-z0-9_\-]{16,})['\"]?", re.IGNORECASE)
    IP_PATTERN = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")

    def __init__(
        self,
        min_length_chars: int = 100,
        max_length_chars: int = 500_000,
        min_alpha_ratio: float = 0.50,
        max_repetition_ratio: float = 0.30,
    ) -> None:
        self.min_length_chars = min_length_chars
        self.max_length_chars = max_length_chars
        self.min_alpha_ratio = min_alpha_ratio
        self.max_repetition_ratio = max_repetition_ratio

    def sanitize_pii(self, text: str) -> Tuple[str, int]:
        """Redact emails, phone numbers, IP addresses, and suspected API credentials."""
        redactions = 0

        # Redact emails
        text, n_emails = self.EMAIL_PATTERN.subn("[EMAIL_REDACTED]", text)
        redactions += n_emails

        # Redact phone numbers
        text, n_phones = self.PHONE_PATTERN.subn("[PHONE_REDACTED]", text)
        redactions += n_phones

        # Redact suspected API tokens
        text, n_keys = self.API_KEY_PATTERN.subn("api_key=[SECRET_REDACTED]", text)
        redactions += n_keys

        # Redact raw IP addresses
        text, n_ips = self.IP_PATTERN.subn("[IP_REDACTED]", text)
        redactions += n_ips

        return text, redactions

    def evaluate_quality(self, text: str) -> Tuple[bool, str, Dict[str, float]]:
        """Evaluate text quality, density, and repetition."""
        length = len(text)
        if length < self.min_length_chars:
            return False, f"Document too short ({length} chars < {self.min_length_chars})", {}

        if length > self.max_length_chars:
            return False, f"Document too long ({length} chars > {self.max_length_chars})", {}

        # 1. Alphanumeric density
        alpha_count = sum(c.isalnum() for c in text)
        alpha_ratio = alpha_count / max(length, 1)
        if alpha_ratio < self.min_alpha_ratio:
            return False, f"Low alphanumeric density ({alpha_ratio:.2f} < {self.min_alpha_ratio})", {"alpha_ratio": alpha_ratio}

        # 2. Repetition analysis (n-gram word repetition)
        words = text.lower().split()
        if len(words) >= 20:
            trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
            unique_trigrams = set(trigrams)
            repetition_ratio = 1.0 - (len(unique_trigrams) / max(len(trigrams), 1))
            if repetition_ratio > self.max_repetition_ratio:
                return False, f"Excessive repetition ratio ({repetition_ratio:.2f} > {self.max_repetition_ratio})", {"repetition_ratio": repetition_ratio}
        else:
            repetition_ratio = 0.0

        scores = {
            "length": float(length),
            "alpha_ratio": alpha_ratio,
            "repetition_ratio": repetition_ratio,
        }
        return True, "Quality criteria met", scores

    def filter_and_clean(self, text: str) -> Tuple[bool, str, Dict[str, Any]]:
        """Run full filter pipeline: PII redaction + quality screening."""
        passed, reason, metrics = self.evaluate_quality(text)
        if not passed:
            return False, text, {"accepted": False, "reason": reason, "metrics": metrics}

        clean_text, redactions = self.sanitize_pii(text)
        return True, clean_text, {
            "accepted": True,
            "reason": reason,
            "redactions": redactions,
            "metrics": metrics,
        }

