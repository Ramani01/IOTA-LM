"""Checkpoint management for IOTA-LM models.

Provides versioned checkpoint format with SHA-256 integrity checksums,
save/load/verify operations, and metadata tracking (config, training step,
timestamp).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CHECKPOINT_MAGIC = b"IOTA"       # 4-byte file magic
CHECKPOINT_VERSION: int = 1      # format version
HEADER_SIZE: int = 48            # fixed header bytes


class CheckpointManager:
    """Manage IOTA model checkpoints with versioning and integrity checks.

    Checkpoint binary layout (v1)::

        Offset  Size  Field
        ------  ----  ----------------------------------
        0       4     Magic (b'IOTA')
        4       4     Version (uint32 LE)
        8       8     Timestamp (float64 LE, Unix epoch)
        16      4     Training step (uint32 LE)
        20      4     Metadata JSON length (uint32 LE)
        24      4     State JSON length (uint32 LE)
        28      20    Reserved (zero-filled)
        48      M     Metadata JSON (UTF-8)
        48+M    S     State JSON (UTF-8)
        48+M+S  32    SHA-256 checksum of bytes [0 .. 48+M+S)
    """

    def save(
        self,
        path: str,
        state: dict[str, Any],
        config: dict[str, Any],
        training_step: int = 0,
    ) -> str:
        """Save a checkpoint to *path*.

        Parameters
        ----------
        path : str
            Destination file path.
        state : dict
            Serialisable model state dictionary.
        config : dict
            Model configuration dictionary.
        training_step : int
            Current training step counter.

        Returns
        -------
        str
            SHA-256 hex digest of the written checkpoint.
        """
        # Ensure parent directory exists
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        timestamp = time.time()

        metadata: dict[str, Any] = {
            "config": _make_serialisable(config),
            "training_step": training_step,
            "timestamp": timestamp,
            "version": CHECKPOINT_VERSION,
        }

        meta_bytes = json.dumps(metadata, sort_keys=True).encode("utf-8")
        state_bytes = json.dumps(
            _make_serialisable(state), sort_keys=True
        ).encode("utf-8")

        # Build header
        header = bytearray(HEADER_SIZE)
        struct.pack_into("<4s", header, 0, CHECKPOINT_MAGIC)
        struct.pack_into("<I", header, 4, CHECKPOINT_VERSION)
        struct.pack_into("<d", header, 8, timestamp)
        struct.pack_into("<I", header, 16, training_step)
        struct.pack_into("<I", header, 20, len(meta_bytes))
        struct.pack_into("<I", header, 24, len(state_bytes))
        # bytes 28-47 reserved (zeros)

        payload = bytes(header) + meta_bytes + state_bytes

        # Compute checksum over header + payloads
        checksum = hashlib.sha256(payload).digest()

        if str(path).endswith(".gz"):
            with gzip.open(path, "wb", compresslevel=6) as f:
                f.write(payload)
                f.write(checksum)
        else:
            with open(path, "wb") as f:
                f.write(payload)
                f.write(checksum)

        return hashlib.sha256(payload).hexdigest()

    def load(self, path: str) -> dict[str, Any]:
        """Load a checkpoint from *path*.

        Parameters
        ----------
        path : str
            Checkpoint file path.

        Returns
        -------
        dict
            Dictionary with keys ``config``, ``state``, ``training_step``,
            ``timestamp``, ``version``, ``checksum``.

        Raises
        ------
        FileNotFoundError
            If *path* does not exist.
        ValueError
            If the checkpoint is corrupt or the checksum doesn't match.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        with open(path, "rb") as f:
            raw = f.read()
        if raw[:2] == b"\x1f\x8b":
            data = gzip.decompress(raw)
        else:
            data = raw

        if len(data) < HEADER_SIZE + 32:
            raise ValueError("Checkpoint file too small to be valid.")

        # Verify magic
        magic = struct.unpack_from("<4s", data, 0)[0]
        if magic != CHECKPOINT_MAGIC:
            raise ValueError(
                f"Invalid checkpoint magic: {magic!r} (expected {CHECKPOINT_MAGIC!r})"
            )

        version = struct.unpack_from("<I", data, 4)[0]
        timestamp = struct.unpack_from("<d", data, 8)[0]
        training_step = struct.unpack_from("<I", data, 16)[0]
        meta_len = struct.unpack_from("<I", data, 20)[0]
        state_len = struct.unpack_from("<I", data, 24)[0]

        expected_size = HEADER_SIZE + meta_len + state_len + 32
        if len(data) != expected_size:
            raise ValueError(
                f"Checkpoint size mismatch: expected {expected_size}, got {len(data)}"
            )

        payload = data[: HEADER_SIZE + meta_len + state_len]
        stored_checksum = data[HEADER_SIZE + meta_len + state_len :]
        computed_checksum = hashlib.sha256(payload).digest()

        if stored_checksum != computed_checksum:
            raise ValueError(
                "Checkpoint integrity check failed — SHA-256 mismatch."
            )

        meta_bytes = data[HEADER_SIZE : HEADER_SIZE + meta_len]
        state_bytes = data[HEADER_SIZE + meta_len : HEADER_SIZE + meta_len + state_len]

        metadata = json.loads(meta_bytes.decode("utf-8"))
        state = json.loads(state_bytes.decode("utf-8"))

        return {
            "config": metadata.get("config", {}),
            "state": state,
            "training_step": training_step,
            "timestamp": timestamp,
            "version": version,
            "checksum": computed_checksum.hex(),
        }

    def verify(self, path: str) -> bool:
        """Verify checkpoint integrity without loading the full state.

        Parameters
        ----------
        path : str
            Checkpoint file path.

        Returns
        -------
        bool
            ``True`` if the checksum is valid.
        """
        try:
            self.load(path)
            return True
        except (ValueError, FileNotFoundError):
            return False

    def get_metadata(self, path: str) -> dict[str, Any]:
        """Read only the metadata (config, step, timestamp) from a checkpoint.

        Parameters
        ----------
        path : str
            Checkpoint file path.

        Returns
        -------
        dict
            Metadata dictionary.
        """
        data = self.load(path)
        return {
            "config": data["config"],
            "training_step": data["training_step"],
            "timestamp": data["timestamp"],
            "version": data["version"],
            "checksum": data["checksum"],
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_serialisable(obj: Any) -> Any:
    """Recursively convert an object to JSON-serialisable form."""
    if isinstance(obj, dict):
        return {str(k): _make_serialisable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_serialisable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, bytes):
        return list(obj)
    if isinstance(obj, bytearray):
        return list(obj)
    if isinstance(obj, set):
        return sorted(obj)
    return obj
