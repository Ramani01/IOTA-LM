#!/usr/bin/env python3
"""IOTA-LM Interactive Assistant Chat CLI for Phase 9."""

from __future__ import annotations

import argparse
import os
import sys
import time
import tracemalloc
from typing import Any, Dict, Optional
import numpy as np


# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from iota.model import IOTAModel
from iota.language.generation import UTF8FSM
from training.instruction_trainer import InstructionTrainer


def _find_file(path: str) -> str:
    if not path:
        return path
    if os.path.exists(path):
        return path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.join(script_dir, path)
    if os.path.exists(cand):
        return cand
    if path.startswith("IOTA/") or path.startswith("IOTA\\"):
        sub = path[5:]
        if os.path.exists(sub):
            return sub
        cand = os.path.join(script_dir, sub)
        if os.path.exists(cand):
            return cand
    cand = os.path.join(script_dir, "IOTA", path)
    if os.path.exists(cand):
        return cand
    return path


def _default_checkpoint() -> str:
    candidates = [
        "checkpoints/base_instruct.json",
        "checkpoints/base_final.json",
        "checkpoints/micro_final.json",
        "checkpoints/nano_final.json",
    ]
    for c in candidates:
        resolved = _find_file(c)
        if os.path.exists(resolved):
            return resolved
    return candidates[0]


def is_instruction_model(model: IOTAModel) -> bool:
    """Check whether the model was trained with conversational instruction markers."""
    store = getattr(model, "_knowledge_store", getattr(model, "store", None))
    if store is None or not hasattr(store, "get_by_context"):
        return False
    return store.get_by_context(b"User:") is not None and store.get_by_context(b"Assistant:") is not None


def chat_turn(
    model: IOTAModel,
    user_input: str,
    max_bytes: int = 200,
    temperature: float = 0.7,
    rng: Optional[np.random.Generator] = None,
    seed: int = 42,
    top_k: int = 40,
    top_p: float = 0.85,
) -> Dict[str, Any]:
    """Execute a single conversational turn with UTF-8 FSM constraints and nucleus sampling."""
    tracemalloc.start()
    t_start = time.perf_counter()

    if rng is None:
        rng = np.random.default_rng(seed)

    clean_input = user_input.strip()
    is_instruct = is_instruction_model(model)

    best_len = 0
    if is_instruct:
        prompt = (
            InstructionTrainer.USER_START
            + clean_input.encode("utf-8")
            + InstructionTrainer.ASSISTANT_START
        )
        stop_sequences = [
            InstructionTrainer.ASSISTANT_END,
            b"\nUser:",
            b"\nUser",
            b"<|im_end|>",
            b"\x00",
        ]
    else:
        # Base / real-time model prompt formatting: direct continuation with longest-match topic priming
        raw_prompt = clean_input.encode("utf-8")
        store = getattr(model, "_knowledge_store", getattr(model, "store", None))
        chosen_prompt = raw_prompt
        if store is not None and hasattr(store, "get_by_context"):
            def _max_match_len(probe: bytes) -> int:
                for L in range(min(len(probe), 32), 0, -1):
                    # Enforce word/phrase boundary for matches >= 2 bytes to avoid mid-word fragments (e.g. "ame " in "came ")
                    if L >= 2 and L < len(probe) and probe[-L - 1 : -L] != b" " and not probe[-L:].startswith(b" "):
                        continue
                    p = store.get_by_context(probe[-L:])
                    if p is not None and getattr(p, "total", 0) > 0:
                        return L
                return 0

            best_len = _max_match_len(raw_prompt + b" ")
            if best_len < 8:
                lowered = clean_input.lower().rstrip("?.! ")
                topic = ""
                for prefix in (
                    "what is a ", "what is an ", "what is the ", "what is ",
                    "who is the ", "who is ", "tell me about ", "explain ",
                    "define ", "how does ", "how do ", "whats ",
                ):
                    if lowered.startswith(prefix):
                        topic = clean_input[len(prefix):].rstrip("?.! ").strip()
                        break
                if not topic:
                    words = [w.strip("?.!,;:\"'()") for w in clean_input.split() if len(w.strip("?.!,;:\"'()")) >= 4]
                    if words:
                        topic = max(words, key=len)
                if topic:
                    for cand_str in (topic.capitalize(), topic.title(), topic, topic.lower()):
                        cand = cand_str.encode("utf-8")
                        cand_len = _max_match_len(cand + b" ")
                        if cand_len > best_len and cand_len >= 4:
                            best_len = cand_len
                            chosen_prompt = cand
        prompt = chosen_prompt + b" "
        stop_sequences = [
            b"\n\n",
            b"\n",
            b"\x00",
        ]

    # Ensure model is frozen for inference (prevents spurious particle allocation)
    was_frozen = getattr(model, "_frozen", False)
    model.freeze()
    model.reset_context()
    for b in prompt:
        model.observe(b)

    t_first_byte = None
    generated = bytearray()
    fsm_state = 0

    for _ in range(max_bytes):
        probs = model.predict(prompt_text=clean_input)

        # Apply strict UTF-8 FSM mask and suppress non-printable control characters
        mask = UTF8FSM.get_mask(fsm_state, allow_control=False)
        masked_probs = probs * mask
        m_sum = masked_probs.sum()
        if m_sum < 1e-12:
            masked_probs = probs
            m_sum = masked_probs.sum()
        if m_sum > 0:
            masked_probs /= m_sum

        if temperature <= 0.05:
            next_b = int(np.argmax(masked_probs))
        else:
            sorted_indices = np.argsort(masked_probs)[::-1]
            sorted_probs = masked_probs[sorted_indices]

            # Nucleus (top-p) filtering
            if 0.0 < top_p < 1.0:
                cum_probs = np.cumsum(sorted_probs)
                cutoff_idx = int(np.searchsorted(cum_probs, top_p))
                cutoff_idx = max(1, min(cutoff_idx + 1, len(sorted_indices)))
                sorted_indices = sorted_indices[:cutoff_idx]
                sorted_probs = sorted_probs[:cutoff_idx]

            # Top-k filtering
            if 0 < top_k < len(sorted_indices):
                sorted_indices = sorted_indices[:top_k]
                sorted_probs = sorted_probs[:top_k]

            # Temperature scaling
            log_p = np.log(np.maximum(sorted_probs, 1e-30)) / max(temperature, 1e-4)
            log_p -= log_p.max()
            scaled_p = np.exp(log_p)
            scaled_p /= scaled_p.sum()

            next_b = int(rng.choice(sorted_indices, p=scaled_p))

        generated.append(next_b)
        model.observe(next_b)
        fsm_state = UTF8FSM.next_state(fsm_state, next_b)

        if t_first_byte is None:
            t_first_byte = time.perf_counter() - t_start

        # Check for stop sequence
        stopped = False
        for seq in stop_sequences:
            if generated.endswith(seq):
                generated = generated[: -len(seq)]
                stopped = True
                break
        if stopped:
            break

    # Strip unclosed trailing multibyte sequences
    while fsm_state != 0 and len(generated) > 0:
        generated.pop()
        st = 0
        for b in generated:
            st = UTF8FSM.next_state(st, b)
        fsm_state = st

    total_time = time.perf_counter() - t_start
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    if not was_frozen:
        model.unfreeze()

    try:
        text = generated.decode("utf-8").strip()
    except UnicodeDecodeError:
        text = generated.decode("utf-8", errors="replace").strip()

    return {
        "response": text,
        "bytes_generated": len(generated),
        "context_match_bytes": best_len,
        "time_to_first_byte_sec": t_first_byte or total_time,
        "total_time_sec": total_time,
        "throughput_bytes_per_sec": (len(generated) / total_time) if total_time > 0 else 0.0,
        "peak_ram_mb": peak_bytes / (1024 * 1024),
    }


def chat_turn_stream(
    model: IOTAModel,
    user_input: str,
    max_bytes: int = 200,
    temperature: float = 0.7,
    rng: Optional[np.random.Generator] = None,
    seed: int = 42,
    top_k: int = 40,
    top_p: float = 0.85,
):
    """Yield incremental decoded UTF-8 text chunks as complete codepoints are generated."""
    if rng is None:
        rng = np.random.default_rng(seed)

    clean_input = user_input.strip()
    is_instruct = is_instruction_model(model)

    if is_instruct:
        prompt = (
            InstructionTrainer.USER_START
            + clean_input.encode("utf-8")
            + InstructionTrainer.ASSISTANT_START
        )
        stop_sequences = [
            InstructionTrainer.ASSISTANT_END,
            b"\nUser:",
            b"\nUser",
            b"<|im_end|>",
            b"\x00",
        ]
    else:
        raw_prompt = clean_input.encode("utf-8")
        store = getattr(model, "_knowledge_store", getattr(model, "store", None))
        chosen_prompt = raw_prompt
        if store is not None and hasattr(store, "get_by_context"):
            for L in range(min(len(raw_prompt) + 1, 32), 0, -1):
                probe = raw_prompt + b" "
                if L >= 2 and L < len(probe) and probe[-L - 1 : -L] != b" " and not probe[-L:].startswith(b" "):
                    continue
                p = store.get_by_context(probe[-L:])
                if p is not None and getattr(p, "total", 0) > 0:
                    break
        prompt = chosen_prompt + b" "
        stop_sequences = [b"\n\n", b"\n", b"\x00"]

    was_frozen = getattr(model, "_frozen", False)
    model.freeze()
    model.reset_context()
    for b in prompt:
        model.observe(b)

    generated = bytearray()
    pending_cp = bytearray()
    fsm_state = 0
    try:
        for _ in range(max_bytes):
            probs = model.predict(prompt_text=clean_input)
            mask = UTF8FSM.get_mask(fsm_state, allow_control=False)
            masked_probs = probs * mask
            m_sum = masked_probs.sum()
            if m_sum < 1e-12:
                masked_probs = probs
                m_sum = masked_probs.sum()
            if m_sum > 0:
                masked_probs /= m_sum

            if temperature <= 0.05:
                next_b = int(np.argmax(masked_probs))
            else:
                sorted_indices = np.argsort(masked_probs)[::-1]
                sorted_probs = masked_probs[sorted_indices]
                if 0.0 < top_p < 1.0:
                    cum_probs = np.cumsum(sorted_probs)
                    cutoff_idx = max(1, min(int(np.searchsorted(cum_probs, top_p)) + 1, len(sorted_indices)))
                    sorted_indices = sorted_indices[:cutoff_idx]
                    sorted_probs = sorted_probs[:cutoff_idx]
                if 0 < top_k < len(sorted_indices):
                    sorted_indices = sorted_indices[:top_k]
                    sorted_probs = sorted_probs[:top_k]
                log_p = np.log(np.maximum(sorted_probs, 1e-30)) / max(temperature, 1e-4)
                log_p -= log_p.max()
                scaled_p = np.exp(log_p)
                scaled_p /= scaled_p.sum()
                next_b = int(rng.choice(sorted_indices, p=scaled_p))

            generated.append(next_b)
            pending_cp.append(next_b)
            model.observe(next_b)
            fsm_state = UTF8FSM.next_state(fsm_state, next_b)

            if any(generated.endswith(seq) for seq in stop_sequences):
                break

            if fsm_state == 0:
                chunk = pending_cp.decode("utf-8", errors="replace")
                pending_cp.clear()
                if chunk:
                    yield chunk
    finally:
        if not was_frozen:
            model.unfreeze()


def main() -> int:
    parser = argparse.ArgumentParser(description="IOTA-LM Interactive Assistant Chat.")
    parser.add_argument("--checkpoint", default=_default_checkpoint(), help="Path to checkpoint.")
    parser.add_argument("--prompt", default=None, help="Single-shot prompt (non-interactive mode).")
    parser.add_argument("--max-bytes", type=int, default=150, help="Maximum response bytes.")
    parser.add_argument("--temperature", type=float, default=0.7, help="Generation temperature.")
    parser.add_argument("--top-k", type=int, default=40, help="Top-k vocabulary cutoff.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed.")
    args = parser.parse_args()

    ckpt_path = _find_file(args.checkpoint)
    if not os.path.exists(ckpt_path):
        print(f"Error: Checkpoint not found at {ckpt_path}")
        return 1

    model = IOTAModel()
    model.load(ckpt_path)

    rng = np.random.default_rng(args.seed)

    print("=========================================================================")
    print("                    IOTA-LM ASSISTANT CHAT ENGINE                        ")
    print("=========================================================================")
    print(f"Model Checkpoint : {ckpt_path}")
    print(f"Temperature      : {args.temperature}")
    print(f"Max Response Len : {args.max_bytes} bytes")
    print("Type 'exit' or 'quit' to end interactive chat.")
    print("=========================================================================\n")

    if not is_instruction_model(model):
        print("[Notice: Loaded base pretraining model. Formatting query for continuous text continuation.]")
        print("[        For conversational dialogue, run with: --checkpoint checkpoints/base_instruct.json]\n")

    # Non-interactive single-turn mode
    if args.prompt is not None:
        metrics = chat_turn(
            model,
            args.prompt,
            max_bytes=args.max_bytes,
            temperature=args.temperature,
            rng=rng,
            top_k=args.top_k,
        )
        print(f"User > {args.prompt}")
        m_bytes = metrics.get("context_match_bytes", 0)
        if not is_instruction_model(model) and m_bytes < 5:
            print(f"Assistant > [Topic not yet learned in real-time store (matched {m_bytes}B). Run 'python cli.py learn --once' to acquire more knowledge.]")
        else:
            print(f"Assistant > {metrics['response']}")
        match_note = ""
        if not is_instruction_model(model):
            match_note = f" | Match: {m_bytes}B"
        print(f"[TTFB: {metrics['time_to_first_byte_sec']*1000:.1f}ms | Throughput: {metrics['throughput_bytes_per_sec']:.1f} B/s | Peak RAM: {metrics['peak_ram_mb']:.2f} MiB{match_note}]\n")
        return 0

    # Interactive loop
    while True:
        try:
            user_msg = input("\nUser > ").strip()
            if not user_msg:
                continue
            if user_msg.lower() in ("exit", "quit", "q"):
                print("Exiting chat. Goodbye!")
                break

            metrics = chat_turn(
                model,
                user_msg,
                max_bytes=args.max_bytes,
                temperature=args.temperature,
                rng=rng,
                top_k=args.top_k,
            )
            m_bytes = metrics.get("context_match_bytes", 0)
            if not is_instruction_model(model) and m_bytes < 5:
                print(f"Assistant > [Topic not yet learned in real-time store (matched {m_bytes}B). Run 'python cli.py learn --once' to acquire more knowledge.]")
            else:
                print(f"Assistant > {metrics['response']}")
            match_note = ""
            if not is_instruction_model(model):
                match_note = f" | Match: {m_bytes}B"
            print(f"[TTFB: {metrics['time_to_first_byte_sec']*1000:.1f}ms | Throughput: {metrics['throughput_bytes_per_sec']:.1f} B/s | Peak RAM: {metrics['peak_ram_mb']:.2f} MiB{match_note}]")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting chat. Goodbye!")
            break

    return 0


if __name__ == "__main__":
    sys.exit(main())
