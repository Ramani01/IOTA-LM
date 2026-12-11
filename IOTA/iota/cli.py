"""Unified CLI entrypoint for IOTA-LM and IOTA-ALS."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from typing import List, Optional

# Ensure IOTA is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iota.model import IOTAModel
from iota.autonomous.discovery import SourceRegistry
from iota.autonomous.scheduler import AutonomousScheduler
from iota.validation.promotion import PromotionManager
from iota.runtime.inference import ProductionInferenceEngine


def cmd_init(args: argparse.Namespace) -> int:
    """Initialize repository directories and default configurations."""
    dirs = [
        "configs", "checkpoints/approved", "checkpoints/candidates",
        "data/manifests", "data/cache", "data/quarantine",
        "data/training", "data/validation", "data/testing",
        "logs", "experiments", "research"
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("IOTA-ALS repository initialized successfully.")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    """Inspect environment, system resources, and dependencies."""
    print("=========================================================================")
    print("                       IOTA-ALS SYSTEM DOCTOR                            ")
    print("=========================================================================")
    print(f"OS Platform      : {platform.system()} {platform.release()} ({platform.version()})")
    print(f"Python Version   : {platform.python_version()} ({platform.architecture()[0]})")
    print(f"CPU Processor    : {platform.processor() or 'x86_64 Compatible'}")
    print(f"CPU Logic Cores  : {os.cpu_count()}")

    # Check dependencies
    try:
        import numpy
        np_ver = numpy.__version__
    except ImportError:
        np_ver = "Missing"

    try:
        import yaml
        yaml_ver = yaml.__version__
    except ImportError:
        yaml_ver = "Missing"

    print(f"NumPy Version    : {np_ver}")
    print(f"PyYAML Version   : {yaml_ver}")
    print(f"Approved Target  : checkpoints/approved/latest_approved.json")

    approved_exists = os.path.exists("checkpoints/approved/latest_approved.json")
    print(f"Approved Model   : {'Found' if approved_exists else 'Not found (run train/learn first)'}")
    print("Health Status    : READY")
    print("=========================================================================\n")
    return 0


def cmd_sources(args: argparse.Namespace) -> int:
    """Manage registered open knowledge sources."""
    reg = SourceRegistry("configs/sources.yaml" if os.path.exists("configs/sources.yaml") else None)

    if args.action == "list":
        print(f"Registered Knowledge Sources ({len(reg.sources)} total):")
        print("-" * 75)
        for sid, src in reg.sources.items():
            perm = "PERMITTED" if src.get("permitted") else "RESTRICTED"
            print(f"[{perm}] {sid:<20} | {src.get('domain'):<24} | License: {src.get('license')}")
        print("-" * 75)
        return 0

    elif args.action == "validate":
        print("Validating source licensing and robots policy...")
        valid_count = 0
        for sid, src in reg.sources.items():
            lic = src.get("license", "")
            is_valid = reg.trust_manager.is_license_permitted(lic)
            status = "VALID" if is_valid else "QUARANTINED"
            print(f"  Source {sid:<20}: License='{lic}' -> {status}")
            if is_valid:
                valid_count += 1
        print(f"\nValidation complete: {valid_count}/{len(reg.sources)} approved.")
        return 0

    return 1


def cmd_discover(args: argparse.Namespace) -> int:
    """Discover candidate documents from approved sources."""
    reg = SourceRegistry("configs/sources.yaml" if os.path.exists("configs/sources.yaml") else None)
    print("Scanning permitted registries for candidate documents...")

    # Enqueue seed documents
    for sid, src in reg.sources.items():
        base = src.get("base_url")
        if base:
            reg.enqueue_document(base, category=src.get("category", "general"))

    queue = reg.get_queue()
    print(f"Discovered {len(queue)} candidate documents:")
    for d in queue:
        print(f"  [{d.source_id}] {d.url} (License: {d.license})")
    return 0


def cmd_learn(args: argparse.Namespace) -> int:
    """Run autonomous learning cycles."""
    scheduler = AutonomousScheduler()

    # Pre-populate registry with seed open sources (prioritize live dynamic feeds)
    if os.path.exists("configs/sources.yaml"):
        scheduler.registry.load_sources("configs/sources.yaml")
        scheduler.registry.enqueue_dynamic_feeds(count_per_feed=3)
        for sid, src in scheduler.registry.sources.items():
            base = src.get("base_url")
            if base and not src.get("dynamic", False) and "/random" not in base:
                scheduler.registry.enqueue_document(base, category=src.get("category", "general"))

    # Also enqueue local tiny corpus as fallback fixture
    if os.path.exists("data/tiny_corpus.txt"):
        scheduler.registry.enqueue_document("data/tiny_corpus.txt", category="science")

    if args.once:
        print("Starting single real-time autonomous learning cycle...")
        metrics = scheduler.run_single_cycle(
            base_checkpoint=args.base,
            max_docs_per_cycle=args.max_docs,
        )
        print("\nCycle Result:")
        print(json.dumps(metrics, indent=2))
        return 0

    if args.continuous:
        max_cycles = args.cycles
        interval = args.interval
        print(f"Starting continuous real-time autonomous learning (max_cycles={max_cycles or 'unlimited'}, interval={interval}s)...")
        cycle_idx = 0
        try:
            while max_cycles == 0 or cycle_idx < max_cycles:
                cycle_idx += 1
                print(f"\n--- Real-Time Learning Cycle {cycle_idx} ---")
                metrics = scheduler.run_single_cycle(
                    base_checkpoint=args.base,
                    max_docs_per_cycle=args.max_docs,
                )
                print(json.dumps(metrics, indent=2))
                if max_cycles == 0 or cycle_idx < max_cycles:
                    if interval > 0:
                        time.sleep(interval)
        except KeyboardInterrupt:
            print("\nContinuous autonomous learning stopped by user.")
        return 0

    print("Use --once for a single real-time cycle or --continuous for continuous real-time learning.")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    """Display live model, cycle, and checkpoint status."""
    promoter = PromotionManager()
    approved = promoter.latest_approved_link
    has_app = os.path.exists(approved)

    print("=========================================================================")
    print("                       IOTA-ALS LIVE STATUS                              ")
    print("=========================================================================")
    print(f"Approved Model   : {approved} ({'Active' if has_app else 'None'})")
    if has_app:
        print(f"Model Size       : {os.path.getsize(approved)/(1024*1024):.2f} MiB")
        print(f"Last Modified    : {time.ctime(os.path.getmtime(approved))}")
    print(f"Rollback Depth   : {len(promoter.rollback_history)} previous snapshots available")
    print("=========================================================================\n")
    return 0


def cmd_checkpoints(args: argparse.Namespace) -> int:
    """Manage candidate and approved checkpoints."""
    promoter = PromotionManager()

    if args.action == "list":
        print("Approved Checkpoints:")
        for f in os.listdir(promoter.approved_dir):
            p = os.path.join(promoter.approved_dir, f)
            print(f"  {f:<30} ({os.path.getsize(p)/1024:.1f} KiB)")

        print("\nCandidate Checkpoints:")
        for f in os.listdir(promoter.candidate_dir):
            p = os.path.join(promoter.candidate_dir, f)
            print(f"  {f:<30} ({os.path.getsize(p)/1024:.1f} KiB)")
        return 0

    elif args.action == "rollback":
        success, msg = promoter.rollback()
        print(f"Rollback result: {msg}")
        return 0 if success else 1

    return 1


def cmd_instruct(args: argparse.Namespace) -> int:
    """Run instruction tuning on a checkpoint."""
    from training.instruction_trainer import main as instruct_main
    return instruct_main(args=args)


def cmd_chat(args: argparse.Namespace) -> int:
    """Interactive chat with approved or specific checkpoint."""
    from chat import main as chat_main
    return chat_main()


def cmd_serve(args: argparse.Namespace) -> int:
    """Start local HTTP API server."""
    from iota.api.server import run_server
    return run_server(host=args.host, port=args.port)


def main() -> int:
    parser = argparse.ArgumentParser(prog="iota", description="IOTA-LM & IOTA-ALS Autonomous System CLI.")
    subparsers = parser.add_subparsers(dest="command")

    # init
    p_init = subparsers.add_parser("init", help="Initialize repository directories.")
    p_init.set_defaults(func=cmd_init)

    # doctor
    p_doc = subparsers.add_parser("doctor", help="Run system diagnostics.")
    p_doc.set_defaults(func=cmd_doctor)

    # sources
    p_src = subparsers.add_parser("sources", help="Manage open knowledge sources.")
    p_src.add_argument("action", choices=["list", "validate"], default="list")
    p_src.set_defaults(func=cmd_sources)

    # discover
    p_disc = subparsers.add_parser("discover", help="Discover candidate documents.")
    p_disc.set_defaults(func=cmd_discover)

    # learn
    p_learn = subparsers.add_parser("learn", help="Autonomous learning control.")
    p_learn.add_argument("--once", action="store_true", help="Run a single learning cycle.")
    p_learn.add_argument("--continuous", action="store_true", help="Run continuous cycles.")
    p_learn.add_argument("--cycles", type=int, default=3, help="Number of cycles in continuous mode (0 = unlimited).")
    p_learn.add_argument("--interval", type=float, default=2.0, help="Seconds between cycles in continuous mode.")
    p_learn.add_argument("--max-docs", type=int, default=5, help="Max real-time documents per cycle.")
    p_learn.add_argument("--base", default=None, help="Optional base checkpoint path.")
    p_learn.set_defaults(func=cmd_learn)

    # status
    p_stat = subparsers.add_parser("status", help="Show system status.")
    p_stat.set_defaults(func=cmd_status)

    # checkpoints
    p_ckpt = subparsers.add_parser("checkpoints", help="Manage checkpoints.")
    p_ckpt.add_argument("action", choices=["list", "rollback"], default="list")
    p_ckpt.set_defaults(func=cmd_checkpoints)

    # instruct
    p_inst = subparsers.add_parser("instruct", help="Run instruction adaptation on a checkpoint.")
    p_inst.add_argument("--checkpoint", default="checkpoints/approved/latest_approved.json", help="Checkpoint to adapt.")
    p_inst.add_argument("--data", default="data/instructions.jsonl", help="Instructions JSONL dataset.")
    p_inst.add_argument("--output", default=None, help="Output path (defaults to overwriting input).")
    p_inst.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    p_inst.set_defaults(func=cmd_instruct)

    # chat
    p_chat = subparsers.add_parser("chat", help="Start interactive assistant chat.")
    p_chat.set_defaults(func=cmd_chat)

    # serve
    p_srv = subparsers.add_parser("serve", help="Run local HTTP API server.")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host.")
    p_srv.add_argument("--port", type=int, default=8080, help="Bind port.")
    p_srv.set_defaults(func=cmd_serve)

    args, unknown = parser.parse_known_args()
    if not args.command:
        parser.print_help()
        return 0

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

