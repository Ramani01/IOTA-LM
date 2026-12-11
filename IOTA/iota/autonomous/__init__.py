"""IOTA Autonomous Learning System (IOTA-ALS)."""

from iota.autonomous.discovery import SourceRegistry, DiscoveredDocument
from iota.autonomous.crawler import PoliteCrawler
from iota.autonomous.extractor import SafeExtractor
from iota.autonomous.filtering import PrivacySafetyFilter
from iota.autonomous.deduplication import DeduplicationEngine
from iota.autonomous.curiosity import CuriosityScorer
from iota.autonomous.dataset_builder import AutonomousDatasetBuilder
from iota.autonomous.scheduler import AutonomousScheduler

__all__ = [
    "SourceRegistry",
    "DiscoveredDocument",
    "PoliteCrawler",
    "SafeExtractor",
    "PrivacySafetyFilter",
    "DeduplicationEngine",
    "CuriosityScorer",
    "AutonomousDatasetBuilder",
    "AutonomousScheduler",
]

