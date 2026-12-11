"""
iota.learning — Online local-learning laws and credit assignment for IOTA-LM.

Sub-modules:
    local_learning    — δU_i = α·B_i − β·C_i − γ·Storage_i update law.
    credit_assignment — Leave-one-out counterfactual credit allocation.
    utility           — EMA-based utility tracking and ranking.
"""

from iota.learning.local_learning import LocalLearningLaw
from iota.learning.credit_assignment import CreditAssignment
from iota.learning.utility import UtilityTracker

__all__ = ["LocalLearningLaw", "CreditAssignment", "UtilityTracker"]

