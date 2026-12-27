"""Core data models for the National Personality Cybernetic Simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class TraitParameters:
    """Slow-changing baseline trait and institutional calibration parameters.

    Maps to the 4-layer cybernetic architecture:
    - OCEAN (0..1): stable hardware sensitivity weights
    - Dual-track credibility (0..100): external vs. internal trust ledgers
    - Cycle & coupling coefficients: Polity Tide (alpha, tau) and sensitivities (beta, gamma)
    """

    iso_code: str
    name_zh: str
    mbti_type: str
    openness: float
    conscientiousness: float
    extraversion: float
    agreeableness: float
    neuroticism: float
    explicit_credibility: float
    implicit_credibility: float
    alpha: float
    tau_months: float
    beta_stress: float
    gamma_external: float
    scarcity_sensitivity: float = 0.65    # Prospect/Scarcity shift sensitivity (0..1)
    status_signaling_bias: float = 0.70   # Compensatory Status Signaling under insecurity (0..1)
    extraction_tolerance: float = 0.72    # Asymmetric inward fiscal extraction tolerance (0..1)
    veto_concentration: float = 0.88      # Tsebelis (2002) inverse veto-player concentration (0..1)
    rival_sensitivity: float = 0.55       # Keohane-Nye / Fearon counterpart asymmetry weight (0..1)
    fx_openness_vulnerability: float = 0.55  # Rey (2015) GFC USD liquidity sensitivity (0..1)
    policy_inertia: float = 0.30          # Samuelson-Zeckhauser (1988) status-quo momentum (0..1)

    @property
    def face_defense_bias(self) -> float:
        """Backward-compatible alias for status_signaling_bias."""
        return self.status_signaling_bias

    @face_defense_bias.setter
    def face_defense_bias(self, value: float) -> None:
        self.status_signaling_bias = value

    def copy(self) -> "TraitParameters":
        return TraitParameters(**self.__dict__)

    def ocean_dict(self) -> Dict[str, float]:
        return {
            "O": self.openness,
            "C": self.conscientiousness,
            "E": self.extraversion,
            "A": self.agreeableness,
            "N": self.neuroticism,
        }


@dataclass
class EnvironmentState:
    """Observed external & internal context at decision step t."""

    external_shock: float  # 0.0 - 1.0 visible external pressure E_ext(t)
    proxy_stress: float  # 0.0 - 1.0 visible internal stress S_int(t)
    months_to_cycle_node: float  # delta_t before next political milestone
    trauma_trigger: bool = False  # whether a trauma red-line taboo was crossed
    trauma_tag: str = ""
    # Observable pre-event macroeconomic priors for ESI & Signaling-Fundamentals model:
    misery_index: float = 0.42          # 0..1 modified Okun misery (jobs + price imbalance)
    debt_service_ratio: float = 0.48    # 0..1 BIS macro debt-service burden
    fiscal_tightness: float = 0.46      # 0..1 general fiscal slack depletion
    asset_wealth_drag: float = 0.45     # 0..1 property/equity balance-sheet drag
    real_cushion: float = 0.62          # 0..1 backstage household/real-sector balance-sheet cushion
    # Multi-actor counterpart, global financial cycle, and momentum covariates:
    rival_name: str = "Major Counterpart"
    rival_power_ratio: float = 1.0      # >1 = focal nation stronger; <1 = rival stronger
    rival_pain: float = 0.25            # 0..1 observable rival inflation/supply/electoral pain
    rival_cycle_urgency: float = 0.30   # 0..1 rival's own political milestone urgency
    global_liquidity_squeeze: float = 0.35  # 0..1 USD / Fed tightening & capital drain cycle
    prior_action_stance: float = 0.50   # 0..1 prior period policy stance (Status-Quo Bias)
    spurious_noise_signal: float = 0.50 # negative-control noise regressor to verify OOS rejection
    # Hindsight discrepancies discovered only during post-event error attribution:
    unmodeled_black_swan: float = 0.0  # missed external shock E_ext gap
    unobserved_proxy_stress: float = 0.0  # hidden real pain masked by official stats
    structural_relief_signal: float = 0.0  # hidden de-escalation / mutual constraint


@dataclass
class HistoricalEpisode:
    """Single historical decision benchmark for recursive backtesting."""

    episode_id: str
    year_label: str
    title: str
    observed_env: EnvironmentState
    # Actual historical binary outcome:
    # 1 = Strong control / hardline non-concession / state mobilization
    # 0 = Market opening / relaxation / tactical truce
    actual_outcome: int
    actual_summary: str
    # Diagnostic hint describing the ground-truth mechanism if initial model errs:
    true_driver_hint: str
    # Direction (+1 pushes toward hardline control, -1 pushes toward concession/opening)
    driver_polarity: int


@dataclass
class AttributionLog:
    """Full transparent audit record for one historical episode."""

    episode_id: str
    year_label: str
    title: str
    initial_prob: float
    post_revision_prob: float
    actual_outcome: int
    initial_brier: float
    post_brier: float
    m_cycle: float
    triggered_attribution: bool
    onion_layer: str  # "无须修正" | "第一层：外部黑天鹅" | "第二层：政体潮汐与代理指标" | "第三层：性格基线贝叶斯微调"
    revision_reason: str
    param_deltas: Dict[str, float] = field(default_factory=dict)
    snapshot_after: Dict[str, float] = field(default_factory=dict)
