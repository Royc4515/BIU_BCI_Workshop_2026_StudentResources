"""Data models, LSL schema, frequency bands, and calibration state for Real-Time Neurofeedback."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

REALTIME_FILTER_TYPES: tuple[str, ...] = ("lowpass", "highpass", "bandpass", "bandstop")

REALTIME_FILTER_DISPLAY_NAMES: dict[str, str] = {
    "lowpass": "Lowpass",
    "highpass": "Highpass",
    "bandpass": "Bandpass",
    "bandstop": "Bandstop",
}

EEG_BANDS: tuple[tuple[str, float, float], ...] = (
    ("delta", 1.0, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("smr", 12.0, 15.0),
    ("beta", 13.0, 30.0),
    ("gamma", 30.0, 45.0),
)


def new_filter_id() -> str:
    return uuid.uuid4().hex[:8]


@dataclass
class CausalFilterSpec:
    """Single causal IIR Butterworth filter stage for optional EEG preprocessing."""

    filter_type: str
    params: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    id: str = field(default_factory=new_filter_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "filter_type": self.filter_type,
            "enabled": bool(self.enabled),
            "params": dict(self.params),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CausalFilterSpec":
        return cls(
            id=str(data.get("id") or new_filter_id()),
            filter_type=str(data["filter_type"]),
            enabled=bool(data.get("enabled", True)),
            params=dict(data.get("params", {})),
        )


def default_eeg_filters(low_hz: float = 1.0, high_hz: float = 45.0, include_notch: bool = True) -> list[CausalFilterSpec]:
    specs = [
        CausalFilterSpec(
            filter_type="bandpass",
            params={"low_hz": float(low_hz), "high_hz": float(high_hz), "order": 4},
        )
    ]
    if include_notch:
        specs.append(
            CausalFilterSpec(
                filter_type="bandstop",
                params={"low_hz": 48.0, "high_hz": 52.0, "order": 4},
            )
        )
    return specs


NEURO_FEATURE_CHANNELS: list[tuple[str, str]] = [
    ("eeg_ch1", "uV"),
    ("eeg_ch2", "uV"),
    ("delta_rel", "ratio"),
    ("theta_rel", "ratio"),
    ("alpha_rel", "ratio"),
    ("smr_rel", "ratio"),
    ("beta_rel", "ratio"),
    ("gamma_rel", "ratio"),
    ("alpha_beta_ratio", "ratio"),
    ("theta_beta_ratio", "ratio"),
    ("engagement_idx", "ratio"),
    ("alpha_asymmetry", "log_diff"),
    ("peak_alpha_hz", "Hz"),
    ("artifact_flag", "flag"),
    ("signal_quality", "0-1"),
    ("neurofeedback_norm", "0-1"),
]

NEURO_FILTERED_CHANNELS: list[tuple[str, str]] = [
    ("eeg_ch1_filt", "uV"),
    ("eeg_ch2_filt", "uV"),
]

NEURO_CONTROL_FEATURES: tuple[tuple[str, str], ...] = (
    ("alpha_rel", "Relative Alpha (8–13 Hz)"),
    ("beta_rel", "Relative Beta (13–30 Hz)"),
    ("theta_rel", "Relative Theta (4–8 Hz)"),
    ("smr_rel", "Relative SMR (12–15 Hz)"),
    ("delta_rel", "Relative Delta (1–4 Hz)"),
    ("gamma_rel", "Relative Gamma (30–45 Hz)"),
    ("alpha_beta_ratio", "Alpha / Beta Ratio"),
    ("theta_beta_ratio", "Theta / Beta Ratio"),
    ("engagement_idx", "Engagement: Beta / (Alpha + Theta)"),
    ("alpha_asymmetry", "Frontal Alpha Asymmetry (ln Ch2 - ln Ch1)"),
    ("alpha_abs", "Absolute Alpha Power (uV^2)"),
    ("beta_abs", "Absolute Beta Power (uV^2)"),
    ("peak_alpha_hz", "Peak Alpha Frequency (Hz)"),
)


def _default_control_weights() -> dict[str, float]:
    return {
        "alpha_rel": 1.0,
        "beta_rel": 0.0,
        "theta_rel": 0.0,
        "smr_rel": 0.0,
        "alpha_beta_ratio": 0.0,
        "theta_beta_ratio": 0.0,
        "engagement_idx": 0.0,
        "alpha_asymmetry": 0.0,
    }


@dataclass
class NeuroControlConfig:
    """Configuration for the concise normalized [0, 1] neurofeedback control channel."""

    mode: str = "single"  # "single" or "weighted"
    primary_feature: str = "alpha_rel"
    weights: dict[str, float] = field(default_factory=_default_control_weights)
    norm_mode: str = "manual"  # "manual" or "calibration"
    manual_min: float = 0.05
    manual_max: float = 0.45
    cal_min: float = 0.05
    cal_max: float = 0.45
    cal_sigma: float = 2.0
    cal_feature_stats: dict[str, list[float]] = field(default_factory=dict)
    invert: bool = False
    smoothing: float = 0.30

    def recompute_cal_bounds(self) -> tuple[float, float]:
        """Recompute [cal_min, cal_max] from calibrated clean EEG baseline stats."""
        if not self.cal_feature_stats:
            return self.cal_min, self.cal_max

        sigma = max(0.25, float(self.cal_sigma))
        if self.mode == "weighted":
            mean_sum = 0.0
            var_sum = 0.0
            any_matched = False
            for k, w in self.weights.items():
                wf = float(w)
                if abs(wf) < 1e-12:
                    continue
                stats = self.cal_feature_stats.get(k)
                if stats and len(stats) >= 2:
                    any_matched = True
                    mean_sum += wf * float(stats[0])
                    var_sum += (wf * float(stats[1])) ** 2
            if not any_matched:
                return self.cal_min, self.cal_max
            std_sum = float(var_sum**0.5)
            pad = max(sigma * std_sum, max(0.02, 0.05 * abs(mean_sum)))
            self.cal_min = float(mean_sum - pad)
            self.cal_max = float(mean_sum + pad)
            return self.cal_min, self.cal_max

        stats = self.cal_feature_stats.get(self.primary_feature)
        if not stats or len(stats) < 2:
            return self.cal_min, self.cal_max
        mu = float(stats[0])
        sd = float(stats[1])
        if sd > 1e-6:
            lo = mu - sigma * sd
            hi = mu + sigma * sd
        elif len(stats) >= 4 and (float(stats[3]) - float(stats[2])) > 1e-6:
            lo = float(stats[2])
            hi = float(stats[3])
        else:
            pad = max(0.05, 0.1 * abs(mu))
            lo = mu - pad
            hi = mu + pad
        self.cal_min = float(lo)
        self.cal_max = float(hi)
        return self.cal_min, self.cal_max

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": str(self.mode),
            "primary_feature": str(self.primary_feature),
            "weights": {str(k): float(v) for k, v in self.weights.items()},
            "norm_mode": str(self.norm_mode),
            "manual_min": float(self.manual_min),
            "manual_max": float(self.manual_max),
            "cal_min": float(self.cal_min),
            "cal_max": float(self.cal_max),
            "cal_sigma": float(self.cal_sigma),
            "cal_feature_stats": {
                str(k): [float(x) for x in v] for k, v in self.cal_feature_stats.items()
            },
            "invert": bool(self.invert),
            "smoothing": float(self.smoothing),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NeuroControlConfig":
        weights = _default_control_weights()
        if isinstance(data.get("weights"), dict):
            for k, v in data["weights"].items():
                weights[str(k)] = float(v)
        stats: dict[str, list[float]] = {}
        if isinstance(data.get("cal_feature_stats"), dict):
            for k, v in data["cal_feature_stats"].items():
                if isinstance(v, (list, tuple)):
                    stats[str(k)] = [float(x) for x in v]
        return cls(
            mode=str(data.get("mode", "single")),
            primary_feature=str(data.get("primary_feature", "alpha_rel")),
            weights=weights,
            norm_mode=str(data.get("norm_mode", "manual")),
            manual_min=float(data.get("manual_min", 0.05)),
            manual_max=float(data.get("manual_max", 0.45)),
            cal_min=float(data.get("cal_min", 0.05)),
            cal_max=float(data.get("cal_max", 0.45)),
            cal_sigma=float(data.get("cal_sigma", 2.0)),
            cal_feature_stats=stats,
            invert=bool(data.get("invert", False)),
            smoothing=float(data.get("smoothing", 0.30)),
        )


@dataclass
class NeuroPipelineConfig:
    """Configuration for 2-channel EEG preprocessing, rolling PSD, artifact gating, and LSL."""

    display_window_s: float = 15.0
    psd_window_s: float = 2.0
    history_window_s: float = 60.0

    # OpenBCI GUI streams can already carry filtered/notched EEG; when True, skip heavy
    # default bandpass+notch stack unless user explicitly adds/enables stages in Advanced.
    input_already_preprocessed: bool = True
    remove_dc_offset: bool = True
    notch_50hz: bool = False
    channel_combine_mode: str = "mean"  # "mean", "ch1", "ch2"

    artifact_ptp_uv: float = 150.0
    artifact_emg_ratio: float = 0.45
    hold_control_on_artifact: bool = True

    calibration_duration_s: float = 15.0
    eeg_filters: list[CausalFilterSpec] = field(
        default_factory=lambda: default_eeg_filters(1.0, 45.0, include_notch=False)
    )
    control: NeuroControlConfig = field(default_factory=NeuroControlConfig)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["eeg_filters"] = [f.to_dict() for f in self.eeg_filters]
        d["control"] = self.control.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NeuroPipelineConfig":
        valid = {
            k: v
            for k, v in data.items()
            if k in cls.__dataclass_fields__ and k not in {"eeg_filters", "control"}
        }
        cfg = cls(**valid)
        if "eeg_filters" in data and isinstance(data["eeg_filters"], list):
            cfg.eeg_filters = [CausalFilterSpec.from_dict(item) for item in data["eeg_filters"]]
        else:
            cfg.eeg_filters = default_eeg_filters(1.0, 45.0, include_notch=cfg.notch_50hz)
        if "control" in data and isinstance(data["control"], dict):
            cfg.control = NeuroControlConfig.from_dict(data["control"])
        return cfg


@dataclass
class NeuroArtifactEvent:
    """Event emitted when blink/EMG/rail artifact enters or clears."""

    kind: str  # "ARTIFACT_BLINK", "ARTIFACT_EMG", "SIGNAL_RECOVERED"
    time_s: float
    lsl_time: float
    channel: str
    value: float
    threshold: float
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class NeuroSnapshot:
    """Latest processed 2-channel EEG spectral & neurofeedback state."""

    eeg_ch1: float = 0.0
    eeg_ch2: float = 0.0
    delta_rel: float = 0.0
    theta_rel: float = 0.0
    alpha_rel: float = 0.0
    smr_rel: float = 0.0
    beta_rel: float = 0.0
    gamma_rel: float = 0.0
    alpha_beta_ratio: float = 0.0
    theta_beta_ratio: float = 0.0
    engagement_idx: float = 0.0
    alpha_asymmetry: float = 0.0
    peak_alpha_hz: float = 10.0
    artifact_flag: float = 0.0
    signal_quality: float = 1.0
    neurofeedback_norm: float = 0.0
    alpha_abs: float = 0.0
    beta_abs: float = 0.0

    def to_feature_list(self) -> list[float]:
        """Exact 16-element vector matching `NEURO_FEATURE_CHANNELS`."""
        return [
            float(self.eeg_ch1),
            float(self.eeg_ch2),
            float(self.delta_rel),
            float(self.theta_rel),
            float(self.alpha_rel),
            float(self.smr_rel),
            float(self.beta_rel),
            float(self.gamma_rel),
            float(self.alpha_beta_ratio),
            float(self.theta_beta_ratio),
            float(self.engagement_idx),
            float(self.alpha_asymmetry),
            float(self.peak_alpha_hz),
            float(self.artifact_flag),
            float(self.signal_quality),
            float(self.neurofeedback_norm),
        ]
