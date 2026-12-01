"""Real-Time 2-Channel EEG Neurofeedback Studio package for the BCI Workshop."""

from .engine import NeurofeedbackEngine
from .models import (
    EEG_BANDS,
    NEURO_CONTROL_FEATURES,
    NEURO_FEATURE_CHANNELS,
    NEURO_FILTERED_CHANNELS,
    CausalFilterSpec,
    NeuroArtifactEvent,
    NeuroControlConfig,
    NeuroPipelineConfig,
    NeuroSnapshot,
)

__all__ = [
    "CausalFilterSpec",
    "EEG_BANDS",
    "NEURO_CONTROL_FEATURES",
    "NEURO_FEATURE_CHANNELS",
    "NEURO_FILTERED_CHANNELS",
    "NeuroArtifactEvent",
    "NeuroControlConfig",
    "NeuroPipelineConfig",
    "NeuroSnapshot",
    "NeurofeedbackEngine",
]
