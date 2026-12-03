"""Real-Time 2-Channel EEG Neurofeedback Studio package for the BCI Workshop."""

from .engine import NeurofeedbackEngine
from .models import (
    EEG_BANDS,
    NEURO_CONTROL_FEATURES,
    NEURO_FEATURE_CHANNELS,
    NEURO_FILTERED_CHANNELS,
    AsymmetryConfig,
    BlinkDetectorConfig,
    CausalFilterSpec,
    ERDERSConfig,
    ERPTemplateConfig,
    NeuroArtifactEvent,
    NeuroControlConfig,
    NeuroPipelineConfig,
    NeuroSnapshot,
    SSVEPCCAConfig,
)

__all__ = [
    "AsymmetryConfig",
    "BlinkDetectorConfig",
    "CausalFilterSpec",
    "EEG_BANDS",
    "ERDERSConfig",
    "ERPTemplateConfig",
    "NEURO_CONTROL_FEATURES",
    "NEURO_FEATURE_CHANNELS",
    "NEURO_FILTERED_CHANNELS",
    "NeuroArtifactEvent",
    "NeuroControlConfig",
    "NeuroPipelineConfig",
    "NeuroSnapshot",
    "NeurofeedbackEngine",
    "SSVEPCCAConfig",
]
