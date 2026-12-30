# spectroview/ai_features/stt/__init__.py
"""Modular local Speech-to-Text (STT) subsystem powered exclusively by TinyASR."""

from __future__ import annotations

from spectroview.ai_features.stt.m_stt_models import (
    DEFAULT_STT_LANGUAGE,
    SUPPORTED_STT_MODELS,
    STTFileSpec,
    STTModelSpec,
    STTModelStatus,
    delete_model_dir,
    get_model_dir,
    get_model_spec,
    get_model_spec_by_id,
    list_model_statuses,
    normalize_stt_language,
    validate_model_dir,
)
from spectroview.ai_features.stt.m_tinyasr_engine import (
    TinyASREngineCache,
    TinyASRInferenceError,
    TinyASRRuntimeMissingError,
    is_onnxruntime_available,
)
from spectroview.ai_features.stt.m_vad_segmenter import VADConfig, VADSegmenter

__all__ = [
    "DEFAULT_STT_LANGUAGE",
    "SUPPORTED_STT_MODELS",
    "STTFileSpec",
    "STTModelSpec",
    "STTModelStatus",
    "TinyASREngineCache",
    "TinyASRInferenceError",
    "TinyASRRuntimeMissingError",
    "VADConfig",
    "VADSegmenter",
    "delete_model_dir",
    "get_model_dir",
    "get_model_spec",
    "get_model_spec_by_id",
    "is_onnxruntime_available",
    "list_model_statuses",
    "normalize_stt_language",
    "validate_model_dir",
]
