"""Encapsulated LSL input/output and realistic 2-channel EEG simulator for Neurofeedback."""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from .models import (
    NEURO_FEATURE_CHANNELS,
    NEURO_FILTERED_CHANNELS,
    NeuroArtifactEvent,
    NeuroSnapshot,
)

_OWN_STREAM_NAMES = {
    "NeurofeedbackFeatures",
    "NeurofeedbackEvents",
    "NeurofeedbackFiltered",
    "NeurofeedbackControl",
    "SyntheticEEGSignals",
    "BiofeedbackStimulus",
    "BiofeedbackFeatures",
    "BiofeedbackEvents",
    "BiofeedbackFiltered",
    "BiofeedbackControl",
    "SyntheticBioSignals",
}


def discover_eeg_lsl_streams(timeout_s: float = 1.0) -> list[dict[str, Any]]:
    """Resolve active LSL numeric streams while filtering out broadcast/stimulus outlets."""
    from pylsl import resolve_streams

    streams = resolve_streams(wait_time=timeout_s)
    found: list[dict[str, Any]] = []
    for info in streams:
        name = str(info.name())
        stype = str(info.type())
        if name in _OWN_STREAM_NAMES:
            continue
        if stype.lower() in {"markers", "marker", "events", "event"}:
            continue
        found.append(
            {
                "name": name,
                "type": stype,
                "channel_count": int(info.channel_count()),
                "nominal_srate": float(info.nominal_srate()),
                "source_id": info.source_id(),
                "uid": info.uid(),
                "info": info,
            }
        )

    def _priority(meta: dict[str, Any]) -> tuple[int, str]:
        txt = f"{meta['name']} {meta['type']}".lower()
        is_eeg = any(k in txt for k in ("obci", "openbci", "eeg", "timeseries", "ganglion", "muse"))
        return (0 if is_eeg else 1, txt)

    found.sort(key=_priority)
    return found


class LSLInputSource:
    """Non-blocking LSL StreamInlet wrapper for 2-4+ channel EEG streams (e.g. OpenBCI GUI)."""

    def __init__(self, stream_info: Any) -> None:
        from pylsl import StreamInlet

        self.inlet = StreamInlet(stream_info, max_buflen=10, recover=True)
        self.name = str(stream_info.name())
        self.nominal_srate = float(stream_info.nominal_srate())
        self.channel_count = int(stream_info.channel_count())
        self.channel_labels = self._extract_labels(self.inlet.info(), self.channel_count)
        self._t0: float | None = None
        self._total_samples = 0
        self._first_ts: float | None = None
        self._last_ts: float | None = None

    @staticmethod
    def _extract_labels(info: Any, n_ch: int) -> list[str]:
        labels: list[str] = []
        try:
            ch = info.desc().child("channels").child("channel")
            while not ch.empty():
                lbl = ch.child_value("label")
                labels.append(lbl if lbl else f"Ch{len(labels) + 1}")
                ch = ch.next_sibling("channel")
        except Exception:
            pass
        if len(labels) == n_ch:
            return labels
        return [f"Ch{i + 1}" for i in range(n_ch)]

    @property
    def effective_srate(self) -> float:
        if self.nominal_srate > 0:
            return self.nominal_srate
        if (
            self._total_samples >= 20
            and self._first_ts is not None
            and self._last_ts is not None
            and (self._last_ts - self._first_ts) > 0.2
        ):
            return float((self._total_samples - 1) / (self._last_ts - self._first_ts))
        return 200.0

    def pull(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        chunk_samples: list[np.ndarray] = []
        chunk_ts: list[np.ndarray] = []
        for _ in range(4):
            samples, timestamps = self.inlet.pull_chunk(timeout=0.0, max_samples=2048)
            if not timestamps:
                break
            arr = np.asarray(samples, dtype=float)
            if arr.ndim == 1:
                arr = arr[:, np.newaxis]
            chunk_samples.append(arr)
            chunk_ts.append(np.asarray(timestamps, dtype=float))
            if len(timestamps) < 2048:
                break

        if not chunk_ts:
            return (
                np.empty(0, dtype=float),
                np.empty(0, dtype=float),
                np.empty((0, self.channel_count), dtype=float),
            )

        lsl_t = chunk_ts[0] if len(chunk_ts) == 1 else np.concatenate(chunk_ts)
        data = chunk_samples[0] if len(chunk_samples) == 1 else np.vstack(chunk_samples)
        if self._t0 is None:
            self._t0 = float(lsl_t[0])
            self._first_ts = float(lsl_t[0])
        self._last_ts = float(lsl_t[-1])
        self._total_samples += len(lsl_t)
        return lsl_t - self._t0, lsl_t, data

    def close(self) -> None:
        try:
            self.inlet.close_stream()
        except Exception:
            pass


class SyntheticEEGSource:
    """2-channel 200 Hz OpenBCI Ganglion-like EEG simulator (Alpha/Beta states + blinks)."""

    def __init__(self, fs: float = 200.0, seed: int = 108, preprocessed: bool = True) -> None:
        self.fs = float(fs)
        self.nominal_srate = self.fs
        self.channel_count = 2
        self.channel_labels = ["EEG Ch1 (Sim)", "EEG Ch2 (Sim)"]
        self.preprocessed = bool(preprocessed)
        self._rng = np.random.default_rng(seed)
        self._last_wall = time.monotonic()
        self._sample_idx = 0
        self._t0_lsl: float | None = None
        self._blink_period_s = 13.0

    def reset(self) -> None:
        self._last_wall = time.monotonic()
        self._sample_idx = 0
        self._t0_lsl = None

    def _synth_channels(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Alternate smoothly between Relaxed (Alpha-dominant) and Focused (Beta-dominant) states
        cycle = 0.5 * (1.0 + np.cos(2.0 * np.pi * t / 16.0))  # 1 at t=0,16..; 0 at t=8,24..
        alpha_amp = 7.0 + 18.0 * cycle
        beta_amp = 4.0 + 10.0 * (1.0 - cycle)
        theta_amp = 5.5 + 3.0 * np.sin(2.0 * np.pi * 0.05 * t)

        a_wave = alpha_amp * (
            0.75 * np.sin(2.0 * np.pi * 10.2 * t)
            + 0.25 * np.sin(2.0 * np.pi * 9.4 * t + 0.7)
        )
        b_wave = beta_amp * (
            0.65 * np.sin(2.0 * np.pi * 18.5 * t + 0.3)
            + 0.35 * np.sin(2.0 * np.pi * 22.0 * t + 1.1)
        )
        th_wave = theta_amp * np.sin(2.0 * np.pi * 5.8 * t + 0.5)

        n1 = self._rng.normal(0.0, 5.5, size=len(t))
        n2 = self._rng.normal(0.0, 5.5, size=len(t))

        # Slight realistic left/right frontal Alpha asymmetry
        ch1 = 0.92 * a_wave + 1.02 * b_wave + th_wave + n1
        ch2 = 1.08 * a_wave + 0.98 * b_wave + th_wave + n2

        # Periodic frontal eye blink (~195 uV peak-to-peak every 13s, first blink around t=10s)
        mod_t = (t - 10.0) % self._blink_period_s
        # Shift centered around 0 via shortest distance to blink centers >= 10s
        dt_blink = np.where(mod_t > self._blink_period_s * 0.5, mod_t - self._blink_period_s, mod_t)
        blink_mask = t >= 9.0
        blink = np.where(
            blink_mask,
            190.0 * np.exp(-((dt_blink / 0.11) ** 2)) - 45.0 * np.exp(-(((dt_blink - 0.22) / 0.16) ** 2)),
            0.0,
        )
        ch1 += blink
        ch2 += 0.95 * blink

        if not self.preprocessed:
            # Add uncleaned DC offset, slow drift, and 50 Hz mains interference
            ch1 += 85.0 + 30.0 * np.sin(2.0 * np.pi * 0.12 * t) + 28.0 * np.sin(2.0 * np.pi * 50.0 * t)
            ch2 += -60.0 + 25.0 * np.cos(2.0 * np.pi * 0.10 * t) + 28.0 * np.sin(2.0 * np.pi * 50.0 * t + 0.2)

        return ch1, ch2

    def generate_n(self, n_samples: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from pylsl import local_clock

        if self._t0_lsl is None:
            self._t0_lsl = float(local_clock())
        idx = np.arange(self._sample_idx, self._sample_idx + n_samples, dtype=float)
        self._sample_idx += n_samples
        t_rel = idx / self.fs
        lsl_t = self._t0_lsl + t_rel
        ch1, ch2 = self._synth_channels(t_rel)
        return t_rel, lsl_t, np.column_stack([ch1, ch2])

    def pull(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        now = time.monotonic()
        dt = min(0.25, max(0.0, now - self._last_wall))
        n = int(dt * self.fs)
        if n <= 0:
            return np.empty(0, dtype=float), np.empty(0, dtype=float), np.empty((0, 2), dtype=float)
        self._last_wall += n / self.fs
        return self.generate_n(n)

    def close(self) -> None:
        pass


class NeurofeedbackLSLOutlets:
    """Encapsulated LSL broadcast streams for Neurofeedback Studio & Stage 3 visualizers."""

    def __init__(
        self,
        feature_rate_hz: float = 25.0,
        sample_rate_hz: float = 200.0,
        raw_channel_labels: list[str] | None = None,
    ) -> None:
        from pylsl import StreamInfo, StreamOutlet, cf_float32, cf_string

        f_info = StreamInfo(
            name="NeurofeedbackFeatures",
            type="Neurofeedback",
            channel_count=len(NEURO_FEATURE_CHANNELS),
            nominal_srate=float(feature_rate_hz),
            channel_format=cf_float32,
            source_id="biu_bci_neurofeedback_features_2026",
        )
        chns = f_info.desc().append_child("channels")
        for lbl, unit in NEURO_FEATURE_CHANNELS:
            ch = chns.append_child("channel")
            ch.append_child_value("label", lbl)
            ch.append_child_value("unit", unit)
            ch.append_child_value("type", "Neurofeedback")

        e_info = StreamInfo(
            name="NeurofeedbackEvents",
            type="Markers",
            channel_count=1,
            nominal_srate=0.0,
            channel_format=cf_string,
            source_id="biu_bci_neurofeedback_events_2026",
        )

        flt_info = StreamInfo(
            name="NeurofeedbackFiltered",
            type="NeurofeedbackFiltered",
            channel_count=len(NEURO_FILTERED_CHANNELS),
            nominal_srate=float(sample_rate_hz),
            channel_format=cf_float32,
            source_id="biu_bci_neurofeedback_filtered_2026",
        )
        flt_chns = flt_info.desc().append_child("channels")
        for lbl, unit in NEURO_FILTERED_CHANNELS:
            ch = flt_chns.append_child("channel")
            ch.append_child_value("label", lbl)
            ch.append_child_value("unit", unit)
            ch.append_child_value("type", "NeurofeedbackFiltered")

        c_info = StreamInfo(
            name="NeurofeedbackControl",
            type="BiofeedbackControl",
            channel_count=1,
            nominal_srate=float(feature_rate_hz),
            channel_format=cf_float32,
            source_id="biu_bci_neurofeedback_control_2026",
        )
        c_ch = c_info.desc().append_child("channels").append_child("channel")
        c_ch.append_child_value("label", "neurofeedback_norm")
        c_ch.append_child_value("unit", "0-1")
        c_ch.append_child_value("type", "BiofeedbackControl")

        self.feature_outlet: StreamOutlet | None = StreamOutlet(f_info)
        self.event_outlet: StreamOutlet | None = StreamOutlet(e_info)
        self.filtered_outlet: StreamOutlet | None = StreamOutlet(flt_info)
        self.control_outlet: StreamOutlet | None = StreamOutlet(c_info)
        self.raw_outlet: StreamOutlet | None = None

        if raw_channel_labels:
            r_info = StreamInfo(
                name="SyntheticEEGSignals",
                type="EEG",
                channel_count=len(raw_channel_labels),
                nominal_srate=float(sample_rate_hz),
                channel_format=cf_float32,
                source_id="biu_bci_synthetic_eeg_2026",
            )
            r_chns = r_info.desc().append_child("channels")
            for lbl in raw_channel_labels:
                ch = r_chns.append_child("channel")
                ch.append_child_value("label", str(lbl))
                ch.append_child_value("type", "EEG")
            self.raw_outlet = StreamOutlet(r_info)

        self._feature_period_s = 1.0 / max(1.0, float(feature_rate_hz))
        self._last_feature_push_wall: float = 0.0

    def push_features(self, snapshot: NeuroSnapshot, lsl_ts: float, force: bool = False) -> bool:
        if self.feature_outlet is None:
            return False
        now = time.monotonic()
        if not force and (now - self._last_feature_push_wall) < self._feature_period_s:
            return False
        self.feature_outlet.push_sample(snapshot.to_feature_list(), timestamp=float(lsl_ts))
        if self.control_outlet is not None:
            self.control_outlet.push_sample([float(snapshot.neurofeedback_norm)], timestamp=float(lsl_ts))
        self._last_feature_push_wall = now
        return True

    def push_event(self, ev: NeuroArtifactEvent) -> None:
        if self.event_outlet is not None:
            payload = json.dumps(
                {
                    "kind": ev.kind,
                    "time_s": round(ev.time_s, 4),
                    "channel": ev.channel,
                    "amplitude": round(ev.value, 4),
                    "threshold": round(ev.threshold, 4),
                }
            )
            self.event_outlet.push_sample([payload], timestamp=float(ev.lsl_time))

    def push_filtered_chunk(self, rows: np.ndarray, lsl_timestamps: np.ndarray) -> None:
        if self.filtered_outlet is None or len(rows) == 0:
            return
        arr = np.ascontiguousarray(rows, dtype=np.float32)
        self.filtered_outlet.push_chunk(arr, timestamp=np.asarray(lsl_timestamps, dtype=float).tolist())

    def push_raw_chunk(self, rows: np.ndarray, lsl_timestamps: np.ndarray) -> None:
        if self.raw_outlet is None or len(rows) == 0:
            return
        arr = np.ascontiguousarray(rows, dtype=np.float32)
        self.raw_outlet.push_chunk(arr, timestamp=np.asarray(lsl_timestamps, dtype=float).tolist())

    def close(self) -> None:
        self.feature_outlet = None
        self.event_outlet = None
        self.filtered_outlet = None
        self.control_outlet = None
        self.raw_outlet = None
