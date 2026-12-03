"""Optional LSL marker outlet so game events can be aligned with the EEG recording.

Markers are plain strings, e.g. ``round_start|mode=game|view=pov``. If pylsl is not
installed, every call is a silent no-op so the game still runs.
"""

from __future__ import annotations

MARKER_STREAM_NAME = "FocusGameMarkers"


class MarkerOutlet:
    def __init__(self, enabled: bool = True) -> None:
        self._outlet = None
        if not enabled:
            return
        try:
            from pylsl import StreamInfo, StreamOutlet, cf_string

            info = StreamInfo(MARKER_STREAM_NAME, "Markers", 1, 0.0, cf_string, "biu_bci_focus_tug_of_war_markers")
            self._outlet = StreamOutlet(info)
        except Exception:
            self._outlet = None

    @property
    def active(self) -> bool:
        return self._outlet is not None

    def send(self, event: str, **fields: object) -> None:
        if self._outlet is None:
            return
        parts = [event] + [f"{k}={v}" for k, v in fields.items()]
        try:
            self._outlet.push_sample(["|".join(parts)])
        except Exception:
            pass
