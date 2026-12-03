"""Unit + integration tests for MindPilot (no hardware needed).

Run from the ``Scripts`` folder:  python -m pytest mind_pilot/tests -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mind_pilot.actuators import ServoActuator, StepperActuator, matches_trigger  # noqa: E402
from mind_pilot.control import (Calibration, CalibrationError, CalibrationRecorder, ControlMapper,  # noqa: E402
                                ControlState, MapperConfig)
from mind_pilot.decoders import DECODERS, create_decoder  # noqa: E402
from mind_pilot.dsp import RingBuffer, StreamingFilter, make_bandpass_sos  # noqa: E402
from mind_pilot.engine import BciPipeline, SessionLogger  # noqa: E402
from mind_pilot.sources import LslMarkerListener, SignalSource, SimulatedSource  # noqa: E402


# --------------------------------------------------------------------------- helpers
def run_decoder(profile, key, chans, script, seconds, chunk=10, seed=1):
    """Feed simulator output through a decoder; ``script(sim, t)`` changes the 'person'."""
    sim = SimulatedSource(profile, seed=seed)
    dec = create_decoder(key)
    dec.setup(sim.fs, len(chans))
    feats, events = [], []
    for i in range(0, int(seconds * sim.fs), chunk):
        t = i / sim.fs
        script(sim, t)
        out = dec.process(sim.generate(chunk)[:, chans])
        if out.feature is not None:
            feats.append((t, out.feature))
        events += [(t, e) for e in out.events]
    return np.array(feats), events, dec


class ArraySource(SignalSource):
    """Deterministic source for pipeline tests: replays a SimulatedSource chunk by chunk."""

    def __init__(self, sim: SimulatedSource, chunk: int = 10) -> None:
        self.sim, self.chunk = sim, chunk
        self.fs, self.n_channels = sim.fs, sim.n_channels
        self.labels, self.default_channels, self.name = sim.labels, sim.default_channels, "array"

    def read(self):
        return self.sim.generate(self.chunk), np.zeros(self.chunk)


# --------------------------------------------------------------------------- DSP
def test_streaming_filter_matches_batch():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1000, 2))
    sos = make_bandpass_sos(200, 5, 30)
    sf = StreamingFilter(sos, 2)
    streamed = np.vstack([sf.process(x[i:i + 37]) for i in range(0, 1000, 37)])
    zi = signal.sosfilt_zi(sos)[:, :, None] * x[0][None, None, :]
    batch, _ = signal.sosfilt(sos, x, axis=0, zi=zi)
    assert np.allclose(streamed, batch)


def test_ring_buffer_keeps_newest():
    rb = RingBuffer(5, 1)
    rb.extend(np.arange(3))
    rb.extend(np.arange(3, 8))
    assert list(rb.latest()[:, 0]) == [3, 4, 5, 6, 7]
    assert list(rb.latest(2)[:, 0]) == [6, 7]


# --------------------------------------------------------------------------- decoders
def test_blink_single_and_double():
    def script(sim, t):
        if abs(t - 3.0) < 1e-9:
            sim.trigger_blink(1)
        if abs(t - 6.0) < 1e-9:
            sim.trigger_blink(2)

    _, events, _ = run_decoder("ganglion", "blink", [1, 3], script, 9)
    names = [e for _, e in events]
    assert names == ["BLINK", "BLINK", "DOUBLE_BLINK"]
    assert 3.0 < events[0][0] < 3.6 and 6.0 < events[2][0] < 7.0


def test_no_blinks_in_quiet_eeg():
    _, events, _ = run_decoder("ganglion", "blink", [1, 3], lambda s, t: None, 20)
    assert events == []


def test_floating_channels_do_not_fake_blinks():
    """Picking the wrong (unconnected) Ganglion pins must not produce clicks."""
    _, events, _ = run_decoder("ganglion", "blink", [0, 2], lambda s, t: None, 15)
    assert "DOUBLE_BLINK" not in [e for _, e in events]


@pytest.mark.parametrize("profile,key,chans", [("ganglion", "jaw_clench", [1, 3]), ("emg", "emg_envelope", [0])])
def test_emg_power_separates_clench(profile, key, chans):
    def script(sim, t):
        sim.state.clench = 5.0 <= t < 8.0

    feats, _, _ = run_decoder(profile, key, chans, script, 10)
    t, f = feats[:, 0], feats[:, 1]
    rest, active = f[(t > 1) & (t < 5)], f[(t > 5.5) & (t < 8)]
    assert active.mean() - rest.mean() > 1.0  # > 10x power


@pytest.mark.parametrize("key,attr", [("alpha_relax", "relax"), ("engagement", "focus")])
def test_spectral_ratio_follows_state(key, attr):
    def script(sim, t):
        setattr(sim.state, attr, 0.9 if t >= 10 else 0.1)

    feats, _, _ = run_decoder("ganglion", key, [1, 3], script, 20)
    t, f = feats[:, 0], feats[:, 1]
    assert np.median(f[t > 14]) > 2 * np.median(f[(t > 3) & (t < 10)])


def test_heart_rate_tracks_bpm():
    def script(sim, t):
        sim.state.heart_bpm = 60.0 if t < 15 else 110.0

    feats, events, _ = run_decoder("ecg", "heart_rate", [0], script, 30, chunk=25)
    t, bpm = feats[:, 0], feats[:, 1]
    assert abs(np.median(bpm[(t > 8) & (t < 15)]) - 60) < 5
    assert abs(np.median(bpm[t > 22]) - 110) < 8
    assert 38 <= sum(e == "HEARTBEAT" for _, e in events) <= 46


def test_every_decoder_handles_empty_and_tiny_chunks():
    for key in DECODERS:
        dec = create_decoder(key)
        dec.setup(200.0, 2)
        assert dec.process(np.empty((0, 2))).feature is None
        for _ in range(50):
            dec.process(np.random.default_rng(0).standard_normal((1, 2)))


def test_unknown_decoder_raises():
    with pytest.raises(ValueError):
        create_decoder("telepathy")


# --------------------------------------------------------------------------- control
def test_calibration_normalizes_and_rejects_garbage():
    dec = create_decoder("jaw_clench")
    rec = CalibrationRecorder()
    rec.begin("rest")
    for v in np.random.default_rng(1).normal(0.4, 0.05, 50):
        rec.add(v)
    rec.begin("active")
    for v in np.random.default_rng(2).normal(2.5, 0.2, 50):
        rec.add(v)
    cal = rec.build(dec)
    assert cal.quality == "excellent"
    assert cal.normalize(0.4) == pytest.approx(0.0, abs=0.05)
    assert cal.normalize(2.5) == pytest.approx(1.0, abs=0.05)

    bad = CalibrationRecorder()
    for phase in ("rest", "active"):
        bad.begin(phase)
        for v in np.random.default_rng(3).normal(1.0, 0.1, 50):
            bad.add(v)
    with pytest.raises(CalibrationError):
        bad.build(dec)


def test_calibration_roundtrip(tmp_path):
    cal = Calibration(0.1, 0.9, 2.5, "alpha_relax")
    cal.save(tmp_path / "c.json")
    assert Calibration.load(tmp_path / "c.json") == cal


def test_mapper_hysteresis_emits_on_off_once():
    m = ControlMapper(MapperConfig(smoothing_s=0.0), active_name="CLENCH")
    m.calibration = Calibration(0.0, 1.0)
    events = []
    for i, v in enumerate([0.1, 0.7, 0.6, 0.5, 0.7, 0.3, 0.2]):
        events += m.update(v, i * 0.1).events
    assert events == ["CLENCH_ON", "CLENCH_OFF"]


def test_mapper_invert_and_decreasing_calibration():
    m = ControlMapper(MapperConfig(smoothing_s=0.0, invert=True))
    m.calibration = Calibration(low=2.0, high=1.0)  # feature goes DOWN when active
    assert m.update(1.0, 0.0).value == pytest.approx(0.0)


def test_auto_range_does_not_flicker_on_pure_noise():
    m = ControlMapper(MapperConfig(smoothing_s=0.3), active_name="X")
    rng = np.random.default_rng(5)
    events = []
    for i in range(1500):  # 60 s of noise at 25 Hz
        events += m.update(0.4 + 0.05 * rng.standard_normal(), i / 25).events
    assert events == []


# --------------------------------------------------------------------------- actuators
def test_trigger_matching():
    trig = ("DOUBLE_BLINK", "*_ON")
    assert matches_trigger("DOUBLE_BLINK", trig) and matches_trigger("CLENCH_ON", trig)
    assert not matches_trigger("BLINK", trig) and not matches_trigger("CLENCH_OFF", trig)


def test_servo_protocol_matches_course_sketch():
    servo = ServoActuator("loop://", mode="continuous", min_interval_s=0.0)
    servo.connect()
    servo.update(ControlState(value=0.5), [], now=1.0)
    servo.update(ControlState(value=0.505), [], now=2.0)  # inside dead-band -> not resent
    servo.update(ControlState(value=1.0), [], now=3.0)
    assert servo.sent == ["0.50", "1.00"]
    servo.close()


def test_servo_toggle_and_pulse():
    tog = ServoActuator("loop://", mode="toggle", min_interval_s=0.0)
    tog.connect()
    for now, ev in ((1, []), (2, ["DOUBLE_BLINK"]), (3, ["BLINK"]), (4, ["CLENCH_ON"])):
        tog.update(ControlState(), ev, now)
    assert tog.sent == ["0.00", "1.00", "0.00"]

    pul = ServoActuator("loop://", mode="pulse", min_interval_s=0.0, pulse_s=0.5)
    pul.connect()
    for now, ev in ((1.0, []), (2.0, ["DOUBLE_BLINK"]), (2.2, []), (2.6, [])):
        pul.update(ControlState(), ev, now)
    assert pul.sent == ["0.00", "1.00", "0.00"]


def test_stepper_waits_for_ok_before_next_goto():
    st = StepperActuator("loop://", max_deg=180, step_deg=5)
    st.connect()
    st.update(ControlState(value=0.5), [], 1.0)
    st.update(ControlState(value=1.0), [], 1.1)  # busy -> no new GOTO yet
    assert st.sent == ["GOTO:90.0"]
    st.ser.read(st.ser.in_waiting)  # discard our own loopback echo
    st.ser.write(b"OK:GOTO\n")  # board says: done
    st.update(ControlState(value=1.0), ["CLENCH_ON"], 1.2)
    assert st.sent[-2:] == ["BLINK:G:1", "GOTO:180.0"]


# --------------------------------------------------------------------------- engine / misc
def test_pipeline_end_to_end_with_calibration(tmp_path):
    sim = SimulatedSource("ganglion", seed=3)
    logger = SessionLogger(tmp_path / "log.csv")
    pipe = BciPipeline(ArraySource(sim), [1, 3], create_decoder("jaw_clench"),
                       MapperConfig(smoothing_s=0.1), logger=logger)
    servo = ServoActuator("loop://", mode="toggle", min_interval_s=0.0)
    pipe.start()
    pipe.add_actuator(servo)

    def run(seconds):
        for _ in range(int(seconds * 20)):  # 10 samples @200 Hz = 50 ms per tick
            pipe.tick()

    pipe.begin_calibration_phase("rest")
    run(3)
    sim.state.clench = True
    pipe.begin_calibration_phase("active")
    run(3)
    pipe.end_calibration_phase()
    sim.state.clench = False
    cal = pipe.finish_calibration()
    assert cal.quality in ("good", "excellent")

    run(2)
    sim.state.clench = True
    run(1)
    sim.state.clench = False
    run(2)
    pipe.stop()
    assert pipe.event_counts.get("CLENCH_ON") == 1 and pipe.event_counts.get("CLENCH_OFF") == 1
    assert servo.sent[-1] == "1.00"  # toggled once
    rows = (tmp_path / "log.csv").read_text().splitlines()
    calib_rows = [r for r in rows if r.endswith((",rest", ",active"))]
    assert calib_rows, "calibration phases are labelled in the log"
    assert sum("CLENCH_ON" in r for r in rows if r not in calib_rows) == 1


def test_pipeline_rejects_bad_channels():
    with pytest.raises(ValueError):
        BciPipeline(SimulatedSource("emg"), [3], create_decoder("emg_envelope"))


def test_studio_marker_parsing():
    assert LslMarkerListener.parse('{"kind": "ARTIFACT_BLINK", "time_s": 1}') == "BLINK"
    assert LslMarkerListener.parse("plain") == "plain"


def test_autopilot_schedules_each_blink_once():
    sim = SimulatedSource("ganglion", autopilot=True, seed=0)
    dec = create_decoder("blink")
    dec.setup(sim.fs, 2)
    events = []
    for _ in range(0, int(9 * sim.fs), 10):
        events += dec.process(sim.generate(10)[:, [1, 3]]).events
    assert events == ["BLINK", "BLINK", "DOUBLE_BLINK"]


def test_heart_rate_uses_physiological_default_range():
    """Uncalibrated HR must not call 65 BPM 'high' just because it's the max seen so far."""
    m = ControlMapper(MapperConfig(smoothing_s=0.0), "HIGH_HR", default_range=(60.0, 100.0))
    events = []
    for i, bpm in enumerate([64.0, 65.5, 66.0] * 30):
        events += m.update(bpm, i * 0.5).events
    assert events == [] and m.state.value < 0.2
    assert m.update(95.0, 100.0).events == ["HIGH_HR_ON"]


def test_corridor_game_scoring():
    from mind_pilot.game import CorridorModel

    g = CorridorModel(seed=1)
    for _ in range(100):  # 10 s exactly on the corridor centre
        g.step(0.1, g.center(g.t + 0.1), [])
    assert g.score.tracking_pct > 99
    fa_before = g.score.false_alarms
    while g.beacon_until is None:
        g.step(0.1, 0.5, [])
    g.step(0.1, 0.5, ["CLENCH_ON"])
    assert g.score.hits == 1
    g.step(0.1, 0.5, ["BLINK"])  # single blinks are not triggers -> no false alarm
    assert g.score.false_alarms == fa_before
