"""Reproducibility of renders that use Vital's random generators (random phases, random LFOs,
noise...). See the random_seed argument of vita.Synth.

Renders are made in subprocesses: the bug being tested depended on what had been created before
in the process (including lazily built static tables), so each check needs a fresh process.
"""
import json
import os
import pickle
import subprocess
import sys

import vita

# Renders a patch that uses random sources (unison random phases, random LFO). Before vita
# 0.0.52, its audio depended on the number of synths created earlier in the process.
_RENDER_SCRIPT = r"""
import hashlib, json, sys
import numpy as np
import vita

seeds = json.loads(sys.argv[1])
pitches = np.array([48, 55, 60, 64])
velocities = np.full(4, 0.8, dtype=np.float32)
starts = 0.4 * np.arange(4, dtype=np.float32)
durations = np.full(4, 0.6, dtype=np.float32)
hashes = []
for seed in seeds:
    synth = vita.Synth() if seed is None else vita.Synth(random_seed=seed)
    synth.set_sample_rate(48000)
    synth.set_bpm(120.0)
    controls = synth.get_controls()
    controls["osc_1_unison_voices"].set(8)
    controls["osc_1_random_phase"].set(1.0)
    controls["filter_1_on"].set(1.0)
    assert synth.connect_modulation("random_1", "filter_1_cutoff")
    controls["modulation_1_amount"].set(0.8)
    audio = synth.render_notes(pitches, velocities, starts, durations, 2.5)
    assert np.abs(audio).max() > 1e-3, "silent render"
    hashes.append(hashlib.md5(np.ascontiguousarray(audio).tobytes()).hexdigest())
    del synth
print(json.dumps(hashes))
"""


def _render_hashes_in_new_process(seeds):
    """Creates one new synth per seed (None: default seed), in order, in a new Python process.
    Returns the md5 hashes of the rendered audio."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    result = subprocess.run(
        [sys.executable, "-c", _RENDER_SCRIPT, json.dumps(seeds)],
        capture_output=True, text=True, env=env, cwd=os.getcwd(), timeout=600,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_successive_synths_render_identically():
    # Includes the very first synth of the process (which builds the static tables)
    hashes = _render_hashes_in_new_process([None, None, None])
    assert len(set(hashes)) == 1, hashes
    # Same results in another process
    assert _render_hashes_in_new_process([None, None]) == hashes[:2]


def test_explicit_seed():
    hashes = _render_hashes_in_new_process([0, 1, 1, 0, 2, None])
    h0, h1, h1b, h0b, h2, h_default = hashes
    assert h0 == h0b == h_default  # the default seed is 0
    assert h1 == h1b
    assert len({h0, h1, h2}) == 3  # different seeds give different audio


def test_seed_counter_and_property():
    synth = vita.Synth(random_seed=1234)
    assert synth.random_seed == 1234
    # The counter restarts at random_seed, then one value is taken by each random generator
    assert vita.get_random_seed_counter() > 1234
    assert vita.Synth().random_seed == 0


def test_pickle_keeps_seed():
    synth = vita.Synth(random_seed=42)
    restored = pickle.loads(pickle.dumps(synth))
    assert restored.random_seed == 42

    def settings_without_sample(synth):
        # The sample data isn't bit-exact through a to_json/load_json round trip (unrelated
        # to random seeds, already the case before 0.0.52)
        settings = json.loads(synth.to_json())["settings"]
        del settings["sample"]
        return settings

    assert settings_without_sample(restored) == settings_without_sample(synth)


# ---------------------------------------------------------------------------------------------
# Synth.reset(random_seed=None) (0.0.53): opt-in reproducibility per render, whatever the history
# of the instance. Without it, a synth that is reused for several renders (as in a server) renders
# a preset differently depending on what it rendered before: random draws continue, voices are
# taken in another order, effects (reverb modulation, tails) and oscillators keep some state.
# ---------------------------------------------------------------------------------------------
import hashlib

import numpy as np
import pytest

_PITCHES = np.array([48, 60, 64, 67, 72, 62, 65, 69], dtype=np.int32)
_VELOCITIES = np.array([0.9, 0.7, 0.7, 0.7, 0.5, 0.8, 0.8, 0.8], dtype=np.float32)
_STARTS = np.array([0.0, 0.2, 0.2, 0.2, 0.7, 1.1, 1.2, 1.3], dtype=np.float32)
_DURATIONS = np.array([1.8, 0.4, 0.4, 0.4, 0.6, 0.5, 0.5, 0.5], dtype=np.float32)
_RENDER_S = 3.0


def _filter_mod(source):
    def patch(controls, synth):
        controls["osc_1_random_phase"].set(0.0)
        controls["filter_1_on"].set(1.0)
        controls["reverb_on"].set(1.0)
        assert synth.connect_modulation(source, "filter_1_cutoff")
        controls["modulation_1_amount"].set(0.8)
    return patch


def _random_lfo(style):
    def patch(controls, synth):
        _filter_mod("random_1")(controls, synth)
        controls["random_1_style"].set(style)
        controls["random_1_sync"].set(0.0)  # frequency in Hz (not tempo)
        controls["random_1_frequency"].set(2.0)
    return patch


def _unison(controls, synth):
    controls["osc_1_unison_voices"].set(8)
    controls["osc_1_random_phase"].set(1.0)
    controls["chorus_on"].set(1.0)


def _noise_sample(controls, synth):
    controls["osc_1_on"].set(0.0)
    controls["sample_on"].set(1.0)
    controls["sample_random_phase"].set(1.0)
    controls["delay_on"].set(1.0)


def _deterministic(controls, synth):
    # No random source: oscillator random phase off, one unison voice, no random modulation
    controls["osc_1_random_phase"].set(0.0)
    controls["osc_1_unison_voices"].set(1)
    controls["filter_1_on"].set(1.0)
    controls["reverb_on"].set(1.0)
    controls["chorus_on"].set(1.0)


_RANDOM_PATCHES = {
    "unison_random_phase": _unison,
    "note_random": _filter_mod("random"),
    "random_lfo_perlin": _random_lfo(0),
    "random_lfo_sample_and_hold": _random_lfo(1),
    "random_lfo_sin_interpolate": _random_lfo(2),
    "random_lfo_lorenz": _random_lfo(3),
    "noise_sample": _noise_sample,
}
_ALL_PATCHES = dict(_RANDOM_PATCHES, deterministic=_deterministic)


def _render(synth, patch, seed=0, reset=True):
    """ reset=True: the recommended opt-in sequence (reset, then preset, then tempo, then render) """
    if reset:
        synth.reset(seed)
    patch(synth.get_controls(), synth)
    synth.set_bpm(120.0)
    audio = synth.render_notes(_PITCHES, _VELOCITIES, _STARTS, _DURATIONS, _RENDER_S)
    assert np.abs(audio).max() > 1e-3, "silent render"
    return audio


def _new_synth(seed=0):
    synth = vita.Synth(random_seed=seed)
    synth.set_sample_rate(48000)
    return synth


@pytest.mark.parametrize("name", sorted(_ALL_PATCHES))
def test_reset_same_instance_a_b_a(name):
    patch, other = _ALL_PATCHES[name], _RANDOM_PATCHES["random_lfo_lorenz"]
    fresh = _render(_new_synth(), patch, reset=False)  # first render of a new synth (default path)
    synth = _new_synth()
    a1 = _render(synth, patch)
    _render(synth, other)
    _render(synth, patch, seed=7)
    a2 = _render(synth, patch)
    assert np.array_equal(a1, a2)
    assert np.array_equal(a1, fresh)  # reset(seed) == a new Synth(random_seed=seed)


def test_reset_two_instances_interleaved():
    s1, s2 = _new_synth(), _new_synth()
    renders = {}
    for i in range(2):
        for name, patch in _RANDOM_PATCHES.items():
            renders.setdefault(name, []).append(_render(s1 if i == 0 else s2, patch))
            _render(s2 if i == 0 else s1, _RANDOM_PATCHES["unison_random_phase"], seed=3)
    for name, (a, b) in renders.items():
        assert np.array_equal(a, b), name


@pytest.mark.parametrize("name", sorted(_RANDOM_PATCHES))
def test_reset_seeds_differ_on_random_patches(name):
    synth = _new_synth()
    a, b = _render(synth, _RANDOM_PATCHES[name], seed=0), _render(synth, _RANDOM_PATCHES[name], seed=1)
    assert not np.array_equal(a, b)


def test_reset_deterministic_patch_same_with_every_seed():
    synth = _new_synth()
    ref = _render(synth, _deterministic, seed=0)
    for seed in (1, 2, 12345):
        assert np.array_equal(_render(synth, _deterministic, seed=seed), ref)


def test_reset_keeps_sample_rate_and_sets_seed():
    synth = vita.Synth(random_seed=4)
    synth.set_sample_rate(44100)
    synth.reset()
    assert synth.random_seed == 4  # default: the current seed
    synth.reset(9)
    assert synth.random_seed == 9
    audio = synth.render_notes(_PITCHES[:1], _VELOCITIES[:1], _STARTS[:1], _DURATIONS[:1], 1.0)
    assert audio.shape == (2, 44100)


def test_without_reset_history_matters():
    # Documents the default behavior (unchanged): reusing a synth without reset() is not reproducible
    synth = _new_synth()
    a1 = _render(synth, _unison, reset=False)
    _render(synth, _RANDOM_PATCHES["random_lfo_lorenz"], reset=False)
    a2 = _render(synth, _unison, reset=False)
    assert not np.array_equal(a1, a2)


_RESET_SCRIPT = r"""
import hashlib, json, sys
sys.path.insert(0, sys.argv[1])
import test_random_seed as t
synth = t._new_synth()
hashes = {}
for name in sorted(t._ALL_PATCHES, reverse=True):
    audio = t._render(synth, t._ALL_PATCHES[name])
    hashes[name] = hashlib.md5(audio.tobytes()).hexdigest()
print(json.dumps(hashes))
"""


def test_reset_same_in_another_process():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    result = subprocess.run([sys.executable, "-c", _RESET_SCRIPT, os.path.dirname(os.path.abspath(__file__))],
                            capture_output=True, text=True, env=env, timeout=600)
    assert result.returncode == 0, result.stderr
    other = json.loads(result.stdout.strip().splitlines()[-1])
    synth = _new_synth()
    for name in sorted(_ALL_PATCHES):
        assert hashlib.md5(_render(synth, _ALL_PATCHES[name]).tobytes()).hexdigest() == other[name], name


def test_randomness_report_matches_renders():
    # Loaded from the package's source: in the tests, "vita" may be the extension module alone (tests/vita.so)
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vita", "randomness.py")
    spec = importlib.util.spec_from_file_location("vita_randomness", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    randomness_report = module.randomness_report
    for name, patch in _ALL_PATCHES.items():
        synth = _new_synth()
        synth.reset(0)
        patch(synth.get_controls(), synth)
        report = randomness_report(synth.to_json())
        assert report["deterministic"] == (name == "deterministic"), (name, report)
    synth = _new_synth()
    _random_lfo(1)(synth.get_controls(), synth)
    report = randomness_report(synth.to_json())
    assert "random_1" not in [d["source"] for d in report["free_running"]]  # restarted at each note-on
    synth.get_controls()["random_1_sync_type"].set(1.0)  # not restarted at the notes
    report = randomness_report(synth.to_json())
    assert "random_1" in [d["source"] for d in report["free_running"]]


def test_random_sources_switch():
    # Diagnostic switch: without random sources, the seed no longer matters; deterministic patches don't change
    assert vita.get_random_sources_enabled()
    det_ref = _render(_new_synth(), _deterministic, seed=0)
    on = {name: _render(_new_synth(), p, seed=0) for name, p in _RANDOM_PATCHES.items()}
    vita.set_random_sources_enabled(False)
    try:
        for name, patch in _RANDOM_PATCHES.items():
            a, b = _render(_new_synth(), patch, seed=0), _render(_new_synth(), patch, seed=1)
            # The default sample is white noise generated with the synth's seed: content, not a random source
            assert np.array_equal(a, b) or name == "noise_sample", name
            assert not np.array_equal(a, on[name]), name
        assert np.array_equal(_render(_new_synth(), _deterministic, seed=3), det_ref)
    finally:
        vita.set_random_sources_enabled(True)
    assert np.array_equal(_render(_new_synth(), _RANDOM_PATCHES["note_random"], seed=0), on["note_random"])
