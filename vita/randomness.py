"""
Which parts of a Vital preset draw random values or run freely (not restarted at each note), read from the
preset's JSON. Used to know which presets cannot be predicted from the MIDI notes alone.

Random sources draw new values at each note or continuously (they change with Synth(random_seed=...) /
Synth.reset(seed)); free-running sources have a phase that depends on the time since the start of the render,
not on the note-on time (deterministic for a fixed render timing, but not locked to the notes).

    python -m vita.randomness preset.vital [...]     # prints one JSON report per preset
"""
import json
import sys
from pathlib import Path

LFO_SYNC_TYPES = ('trigger', 'sync', 'envelope', 'sustain_envelope', 'loop_point', 'loop_hold')
LFO_FREQUENCY_MODES = ('seconds', 'tempo', 'tempo_dotted', 'tempo_triplets', 'keytrack')
RANDOM_LFO_STYLES = ('perlin', 'sample_and_hold', 'sin_interpolate', 'lorenz_attractor')


def _name(names, value):
    i = int(value)
    return names[i] if 0 <= i < len(names) else f'unknown ({i})'


def _load_settings(preset):
    if isinstance(preset, dict):
        data = preset
    elif isinstance(preset, Path) or (isinstance(preset, str) and not preset.lstrip().startswith('{')):
        data = json.loads(Path(preset).read_text())
    else:
        data = json.loads(preset)
    return data.get('settings', data)


def used_modulation_sources(settings):
    """ Sources of the modulation slots with a destination, a non-zero amount and not bypassed. """
    used = {}
    for i, mod in enumerate(settings.get('modulations', [])):
        source, destination = mod.get('source', ''), mod.get('destination', '')
        amount = settings.get(f'modulation_{i + 1}_amount', 0.0)
        if source and destination and amount != 0.0 and not settings.get(f'modulation_{i + 1}_bypass', 0.0):
            used.setdefault(source, []).append(destination)
    return used


def randomness_report(preset):
    """
    Args:
        preset: path of a .vital file, its JSON text, or the parsed JSON (dict).
    Returns:
        dict with 'random' (sources that draw random values), 'free_running' (phase from the render time, not
        from the note-on) and 'note_locked' (modulators restarted at each note), each a list of
        {'source', 'detail'}; and 'deterministic' (True if no random source is used).
    """
    st = _load_settings(preset)
    used = used_modulation_sources(st)
    report = {'random': [], 'free_running': [], 'note_locked': []}

    def add(kind, source, detail):
        report[kind].append({'source': source, 'detail': detail})

    # Oscillators and sampler: random start phases drawn at each note-on
    for k in (1, 2, 3):
        if st.get(f'osc_{k}_on', 0.0) and st.get(f'osc_{k}_level', 1.0) > 0.0:
            amount = st.get(f'osc_{k}_random_phase', 0.0)
            if amount > 0.0:
                add('random', f'osc_{k}', f'random phase {amount:g} at each note-on, '
                                         f'{int(st.get(f"osc_{k}_unison_voices", 1))} unison voice(s)')
    if st.get('sample_on', 0.0) and st.get('sample_random_phase', 0.0):
        add('random', 'sample', 'random start position at each note-on')
    # Note-triggered random value
    if 'random' in used:
        add('random', 'random', f'new random value at each note-on -> {", ".join(used["random"])}')
    # Random LFOs
    for k in (1, 2, 3, 4):
        name = f'random_{k}'
        if name not in used:
            continue
        style = _name(RANDOM_LFO_STYLES, st.get(f'{name}_style', 0))
        free = int(st.get(f'{name}_sync_type', 0)) != 0
        freq = _name(LFO_FREQUENCY_MODES, st.get(f'{name}_sync', 1))
        detail = (f'{style}, {"free running (not restarted at notes)" if free else "restarted at each note-on"}, '
                  f'frequency mode {freq} -> {", ".join(used[name])}')
        add('random', name, detail)
        if free:
            add('free_running', name, detail)
    # LFOs
    for k in range(1, 9):
        name = f'lfo_{k}'
        if name not in used:
            continue
        sync_type = _name(LFO_SYNC_TYPES, st.get(f'{name}_sync_type', 0))
        freq = _name(LFO_FREQUENCY_MODES, st.get(f'{name}_sync', 1))
        detail = f'{sync_type}, frequency mode {freq} -> {", ".join(used[name])}'
        # 'sync': phase from the render time. An unknown type (seen in some presets, kept as is by Vital) matches
        # no branch of SynthLfo: the LFO is never restarted at a note-on either.
        note_locked = sync_type in LFO_SYNC_TYPES and sync_type != 'sync'
        add('note_locked' if note_locked else 'free_running', name, detail)
    # Effects with an internal modulation that runs from the start of the render
    for fx in ('chorus', 'flanger', 'phaser'):
        if st.get(f'{fx}_on', 0.0):
            add('free_running', fx, 'internal LFO, phase from the render time')
    if st.get('reverb_on', 0.0):
        add('free_running', 'reverb', 'internal chorus modulation, phase from the synth construction')
    report['deterministic'] = len(report['random']) == 0
    return report


def main(argv=None):
    for path in (argv if argv is not None else sys.argv[1:]):
        print(json.dumps({'preset': str(path), **randomness_report(path)}, indent=1))


if __name__ == '__main__':
    main()
