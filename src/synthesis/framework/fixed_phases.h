#pragma once

#include "common.h"

#include <cmath>
#include <cstdint>

// Constants of the opt-in fixed phase mode (HeadlessSynth(random_seed, fixed_phases = true)): the values used in place
// of the random draws. They only depend on the arguments, never on what was played before.
namespace vital {
  namespace fixed_phases {
    constexpr int kNumOscTables = 3;
    constexpr int kNumPairs = 8;

    // Start phase in cycles of each oscillator, unison pair and channel (L, R), scaled by the random phase parameter.
    // Searched offline: the level and the spectrum of the attack stay close to those of an average random draw for all
    // numbers of voices. Rows differ, so that equal oscillators don't start in phase.
    constexpr mono_float kOscPhases[kNumOscTables][kNumPairs][2] = {
      { { -0.447f, -0.333f }, { 0.283f, -0.413f }, { -0.305f, -0.177f }, { -0.411f, 0.127f },
        { 0.196f, -0.194f }, { 0.455f, 0.194f }, { 0.208f, -0.414f }, { 0.114f, -0.415f } },
      { { 0.220f, 0.455f }, { 0.096f, 0.160f }, { -0.431f, 0.445f }, { 0.359f, -0.266f },
        { 0.137f, -0.428f }, { 0.133f, -0.219f }, { -0.037f, 0.317f }, { -0.036f, 0.258f } },
      { { 0.353f, 0.450f }, { -0.339f, -0.170f }, { 0.292f, 0.314f }, { 0.075f, 0.478f },
        { -0.407f, -0.183f }, { 0.389f, -0.143f }, { 0.069f, 0.373f }, { 0.379f, 0.027f } }
    };

    constexpr double kGoldenRatio = 0.6180339887498949;

    inline uint32_t mix(uint32_t z) {
      z = (z ^ (z >> 16)) * 0x85ebca6bu;
      z = (z ^ (z >> 13)) * 0xc2b2ae35u;
      return z ^ (z >> 16);
    }

    // Value in [-1, 1) number k of a random LFO: 0 and 1 at the note-on, then one more at each cycle. The same sequence
    // for every note. In sync mode, k is the number of the cycle since time 0 (negative before).
    // The salt was chosen among 20000 for sequences without a long bias in their first cycles.
    inline mono_float randomLfoValue(int lfo_index, int channel, int k) {
      constexpr uint32_t kSalt = 8369u;
      uint32_t stream = 2 * lfo_index + channel + 1;
      uint32_t z = mix(kSalt + 0x9e3779b9u * (stream * 65536u + static_cast<uint32_t>(k)));
      return static_cast<mono_float>(z / 4294967296.0 * 2.0 - 1.0);
    }

    // "Random" modulator (one value in [0, 1) per note), note_index = 0 for the first note of the synth
    inline mono_float noteRandom(int note_index) {
      double value = 0.5 + kGoldenRatio * note_index;
      return static_cast<mono_float>(value - std::floor(value));
    }

    // Start position of the sample with random phase, as a fraction of its length. It depends on the pitch, so that the
    // notes of a chord don't add the same noise.
    inline mono_float sampleStart(mono_float midi_note) {
      double value = kGoldenRatio * std::floor(midi_note + 0.5);
      return static_cast<mono_float>(value - std::floor(value));
    }
  } // namespace fixed_phases
} // namespace vital
