/* Copyright 2013-2019 Matt Tytel
 *
 * vital is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * vital is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with vital.  If not, see <http://www.gnu.org/licenses/>.
 */

#pragma once

#include "processor.h"
#include "utils.h"

namespace vital {

  class RandomLfo : public Processor {
    public:
      struct RandomState {
        RandomState() {
          offset = 0.0f;
          last_random_value = 0.0f;
          next_random_value = 0.0f;

          state1 = 0.1f;
          state2 = 0.0f;
          state3 = 0.0f;

          for (int i = 0; i < poly_float::kSize; ++i)
            cycle[i] = 0;
        }

        poly_float offset;
        poly_float last_random_value;
        poly_float next_random_value;

        poly_float state1, state2, state3;

        int cycle[poly_float::kSize]; // Fixed phase mode: cycles since the note-on
      };

      enum {
        kFrequency,
        kAmplitude,
        kReset,
        kSync,
        kStyle,
        kRandomType,
        kStereo,
        kNumInputs
      };

      enum RandomType {
        kPerlin,
        kSampleAndHold,
        kSinInterpolate,
        kLorenzAttractor,
        kNumStyles
      };

      RandomLfo();

      virtual Processor* clone() const override { return new RandomLfo(*this); }
      void process(int num_samples) override;
      void process(RandomState* state, int num_samples);
      void processSampleAndHold(RandomState* state, int num_samples);
      void processLorenzAttractor(RandomState* state, int num_samples);
      void correctToTime(double seconds);
      // 0 to 3: sequence of values in fixed phase mode
      void setFixedIndex(int index) { fixed_index_ = index; }

    protected:
      void doReset(RandomState* state, bool mono, poly_float frequency);
      poly_int updatePhase(RandomState* state, int num_samples);
      poly_float fixedValues(const int* cycles, bool mono) const;
      poly_float fixedSyncValue(double seconds, RandomType random_type);
      void processFixedSync(RandomType random_type, int num_samples);

      RandomState state_;
      std::shared_ptr<RandomState> shared_state_;

      utils::RandomGenerator random_generator_;
      int fixed_index_;
      poly_float last_value_;

      std::shared_ptr<double> sync_seconds_;
      std::shared_ptr<double> last_sync_;

      JUCE_LEAK_DETECTOR(RandomLfo)
  };
} // namespace vital

