#include "quark/audio/wav.h"

#include <cassert>
#include <string>

int main() {
  quark::audio::WavPcm16Mono wav;
  std::string error;
  assert(quark::audio::load_wav_pcm16_mono(
      "assets/warnings/not-focused.wav", wav, error));
  assert(wav.sample_rate == 16000);
  assert(!wav.samples.empty());
  assert(quark::audio::load_wav_pcm16_mono(
      "assets/warnings/monitor-unavailable.wav", wav, error));
  assert(!quark::audio::load_wav_pcm16_mono("PLAN.md", wav, error));
  return 0;
}
