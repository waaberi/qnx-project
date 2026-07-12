#include "quark/audio/flite_synthesizer.h"

#ifdef QUARK_HAVE_FLITE
#include <flite/flite.h>
extern "C" cst_voice* register_cmu_us_kal16(const char* voice_path);
extern "C" void unregister_cmu_us_kal16(cst_voice* voice);
#endif

namespace quark {
namespace audio {

struct FliteSynthesizer::Impl {
#ifdef QUARK_HAVE_FLITE
  cst_voice* voice{nullptr};
#endif
  std::string error;
};

FliteSynthesizer::FliteSynthesizer() : impl_(new Impl) {}
FliteSynthesizer::~FliteSynthesizer() {
#ifdef QUARK_HAVE_FLITE
  if (impl_->voice != nullptr) unregister_cmu_us_kal16(impl_->voice);
#endif
}

bool FliteSynthesizer::initialize() {
#ifdef QUARK_HAVE_FLITE
  flite_init();
  impl_->voice = register_cmu_us_kal16(nullptr);
  if (impl_->voice == nullptr) {
    impl_->error = "cannot register cmu_us_kal16 voice";
    return false;
  }
  impl_->error.clear();
  return true;
#else
  impl_->error = "Flite support was not linked";
  return false;
#endif
}

bool FliteSynthesizer::synthesize(const std::string& text,
                                  std::vector<std::int16_t>& samples) {
#ifdef QUARK_HAVE_FLITE
  if (impl_->voice == nullptr || text.empty()) {
    impl_->error = "Flite is not initialized or text is empty";
    return false;
  }
  cst_wave* wave = flite_text_to_wave(text.c_str(), impl_->voice);
  if (wave == nullptr || wave->sample_rate != 16000 ||
      wave->num_channels != 1 || wave->num_samples <= 0) {
    if (wave != nullptr) delete_wave(wave);
    impl_->error = "Flite returned an invalid 16 kHz mono waveform";
    return false;
  }
  samples.assign(wave->samples, wave->samples + wave->num_samples);
  delete_wave(wave);
  impl_->error.clear();
  return true;
#else
  (void)text;
  (void)samples;
  impl_->error = "Flite support was not linked";
  return false;
#endif
}

std::string FliteSynthesizer::error() const { return impl_->error; }

}  // namespace audio
}  // namespace quark
