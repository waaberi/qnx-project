#include "quark/assistant/voice_capture.h"

#include <cassert>

int main() {
#if !defined(__QNXNTO__)
  quark::assistant::VoiceCapture capture;
  assert(!capture.start());
  assert(!capture.healthy());
  assert(capture.state() == quark::MicrophoneState::Unavailable);
#endif
  return 0;
}
