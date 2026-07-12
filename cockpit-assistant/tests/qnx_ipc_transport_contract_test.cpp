#include "quark/ipc/transport.h"

#include <cassert>
#include <cerrno>
#include <thread>
#include <type_traits>

int main() {
  using namespace quark::ipc;

  static_assert(kSendTimeoutNs == 50000000ULL,
                "Quark sends must use the required 50 ms timeout");
  static_assert(ReceiveBuffer::kSize >= sizeof(AudioControlMessage),
                "audio messages must fit the receive buffer");
  static_assert(ReceiveBuffer::kSize >= sizeof(SupervisorMessage),
                "supervisor messages must fit the receive buffer");
  static_assert(!std::is_copy_constructible<NamedServer>::value,
                "server attachment ownership must be unique");
  static_assert(std::is_nothrow_move_constructible<NamedServer>::value,
                "server attachment must be safely movable");
  static_assert(!std::is_copy_constructible<NamedClient>::value,
                "client connection ownership must be unique");
  static_assert(std::is_nothrow_move_constructible<NamedClient>::value,
                "client connection must be safely movable");

  ReceiveBuffer receive_buffer;
  receive_buffer.as<AudioControlMessage>()->command = AudioCommand::Ping;
  assert(receive_buffer.as<AudioControlMessage>()->command ==
         AudioCommand::Ping);

#if !defined(__QNXNTO__)
  NamedServer server(kAudioEndpoint);
  assert(!server.attached());
  assert(server.last_error() == ENOTSUP);

  NamedClient client(kAudioEndpoint);
  assert(!client.connect());
  assert(client.last_error() == ENOTSUP);

  AudioControlMessage request;
  AudioReply reply;
  const SendResult result =
      client.send(request, reply, RetryPolicy::ReconnectOnce);
  assert(!result.sent);
  assert(result.error_number == ENOTSUP);
  assert(result.attempts == 0);
#else
  constexpr const char* kTestEndpoint = "quark/ipc-transport-contract-test";
  NamedServer server(kTestEndpoint);
  assert(server.attached());

  std::thread server_thread([&server]() {
    ReceiveBuffer incoming;
    const ReceiveResult received = server.receive(incoming);
    assert(received.kind == ReceiveKind::Message);
    const AudioControlMessage* request = incoming.as<AudioControlMessage>();
    assert(request->command == AudioCommand::Ping);

    AudioReply reply;
    reply.generation_id = 77;
    assert(server.reply(received.receive_id, reply));
  });

  NamedClient client(kTestEndpoint);
  AudioControlMessage request;
  request.command = AudioCommand::Ping;
  AudioReply reply;
  const SendResult result = client.send(request, reply);
  assert(result.sent);
  assert(result.reply_status == 0);
  assert(result.attempts == 1);
  assert(reply.generation_id == 77);
  server_thread.join();
#endif

  return 0;
}
