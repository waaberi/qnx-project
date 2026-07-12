QNX_SDP ?= /var/home/waaberi/qnx800
FLITE_ROOT ?= /var/home/waaberi/qnx_workspace/flite-2.2-qnx
TFLITE_SOURCE ?= /var/home/waaberi/qnx_workspace/tensorflow
TFLITE_BUILD ?= /var/home/waaberi/qnx_workspace/build-files/ports/tensorflow/nto-aarch64-le/build
WHISPER_ROOT ?= /var/home/waaberi/qnx_workspace/whisper-qnx/install-qnx
QNX_TARGET_VARIANT ?= gcc_ntoaarch64le
SDL_SYSROOT ?= ../third_party/qnxpi

HOST_CXX ?= g++
HOST_CXXFLAGS ?= -std=c++17 -Wall -Wextra -Wpedantic -Werror -O2 -g -pthread
QNX_CXX := $(QNX_SDP)/host/linux/x86_64/usr/bin/q++
QNX_CXXFLAGS ?= -V$(QNX_TARGET_VARIANT) -std=c++17 -D_QNX_SOURCE \
	-DIMGUI_DISABLE_DEFAULT_SHELL_FUNCTIONS -Wall -Wextra -Wpedantic -Werror -O2 -g

BUILD_DIR ?= build
HOST_TEST_DIR := $(BUILD_DIR)/host-tests
QNX_BUILD_DIR := $(BUILD_DIR)/qnx-aarch64
QNX_CORE := $(QNX_BUILD_DIR)/quark-core
QNX_AUDIO := $(QNX_BUILD_DIR)/quark-audio
QNX_AUDIOCTL := $(QNX_BUILD_DIR)/quark-audioctl
QNX_SUPERVISOR := $(QNX_BUILD_DIR)/quark-supervisor

ATTENTION_LOGIC_SOURCES := \
	src/attention/attention_evaluator.cpp \
	src/attention/calibration.cpp \
	src/attention/landmark_pipeline.cpp \
	src/attention/landmark_tensor_contract.cpp

CORE_SOURCES := \
	src/ipc/protocol.cpp \
	src/ipc/transport.cpp \
	src/audio/arbiter.cpp \
	src/audio/wav.cpp \
	src/supervisor/safety_authority.cpp \
	$(ATTENTION_LOGIC_SOURCES) \
	$(wildcard src/assistant/*.cpp)

IMGUI_SOURCES := \
	third_party/imgui/imgui.cpp \
	third_party/imgui/imgui_draw.cpp \
	third_party/imgui/imgui_tables.cpp \
	third_party/imgui/imgui_widgets.cpp \
	third_party/imgui/backends/imgui_impl_sdl3.cpp \
	third_party/imgui/backends/imgui_impl_sdlrenderer3.cpp

QNX_CORE_SOURCES := $(CORE_SOURCES) src/attention/attention_monitor.cpp \
	src/attention/tflite_attention_runtime.cpp src/camera/camera_capture.cpp \
	src/ui/quark_ui.cpp src/app/quark_core_main.cpp $(IMGUI_SOURCES)
QNX_AUDIO_SOURCES := src/ipc/protocol.cpp src/ipc/transport.cpp \
	src/audio/arbiter.cpp src/audio/wav.cpp src/audio/pcm_device.cpp \
	src/audio/flite_synthesizer.cpp \
	src/audio/quark_audio_main.cpp
QNX_AUDIOCTL_SOURCES := src/ipc/protocol.cpp src/ipc/transport.cpp \
	src/audio/quark_audioctl_main.cpp
QNX_SUPERVISOR_SOURCES := src/ipc/protocol.cpp src/ipc/transport.cpp \
	src/supervisor/safety_authority.cpp src/supervisor/process.cpp \
	src/supervisor/quark_supervisor_main.cpp
TEST_SOURCES := $(sort $(wildcard tests/*_test.cpp tests/*_tests.cpp))
TEST_BINS := $(patsubst tests/%.cpp,$(HOST_TEST_DIR)/%,$(TEST_SOURCES))

INCLUDES := -Iinclude -Iexternal
IMGUI_INCLUDES := -Ithird_party/imgui -Ithird_party/imgui/backends
SDL_INCLUDES := -I$(SDL_SYSROOT)/usr/include
SDL_LIBS := -L$(SDL_SYSROOT)/usr/lib -Wl,-rpath-link,$(SDL_SYSROOT)/usr/lib -lSDL3
CAMERA_LIBS := -lcamapi
TFLITE_INCLUDES := -isystem $(TFLITE_SOURCE) \
	-isystem $(TFLITE_BUILD)/flatbuffers/include
TFLITE_RPATH_LINK := $(shell find $(TFLITE_BUILD) -type f \
	\( -name '*.so' -o -name '*.so.*' \) \
	-printf '%h\n' 2>/dev/null | sort -u | paste -sd: -)
TFLITE_LIBS := -L$(TFLITE_BUILD) \
	-Wl,-rpath-link,$(TFLITE_RPATH_LINK) -ltensorflow-lite
WHISPER_INCLUDES := -isystem $(WHISPER_ROOT)/include
WHISPER_LIBS := -L$(WHISPER_ROOT)/lib -lwhisper -lggml -lggml-cpu \
	-lggml-base -lm

.PHONY: all host-test qnx-core qnx-audio qnx-supervisor models warnings deploy-core deploy-audio clean

all: host-test qnx-core qnx-audio qnx-supervisor

host-test: $(TEST_BINS)
	@set -e; for test in $(TEST_BINS); do printf 'RUN %s\n' "$$test"; "$$test"; done

$(HOST_TEST_DIR)/%: tests/%.cpp $(CORE_SOURCES) | $(HOST_TEST_DIR)
	$(HOST_CXX) $(HOST_CXXFLAGS) $(INCLUDES) $(CORE_SOURCES) $< -o $@

qnx-core: $(QNX_CORE)

qnx-audio: $(QNX_AUDIO) $(QNX_AUDIOCTL)

qnx-supervisor: $(QNX_SUPERVISOR)

$(QNX_CORE): $(QNX_CORE_SOURCES) | $(QNX_BUILD_DIR)
	. "$(QNX_SDP)/qnxsdp-env.sh"; \
	$(QNX_CXX) $(QNX_CXXFLAGS) $(INCLUDES) $(IMGUI_INCLUDES) $(SDL_INCLUDES) \
		$(TFLITE_INCLUDES) $(WHISPER_INCLUDES) $(QNX_CORE_SOURCES) -o $@ \
		$(SDL_LIBS) $(CAMERA_LIBS) $(TFLITE_LIBS) $(WHISPER_LIBS) \
		-lasound -lsocket

$(QNX_AUDIO): $(QNX_AUDIO_SOURCES) | $(QNX_BUILD_DIR)
	. "$(QNX_SDP)/qnxsdp-env.sh"; \
	$(QNX_CXX) $(QNX_CXXFLAGS) -DQUARK_HAVE_FLITE $(INCLUDES) \
		-I$(FLITE_ROOT)/include $(QNX_AUDIO_SOURCES) -o $@ -lasound \
		-L$(FLITE_ROOT)/lib -lflite_cmu_us_kal16 -lflite_usenglish \
		-lflite_cmulex -lflite -lm

$(QNX_AUDIOCTL): $(QNX_AUDIOCTL_SOURCES) | $(QNX_BUILD_DIR)
	. "$(QNX_SDP)/qnxsdp-env.sh"; \
	$(QNX_CXX) $(QNX_CXXFLAGS) $(INCLUDES) $(QNX_AUDIOCTL_SOURCES) -o $@

$(QNX_SUPERVISOR): $(QNX_SUPERVISOR_SOURCES) | $(QNX_BUILD_DIR)
	. "$(QNX_SDP)/qnxsdp-env.sh"; \
	$(QNX_CXX) $(QNX_CXXFLAGS) $(INCLUDES) $(QNX_SUPERVISOR_SOURCES) -o $@ \
		-lsocket

models:
	./tools/fetch_models.sh

warnings:
	./tools/generate_warnings.sh

deploy-core: $(QNX_CORE)
	sshpass -p qnxuser scp -F none \
		-o PubkeyAuthentication=no -o PreferredAuthentications=password \
		$(QNX_CORE) qnxuser@qnxpi:quark-core

deploy-audio: $(QNX_AUDIO)
	sshpass -p qnxuser scp -F none \
		-o PubkeyAuthentication=no -o PreferredAuthentications=password \
		$(QNX_AUDIO) $(QNX_AUDIOCTL) qnxuser@qnxpi:

$(HOST_TEST_DIR) $(QNX_BUILD_DIR):
	mkdir -p $@

clean:
	rm -rf $(BUILD_DIR)
