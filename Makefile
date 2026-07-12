QNX_SDP ?= /var/home/waaberi/qnx800
TARGET ?= gcc_ntoaarch64le
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/green_lens
CAPTURE_BIN := $(BUILD_DIR)/green_lens_vcapture
SDL_BIN := $(BUILD_DIR)/green_lens_sdl

CC := $(QNX_SDP)/host/linux/x86_64/usr/bin/qcc
CFLAGS ?= -Wall -Wextra -Wpedantic -O2 -g
QNX_CFLAGS := -V$(TARGET) $(CFLAGS)
CAPTURE_LDLIBS := -lscreen -lcapture -lm
CAMAPI_SYSROOT ?= third_party/qnxpi
CAMAPI_LDLIBS := -L$(CAMAPI_SYSROOT)/usr/lib -Wl,-rpath-link,$(CAMAPI_SYSROOT)/usr/lib -lcamapi -lscreen -lm
SDL_SYSROOT ?= third_party/qnxpi
SDL_CFLAGS := -I$(SDL_SYSROOT)/usr/include
SDL_LDLIBS := -L$(SDL_SYSROOT)/usr/lib -Wl,-rpath-link,$(SDL_SYSROOT)/usr/lib -lSDL3 -liconv -lm

.PHONY: all clean deploy quark quark-test quark-models quark-warnings deploy-quark-core deploy-quark-audio

all: $(BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BIN): src/green_lens_camapi.c | $(BUILD_DIR)
	. "$(QNX_SDP)/qnxsdp-env.sh"; \
	$(CC) $(QNX_CFLAGS) -o $@ $< $(CAMAPI_LDLIBS)

$(CAPTURE_BIN): src/green_lens.c | $(BUILD_DIR)
	. "$(QNX_SDP)/qnxsdp-env.sh"; \
	$(CC) $(QNX_CFLAGS) -o $@ $< $(CAPTURE_LDLIBS)

$(SDL_BIN): src/green_lens_sdl.c | $(BUILD_DIR)
	. "$(QNX_SDP)/qnxsdp-env.sh"; \
	$(CC) $(QNX_CFLAGS) $(SDL_CFLAGS) -o $@ $< $(SDL_LDLIBS)

deploy: $(BIN)
	sshpass -p qnxuser scp -F none $(BIN) qnxuser@qnxpi.local:green_lens

quark:
	$(MAKE) -C cockpit-assistant all

quark-test:
	$(MAKE) -C cockpit-assistant host-test

quark-models:
	$(MAKE) -C cockpit-assistant models

quark-warnings:
	$(MAKE) -C cockpit-assistant warnings

deploy-quark-core:
	$(MAKE) -C cockpit-assistant deploy-core

deploy-quark-audio:
	$(MAKE) -C cockpit-assistant deploy-audio

clean:
	rm -rf $(BUILD_DIR)
