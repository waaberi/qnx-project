#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <screen/screen.h>
#include <vcapture/capture.h>

#define DEFAULT_WIDTH 640
#define DEFAULT_HEIGHT 480
#define DEFAULT_BUFFERS 4
#define SCREEN_BUFFERS 3
#define BYTES_PER_PIXEL 4

static volatile sig_atomic_t g_running = 1;

typedef struct {
    int width;
    int height;
    int device;
    int source;
    int buffers;
    int frames;
    int use_user_buffers;
    float lens_radius;
    float strength;
    const char *usb_path;
} options_t;

typedef struct {
    screen_context_t ctx;
    screen_window_t win;
    screen_event_t ev;
} screen_state_t;

typedef struct {
    capture_context_t ctx;
    void **buffers;
    uint32_t *frame_sizes;
    uint32_t *frame_flags;
    uint8_t *user_storage;
    size_t frame_bytes;
    int buffer_count;
    int user_allocated;
} capture_state_t;

static void on_signal(int signo)
{
    (void)signo;
    g_running = 0;
}

static void usage(const char *argv0)
{
    fprintf(stderr,
            "usage: %s [options]\n"
            "  -d, --device N       capture device index (default 0)\n"
            "  -s, --source N       capture source index (default 0)\n"
            "  -W, --width N        capture/output width (default 640)\n"
            "  -H, --height N       capture/output height (default 480)\n"
            "  -b, --buffers N      capture buffers, 2..16 (default 4)\n"
            "      --lens F         lens radius as image fraction, 0.05..1.0 (default 0.42)\n"
            "      --strength F     center magnification strength, 0.0..8.0 (default 2.2)\n"
            "      --frames N       stop after N frames (default: run until closed/Ctrl-C)\n"
            "      --usb PATH       set CAPTURE_PROPERTY_USB_DEVICE_PATH for UVC cameras\n"
            "      --user-buffers   allocate capture buffers in this process\n"
            "  -h, --help           show this help\n",
            argv0);
}

static int parse_int(const char *value, int min_value, int max_value, int *out)
{
    char *end = NULL;
    long parsed;

    errno = 0;
    parsed = strtol(value, &end, 10);
    if (errno != 0 || end == value || *end != '\0' || parsed < min_value || parsed > max_value) {
        return -1;
    }

    *out = (int)parsed;
    return 0;
}

static int parse_float(const char *value, float min_value, float max_value, float *out)
{
    char *end = NULL;
    float parsed;

    errno = 0;
    parsed = strtof(value, &end);
    if (errno != 0 || end == value || *end != '\0' || parsed < min_value || parsed > max_value) {
        return -1;
    }

    *out = parsed;
    return 0;
}

static int next_arg(int argc, char **argv, int *i, const char **value)
{
    if (*i + 1 >= argc) {
        fprintf(stderr, "missing value for %s\n", argv[*i]);
        return -1;
    }

    *i += 1;
    *value = argv[*i];
    return 0;
}

static int parse_options(int argc, char **argv, options_t *opt)
{
    *opt = (options_t){
        .width = DEFAULT_WIDTH,
        .height = DEFAULT_HEIGHT,
        .device = 0,
        .source = 0,
        .buffers = DEFAULT_BUFFERS,
        .frames = 0,
        .use_user_buffers = 0,
        .lens_radius = 0.42f,
        .strength = 2.2f,
        .usb_path = NULL,
    };

    for (int i = 1; i < argc; ++i) {
        const char *value = NULL;

        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            exit(EXIT_SUCCESS);
        } else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--device") == 0) {
            if (next_arg(argc, argv, &i, &value) != 0 || parse_int(value, 0, 255, &opt->device) != 0) {
                fprintf(stderr, "invalid device index\n");
                return -1;
            }
        } else if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--source") == 0) {
            if (next_arg(argc, argv, &i, &value) != 0 || parse_int(value, 0, 255, &opt->source) != 0) {
                fprintf(stderr, "invalid source index\n");
                return -1;
            }
        } else if (strcmp(argv[i], "-W") == 0 || strcmp(argv[i], "--width") == 0) {
            if (next_arg(argc, argv, &i, &value) != 0 || parse_int(value, 64, 4096, &opt->width) != 0) {
                fprintf(stderr, "invalid width\n");
                return -1;
            }
        } else if (strcmp(argv[i], "-H") == 0 || strcmp(argv[i], "--height") == 0) {
            if (next_arg(argc, argv, &i, &value) != 0 || parse_int(value, 64, 4096, &opt->height) != 0) {
                fprintf(stderr, "invalid height\n");
                return -1;
            }
        } else if (strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--buffers") == 0) {
            if (next_arg(argc, argv, &i, &value) != 0 || parse_int(value, 2, 16, &opt->buffers) != 0) {
                fprintf(stderr, "invalid buffer count\n");
                return -1;
            }
        } else if (strcmp(argv[i], "--lens") == 0) {
            if (next_arg(argc, argv, &i, &value) != 0 ||
                parse_float(value, 0.05f, 1.0f, &opt->lens_radius) != 0) {
                fprintf(stderr, "invalid lens radius\n");
                return -1;
            }
        } else if (strcmp(argv[i], "--strength") == 0) {
            if (next_arg(argc, argv, &i, &value) != 0 ||
                parse_float(value, 0.0f, 8.0f, &opt->strength) != 0) {
                fprintf(stderr, "invalid strength\n");
                return -1;
            }
        } else if (strcmp(argv[i], "--frames") == 0) {
            if (next_arg(argc, argv, &i, &value) != 0 || parse_int(value, 1, 100000000, &opt->frames) != 0) {
                fprintf(stderr, "invalid frame limit\n");
                return -1;
            }
        } else if (strcmp(argv[i], "--usb") == 0) {
            if (next_arg(argc, argv, &i, &opt->usb_path) != 0) {
                return -1;
            }
        } else if (strcmp(argv[i], "--user-buffers") == 0) {
            opt->use_user_buffers = 1;
        } else {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            return -1;
        }
    }

    return 0;
}

static int fail_errno(const char *what)
{
    fprintf(stderr, "%s: %s\n", what, strerror(errno));
    return -1;
}

static int set_capture_i(capture_context_t ctx, uint32_t prop, int32_t value, const char *name)
{
    if (capture_set_property_i(ctx, prop, value) != 0) {
        fprintf(stderr, "capture_set_property_i(%s=%d): %s\n", name, value, strerror(errno));
        return -1;
    }
    return 0;
}

static int set_screen_i(screen_window_t win, int prop, const int *value, const char *name)
{
    if (screen_set_window_property_iv(win, prop, value) != 0) {
        fprintf(stderr, "screen_set_window_property_iv(%s): %s\n", name, strerror(errno));
        return -1;
    }
    return 0;
}

static int init_screen(const options_t *opt, screen_state_t *screen)
{
    int format = SCREEN_FORMAT_RGBX8888;
    int usage = SCREEN_USAGE_WRITE;
    int size[2] = { opt->width, opt->height };
    int visible = 1;

    memset(screen, 0, sizeof(*screen));

    if (screen_create_context(&screen->ctx, SCREEN_APPLICATION_CONTEXT) != 0) {
        return fail_errno("screen_create_context");
    }
    if (screen_create_event(&screen->ev) != 0) {
        return fail_errno("screen_create_event");
    }
    if (screen_create_window(&screen->win, screen->ctx) != 0) {
        return fail_errno("screen_create_window");
    }
    if (set_screen_i(screen->win, SCREEN_PROPERTY_FORMAT, &format, "FORMAT") != 0 ||
        set_screen_i(screen->win, SCREEN_PROPERTY_USAGE, &usage, "USAGE") != 0 ||
        set_screen_i(screen->win, SCREEN_PROPERTY_SIZE, size, "SIZE") != 0 ||
        set_screen_i(screen->win, SCREEN_PROPERTY_BUFFER_SIZE, size, "BUFFER_SIZE") != 0) {
        return -1;
    }
    if (screen_create_window_buffers(screen->win, SCREEN_BUFFERS) != 0) {
        return fail_errno("screen_create_window_buffers");
    }
    if (set_screen_i(screen->win, SCREEN_PROPERTY_VISIBLE, &visible, "VISIBLE") != 0) {
        return -1;
    }
    if (screen_flush_context(screen->ctx, SCREEN_WAIT_IDLE) != 0) {
        return fail_errno("screen_flush_context");
    }

    return 0;
}

static int alloc_user_capture_buffers(capture_state_t *capture)
{
    capture->buffers = calloc((size_t)capture->buffer_count, sizeof(*capture->buffers));
    capture->user_storage = calloc((size_t)capture->buffer_count, capture->frame_bytes);
    if (capture->buffers == NULL || capture->user_storage == NULL) {
        return fail_errno("calloc capture buffers");
    }

    for (int i = 0; i < capture->buffer_count; ++i) {
        capture->buffers[i] = capture->user_storage + ((size_t)i * capture->frame_bytes);
    }

    if (capture_set_property_p(capture->ctx, CAPTURE_PROPERTY_FRAME_BUFFERS, capture->buffers) != 0) {
        return fail_errno("capture_set_property_p(FRAME_BUFFERS)");
    }

    capture->user_allocated = 1;
    return 0;
}

static int init_capture(const options_t *opt, capture_state_t *capture)
{
    int32_t ndevices = 0;
    int32_t nsources = 0;
    const char *device_info = NULL;
    int format = SCREEN_FORMAT_RGBX8888;
    int stride = opt->width * BYTES_PER_PIXEL;

    memset(capture, 0, sizeof(*capture));
    capture->buffer_count = opt->buffers;
    capture->frame_bytes = (size_t)stride * (size_t)opt->height;

    capture->ctx = capture_create_context(0);
    if (capture->ctx == NULL) {
        return fail_errno("capture_create_context");
    }

    if (capture_get_property_i(capture->ctx, CAPTURE_PROPERTY_NDEVICES, &ndevices) == 0) {
        fprintf(stderr, "capture devices reported: %d\n", ndevices);
    }

    if (set_capture_i(capture->ctx, CAPTURE_PROPERTY_DEVICE, opt->device, "DEVICE") != 0) {
        return -1;
    }
    if (capture_get_property_i(capture->ctx, CAPTURE_PROPERTY_NSOURCES, &nsources) == 0) {
        fprintf(stderr, "sources for device %d: %d\n", opt->device, nsources);
    }
    if (capture_get_property_p(capture->ctx, CAPTURE_PROPERTY_DEVICE_INFO, (void **)&device_info) == 0 && device_info != NULL) {
        fprintf(stderr, "capture device info: %s\n", device_info);
    }

    if (set_capture_i(capture->ctx, CAPTURE_PROPERTY_SRC_INDEX, opt->source, "SRC_INDEX") != 0 ||
        set_capture_i(capture->ctx, CAPTURE_PROPERTY_DST_FORMAT, format, "DST_FORMAT") != 0 ||
        set_capture_i(capture->ctx, CAPTURE_PROPERTY_DST_WIDTH, opt->width, "DST_WIDTH") != 0 ||
        set_capture_i(capture->ctx, CAPTURE_PROPERTY_DST_HEIGHT, opt->height, "DST_HEIGHT") != 0 ||
        set_capture_i(capture->ctx, CAPTURE_PROPERTY_DST_STRIDE, stride, "DST_STRIDE") != 0 ||
        set_capture_i(capture->ctx, CAPTURE_PROPERTY_DST_NBYTES, (int32_t)capture->frame_bytes, "DST_NBYTES") != 0 ||
        set_capture_i(capture->ctx, CAPTURE_PROPERTY_FRAME_NBUFFERS, opt->buffers, "FRAME_NBUFFERS") != 0) {
        return -1;
    }

    if (opt->usb_path != NULL) {
        if (capture_set_property_p(capture->ctx, CAPTURE_PROPERTY_USB_DEVICE_PATH, (void *)opt->usb_path) != 0) {
            return fail_errno("capture_set_property_p(USB_DEVICE_PATH)");
        }
    }

    capture->frame_sizes = calloc((size_t)capture->buffer_count, sizeof(*capture->frame_sizes));
    capture->frame_flags = calloc((size_t)capture->buffer_count, sizeof(*capture->frame_flags));
    if (capture->frame_sizes == NULL || capture->frame_flags == NULL) {
        return fail_errno("calloc capture metadata");
    }
    if (capture_set_property_p(capture->ctx, CAPTURE_PROPERTY_FRAME_NBYTES, capture->frame_sizes) != 0) {
        return fail_errno("capture_set_property_p(FRAME_NBYTES)");
    }
    if (capture_set_property_p(capture->ctx, CAPTURE_PROPERTY_FRAME_FLAGS, capture->frame_flags) != 0) {
        return fail_errno("capture_set_property_p(FRAME_FLAGS)");
    }

    if (opt->use_user_buffers) {
        if (alloc_user_capture_buffers(capture) != 0) {
            return -1;
        }
    } else if (capture_create_buffers(capture->ctx, CAPTURE_PROPERTY_FRAME_BUFFERS) != 0) {
        fprintf(stderr, "capture_create_buffers failed, trying user buffers: %s\n", strerror(errno));
        if (alloc_user_capture_buffers(capture) != 0) {
            return -1;
        }
    } else if (capture_get_property_p(capture->ctx, CAPTURE_PROPERTY_FRAME_BUFFERS, (void **)&capture->buffers) != 0 ||
               capture->buffers == NULL) {
        return fail_errno("capture_get_property_p(FRAME_BUFFERS)");
    }

    if (set_capture_i(capture->ctx, CAPTURE_ENABLE, 1, "CAPTURE_ENABLE") != 0) {
        return -1;
    }
    if (capture_update(capture->ctx, 0) != 0) {
        return fail_errno("capture_update(start)");
    }

    return 0;
}

static void poll_screen_events(screen_state_t *screen)
{
    while (screen_get_event(screen->ctx, screen->ev, 0) == 0) {
        int type = SCREEN_EVENT_NONE;

        if (screen_get_event_property_iv(screen->ev, SCREEN_PROPERTY_TYPE, &type) != 0) {
            break;
        }
        if (type == SCREEN_EVENT_NONE) {
            break;
        }
        if (type == SCREEN_EVENT_CLOSE || type == SCREEN_EVENT_KEYBOARD) {
            g_running = 0;
            break;
        }
    }
}

static uint8_t sample_green_rgbx(const uint8_t *src, int stride, int width, int height, float x, float y)
{
    int ix = (int)(x + 0.5f);
    int iy = (int)(y + 0.5f);
    const uint8_t *pixel;

    if (ix < 0) {
        ix = 0;
    } else if (ix >= width) {
        ix = width - 1;
    }
    if (iy < 0) {
        iy = 0;
    } else if (iy >= height) {
        iy = height - 1;
    }

    pixel = src + ((size_t)iy * (size_t)stride) + ((size_t)ix * BYTES_PER_PIXEL);
    return pixel[1];
}

static void render_green_lens(const uint8_t *src,
                              int src_stride,
                              uint8_t *dst,
                              int dst_stride,
                              const options_t *opt,
                              unsigned frame_no)
{
    const float cx = ((float)opt->width - 1.0f) * 0.5f;
    const float cy = ((float)opt->height - 1.0f) * 0.5f;
    const float base_radius = fminf((float)opt->width, (float)opt->height) * opt->lens_radius;
    const float safe_radius = fmaxf(base_radius, 1.0f);
    const float inv_radius = 1.0f / safe_radius;
    const float pulse = 0.08f * sinf((float)frame_no * 0.045f);

    for (int y = 0; y < opt->height; ++y) {
        uint8_t *out = dst + ((size_t)y * (size_t)dst_stride);

        for (int x = 0; x < opt->width; ++x) {
            const float dx = (float)x - cx;
            const float dy = (float)y - cy;
            const float dist = sqrtf((dx * dx) + (dy * dy));
            const float rn = dist * inv_radius;
            float sx = (float)x;
            float sy = (float)y;
            uint8_t green;
            float intensity = 0.62f;

            if (rn < 1.0f) {
                const float edge = 1.0f - rn;
                const float magnify = 1.0f + opt->strength * edge * edge;
                const float ripple = 1.0f + pulse * edge;

                sx = cx + (dx / magnify) * ripple;
                sy = cy + (dy / magnify) * ripple;
                intensity = 0.82f + 0.28f * edge;
            }

            green = sample_green_rgbx(src, src_stride, opt->width, opt->height, sx, sy);

            if (rn > 0.94f && rn < 1.04f) {
                const float ring = 1.0f - fabsf(rn - 0.99f) / 0.05f;
                const int boosted = (int)((float)green * intensity + 55.0f * fmaxf(ring, 0.0f));
                green = (uint8_t)(boosted > 255 ? 255 : boosted);
            } else {
                const int scaled = (int)((float)green * intensity);
                green = (uint8_t)(scaled > 255 ? 255 : scaled);
            }

            out[(size_t)x * BYTES_PER_PIXEL + 0] = 0;
            out[(size_t)x * BYTES_PER_PIXEL + 1] = green;
            out[(size_t)x * BYTES_PER_PIXEL + 2] = 0;
            out[(size_t)x * BYTES_PER_PIXEL + 3] = 0xff;
        }
    }
}

static int post_processed_frame(screen_state_t *screen,
                                const uint8_t *capture_pixels,
                                int capture_stride,
                                const options_t *opt,
                                unsigned frame_no)
{
    screen_buffer_t out_buf = NULL;
    uint8_t *out_pixels = NULL;
    int out_stride = 0;
    int dirty[4] = { 0, 0, opt->width, opt->height };

    if (screen_dequeue_window_render_buffer(&out_buf, screen->win, 0) != 0) {
        return fail_errno("screen_dequeue_window_render_buffer");
    }
    if (screen_get_buffer_property_pv(out_buf, SCREEN_PROPERTY_POINTER, (void **)&out_pixels) != 0 ||
        out_pixels == NULL) {
        return fail_errno("screen_get_buffer_property_pv(POINTER)");
    }
    if (screen_get_buffer_property_iv(out_buf, SCREEN_PROPERTY_STRIDE, &out_stride) != 0) {
        return fail_errno("screen_get_buffer_property_iv(STRIDE)");
    }

    render_green_lens(capture_pixels, capture_stride, out_pixels, out_stride, opt, frame_no);

    if (screen_post_window(screen->win, out_buf, 1, dirty, 0) != 0) {
        return fail_errno("screen_post_window");
    }

    return 0;
}

static void cleanup_capture(capture_state_t *capture)
{
    if (capture->ctx != NULL) {
        (void)capture_set_property_i(capture->ctx, CAPTURE_ENABLE, 0);
        (void)capture_update(capture->ctx, 0);
        capture_destroy_context(capture->ctx);
    }
    free(capture->frame_sizes);
    free(capture->frame_flags);
    if (capture->user_allocated) {
        free(capture->buffers);
        free(capture->user_storage);
    }
}

static void cleanup_screen(screen_state_t *screen)
{
    if (screen->win != NULL) {
        (void)screen_destroy_window(screen->win);
    }
    if (screen->ev != NULL) {
        (void)screen_destroy_event(screen->ev);
    }
    if (screen->ctx != NULL) {
        (void)screen_destroy_context(screen->ctx);
    }
}

int main(int argc, char **argv)
{
    options_t opt;
    screen_state_t screen;
    capture_state_t capture;
    int exit_code = EXIT_FAILURE;
    unsigned frame_no = 0;
    if (parse_options(argc, argv, &opt) != 0) {
        usage(argv[0]);
        return EXIT_FAILURE;
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    memset(&screen, 0, sizeof(screen));
    memset(&capture, 0, sizeof(capture));

    fprintf(stderr,
            "green_lens: %dx%d device=%d source=%d buffers=%d lens=%.2f strength=%.2f\n",
            opt.width, opt.height, opt.device, opt.source, opt.buffers, opt.lens_radius, opt.strength);

    if (init_screen(&opt, &screen) != 0) {
        goto done;
    }
    if (init_capture(&opt, &capture) != 0) {
        goto done;
    }

    while (g_running) {
        int idx;

        poll_screen_events(&screen);
        if (!g_running) {
            break;
        }

        idx = capture_get_frame(capture.ctx, CAPTURE_INTERVAL_FROM_MS(500), CAPTURE_FLAG_LATEST_FRAME);
        if (idx < 0) {
            if (errno == ETIMEDOUT || errno == EAGAIN || errno == EINTR) {
                continue;
            }
            fail_errno("capture_get_frame");
            goto done;
        }
        if (idx >= capture.buffer_count || capture.buffers[idx] == NULL) {
            fprintf(stderr, "capture_get_frame returned invalid buffer index %d\n", idx);
            goto done;
        }

        if ((capture.frame_flags[idx] & CAPTURE_FRAME_FLAG_ERROR) == 0) {
            const int stride = opt.width * BYTES_PER_PIXEL;

            if (post_processed_frame(&screen, (const uint8_t *)capture.buffers[idx], stride, &opt, frame_no) != 0) {
                (void)capture_release_frame(capture.ctx, (uint32_t)idx);
                goto done;
            }
            ++frame_no;
        }

        if (capture_release_frame(capture.ctx, (uint32_t)idx) != 0) {
            fail_errno("capture_release_frame");
            goto done;
        }
        if (opt.frames > 0 && frame_no >= (unsigned)opt.frames) {
            break;
        }
    }

    exit_code = EXIT_SUCCESS;

done:
    cleanup_capture(&capture);
    cleanup_screen(&screen);
    return exit_code;
}
