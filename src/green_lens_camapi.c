#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <screen/screen.h>

#define DEFAULT_WIDTH 640
#define DEFAULT_HEIGHT 480
#define SCREEN_BUFFERS 3
#define BYTES_PER_PIXEL 4

#define CAMERA_ACCESS_READWRITE_CALLBACK 7

#define CAMERA_IMGPROP_FORMAT 0
#define CAMERA_IMGPROP_WIDTH 1
#define CAMERA_IMGPROP_HEIGHT 2
#define CAMERA_IMGPROP_CREATEWINDOW 9

#define CAMERA_FRAMETYPE_GRAY8 1
#define CAMERA_FRAMETYPE_32BIT_A 2
#define CAMERA_FRAMETYPE_RGB565 8
#define CAMERA_FRAMETYPE_YUV422 14
#define CAMERA_FRAMETYPE_32BIT_B 31

#define CAMBUF_FRAMETYPE_OFFSET 0u
#define CAMBUF_FRAMEBUF_OFFSET 16u
#define CAMBUF_RGB_DESC_OFFSET 72u
#define CAMBUF_RGB565_DESC_OFFSET 80u

typedef int32_t camera_error_t;
typedef int32_t camera_handle_t;
typedef int32_t camera_unit_t;
typedef int32_t camera_devstatus_t;
typedef int32_t camera_frametype_t;

typedef struct camera_buffer camera_buffer_t;

typedef void (*camera_viewfinder_callback_t)(camera_handle_t, camera_buffer_t *, void *);
typedef void (*camera_status_callback_t)(camera_handle_t, camera_devstatus_t, uint16_t, void *);

extern camera_error_t camera_get_supported_cameras(int max_cameras, int *num_cameras, camera_unit_t *cameras);
extern camera_error_t camera_open(camera_unit_t unit, uint32_t flags, camera_handle_t *handle);
extern camera_error_t camera_close(camera_handle_t handle);
extern camera_error_t camera_start_viewfinder(camera_handle_t handle,
                                             camera_viewfinder_callback_t viewfinder_callback,
                                             camera_status_callback_t status_callback,
                                             void *arg);
extern camera_error_t camera_stop_viewfinder(camera_handle_t handle);
extern camera_error_t camera_get_supported_vf_frame_types(camera_handle_t handle,
                                                         int max_types,
                                                         int *num_types,
                                                         camera_frametype_t *types);
extern camera_error_t camera_private_get_vf_property(camera_handle_t handle, int property, void *value, int index);
extern camera_error_t camera_private_set_vf_property(camera_handle_t handle, int property, int value, int index);

static volatile sig_atomic_t g_running = 1;

typedef struct {
    int width;
    int height;
    int frames;
    int list_only;
    int unit_set;
    camera_unit_t unit;
    float lens_radius;
    float strength;
} options_t;

typedef struct {
    screen_context_t ctx;
    screen_window_t win;
    screen_event_t ev;
    pthread_mutex_t lock;
    int initialized;
} screen_state_t;

typedef struct {
    options_t opt;
    screen_state_t screen;
    unsigned rendered;
    unsigned dropped;
} app_state_t;

typedef struct {
    const uint8_t *pixels;
    int width;
    int height;
    int stride;
    camera_frametype_t type;
} frame_view_t;

static void on_signal(int signo)
{
    (void)signo;
    g_running = 0;
}

static void usage(const char *argv0)
{
    fprintf(stderr,
            "usage: %s [options]\n"
            "  -u, --unit N         camera unit from sensor config (default: first supported)\n"
            "  -W, --width N        output/requested width (default 640)\n"
            "  -H, --height N       output/requested height (default 480)\n"
            "      --lens F         lens radius as image fraction, 0.05..1.0 (default 0.42)\n"
            "      --strength F     center magnification strength, 0.0..8.0 (default 2.2)\n"
            "      --frames N       stop after N rendered frames\n"
            "      --list           list supported camera units and exit\n"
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
        .frames = 0,
        .list_only = 0,
        .unit_set = 0,
        .unit = 0,
        .lens_radius = 0.42f,
        .strength = 2.2f,
    };

    for (int i = 1; i < argc; ++i) {
        const char *value = NULL;
        int parsed = 0;

        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            exit(EXIT_SUCCESS);
        } else if (strcmp(argv[i], "-u") == 0 || strcmp(argv[i], "--unit") == 0) {
            if (next_arg(argc, argv, &i, &value) != 0 || parse_int(value, 0, 63, &parsed) != 0) {
                fprintf(stderr, "invalid camera unit\n");
                return -1;
            }
            opt->unit = (camera_unit_t)parsed;
            opt->unit_set = 1;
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
        } else if (strcmp(argv[i], "--list") == 0) {
            opt->list_only = 1;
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

static int fail_camera(const char *what, camera_error_t err)
{
    fprintf(stderr, "%s: camera error %d\n", what, err);
    return -1;
}

static uint32_t read_u32_at(const void *base, size_t offset)
{
    uint32_t value = 0;

    memcpy(&value, (const uint8_t *)base + offset, sizeof(value));
    return value;
}

static const uint8_t *read_ptr_at(const void *base, size_t offset)
{
    const uint8_t *value = NULL;

    memcpy(&value, (const uint8_t *)base + offset, sizeof(value));
    return value;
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

    if (pthread_mutex_init(&screen->lock, NULL) != 0) {
        return fail_errno("pthread_mutex_init");
    }
    screen->initialized = 1;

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
    if (screen->initialized) {
        (void)pthread_mutex_destroy(&screen->lock);
    }
}

static void poll_screen_events(screen_state_t *screen)
{
    if (pthread_mutex_lock(&screen->lock) != 0) {
        return;
    }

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

    (void)pthread_mutex_unlock(&screen->lock);
}

static int get_supported_cameras(camera_unit_t **out_units, int *out_count)
{
    camera_unit_t *units = NULL;
    int count = 0;
    camera_error_t err;

    *out_units = NULL;
    *out_count = 0;

    err = camera_get_supported_cameras(0, &count, NULL);
    if (err != 0) {
        return fail_camera("camera_get_supported_cameras(count)", err);
    }
    if (count <= 0) {
        fprintf(stderr, "No cameras reported by Sensor service\n");
        return -1;
    }

    units = calloc((size_t)count, sizeof(*units));
    if (units == NULL) {
        return fail_errno("calloc cameras");
    }

    err = camera_get_supported_cameras(count, &count, units);
    if (err != 0) {
        free(units);
        return fail_camera("camera_get_supported_cameras(list)", err);
    }

    *out_units = units;
    *out_count = count;
    return 0;
}

static int pick_camera_unit(const options_t *opt, camera_unit_t *unit)
{
    camera_unit_t *units = NULL;
    int count = 0;
    int rc = -1;

    if (get_supported_cameras(&units, &count) != 0) {
        return -1;
    }

    fprintf(stderr, "camera units:");
    for (int i = 0; i < count; ++i) {
        fprintf(stderr, " %d", units[i]);
    }
    fputc('\n', stderr);

    if (opt->list_only) {
        rc = 1;
        goto done;
    }

    if (opt->unit_set) {
        for (int i = 0; i < count; ++i) {
            if (units[i] == opt->unit) {
                *unit = opt->unit;
                rc = 0;
                goto done;
            }
        }
        fprintf(stderr, "camera unit %d is not in the supported list\n", opt->unit);
        goto done;
    }

    *unit = units[0];
    rc = 0;

done:
    free(units);
    return rc;
}

static int choose_frame_type(camera_handle_t handle)
{
    static const camera_frametype_t preferred[] = {
        CAMERA_FRAMETYPE_32BIT_B,
        CAMERA_FRAMETYPE_32BIT_A,
        CAMERA_FRAMETYPE_RGB565,
        CAMERA_FRAMETYPE_YUV422,
        CAMERA_FRAMETYPE_GRAY8,
    };
    camera_frametype_t *types = NULL;
    int count = 0;
    int selected = CAMERA_FRAMETYPE_32BIT_B;
    camera_error_t err;

    err = camera_get_supported_vf_frame_types(handle, 0, &count, NULL);
    if (err != 0 || count <= 0) {
        fprintf(stderr, "camera_get_supported_vf_frame_types unavailable, trying frame type %d\n", selected);
        return selected;
    }

    types = calloc((size_t)count, sizeof(*types));
    if (types == NULL) {
        return selected;
    }

    err = camera_get_supported_vf_frame_types(handle, count, &count, types);
    if (err != 0) {
        fprintf(stderr, "camera_get_supported_vf_frame_types(list): camera error %d\n", err);
        free(types);
        return selected;
    }

    fprintf(stderr, "viewfinder frame types:");
    for (int i = 0; i < count; ++i) {
        fprintf(stderr, " %d", types[i]);
    }
    fputc('\n', stderr);

    for (size_t pref = 0; pref < sizeof(preferred) / sizeof(preferred[0]); ++pref) {
        for (int i = 0; i < count; ++i) {
            if (types[i] == preferred[pref]) {
                selected = preferred[pref];
                free(types);
                return selected;
            }
        }
    }

    if (count > 0) {
        selected = types[0];
    }
    free(types);
    return selected;
}

static void warn_camera_property(camera_handle_t handle, int property, int value, const char *name)
{
    camera_error_t err = camera_private_set_vf_property(handle, property, value, -1);

    if (err != 0) {
        fprintf(stderr, "camera_private_set_vf_property(%s=%d): camera error %d\n", name, value, err);
    }
}

static int configure_camera(camera_handle_t handle, const options_t *opt)
{
    int actual_format = -1;
    int selected_format = choose_frame_type(handle);

    warn_camera_property(handle, CAMERA_IMGPROP_CREATEWINDOW, 0, "CREATEWINDOW");
    warn_camera_property(handle, CAMERA_IMGPROP_FORMAT, selected_format, "FORMAT");
    warn_camera_property(handle, CAMERA_IMGPROP_WIDTH, opt->width, "WIDTH");
    warn_camera_property(handle, CAMERA_IMGPROP_HEIGHT, opt->height, "HEIGHT");

    if (camera_private_get_vf_property(handle, CAMERA_IMGPROP_FORMAT, &actual_format, -1) == 0) {
        fprintf(stderr, "selected viewfinder frame type: %d\n", actual_format);
    } else {
        fprintf(stderr, "selected viewfinder frame type: requested %d\n", selected_format);
    }

    return 0;
}

static int describe_frame(camera_buffer_t *buffer, frame_view_t *view)
{
    size_t desc_offset;

    memset(view, 0, sizeof(*view));
    view->type = (camera_frametype_t)read_u32_at(buffer, CAMBUF_FRAMETYPE_OFFSET);
    view->pixels = read_ptr_at(buffer, CAMBUF_FRAMEBUF_OFFSET);

    if (view->pixels == NULL) {
        return -1;
    }

    if (view->type == CAMERA_FRAMETYPE_RGB565) {
        desc_offset = CAMBUF_RGB565_DESC_OFFSET;
    } else {
        desc_offset = CAMBUF_RGB_DESC_OFFSET;
    }

    view->height = (int)read_u32_at(buffer, desc_offset);
    view->width = (int)read_u32_at(buffer, desc_offset + sizeof(uint32_t));
    view->stride = (int)read_u32_at(buffer, desc_offset + (2u * sizeof(uint32_t)));

    if (view->width <= 0 || view->height <= 0 || view->stride <= 0) {
        return -1;
    }

    return 0;
}

static uint8_t sample_green_32bit(const uint8_t *src, int stride, int width, int height, float x, float y)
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

    pixel = src + ((size_t)iy * (size_t)stride) + ((size_t)ix * 4u);
    return pixel[1];
}

static uint8_t sample_green_rgb565(const uint8_t *src, int stride, int width, int height, float x, float y)
{
    int ix = (int)(x + 0.5f);
    int iy = (int)(y + 0.5f);
    const uint8_t *pixel;
    uint16_t packed;
    uint8_t green6;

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

    pixel = src + ((size_t)iy * (size_t)stride) + ((size_t)ix * 2u);
    packed = (uint16_t)pixel[0] | ((uint16_t)pixel[1] << 8);
    green6 = (uint8_t)((packed >> 5) & 0x3fu);
    return (uint8_t)((green6 * 255u) / 63u);
}

static uint8_t sample_green_yuv422(const uint8_t *src, int stride, int width, int height, float x, float y)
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

    pixel = src + ((size_t)iy * (size_t)stride) + ((size_t)(ix & ~1) * 2u);
    return (ix & 1) ? pixel[2] : pixel[0];
}

static uint8_t sample_green_gray8(const uint8_t *src, int stride, int width, int height, float x, float y)
{
    int ix = (int)(x + 0.5f);
    int iy = (int)(y + 0.5f);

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

    return src[((size_t)iy * (size_t)stride) + (size_t)ix];
}

static uint8_t sample_green(const frame_view_t *frame, float x, float y)
{
    if (frame->type == CAMERA_FRAMETYPE_GRAY8) {
        return sample_green_gray8(frame->pixels, frame->stride, frame->width, frame->height, x, y);
    }
    if (frame->type == CAMERA_FRAMETYPE_RGB565) {
        return sample_green_rgb565(frame->pixels, frame->stride, frame->width, frame->height, x, y);
    }
    if (frame->type == CAMERA_FRAMETYPE_YUV422) {
        return sample_green_yuv422(frame->pixels, frame->stride, frame->width, frame->height, x, y);
    }
    return sample_green_32bit(frame->pixels, frame->stride, frame->width, frame->height, x, y);
}

static void render_green_lens(const frame_view_t *src,
                              uint8_t *dst,
                              int dst_stride,
                              const options_t *opt,
                              unsigned frame_no)
{
    const int out_width = opt->width;
    const int out_height = opt->height;
    const float cx = ((float)out_width - 1.0f) * 0.5f;
    const float cy = ((float)out_height - 1.0f) * 0.5f;
    const float base_radius = fminf((float)out_width, (float)out_height) * opt->lens_radius;
    const float radius = fmaxf(base_radius, 1.0f);
    const float inv_radius = 1.0f / radius;
    const float scale_x = (src->width > 1 && out_width > 1) ?
        ((float)src->width - 1.0f) / ((float)out_width - 1.0f) : 1.0f;
    const float scale_y = (src->height > 1 && out_height > 1) ?
        ((float)src->height - 1.0f) / ((float)out_height - 1.0f) : 1.0f;
    const float pulse = 0.08f * sinf((float)frame_no * 0.045f);

    for (int y = 0; y < out_height; ++y) {
        uint8_t *out = dst + ((size_t)y * (size_t)dst_stride);

        for (int x = 0; x < out_width; ++x) {
            const float dx = (float)x - cx;
            const float dy = (float)y - cy;
            const float dist = sqrtf((dx * dx) + (dy * dy));
            const float rn = dist * inv_radius;
            float sx = (float)x;
            float sy = (float)y;
            float intensity = 0.62f;
            uint8_t green;

            if (rn < 1.0f) {
                const float edge = 1.0f - rn;
                const float magnify = 1.0f + opt->strength * edge * edge;
                const float ripple = 1.0f + pulse * edge;

                sx = cx + (dx / magnify) * ripple;
                sy = cy + (dy / magnify) * ripple;
                intensity = 0.82f + 0.28f * edge;
            }

            green = sample_green(src, sx * scale_x, sy * scale_y);

            if (rn > 0.94f && rn < 1.04f) {
                const float ring = 1.0f - fabsf(rn - 0.99f) / 0.05f;
                const int boosted = (int)((float)green * intensity + 55.0f * fmaxf(ring, 0.0f));
                green = (uint8_t)(boosted > 255 ? 255 : boosted);
            } else {
                const int scaled = (int)((float)green * intensity);
                green = (uint8_t)(scaled > 255 ? 255 : scaled);
            }

            out[(size_t)x * BYTES_PER_PIXEL + 0u] = 0;
            out[(size_t)x * BYTES_PER_PIXEL + 1u] = green;
            out[(size_t)x * BYTES_PER_PIXEL + 2u] = 0;
            out[(size_t)x * BYTES_PER_PIXEL + 3u] = 0xff;
        }
    }
}

static int post_processed_frame(app_state_t *app, const frame_view_t *frame)
{
    screen_buffer_t out_buf = NULL;
    uint8_t *out_pixels = NULL;
    int out_stride = 0;
    int dirty[4] = { 0, 0, app->opt.width, app->opt.height };
    int rc = -1;

    if (pthread_mutex_lock(&app->screen.lock) != 0) {
        return -1;
    }

    if (screen_dequeue_window_render_buffer(&out_buf, app->screen.win, 0) != 0) {
        fail_errno("screen_dequeue_window_render_buffer");
        goto done;
    }
    if (screen_get_buffer_property_pv(out_buf, SCREEN_PROPERTY_POINTER, (void **)&out_pixels) != 0 ||
        out_pixels == NULL) {
        fail_errno("screen_get_buffer_property_pv(POINTER)");
        goto done;
    }
    if (screen_get_buffer_property_iv(out_buf, SCREEN_PROPERTY_STRIDE, &out_stride) != 0) {
        fail_errno("screen_get_buffer_property_iv(STRIDE)");
        goto done;
    }

    render_green_lens(frame, out_pixels, out_stride, &app->opt, app->rendered);

    if (screen_post_window(app->screen.win, out_buf, 1, dirty, 0) != 0) {
        fail_errno("screen_post_window");
        goto done;
    }

    ++app->rendered;
    if (app->opt.frames > 0 && app->rendered >= (unsigned)app->opt.frames) {
        g_running = 0;
    }

    rc = 0;

done:
    (void)pthread_mutex_unlock(&app->screen.lock);
    return rc;
}

static void viewfinder_callback(camera_handle_t handle, camera_buffer_t *buffer, void *arg)
{
    app_state_t *app = arg;
    frame_view_t frame;

    (void)handle;

    if (!g_running || app == NULL || buffer == NULL) {
        return;
    }

    if (describe_frame(buffer, &frame) != 0) {
        ++app->dropped;
        if ((app->dropped % 30u) == 1u) {
            fprintf(stderr, "dropped camera frame with unreadable buffer metadata\n");
        }
        return;
    }

    if (frame.type != CAMERA_FRAMETYPE_32BIT_A &&
        frame.type != CAMERA_FRAMETYPE_32BIT_B &&
        frame.type != CAMERA_FRAMETYPE_GRAY8 &&
        frame.type != CAMERA_FRAMETYPE_RGB565 &&
        frame.type != CAMERA_FRAMETYPE_YUV422) {
        ++app->dropped;
        if ((app->dropped % 30u) == 1u) {
            fprintf(stderr, "dropped unsupported frame type %d (%dx%d stride %d)\n",
                    frame.type, frame.width, frame.height, frame.stride);
        }
        return;
    }

    if (post_processed_frame(app, &frame) != 0) {
        g_running = 0;
    }
}

int main(int argc, char **argv)
{
    app_state_t app;
    camera_handle_t camera = -1;
    camera_unit_t unit = 0;
    camera_error_t err;
    int exit_code = EXIT_FAILURE;
    struct timespec delay = { .tv_sec = 0, .tv_nsec = 25000000L };

    memset(&app, 0, sizeof(app));

    if (parse_options(argc, argv, &app.opt) != 0) {
        usage(argv[0]);
        return EXIT_FAILURE;
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    {
        int picked = pick_camera_unit(&app.opt, &unit);
        if (picked > 0) {
            return EXIT_SUCCESS;
        }
        if (picked < 0) {
            return EXIT_FAILURE;
        }
    }

    fprintf(stderr,
            "green_lens: unit=%d output=%dx%d lens=%.2f strength=%.2f\n",
            unit, app.opt.width, app.opt.height, app.opt.lens_radius, app.opt.strength);

    err = camera_open(unit, CAMERA_ACCESS_READWRITE_CALLBACK, &camera);
    if (err != 0) {
        fail_camera("camera_open", err);
        goto done;
    }

    if (configure_camera(camera, &app.opt) != 0) {
        goto done;
    }

    if (init_screen(&app.opt, &app.screen) != 0) {
        goto done;
    }

    err = camera_start_viewfinder(camera, viewfinder_callback, NULL, &app);
    if (err != 0) {
        fail_camera("camera_start_viewfinder", err);
        goto done;
    }

    while (g_running) {
        poll_screen_events(&app.screen);
        (void)nanosleep(&delay, NULL);
    }

    err = camera_stop_viewfinder(camera);
    if (err != 0) {
        fail_camera("camera_stop_viewfinder", err);
        goto done;
    }

    exit_code = EXIT_SUCCESS;

done:
    if (camera >= 0) {
        camera_error_t close_err = camera_close(camera);
        if (close_err != 0) {
            (void)fail_camera("camera_close", close_err);
            exit_code = EXIT_FAILURE;
        }
    }
    cleanup_screen(&app.screen);

    fprintf(stderr, "rendered %u frame(s), dropped %u frame(s)\n", app.rendered, app.dropped);
    return exit_code;
}
