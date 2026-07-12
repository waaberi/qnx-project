#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <SDL3/SDL.h>

#define DEFAULT_WIDTH 640
#define DEFAULT_HEIGHT 480

typedef struct {
    int camera_index;
    int width;
    int height;
    int frames;
    float lens_radius;
    float strength;
} options_t;

static void usage(const char *argv0)
{
    fprintf(stderr,
            "usage: %s [options]\n"
            "  -c, --camera N       SDL camera index (default 0)\n"
            "  -W, --width N        requested camera/output width (default 640)\n"
            "  -H, --height N       requested camera/output height (default 480)\n"
            "      --lens F         lens radius as image fraction, 0.05..1.0 (default 0.42)\n"
            "      --strength F     center magnification strength, 0.0..8.0 (default 2.2)\n"
            "      --frames N       stop after N rendered frames\n"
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
        .camera_index = 0,
        .width = DEFAULT_WIDTH,
        .height = DEFAULT_HEIGHT,
        .frames = 0,
        .lens_radius = 0.42f,
        .strength = 2.2f,
    };

    for (int i = 1; i < argc; ++i) {
        const char *value = NULL;

        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            exit(EXIT_SUCCESS);
        } else if (strcmp(argv[i], "-c") == 0 || strcmp(argv[i], "--camera") == 0) {
            if (next_arg(argc, argv, &i, &value) != 0 || parse_int(value, 0, 255, &opt->camera_index) != 0) {
                fprintf(stderr, "invalid camera index\n");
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
        } else {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            return -1;
        }
    }

    return 0;
}

static uint8_t sample_green(const uint8_t *pixels, int pitch, int width, int height, float x, float y)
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

    pixel = pixels + ((size_t)iy * (size_t)pitch) + ((size_t)ix * 4u);
    return pixel[1];
}

static void render_green_lens(const SDL_Surface *frame,
                              uint8_t *out,
                              int out_pitch,
                              const options_t *opt,
                              unsigned frame_no)
{
    const int width = frame->w;
    const int height = frame->h;
    const uint8_t *src = frame->pixels;
    const float cx = ((float)width - 1.0f) * 0.5f;
    const float cy = ((float)height - 1.0f) * 0.5f;
    const float base_radius = fminf((float)width, (float)height) * opt->lens_radius;
    const float radius = fmaxf(base_radius, 1.0f);
    const float inv_radius = 1.0f / radius;
    const float pulse = 0.08f * sinf((float)frame_no * 0.045f);

    for (int y = 0; y < height; ++y) {
        uint8_t *dst = out + ((size_t)y * (size_t)out_pitch);

        for (int x = 0; x < width; ++x) {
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

            green = sample_green(src, frame->pitch, width, height, sx, sy);

            if (rn > 0.94f && rn < 1.04f) {
                const float ring = 1.0f - fabsf(rn - 0.99f) / 0.05f;
                const int boosted = (int)((float)green * intensity + 55.0f * fmaxf(ring, 0.0f));
                green = (uint8_t)(boosted > 255 ? 255 : boosted);
            } else {
                const int scaled = (int)((float)green * intensity);
                green = (uint8_t)(scaled > 255 ? 255 : scaled);
            }

            dst[(size_t)x * 4u + 0u] = 0;
            dst[(size_t)x * 4u + 1u] = green;
            dst[(size_t)x * 4u + 2u] = 0;
            dst[(size_t)x * 4u + 3u] = 255;
        }
    }
}

int main(int argc, char **argv)
{
    options_t opt;
    SDL_CameraID *cameras = NULL;
    SDL_Camera *camera = NULL;
    SDL_Window *window = NULL;
    SDL_Renderer *renderer = NULL;
    SDL_Texture *texture = NULL;
    uint8_t *processed = NULL;
    int camera_count = 0;
    int running = 1;
    int rendered = 0;
    int exit_code = EXIT_FAILURE;
    SDL_CameraSpec spec;

    if (parse_options(argc, argv, &opt) != 0) {
        usage(argv[0]);
        return EXIT_FAILURE;
    }

    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_CAMERA)) {
        fprintf(stderr, "SDL_Init: %s\n", SDL_GetError());
        goto done;
    }

    cameras = SDL_GetCameras(&camera_count);
    if (cameras == NULL || camera_count <= 0) {
        fprintf(stderr, "No SDL cameras found: %s\n", SDL_GetError());
        goto done;
    }
    if (opt.camera_index >= camera_count) {
        fprintf(stderr, "Camera index %d out of range; %d camera(s) found\n", opt.camera_index, camera_count);
        goto done;
    }

    fprintf(stderr, "SDL camera driver: %s\n", SDL_GetCurrentCameraDriver());
    for (int i = 0; i < camera_count; ++i) {
        fprintf(stderr, "camera[%d]: %s\n", i, SDL_GetCameraName(cameras[i]));
    }

    SDL_zero(spec);
    spec.format = SDL_PIXELFORMAT_RGBA32;
    spec.width = opt.width;
    spec.height = opt.height;
    spec.framerate_numerator = 30;
    spec.framerate_denominator = 1;

    camera = SDL_OpenCamera(cameras[opt.camera_index], &spec);
    if (camera == NULL) {
        fprintf(stderr, "SDL_OpenCamera: %s\n", SDL_GetError());
        goto done;
    }

    if (!SDL_GetCameraFormat(camera, &spec)) {
        fprintf(stderr, "SDL_GetCameraFormat: %s\n", SDL_GetError());
        goto done;
    }

    opt.width = spec.width;
    opt.height = spec.height;
    fprintf(stderr, "camera format: %dx%d fmt=%s fps=%d/%d\n",
            opt.width,
            opt.height,
            SDL_GetPixelFormatName(spec.format),
            spec.framerate_numerator,
            spec.framerate_denominator);

    window = SDL_CreateWindow("green_lens", opt.width, opt.height, 0);
    if (window == NULL) {
        fprintf(stderr, "SDL_CreateWindow: %s\n", SDL_GetError());
        goto done;
    }

    renderer = SDL_CreateRenderer(window, NULL);
    if (renderer == NULL) {
        fprintf(stderr, "SDL_CreateRenderer: %s\n", SDL_GetError());
        goto done;
    }

    texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STREAMING, opt.width, opt.height);
    if (texture == NULL) {
        fprintf(stderr, "SDL_CreateTexture: %s\n", SDL_GetError());
        goto done;
    }

    processed = malloc((size_t)opt.width * (size_t)opt.height * 4u);
    if (processed == NULL) {
        fprintf(stderr, "malloc processed frame failed\n");
        goto done;
    }

    while (running) {
        SDL_Event event;
        SDL_Surface *frame;
        Uint64 timestamp_ns = 0;

        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_EVENT_QUIT || event.type == SDL_EVENT_KEY_DOWN) {
                running = 0;
            } else if (event.type == SDL_EVENT_CAMERA_DEVICE_DENIED) {
                fprintf(stderr, "Camera permission denied\n");
                running = 0;
            }
        }

        frame = SDL_AcquireCameraFrame(camera, &timestamp_ns);
        if (frame == NULL) {
            SDL_Delay(5);
            continue;
        }

        if (frame->format != SDL_PIXELFORMAT_RGBA32) {
            SDL_Surface *converted = SDL_ConvertSurface(frame, SDL_PIXELFORMAT_RGBA32);
            SDL_ReleaseCameraFrame(camera, frame);
            frame = converted;
            if (frame == NULL) {
                fprintf(stderr, "SDL_ConvertSurface: %s\n", SDL_GetError());
                goto done;
            }

            render_green_lens(frame, processed, opt.width * 4, &opt, (unsigned)rendered);
            SDL_DestroySurface(frame);
        } else {
            render_green_lens(frame, processed, opt.width * 4, &opt, (unsigned)rendered);
            SDL_ReleaseCameraFrame(camera, frame);
        }

        if (!SDL_UpdateTexture(texture, NULL, processed, opt.width * 4)) {
            fprintf(stderr, "SDL_UpdateTexture: %s\n", SDL_GetError());
            goto done;
        }
        if (!SDL_RenderClear(renderer)) {
            fprintf(stderr, "SDL_RenderClear: %s\n", SDL_GetError());
            goto done;
        }
        if (!SDL_RenderTexture(renderer, texture, NULL, NULL)) {
            fprintf(stderr, "SDL_RenderTexture: %s\n", SDL_GetError());
            goto done;
        }
        SDL_RenderPresent(renderer);

        ++rendered;
        if (opt.frames > 0 && rendered >= opt.frames) {
            running = 0;
        }
    }

    exit_code = EXIT_SUCCESS;

done:
    free(processed);
    if (texture != NULL) {
        SDL_DestroyTexture(texture);
    }
    if (renderer != NULL) {
        SDL_DestroyRenderer(renderer);
    }
    if (window != NULL) {
        SDL_DestroyWindow(window);
    }
    if (camera != NULL) {
        SDL_CloseCamera(camera);
    }
    SDL_free(cameras);
    SDL_Quit();
    return exit_code;
}
