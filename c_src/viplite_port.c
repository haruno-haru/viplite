/*
 * viplite_port.c - Process-isolated VeriSilicon VIPLite NPU port worker.
 *
 * Copyright (c) 2026 Haruno Haru
 * Licensed under the MIT License.
 *
 * Dynamically loads libNBGlinker.so (VIPLite 2.x) or libVIPlite.so (VIPLite 1.x)
 * at runtime via dlopen() so this executable has zero link-time dependency on
 * proprietary vendor shared libraries.
 *
 * Communicates with the BEAM VM over Erlang Port {:packet, 4} framing
 * (4-byte big-endian length prefix followed by binary payload).
 * STDOUT_FILENO is redirected away from the RPC channel immediately on startup
 * so vendor driver stdout messages can never corrupt binary framing.
 */

#if !defined(__linux__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __linux__
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/un.h>
#endif

/* Protocol and resource limits */
#define VIPLITE_PROTOCOL_VERSION         1u
#define VIPLITE_MAX_FRAME_BYTES          (256u * 1024u * 1024u)
#define VIPLITE_REQ_BUF_SHRINK_THRESHOLD (1024u * 1024u)
#define VIPLITE_MAX_NETWORKS             64u
#define VIPLITE_MAX_TENSORS              256u
#define VIPLITE_MAX_DMABUF_FDS           64u
#define VIPLITE_MAX_DIMS                 6u
#define VIPLITE_MAX_DEVICES              16u
#define VIPLITE_MAX_COMPANIONS           4u
#define VIPLITE_NAME_BUF_SIZE            256u
#define VIPLITE_NAME_STAGE_SIZE          1024u

/* Request opcodes */
enum {
    OP_PING                = 0x01,
    OP_DRIVER_INFO         = 0x02,
    OP_LOAD_NETWORK_MEMORY = 0x03,
    OP_LOAD_NETWORK_FILE   = 0x04,
    OP_UNLOAD_NETWORK      = 0x05,
    OP_INFER               = 0x06,
    OP_INFER_DMABUF        = 0x07,
    OP_NETWORK_INFO        = 0x08,
    OP_SHUTDOWN            = 0x09
};

/* Tensor transport kinds for mixed binary / DMA-BUF inference */
enum {
    TENSOR_KIND_BINARY = 0,
    TENSOR_KIND_DMABUF = 1
};

/* Response status codes */
enum {
    RES_OK                    = 0,
    RES_ERR_LIBRARY_NOT_FOUND = 1,
    RES_ERR_SYMBOL_MISSING    = 2,
    RES_ERR_INIT_FAILED       = 3,
    RES_ERR_INVALID_REQUEST   = 4,
    RES_ERR_UNKNOWN_OP        = 5,
    RES_ERR_NETWORK_NOT_FOUND = 6,
    RES_ERR_INVALID_IN_COUNT  = 7,
    RES_ERR_INVALID_IN_SIZE   = 8,
    RES_ERR_OUT_OF_MEMORY     = 9,
    RES_ERR_VIP_ERROR         = 10,
    RES_ERR_NOT_SUPPORTED     = 11,
    RES_ERR_DMABUF_FAILED     = 12,
    RES_ERR_LIMIT_REACHED     = 13,
    RES_ERR_FILE_IO           = 14
};

/* Minimal clean-room VIPLite C ABI declarations */
typedef void *vip_network_t;
typedef void *vip_buffer_t;
typedef int32_t vip_status_t;
typedef uint32_t vip_enum_t;

enum {
    VIP_SUCCESS               = 0,
    VIP_ERROR_INVALID_NETWORK = -7
};

enum {
    VIP_QUERY_HW_PROP_CID                    = 0,
    VIP_QUERY_HW_PROP_DEVICE_COUNT           = 1,
    VIP_QUERY_HW_PROP_CORE_COUNT_EACH_DEVICE = 2
};

enum {
    VIP_CREATE_NETWORK_FROM_FILE   = 0x01,
    VIP_CREATE_NETWORK_FROM_MEMORY = 0x02
};

enum {
    VIP_NETWORK_PROP_BATCH_COUNT      = 0,
    VIP_NETWORK_PROP_INPUT_COUNT      = 1,
    VIP_NETWORK_PROP_OUTPUT_COUNT     = 2,
    VIP_NETWORK_PROP_NETWORK_NAME     = 3,
    VIP_NETWORK_PROP_MEMORY_POOL_SIZE = 6,
    VIP_NETWORK_PROP_PROFILING        = 7,
    VIP_NETWORK_PROP_CORE_COUNT       = 8,
    VIP_NETWORK_PROP_SET_DEVICE_INDEX = 0x42,
    VIP_NETWORK_PROP_SET_PRIORITY     = 0x43,
    VIP_NETWORK_PROP_SET_TIME_OUT     = 0x44,
    VIP_NETWORK_PROP_SET_CORE_INDEX   = 0x46
};

enum {
    VIP_BUFFER_PROP_QUANT_FORMAT       = 0,
    VIP_BUFFER_PROP_NUM_OF_DIMENSION   = 1,
    VIP_BUFFER_PROP_SIZES_OF_DIMENSION = 2,
    VIP_BUFFER_PROP_DATA_FORMAT        = 3,
    VIP_BUFFER_PROP_FIXED_POINT_POS    = 4,
    VIP_BUFFER_PROP_TF_SCALE           = 5,
    VIP_BUFFER_PROP_TF_ZERO_POINT      = 6,
    VIP_BUFFER_PROP_NAME               = 7
};

enum {
    VIP_BUFFER_QUANTIZE_NONE                = 0,
    VIP_BUFFER_QUANTIZE_DYNAMIC_FIXED_POINT = 1,
    VIP_BUFFER_QUANTIZE_TF_ASYMM            = 2,
    VIP_BUFFER_QUANTIZE_AFFINE_SYMMETRIC    = 3
};

enum {
    VIP_BUFFER_OPER_TYPE_FLUSH      = 1,
    VIP_BUFFER_OPER_TYPE_INVALIDATE = 2
};

typedef struct {
    uint32_t num_of_dims;
    uint32_t sizes[VIPLITE_MAX_DIMS];
    vip_enum_t data_format;
    vip_enum_t quant_format;
    union {
        struct {
            int32_t fixed_point_pos;
        } dfp;
        struct {
            float scale;
            int32_t zero_point;
        } affine;
    } quant_data;
    vip_enum_t memory_type;
} viplite_buffer_create_params_t;

_Static_assert(sizeof(viplite_buffer_create_params_t) == 48,
               "viplite_buffer_create_params_t must match 48-byte VIPLite ABI");

typedef struct {
    uint32_t inference_time;
    uint32_t total_cycle;
} viplite_profiling_data_t;

/* Padded staging union so VIPLite 2.x extended profiling structs cannot overflow stack */
typedef union {
    viplite_profiling_data_t v1;
    uint8_t raw[256];
} viplite_profiling_buf_t;

/* Function pointer types for dynamic symbol resolution */
typedef uint32_t (*fn_vip_get_version_t)(void);
typedef vip_status_t (*fn_vip_init_t)(void);
typedef vip_status_t (*fn_vip_destroy_t)(void);
typedef vip_status_t (*fn_vip_query_hardware_t)(vip_enum_t prop, uint32_t size, void *value);
typedef vip_status_t (*fn_vip_create_network_t)(const void *data, uint32_t size,
                                                vip_enum_t type, vip_network_t *network);
typedef vip_status_t (*fn_vip_query_network_t)(vip_network_t network, vip_enum_t prop, void *value);
typedef vip_status_t (*fn_vip_set_network_t)(vip_network_t network, vip_enum_t prop, void *value);
typedef vip_status_t (*fn_vip_prepare_network_t)(vip_network_t network);
typedef vip_status_t (*fn_vip_query_io_t)(vip_network_t network, uint32_t index,
                                          vip_enum_t prop, void *value);
typedef vip_status_t (*fn_vip_create_buffer_t)(viplite_buffer_create_params_t *params,
                                               uint32_t size_of_param, vip_buffer_t *buffer);
typedef vip_status_t (*fn_vip_create_buffer_from_fd_t)(viplite_buffer_create_params_t *params,
                                                       uint32_t fd, uint32_t memory_size,
                                                       vip_buffer_t *buffer);
typedef uint32_t (*fn_vip_get_buffer_size_t)(vip_buffer_t buffer);
typedef void *(*fn_vip_map_buffer_t)(vip_buffer_t buffer);
typedef vip_status_t (*fn_vip_unmap_buffer_t)(vip_buffer_t buffer);
typedef vip_status_t (*fn_vip_flush_buffer_t)(vip_buffer_t buffer, vip_enum_t type);
typedef vip_status_t (*fn_vip_set_io_t)(vip_network_t network, uint32_t index, vip_buffer_t buffer);
typedef vip_status_t (*fn_vip_run_network_t)(vip_network_t network);
typedef vip_status_t (*fn_vip_finish_network_t)(vip_network_t network);
typedef vip_status_t (*fn_vip_destroy_network_t)(vip_network_t network);
typedef vip_status_t (*fn_vip_destroy_buffer_t)(vip_buffer_t buffer);

typedef struct {
    void *dl_handle;
    void *companion_handles[VIPLITE_MAX_COMPANIONS];
    size_t companion_count;
    bool loaded;
    bool initialized;
    char library_path[PATH_MAX];
    char last_error[256];
    vip_status_t last_init_status;

    fn_vip_get_version_t vip_get_version;
    fn_vip_init_t vip_init;
    fn_vip_destroy_t vip_destroy;
    fn_vip_query_hardware_t vip_query_hardware;
    fn_vip_create_network_t vip_create_network;
    fn_vip_query_network_t vip_query_network;
    fn_vip_set_network_t vip_set_network;
    fn_vip_prepare_network_t vip_prepare_network;
    fn_vip_query_io_t vip_query_input;
    fn_vip_query_io_t vip_query_output;
    fn_vip_create_buffer_t vip_create_buffer;
    fn_vip_create_buffer_from_fd_t vip_create_buffer_from_fd;
    fn_vip_get_buffer_size_t vip_get_buffer_size;
    fn_vip_map_buffer_t vip_map_buffer;
    fn_vip_unmap_buffer_t vip_unmap_buffer;
    fn_vip_flush_buffer_t vip_flush_buffer;
    fn_vip_set_io_t vip_set_input;
    fn_vip_set_io_t vip_set_output;
    fn_vip_run_network_t vip_run_network;
    fn_vip_finish_network_t vip_finish_network;
    fn_vip_destroy_network_t vip_destroy_network;
    fn_vip_destroy_buffer_t vip_destroy_buffer;
} viplite_driver_t;

typedef struct {
    char name[VIPLITE_NAME_BUF_SIZE];
    viplite_buffer_create_params_t params;
    uint32_t byte_size;
    vip_buffer_t buffer;
} viplite_tensor_t;

typedef struct {
    bool in_use;
    bool prepared;
    uint32_t id;
    vip_network_t handle;
    char name[VIPLITE_NAME_BUF_SIZE];
    uint32_t memory_pool_size;
    uint32_t core_count;
    uint32_t input_count;
    uint32_t output_count;
    viplite_tensor_t *inputs;
    viplite_tensor_t *outputs;
} viplite_network_slot_t;

typedef struct {
    int in_fd;
    int out_fd;
    int fd_sock;
    char configured_lib_path[PATH_MAX];
    char fd_socket_path[PATH_MAX];
    viplite_driver_t drv;
    viplite_network_slot_t networks[VIPLITE_MAX_NETWORKS];
    uint32_t next_network_id;
} worker_state_t;

/* Growable byte buffer for response encoding */
typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
    bool oom;
} byte_buf_t;

#define LOAD_SYM(dst, handle, name)                  \
    do {                                             \
        void *sym_ = dlsym((handle), (name));        \
        memcpy(&(dst), &sym_, sizeof(dst));          \
    } while (0)

static volatile sig_atomic_t g_terminate_requested = 0;

static void handle_terminate_signal(int sig) {
    (void)sig;
    g_terminate_requested = 1;
}

/* ========================================================================= */
/* Byte buffer & endian helpers                                              */
/* ========================================================================= */

static uint16_t read_be16(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static uint32_t read_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) |
           ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) |
           (uint32_t)p[3];
}

static void write_be16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)((v >> 8) & 0xFFu);
    p[1] = (uint8_t)(v & 0xFFu);
}

static void write_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)((v >> 24) & 0xFFu);
    p[1] = (uint8_t)((v >> 16) & 0xFFu);
    p[2] = (uint8_t)((v >> 8) & 0xFFu);
    p[3] = (uint8_t)(v & 0xFFu);
}

static void bb_init(byte_buf_t *b) {
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
    b->oom = false;
}

static void bb_free(byte_buf_t *b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

static bool bb_reserve(byte_buf_t *b, size_t extra) {
    if (b->oom) {
        return false;
    }
    if (extra > SIZE_MAX - b->len) {
        b->oom = true;
        return false;
    }
    size_t needed = b->len + extra;
    if (needed > VIPLITE_MAX_FRAME_BYTES) {
        b->oom = true;
        return false;
    }
    if (needed <= b->cap) {
        return true;
    }
    size_t new_cap = b->cap == 0 ? 256 : b->cap;
    while (new_cap < needed) {
        if (new_cap > VIPLITE_MAX_FRAME_BYTES / 2) {
            new_cap = needed;
            break;
        }
        new_cap *= 2;
    }
    uint8_t *next = (uint8_t *)realloc(b->data, new_cap);
    if (!next) {
        b->oom = true;
        return false;
    }
    b->data = next;
    b->cap = new_cap;
    return true;
}

static void bb_put_u8(byte_buf_t *b, uint8_t v) {
    if (bb_reserve(b, 1)) {
        b->data[b->len++] = v;
    }
}

static void bb_put_u16(byte_buf_t *b, uint16_t v) {
    if (bb_reserve(b, 2)) {
        write_be16(b->data + b->len, v);
        b->len += 2;
    }
}

static void bb_put_u32(byte_buf_t *b, uint32_t v) {
    if (bb_reserve(b, 4)) {
        write_be32(b->data + b->len, v);
        b->len += 4;
    }
}

static void bb_put_i32(byte_buf_t *b, int32_t v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    bb_put_u32(b, u);
}

static void bb_put_f32(byte_buf_t *b, float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    bb_put_u32(b, u);
}

static void bb_put_bytes(byte_buf_t *b, const void *src, size_t n) {
    if (n == 0) {
        return;
    }
    if (bb_reserve(b, n)) {
        memcpy(b->data + b->len, src, n);
        b->len += n;
    }
}

static void bb_put_str16(byte_buf_t *b, const char *s) {
    if (!s) {
        bb_put_u16(b, 0);
        return;
    }
    size_t n = strlen(s);
    if (n > UINT16_MAX) {
        n = UINT16_MAX;
    }
    bb_put_u16(b, (uint16_t)n);
    bb_put_bytes(b, s, n);
}

/* ========================================================================= */
/* Low-level POSIX framing I/O                                               */
/* ========================================================================= */

static int read_exact(int fd, uint8_t *buf, size_t len) {
    size_t got = 0;
    while (got < len) {
        if (g_terminate_requested) {
            return -1;
        }
        ssize_t n = read(fd, buf + got, len - got);
        if (n == 0) {
            return got == 0 ? 0 : -1;
        }
        if (n < 0) {
            if (errno == EINTR) {
                if (g_terminate_requested) {
                    return -1;
                }
                continue;
            }
            return -1;
        }
        got += (size_t)n;
    }
    return 1;
}

static bool write_exact(int fd, const uint8_t *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, buf + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR) {
                if (g_terminate_requested) {
                    return false;
                }
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        sent += (size_t)n;
    }
    return true;
}

static bool send_frame(int out_fd, const uint8_t *payload, size_t len) {
    if (len > VIPLITE_MAX_FRAME_BYTES) {
        return false;
    }
    uint8_t hdr[4];
    write_be32(hdr, (uint32_t)len);
    if (!write_exact(out_fd, hdr, sizeof(hdr))) {
        return false;
    }
    return len == 0 ? true : write_exact(out_fd, payload, len);
}

static bool send_error(int out_fd, uint32_t req_id, uint8_t err_code,
                       int32_t vip_status, const char *msg) {
    byte_buf_t b;
    bb_init(&b);
    bb_put_u8(&b, err_code);
    bb_put_u32(&b, req_id);
    bb_put_i32(&b, vip_status);
    bb_put_str16(&b, msg ? msg : "");
    bool ok = !b.oom && send_frame(out_fd, b.data, b.len);
    bb_free(&b);
    return ok;
}

static bool send_response_buf(int out_fd, uint32_t req_id, const byte_buf_t *b) {
    if (b->oom || b->len > VIPLITE_MAX_FRAME_BYTES) {
        return send_error(out_fd, req_id, RES_ERR_OUT_OF_MEMORY, 0,
                          "Response frame exceeds limit or out of memory");
    }
    return send_frame(out_fd, b->data, b->len);
}

/* ========================================================================= */
/* Dynamic VIPLite library loading                                           */
/* ========================================================================= */

static void set_error_msg(char *dst, size_t dst_size, const char *src) {
    if (!dst || dst_size == 0) {
        return;
    }
    if (!src) {
        dst[0] = '\0';
        return;
    }
    snprintf(dst, dst_size, "%s", src);
}

static void close_companion_handles(void **handles, size_t count) {
    for (size_t i = count; i > 0; i--) {
        if (handles[i - 1]) {
            dlclose(handles[i - 1]);
            handles[i - 1] = NULL;
        }
    }
}

static void *try_dlopen_candidate(const char *path,
                                  void **out_companions,
                                  size_t *out_companion_count,
                                  char *err_buf,
                                  size_t err_buf_size) {
    *out_companion_count = 0;

    (void)dlerror();
    void *h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (h) {
        return h;
    }

    /* Immediately copy dlerror() into a local stack buffer before any other dl* call */
    char local_err[256] = {0};
    const char *e = dlerror();
    if (e) {
        snprintf(local_err, sizeof(local_err), "%s", e);
    }

    /*
     * If path includes a directory component (e.g. /opt/npu/lib/libNBGlinker.so),
     * pre-open companion HAL/user libraries cumulatively in the same directory so
     * multi-library DT_NEEDED chains resolve even without LD_LIBRARY_PATH.
     */
    const char *slash = strrchr(path, '/');
    if (slash && slash > path) {
        size_t dir_len = (size_t)(slash - path);
        static const char *const companions[] = {
            "libVIPhal.so",
            "libVIPuser.so"
        };
        void *opened[VIPLITE_MAX_COMPANIONS];
        size_t n_opened = 0;
        memset(opened, 0, sizeof(opened));

        for (size_t i = 0; i < sizeof(companions) / sizeof(companions[0]); i++) {
            if (n_opened >= VIPLITE_MAX_COMPANIONS) {
                break;
            }
            char comp_path[PATH_MAX];
            int written = snprintf(comp_path, sizeof(comp_path), "%.*s/%s",
                                   (int)dir_len, path, companions[i]);
            if (written > 0 && (size_t)written < sizeof(comp_path)) {
                struct stat st;
                if (stat(comp_path, &st) == 0) {
                    (void)dlerror();
                    void *comp = dlopen(comp_path, RTLD_LAZY | RTLD_GLOBAL);
                    if (comp) {
                        opened[n_opened++] = comp;
                        (void)dlerror();
                        h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
                        if (h) {
                            for (size_t k = 0; k < n_opened; k++) {
                                out_companions[k] = opened[k];
                            }
                            *out_companion_count = n_opened;
                            return h;
                        }
                        const char *retry_err = dlerror();
                        if (retry_err) {
                            snprintf(local_err, sizeof(local_err), "%s", retry_err);
                        }
                    }
                }
            }
        }

        close_companion_handles(opened, n_opened);
    }

    if (err_buf && err_buf_size > 0 && err_buf[0] == '\0' && local_err[0] != '\0') {
        snprintf(err_buf, err_buf_size, "%s", local_err);
    }
    return NULL;
}

static uint8_t ensure_driver_ready(worker_state_t *st) {
    viplite_driver_t *d = &st->drv;
    if (d->loaded && d->initialized) {
        return RES_OK;
    }

    if (!d->loaded) {
        const char *candidates[16];
        char custom_buf[4][PATH_MAX];
        size_t n_cand = 0;

        const char *cfg = st->configured_lib_path[0] != '\0'
                              ? st->configured_lib_path
                              : getenv("VIPLITE_LIB_PATH");

        if (cfg && cfg[0] != '\0') {
            struct stat st_cfg;
            if (stat(cfg, &st_cfg) == 0 && S_ISDIR(st_cfg.st_mode)) {
                static const char *const dir_libs[] = {
                    "libNBGlinker.so",
                    "libVIPlite.so",
                    "libviplite.so"
                };
                for (size_t i = 0; i < 3; i++) {
                    int w = snprintf(custom_buf[i], sizeof(custom_buf[i]),
                                     "%s/%s", cfg, dir_libs[i]);
                    if (w > 0 && (size_t)w < sizeof(custom_buf[i])) {
                        candidates[n_cand++] = custom_buf[i];
                    }
                }
            } else {
                candidates[n_cand++] = cfg;
            }
        } else {
            candidates[n_cand++] = "libNBGlinker.so";
            candidates[n_cand++] = "libVIPlite.so";
            candidates[n_cand++] = "/usr/lib/libNBGlinker.so";
            candidates[n_cand++] = "/usr/lib/aarch64-linux-gnu/libNBGlinker.so";
            candidates[n_cand++] = "/usr/lib/arm-linux-gnueabihf/libNBGlinker.so";
            candidates[n_cand++] = "/usr/lib/x86_64-linux-gnu/libNBGlinker.so";
            candidates[n_cand++] = "/usr/local/lib/libNBGlinker.so";
            candidates[n_cand++] = "/usr/lib/libVIPlite.so";
            candidates[n_cand++] = "/usr/lib/aarch64-linux-gnu/libVIPlite.so";
            candidates[n_cand++] = "/usr/lib/arm-linux-gnueabihf/libVIPlite.so";
            candidates[n_cand++] = "/usr/lib/x86_64-linux-gnu/libVIPlite.so";
            candidates[n_cand++] = "/usr/local/lib/libVIPlite.so";
        }

        void *handle = NULL;
        void *companions[VIPLITE_MAX_COMPANIONS];
        size_t companion_count = 0;
        memset(companions, 0, sizeof(companions));
        const char *chosen = NULL;
        char first_dlerr[256] = {0};

        for (size_t i = 0; i < n_cand; i++) {
            handle = try_dlopen_candidate(candidates[i], companions, &companion_count,
                                          first_dlerr, sizeof(first_dlerr));
            if (handle) {
                chosen = candidates[i];
                break;
            }
        }

        if (!handle) {
            set_error_msg(d->last_error, sizeof(d->last_error),
                          first_dlerr[0] != '\0' ? first_dlerr : "VIPLite shared library not found");
            return RES_ERR_LIBRARY_NOT_FOUND;
        }

        d->dl_handle = handle;
        for (size_t i = 0; i < companion_count; i++) {
            d->companion_handles[i] = companions[i];
        }
        d->companion_count = companion_count;
        snprintf(d->library_path, sizeof(d->library_path), "%s", chosen);

        LOAD_SYM(d->vip_get_version, handle, "vip_get_version");
        LOAD_SYM(d->vip_init, handle, "vip_init");
        LOAD_SYM(d->vip_destroy, handle, "vip_destroy");
        LOAD_SYM(d->vip_query_hardware, handle, "vip_query_hardware");
        LOAD_SYM(d->vip_create_network, handle, "vip_create_network");
        LOAD_SYM(d->vip_query_network, handle, "vip_query_network");
        LOAD_SYM(d->vip_set_network, handle, "vip_set_network");
        LOAD_SYM(d->vip_prepare_network, handle, "vip_prepare_network");
        LOAD_SYM(d->vip_query_input, handle, "vip_query_input");
        LOAD_SYM(d->vip_query_output, handle, "vip_query_output");
        LOAD_SYM(d->vip_create_buffer, handle, "vip_create_buffer");
        LOAD_SYM(d->vip_create_buffer_from_fd, handle, "vip_create_buffer_from_fd");
        LOAD_SYM(d->vip_get_buffer_size, handle, "vip_get_buffer_size");
        LOAD_SYM(d->vip_map_buffer, handle, "vip_map_buffer");
        LOAD_SYM(d->vip_unmap_buffer, handle, "vip_unmap_buffer");
        LOAD_SYM(d->vip_flush_buffer, handle, "vip_flush_buffer");
        LOAD_SYM(d->vip_set_input, handle, "vip_set_input");
        LOAD_SYM(d->vip_set_output, handle, "vip_set_output");
        LOAD_SYM(d->vip_run_network, handle, "vip_run_network");
        LOAD_SYM(d->vip_finish_network, handle, "vip_finish_network");
        LOAD_SYM(d->vip_destroy_network, handle, "vip_destroy_network");
        LOAD_SYM(d->vip_destroy_buffer, handle, "vip_destroy_buffer");

        if (!d->vip_init || !d->vip_destroy || !d->vip_create_network ||
            !d->vip_query_network || !d->vip_prepare_network ||
            !d->vip_query_input || !d->vip_query_output ||
            !d->vip_create_buffer || !d->vip_get_buffer_size ||
            !d->vip_map_buffer || !d->vip_unmap_buffer ||
            !d->vip_set_input || !d->vip_set_output ||
            !d->vip_run_network || !d->vip_finish_network ||
            !d->vip_destroy_network || !d->vip_destroy_buffer) {
            dlclose(handle);
            close_companion_handles(companions, companion_count);
            memset(d, 0, sizeof(*d));
            set_error_msg(d->last_error, sizeof(d->last_error),
                          "Required VIPLite symbols missing from shared library");
            return RES_ERR_SYMBOL_MISSING;
        }

        d->loaded = true;
    }

    if (!d->initialized) {
        vip_status_t status = d->vip_init();
        d->last_init_status = status;
        if (status != VIP_SUCCESS) {
            snprintf(d->last_error, sizeof(d->last_error),
                     "vip_init failed with status %d", (int)status);
            return RES_ERR_INIT_FAILED;
        }
        d->initialized = true;
        d->last_error[0] = '\0';
    }

    return RES_OK;
}

/* ========================================================================= */
/* Network lifecycle helpers                                                 */
/* ========================================================================= */

static void free_network_slot(viplite_driver_t *d, viplite_network_slot_t *slot) {
    if (!slot || !slot->in_use) {
        return;
    }

    if (slot->handle && d->initialized) {
        if (slot->prepared && d->vip_finish_network) {
            (void)d->vip_finish_network(slot->handle);
        }
        if (d->vip_destroy_network) {
            (void)d->vip_destroy_network(slot->handle);
        }
    }

    if (slot->inputs) {
        for (uint32_t i = 0; i < slot->input_count; i++) {
            if (slot->inputs[i].buffer && d->initialized && d->vip_destroy_buffer) {
                (void)d->vip_destroy_buffer(slot->inputs[i].buffer);
            }
        }
        free(slot->inputs);
    }

    if (slot->outputs) {
        for (uint32_t i = 0; i < slot->output_count; i++) {
            if (slot->outputs[i].buffer && d->initialized && d->vip_destroy_buffer) {
                (void)d->vip_destroy_buffer(slot->outputs[i].buffer);
            }
        }
        free(slot->outputs);
    }

    memset(slot, 0, sizeof(*slot));
}

static void shutdown_driver(worker_state_t *st) {
    for (size_t i = 0; i < VIPLITE_MAX_NETWORKS; i++) {
        if (st->networks[i].in_use) {
            free_network_slot(&st->drv, &st->networks[i]);
        }
    }
    if (st->drv.initialized && st->drv.vip_destroy) {
        (void)st->drv.vip_destroy();
        st->drv.initialized = false;
    }
    if (st->drv.dl_handle) {
        dlclose(st->drv.dl_handle);
        st->drv.dl_handle = NULL;
    }
    close_companion_handles(st->drv.companion_handles, st->drv.companion_count);
    st->drv.companion_count = 0;
    st->drv.loaded = false;
}

static viplite_network_slot_t *find_network(worker_state_t *st, uint32_t network_id) {
    for (size_t i = 0; i < VIPLITE_MAX_NETWORKS; i++) {
        if (st->networks[i].in_use && st->networks[i].id == network_id) {
            return &st->networks[i];
        }
    }
    return NULL;
}

static viplite_network_slot_t *alloc_network_slot(worker_state_t *st) {
    for (size_t i = 0; i < VIPLITE_MAX_NETWORKS; i++) {
        if (!st->networks[i].in_use) {
            return &st->networks[i];
        }
    }
    return NULL;
}

static vip_status_t query_and_create_tensor(viplite_driver_t *d, vip_network_t net,
                                            uint32_t index, bool is_output,
                                            viplite_tensor_t *out) {
    fn_vip_query_io_t query_fn = is_output ? d->vip_query_output : d->vip_query_input;
    memset(out, 0, sizeof(*out));

    viplite_buffer_create_params_t *p = &out->params;
    vip_status_t st;

    st = query_fn(net, index, VIP_BUFFER_PROP_DATA_FORMAT, &p->data_format);
    if (st != VIP_SUCCESS) {
        return st;
    }
    st = query_fn(net, index, VIP_BUFFER_PROP_NUM_OF_DIMENSION, &p->num_of_dims);
    if (st != VIP_SUCCESS) {
        return st;
    }
    /* Reject invalid or oversized dimension counts BEFORE querying sizes array */
    if (p->num_of_dims == 0 || p->num_of_dims > VIPLITE_MAX_DIMS) {
        return VIP_ERROR_INVALID_NETWORK;
    }
    st = query_fn(net, index, VIP_BUFFER_PROP_SIZES_OF_DIMENSION, p->sizes);
    if (st != VIP_SUCCESS) {
        return st;
    }
    st = query_fn(net, index, VIP_BUFFER_PROP_QUANT_FORMAT, &p->quant_format);
    if (st != VIP_SUCCESS) {
        return st;
    }

    if (p->quant_format == VIP_BUFFER_QUANTIZE_DYNAMIC_FIXED_POINT) {
        (void)query_fn(net, index, VIP_BUFFER_PROP_FIXED_POINT_POS,
                       &p->quant_data.dfp.fixed_point_pos);
    } else if (p->quant_format == VIP_BUFFER_QUANTIZE_TF_ASYMM) {
        (void)query_fn(net, index, VIP_BUFFER_PROP_TF_SCALE,
                       &p->quant_data.affine.scale);
        (void)query_fn(net, index, VIP_BUFFER_PROP_TF_ZERO_POINT,
                       &p->quant_data.affine.zero_point);
    } else if (p->quant_format == VIP_BUFFER_QUANTIZE_AFFINE_SYMMETRIC) {
        (void)query_fn(net, index, VIP_BUFFER_PROP_TF_SCALE,
                       &p->quant_data.affine.scale);
        p->quant_data.affine.zero_point = 0;
    }

    char name_buf[VIPLITE_NAME_STAGE_SIZE];
    memset(name_buf, 0, sizeof(name_buf));
    if (query_fn(net, index, VIP_BUFFER_PROP_NAME, name_buf) == VIP_SUCCESS) {
        name_buf[sizeof(name_buf) - 1] = '\0';
        snprintf(out->name, sizeof(out->name), "%s", name_buf);
    } else {
        snprintf(out->name, sizeof(out->name), "%s_%u",
                 is_output ? "output" : "input", index);
    }

    p->memory_type = 0;
    st = d->vip_create_buffer(p, (uint32_t)sizeof(*p), &out->buffer);
    if (st != VIP_SUCCESS) {
        return st;
    }

    out->byte_size = d->vip_get_buffer_size(out->buffer);

    if (is_output && out->byte_size > 0) {
        void *ptr = d->vip_map_buffer(out->buffer);
        if (ptr) {
            memset(ptr, 0, out->byte_size);
            if (d->vip_flush_buffer) {
                (void)d->vip_flush_buffer(out->buffer, VIP_BUFFER_OPER_TYPE_FLUSH);
            }
            (void)d->vip_unmap_buffer(out->buffer);
        }
    }

    return VIP_SUCCESS;
}

static void encode_tensor_spec(byte_buf_t *b, const viplite_tensor_t *t) {
    bb_put_str16(b, t->name);
    uint8_t ndims = t->params.num_of_dims > VIPLITE_MAX_DIMS
                        ? (uint8_t)VIPLITE_MAX_DIMS
                        : (uint8_t)t->params.num_of_dims;
    bb_put_u8(b, ndims);
    for (uint8_t i = 0; i < ndims; i++) {
        bb_put_u32(b, t->params.sizes[i]);
    }
    bb_put_u32(b, t->params.data_format);
    bb_put_u32(b, t->params.quant_format);

    int32_t fp_pos = 0;
    float scale = 1.0f;
    int32_t zero_point = 0;
    if (t->params.quant_format == VIP_BUFFER_QUANTIZE_DYNAMIC_FIXED_POINT) {
        fp_pos = t->params.quant_data.dfp.fixed_point_pos;
    } else if (t->params.quant_format == VIP_BUFFER_QUANTIZE_TF_ASYMM) {
        scale = t->params.quant_data.affine.scale;
        zero_point = t->params.quant_data.affine.zero_point;
    } else if (t->params.quant_format == VIP_BUFFER_QUANTIZE_AFFINE_SYMMETRIC) {
        scale = t->params.quant_data.affine.scale;
        zero_point = 0;
    }
    bb_put_i32(b, fp_pos);
    bb_put_f32(b, scale);
    bb_put_i32(b, zero_point);
    bb_put_u32(b, t->byte_size);
}

static void encode_network_info(byte_buf_t *b, const viplite_network_slot_t *slot) {
    bb_put_u32(b, slot->id);
    bb_put_str16(b, slot->name);
    bb_put_u32(b, slot->memory_pool_size);
    bb_put_u32(b, slot->core_count);
    bb_put_u32(b, slot->input_count);
    for (uint32_t i = 0; i < slot->input_count; i++) {
        encode_tensor_spec(b, &slot->inputs[i]);
    }
    bb_put_u32(b, slot->output_count);
    for (uint32_t i = 0; i < slot->output_count; i++) {
        encode_tensor_spec(b, &slot->outputs[i]);
    }
}

/* ========================================================================= */
/* RPC Command Handlers                                                      */
/* ========================================================================= */

static bool handle_ping(worker_state_t *st, uint32_t req_id) {
    byte_buf_t b;
    bb_init(&b);
    bb_put_u8(&b, RES_OK);
    bb_put_u32(&b, req_id);
    bb_put_u8(&b, (st->drv.loaded && st->drv.initialized) ? 1u : 0u);
    bb_put_u32(&b, VIPLITE_PROTOCOL_VERSION);
    bool ok = send_response_buf(st->out_fd, req_id, &b);
    bb_free(&b);
    return ok;
}

static bool handle_driver_info(worker_state_t *st, uint32_t req_id) {
    uint8_t ready = ensure_driver_ready(st);
    viplite_driver_t *d = &st->drv;

    uint8_t loaded = (ready == RES_OK && d->loaded && d->initialized) ? 1u : 0u;
    uint32_t version = 0;
    uint32_t cid = 0;
    uint32_t device_count = 0;
    uint32_t core_counts[VIPLITE_MAX_DEVICES];
    uint8_t dmabuf_supported = 0;
    memset(core_counts, 0, sizeof(core_counts));

    if (loaded) {
        if (d->vip_get_version) {
            version = d->vip_get_version();
        }
        if (d->vip_query_hardware && (version == 0 || version > 0x00010600u)) {
            (void)d->vip_query_hardware(VIP_QUERY_HW_PROP_CID,
                                        (uint32_t)sizeof(cid), &cid);
            (void)d->vip_query_hardware(VIP_QUERY_HW_PROP_DEVICE_COUNT,
                                        (uint32_t)sizeof(device_count), &device_count);
            if (device_count > VIPLITE_MAX_DEVICES) {
                device_count = VIPLITE_MAX_DEVICES;
            }
            if (device_count > 0) {
                (void)d->vip_query_hardware(VIP_QUERY_HW_PROP_CORE_COUNT_EACH_DEVICE,
                                            device_count * (uint32_t)sizeof(uint32_t),
                                            core_counts);
            }
        }
#ifdef __linux__
        dmabuf_supported = (d->vip_create_buffer_from_fd != NULL && st->fd_sock >= 0) ? 1u : 0u;
#else
        dmabuf_supported = 0u;
#endif
    }

    byte_buf_t b;
    bb_init(&b);
    bb_put_u8(&b, RES_OK);
    bb_put_u32(&b, req_id);
    bb_put_u8(&b, loaded);
    bb_put_u8(&b, ready);
    bb_put_i32(&b, d->last_init_status);
    bb_put_str16(&b, d->loaded ? d->library_path : "");
    bb_put_str16(&b, loaded ? "" : d->last_error);
    bb_put_u32(&b, version);
    bb_put_u32(&b, cid);
    bb_put_u32(&b, device_count);
    for (uint32_t i = 0; i < device_count; i++) {
        bb_put_u32(&b, core_counts[i]);
    }
    bb_put_u8(&b, dmabuf_supported);
    bool ok = send_response_buf(st->out_fd, req_id, &b);
    bb_free(&b);
    return ok;
}

static bool load_network_from_bytes(worker_state_t *st, uint32_t req_id,
                                    uint32_t timeout_ms, uint32_t device_index,
                                    const uint8_t *nbg_bytes, uint32_t nbg_len) {
    uint8_t ready = ensure_driver_ready(st);
    if (ready != RES_OK) {
        return send_error(st->out_fd, req_id, ready, st->drv.last_init_status,
                          st->drv.last_error);
    }

    if (nbg_len == 0) {
        return send_error(st->out_fd, req_id, RES_ERR_INVALID_REQUEST, 0,
                          "Empty NBG payload");
    }

    viplite_network_slot_t *slot = alloc_network_slot(st);
    if (!slot) {
        return send_error(st->out_fd, req_id, RES_ERR_LIMIT_REACHED, 0,
                          "Maximum loaded network limit reached");
    }

    viplite_driver_t *d = &st->drv;
    memset(slot, 0, sizeof(*slot));
    slot->in_use = true;
    slot->prepared = false;
    slot->id = ++st->next_network_id;
    if (slot->id == 0) {
        slot->id = ++st->next_network_id;
    }

    vip_status_t vstat = d->vip_create_network(nbg_bytes, nbg_len,
                                               VIP_CREATE_NETWORK_FROM_MEMORY,
                                               &slot->handle);
    if (vstat != VIP_SUCCESS || !slot->handle) {
        slot->handle = NULL;
        free_network_slot(d, slot);
        return send_error(st->out_fd, req_id, RES_ERR_VIP_ERROR, vstat,
                          "vip_create_network failed");
    }

    if (d->vip_set_network) {
        if (device_index != 0xFFFFFFFFu) {
            uint32_t dev_idx = device_index;
            vstat = d->vip_set_network(slot->handle, VIP_NETWORK_PROP_SET_DEVICE_INDEX,
                                       &dev_idx);
            if (vstat != VIP_SUCCESS) {
                free_network_slot(d, slot);
                return send_error(st->out_fd, req_id, RES_ERR_VIP_ERROR, vstat,
                                  "vip_set_network(DEVICE_INDEX) failed");
            }
        }
        if (timeout_ms > 0) {
            uint32_t tmo = timeout_ms;
            vstat = d->vip_set_network(slot->handle, VIP_NETWORK_PROP_SET_TIME_OUT,
                                       &tmo);
            if (vstat != VIP_SUCCESS) {
                free_network_slot(d, slot);
                return send_error(st->out_fd, req_id, RES_ERR_VIP_ERROR, vstat,
                                  "vip_set_network(TIME_OUT) failed");
            }
        }
    }

    vstat = d->vip_query_network(slot->handle, VIP_NETWORK_PROP_INPUT_COUNT,
                                 &slot->input_count);
    if (vstat != VIP_SUCCESS) {
        free_network_slot(d, slot);
        return send_error(st->out_fd, req_id, RES_ERR_VIP_ERROR, vstat,
                          "vip_query_network(INPUT_COUNT) failed");
    }

    vstat = d->vip_query_network(slot->handle, VIP_NETWORK_PROP_OUTPUT_COUNT,
                                 &slot->output_count);
    if (vstat != VIP_SUCCESS) {
        free_network_slot(d, slot);
        return send_error(st->out_fd, req_id, RES_ERR_VIP_ERROR, vstat,
                          "vip_query_network(OUTPUT_COUNT) failed");
    }

    if (slot->input_count > VIPLITE_MAX_TENSORS || slot->output_count > VIPLITE_MAX_TENSORS) {
        free_network_slot(d, slot);
        return send_error(st->out_fd, req_id, RES_ERR_LIMIT_REACHED, 0,
                          "Network tensor count exceeds limit (256)");
    }

    char net_name[VIPLITE_NAME_STAGE_SIZE];
    memset(net_name, 0, sizeof(net_name));
    if (d->vip_query_network(slot->handle, VIP_NETWORK_PROP_NETWORK_NAME,
                             net_name) == VIP_SUCCESS) {
        net_name[sizeof(net_name) - 1] = '\0';
        snprintf(slot->name, sizeof(slot->name), "%s", net_name);
    }

    (void)d->vip_query_network(slot->handle, VIP_NETWORK_PROP_MEMORY_POOL_SIZE,
                               &slot->memory_pool_size);

    /* Use zeroed uint32_t so both 1-byte and 4-byte driver writes are stack-safe on LE */
    uint32_t core_cnt = 0;
    if (d->vip_query_network(slot->handle, VIP_NETWORK_PROP_CORE_COUNT,
                             &core_cnt) == VIP_SUCCESS) {
        slot->core_count = core_cnt;
    }

    if (slot->input_count > 0) {
        slot->inputs = (viplite_tensor_t *)calloc(slot->input_count,
                                                  sizeof(viplite_tensor_t));
        if (!slot->inputs) {
            free_network_slot(d, slot);
            return send_error(st->out_fd, req_id, RES_ERR_OUT_OF_MEMORY, 0,
                              "Failed to allocate input tensor metadata");
        }
        for (uint32_t i = 0; i < slot->input_count; i++) {
            vstat = query_and_create_tensor(d, slot->handle, i, false,
                                            &slot->inputs[i]);
            if (vstat != VIP_SUCCESS) {
                free_network_slot(d, slot);
                return send_error(st->out_fd, req_id, RES_ERR_VIP_ERROR, vstat,
                                  "Failed to query/create input buffer");
            }
        }
    }

    if (slot->output_count > 0) {
        slot->outputs = (viplite_tensor_t *)calloc(slot->output_count,
                                                   sizeof(viplite_tensor_t));
        if (!slot->outputs) {
            free_network_slot(d, slot);
            return send_error(st->out_fd, req_id, RES_ERR_OUT_OF_MEMORY, 0,
                              "Failed to allocate output tensor metadata");
        }
        for (uint32_t i = 0; i < slot->output_count; i++) {
            vstat = query_and_create_tensor(d, slot->handle, i, true,
                                            &slot->outputs[i]);
            if (vstat != VIP_SUCCESS) {
                free_network_slot(d, slot);
                return send_error(st->out_fd, req_id, RES_ERR_VIP_ERROR, vstat,
                                  "Failed to query/create output buffer");
            }
        }
    }

    vstat = d->vip_prepare_network(slot->handle);
    if (vstat != VIP_SUCCESS) {
        free_network_slot(d, slot);
        return send_error(st->out_fd, req_id, RES_ERR_VIP_ERROR, vstat,
                          "vip_prepare_network failed");
    }
    slot->prepared = true;

    byte_buf_t b;
    bb_init(&b);
    bb_put_u8(&b, RES_OK);
    bb_put_u32(&b, req_id);
    encode_network_info(&b, slot);
    bool ok = send_response_buf(st->out_fd, req_id, &b);
    bb_free(&b);
    return ok;
}

static bool handle_load_network_memory(worker_state_t *st, uint32_t req_id,
                                       const uint8_t *payload, size_t len) {
    if (len < 12) {
        return send_error(st->out_fd, req_id, RES_ERR_INVALID_REQUEST, 0,
                          "Truncated load_network_memory request");
    }
    uint32_t timeout_ms = read_be32(payload);
    uint32_t device_index = read_be32(payload + 4);
    uint32_t nbg_len = read_be32(payload + 8);
    if ((size_t)nbg_len != len - 12) {
        return send_error(st->out_fd, req_id, RES_ERR_INVALID_REQUEST, 0,
                          "NBG payload length mismatch");
    }
    return load_network_from_bytes(st, req_id, timeout_ms, device_index,
                                   payload + 12, nbg_len);
}

static bool handle_load_network_file(worker_state_t *st, uint32_t req_id,
                                     const uint8_t *payload, size_t len) {
    if (len < 10) {
        return send_error(st->out_fd, req_id, RES_ERR_INVALID_REQUEST, 0,
                          "Truncated load_network_file request");
    }
    uint32_t timeout_ms = read_be32(payload);
    uint32_t device_index = read_be32(payload + 4);
    uint16_t path_len = read_be16(payload + 8);
    if (path_len == 0 || (size_t)path_len != len - 10 || path_len >= PATH_MAX) {
        return send_error(st->out_fd, req_id, RES_ERR_INVALID_REQUEST, 0,
                          "Invalid NBG file path length");
    }

    char path[PATH_MAX];
    memcpy(path, payload + 10, path_len);
    path[path_len] = '\0';
    if (memchr(path, '\0', path_len) != NULL) {
        return send_error(st->out_fd, req_id, RES_ERR_INVALID_REQUEST, 0,
                          "NBG file path contains embedded NUL byte");
    }

    uint8_t ready = ensure_driver_ready(st);
    if (ready != RES_OK) {
        return send_error(st->out_fd, req_id, ready, st->drv.last_init_status,
                          st->drv.last_error);
    }

    /* Open non-blocking so FIFOs or special devices never stall the worker */
    int fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        return send_error(st->out_fd, req_id, RES_ERR_FILE_IO, 0,
                          strerror(errno));
    }

    struct stat fst;
    if (fstat(fd, &fst) != 0) {
        int saved_errno = errno;
        close(fd);
        return send_error(st->out_fd, req_id, RES_ERR_FILE_IO, 0,
                          strerror(saved_errno));
    }

    if (!S_ISREG(fst.st_mode)) {
        close(fd);
        return send_error(st->out_fd, req_id, RES_ERR_FILE_IO, 0,
                          "NBG path is not a regular file");
    }

    if (fst.st_size <= 0 || (uint64_t)fst.st_size > VIPLITE_MAX_FRAME_BYTES) {
        close(fd);
        return send_error(st->out_fd, req_id, RES_ERR_FILE_IO, 0,
                          "Invalid NBG file size");
    }

    uint32_t file_size = (uint32_t)fst.st_size;
    uint8_t *buf = (uint8_t *)malloc(file_size);
    if (!buf) {
        close(fd);
        return send_error(st->out_fd, req_id, RES_ERR_OUT_OF_MEMORY, 0,
                          "Failed to allocate buffer for NBG file");
    }

    int r = read_exact(fd, buf, file_size);
    close(fd);
    if (r != 1) {
        free(buf);
        return send_error(st->out_fd, req_id, RES_ERR_FILE_IO, 0,
                          "Short read on NBG file");
    }

    bool ok = load_network_from_bytes(st, req_id, timeout_ms, device_index,
                                      buf, file_size);
    free(buf);
    return ok;
}

static bool handle_unload_network(worker_state_t *st, uint32_t req_id,
                                  const uint8_t *payload, size_t len) {
    if (len != 4) {
        return send_error(st->out_fd, req_id, RES_ERR_INVALID_REQUEST, 0,
                          "Invalid unload_network request");
    }
    uint32_t network_id = read_be32(payload);
    viplite_network_slot_t *slot = find_network(st, network_id);
    if (!slot) {
        return send_error(st->out_fd, req_id, RES_ERR_NETWORK_NOT_FOUND, 0,
                          "Network not found");
    }

    free_network_slot(&st->drv, slot);

    byte_buf_t b;
    bb_init(&b);
    bb_put_u8(&b, RES_OK);
    bb_put_u32(&b, req_id);
    bool ok = send_response_buf(st->out_fd, req_id, &b);
    bb_free(&b);
    return ok;
}

static bool handle_network_info(worker_state_t *st, uint32_t req_id,
                                const uint8_t *payload, size_t len) {
    if (len != 4) {
        return send_error(st->out_fd, req_id, RES_ERR_INVALID_REQUEST, 0,
                          "Invalid network_info request");
    }
    uint32_t network_id = read_be32(payload);
    viplite_network_slot_t *slot = find_network(st, network_id);
    if (!slot) {
        return send_error(st->out_fd, req_id, RES_ERR_NETWORK_NOT_FOUND, 0,
                          "Network not found");
    }

    byte_buf_t b;
    bb_init(&b);
    bb_put_u8(&b, RES_OK);
    bb_put_u32(&b, req_id);
    encode_network_info(&b, slot);
    bool ok = send_response_buf(st->out_fd, req_id, &b);
    bb_free(&b);
    return ok;
}

static bool handle_infer(worker_state_t *st, uint32_t req_id,
                         const uint8_t *payload, size_t len) {
    if (len < 8) {
        return send_error(st->out_fd, req_id, RES_ERR_INVALID_REQUEST, 0,
                          "Truncated infer request");
    }

    uint32_t network_id = read_be32(payload);
    uint32_t in_count = read_be32(payload + 4);

    viplite_network_slot_t *slot = find_network(st, network_id);
    if (!slot) {
        return send_error(st->out_fd, req_id, RES_ERR_NETWORK_NOT_FOUND, 0,
                          "Network not found");
    }

    if (in_count != slot->input_count) {
        return send_error(st->out_fd, req_id, RES_ERR_INVALID_IN_COUNT, 0,
                          "Input tensor count mismatch");
    }

    /* Pass 1: validate all input slices before mutating device buffers */
    const uint8_t **in_ptrs = NULL;
    uint32_t *in_lens = NULL;
    if (in_count > 0) {
        in_ptrs = (const uint8_t **)calloc(in_count, sizeof(const uint8_t *));
        in_lens = (uint32_t *)calloc(in_count, sizeof(uint32_t));
        if (!in_ptrs || !in_lens) {
            free(in_ptrs);
            free(in_lens);
            return send_error(st->out_fd, req_id, RES_ERR_OUT_OF_MEMORY, 0,
                              "Out of memory");
        }
    }

    size_t offset = 8;
    for (uint32_t i = 0; i < in_count; i++) {
        if (offset + 4 > len) {
            free(in_ptrs);
            free(in_lens);
            return send_error(st->out_fd, req_id, RES_ERR_INVALID_REQUEST, 0,
                              "Truncated input tensor header");
        }
        uint32_t blen = read_be32(payload + offset);
        offset += 4;
        if (blen > len - offset) {
            free(in_ptrs);
            free(in_lens);
            return send_error(st->out_fd, req_id, RES_ERR_INVALID_REQUEST, 0,
                              "Truncated input tensor body");
        }
        if (blen != slot->inputs[i].byte_size) {
            char msg[128];
            snprintf(msg, sizeof(msg),
                     "Input %u size mismatch: expected %u bytes, got %u",
                     i, slot->inputs[i].byte_size, blen);
            free(in_ptrs);
            free(in_lens);
            return send_error(st->out_fd, req_id, RES_ERR_INVALID_IN_SIZE, 0, msg);
        }
        in_ptrs[i] = payload + offset;
        in_lens[i] = blen;
        offset += blen;
    }

    if (offset != len) {
        free(in_ptrs);
        free(in_lens);
        return send_error(st->out_fd, req_id, RES_ERR_INVALID_REQUEST, 0,
                          "Trailing bytes in infer request");
    }

    viplite_driver_t *d = &st->drv;
    vip_status_t vstat = VIP_SUCCESS;

    /* Pass 2: copy, flush BEFORE unmap, and bind inputs */
    for (uint32_t i = 0; i < in_count; i++) {
        vip_buffer_t buf = slot->inputs[i].buffer;
        if (in_lens[i] > 0) {
            void *ptr = d->vip_map_buffer(buf);
            if (!ptr) {
                free(in_ptrs);
                free(in_lens);
                return send_error(st->out_fd, req_id, RES_ERR_VIP_ERROR, -1,
                                  "vip_map_buffer failed on input");
            }
            memcpy(ptr, in_ptrs[i], in_lens[i]);
            if (d->vip_flush_buffer) {
                vstat = d->vip_flush_buffer(buf, VIP_BUFFER_OPER_TYPE_FLUSH);
                if (vstat != VIP_SUCCESS) {
                    (void)d->vip_unmap_buffer(buf);
                    free(in_ptrs);
                    free(in_lens);
                    return send_error(st->out_fd, req_id, RES_ERR_VIP_ERROR, vstat,
                                      "vip_flush_buffer(FLUSH) failed on input");
                }
            }
            (void)d->vip_unmap_buffer(buf);
        } else if (d->vip_flush_buffer) {
            vstat = d->vip_flush_buffer(buf, VIP_BUFFER_OPER_TYPE_FLUSH);
            if (vstat != VIP_SUCCESS) {
                free(in_ptrs);
                free(in_lens);
                return send_error(st->out_fd, req_id, RES_ERR_VIP_ERROR, vstat,
                                  "vip_flush_buffer(FLUSH) failed on input");
            }
        }
        vstat = d->vip_set_input(slot->handle, i, buf);
        if (vstat != VIP_SUCCESS) {
            free(in_ptrs);
            free(in_lens);
            return send_error(st->out_fd, req_id, RES_ERR_VIP_ERROR, vstat,
                              "vip_set_input failed");
        }
    }

    free(in_ptrs);
    free(in_lens);

    /* Bind outputs */
    for (uint32_t i = 0; i < slot->output_count; i++) {
        vstat = d->vip_set_output(slot->handle, i, slot->outputs[i].buffer);
        if (vstat != VIP_SUCCESS) {
            return send_error(st->out_fd, req_id, RES_ERR_VIP_ERROR, vstat,
                              "vip_set_output failed");
        }
    }

    /* Execute inference */
    vstat = d->vip_run_network(slot->handle);
    if (vstat != VIP_SUCCESS) {
        return send_error(st->out_fd, req_id, RES_ERR_VIP_ERROR, vstat,
                          "vip_run_network failed");
    }

    viplite_profiling_buf_t prof;
    memset(&prof, 0, sizeof(prof));
    (void)d->vip_query_network(slot->handle, VIP_NETWORK_PROP_PROFILING, &prof);

    /* Invalidate and read outputs */
    byte_buf_t b;
    bb_init(&b);
    bb_put_u8(&b, RES_OK);
    bb_put_u32(&b, req_id);
    bb_put_u32(&b, prof.v1.inference_time);
    bb_put_u32(&b, prof.v1.total_cycle);
    bb_put_u32(&b, slot->output_count);

    for (uint32_t i = 0; i < slot->output_count; i++) {
        vip_buffer_t buf = slot->outputs[i].buffer;
        uint32_t out_size = slot->outputs[i].byte_size;
        if (d->vip_flush_buffer) {
            vstat = d->vip_flush_buffer(buf, VIP_BUFFER_OPER_TYPE_INVALIDATE);
            if (vstat != VIP_SUCCESS) {
                bb_free(&b);
                return send_error(st->out_fd, req_id, RES_ERR_VIP_ERROR, vstat,
                                  "vip_flush_buffer(INVALIDATE) failed on output");
            }
        }
        bb_put_u32(&b, out_size);
        if (out_size > 0) {
            void *ptr = d->vip_map_buffer(buf);
            if (!ptr) {
                bb_free(&b);
                return send_error(st->out_fd, req_id, RES_ERR_VIP_ERROR, -1,
                                  "vip_map_buffer failed on output");
            }
            bb_put_bytes(&b, ptr, out_size);
            (void)d->vip_unmap_buffer(buf);
        }
    }

    bool ok = send_response_buf(st->out_fd, req_id, &b);
    bb_free(&b);
    return ok;
}

#ifdef __linux__
static int connect_fd_socket(const char *path) {
    if (!path || path[0] == '\0') {
        return -1;
    }
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    if (strlen(path) >= sizeof(addr.sun_path)) {
        return -1;
    }
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", path);

    int sock = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (sock < 0) {
        return -1;
    }

    for (;;) {
        if (connect(sock, (struct sockaddr *)&addr, sizeof(addr)) == 0) {
            return sock;
        }
        if (errno == EINTR && !g_terminate_requested) {
            continue;
        }
        close(sock);
        return -1;
    }
}

static bool recv_dmabuf_fds(int fd_sock,
                            uint32_t expected_req_id,
                            uint32_t expected_fd_count,
                            int *out_fds,
                            size_t *out_fd_count,
                            char *err_msg,
                            size_t err_msg_size) {
    *out_fd_count = 0;
    if (expected_fd_count == 0) {
        return true;
    }
    if (expected_fd_count > VIPLITE_MAX_DMABUF_FDS) {
        snprintf(err_msg, err_msg_size, "DMA-BUF fd count exceeds maximum (%u)",
                 VIPLITE_MAX_DMABUF_FDS);
        return false;
    }

    uint8_t id_buf[4];
    struct iovec iov;
    memset(&iov, 0, sizeof(iov));
    iov.iov_base = id_buf;
    iov.iov_len = sizeof(id_buf);

    union {
        char buf[CMSG_SPACE(VIPLITE_MAX_DMABUF_FDS * sizeof(int))];
        struct cmsghdr align;
    } cmsg_buf;
    memset(&cmsg_buf, 0, sizeof(cmsg_buf));

    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf.buf;
    msg.msg_controllen = sizeof(cmsg_buf.buf);

    ssize_t n;
    for (;;) {
        if (g_terminate_requested) {
            snprintf(err_msg, err_msg_size, "Worker terminating during SCM_RIGHTS recv");
            return false;
        }
        n = recvmsg(fd_sock, &msg, MSG_CMSG_CLOEXEC);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        break;
    }

    if (n <= 0) {
        snprintf(err_msg, err_msg_size, "SCM_RIGHTS recvmsg failed: %s",
                 n == 0 ? "socket closed" : strerror(errno));
        return false;
    }

    size_t received = 0;
    for (struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
         cmsg != NULL;
         cmsg = CMSG_NXTHDR(&msg, cmsg)) {
        if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
            size_t data_len = (size_t)cmsg->cmsg_len - (size_t)CMSG_LEN(0);
            size_t n_fds = data_len / sizeof(int);
            const unsigned char *src = CMSG_DATA(cmsg);
            for (size_t i = 0; i < n_fds; i++) {
                int fd_val = -1;
                memcpy(&fd_val, src + i * sizeof(int), sizeof(int));
                if (received < VIPLITE_MAX_DMABUF_FDS) {
                    out_fds[received++] = fd_val;
                } else if (fd_val >= 0) {
                    close(fd_val);
                }
            }
        }
    }
    *out_fd_count = received;

    if (msg.msg_flags & MSG_CTRUNC) {
        snprintf(err_msg, err_msg_size, "SCM_RIGHTS control message truncated");
        return false;
    }
    if (n != 4) {
        snprintf(err_msg, err_msg_size, "Unexpected SCM_RIGHTS payload length: %zd", n);
        return false;
    }

    uint32_t rx_req_id = read_be32(id_buf);
    if (rx_req_id != expected_req_id) {
        snprintf(err_msg, err_msg_size,
                 "SCM_RIGHTS req_id mismatch: expected %u, got %u",
                 expected_req_id, rx_req_id);
        return false;
    }
    if (received != expected_fd_count) {
        snprintf(err_msg, err_msg_size,
                 "SCM_RIGHTS fd count mismatch: expected %u, got %zu",
                 expected_fd_count, received);
        return false;
    }

    return true;
}

static bool validate_fd_size(int fd, uint32_t requested_size, char *err_msg, size_t err_msg_size) {
    off_t orig = lseek(fd, 0, SEEK_CUR);
    off_t real_sz = lseek(fd, 0, SEEK_END);
    if (real_sz >= 0) {
        if (orig >= 0) {
            (void)lseek(fd, orig, SEEK_SET);
        } else {
            (void)lseek(fd, 0, SEEK_SET);
        }
        if ((uint64_t)requested_size > (uint64_t)real_sz) {
            snprintf(err_msg, err_msg_size,
                     "DMA-BUF requested size %u exceeds fd size %lld",
                     requested_size, (long long)real_sz);
            return false;
        }
    }
    return true;
}

typedef struct {
    uint8_t kind;
    const uint8_t *bytes;
    uint32_t byte_len;
    int fd;
    uint32_t mem_size;
} dmabuf_tensor_desc_t;
#endif

static bool handle_infer_dmabuf(worker_state_t *st, uint32_t req_id,
                                const uint8_t *payload, size_t len) {
#ifndef __linux__
    (void)payload;
    (void)len;
    return send_error(st->out_fd, req_id, RES_ERR_NOT_SUPPORTED, 0,
                      "DMA-BUF inference is only supported on Linux");
#else
    if (len < 12) {
        return send_error(st->out_fd, req_id, RES_ERR_INVALID_REQUEST, 0,
                          "Truncated infer_dmabuf request");
    }

    uint32_t network_id = read_be32(payload);
    uint32_t fd_count = read_be32(payload + 4);
    uint32_t in_count = read_be32(payload + 8);
    size_t offset = 12;

    int rx_fds[VIPLITE_MAX_DMABUF_FDS];
    size_t rx_fd_count = 0;
    for (size_t i = 0; i < VIPLITE_MAX_DMABUF_FDS; i++) {
        rx_fds[i] = -1;
    }

    uint8_t err_code = RES_OK;
    vip_status_t vstat = VIP_SUCCESS;
    char err_msg[200] = {0};

    dmabuf_tensor_desc_t *in_descs = NULL;
    dmabuf_tensor_desc_t *out_descs = NULL;
    vip_buffer_t *tmp_in_bufs = NULL;
    vip_buffer_t *tmp_out_bufs = NULL;
    uint32_t out_count = 0;
    viplite_network_slot_t *slot = NULL;
    viplite_driver_t *d = &st->drv;
    byte_buf_t resp_buf;
    bb_init(&resp_buf);

    /*
     * Drain SCM_RIGHTS message immediately if fd_count > 0 so the Unix socket
     * stays strictly synchronized with the port stream even on validation errors.
     */
    if (fd_count > 0) {
        if (st->fd_sock < 0) {
            err_code = RES_ERR_NOT_SUPPORTED;
            snprintf(err_msg, sizeof(err_msg), "DMA-BUF fd socket is not connected");
            goto cleanup;
        }
        if (!recv_dmabuf_fds(st->fd_sock, req_id, fd_count, rx_fds, &rx_fd_count,
                             err_msg, sizeof(err_msg))) {
            err_code = RES_ERR_DMABUF_FAILED;
            goto cleanup;
        }
    }

    if (!d->loaded || !d->initialized) {
        err_code = RES_ERR_LIBRARY_NOT_FOUND;
        snprintf(err_msg, sizeof(err_msg), "VIPLite driver not initialized");
        goto cleanup;
    }
    if (fd_count > 0 && !d->vip_create_buffer_from_fd) {
        err_code = RES_ERR_NOT_SUPPORTED;
        snprintf(err_msg, sizeof(err_msg),
                 "vip_create_buffer_from_fd is not exported by driver");
        goto cleanup;
    }

    slot = find_network(st, network_id);
    if (!slot) {
        err_code = RES_ERR_NETWORK_NOT_FOUND;
        snprintf(err_msg, sizeof(err_msg), "Network not found");
        goto cleanup;
    }
    if (in_count != slot->input_count) {
        err_code = RES_ERR_INVALID_IN_COUNT;
        snprintf(err_msg, sizeof(err_msg), "Input tensor count mismatch");
        goto cleanup;
    }

    if (in_count > 0) {
        in_descs = (dmabuf_tensor_desc_t *)calloc(in_count, sizeof(dmabuf_tensor_desc_t));
        tmp_in_bufs = (vip_buffer_t *)calloc(in_count, sizeof(vip_buffer_t));
        if (!in_descs || !tmp_in_bufs) {
            err_code = RES_ERR_OUT_OF_MEMORY;
            snprintf(err_msg, sizeof(err_msg), "Out of memory");
            goto cleanup;
        }
    }

    size_t fd_cursor = 0;

    /* Pass 1a: parse and validate all inputs before touching device buffers */
    for (uint32_t i = 0; i < in_count; i++) {
        if (offset + 1 > len) {
            err_code = RES_ERR_INVALID_REQUEST;
            snprintf(err_msg, sizeof(err_msg), "Truncated input descriptor");
            goto cleanup;
        }
        uint8_t kind = payload[offset++];
        in_descs[i].kind = kind;
        in_descs[i].fd = -1;

        if (kind == TENSOR_KIND_BINARY) {
            if (offset + 4 > len) {
                err_code = RES_ERR_INVALID_REQUEST;
                snprintf(err_msg, sizeof(err_msg), "Truncated binary input header");
                goto cleanup;
            }
            uint32_t blen = read_be32(payload + offset);
            offset += 4;
            if (blen > len - offset) {
                err_code = RES_ERR_INVALID_REQUEST;
                snprintf(err_msg, sizeof(err_msg), "Truncated binary input body");
                goto cleanup;
            }
            if (blen != slot->inputs[i].byte_size) {
                err_code = RES_ERR_INVALID_IN_SIZE;
                snprintf(err_msg, sizeof(err_msg),
                         "Input %u size mismatch: expected %u bytes, got %u",
                         i, slot->inputs[i].byte_size, blen);
                goto cleanup;
            }
            in_descs[i].bytes = payload + offset;
            in_descs[i].byte_len = blen;
            offset += blen;
        } else if (kind == TENSOR_KIND_DMABUF) {
            if (offset + 4 > len) {
                err_code = RES_ERR_INVALID_REQUEST;
                snprintf(err_msg, sizeof(err_msg), "Truncated input DMA-BUF descriptor");
                goto cleanup;
            }
            uint32_t mem_sz = read_be32(payload + offset);
            offset += 4;
            if (mem_sz < slot->inputs[i].byte_size) {
                err_code = RES_ERR_INVALID_IN_SIZE;
                snprintf(err_msg, sizeof(err_msg),
                         "Input %u DMA-BUF too small: expected at least %u bytes, got %u",
                         i, slot->inputs[i].byte_size, mem_sz);
                goto cleanup;
            }
            if (fd_cursor >= rx_fd_count || rx_fds[fd_cursor] < 0) {
                err_code = RES_ERR_DMABUF_FAILED;
                snprintf(err_msg, sizeof(err_msg), "Missing SCM_RIGHTS fd for input %u", i);
                goto cleanup;
            }
            int lfd = rx_fds[fd_cursor++];
            if (!validate_fd_size(lfd, mem_sz, err_msg, sizeof(err_msg))) {
                err_code = RES_ERR_INVALID_IN_SIZE;
                goto cleanup;
            }
            in_descs[i].fd = lfd;
            in_descs[i].mem_size = mem_sz;
        } else {
            err_code = RES_ERR_INVALID_REQUEST;
            snprintf(err_msg, sizeof(err_msg), "Unknown input tensor kind %u", kind);
            goto cleanup;
        }
    }

    /* Pass 1b: parse and validate all outputs */
    if (offset + 4 > len) {
        err_code = RES_ERR_INVALID_REQUEST;
        snprintf(err_msg, sizeof(err_msg), "Truncated output descriptor count");
        goto cleanup;
    }
    out_count = read_be32(payload + offset);
    offset += 4;
    if (out_count != slot->output_count) {
        err_code = RES_ERR_INVALID_REQUEST;
        snprintf(err_msg, sizeof(err_msg), "Output tensor count mismatch");
        goto cleanup;
    }

    if (out_count > 0) {
        out_descs = (dmabuf_tensor_desc_t *)calloc(out_count, sizeof(dmabuf_tensor_desc_t));
        tmp_out_bufs = (vip_buffer_t *)calloc(out_count, sizeof(vip_buffer_t));
        if (!out_descs || !tmp_out_bufs) {
            err_code = RES_ERR_OUT_OF_MEMORY;
            snprintf(err_msg, sizeof(err_msg), "Out of memory");
            goto cleanup;
        }
    }

    for (uint32_t i = 0; i < out_count; i++) {
        if (offset + 1 > len) {
            err_code = RES_ERR_INVALID_REQUEST;
            snprintf(err_msg, sizeof(err_msg), "Truncated output descriptor");
            goto cleanup;
        }
        uint8_t kind = payload[offset++];
        out_descs[i].kind = kind;
        out_descs[i].fd = -1;

        if (kind == TENSOR_KIND_BINARY) {
            /* Output will be copied from slot->outputs[i].buffer */
        } else if (kind == TENSOR_KIND_DMABUF) {
            if (offset + 4 > len) {
                err_code = RES_ERR_INVALID_REQUEST;
                snprintf(err_msg, sizeof(err_msg), "Truncated output DMA-BUF descriptor");
                goto cleanup;
            }
            uint32_t mem_sz = read_be32(payload + offset);
            offset += 4;
            if (mem_sz < slot->outputs[i].byte_size) {
                err_code = RES_ERR_INVALID_REQUEST;
                snprintf(err_msg, sizeof(err_msg),
                         "Output %u DMA-BUF too small: expected at least %u bytes, got %u",
                         i, slot->outputs[i].byte_size, mem_sz);
                goto cleanup;
            }
            if (fd_cursor >= rx_fd_count || rx_fds[fd_cursor] < 0) {
                err_code = RES_ERR_DMABUF_FAILED;
                snprintf(err_msg, sizeof(err_msg), "Missing SCM_RIGHTS fd for output %u", i);
                goto cleanup;
            }
            int lfd = rx_fds[fd_cursor++];
            if (!validate_fd_size(lfd, mem_sz, err_msg, sizeof(err_msg))) {
                err_code = RES_ERR_INVALID_REQUEST;
                goto cleanup;
            }
            out_descs[i].fd = lfd;
            out_descs[i].mem_size = mem_sz;
        } else {
            err_code = RES_ERR_INVALID_REQUEST;
            snprintf(err_msg, sizeof(err_msg), "Unknown output tensor kind %u", kind);
            goto cleanup;
        }
    }

    if (offset != len || fd_cursor != rx_fd_count) {
        err_code = RES_ERR_INVALID_REQUEST;
        snprintf(err_msg, sizeof(err_msg), "Malformed infer_dmabuf payload or unused fds");
        goto cleanup;
    }

    /* Pass 2: prepare and bind inputs */
    for (uint32_t i = 0; i < in_count; i++) {
        if (in_descs[i].kind == TENSOR_KIND_BINARY) {
            vip_buffer_t buf = slot->inputs[i].buffer;
            if (in_descs[i].byte_len > 0) {
                void *ptr = d->vip_map_buffer(buf);
                if (!ptr) {
                    err_code = RES_ERR_VIP_ERROR;
                    vstat = -1;
                    snprintf(err_msg, sizeof(err_msg), "vip_map_buffer failed on input");
                    goto cleanup;
                }
                memcpy(ptr, in_descs[i].bytes, in_descs[i].byte_len);
                if (d->vip_flush_buffer) {
                    vstat = d->vip_flush_buffer(buf, VIP_BUFFER_OPER_TYPE_FLUSH);
                    if (vstat != VIP_SUCCESS) {
                        (void)d->vip_unmap_buffer(buf);
                        err_code = RES_ERR_VIP_ERROR;
                        snprintf(err_msg, sizeof(err_msg),
                                 "vip_flush_buffer(FLUSH) failed on binary input");
                        goto cleanup;
                    }
                }
                (void)d->vip_unmap_buffer(buf);
            } else if (d->vip_flush_buffer) {
                vstat = d->vip_flush_buffer(buf, VIP_BUFFER_OPER_TYPE_FLUSH);
                if (vstat != VIP_SUCCESS) {
                    err_code = RES_ERR_VIP_ERROR;
                    snprintf(err_msg, sizeof(err_msg),
                             "vip_flush_buffer(FLUSH) failed on binary input");
                    goto cleanup;
                }
            }
            vstat = d->vip_set_input(slot->handle, i, buf);
            if (vstat != VIP_SUCCESS) {
                err_code = RES_ERR_VIP_ERROR;
                snprintf(err_msg, sizeof(err_msg), "vip_set_input failed");
                goto cleanup;
            }
        } else {
            viplite_buffer_create_params_t params = slot->inputs[i].params;
            vstat = d->vip_create_buffer_from_fd(&params, (uint32_t)in_descs[i].fd,
                                                 in_descs[i].mem_size, &tmp_in_bufs[i]);
            if (vstat != VIP_SUCCESS || !tmp_in_bufs[i]) {
                tmp_in_bufs[i] = NULL;
                err_code = RES_ERR_VIP_ERROR;
                snprintf(err_msg, sizeof(err_msg), "vip_create_buffer_from_fd failed on input");
                goto cleanup;
            }
            if (d->vip_flush_buffer) {
                vstat = d->vip_flush_buffer(tmp_in_bufs[i], VIP_BUFFER_OPER_TYPE_FLUSH);
                if (vstat != VIP_SUCCESS) {
                    err_code = RES_ERR_VIP_ERROR;
                    snprintf(err_msg, sizeof(err_msg),
                             "vip_flush_buffer(FLUSH) failed on input DMA-BUF");
                    goto cleanup;
                }
            }
            vstat = d->vip_set_input(slot->handle, i, tmp_in_bufs[i]);
            if (vstat != VIP_SUCCESS) {
                err_code = RES_ERR_VIP_ERROR;
                snprintf(err_msg, sizeof(err_msg), "vip_set_input failed on DMA-BUF");
                goto cleanup;
            }
        }
    }

    /* Pass 3: bind outputs */
    for (uint32_t i = 0; i < out_count; i++) {
        if (out_descs[i].kind == TENSOR_KIND_BINARY) {
            vstat = d->vip_set_output(slot->handle, i, slot->outputs[i].buffer);
            if (vstat != VIP_SUCCESS) {
                err_code = RES_ERR_VIP_ERROR;
                snprintf(err_msg, sizeof(err_msg), "vip_set_output failed");
                goto cleanup;
            }
        } else {
            viplite_buffer_create_params_t params = slot->outputs[i].params;
            vstat = d->vip_create_buffer_from_fd(&params, (uint32_t)out_descs[i].fd,
                                                 out_descs[i].mem_size, &tmp_out_bufs[i]);
            if (vstat != VIP_SUCCESS || !tmp_out_bufs[i]) {
                tmp_out_bufs[i] = NULL;
                err_code = RES_ERR_VIP_ERROR;
                snprintf(err_msg, sizeof(err_msg), "vip_create_buffer_from_fd failed on output");
                goto cleanup;
            }
            vstat = d->vip_set_output(slot->handle, i, tmp_out_bufs[i]);
            if (vstat != VIP_SUCCESS) {
                err_code = RES_ERR_VIP_ERROR;
                snprintf(err_msg, sizeof(err_msg), "vip_set_output failed on DMA-BUF");
                goto cleanup;
            }
        }
    }

    /* Execute inference */
    vstat = d->vip_run_network(slot->handle);
    if (vstat != VIP_SUCCESS) {
        err_code = RES_ERR_VIP_ERROR;
        snprintf(err_msg, sizeof(err_msg), "vip_run_network failed on DMA-BUF");
        goto cleanup;
    }

    viplite_profiling_buf_t prof;
    memset(&prof, 0, sizeof(prof));
    (void)d->vip_query_network(slot->handle, VIP_NETWORK_PROP_PROFILING, &prof);

    /* Invalidate outputs and encode response */
    bb_put_u8(&resp_buf, RES_OK);
    bb_put_u32(&resp_buf, req_id);
    bb_put_u32(&resp_buf, prof.v1.inference_time);
    bb_put_u32(&resp_buf, prof.v1.total_cycle);
    bb_put_u32(&resp_buf, out_count);

    for (uint32_t i = 0; i < out_count; i++) {
        if (out_descs[i].kind == TENSOR_KIND_BINARY) {
            vip_buffer_t buf = slot->outputs[i].buffer;
            uint32_t out_size = slot->outputs[i].byte_size;
            if (d->vip_flush_buffer) {
                vstat = d->vip_flush_buffer(buf, VIP_BUFFER_OPER_TYPE_INVALIDATE);
                if (vstat != VIP_SUCCESS) {
                    err_code = RES_ERR_VIP_ERROR;
                    snprintf(err_msg, sizeof(err_msg),
                             "vip_flush_buffer(INVALIDATE) failed on binary output");
                    goto cleanup;
                }
            }
            bb_put_u8(&resp_buf, TENSOR_KIND_BINARY);
            bb_put_u32(&resp_buf, out_size);
            if (out_size > 0) {
                void *ptr = d->vip_map_buffer(buf);
                if (!ptr) {
                    err_code = RES_ERR_VIP_ERROR;
                    vstat = -1;
                    snprintf(err_msg, sizeof(err_msg), "vip_map_buffer failed on output");
                    goto cleanup;
                }
                bb_put_bytes(&resp_buf, ptr, out_size);
                (void)d->vip_unmap_buffer(buf);
            }
        } else {
            if (d->vip_flush_buffer) {
                vstat = d->vip_flush_buffer(tmp_out_bufs[i], VIP_BUFFER_OPER_TYPE_INVALIDATE);
                if (vstat != VIP_SUCCESS) {
                    err_code = RES_ERR_VIP_ERROR;
                    snprintf(err_msg, sizeof(err_msg),
                             "vip_flush_buffer(INVALIDATE) failed on output DMA-BUF");
                    goto cleanup;
                }
            }
            bb_put_u8(&resp_buf, TENSOR_KIND_DMABUF);
        }
    }

cleanup:
    /* Rebind persistent network buffers before destroying temporary DMA-BUF wrappers */
    if (slot && tmp_in_bufs) {
        for (uint32_t i = 0; i < in_count; i++) {
            if (tmp_in_bufs[i]) {
                (void)d->vip_set_input(slot->handle, i, slot->inputs[i].buffer);
                (void)d->vip_destroy_buffer(tmp_in_bufs[i]);
            }
        }
    }
    if (slot && tmp_out_bufs) {
        for (uint32_t i = 0; i < out_count; i++) {
            if (tmp_out_bufs[i]) {
                (void)d->vip_set_output(slot->handle, i, slot->outputs[i].buffer);
                (void)d->vip_destroy_buffer(tmp_out_bufs[i]);
            }
        }
    }
    for (size_t i = 0; i < rx_fd_count; i++) {
        if (rx_fds[i] >= 0) {
            close(rx_fds[i]);
        }
    }
    free(in_descs);
    free(out_descs);
    free(tmp_in_bufs);
    free(tmp_out_bufs);

    if (err_code != RES_OK) {
        bb_free(&resp_buf);
        return send_error(st->out_fd, req_id, err_code, vstat, err_msg);
    }

    bool ok = send_response_buf(st->out_fd, req_id, &resp_buf);
    bb_free(&resp_buf);
    return ok;
#endif
}

/* ========================================================================= */
/* Entry point & main event loop                                             */
/* ========================================================================= */

int main(int argc, char **argv) {
    bool verbose = false;
    worker_state_t st;
    memset(&st, 0, sizeof(st));
    st.fd_sock = -1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--library-path") == 0 && i + 1 < argc) {
            snprintf(st.configured_lib_path, sizeof(st.configured_lib_path),
                     "%s", argv[++i]);
        } else if (strcmp(argv[i], "--fd-socket") == 0 && i + 1 < argc) {
            snprintf(st.fd_socket_path, sizeof(st.fd_socket_path),
                     "%s", argv[++i]);
        } else if (strcmp(argv[i], "--verbose") == 0) {
            verbose = true;
        }
    }

    /* Ignore SIGPIPE and handle SIGTERM/SIGINT cleanly */
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_terminate_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    (void)sigaction(SIGTERM, &sa, NULL);
    (void)sigaction(SIGINT, &sa, NULL);

#ifdef __linux__
    /* Ensure worker terminates automatically if parent BEAM process dies */
    (void)prctl(PR_SET_PDEATHSIG, SIGTERM);
#endif

    /*
     * Isolate the binary RPC output stream from STDOUT_FILENO immediately so
     * any printf() calls made inside closed-source vendor libraries cannot
     * corrupt {:packet, 4} framing. Abort startup if redirection fails.
     */
    st.in_fd = STDIN_FILENO;
    st.out_fd = dup(STDOUT_FILENO);
    if (st.out_fd < 0) {
        return 1;
    }
    (void)fcntl(st.out_fd, F_SETFD, FD_CLOEXEC);

    bool stdout_redirected = false;
    if (verbose && dup2(STDERR_FILENO, STDOUT_FILENO) >= 0) {
        stdout_redirected = true;
    }
    if (!stdout_redirected) {
        int devnull = open("/dev/null", O_WRONLY | O_CLOEXEC);
        if (devnull >= 0) {
            if (dup2(devnull, STDOUT_FILENO) >= 0) {
                stdout_redirected = true;
            }
            close(devnull);
        }
    }
    if (!stdout_redirected) {
        close(st.out_fd);
        return 1;
    }
    setvbuf(stdout, NULL, _IONBF, 0);

#ifdef __linux__
    if (st.fd_socket_path[0] != '\0') {
        st.fd_sock = connect_fd_socket(st.fd_socket_path);
    }
#endif

    uint8_t *req_buf = NULL;
    size_t req_cap = 0;

    while (!g_terminate_requested) {
        uint8_t len_hdr[4];
        int r = read_exact(st.in_fd, len_hdr, sizeof(len_hdr));
        if (r <= 0) {
            break;
        }

        uint32_t frame_len = read_be32(len_hdr);
        if (frame_len < 5 || frame_len > VIPLITE_MAX_FRAME_BYTES) {
            break;
        }

        if (frame_len > req_cap) {
            uint8_t *next = (uint8_t *)realloc(req_buf, frame_len);
            if (!next) {
                break;
            }
            req_buf = next;
            req_cap = frame_len;
        }

        r = read_exact(st.in_fd, req_buf, frame_len);
        if (r <= 0) {
            break;
        }

        uint8_t op = req_buf[0];
        uint32_t req_id = read_be32(req_buf + 1);
        const uint8_t *payload = req_buf + 5;
        size_t payload_len = (size_t)frame_len - 5;

        bool cont = true;
        switch (op) {
            case OP_PING:
                cont = handle_ping(&st, req_id);
                break;
            case OP_DRIVER_INFO:
                cont = handle_driver_info(&st, req_id);
                break;
            case OP_LOAD_NETWORK_MEMORY:
                cont = handle_load_network_memory(&st, req_id, payload, payload_len);
                break;
            case OP_LOAD_NETWORK_FILE:
                cont = handle_load_network_file(&st, req_id, payload, payload_len);
                break;
            case OP_UNLOAD_NETWORK:
                cont = handle_unload_network(&st, req_id, payload, payload_len);
                break;
            case OP_INFER:
                cont = handle_infer(&st, req_id, payload, payload_len);
                break;
            case OP_INFER_DMABUF:
                cont = handle_infer_dmabuf(&st, req_id, payload, payload_len);
                break;
            case OP_NETWORK_INFO:
                cont = handle_network_info(&st, req_id, payload, payload_len);
                break;
            case OP_SHUTDOWN: {
                shutdown_driver(&st);
                byte_buf_t b;
                bb_init(&b);
                bb_put_u8(&b, RES_OK);
                bb_put_u32(&b, req_id);
                if (!b.oom) {
                    (void)send_frame(st.out_fd, b.data, b.len);
                }
                bb_free(&b);
                cont = false;
                break;
            }
            default:
                cont = send_error(st.out_fd, req_id, RES_ERR_UNKNOWN_OP, 0,
                                  "Unknown opcode");
                break;
        }

        /* Release large request buffers so loading big NBG models does not pin RSS */
        if (req_cap > VIPLITE_REQ_BUF_SHRINK_THRESHOLD) {
            free(req_buf);
            req_buf = NULL;
            req_cap = 0;
        }

        if (!cont) {
            break;
        }
    }

    free(req_buf);
    shutdown_driver(&st);
    if (st.fd_sock >= 0) {
        close(st.fd_sock);
    }
    close(st.out_fd);
    return 0;
}
