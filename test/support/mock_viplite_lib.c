/*
 * mock_viplite_lib.c - Test-only mock shared library implementing the exact
 * verified VIPLite 2.0 C ABI for end-to-end viplite_port integration tests.
 *
 * Copyright (c) 2026 Haruno Haru
 * Licensed under the MIT License.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void *vip_network;
typedef void *vip_buffer;
typedef int32_t vip_status_e;
typedef uint32_t vip_enum;

typedef struct {
    uint32_t num_of_dims;
    uint32_t sizes[6];
    vip_enum data_format;
    vip_enum quant_format;
    union {
        struct {
            int32_t fixed_point_pos;
        } dfp;
        struct {
            float scale;
            int32_t zero_point;
        } affine;
    } quant_data;
    vip_enum memory_type;
} mock_buffer_params_t;

_Static_assert(sizeof(mock_buffer_params_t) == 48, "48-byte VIPLite params ABI");

typedef struct {
    uint32_t size;
    uint8_t *data;
    int flush_count;
    int invalidate_count;
    int from_fd;
} mock_buf_t;

typedef struct {
    int prepared;
    uint32_t timeout_ms;
    uint32_t device_index;
    mock_buf_t *in_buf;
    mock_buf_t *out_buf;
} mock_net_t;

static int g_initialized = 0;

uint32_t vip_get_version(void) {
    return 0x00020003u;
}

vip_status_e vip_init(void) {
    /* Deliberately emit stdout banner like real vendor libVIPhal.so to test RPC isolation */
    printf("VIPLite driver software version 2.0.3.2-MOCK\n");
    fflush(stdout);
    g_initialized = 1;
    return 0;
}

vip_status_e vip_destroy(void) {
    g_initialized = 0;
    return 0;
}

vip_status_e vip_query_hardware(vip_enum prop, uint32_t size, void *value) {
    if (!g_initialized || !value) {
        return -3;
    }
    if (prop == 0 && size >= 4) {
        *(uint32_t *)value = 0x1000003Bu;
        return 0;
    }
    if (prop == 1 && size >= 4) {
        *(uint32_t *)value = 1u;
        return 0;
    }
    if (prop == 2 && size >= 4) {
        *(uint32_t *)value = 1u;
        return 0;
    }
    return -3;
}

vip_status_e vip_create_network(const void *data, uint32_t size, vip_enum type, vip_network *net) {
    if (!g_initialized || !data || !net || type != 2u || size < 4) {
        return -3;
    }
    const uint8_t *bytes = (const uint8_t *)data;
    if (memcmp(bytes, "VPMN", 4) != 0) {
        return -10; /* VIP_ERROR_NETWORK_INCOMPATIBLE */
    }
    mock_net_t *m = (mock_net_t *)calloc(1, sizeof(mock_net_t));
    if (!m) {
        return -5;
    }
    *net = m;
    return 0;
}

vip_status_e vip_set_network(vip_network net, vip_enum prop, void *value) {
    if (!net || !value) {
        return -3;
    }
    mock_net_t *m = (mock_net_t *)net;
    if (prop == 0x42) {
        m->device_index = *(uint32_t *)value;
        return 0;
    }
    if (prop == 0x44) {
        m->timeout_ms = *(uint32_t *)value;
        return 0;
    }
    return -3;
}

vip_status_e vip_query_network(vip_network net, vip_enum prop, void *value) {
    if (!net || !value) {
        return -3;
    }
    switch (prop) {
        case 1: /* INPUT_COUNT */
            *(uint32_t *)value = 1u;
            return 0;
        case 2: /* OUTPUT_COUNT */
            *(uint32_t *)value = 1u;
            return 0;
        case 3: /* NETWORK_NAME */
            memset(value, 0, 64);
            memcpy(value, "mock_conv_fp16", 14);
            return 0;
        case 6: /* MEMORY_POOL_SIZE */
            *(uint32_t *)value = 4096u;
            return 0;
        case 7: { /* PROFILING */
            uint32_t *prof = (uint32_t *)value;
            prof[0] = 24u;
            prof[1] = 7635u;
            return 0;
        }
        case 8: /* CORE_COUNT (1 byte) */
            *(uint8_t *)value = 1u;
            return 0;
        default:
            return -3;
    }
}

vip_status_e vip_query_input(vip_network net, uint32_t idx, vip_enum prop, void *value) {
    if (!net || idx != 0 || !value) {
        return -3;
    }
    switch (prop) {
        case 0: *(uint32_t *)value = 2u; return 0; /* AFFINE */
        case 1: *(uint32_t *)value = 4u; return 0;
        case 2: {
            uint32_t *d = (uint32_t *)value;
            d[0] = 4; d[1] = 2; d[2] = 1; d[3] = 1;
            return 0;
        }
        case 3: *(uint32_t *)value = 2u; return 0; /* UINT8 */
        case 5: *(float *)value = 0.0039215688f; return 0;
        case 6: *(int32_t *)value = 0; return 0;
        case 7: strcpy((char *)value, "input_0"); return 0;
        default: return -3;
    }
}

vip_status_e vip_query_output(vip_network net, uint32_t idx, vip_enum prop, void *value) {
    if (!net || idx != 0 || !value) {
        return -3;
    }
    switch (prop) {
        case 0: *(uint32_t *)value = 1u; return 0; /* DFP */
        case 1: *(uint32_t *)value = 2u; return 0;
        case 2: {
            uint32_t *d = (uint32_t *)value;
            d[0] = 8; d[1] = 1;
            return 0;
        }
        case 3: *(uint32_t *)value = 3u; return 0; /* INT8 */
        case 4: *(int32_t *)value = 4; return 0;
        case 7: strcpy((char *)value, "output_0"); return 0;
        default: return -3;
    }
}

vip_status_e vip_create_buffer(mock_buffer_params_t *params, uint32_t param_size, vip_buffer *buf) {
    if (!params || param_size != 48u || !buf) {
        return -3;
    }
    uint32_t elem_bytes = (params->data_format == 1u) ? 2u : 1u;
    uint32_t total = elem_bytes;
    for (uint32_t i = 0; i < params->num_of_dims; i++) {
        total *= params->sizes[i];
    }
    mock_buf_t *b = (mock_buf_t *)calloc(1, sizeof(mock_buf_t));
    if (!b) {
        return -5;
    }
    b->size = total;
    b->data = (uint8_t *)calloc(1, total > 0 ? total : 1);
    if (!b->data) {
        free(b);
        return -5;
    }
    *buf = b;
    return 0;
}

vip_status_e vip_create_buffer_from_fd(mock_buffer_params_t *params, uint32_t fd,
                                       uint32_t mem_size, vip_buffer *buf) {
    (void)fd;
    if (!params || !buf || mem_size == 0) {
        return -3;
    }
    vip_status_e st = vip_create_buffer(params, sizeof(*params), buf);
    if (st == 0) {
        ((mock_buf_t *)(*buf))->from_fd = 1;
    }
    return st;
}

uint32_t vip_get_buffer_size(vip_buffer buf) {
    return buf ? ((mock_buf_t *)buf)->size : 0u;
}

void *vip_map_buffer(vip_buffer buf) {
    return buf ? ((mock_buf_t *)buf)->data : NULL;
}

vip_status_e vip_unmap_buffer(vip_buffer buf) {
    return buf ? 0 : -3;
}

vip_status_e vip_flush_buffer(vip_buffer buf, vip_enum type) {
    if (!buf) {
        return -3;
    }
    mock_buf_t *b = (mock_buf_t *)buf;
    if (type == 1u) {
        b->flush_count++;
        return 0;
    }
    if (type == 2u) {
        b->invalidate_count++;
        return 0;
    }
    return -11;
}

vip_status_e vip_prepare_network(vip_network net) {
    if (!net) {
        return -7;
    }
    ((mock_net_t *)net)->prepared = 1;
    return 0;
}

vip_status_e vip_set_input(vip_network net, uint32_t idx, vip_buffer buf) {
    if (!net || idx != 0 || !buf) {
        return -3;
    }
    ((mock_net_t *)net)->in_buf = (mock_buf_t *)buf;
    return 0;
}

vip_status_e vip_set_output(vip_network net, uint32_t idx, vip_buffer buf) {
    if (!net || idx != 0 || !buf) {
        return -3;
    }
    ((mock_net_t *)net)->out_buf = (mock_buf_t *)buf;
    return 0;
}

vip_status_e vip_run_network(vip_network net) {
    mock_net_t *m = (mock_net_t *)net;
    if (!m || !m->prepared || !m->in_buf || !m->out_buf) {
        return -7;
    }
    /* Verify flush_buffer(FLUSH) was called on input before execution */
    if (m->in_buf->flush_count <= 0) {
        return -1;
    }
    /* Emit stdout noise during inference to verify RPC stream stays clean */
    printf("mock vip_run_network executed\n");
    fflush(stdout);

    uint32_t n = m->in_buf->size < m->out_buf->size ? m->in_buf->size : m->out_buf->size;
    for (uint32_t i = 0; i < n; i++) {
        m->out_buf->data[i] = (uint8_t)(m->in_buf->data[i] ^ 0x5Au);
    }
    return 0;
}

vip_status_e vip_finish_network(vip_network net) {
    return net ? 0 : -7;
}

vip_status_e vip_destroy_network(vip_network net) {
    free(net);
    return 0;
}

vip_status_e vip_destroy_buffer(vip_buffer buf) {
    mock_buf_t *b = (mock_buf_t *)buf;
    if (b) {
        free(b->data);
        free(b);
    }
    return 0;
}
