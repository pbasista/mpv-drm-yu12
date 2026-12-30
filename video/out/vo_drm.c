/*
 * This file is part of mpv.
 *
 * mpv is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * mpv is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with mpv.  If not, see <http://www.gnu.org/licenses/>.
 */

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) && defined(__ARM_NEON) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#include <arm_neon.h>
#endif

#include <drm_fourcc.h>

#include "common/msg.h"
#include "drm_atomic.h"
#include "drm_common.h"
#include "osdep/endian.h"
#include "osdep/threads.h"
#include "osdep/timer.h"
#include "sub/draw_bmp.h"
#include "sub/osd.h"
#include "video/fmt-conversion.h"
#include "video/mp_image.h"
#include "video/out/present_sync.h"
#include "video/sws_utils.h"
#include "vo.h"

enum { PREFETCH_COUNT = 2, OSD_RECTS = 16 };

// 0 means no ENOSPC, 1 means retry on the next OSD flip, and higher values
// count down on completed flips without OSD planes.
enum { OSD_RETRY_READY = 1 };

enum copy_state {
    COPY_FREE,
    COPY_PENDING,
    COPY_RUNNING,
    COPY_READY,
};

struct copy_job {
    enum copy_state state;
    uint64_t frame_id;
    int buf_idx;
    struct mp_image *src;
    struct mp_image dst;
};

struct copy_queue {
    mp_thread thread;
    mp_mutex lock;
    mp_cond wakeup;
    bool stop;
    struct copy_job jobs[PREFETCH_COUNT];
};

struct video_layout {
    struct mp_rect src, dst;
    struct mp_osd_res osd;
    struct mp_image_params target;
};

struct osd_layout {
    struct mp_rect rects[DRM_OSD_PLANES];
    int count;
};

struct osd_scanout {
    struct osd_layout layout;
    struct framebuffer *fbs[DRM_OSD_PLANES];
    unsigned int ar12_mask;
};

struct osd_buffer {
    struct framebuffer *fb;
    uint32_t format;
    // The regions written last time, in framebuffer rather than display
    // coordinates. Everywhere else is still transparent.
    struct mp_rect rects[OSD_RECTS];
    int num_rects;
};

struct osd_compositor {
    struct mp_draw_sub_cache *cache;
    struct mp_image *image;
    int64_t change_id;
    struct mp_rect rects[OSD_RECTS];
    int num_rects;
};

struct async_osd_buffer {
    struct osd_buffer buffer;
    // In display coordinates. A nonempty bounds is the last written crop;
    // damage is accumulated in that crop until the buffer can be written again.
    struct mp_rect bounds, damage;
};

struct osd_slot {
    atomic_int refs;
    struct osd_scanout scanout;
    uint64_t epoch;
    int64_t change_id;
    bool failed;
};

struct osd_job {
    struct mp_osd_res res;
    uint64_t epoch;
    uint64_t generation;
    unsigned int ar12_mask;
    bool split;
    bool startup;
};

struct osd_worker {
    struct vo *vo;
    void *fb_ctx;
    mp_thread thread;
    mp_mutex lock;
    mp_cond wakeup;
    bool stop;
    bool pending;
    bool startup_waiting;
    struct osd_job job;
    struct osd_slot *ready;
    uint64_t ready_generation;
    struct osd_compositor compositor;
    struct sub_bitmap_list *previous;
    unsigned int ar12_failed;
    // Need room for all queued flips, the VO's latest result, a freshly
    // published result, the next output under construction, and an opt-in
    // scanout lease that may outlive its flip.
    int num_slots;
    struct osd_slot slots[VO_MAX_SWAPCHAIN_DEPTH + 5];
    struct async_osd_buffer buffers[DRM_OSD_PLANES][VO_MAX_SWAPCHAIN_DEPTH + 5];
};

// Queued and scanned-out frames retain the immutable atlas independently of
// the current photo, with their own source rectangles.
struct photo_atlas {
    unsigned int refs;
    struct framebuffer *fb;
    bool aligned_only;
};

struct photo_crop {
    uint32_t x, y; // 16.16
    int w, h;
};

struct photo_pan {
    int64_t anchor_ns, elapsed_ms, interval_ms;
    bool enabled, reverse, held;
};

struct drm_frame {
    int64_t swap;           // the swap that queued the frame
    struct framebuffer *video;
    struct photo_atlas *photo;
    struct photo_crop crop;
    bool photo_software_osd;
    struct osd_scanout overlay;
    struct osd_slot *osd_slot;
    // Keep the existing VO snapshot until KMS accepts the flip, and keep the
    // OSD list if rendered inline. This permits write-only software fallback.
    struct mp_image *soft_input;
    struct sub_bitmap_list *soft_osd;
    struct video_layout soft_layout;
};

enum {
    SCANOUT_IDLE,
    SCANOUT_REQUESTED,
    SCANOUT_READY,
    SCANOUT_REVOKED,
    SCANOUT_STATE_MASK = 3,
    SCANOUT_MAGIC = 0x314d5244,
};

// MPV_DRM_SCANOUT_V1: sixteen little-endian atomic words. The upper 30 bits
// of state identify the client's request; only the client may advance the ticket.
struct scanout_v1 {
    _Atomic uint32_t state, magic, fb, width, height, count;
    struct {
        _Atomic uint32_t fb, x, y, width, height;
    } bands[DRM_OSD_PLANES];
};
_Static_assert(sizeof(struct scanout_v1) == 64, "invalid scanout V1 layout");

struct scanout_lease {
    struct scanout_v1 *shared;
    bool configured;
    uint32_t ready_state;
    struct framebuffer *video;
    struct osd_scanout overlay;
    struct osd_slot *osd_slot;
    // Unused by playback until it replaces the pinned primary in the pool.
    // Once detached, the pinned primary takes over this role on release.
    struct framebuffer *spare;
};

struct priv {
    struct drm_frame fb_queue[VO_MAX_SWAPCHAIN_DEPTH + 1];
    unsigned int fb_queue_len;
    struct scanout_lease scanout;
    bool flip_pending;
    struct photo_atlas *photo;
    struct photo_crop photo_crop;
    struct photo_pan photo_pan;
    bool photo_visible;
    int64_t photo_vsync_ns, photo_step_ns, photo_retry_ns;

    uint32_t drm_format;
    enum mp_imgfmt imgfmt;
    struct mp_image_params target_params;
    drmModeAtomicReqPtr flip_request;

    struct mp_image *cur_frame;
    struct osd_compositor osd_rendered;
    struct osd_worker *osd_worker;
    struct osd_slot *osd_latest;
    uint64_t osd_epoch;
    uint64_t osd_requested_generation;
    uint64_t osd_accepted_generation;
    uint64_t startup_osd_frame;
    bool drew_video;
    bool osd_async_live;
    bool osd_requested;
    bool osd_async_failed;
    unsigned int osd_ar12_mask;
    int osd_enospc_retry;

    struct mp_osd_res display_osd;
    struct osd_buffer osd_bufs[DRM_OSD_PLANES][VO_MAX_SWAPCHAIN_DEPTH + 2];
    struct osd_scanout uploaded_osd;
    int64_t upload_id;
    struct osd_scanout submitted_osd;
    struct {
        int video_w, video_h;
        struct osd_layout layout;
    } rejected;
    int64_t native_osd_id;

    struct mp_rect src;
    struct mp_rect dst;
    struct mp_osd_res osd;
    struct mp_sws_context *sws;

    struct framebuffer **bufs;
    int front_buf;
    int buf_count;
    int buf_limit;
    struct copy_queue *copy;
    int64_t prefetch_interval;
};

static MP_THREAD_VOID copy_thread(void *ptr)
{
    struct copy_queue *q = ptr;
    mp_thread_set_name("vo/drm-copy");
    // Keep the high-rate framebuffer copies on a consistent allowed CPU.
    // Other threads remain free to run on the other allowed cores.
    const char *hint = getenv("MPV_DRM_SCANOUT_CPU");
    if (hint && *hint) {
        char *end;
        long cpu = strtol(hint, &end, 10);
        cpu_set_t mask;
        if (!*end && cpu >= 0 && cpu < CPU_SETSIZE &&
            !sched_getaffinity(0, sizeof(mask), &mask) && CPU_ISSET(cpu, &mask))
        {
            CPU_ZERO(&mask);
            CPU_SET(cpu, &mask);
            // Best effort: a sandbox may restrict affinity changes.
            sched_setaffinity(0, sizeof(mask), &mask);
        }
    }
    mp_mutex_lock(&q->lock);
    while (!q->stop) {
        struct copy_job *next = NULL;
        for (int n = 0; n < PREFETCH_COUNT; n++) {
            struct copy_job *j = &q->jobs[n];
            if (j->state == COPY_PENDING && (!next || j->frame_id < next->frame_id))
                next = j;
        }
        if (!next) {
            mp_cond_wait(&q->wakeup, &q->lock);
            continue;
        }

        next->state = COPY_RUNNING;
        mp_mutex_unlock(&q->lock);
        mp_image_copy(&next->dst, next->src);
        mp_image_unrefp(&next->src);
        mp_mutex_lock(&q->lock);
        next->state = COPY_READY;
        mp_cond_broadcast(&q->wakeup);
    }
    mp_mutex_unlock(&q->lock);
    MP_THREAD_RETURN();
}

static struct copy_queue *create_copy_queue(struct vo *vo)
{
    struct copy_queue *q = talloc_zero(vo->priv, struct copy_queue);
    mp_mutex_init(&q->lock);
    mp_cond_init(&q->wakeup);
    if (!mp_thread_create(&q->thread, copy_thread, q))
        return q;

    MP_VERBOSE(vo, "Cannot start DRM lookahead copy thread; copying inline\n");
    mp_cond_destroy(&q->wakeup);
    mp_mutex_destroy(&q->lock);
    talloc_free(q);
    return NULL;
}

static void clear_job(struct copy_job *j)
{
    mp_image_unrefp(&j->src);
    j->state = COPY_FREE;
}

static void flush_copy_queue(struct copy_queue *q)
{
    if (!q)
        return;

    mp_mutex_lock(&q->lock);
    for (int n = 0; n < PREFETCH_COUNT; n++) {
        struct copy_job *j = &q->jobs[n];
        if (j->state != COPY_RUNNING)
            clear_job(j);
    }
    for (int n = 0; n < PREFETCH_COUNT; n++) {
        struct copy_job *j = &q->jobs[n];
        if (j->state == COPY_FREE)
            continue;
        while (j->state == COPY_RUNNING)
            mp_cond_wait(&q->wakeup, &q->lock);
        clear_job(j);
    }
    mp_mutex_unlock(&q->lock);
}

static void destroy_copy_queue(struct copy_queue *q)
{
    if (!q)
        return;

    mp_mutex_lock(&q->lock);
    q->stop = true;
    mp_cond_signal(&q->wakeup);
    mp_mutex_unlock(&q->lock);
    mp_thread_join(q->thread);
    for (int n = 0; n < PREFETCH_COUNT; n++)
        clear_job(&q->jobs[n]);
    mp_cond_destroy(&q->wakeup);
    mp_mutex_destroy(&q->lock);
    talloc_free(q);
}

static struct osd_slot *ref_osd_slot(struct osd_slot *slot)
{
    if (slot)
        atomic_fetch_add_explicit(&slot->refs, 1, memory_order_relaxed);
    return slot;
}

static void unref_osd_slot(struct osd_slot **slot)
{
    if (*slot)
        atomic_fetch_sub_explicit(&(*slot)->refs, 1, memory_order_release);
    *slot = NULL;
}

static struct photo_atlas *ref_photo(struct photo_atlas *photo)
{
    if (photo)
        photo->refs++;
    return photo;
}

static void unref_photo(struct photo_atlas **photo)
{
    if (*photo && !--(*photo)->refs)
        talloc_free(*photo);
    *photo = NULL;
}

static uint32_t scanout_le32(uint32_t word)
{
    return MP_SELECT_LE_BE(word, __builtin_bswap32(word));
}

static void release_scanout(struct scanout_lease *s)
{
    if (!s->video)
        return;
    if (!s->spare)
        s->spare = s->video;
    s->video = NULL;
    s->overlay.layout.count = 0;
    unref_osd_slot(&s->osd_slot);
}

static uint32_t reap_scanout(struct scanout_lease *s)
{
    uint32_t state = atomic_load_explicit(&s->shared->state, memory_order_acquire);
    if (state != s->ready_state)
        release_scanout(s);
    return state;
}

static void revoke_scanout(struct vo_drm_state *drm)
{
    struct priv *p = drm->vo->priv;
    struct scanout_lease *s = &p->scanout;
    if (!s->shared)
        return;

    atomic_fetch_or_explicit(&s->shared->state, scanout_le32(SCANOUT_REVOKED),
                             memory_order_acq_rel);
    release_scanout(s);
}

static void init_scanout(struct vo *vo)
{
    struct priv *p = vo->priv;
    const char *path = getenv("MPV_DRM_SCANOUT_V1");
    if (p->drm_format != DRM_FORMAT_YUV420 || !path || path[0] != '/')
        return;

    int fd = open(path, O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0)
        return;
    struct stat st;
    struct scanout_v1 *shared = MAP_FAILED;
    if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_uid == geteuid() &&
        (st.st_mode & 07777) == 0600 && st.st_size == sizeof(*shared))
    {
        shared = mmap(NULL, sizeof(*shared), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    }
    close(fd);
    if (shared == MAP_FAILED)
        return;
    if (!atomic_is_lock_free(&shared->state)) {
        munmap(shared, sizeof(*shared));
        return;
    }

    p->scanout.shared = shared;
    vo->drm->revoke_scanout = revoke_scanout;
    revoke_scanout(vo->drm);
    atomic_store_explicit(&shared->magic, scanout_le32(SCANOUT_MAGIC),
                          memory_order_release);
}

static void uninit_scanout(struct vo *vo)
{
    struct priv *p = vo->priv;
    struct scanout_lease *s = &p->scanout;
    if (!s->shared)
        return;

    revoke_scanout(vo->drm);
    vo->drm->revoke_scanout = NULL;
    munmap(s->shared, sizeof(*s->shared));
    s->shared = NULL;
}

static void leave_async_osd(struct priv *p)
{
    p->startup_osd_frame = 0;
    if (p->osd_async_live) {
        p->osd_async_live = false;
        p->osd_requested = false;
        p->osd_epoch++;
        unref_osd_slot(&p->osd_latest);
    }
}

static struct osd_worker *create_osd_worker(struct vo *vo);

static bool async_osd_layout(struct priv *p)
{
    return p->prefetch_interval && p->display_osd.w == 1920 && p->display_osd.h == 1080 &&
           p->osd.w == p->display_osd.w && p->osd.h == p->display_osd.h;
}

static void destroy_framebuffer(void *ptr)
{
    struct framebuffer *fb = ptr;

    if (fb->map != MAP_FAILED)
        munmap(fb->map, fb->size);
    if (fb->id)
        drmModeRmFB(fb->fd, fb->id);
    if (fb->handle)
        drmModeDestroyDumbBuffer(fb->fd, fb->handle);
}

static void select_format(struct vo *vo)
{
    struct priv *p = vo->priv;
    struct vo_drm_state *drm = vo->drm;

    switch (drm->opts->drm_format) {
    case DRM_OPTS_FORMAT_XRGB2101010:
        p->drm_format = DRM_FORMAT_XRGB2101010;
        p->imgfmt = pixfmt2imgfmt(AV_PIX_FMT_X2RGB10LE);
        break;
    case DRM_OPTS_FORMAT_XBGR2101010:
        p->drm_format = DRM_FORMAT_XBGR2101010;
        p->imgfmt = pixfmt2imgfmt(AV_PIX_FMT_X2BGR10LE);
        break;
    case DRM_OPTS_FORMAT_XBGR8888:
        p->drm_format = DRM_FORMAT_XBGR8888;
        p->imgfmt = IMGFMT_RGB0;
        break;
    case DRM_OPTS_FORMAT_RGB565:
        p->drm_format = DRM_FORMAT_RGB565;
        p->imgfmt = IMGFMT_RGB565;
        break;
    case DRM_OPTS_FORMAT_YUYV:
        p->drm_format = DRM_FORMAT_YUYV;
        p->imgfmt = pixfmt2imgfmt(AV_PIX_FMT_YUYV422);
        break;
    case DRM_OPTS_FORMAT_YU12:
        p->drm_format = DRM_FORMAT_YUV420;
        p->imgfmt = IMGFMT_420P;
        break;
    default:
        if (drm->opts->drm_format != DRM_OPTS_FORMAT_XRGB8888) {
            MP_VERBOSE(vo, "Requested format not supported by VO, "
                       "falling back to xrgb8888\n");
        }
        p->drm_format = DRM_FORMAT_XRGB8888;
        p->imgfmt = IMGFMT_BGR0;
        break;
    }
}

static void get_yu12_color(struct vo *vo)
{
    struct priv *p = vo->priv;
    struct drm_object *plane = vo->drm->atomic_context->draw_plane;

    // DRM plane property values from drm_color_mgmt.h (not in libdrm).
    enum { BT601, BT709, BT2020 };
    enum { LIMITED_RANGE, FULL_RANGE };
    // VC4 initializes the plane to BT.709 limited. Honor the current state
    // without modifying the plane's color properties.
    uint64_t encoding = BT709, range = LIMITED_RANGE;
    drm_object_get_property(plane, "COLOR_ENCODING", &encoding);
    drm_object_get_property(plane, "COLOR_RANGE", &range);
    switch (encoding) {
    case BT601: p->target_params.repr.sys = PL_COLOR_SYSTEM_BT_601; break;
    case BT2020: p->target_params.repr.sys = PL_COLOR_SYSTEM_BT_2020_NC; break;
    default: p->target_params.repr.sys = PL_COLOR_SYSTEM_BT_709; break;
    }
    p->target_params.repr.levels = range == FULL_RANGE ? PL_COLOR_LEVELS_FULL
                                                       : PL_COLOR_LEVELS_LIMITED;
    p->target_params.repr.bits = (struct pl_bit_encoding) {
        .sample_depth = 8, .color_depth = 8,
    };
}

static struct mp_image framebuffer_image(const struct mp_image_params *params,
                                         struct framebuffer *fb)
{
    struct mp_image img = {0};
    mp_image_set_params(&img, params);
    mp_image_set_size(&img, fb->width, fb->height);
    for (int n = 0; n < img.num_planes; n++) {
        img.planes[n] = fb->map + fb->offsets[n];
        img.stride[n] = fb->pitches[n];
    }
    return img;
}

static struct framebuffer *setup_framebuffer(struct vo *vo, void *owner,
                                             int w, int h, uint32_t format)
{
    struct vo_drm_state *drm = vo->drm;
    const bool yu12 = format == DRM_FORMAT_YUV420;
    const bool ar12 = format == DRM_FORMAT_ARGB4444;
    const int bpp = yu12 ? 8 : ar12 ? 16 : 32;
    const int log_level = ar12 || format == DRM_FORMAT_ARGB8888 ? MSGL_V : MSGL_ERR;

    struct framebuffer *fb = talloc_zero(owner, struct framebuffer);
    talloc_set_destructor(fb, destroy_framebuffer);
    fb->width = w;
    fb->height = h;
    fb->fd = drm->fd;
    fb->map = MAP_FAILED;

    uint32_t width = fb->width, height = fb->height;
    if (yu12) {
        // Make one allocation for all three planes: one luma row fits two
        // padded chroma rows. Allow another row for aligning the U offset.
        width = MP_ALIGN_UP(width, 2 * MP_IMAGE_BYTE_ALIGN);
        height += height / 2 + 1;
    }

    if (drmModeCreateDumbBuffer(fb->fd, width, height, bpp, 0,
                                &fb->handle, &fb->pitches[0], &fb->size) < 0) {
        mp_msg(vo->log, log_level, "Cannot create dumb buffer: %s\n", mp_strerror(errno));
        goto err;
    }

    uint32_t handles[4] = {fb->handle};
    uint64_t bytes = (uint64_t)fb->pitches[0] * fb->height;
    if (yu12) {
        uint32_t chroma_pitch = width / 2;
        uint64_t chroma_size = (uint64_t)chroma_pitch * (fb->height / 2);
        // Keep plane starts aligned even if the driver returns an odd pitch.
        uint64_t u_offset = MP_ALIGN_UP(bytes, (uint64_t)MP_IMAGE_BYTE_ALIGN);
        uint64_t v_offset = u_offset + chroma_size;
        if (v_offset > UINT32_MAX) {
            MP_ERR(vo, "YU12 framebuffer offsets too large\n");
            goto err;
        }
        handles[1] = handles[2] = fb->handle;
        fb->pitches[1] = fb->pitches[2] = chroma_pitch;
        fb->offsets[1] = u_offset;
        fb->offsets[2] = v_offset;
        bytes = v_offset + chroma_size;
    }
    if (fb->pitches[0] < width * (bpp / 8) ||
        fb->pitches[0] > INT_MAX || bytes > fb->size || fb->size > SIZE_MAX) {
        mp_msg(vo->log, log_level, "Invalid dumb framebuffer pitch or size\n");
        goto err;
    }

    int ret = drmModeAddFB2(fb->fd, fb->width, fb->height, format,
                            handles, fb->pitches, fb->offsets, &fb->id, 0);
    if (ret) {
        mp_msg(vo->log, log_level, "Cannot create framebuffer: %s\n", mp_strerror(errno));
        goto err;
    }

    // prepare buffer for memory mapping
    uint64_t offset = 0;
    if (drmModeMapDumbBuffer(drm->fd, fb->handle, &offset)) {
        mp_msg(vo->log, log_level, "Cannot map dumb buffer: %s\n", mp_strerror(errno));
        goto err;
    }

    // perform actual memory mapping
    fb->map = mmap(0, fb->size, PROT_READ | PROT_WRITE, MAP_SHARED,
                    drm->fd, offset);
    if (fb->map == MAP_FAILED) {
        mp_msg(vo->log, log_level, "Cannot map dumb buffer: %s\n", mp_strerror(errno));
        goto err;
    }

    return fb;

err:
    talloc_free(fb);
    return NULL;
}

static bool framebuffer_queued(struct priv *p, struct framebuffer *fb)
{
    for (unsigned int n = 0; n < p->fb_queue_len; n++) {
        struct drm_frame *frame = &p->fb_queue[n];
        if (frame->video == fb)
            return true;
        for (int i = 0; i < frame->overlay.layout.count; i++) {
            if (frame->overlay.fbs[i] == fb)
                return true;
        }
    }
    return false;
}

static bool framebuffer_matches(struct framebuffer *fb, int w, int h)
{
    return fb && fb->width == w && fb->height == h;
}

static void prepare_scanout(struct vo *vo)
{
    struct priv *p = vo->priv;
    struct scanout_lease *s = &p->scanout;
    if (!s->shared)
        return;

    int w = p->osd.w, h = p->osd.h;
    if (!framebuffer_matches(s->spare, w, h)) {
        talloc_free(s->spare);
        s->spare = setup_framebuffer(vo, vo->drm->fb_ctx, w, h, p->drm_format);
    }
    s->configured = s->spare != NULL;
}

static void retire_scanout_video(struct priv *p, struct framebuffer *video)
{
    struct scanout_lease *s = &p->scanout;
    if (video != s->video || !s->spare || framebuffer_queued(p, video))
        return;

    // Once all flip references are gone, no copy job can own this index.
    // Replace the pinned primary with the preallocated spare without reducing
    // the number of buffers available to the foreground or lookahead copies.
    for (int n = 0; n < p->buf_count; n++) {
        if (p->bufs[n] == video) {
            p->bufs[n] = s->spare;
            s->spare = NULL;
            return;
        }
    }
}

static void store_scanout_word(_Atomic uint32_t *word, uint32_t value)
{
    atomic_store_explicit(word, scanout_le32(value), memory_order_relaxed);
}

static void publish_scanout(struct vo *vo, const struct drm_frame *frame)
{
    struct priv *p = vo->priv;
    struct scanout_lease *s = &p->scanout;
    struct vo_drm_state *drm = vo->drm;
    // The lease describes an uncropped primary from the playback pool. Photo
    // pixels are immutable; the screenshot reader uses the KMS crop instead.
    if (!s->configured || frame->photo)
        return;

    uint32_t expected = reap_scanout(s);
    uint32_t state = scanout_le32(expected);
    unsigned int status = state & SCANOUT_STATE_MASK;
    if (status != SCANOUT_REVOKED && status != SCANOUT_REQUESTED)
        return;
    if (!s->spare || !framebuffer_matches(frame->video, s->spare->width, s->spare->height))
        return;

    uint32_t ticket = state & ~SCANOUT_STATE_MASK;
    if (status == SCANOUT_REVOKED) {
        // Rearm only once there has been a flip in the configured layout.
        // In particular, a pending event across a VT switch must not be used
        // to report planes that were disabled when dropping DRM master.
        atomic_compare_exchange_strong_explicit(&s->shared->state, &expected,
            scanout_le32(ticket | SCANOUT_IDLE), memory_order_release, memory_order_relaxed);
        return;
    }

    s->video = frame->video;
    s->overlay = frame->overlay;
    s->osd_slot = ref_osd_slot(frame->osd_slot);

    struct scanout_v1 *shared = s->shared;
    store_scanout_word(&shared->fb, frame->video->id);
    store_scanout_word(&shared->width, drm->mode.mode.hdisplay);
    store_scanout_word(&shared->height, drm->mode.mode.vdisplay);
    store_scanout_word(&shared->count, frame->overlay.layout.count);
    for (int n = 0; n < DRM_OSD_PLANES; n++) {
        bool active = n < frame->overlay.layout.count;
        struct mp_rect r = active ? frame->overlay.layout.rects[n] : (struct mp_rect){0};
        store_scanout_word(&shared->bands[n].fb, active ? frame->overlay.fbs[n]->id : 0);
        store_scanout_word(&shared->bands[n].x, r.x0);
        store_scanout_word(&shared->bands[n].y, r.y0);
        store_scanout_word(&shared->bands[n].width, mp_rect_w(r));
        store_scanout_word(&shared->bands[n].height, mp_rect_h(r));
    }

    s->ready_state = scanout_le32(ticket | SCANOUT_READY);
    if (!atomic_compare_exchange_strong_explicit(&shared->state, &expected, s->ready_state,
                                                  memory_order_release, memory_order_relaxed))
        release_scanout(s);
}

static bool prepare_prefetch_buffers(struct vo *vo)
{
    struct priv *p = vo->priv;
    int w = p->osd.w, h = p->osd.h;
    struct framebuffer *new_bufs[VO_MAX_SWAPCHAIN_DEPTH + 1 + PREFETCH_COUNT] = {0};

    // Allocate before playback instead of making either drawing thread wait
    // for a new GEM buffer. Don't replace anything still owned by KMS.
    for (int n = 0; n < p->buf_limit; n++) {
        struct framebuffer *fb = p->bufs[n];
        if (fb && (framebuffer_matches(fb, w, h) || framebuffer_queued(p, fb)))
            continue;
        new_bufs[n] = setup_framebuffer(vo, vo->drm->fb_ctx, w, h, p->drm_format);
        if (!new_bufs[n]) {
            for (int i = 0; i < n; i++)
                talloc_free(new_bufs[i]);
            return false;
        }
    }

    for (int n = 0; n < p->buf_limit; n++) {
        if (!new_bufs[n])
            continue;
        talloc_free(p->bufs[n]);
        p->bufs[n] = new_bufs[n];
    }
    p->buf_count = p->buf_limit;
    return true;
}

static int prepare_framebuffer(struct vo *vo, int w, int h, int drawing_idx)
{
    struct priv *p = vo->priv;
    unsigned reserved = drawing_idx < 0 ? 0 : 1U << drawing_idx;
    if (p->copy) {
        mp_mutex_lock(&p->copy->lock);
        for (int n = 0; n < PREFETCH_COUNT; n++) {
            struct copy_job *j = &p->copy->jobs[n];
            if (j->state != COPY_FREE)
                reserved |= 1U << j->buf_idx;
        }
        mp_mutex_unlock(&p->copy->lock);
    }

    int spare = -1;
    for (int n = 1; n <= p->buf_count; n++) {
        int idx = (p->front_buf + n) % p->buf_count;
        if (reserved & (1U << idx))
            continue;
        struct framebuffer *fb = p->bufs[idx];
        if (fb && framebuffer_queued(p, fb))
            continue;
        if (framebuffer_matches(fb, w, h))
            return idx;
        if (spare < 0)
            spare = idx;
    }
    // A speculative copy only uses an existing buffer. With two extra
    // buffers, matching scanout and the foreground draw can coexist with
    // both lookahead jobs without having to leave a sixth buffer idle.
    if (drawing_idx >= 0 || spare < 0)
        return -1;

    struct framebuffer *fb = setup_framebuffer(vo, vo->drm->fb_ctx, w, h, p->drm_format);
    if (!fb)
        return -1;
    talloc_free(p->bufs[spare]);
    p->bufs[spare] = fb;
    return spare;
}

static void select_osd_planes(struct vo *vo)
{
    struct priv *p = vo->priv;
    struct vo_drm_state *drm = vo->drm;
    p->osd_ar12_mask = 0;
    struct drm_object *draw = drm->atomic_context->draw_plane;
    uint64_t draw_zpos;
    if (drm_object_get_property(draw, "zpos", &draw_zpos) < 0)
        return;

    drmModeRes *res = drmModeGetResources(drm->fd);
    if (!res)
        return;
    uint32_t crtc_mask = 0;
    for (int i = 0; i < res->count_crtcs; i++) {
        if (res->crtcs[i] == drm->crtc_id) {
            crtc_mask = 1U << i;
            break;
        }
    }
    drmModeFreeResources(res);

    drmModePlaneRes *planes = drmModeGetPlaneResources(drm->fd);
    if (!planes)
        return;

    int selected = 0;
    for (unsigned int i = 0; i < planes->count_planes; i++) {
        uint32_t id = planes->planes[i];
        if (id == draw->id)
            continue;
        drmModePlane *plane = drmModeGetPlane(drm->fd, id);
        if (!plane)
            continue;
        bool usable = false, ar12 = false;
        if (!plane->crtc_id && !plane->fb_id && (plane->possible_crtcs & crtc_mask)) {
            for (unsigned int j = 0; j < plane->count_formats; j++) {
                usable |= plane->formats[j] == DRM_FORMAT_ARGB8888;
                ar12 |= plane->formats[j] == DRM_FORMAT_ARGB4444;
            }
        }
        drmModeFreePlane(plane);
        if (!usable)
            continue;

        struct drm_object *obj = drm_object_create(vo->log, drm->fd, id,
                                                   DRM_MODE_OBJECT_PLANE);
        if (!obj)
            continue;
        uint64_t type, zpos, alpha, rotation, blend;
        // VC4 supports linear AR24. Only use an unused plane that's already
        // above video with the desired blending, without changing its defaults.
        // DRM_MODE_BLEND_PREMULTI is 0 (drm_blend.h is not a userspace header).
        if (drm_object_get_property(obj, "type", &type) >= 0 &&
            type == DRM_PLANE_TYPE_OVERLAY &&
            drm_object_get_property(obj, "zpos", &zpos) >= 0 && zpos > draw_zpos &&
            drm_object_get_property(obj, "alpha", &alpha) >= 0 && alpha == 0xffff &&
            drm_object_get_property(obj, "rotation", &rotation) >= 0 &&
            rotation == DRM_MODE_ROTATE_0 &&
            drm_object_get_property(obj, "pixel blend mode", &blend) >= 0 && blend == 0)
        {
            if (ar12)
                p->osd_ar12_mask |= 1U << selected;
            drm->osd_planes[selected++] = obj;
            MP_VERBOSE(vo, "Found VC4 plane %u for hardware OSD\n", id);
            if (selected == DRM_OSD_PLANES)
                break;
            continue;
        }
        drm_object_free(obj);
    }
    drmModeFreePlaneResources(planes);
}

static void refresh_osd_planes(struct vo *vo)
{
    struct vo_drm_state *drm = vo->drm;
    if (drm->osd_plane_recheck && !drm->osd_plane_mask) {
        // A different DRM master could have used the planes while we were away.
        drm->osd_plane_recheck = false;
        for (int n = 0; n < DRM_OSD_PLANES; n++) {
            drm_object_free(drm->osd_planes[n]);
            drm->osd_planes[n] = NULL;
        }
        select_osd_planes(vo);
        struct priv *p = vo->priv;
        p->uploaded_osd.layout.count = 0;
        p->rejected.video_w = 0;
        p->osd_enospc_retry = 0;
        p->native_osd_id = 0;
        p->osd_async_failed = false;
        leave_async_osd(p);
    }
}

static int set_osd_plane(struct vo *vo, int i, const struct osd_scanout *scene)
{
    struct priv *p = vo->priv;
    struct vo_drm_state *drm = vo->drm;
    struct drm_object *plane = drm->osd_planes[i];
    drmModeAtomicReqPtr req = p->flip_request;
    bool active = drm->osd_plane_mask & (1U << i);

    if (!scene || i >= scene->layout.count) {
        if (!active)
            return 0;
        int ret = drm_object_set_property(req, plane, "FB_ID", 0);
        return ret < 0 ? ret : drm_object_set_property(req, plane, "CRTC_ID", 0);
    }
    if (!plane)
        return -EINVAL;

    int ret = 0;
    if (!active || scene->fbs[i] != p->submitted_osd.fbs[i]) {
        ret = drm_object_set_property(req, plane, "FB_ID", scene->fbs[i]->id);
        if (ret < 0)
            return ret;
    }
    const struct mp_rect *r = &scene->layout.rects[i];
    if (active && mp_rect_equals(r, &p->submitted_osd.layout.rects[i]))
        return 0;

    uint64_t w = mp_rect_w(*r), h = mp_rect_h(*r);
    const struct {
        char *name;
        uint64_t value;
    } props[] = {
        {"CRTC_ID", drm->crtc_id},
        {"SRC_X", 0}, {"SRC_Y", 0}, {"SRC_W", w << 16}, {"SRC_H", h << 16},
        {"CRTC_X", r->x0}, {"CRTC_Y", r->y0}, {"CRTC_W", w}, {"CRTC_H", h},
    };
    for (int n = 0; n < MP_ARRAY_SIZE(props); n++) {
        ret = drm_object_set_property(req, plane, props[n].name, props[n].value);
        if (ret < 0)
            return ret;
    }
    return 0;
}

static int atomic_flip(struct vo *vo, struct framebuffer *fb, const struct photo_crop *crop,
                       const struct osd_scanout *overlay, uint32_t flags)
{
    struct priv *p = vo->priv;
    struct vo_drm_state *drm = vo->drm;
    struct drm_object *plane = drm->atomic_context->draw_plane;

    drmModeAtomicSetCursor(p->flip_request, 0);
    int ret = drm_object_set_property(p->flip_request, plane, "FB_ID", fb->id);
    if (ret < 0)
        return ret;
    uint32_t x = crop ? crop->x : 0, y = crop ? crop->y : 0;
    uint32_t w = crop ? crop->w : fb->width;
    uint32_t h = crop ? crop->h : fb->height;
    if (x != drm->src_x)
        ret = drm_object_set_property(p->flip_request, plane, "SRC_X", x);
    if (ret >= 0 && y != drm->src_y)
        ret = drm_object_set_property(p->flip_request, plane, "SRC_Y", y);
    if (ret >= 0 && w != drm->width)
        ret = drm_object_set_property(p->flip_request, plane, "SRC_W", (uint64_t)w << 16);
    if (ret >= 0 && h != drm->height)
        ret = drm_object_set_property(p->flip_request, plane, "SRC_H", (uint64_t)h << 16);
    if (ret < 0)
        return ret;
    for (int n = 0; n < DRM_OSD_PLANES; n++) {
        ret = set_osd_plane(vo, n, overlay);
        if (ret < 0)
            return ret;
    }
    return drmModeAtomicCommit(drm->fd, p->flip_request, flags,
                               flags & DRM_MODE_PAGE_FLIP_EVENT ? drm : NULL);
}

static bool photo_viewport(struct framebuffer *fb, int x, int y, int w, int h,
                           struct photo_crop *out)
{
    // Photo load and move take even luma coordinates and dimensions.
    if ((x | y | w | h) & 1 || x < 0 || y < 0 || w < 2 || h < 2 ||
        w > fb->width || h > fb->height || x > fb->width - w || y > fb->height - h)
        return false;
    *out = (struct photo_crop){(uint32_t)x << 16, (uint32_t)y << 16, w, h};
    return true;
}

static uint32_t photo_offset(double offset, bool aligned)
{
    if (aligned)
        return ((lround(offset) + 1) & ~1L) << 16;
    return lround(offset * 65536.0);
}

static struct photo_crop photo_crop_at(struct vo *vo, int64_t time_ns,
                                       bool software, bool *moving)
{
    struct priv *p = vo->priv;
    struct photo_crop crop = p->photo_crop;
    const struct photo_pan *pan = &p->photo_pan;
    if (moving)
        *moving = false;
    if (!pan->enabled)
        return crop;

    double elapsed = pan->elapsed_ms;
    if (!pan->held)
        elapsed += MP_TIME_NS_TO_MS(MPMAX(0, time_ns - pan->anchor_ns));
    double phase;
    if (pan->interval_ms) {
        phase = MPMIN(elapsed / pan->interval_ms, 1.0);
    } else {
        double time = fmod(elapsed / 20000.0, 2.0);
        phase = 1.0 - fabs(1.0 - time);
    }
    phase = phase * phase * (3.0 - 2.0 * phase);
    if (pan->reverse)
        phase = 1.0 - phase;

    const struct framebuffer *fb = p->photo->fb;
    int x = fb->width - crop.w, y = fb->height - crop.h;
    const drmModeModeInfo *mode = &vo->drm->mode.mode;
    bool aligned = software || p->photo->aligned_only;
    // VC4's PPF upscaler can use fractional phase; unity scaling cannot.
    crop.x = photo_offset(x * phase, aligned || crop.w >= mode->hdisplay);
    crop.y = photo_offset(y * phase, aligned || crop.h >= mode->vdisplay);
    if (moving)
        *moving = (x || y) && !pan->held &&
                  (!pan->interval_ms || elapsed < pan->interval_ms);
    return crop;
}

static bool load_photo(struct vo *vo, const struct voctrl_drm_photo *in)
{
    struct vo_drm_state *drm = vo->drm;
    struct priv *p = vo->priv;
    int w = in->atlas_w, h = in->atlas_h;
    // 2048 is the maximum framebuffer edge on VC4.
    if (p->drm_format != DRM_FORMAT_YUV420 || !drm->active || !vo->config_ok ||
        in->path[0] != '/' || w < 2 || h < 2 || w > 2048 || h > 2048 || ((w | h) & 1))
        return false;

    struct photo_crop crop;
    struct framebuffer bounds = {.width = w, .height = h};
    if (!photo_viewport(&bounds, in->x, in->y, in->w, in->h, &crop))
        return false;
    struct photo_crop far = {(uint32_t)(w - in->w) << 16,
                             (uint32_t)(h - in->h) << 16, in->w, in->h};

    int fd = open(in->path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0)
        return false;
    // libswscale may read up to 16 bytes past plane bounds.
    size_t bytes = (size_t)w * h * 4 + 64;
    struct stat st;
    void *pixels = MAP_FAILED;
    if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size >= (off_t)bytes)
        pixels = mmap(NULL, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (pixels == MAP_FAILED)
        return false;

    struct photo_atlas *photo = talloc_zero(drm->fb_ctx, struct photo_atlas);
    photo->refs = 1;
    struct framebuffer *fb = photo->fb = setup_framebuffer(vo, photo, w, h, p->drm_format);
    bool ok = false;
    if (fb && !atomic_flip(vo, fb, &far, NULL, DRM_MODE_ATOMIC_TEST_ONLY)) {
        struct mp_image_params rgb = {.imgfmt = IMGFMT_BGRA, .w = w, .h = h,
                                      .p_w = 1, .p_h = 1};
        mp_image_params_guess_csp(&rgb);
        struct mp_image source = {0};
        mp_image_set_params(&source, &rgb);
        source.planes[0] = pixels;
        source.stride[0] = w * 4;
        struct mp_image dest = framebuffer_image(&p->target_params, fb);
        struct mp_sws_context *sws = mp_sws_alloc(photo);
        sws->use_dst_csp = true;
        ok = mp_sws_scale(sws, &dest, &source) >= 0;
        talloc_free(sws);
    }
    munmap(pixels, bytes);
    if (!ok) {
        unref_photo(&photo);
        return false;
    }

    MP_VERBOSE(vo, "Scaling %dx%d photo crop from %dx%d YU12 atlas on DRM plane\n",
               in->w, in->h, w, h);
    unref_photo(&p->photo);
    p->photo = photo;
    p->photo_crop = crop;
    p->photo_pan = (struct photo_pan){0};
    vo_redraw(vo);
    return true;
}

static void configure_native_surface(struct vo *vo, struct mp_image_params *params)
{
    struct priv *p = vo->priv;
    struct vo_drm_state *drm = vo->drm;
    int sw = mp_rect_w(p->src), sh = mp_rect_h(p->src);
    int dw = mp_rect_w(p->dst), dh = mp_rect_h(p->dst);

    if (params->imgfmt != IMGFMT_420P || ((sw | sh) & 1) ||
        sw > dw || sh > dh || !drm->active)
        return;

    // Fit the unscaled, potentially cropped video and its borders onto
    // the same surface so the OSD can still extend into the borders.
    double mx = sw / (2.0 * dw), my = sh / (2.0 * dh);
    int left = 2 * lrint(p->dst.x0 * mx);
    int top = 2 * lrint(p->dst.y0 * my);
    int w = left + sw + 2 * lrint((vo->dwidth - p->dst.x1) * mx);
    int h = top + sh + 2 * lrint((vo->dheight - p->dst.y1) * my);
    if (w > vo->dwidth || h > vo->dheight ||
        (w == vo->dwidth && h == vo->dheight))
        return;

    if (drm->width != w || drm->height != h) {
        int idx = prepare_framebuffer(vo, w, h, -1);
        if (idx < 0 || atomic_flip(vo, p->bufs[idx], NULL, NULL, DRM_MODE_ATOMIC_TEST_ONLY)) {
            MP_VERBOSE(vo, "Cannot use a %dx%d DRM surface; scaling in software\n", w, h);
            return;
        }
    }

    double sx = w / (double)vo->dwidth, sy = h / (double)vo->dheight;
    p->dst = (struct mp_rect){left, top, left + sw, top + sh};
    p->osd.w = w;
    p->osd.h = h;
    p->osd.ml = lrint(p->osd.ml * sx);
    p->osd.mr = lrint(p->osd.mr * sx);
    p->osd.mt = lrint(p->osd.mt * sy);
    p->osd.mb = lrint(p->osd.mb * sy);
    p->osd.display_par *= sx / sy;
    MP_VERBOSE(vo, "Scaling %dx%d YU12 surface on DRM plane\n", w, h);
}

enum render_mode {
    RENDER_SCALE,
    RENDER_COPY,
    RENDER_601_TO_709,
};

static enum render_mode get_render_mode(const struct mp_image_params *src,
                                        const struct mp_image_params *dst)
{
    if (dst->imgfmt != IMGFMT_420P || src->imgfmt != dst->imgfmt ||
        src->w != dst->w || src->h != dst->h || src->repr.levels != dst->repr.levels)
        return RENDER_SCALE;

    if (src->repr.sys == dst->repr.sys)
        return RENDER_COPY;
    if (src->repr.levels == PL_COLOR_LEVELS_LIMITED &&
        src->repr.sys == PL_COLOR_SYSTEM_BT_601 && dst->repr.sys == PL_COLOR_SYSTEM_BT_709)
        return RENDER_601_TO_709;
    return RENDER_SCALE;
}

static int reconfig(struct vo *vo, struct mp_image_params *params)
{
    struct priv *p = vo->priv;
    struct vo_drm_state *drm = vo->drm;

    revoke_scanout(drm);
    p->scanout.configured = false;
    flush_copy_queue(p->copy);

    vo->dwidth = drm->mode.mode.hdisplay;
    vo->dheight = drm->mode.mode.vdisplay;
    vo_get_src_dst_rects(vo, &p->src, &p->dst, &p->osd);
    p->display_osd = p->osd;
    p->rejected.video_w = 0;
    p->osd_enospc_retry = 0;
    p->native_osd_id = 0;
    p->osd_async_failed = false;
    leave_async_osd(p);

    struct mp_imgfmt_desc fmt = mp_imgfmt_get_desc(params->imgfmt);
    p->src.x0 = MP_ALIGN_DOWN(p->src.x0, fmt.align_x);
    p->src.y0 = MP_ALIGN_DOWN(p->src.y0, fmt.align_y);

    const bool yu12 = p->drm_format == DRM_FORMAT_YUV420;
    if (yu12)
        configure_native_surface(vo, params);
    fmt = mp_imgfmt_get_desc(p->imgfmt);
    p->dst.x0 = MP_ALIGN_DOWN(p->dst.x0, fmt.align_x);
    p->dst.y0 = MP_ALIGN_DOWN(p->dst.y0, fmt.align_y);
    if (yu12) {
        // Keep chroma samples on the same side of both right/bottom borders.
        p->dst.x1 = MP_ALIGN_DOWN(p->dst.x1, fmt.align_x);
        p->dst.y1 = MP_ALIGN_DOWN(p->dst.y1, fmt.align_y);
        if (p->dst.x0 == p->dst.x1)
            p->dst.x1 += fmt.align_x;
        if (p->dst.y0 == p->dst.y1)
            p->dst.y1 += fmt.align_y;
    }

    struct mp_image_params target = {
        .imgfmt = p->imgfmt,
        .w = mp_rect_w(p->dst),
        .h = mp_rect_h(p->dst),
        .p_w = 1,
        .p_h = 1,
        .repr = yu12 ? p->target_params.repr : (struct pl_color_repr){0},
    };
    mp_image_params_guess_csp(&target);

    mp_mutex_lock(&vo->params_mutex);
    p->target_params = target;
    vo->target_params = &p->target_params;
    mp_mutex_unlock(&vo->params_mutex);

    p->sws->src = *params;
    p->sws->src.w = mp_rect_w(p->src);
    p->sws->src.h = mp_rect_h(p->src);
    p->sws->dst = target;
    if (get_render_mode(&p->sws->src, &target) == RENDER_SCALE && mp_sws_reinit(p->sws) < 0)
        return -1;

    vo->want_redraw = true;
    return 0;
}

static bool prefetch_layout(struct priv *p, struct mp_image *img)
{
    int w = p->osd.w, h = p->osd.h;
    return img->w == w && img->h == h &&
           mp_rect_w(p->src) == w && mp_rect_h(p->src) == h &&
           get_render_mode(&img->params, &p->target_params) == RENDER_COPY &&
           p->target_params.repr.sys == PL_COLOR_SYSTEM_BT_709 &&
           p->target_params.repr.levels == PL_COLOR_LEVELS_LIMITED;
}

static int reconfig2(struct vo *vo, struct mp_image *img)
{
    struct priv *p = vo->priv;
    int ret = reconfig(vo, &img->params);
    p->prefetch_interval = 0;
    if (ret >= 0 && prefetch_layout(p, img)) {
        double refresh = vo_drm_get_display_fps(vo->drm);
        if (refresh >= 50 && fabs(img->nominal_fps - refresh) <= refresh * .01) {
            if (!p->copy)
                p->copy = create_copy_queue(vo);
            if (p->copy && prepare_prefetch_buffers(vo)) {
                p->prefetch_interval = llrint(MP_TIME_S_TO_NS(1 / refresh));
                MP_VERBOSE(vo, "DRM copy lookahead enabled (%.3f Hz, %d future frames)\n",
                           refresh, PREFETCH_COUNT);
            }
        }
    }

    if (ret >= 0)
        prepare_scanout(vo);
    if (async_osd_layout(p) && vo->drm->osd_planes[0] && !p->osd_worker)
        p->osd_worker = create_osd_worker(vo);

    int frames = p->prefetch_interval ? 1 + PREFETCH_COUNT : 1;
    // Account for current and queued VO snapshots, worker references, and
    // frames retained until KMS accepts the OSD plane.
    int retained = vo->drm->osd_planes[0] ? vo->opts->swapchain_depth - 1 : 0;
    // Submit half a refresh early so the pending DRM flip lands near its PTS.
    vo_set_queue_params(vo, p->prefetch_interval / 2, frames,
                        2 * frames + frames - 1 + retained);
    return ret;
}

static bool can_prefetch(struct priv *p, const struct vo_frame *frame)
{
    return p->prefetch_interval && frame->current && !frame->still &&
           frame->duration > 0 &&
           fabs(frame->duration - p->prefetch_interval) <= p->prefetch_interval / 100 &&
           prefetch_layout(p, frame->current);
}

static int take_prefetched(struct copy_queue *q, uint64_t frame_id, bool usable)
{
    if (!q)
        return -1;

    int idx = -1;
    mp_mutex_lock(&q->lock);
    for (int n = 0; n < PREFETCH_COUNT; n++) {
        struct copy_job *j = &q->jobs[n];
        if (j->state == COPY_FREE || j->frame_id > frame_id)
            continue;
        if (usable && j->frame_id == frame_id) {
            // If that copy is already under way, don't race it by copying
            // the same frame again. A copy not yet started can run inline.
            while (j->state == COPY_RUNNING)
                mp_cond_wait(&q->wakeup, &q->lock);
            if (j->state == COPY_READY)
                idx = j->buf_idx;
        }
        if (j->state != COPY_RUNNING)
            clear_job(j);
    }
    mp_mutex_unlock(&q->lock);
    return idx;
}

static void queue_prefetch(struct vo *vo, struct vo_frame *frame, int drawing_idx)
{
    struct priv *p = vo->priv;
    struct copy_queue *q = p->copy;
    for (int n = 1; n < frame->num_frames; n++) {
        uint64_t id = frame->frame_id + n;
        struct copy_job *job = NULL;
        bool queued = false;
        mp_mutex_lock(&q->lock);
        for (int i = 0; i < PREFETCH_COUNT; i++) {
            struct copy_job *j = &q->jobs[i];
            if (j->state == COPY_FREE)
                job = j;
            else if (j->frame_id == id)
                queued = true;
        }
        mp_mutex_unlock(&q->lock);
        if (queued)
            continue;
        if (!job)
            break;

        struct mp_image *img = frame->frames[n];
        if (!prefetch_layout(p, img))
            break;

        int idx = prepare_framebuffer(vo, p->osd.w, p->osd.h, drawing_idx);
        if (idx < 0)
            break;
        // Transfer this snapshot's reference to the worker instead of
        // allocating an additional image reference for the same frame.
        frame->frames[n] = NULL;
        struct mp_image dst = framebuffer_image(&p->target_params, p->bufs[idx]);

        mp_mutex_lock(&q->lock);
        // Only this thread adds jobs, so this free slot is still ours.
        *job = (struct copy_job){
            .state = COPY_PENDING, .frame_id = id, .buf_idx = idx,
            .src = img, .dst = dst,
        };
        mp_cond_signal(&q->wakeup);
        mp_mutex_unlock(&q->lock);
    }
}

static void convert_601_to_709(struct mp_image *dst, const struct mp_image *src)
{
    // Compose the BT.601 inverse and BT.709 forward matrices. In Q14,
    // the luma delta includes the 219/224 ratio of luma to chroma range.
    // Luma cancels out of the chroma equations, so one transform suffices
    // for the U/V sample and all four of the luma samples that share it.
    const int rounding = 1 << 13;
    for (int y = 0; y < src->h; y += 2) {
        const uint8_t *sy0 = src->planes[0] + (ptrdiff_t)y * src->stride[0];
        const uint8_t *sy1 = sy0 + src->stride[0];
        const uint8_t *su = src->planes[1] + (ptrdiff_t)(y / 2) * src->stride[1];
        const uint8_t *sv = src->planes[2] + (ptrdiff_t)(y / 2) * src->stride[2];
        uint8_t *dy0 = dst->planes[0] + (ptrdiff_t)y * dst->stride[0];
        uint8_t *dy1 = dy0 + dst->stride[0];
        uint8_t *du = dst->planes[1] + (ptrdiff_t)(y / 2) * dst->stride[1];
        uint8_t *dv = dst->planes[2] + (ptrdiff_t)(y / 2) * dst->stride[2];

        for (int x = 0; x < src->w / 2; x++) {
            int u = su[x] - 128, v = sv[x] - 128;
            int delta = (-1893 * u - 3407 * v + rounding) >> 14;
            int cb = su[x] + ((305 * u + 1878 * v + rounding) >> 14);
            int cr = sv[x] + ((1230 * u + 415 * v + rounding) >> 14);
            dy0[2 * x]     = MPCLAMP(sy0[2 * x]     + delta, 0, 255);
            dy0[2 * x + 1] = MPCLAMP(sy0[2 * x + 1] + delta, 0, 255);
            dy1[2 * x]     = MPCLAMP(sy1[2 * x]     + delta, 0, 255);
            dy1[2 * x + 1] = MPCLAMP(sy1[2 * x + 1] + delta, 0, 255);
            du[x] = MPCLAMP(cb, 0, 255);
            dv[x] = MPCLAMP(cr, 0, 255);
        }
    }
}

// Blend a chroma-aligned rectangle using the cached source (or video black).
// BGRA is premultiplied; A is scaled to [0, 256] for the base pixel weights.
static void blend_yu12_rect(struct mp_image *dst, struct mp_image *src,
                            struct mp_rect video, struct mp_image *overlay,
                            struct mp_rect rc)
{
    const uint8_t *rgba = mp_image_pixel_ptr(overlay, 0, rc.x0, rc.y0);
    uint8_t *dy = mp_image_pixel_ptr(dst, 0, rc.x0, rc.y0);
    uint8_t *du = mp_image_pixel_ptr(dst, 1, rc.x0, rc.y0);
    uint8_t *dv = mp_image_pixel_ptr(dst, 2, rc.x0, rc.y0);
    const uint8_t *by = NULL, *bu = NULL, *bv = NULL;
    if (src) {
        int x = rc.x0 - video.x0, y = rc.y0 - video.y0;
        by = mp_image_pixel_ptr(src, 0, x, y);
        bu = mp_image_pixel_ptr(src, 1, x, y);
        bv = mp_image_pixel_ptr(src, 2, x, y);
    }

    int width = mp_rect_w(rc), height = mp_rect_h(rc);
    for (int y = 0; y < height; y += 2) {
        const uint8_t *bgra[2] = {rgba + (ptrdiff_t)y * overlay->stride[0]};
        bgra[1] = bgra[0] + overlay->stride[0];
        uint8_t *luma[2] = {dy + (ptrdiff_t)y * dst->stride[0]};
        luma[1] = luma[0] + dst->stride[0];
        const uint8_t *base_y[2] = {NULL, NULL};
        if (src) {
            base_y[0] = by + (ptrdiff_t)y * src->stride[0];
            base_y[1] = base_y[0] + src->stride[0];
        }
        uint8_t *u = du + (ptrdiff_t)(y / 2) * dst->stride[1];
        uint8_t *v = dv + (ptrdiff_t)(y / 2) * dst->stride[2];
        const uint8_t *base_u = src ? bu + (ptrdiff_t)(y / 2) * src->stride[1] : NULL;
        const uint8_t *base_v = src ? bv + (ptrdiff_t)(y / 2) * src->stride[2] : NULL;

        for (int x = 0; x < width; x += 2) {
            int b = 0, g = 0, r = 0, a = 0;
            for (int row = 0; row < 2; row++) {
                for (int col = x; col < x + 2; col++) {
                    const uint8_t *px = bgra[row] + 4 * col;
                    if (!px[3])
                        continue;
                    int alpha = px[3] + (px[3] >> 7);
                    int base = src ? base_y[row][col] : 16;
                    // Limited-range BT.709 RGB-to-YCbCr in Q8.
                    luma[row][col] = (base * (256 - alpha) + 16 * alpha +
                                     47 * px[2] + 157 * px[1] + 16 * px[0] + 128) >> 8;
                    b += px[0];
                    g += px[1];
                    r += px[2];
                    a += alpha;
                }
            }
            if (a) {
                int cx = x / 2;
                int cb = src ? base_u[cx] : 128;
                int cr = src ? base_v[cx] : 128;
                // Average the four premultiplied chroma contributions and
                // leave the uncovered fraction of the original sample.
                u[cx] = (cb * (1024 - a) + 128 * a + 112 * b - 86 * g - 26 * r + 512) >> 10;
                v[cx] = (cr * (1024 - a) + 128 * a + 112 * r - 102 * g - 10 * b + 512) >> 10;
            }
        }
    }
}

static void align_osd_rects(struct osd_compositor *c, int num_active)
{
    struct mp_rect *active = c->rects;
    // Rounding out to chroma blocks can make disjoint rectangles overlap.
    // Merge such rectangles before touching any shared sample.
    int count = 0;
    for (int n = 0; n < num_active; n++) {
        struct mp_rect rc = active[n];
        rc.x0 = MP_ALIGN_DOWN(rc.x0, 2);
        rc.y0 = MP_ALIGN_DOWN(rc.y0, 2);
        rc.x1 = MP_ALIGN_UP(rc.x1, 2);
        rc.y1 = MP_ALIGN_UP(rc.y1, 2);

        for (int i = 0; i < count;) {
            struct mp_rect overlap = rc;
            if (mp_rect_intersection(&overlap, &active[i])) {
                mp_rect_union(&rc, &active[i]);
                active[i] = active[--count];
                i = 0;
            } else {
                i++;
            }
        }
        active[count++] = rc;
    }

    c->num_rects = count;
}

static bool compose_osd(struct osd_compositor *c, struct sub_bitmap_list *osd)
{
    if (c->image && c->change_id == osd->change_id &&
        c->image->w == osd->w && c->image->h == osd->h)
        return true;

    int num_active, num_modified;
    c->image = mp_draw_sub_overlay(c->cache, osd, c->rects, MP_ARRAY_SIZE(c->rects),
                                  &num_active, NULL, 0, &num_modified);
    if (!c->image)
        return false;

    align_osd_rects(c, num_active);
    c->change_id = osd->change_id;
    return true;
}

static bool draw_yu12_osd(struct osd_compositor *c, struct mp_image *dst,
                          struct mp_image *base, struct mp_rect video,
                          struct sub_bitmap_list *osd)
{
    if (!compose_osd(c, osd))
        return false;

    struct mp_image *overlay = c->image;
    for (int n = 0; n < c->num_rects; n++) {
        struct mp_rect rc = c->rects[n];
        struct mp_rect inside = rc;
        if (base && mp_rect_intersection(&inside, &video)) {
            blend_yu12_rect(dst, base, video, overlay, inside);
            struct mp_rect borders[4];
            int num_borders = mp_rect_subtract(&rc, &inside, borders);
            for (int i = 0; i < num_borders; i++)
                blend_yu12_rect(dst, NULL, video, overlay, borders[i]);
        } else {
            blend_yu12_rect(dst, NULL, video, overlay, rc);
        }
    }
    return true;
}

static bool osd_rejected(struct priv *p, struct framebuffer *video,
                         const struct osd_layout *layout)
{
    const struct osd_layout *rejected = &p->rejected.layout;
    if (p->rejected.video_w != video->width || p->rejected.video_h != video->height ||
        layout->count != rejected->count)
        return false;
    for (int i = 0; i < layout->count; i++) {
        if (mp_rect_w(layout->rects[i]) < mp_rect_w(rejected->rects[i]) ||
            mp_rect_h(layout->rects[i]) < mp_rect_h(rejected->rects[i]))
            return false;
    }
    return true;
}

static void reject_osd(struct priv *p, struct framebuffer *video,
                       const struct osd_layout *layout)
{
    p->rejected.video_w = video->width;
    p->rejected.video_h = video->height;
    p->rejected.layout = *layout;
}

static bool allocate_osd_buffer(struct vo *vo, void *owner, struct mp_osd_res res,
                                struct osd_buffer *slot, struct mp_rect rect,
                                uint32_t format)
{
    int w = mp_rect_w(rect), h = mp_rect_h(rect);
    if (slot->fb && slot->format == format && slot->fb->width >= w && slot->fb->height >= h)
        return true;

    // Round capacity up to keep small text/animation changes from allocating
    // new buffers. Only the exact visible bounds are fetched by the HVS.
    w = MPMIN(MP_ALIGN_UP(w, 64), res.w);
    h = MPMIN(MP_ALIGN_UP(h, 64), res.h);
    talloc_free(slot->fb);
    // VC4 zero-initializes dumb buffers, including those from its BO cache.
    slot->fb = setup_framebuffer(vo, owner, w, h, format);
    slot->format = format;
    slot->num_rects = 0;
    return slot->fb != NULL;
}

static struct osd_buffer *prepare_osd_buffer(struct vo *vo, int band, struct mp_rect rect)
{
    struct priv *p = vo->priv;
    int w = mp_rect_w(rect), h = mp_rect_h(rect);
    struct osd_buffer *spare = NULL;
    const struct osd_scanout *leased = &p->scanout.overlay;
    int slots = vo->opts->swapchain_depth + 1 + !!p->scanout.shared;
    for (int n = 0; n < slots; n++) {
        struct osd_buffer *slot = &p->osd_bufs[band][n];
        struct framebuffer *fb = slot->fb;
        if (fb && ((band < leased->layout.count && leased->fbs[band] == fb) ||
                   framebuffer_queued(p, fb)))
            continue;
        if (fb && fb->width >= w && fb->height >= h)
            return slot;
        if (!spare || (!spare->fb && fb))
            spare = slot;
    }
    if (!spare)
        return NULL;

    if (p->uploaded_osd.fbs[band] == spare->fb)
        p->uploaded_osd.layout.count = 0;
    return allocate_osd_buffer(vo, vo->drm->fb_ctx, p->display_osd, spare, rect,
                               DRM_FORMAT_ARGB8888)
        ? spare : NULL;
}

static int64_t osd_area(struct mp_rect rect)
{
    return (int64_t)mp_rect_w(rect) * mp_rect_h(rect);
}

static struct osd_layout osd_bounds(const struct osd_compositor *c, bool split_planes)
{
    struct mp_rect bounds = c->rects[0];
    for (int n = 1; n < c->num_rects; n++)
        mp_rect_union(&bounds, &c->rects[n]);
    struct osd_layout best = {.rects = {bounds}, .count = 1};
    if (!split_planes || c->num_rects < 2)
        return best;

    // VC4 fetches every pixel in each rectangle, even where alpha is zero.
    // Separate top and bottom so a sparse UI doesn't incur a full-screen read.
    // Between two active Y edges the widths are constant and the cost is
    // linear, so the cheapest partition is at an active edge.
    int64_t best_area = osd_area(bounds);
    for (int n = 0; n < c->num_rects; n++) {
        int edges[] = {c->rects[n].y0, c->rects[n].y1};
        for (int j = 0; j < MP_ARRAY_SIZE(edges); j++) {
            int split = edges[j];
            if (split <= bounds.y0 || split >= bounds.y1)
                continue;
            struct mp_rect bands[DRM_OSD_PLANES] = {0};
            for (int i = 0; i < c->num_rects; i++) {
                struct mp_rect r = c->rects[i];
                if (r.y0 < split) {
                    struct mp_rect top = {r.x0, r.y0, r.x1, MPMIN(r.y1, split)};
                    if (mp_rect_w(bands[0]))
                        mp_rect_union(&bands[0], &top);
                    else
                        bands[0] = top;
                }
                if (r.y1 > split) {
                    struct mp_rect bottom = {r.x0, MPMAX(r.y0, split), r.x1, r.y1};
                    if (mp_rect_w(bands[1]))
                        mp_rect_union(&bands[1], &bottom);
                    else
                        bands[1] = bottom;
                }
            }
            int64_t area = osd_area(bands[0]) + osd_area(bands[1]);
            if (area < best_area) {
                best = (struct osd_layout){.rects = {bands[0], bands[1]}, .count = 2};
                best_area = area;
            }
        }
    }
    return best;
}

static void pack_ar12(uint8_t *dst, const uint8_t *src, int pixels)
{
    // Round each already-premultiplied BGRA component (including alpha)
    // independently to the nearest multiple of 17. This keeps RGB <= A.
#if defined(__aarch64__) && defined(__ARM_NEON) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    const uint8x16_t bias = vdupq_n_u8(8);
    const uint16x8_t mask = vdupq_n_u16(15);
    for (; pixels >= 4; pixels -= 4, src += 16, dst += 8) {
        uint8x16_t biased = vqaddq_u8(vld1q_u8(src), bias);
        // floor(n / 17) == (n - (n >> 4)) >> 4 on 0..255. Saturation
        // above doesn't alter the result: inputs 255..263 all round to 15.
        uint8x16_t nibbles = vshrq_n_u8(vsubq_u8(biased, vshrq_n_u8(biased, 4)), 4);
        uint16x8_t pairs = vreinterpretq_u16_u8(nibbles);
        uint16x8_t packed = vsraq_n_u16(vandq_u16(pairs, mask), pairs, 4);
        vst1_u8(dst, vmovn_u16(packed));
    }
#endif
    for (; pixels; pixels--, src += 4, dst += 2) {
        dst[0] = (src[0] + 8) / 17 | ((src[1] + 8) / 17) << 4;
        dst[1] = (src[2] + 8) / 17 | ((src[3] + 8) / 17) << 4;
    }
}

static void copy_osd_rect(const struct osd_compositor *c, struct osd_buffer *buffer,
                          struct mp_rect local, struct mp_rect bounds)
{
    struct framebuffer *fb = buffer->fb;
    bool ar12 = buffer->format == DRM_FORMAT_ARGB4444;
    int bytes = ar12 ? 2 : 4;
    uint8_t *dst = fb->map + (ptrdiff_t)local.y0 * fb->pitches[0] + local.x0 * bytes;
    const uint8_t *src = mp_image_pixel_ptr(c->image, 0, local.x0 + bounds.x0,
                                            local.y0 + bounds.y0);
    int w = mp_rect_w(local), h = mp_rect_h(local);
    ptrdiff_t stride = c->image->stride[0];
    if (ar12) {
        for (int y = 0; y < h; y++)
            pack_ar12(dst + (ptrdiff_t)y * fb->pitches[0],
                      src + (ptrdiff_t)y * stride, w);
    } else {
        memcpy_pic(dst, src, w * bytes, h, fb->pitches[0], stride);
    }
}

static int osd_local_rects(const struct osd_compositor *c, struct mp_rect bounds,
                           struct mp_rect local[OSD_RECTS])
{
    int num_rects = 0;
    for (int n = 0; n < c->num_rects; n++) {
        struct mp_rect r = c->rects[n];
        if (mp_rect_intersection(&r, &bounds)) {
            local[num_rects++] = (struct mp_rect){r.x0 - bounds.x0, r.y0 - bounds.y0,
                                                r.x1 - bounds.x0, r.y1 - bounds.y0};
        }
    }
    return num_rects;
}

static void write_osd_buffer(const struct osd_compositor *c, struct osd_buffer *buffer,
                             struct mp_rect bounds)
{
    struct framebuffer *fb = buffer->fb;
    int bytes = buffer->format == DRM_FORMAT_ARGB4444 ? 2 : 4;
    struct mp_rect local[OSD_RECTS];
    int num_rects = osd_local_rects(c, bounds, local);

    // Clear only the old footprints that aren't wholly overwritten below.
    // Clear even outside the new crop, so a later growing crop is clean.
    for (int n = 0; n < buffer->num_rects; n++) {
        struct mp_rect old = buffer->rects[n];
        bool overwritten = false;
        for (int i = 0; i < num_rects; i++) {
            struct mp_rect r = local[i];
            if (r.x0 <= old.x0 && r.y0 <= old.y0 && r.x1 >= old.x1 && r.y1 >= old.y1) {
                overwritten = true;
                break;
            }
        }
        if (!overwritten) {
            uint8_t *dst = fb->map + (ptrdiff_t)old.y0 * fb->pitches[0] + old.x0 * bytes;
            memset_pic(dst, 0, mp_rect_w(old) * bytes, mp_rect_h(old), fb->pitches[0]);
        }
    }

    for (int n = 0; n < num_rects; n++) {
        copy_osd_rect(c, buffer, local[n], bounds);
        buffer->rects[n] = local[n];
    }
    buffer->num_rects = num_rects;
}

static struct osd_scanout upload_osd(struct vo *vo, struct framebuffer *video,
                                     struct sub_bitmap_list *osd)
{
    struct priv *p = vo->priv;
    if (p->uploaded_osd.layout.count && p->upload_id == osd->change_id) {
        if (osd_rejected(p, video, &p->uploaded_osd.layout))
            return (struct osd_scanout){0};
        return p->uploaded_osd;
    }

    struct osd_compositor *c = &p->osd_rendered;
    if (!c->cache)
        c->cache = mp_draw_sub_alloc(p, vo->global);
    if (!compose_osd(c, osd) || !c->num_rects)
        return (struct osd_scanout){0};
    struct osd_scanout next = {.layout = osd_bounds(c, vo->drm->osd_planes[1] != NULL)};
    if (osd_rejected(p, video, &next.layout))
        return (struct osd_scanout){0};

    struct osd_buffer *buffers[DRM_OSD_PLANES];
    for (int n = 0; n < next.layout.count; n++) {
        buffers[n] = prepare_osd_buffer(vo, n, next.layout.rects[n]);
        if (!buffers[n]) {
            reject_osd(p, video, &next.layout);
            return (struct osd_scanout){0};
        }
    }
    for (int n = 0; n < next.layout.count; n++) {
        struct mp_rect rect = next.layout.rects[n];
        struct osd_buffer *buffer = buffers[n];
        write_osd_buffer(c, buffer, rect);
        next.fbs[n] = buffer->fb;
        MP_TRACE(vo, "Uploaded OSD FB %" PRIu32 " (%dx%d at %d,%d), %d active regions\n",
                 buffer->fb->id, mp_rect_w(rect), mp_rect_h(rect), rect.x0, rect.y0,
                 buffer->num_rects);
    }
    p->upload_id = osd->change_id;
    p->uploaded_osd = next;
    return next;
}

static bool band_is_ass(const struct sub_bitmap_list *osd, struct mp_rect band)
{
    // Keep BGRA artwork at full precision, including the text composited
    // over it. Only bands made entirely of ASS masks use packed color.
    for (int n = 0; n < osd->num_items; n++) {
        const struct sub_bitmaps *item = osd->items[n];
        if (item->format == SUBBITMAP_LIBASS)
            continue;
        for (int i = 0; i < item->num_parts; i++) {
            const struct sub_bitmap *b = &item->parts[i];
            struct mp_rect r = {b->x, b->y, b->x + b->dw, b->y + b->dh};
            if (mp_rect_intersection(&r, &band))
                return false;
        }
    }
    return true;
}

static void damage_async_osd_buffers(struct osd_worker *q, const struct mp_rect *mod,
                                     int count)
{
    for (int band = 0; band < DRM_OSD_PLANES; band++) {
        for (int n = 0; n < q->num_slots; n++) {
            struct async_osd_buffer *b = &q->buffers[band][n];
            for (int i = 0; i < count; i++) {
                struct mp_rect r = mod[i];
                if (!mp_rect_intersection(&r, &b->bounds))
                    continue;
                if (mp_rect_w(b->damage))
                    mp_rect_union(&b->damage, &r);
                else
                    b->damage = r;
            }
        }
    }
}

static bool async_osd_buffer_live(struct osd_worker *q, int band, struct framebuffer *fb)
{
    for (int n = 0; n < q->num_slots; n++) {
        struct osd_slot *slot = &q->slots[n];
        // Only the mailbox may gain its first reference while we build. For
        // all other slots, a queued flip, the latest UI or a screenshot
        // lease keeps its ref until its last reader is finished.
        if ((slot == q->ready || atomic_load_explicit(&slot->refs, memory_order_acquire)) &&
            slot->scanout.layout.count > band && slot->scanout.fbs[band] == fb)
            return true;
    }
    return false;
}

static struct framebuffer *prepare_async_osd_band(struct osd_worker *q, struct osd_job job,
                                                   int band, struct mp_rect rect,
                                                   uint32_t format)
{
    struct async_osd_buffer *partial = NULL, *fit = NULL, *spare = NULL;
    int64_t least_damage = INT64_MAX;
    for (int n = 0; n < q->num_slots; n++) {
        struct async_osd_buffer *b = &q->buffers[band][n];
        struct framebuffer *fb = b->buffer.fb;
        bool same_crop = fb && b->buffer.format == format &&
                         mp_rect_equals(&b->bounds, &rect);
        // An unchanged band can be shared by any number of results without
        // touching the framebuffer, including buffers pinned for captures.
        if (same_crop && !mp_rect_w(b->damage))
            return fb;
        if (fb && async_osd_buffer_live(q, band, fb))
            continue;

        if (same_crop && osd_area(b->damage) < least_damage) {
            partial = b;
            least_damage = osd_area(b->damage);
        }
        if (!fit && fb && b->buffer.format == format &&
            fb->width >= mp_rect_w(rect) && fb->height >= mp_rect_h(rect))
            fit = b;
        if (!spare || (!spare->buffer.fb && fb))
            spare = b;
    }

    struct osd_compositor *c = &q->compositor;
    struct async_osd_buffer *b = partial ? partial : fit ? fit : spare;
    mp_assert(b);
    if (partial) {
        struct mp_rect r = b->damage;
        r.x0 -= rect.x0;
        r.x1 -= rect.x0;
        r.y0 -= rect.y0;
        r.y1 -= rect.y0;
        copy_osd_rect(c, &b->buffer, r, rect);
        b->buffer.num_rects = osd_local_rects(c, rect, b->buffer.rects);
    } else {
        if (!allocate_osd_buffer(q->vo, q->fb_ctx, job.res, &b->buffer, rect, format)) {
            b->bounds = b->damage = (struct mp_rect){0};
            return NULL;
        }
        write_osd_buffer(c, &b->buffer, rect);
    }
    b->bounds = rect;
    b->damage = (struct mp_rect){0};
    struct framebuffer *fb = b->buffer.fb;
    MP_TRACE(q->vo, "Prepared OSD FB %" PRIu32 " (%s %dx%d at %d,%d), %d active regions%s\n",
             fb->id, format == DRM_FORMAT_ARGB4444 ? "AR12" : "AR24",
             mp_rect_w(rect), mp_rect_h(rect), rect.x0, rect.y0, b->buffer.num_rects,
             partial ? ", partial update" : "");
    return fb;
}

static struct osd_slot *build_async_osd(struct osd_worker *q, struct osd_job job)
{
    struct vo *vo = q->vo;
    struct sub_bitmap_list *osd = osd_render(vo->osd, job.res, MP_NOPTS_VALUE,
                                             OSD_DRAW_OSD_ONLY, mp_draw_sub_formats);
    int64_t change_id = osd->change_id;
    if (q->ready && q->ready->epoch == job.epoch && q->ready->change_id == change_id) {
        talloc_free(osd);
        return NULL;
    }

    struct osd_slot *slot = NULL;
    for (int n = 0; n < q->num_slots; n++) {
        struct osd_slot *candidate = &q->slots[n];
        if (candidate != q->ready &&
            atomic_load_explicit(&candidate->refs, memory_order_acquire) == 0)
        {
            slot = candidate;
            break;
        }
    }
    // The mailbox and VO queue can't hold every slot at once.
    mp_assert(slot);

    slot->epoch = job.epoch;
    slot->change_id = change_id;
    slot->scanout = (struct osd_scanout){0};
    slot->failed = false;
    if (!osd->num_items) {
        talloc_free(osd);
        return slot;
    }

    struct osd_compositor *c = &q->compositor;
    if (!c->cache)
        c->cache = mp_draw_sub_alloc(q, vo->global);
    struct mp_rect mod[OSD_RECTS];
    int num_active, num_modified;
    c->image = mp_draw_sub_overlay_delta(c->cache, q->previous, osd, c->rects,
                                        MP_ARRAY_SIZE(c->rects), &num_active, mod,
                                        MP_ARRAY_SIZE(mod), &num_modified);
    if (!c->image) {
        talloc_free(osd);
        slot->failed = true;
        return slot;
    }

    talloc_free(q->previous);
    q->previous = talloc_steal(q, osd);
    align_osd_rects(c, num_active);
    damage_async_osd_buffers(q, mod, num_modified);
    if (!c->num_rects)
        return slot;

    struct osd_scanout next = {.layout = osd_bounds(c, job.split)};
    for (int n = 0; n < next.layout.count; n++) {
        struct mp_rect rect = next.layout.rects[n];
        unsigned int bit = 1U << n;
        if ((job.ar12_mask & ~q->ar12_failed & bit) && band_is_ass(osd, rect)) {
            next.fbs[n] = prepare_async_osd_band(q, job, n, rect, DRM_FORMAT_ARGB4444);
            if (next.fbs[n])
                next.ar12_mask |= bit;
            else
                q->ar12_failed |= bit;
        }
        if (!next.fbs[n]) {
            next.fbs[n] = prepare_async_osd_band(q, job, n, rect, DRM_FORMAT_ARGB8888);
            if (!next.fbs[n]) {
                slot->failed = true;
                return slot;
            }
        }
    }
    slot->scanout = next;
    return slot;
}

static MP_THREAD_VOID osd_worker_thread(void *ptr)
{
    struct osd_worker *q = ptr;
    mp_thread_set_name("vo/drm-osd");
    mp_mutex_lock(&q->lock);
    while (!q->stop) {
        if (!q->pending) {
            mp_cond_wait(&q->wakeup, &q->lock);
            continue;
        }
        struct osd_job job = q->job;
        q->pending = false;
        mp_mutex_unlock(&q->lock);

        if (job.startup)
            MP_VERBOSE(q->vo, "DRM startup OSD worker preparing generation=%" PRIu64 "\n",
                       job.generation);
        struct osd_slot *slot = build_async_osd(q, job);

        mp_mutex_lock(&q->lock);
        // Retain the last completed result while the next job renders.
        // If a newer request arrived during this job, don't flash the old UI.
        if (!q->pending) {
            if (slot)
                q->ready = slot;
            q->ready_generation = job.generation;
            if (q->startup_waiting)
                mp_cond_signal(&q->wakeup);
        }
    }
    mp_mutex_unlock(&q->lock);
    MP_THREAD_RETURN();
}

static struct osd_worker *create_osd_worker(struct vo *vo)
{
    struct priv *p = vo->priv;
    struct osd_worker *q = talloc_zero(p, struct osd_worker);
    q->vo = vo;
    q->num_slots = MP_ARRAY_SIZE(q->slots) - !p->scanout.shared;
    // The worker allocates beneath its own node. Release its GEM objects
    // with the other buffers after restoring the CRTC and before closing DRM.
    q->fb_ctx = talloc_new(vo->drm->fb_ctx);
    for (int n = 0; n < q->num_slots; n++)
        atomic_init(&q->slots[n].refs, 0);
    mp_mutex_init(&q->lock);
    mp_cond_init(&q->wakeup);
    if (!mp_thread_create(&q->thread, osd_worker_thread, q)) {
        MP_VERBOSE(vo, "DRM asynchronous OSD worker enabled\n");
        return q;
    }

    MP_VERBOSE(vo, "Cannot start DRM OSD worker; drawing OSD inline\n");
    mp_cond_destroy(&q->wakeup);
    mp_mutex_destroy(&q->lock);
    talloc_free(q->fb_ctx);
    talloc_free(q);
    return NULL;
}

static void stop_osd_worker(struct osd_worker *q)
{
    if (!q)
        return;

    mp_mutex_lock(&q->lock);
    q->stop = true;
    mp_cond_signal(&q->wakeup);
    mp_mutex_unlock(&q->lock);
    mp_thread_join(q->thread);
    mp_cond_destroy(&q->wakeup);
    mp_mutex_destroy(&q->lock);
}

static struct osd_slot *ready_osd(struct osd_worker *q, uint64_t epoch,
                                  uint64_t generation)
{
    struct osd_slot *slot = q->ready;
    return slot && slot->epoch == epoch && q->ready_generation == generation
        ? slot : NULL;
}

static bool startup_osd_current(struct vo *vo, uint64_t frame, uint64_t generation)
{
    uint64_t current;
    return vo_is_paused_frame(vo, frame) &&
           osd_get_ui_generation(vo->osd, &current) && current == generation;
}

static bool lock_osd_mailbox(struct osd_worker *q, uint64_t frame,
                             uint64_t generation, int64_t deadline)
{
    while (mp_mutex_trylock(&q->lock)) {
        if (!deadline)
            return false;
        int64_t left = deadline - mp_time_ns();
        if (left <= 0 || !startup_osd_current(q->vo, frame, generation))
            return false;
        mp_sleep_ns(MPMIN(left, MP_TIME_US_TO_NS(250)));
    }
    return true;
}

static bool prepare_async_osd(struct vo *vo, struct vo_frame *frame,
                              struct drm_frame *next, bool first_video)
{
    struct priv *p = vo->priv;
    struct osd_worker *q = p->osd_worker;
    uint64_t generation;
    bool redraw = frame->still || frame->redraw;
    if (!q || p->osd_async_failed || !async_osd_layout(p) ||
        (redraw && p->startup_osd_frame != frame->frame_id) ||
        !frame->current || !prefetch_layout(p, frame->current) ||
        !osd_get_ui_generation(vo->osd, &generation) ||
        (redraw && (p->osd_requested_generation != generation ||
                    !vo_is_paused_frame(vo, frame->frame_id))))
    {
        leave_async_osd(p);
        return false;
    }

    refresh_osd_planes(vo);
    if (!vo->drm->osd_planes[0]) {
        leave_async_osd(p);
        return false;
    }
    if (p->startup_osd_frame && p->osd_requested_generation != generation)
        leave_async_osd(p);
    p->osd_async_live = true;

    // Only the first real paused frame may wait, and only for one refresh.
    // Running frames and paused redraws keep the nonblocking mailbox path.
    int64_t deadline = first_video && !redraw &&
                       vo_is_paused_frame(vo, frame->frame_id)
        ? mp_time_ns() + p->prefetch_interval : 0;
    if ((!p->osd_latest || p->osd_accepted_generation != generation) &&
        lock_osd_mailbox(q, frame->frame_id, generation, deadline))
    {
        if (!p->osd_requested || p->osd_requested_generation != generation) {
            q->job = (struct osd_job){
                .res = p->display_osd,
                .epoch = p->osd_epoch,
                .generation = generation,
                .ar12_mask = p->prefetch_interval >= MP_TIME_S_TO_NS(1.0 / 61) &&
                             p->prefetch_interval <= MP_TIME_S_TO_NS(1.0 / 59)
                    ? p->osd_ar12_mask : 0,
                .split = vo->drm->osd_planes[1] != NULL,
                .startup = deadline != 0,
            };
            p->osd_requested_generation = generation;
            p->osd_requested = true;
            q->pending = true;
            mp_cond_signal(&q->wakeup);
        }
        struct osd_slot *slot = ready_osd(q, p->osd_epoch, generation);
        const char *startup_result = NULL;
        if (deadline) {
            p->startup_osd_frame = frame->frame_id;
            q->startup_waiting = true;
            while (!slot && !q->stop &&
                   startup_osd_current(vo, frame->frame_id, generation))
            {
                int64_t now = mp_time_ns();
                if (now >= deadline)
                    break;
                mp_cond_timedwait_until(&q->wakeup, &q->lock,
                                        MPMIN(deadline, now + MP_TIME_MS_TO_NS(1)));
                slot = ready_osd(q, p->osd_epoch, generation);
            }
            q->startup_waiting = false;
            bool cancelled = q->stop || !startup_osd_current(vo, frame->frame_id, generation);
            if (cancelled) {
                p->startup_osd_frame = 0;
                slot = NULL;
            }
            startup_result = cancelled ? "cancelled" : !slot ? "timed out" :
                slot->failed ? "failed" : slot->scanout.layout.count ? "ready" : "empty";
        }
        if (slot) {
            if (slot != p->osd_latest) {
                unref_osd_slot(&p->osd_latest);
                p->osd_latest = ref_osd_slot(slot);
            }
            p->osd_accepted_generation = generation;
        }
        mp_mutex_unlock(&q->lock);
        if (startup_result)
            MP_VERBOSE(vo, "DRM startup OSD %s generation=%" PRIu64 "\n",
                       startup_result, generation);
    }

    struct osd_slot *latest = p->osd_latest;
    if (latest) {
        if (latest->failed) {
            p->osd_async_failed = true;
            leave_async_osd(p);
            return false;
        }
        if (latest->scanout.layout.count) {
            if (osd_rejected(p, next->video, &latest->scanout.layout))
                return false;
            if (redraw)
                MP_VERBOSE(vo, "DRM startup OSD reused on paused redraw\n");
            next->overlay = latest->scanout;
            next->osd_slot = ref_osd_slot(latest);
        }
    }
    return true;
}

static struct sub_bitmap_list *render_osd(struct vo *vo, struct mp_osd_res res,
                                          struct mp_image *input)
{
    return osd_render(vo->osd, res, input ? input->pts : 0, 0, mp_draw_sub_formats);
}

static struct sub_bitmap_list *prepare_osd(struct vo *vo, struct mp_image *input,
                                           struct drm_frame *next)
{
    struct priv *p = vo->priv;
    refresh_osd_planes(vo);
    if (!vo->drm->osd_planes[0])
        return render_osd(vo, p->osd, input);

    if (p->native_osd_id) {
        // Avoid alternating ASS sizes on a scaled video surface after a
        // rejected layout. Try again when the native OSD actually changes.
        struct sub_bitmap_list *native = render_osd(vo, p->osd, input);
        if (!native->num_items)
            p->native_osd_id = 0;
        if (!native->num_items || native->change_id == p->native_osd_id)
            return native;
        talloc_free(native);
        p->native_osd_id = 0;
    }

    struct sub_bitmap_list *osd = render_osd(vo, p->display_osd, input);
    if (!osd->num_items)
        return osd;
    next->overlay = upload_osd(vo, next->video, osd);
    if (!next->overlay.layout.count && (osd->w != p->osd.w || osd->h != p->osd.h)) {
        talloc_free(osd);
        osd = render_osd(vo, p->osd, input);
        p->native_osd_id = osd->num_items ? osd->change_id : 0;
    }
    return osd;
}

static bool draw_image(struct vo *vo, const struct video_layout *layout,
                       struct mp_image *mpi, struct framebuffer *buf,
                       bool prefetched, struct sub_bitmap_list *osd)
{
    struct priv *p = vo->priv;
    struct mp_image mapped = framebuffer_image(&layout->target, buf);
    struct mp_image src;
    if (mpi) {
        src = *mpi;
        mp_image_crop_rc(&src, layout->src);
    }

    const bool yu12 = p->drm_format == DRM_FORMAT_YUV420;
    enum render_mode mode = mpi ? get_render_mode(&src.params, &layout->target)
                                : RENDER_COPY;
    bool sparse_osd = yu12 && mapped.params.repr.sys == PL_COLOR_SYSTEM_BT_709 &&
        mapped.params.repr.levels == PL_COLOR_LEVELS_LIMITED;
    struct mp_image *out = &mapped;
    // The scaler and general OSD renderer cannot work write-only.
    if (!yu12 || mode != RENDER_COPY || (osd && osd->num_items && !sparse_osd)) {
        if (!p->cur_frame || p->cur_frame->w != mapped.w ||
            p->cur_frame->h != mapped.h) {
            talloc_free(p->cur_frame);
            p->cur_frame = mp_image_alloc(p->imgfmt, mapped.w, mapped.h);
        }
        if (!p->cur_frame)
            goto fail;
        out = p->cur_frame;
        mp_image_set_params(out, &mapped.params);
    }

    if (mpi) {
        struct mp_image dst = *out;
        mp_image_crop_rc(&dst, layout->dst);
        if (mode == RENDER_COPY) {
            if (!prefetched || out != &mapped)
                mp_image_copy(&dst, &src);
        } else if (mode == RENDER_601_TO_709) {
            convert_601_to_709(&dst, &src);
        } else if (mp_sws_scale(p->sws, &dst, &src) < 0) {
            MP_ERR(vo, "Failed to scale DRM frame\n");
            goto fail;
        }
        mp_image_clear_rc_inv(out, layout->dst);
    } else {
        mp_image_clear(out, 0, 0, out->w, out->h);
    }
    if (!yu12) {
        osd_draw_on_image(vo->osd, layout->osd, mpi ? mpi->pts : 0, 0, out);
    } else if (osd && osd->num_items) {
        struct osd_compositor *c = &p->osd_rendered;
        if (!c->cache)
            c->cache = mp_draw_sub_alloc(p, vo->global);
        bool ok;
        if (sparse_osd) {
            struct mp_image *base = mpi ? &src : NULL;
            struct mp_rect video = layout->dst;
            if (out != &mapped) {
                // Blend the converted frame and its borders in place while
                // they're still cached, before the single copy to GEM.
                base = out;
                video = (struct mp_rect){0, 0, out->w, out->h};
            }
            ok = draw_yu12_osd(c, out, base, video, osd);
        } else {
            // The general renderer can replace the overlay owned by this cache.
            c->image = NULL;
            ok = mp_draw_sub_bitmaps(c->cache, out, osd);
        }
        if (!ok)
            MP_WARN(vo, "Failed rendering OSD\n");
    }
    if (out != &mapped)
        mp_image_copy(&mapped, out);
    return true;

fail:
    return false;
}

static void free_fallback(struct drm_frame *frame)
{
    mp_image_unrefp(&frame->soft_input);
    TA_FREEP(&frame->soft_osd);
}

static void remove_queued_frame(struct priv *p, unsigned int idx)
{
    struct framebuffer *video = p->fb_queue[idx].video;
    struct photo_atlas *photo = p->fb_queue[idx].photo;
    unref_osd_slot(&p->fb_queue[idx].osd_slot);
    MP_TARRAY_REMOVE_AT(p->fb_queue, p->fb_queue_len, idx);
    if (!photo || video != photo->fb)
        retire_scanout_video(p, video);
    unref_photo(&photo);
}

static void discard_unsubmitted_photos(struct priv *p)
{
    // Keep ownership of any atlas still scanned out or submitted to KMS.
    unsigned int keep = p->flip_pending ? 2 : 1;
    for (unsigned int n = p->fb_queue_len; n > keep; n--) {
        if (p->fb_queue[n - 1].photo)
            remove_queued_frame(p, n - 1);
    }
    p->photo_retry_ns = 0;
}

// If KMS cannot place external OSD on an overlay plane, use the normal
// compositor on a scratch copy of just this viewport, never on the atlas.
static bool draw_photo_fallback(struct vo *vo, struct drm_frame *next, struct photo_crop crop)
{
    struct priv *p = vo->priv;
    int x = crop.x >> 16, y = crop.y >> 16;
    struct mp_image src = framebuffer_image(&p->target_params, next->photo->fb);
    mp_image_crop(&src, x, y, x + crop.w, y + crop.h);
    int idx = prepare_framebuffer(vo, src.w, src.h, -1);
    if (idx < 0)
        return false;
    struct video_layout layout = {
        .src = {0, 0, src.w, src.h},
        .dst = {0, 0, src.w, src.h},
        .osd = p->display_osd,
        .target = src.params,
    };
    layout.osd.display_par *= src.w / (double)layout.osd.w * layout.osd.h / src.h;
    layout.osd.w = src.w;
    layout.osd.h = src.h;
    struct sub_bitmap_list *osd = render_osd(vo, layout.osd, NULL);
    struct framebuffer *fb = p->bufs[idx];
    bool ok = draw_image(vo, &layout, &src, fb, false, osd);
    talloc_free(osd);
    if (!ok)
        return false;

    next->video = fb;
    next->crop = crop;
    next->overlay = (struct osd_scanout){0};
    next->photo_software_osd = true;
    p->front_buf = idx;
    return true;
}

static bool draw_frame(struct vo *vo, struct vo_frame *frame)
{
    struct vo_drm_state *drm = vo->drm;
    struct priv *p = vo->priv;

    if (p->scanout.video)
        reap_scanout(&p->scanout);
    bool show_photo = p->photo && !frame->current;
    if (!show_photo && p->photo_visible)
        discard_unsubmitted_photos(p);
    p->photo_visible = show_photo;
    if (!drm->active || p->fb_queue_len >= MP_ARRAY_SIZE(p->fb_queue))
        return VO_TRUE;

    struct drm_frame next = {.swap = drm->present->swaps + 1};
    if (show_photo) {
        next.photo = ref_photo(p->photo);
        next.video = next.photo->fb;
        refresh_osd_planes(vo);
        struct sub_bitmap_list *osd = render_osd(vo, p->display_osd, NULL);
        if (osd->num_items && drm->osd_planes[0])
            next.overlay = upload_osd(vo, next.video, osd);
        next.photo_software_osd = osd->num_items && !next.overlay.layout.count;
        talloc_free(osd);
    } else if (frame->current && frame->repeat && !frame->redraw &&
               !p->fb_queue[p->fb_queue_len - 1].photo)
    {
        struct drm_frame *prev = &p->fb_queue[p->fb_queue_len - 1];
        next.video = prev->video;
        next.overlay = prev->overlay;
        next.osd_slot = ref_osd_slot(prev->osd_slot);
    } else {
        bool lookahead = can_prefetch(p, frame);
        int idx = take_prefetched(p->copy, frame->frame_id, lookahead);
        bool prefetched = idx >= 0;
        if (!prefetched)
            idx = prepare_framebuffer(vo, p->osd.w, p->osd.h, -1);
        if (idx < 0)
            return VO_TRUE;
        next.video = p->bufs[idx];
        struct video_layout layout = {p->src, p->dst, p->osd, p->target_params};
        struct sub_bitmap_list *osd = NULL;
        bool first_video = frame->current && !p->drew_video;
        p->drew_video |= frame->current != NULL;
        if (p->drm_format == DRM_FORMAT_YUV420 &&
            !prepare_async_osd(vo, frame, &next, first_video))
            osd = prepare_osd(vo, frame->current, &next);
        if (!draw_image(vo, &layout, frame->current, next.video, prefetched,
                        next.overlay.layout.count ? NULL : osd))
        {
            unref_osd_slot(&next.osd_slot);
            talloc_free(osd);
            return VO_TRUE;
        }
        if (lookahead)
            queue_prefetch(vo, frame, idx);
        if (next.overlay.layout.count) {
            // A paused startup will not fill a deeper swapchain.
            if (next.osd_slot && p->startup_osd_frame == frame->frame_id &&
                startup_osd_current(vo, frame->frame_id, p->osd_requested_generation))
                drm->redraw = true;
            next.soft_layout = layout;
            next.soft_osd = osd;
            // Transfer the reference already created for this VO snapshot.
            next.soft_input = frame->current;
            frame->current = frame->frames[0] = NULL;
        } else {
            talloc_free(osd);
        }
        p->front_buf = idx;
    }

    p->fb_queue[p->fb_queue_len++] = next;
    return VO_TRUE;
}

static bool release_decoder_frames(struct vo *vo)
{
    struct priv *p = vo->priv;
    if (p->drm_format != DRM_FORMAT_YUV420)
        return false;

    flush_copy_queue(p->copy);
    // Keep the displayed frame and any flip already in flight. Both use
    // DRM-owned buffers and no longer have software fallback references.
    unsigned int keep = p->flip_pending ? 2 : 1;
    while (p->fb_queue_len > keep) {
        unsigned int idx = p->fb_queue_len - 1;
        free_fallback(&p->fb_queue[idx]);
        remove_queued_frame(p, idx);
    }
    return true;
}

static bool matches_active_osd(struct vo *vo, const struct drm_frame *frame)
{
    struct vo_drm_state *drm = vo->drm;
    struct priv *p = vo->priv;
    const struct osd_scanout *next = &frame->overlay;
    const struct osd_scanout *active = &p->submitted_osd;
    int count = next->layout.count;
    if (!count || drm->osd_plane_mask != (1U << count) - 1 ||
        active->layout.count != count || active->ar12_mask != next->ar12_mask ||
        (frame->photo ? frame->crop.w != drm->width || frame->crop.h != drm->height
                      : !framebuffer_matches(frame->video, drm->width, drm->height)))
        return false;

    for (int n = 0; n < count; n++) {
        if (!mp_rect_equals(&active->layout.rects[n], &next->layout.rects[n]))
            return false;
    }
    return true;
}

static int queue_flip(struct vo *vo, struct drm_frame *frame, bool asynchronous,
                      int64_t target, const struct photo_crop *position)
{
    struct vo_drm_state *drm = vo->drm;
    struct priv *p = vo->priv;
    if (frame->photo) {
        frame->crop = position ? *position
            : photo_crop_at(vo, target, frame->photo_software_osd, NULL);
        if (frame->photo_software_osd && !draw_photo_fallback(vo, frame, frame->crop))
            return -ENOMEM;
    }
    struct framebuffer *fb = frame->video;
    bool cropped = frame->photo && fb == frame->photo->fb;
    int ret;

    if (p->flip_request) {
        const uint32_t flags = DRM_MODE_ATOMIC_NONBLOCK | DRM_MODE_PAGE_FLIP_EVENT;
        refresh_osd_planes(vo);
        struct osd_layout *bounds = &frame->overlay.layout;
        // Only fresh draws own fallback inputs. Repeats may reference the
        // currently displayed or leased primary, which must not be repainted.
        bool redrawable = frame->soft_osd || frame->soft_input;
        bool rejected = redrawable && osd_rejected(p, fb, bounds);
        bool deferred = redrawable && bounds->count &&
                        p->osd_enospc_retry > OSD_RETRY_READY;
        unsigned int ar12 = frame->overlay.ar12_mask;
        bool disabled_ar12 = ar12 & ~p->osd_ar12_mask;
        const struct photo_crop *crop = cropped ? &frame->crop : NULL;
        ret = rejected || deferred ? -ENOSPC : disabled_ar12 ? -EINVAL
            : atomic_flip(vo, fb, crop, &frame->overlay, flags);
        if ((ret == -EINVAL || ret == -ERANGE) && crop && !bounds->count &&
            ((crop->x | crop->y) & 0xFFFF))
        {
            // Other DRM drivers can require integral crop coordinates even
            // when scaling. Keep the same trajectory, aligned for YU12.
            frame->photo->aligned_only = true;
            frame->crop = photo_crop_at(vo, target, false, NULL);
            ret = atomic_flip(vo, fb, crop, &frame->overlay, flags);
        }
        bool active_layout = ret == -ENOSPC && !rejected && !deferred &&
                             matches_active_osd(vo, frame);
        if (asynchronous && !p->photo_retry_ns && (ret == -EBUSY || active_layout))
            return -EAGAIN;
        if (active_layout && !asynchronous) {
            // The previous flip demonstrated this layout fits. Give the
            // kernel's atomic cleanup a chance to release its LBM references.
            // Even after a late wakeup, one commit is much cheaper than
            // repainting the entire video in software on the VO thread.
            mp_sleep_ns(MP_TIME_US_TO_NS(500));
            ret = atomic_flip(vo, fb, crop, &frame->overlay, flags);
            if (!ret)
                MP_VERBOSE(vo, "DRM OSD flip recovered after ENOSPC retry\n");
        }
        if (ret && bounds->count && redrawable) {
            // The real atomic commit validates the combined plane load, not
            // just the AR24 format. This video buffer is still ours to redraw.
            bool rejected_format = ar12 && (ret == -EINVAL || ret == -ERANGE);
            if (rejected_format) {
                // Retry future asynchronous uploads as AR24 rather than
                // blacklisting a layout just because its format was rejected.
                if (!disabled_ar12) {
                    MP_VERBOSE(vo, "DRM rejected AR12 OSD; switching to AR24\n");
                    p->osd_ar12_mask &= ~ar12;
                    p->osd_enospc_retry = 0;
                    leave_async_osd(p);
                }
            } else if (!rejected && !deferred) {
                if (ret == -ENOSPC && !p->osd_enospc_retry) {
                    // Let the old states retire before the next normal OSD
                    // flip. A known layout needs only one plane-free flip.
                    int recovery_flips = active_layout ? 1 : 2;
                    MP_VERBOSE(vo, "DRM OSD resources busy; retrying after %d plane-free flip(s)\n",
                               recovery_flips);
                    p->osd_enospc_retry = OSD_RETRY_READY + recovery_flips;
                } else {
                    MP_VERBOSE(vo, "DRM rejected %d OSD plane(s) on %dx%d YU12: %s\n",
                               bounds->count, fb->width, fb->height, mp_strerror(-ret));
                    if (ret == -ENOSPC || ret == -EINVAL || ret == -ERANGE || ret == -ENOMEM) {
                        reject_osd(p, fb, bounds);
                        p->osd_enospc_retry = 0;
                    }
                }
            }
            struct sub_bitmap_list *osd = frame->soft_osd;
            const struct video_layout *layout = &frame->soft_layout;
            if (!osd || osd->w != layout->osd.w || osd->h != layout->osd.h) {
                talloc_free(osd);
                osd = frame->soft_osd = render_osd(vo, layout->osd, frame->soft_input);
                if (osd_rejected(p, fb, bounds))
                    p->native_osd_id = osd->num_items ? osd->change_id : 0;
            }
            if (draw_image(vo, layout, frame->soft_input, fb, true, osd)) {
                // Repeated snapshots of this video buffer must not add the
                // hardware plane on top of the newly software-blended video.
                for (unsigned int n = 1; n < p->fb_queue_len; n++) {
                    if (p->fb_queue[n].video == fb) {
                        p->fb_queue[n].overlay = (struct osd_scanout){0};
                        unref_osd_slot(&p->fb_queue[n].osd_slot);
                    }
                }
                ret = atomic_flip(vo, fb, NULL, NULL, flags);
            }
        }
        if (ret && ret != -EBUSY && cropped &&
            draw_photo_fallback(vo, frame, photo_crop_at(vo, target, true, NULL)))
        {
            fb = frame->video;
            cropped = false;
            ret = atomic_flip(vo, fb, NULL, NULL, flags);
        }
        if (!ret) {
            if (bounds->count && p->osd_enospc_retry == OSD_RETRY_READY)
                p->osd_enospc_retry = 0;
            for (int n = 0; n < bounds->count; n++) {
                if (!(drm->osd_plane_mask & (1U << n))) {
                    struct mp_rect r = bounds->rects[n];
                    MP_VERBOSE(vo, "Enabled VC4 OSD plane %u (%dx%d at %d,%d)\n",
                               drm->osd_planes[n]->id, mp_rect_w(r), mp_rect_h(r), r.x0, r.y0);
                }
            }
            drm->osd_plane_mask = (1U << bounds->count) - 1;
            p->submitted_osd = frame->overlay;
        } else if (bounds->count) {
            vo->want_redraw = true;
        }
        free_fallback(frame);
    } else {
        ret = drmModePageFlip(drm->fd, drm->crtc_id, fb->id,
                              DRM_MODE_PAGE_FLIP_EVENT, drm);
    }

    if (ret) {
        MP_WARN(vo, "Failed to queue page flip: %s\n", mp_strerror(-ret));
        return ret;
    }
    if (frame->photo && !p->fb_queue[0].photo)
        revoke_scanout(drm);
    drm->fb = fb;
    drm->src_x = cropped ? frame->crop.x : 0;
    drm->src_y = cropped ? frame->crop.y : 0;
    drm->width = cropped ? frame->crop.w : fb->width;
    drm->height = cropped ? frame->crop.h : fb->height;
    // A video frame following a photo can also be submitted by the event loop.
    drm->flip_swap = frame->swap;
    drm->photo_flip = frame->photo != NULL;
    drm->poll_flip = asynchronous;
    drm->waiting_for_flip = true;
    p->flip_pending = true;
    return 0;
}

static void finish_flip(struct vo *vo)
{
    struct priv *p = vo->priv;
    struct vo_drm_state *drm = vo->drm;
    if (!p->flip_pending || drm->waiting_for_flip)
        return;
    p->flip_pending = false;
    if (!drm->osd_plane_mask && p->osd_enospc_retry > OSD_RETRY_READY)
        p->osd_enospc_retry--;
    remove_queued_frame(p, 0);
    if (drm->active)
        publish_scanout(vo, &p->fb_queue[0]);
}

static void prepare_vt_acquire(struct vo_drm_state *drm)
{
    struct vo *vo = drm->vo;
    struct priv *p = vo->priv;
    finish_flip(vo);
    struct drm_frame *current = &p->fb_queue[0];
    if (p->flip_pending || !current->photo ||
        (p->photo_visible && current->photo == p->photo))
        return;

    // A clear or video transition while VT was away must not restore the
    // old photo. Use a black pool buffer until the requested redraw.
    int idx = prepare_framebuffer(vo, drm->mode.mode.hdisplay, drm->mode.mode.vdisplay, -1);
    if (idx < 0)
        return;
    struct framebuffer *fb = p->bufs[idx];
    struct mp_image blank = framebuffer_image(&p->target_params, fb);
    mp_image_clear(&blank, 0, 0, blank.w, blank.h);
    drm->fb = fb;
    drm->src_x = drm->src_y = 0;
    drm->width = fb->width;
    drm->height = fb->height;
    unref_photo(&current->photo);
    *current = (struct drm_frame){.video = fb};
    p->front_buf = idx;
}

static bool photo_flip_queue(struct vo *vo)
{
    struct priv *p = vo->priv;
    return p->photo_visible || p->fb_queue[0].photo ||
           (p->fb_queue_len > 1 && p->fb_queue[1].photo);
}

static int64_t next_photo_flip(struct vo *vo, int64_t now, int64_t step)
{
    struct priv *p = vo->priv;
    int64_t last = vo->drm->flip_time_ns;
    return last ? last + (MPMAX(0, now - last) / step + 1) * step
                : now + p->photo_vsync_ns;
}

static void submit_photo_flip(struct vo *vo, int64_t now, int64_t target,
                              const struct photo_crop *position)
{
    struct priv *p = vo->priv;
    struct vo_drm_state *drm = vo->drm;
    if (drm->waiting_for_flip) {
        // A regular flip already in flight must also be retired by the event
        // loop if the next frame is a photo.
        drm->poll_flip = true;
        return;
    }
    if (p->fb_queue_len <= 1 || now < p->photo_retry_ns)
        return;
    int ret = queue_flip(vo, &p->fb_queue[1], true, target, position);
    if (ret == -EAGAIN && !p->photo_retry_ns) {
        p->photo_retry_ns = now + MP_TIME_MS_TO_NS(1);
        return;
    }
    p->photo_retry_ns = 0;
    if (ret)
        remove_queued_frame(p, 1);
    drm->redraw = false;
}

static int64_t animate_photo(struct vo *vo, int64_t now)
{
    struct priv *p = vo->priv;
    struct drm_frame *current = &p->fb_queue[0];
    if (!p->photo_visible || current->photo != p->photo || !p->photo_pan.enabled ||
        p->photo_pan.held)
        return INT64_MAX;

    int64_t target = next_photo_flip(vo, now, p->photo_step_ns);
    int64_t submit = target - p->photo_vsync_ns;
    if (submit > now)
        return submit;

    bool moving;
    struct photo_crop crop = photo_crop_at(vo, target, current->photo_software_osd, &moving);
    if (crop.x == current->crop.x && crop.y == current->crop.y)
        return moving ? target : INT64_MAX;

    // Retain exactly the displayed overlay and immutable atlas. No VO
    // redraw, CPU image work or core wakeup is needed for a hardware pan.
    p->fb_queue[p->fb_queue_len++] = (struct drm_frame){
        .video = p->photo->fb,
        .photo = ref_photo(p->photo),
        .overlay = current->overlay,
        .photo_software_osd = current->photo_software_osd,
    };
    submit_photo_flip(vo, now, target, &crop);
    return p->photo_retry_ns ? p->photo_retry_ns
         : vo->drm->waiting_for_flip ? INT64_MAX : target;
}

static void wait_events(struct vo *vo, int64_t until)
{
    struct priv *p = vo->priv;
    struct vo_drm_state *drm = vo->drm;
    finish_flip(vo);
    if (drm->active && photo_flip_queue(vo)) {
        int64_t now = mp_time_ns();
        if (drm->waiting_for_flip || p->fb_queue_len > 1) {
            submit_photo_flip(vo, now, next_photo_flip(vo, now, p->photo_vsync_ns), NULL);
            if (p->photo_retry_ns)
                until = MPMIN(until, p->photo_retry_ns);
            else if (!drm->waiting_for_flip)
                until = MPMIN(until, now);
        } else {
            int64_t next = animate_photo(vo, now);
            until = MPMIN(until, next);
        }
    }
    vo_drm_wait_events(vo, until);
}

static void flip_page(struct vo *vo)
{
    struct priv *p = vo->priv;
    struct vo_drm_state *drm = vo->drm;

    if (!drm->active)
        return;

    // Count core swaps, not the extra page flips generated by animate_photo().
    present_sync_swap(drm->present);
    finish_flip(vo);
    if (photo_flip_queue(vo)) {
        int64_t now = mp_time_ns();
        submit_photo_flip(vo, now, next_photo_flip(vo, now, p->photo_vsync_ns), NULL);
        return;
    }

    while (drm->redraw || p->fb_queue_len > vo->opts->swapchain_depth) {
        if (drm->waiting_for_flip) {
            vo_drm_wait_on_flip(drm);
            if (drm->waiting_for_flip)
                return;
            finish_flip(vo);
        }
        if (p->fb_queue_len <= 1)
            break;
        if (queue_flip(vo, &p->fb_queue[1], false, 0, NULL))
            remove_queued_frame(p, 1);
    }
    drm->redraw = false;
}

static void get_vsync(struct vo *vo, struct vo_vsync_info *info)
{
    struct vo_drm_state *drm = vo->drm;
    present_sync_get_info(drm->present, info);
}

static void uninit(struct vo *vo)
{
    struct priv *p = vo->priv;

    uninit_scanout(vo);
    destroy_copy_queue(p->copy);
    stop_osd_worker(p->osd_worker);
    leave_async_osd(p);
    for (unsigned int n = 0; n < p->fb_queue_len; n++) {
        free_fallback(&p->fb_queue[n]);
        unref_osd_slot(&p->fb_queue[n].osd_slot);
    }
    if (vo->drm && vo->drm->active)
        vo_drm_wait_on_flip(vo->drm);
    vo_drm_uninit(vo);

    if (p->flip_request)
        drmModeAtomicFree(p->flip_request);
    talloc_free(p->cur_frame);
}

static int preinit(struct vo *vo)
{
    struct priv *p = vo->priv;

    if (!vo_drm_init(vo))
        goto err;

    struct vo_drm_state *drm = vo->drm;
    select_format(vo);
    p->target_params.imgfmt = p->imgfmt;
    if (p->drm_format == DRM_FORMAT_YUV420) {
        if ((drm->mode.mode.hdisplay | drm->mode.mode.vdisplay) & 1) {
            MP_ERR(vo, "YU12 requires an even DRM mode width and height\n");
            goto err;
        }
        get_yu12_color(vo);
        p->flip_request = drmModeAtomicAlloc();
        if (!p->flip_request) {
            MP_ERR(vo, "Cannot allocate page flip request\n");
            goto err;
        }
    }

    double refresh = vo_drm_get_display_fps(drm);
    p->photo_vsync_ns = llrint(MP_TIME_S_TO_NS(1 / refresh));
    // Keep the cadence at native refresh through nominal 60 Hz. At higher
    // rates use an even divider so scanout steps are still evenly spaced.
    p->photo_step_ns = p->photo_vsync_ns * MPMAX(1, (int)ceil(refresh / 60.5));

    drm->fb_ctx = talloc_new(drm);
    p->buf_count = vo->opts->swapchain_depth + 1;
    p->buf_limit = p->buf_count +
                   (p->drm_format == DRM_FORMAT_YUV420 ? PREFETCH_COUNT : 0);
    p->bufs = talloc_zero_array(p, struct framebuffer *, p->buf_limit);

    int w = drm->mode.mode.hdisplay, h = drm->mode.mode.vdisplay;
    int initial_count = p->drm_format == DRM_FORMAT_YUV420 ? 1 : p->buf_count;
    for (int i = 0; i < initial_count; i++) {
        p->bufs[i] = setup_framebuffer(vo, drm->fb_ctx, w, h, p->drm_format);
        if (!p->bufs[i])
            goto err;
    }
    drm->fb = p->bufs[0];
    struct mp_image initial = framebuffer_image(&p->target_params, drm->fb);
    if (p->drm_format == DRM_FORMAT_YUV420)
        mp_image_clear(&initial, 0, 0, w, h);
    else
        memset(drm->fb->map, 0, drm->fb->size);
    // The queue head is scanned out (or retained until the next flip completes).
    p->fb_queue[p->fb_queue_len++].video = drm->fb;

    vo->drm->width = vo->drm->fb->width;
    vo->drm->height = vo->drm->fb->height;

    if (!vo_drm_acquire_crtc(vo->drm)) {
        MP_ERR(vo, "Failed to set CRTC for connector %u: %s\n",
               vo->drm->connector->connector_id, mp_strerror(errno));
        goto err;
    }

    if (p->drm_format == DRM_FORMAT_YUV420) {
        drm->prepare_vt_acquire = prepare_vt_acquire;
        drmVersionPtr version = drmGetVersion(drm->fd);
        if (version) {
            if (strcmp(version->name, "vc4") == 0)
                select_osd_planes(vo);
            drmFreeVersion(version);
        }
    }

    vo_drm_set_monitor_par(vo);
    p->sws = mp_sws_alloc(vo);
    p->sws->log = vo->log;
    p->sws->use_dst_csp = p->drm_format == DRM_FORMAT_YUV420;
    mp_sws_enable_cmdline_opts(p->sws, vo->global);
    init_scanout(vo);
    return 0;

err:
    uninit(vo);
    return -1;
}

static int query_format(struct vo *vo, int format)
{
    struct priv *p = vo->priv;
    return mp_sws_supports_formats(p->sws, p->imgfmt, format) ? 1 : 0;
}

static int control(struct vo *vo, uint32_t request, void *arg)
{
    struct priv *p = vo->priv;
    switch (request) {
    case VOCTRL_DRM_PHOTO_LOAD:
        if (!load_photo(vo, arg))
            return VO_ERROR;
        discard_unsubmitted_photos(p);
        return VO_TRUE;
    case VOCTRL_DRM_PHOTO_MOVE: {
        int *xy = arg;
        if (!p->photo || !photo_viewport(p->photo->fb, xy[0], xy[1],
                                        p->photo_crop.w, p->photo_crop.h, &p->photo_crop))
            return VO_ERROR;
        p->photo_pan.enabled = false;
        discard_unsubmitted_photos(p);
        vo_redraw(vo);
        return VO_TRUE;
    }
    case VOCTRL_DRM_PHOTO_PAN: {
        const struct voctrl_drm_photo_pan *pan = arg;
        if (!p->photo || pan->elapsed_ms < 0 || pan->interval_ms < 0 ||
            (unsigned int)pan->reverse > 1 || (unsigned int)pan->held > 1)
            return VO_ERROR;
        p->photo_pan = (struct photo_pan){
            .enabled = true,
            .anchor_ns = mp_time_ns(),
            .elapsed_ms = pan->interval_ms ? MPMIN(pan->elapsed_ms, pan->interval_ms)
                                           : pan->elapsed_ms % 40000,
            .interval_ms = pan->interval_ms,
            .reverse = pan->reverse,
            .held = pan->held,
        };
        discard_unsubmitted_photos(p);
        vo_redraw(vo);
        return VO_TRUE;
    }
    case VOCTRL_DRM_PHOTO_CLEAR:
        if (p->photo) {
            unref_photo(&p->photo);
            p->photo_pan.enabled = false;
            p->photo_visible = false;
            discard_unsubmitted_photos(p);
            vo_redraw(vo);
        }
        return VO_TRUE;
    case VOCTRL_RESET:
        revoke_scanout(vo->drm);
        discard_unsubmitted_photos(p);
        if (p->photo_visible) {
            p->photo_visible = false;
            vo_redraw(vo);
        }
        // fall through
    case VOCTRL_PAUSE:
        // The core can send these notifications after the first paused draw.
        // Preserve that exact frame's worker job, but not one from a seek.
        if (!p->startup_osd_frame ||
            !startup_osd_current(vo, p->startup_osd_frame,
                                 p->osd_requested_generation))
            leave_async_osd(p);
        flush_copy_queue(p->copy);
        break;
    case VOCTRL_RESUME:
        p->startup_osd_frame = 0;
        break;
    case VOCTRL_SET_PANSCAN:
        if (vo->config_ok && reconfig(vo, vo->params) >= 0)
            prepare_scanout(vo);
        return VO_TRUE;
    }

    int events = 0;
    int ret = vo_drm_control(vo, &events, request, arg);
    if (request == VOCTRL_CHECK_EVENTS)
        finish_flip(vo);
    vo_event(vo, events);
    return ret;
}

const struct vo_driver video_out_drm = {
    .name = "drm",
    .description = "Direct Rendering Manager (software scaling)",
    .preinit = preinit,
    .query_format = query_format,
    .reconfig2 = reconfig2,
    .control = control,
    .draw_frame = draw_frame,
    .flip_page = flip_page,
    .release_decoder_frames = release_decoder_frames,
    .get_vsync = get_vsync,
    .uninit = uninit,
    .wait_events = wait_events,
    .wakeup = vo_drm_wakeup,
    .priv_size = sizeof(struct priv),
};
