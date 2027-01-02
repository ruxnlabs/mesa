/* SPDX-License-Identifier: MIT */
/*
 * Per-process Linux present feed. A reader acquires write_count before
 * copying the ring and again afterwards, dropping any entries that might
 * have wrapped during the copy. Times are CLOCK_MONOTONIC nanoseconds.
 */
#ifndef KOSM_LENS_FEED_H
#define KOSM_LENS_FEED_H

#include <stddef.h>
#include <stdint.h>

#define KOSM_LENS_FEED_MAGIC   0x4c464431u /* "1DFL" */
#define KOSM_LENS_FEED_VERSION 1u
#define KOSM_LENS_FEED_RING    4096u

struct kosm_lens_present_entry {
   uint64_t frame_no;         /* 1-based present index for this PID */
   uint64_t present_start_ns;
   uint64_t present_end_ns;
   uint64_t commit_no;        /* same point as the exported fence, 0 if unknown */
   uint32_t open_serial;      /* K_CTX_OPEN.open_serial, 0 if unknown */
   uint16_t ctx_index;
   uint16_t queue_index;
   uint32_t width, height;    /* swapchain image extent */
};
_Static_assert(sizeof(struct kosm_lens_present_entry) == 48, "lens present entry");

struct kosm_lens_feed {
   uint32_t magic;            /*  0: published last with release */
   uint32_t version;          /*  4 */
   uint32_t size;             /*  8 */
   uint32_t ring_len;         /* 12 */
   uint32_t pid;              /* 16 */
   uint32_t arch;             /* 20: 1 arm64, 2 x86_64, 3 x86 */
   uint64_t clock_hz;         /* 24 */
   uint64_t write_count;      /* 32: entries published with release */
   uint32_t writer_lock;      /* 40 */
   uint32_t reserved0;        /* 44 */
   uint64_t reserved[2];      /* 48 */
   struct kosm_lens_present_entry ring[KOSM_LENS_FEED_RING];
};
_Static_assert(offsetof(struct kosm_lens_feed, write_count) == 32, "lens feed");
_Static_assert(offsetof(struct kosm_lens_feed, ring) == 64, "lens feed");
_Static_assert(sizeof(struct kosm_lens_feed) == 64 + 4096 * 48, "lens feed");

#ifdef KOSM_LENS_FEED_WRITER
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static inline void
kosm_lens_pause(void)
{
#if defined(__aarch64__)
#if defined(__clang__)
   __builtin_arm_yield();
#else
   __asm__ volatile("yield");
#endif
#elif defined(__x86_64__) || defined(__i386__)
   __builtin_ia32_pause();
#endif
}

static inline const char *
kosm_lens_getenv(const char *name)
{
#if defined(_GNU_SOURCE) && defined(__GLIBC__)
   return secure_getenv(name);
#else
   return getenv(name);
#endif
}

static inline int
kosm_lens_allocate_file(int fd, off_t len)
{
#if defined(__linux__)
   int err;
   do {
      err = posix_fallocate(fd, 0, len);
   } while (err == EINTR);
   if (err == 0)
      return 0;
   if (err == EOPNOTSUPP || err == EINVAL)
      return ftruncate(fd, len);
   errno = err;
   return -1;
#else
   return ftruncate(fd, len);
#endif
}

static inline struct kosm_lens_feed *
kosm_lens_feed_open(void)
{
   const char *dir = kosm_lens_getenv("KOSM_LENS_DIR");
   if (!dir || dir[0] != '/')
      return NULL;

   const uint32_t pid = getpid();
#if defined(__aarch64__)
   const uint32_t arch = 1;
#elif defined(__x86_64__)
   const uint32_t arch = 2;
#elif defined(__i386__)
   const uint32_t arch = 3;
#else
   const uint32_t arch = 0;
#endif
   char name[40];
   snprintf(name, sizeof(name), "present-%u.bin", pid);
   int dfd = open(dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
   if (dfd < 0)
      return NULL;

   const int flags = O_RDWR | O_NOFOLLOW | O_CLOEXEC;
   struct kosm_lens_feed *f = MAP_FAILED;
   int fd = openat(dfd, name, flags | O_CREAT | O_EXCL, 0600);
   if (fd < 0 && errno == EEXIST) {
      fd = openat(dfd, name, flags | O_NONBLOCK);
      if (fd < 0 && errno != ELOOP)
         goto out;
      if (fd >= 0) {
         struct stat st;
         if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != geteuid())
            goto out;
         if (st.st_nlink == 1 && !(st.st_mode & 0077) && st.st_size == (off_t)sizeof(*f)) {
            f = mmap(NULL, sizeof(*f), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (f == MAP_FAILED)
               goto out;
            if (__atomic_load_n(&f->magic, __ATOMIC_ACQUIRE) == KOSM_LENS_FEED_MAGIC &&
                f->pid == pid && f->version == KOSM_LENS_FEED_VERSION &&
                f->size == sizeof(*f) && f->ring_len == KOSM_LENS_FEED_RING &&
                f->arch == arch && f->clock_hz == 1000000000ull) {
               /* A previous owner of this PID may have died mid-append. */
               for (unsigned tries = 0; tries < 10000; tries++) {
                  if (!__atomic_load_n(&f->writer_lock, __ATOMIC_ACQUIRE))
                     goto out;
                  kosm_lens_pause();
               }
            }
            munmap(f, sizeof(*f));
            f = MAP_FAILED;
         }
         close(fd);
         fd = -1;
      }
      if (unlinkat(dfd, name, 0))
         goto out;
      fd = openat(dfd, name, flags | O_CREAT | O_EXCL, 0600);
   }
   if (fd < 0)
      goto out;
   if (!kosm_lens_allocate_file(fd, (off_t)sizeof(*f)))
      f = mmap(NULL, sizeof(*f), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
   if (f == MAP_FAILED) {
      unlinkat(dfd, name, 0);
      goto out;
   }
   /* A newly created, extended file has zeroed counters and reserved words. */
   f->version = KOSM_LENS_FEED_VERSION;
   f->size = sizeof(*f);
   f->ring_len = KOSM_LENS_FEED_RING;
   f->pid = pid;
   f->arch = arch;
   f->clock_hz = 1000000000ull;
   __atomic_store_n(&f->magic, KOSM_LENS_FEED_MAGIC, __ATOMIC_RELEASE);
out:
   if (fd >= 0)
      close(fd);
   close(dfd);
   return f == MAP_FAILED ? NULL : f;
}

static inline uint64_t
kosm_lens_now_ns(void)
{
   struct timespec now;
   clock_gettime(CLOCK_MONOTONIC, &now);
   return (uint64_t)now.tv_sec * 1000000000ull + now.tv_nsec;
}

static inline void
kosm_lens_feed_append(struct kosm_lens_feed *f, struct kosm_lens_present_entry entry)
{
   /* A child inherits the parent's shared mapping across fork(). */
   if (f->pid != (uint32_t)getpid())
      return;
   /* Give a preempted writer a chance to publish. Bound the wait by time,
    * since a fixed spin count can expire within a single page fault. */
   uint64_t deadline = 0;
   for (unsigned tries = 1; __atomic_load_n(&f->writer_lock, __ATOMIC_RELAXED) ||
                            __atomic_exchange_n(&f->writer_lock, 1, __ATOMIC_ACQUIRE); tries++) {
      kosm_lens_pause();
      if (tries % 1024 == 0) {
         uint64_t now = kosm_lens_now_ns();
         if (!deadline)
            deadline = now + 5000000;
         else if (now >= deadline)
            return;
         sched_yield();
      }
   }
   uint64_t count = __atomic_load_n(&f->write_count, __ATOMIC_RELAXED);
   entry.frame_no = count + 1;
   f->ring[count % KOSM_LENS_FEED_RING] = entry;
   __atomic_store_n(&f->write_count, count + 1, __ATOMIC_RELEASE);
   __atomic_store_n(&f->writer_lock, 0, __ATOMIC_RELEASE);
}
#endif /* KOSM_LENS_FEED_WRITER */
#endif /* KOSM_LENS_FEED_H */
