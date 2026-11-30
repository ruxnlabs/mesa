/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * The scope's file (pvg_scope.h says what it is for). All of it is fixed
 * width and little-endian, the same from the native and the x86_64 build:
 *
 *   the head, struct pvg_scope_head, which says where the rest is
 *   a head for each ring, struct pvg_scope_ring
 *   the counters, 64 bits each
 *   the events' counts, 64 bits for each code
 *   the rings' records, struct pvg_scope_record
 *   the waits, struct pvg_scope_wait (the dictionary says where)
 *   the dictionary, text
 *
 * A reader takes every offset and size from the head and every name from the
 * dictionary, so a later layout adds what it likes behind what is here.
 */

#include "pvg_private.h"

#include "git_sha1.h"

#include "util/build_id.h"
#include "util/detect_arch.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "util/u_process.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

/* Which build of the driver a process has: under an emulator it is not the
 * machine's, and a report wants to tell the two apart. */
#if DETECT_ARCH_X86_64
#define PVG_SCOPE_ARCH "x86_64"
#elif DETECT_ARCH_AARCH64
#define PVG_SCOPE_ARCH "aarch64"
#else
#define PVG_SCOPE_ARCH "other"
#endif

#define PVG_SCOPE_MAGIC   "KKPVGSCO"
#define PVG_SCOPE_VERSION 1u

struct pvg_scope_head {
   char magic[8];        /*   0: written last, so a file with it is whole */
   uint32_t version;     /*   8 */
   uint32_t head_bytes;  /*  12 */
   uint64_t file_bytes;  /*  16 */
   uint32_t pid;         /*  24: as the process sees itself in its namespace */
   uint32_t uid;         /*  28 */
   uint64_t start_ns;    /*  32: realtime */
   uint64_t end_ns;      /*  40: realtime when the device was given back; 0
                          *      while it is there, and for good when the
                          *      process fell */
   char name[32];        /*  48: the program */
   char build[64];       /*  80: Mesa's version and git sha, as the build
                          *      has them, and what processor it is for */
   char build_id[48];    /* 144: the library's ELF build id, as readelf -n
                          *      and file(1) say it */
   uint32_t uapi_version;   /* 192: the kernel driver's interface */
   uint32_t max_objects;    /* 196: object numbers, 0 is none's */
   uint32_t max_resources;  /* 200: resources a submit */
   uint32_t max_buffers;    /* 204: segments a submit */
   uint64_t task_bytes;     /* 208: the task's memory */
   uint32_t counters_offset; /* 216 */
   uint32_t counter_count;   /* 220 */
   uint32_t events_offset;   /* 224: a count for each code */
   uint32_t event_codes;     /* 228 */
   uint32_t dict_offset;     /* 232 */
   uint32_t dict_bytes;      /* 236 */
   uint32_t rings_offset;    /* 240: the rings' heads */
   uint32_t ring_count;      /* 244 */
   uint32_t ring_head_bytes; /* 248 */
   uint32_t record_bytes;    /* 252 */
};

struct pvg_scope_ring {
   uint64_t written; /* records ever written: the next goes to this modulo */
   uint32_t offset;  /* of its records, from the file's start */
   uint32_t records; /* a power of two */
   char name[16];
};

struct pvg_scope_record {
   /* Which of its ring's records it is, from 1, once it is whole; 0 while
    * it is written. A reader leaves out what does not fit its place. */
   uint64_t seq;
   uint64_t time_ns; /* realtime */
   uint32_t tid;
   uint32_t code;
   uint64_t numbers[5];
};

static_assert(sizeof(struct pvg_scope_head) == 256, "the scope's head");
static_assert(sizeof(struct pvg_scope_ring) == 32, "a ring's head");
static_assert(sizeof(struct pvg_scope_record) == 64, "a record");
static_assert(sizeof(struct pvg_scope_wait) == 32, "a wait");

static const char *const ring_names[PVG_RING_COUNT] = {
   [PVG_RING_FAULTS] = "faults",
   [PVG_RING_NOTABLE] = "notable",
   [PVG_RING_BUSY] = "busy",
};

static const uint32_t ring_records[PVG_RING_COUNT] = {
   [PVG_RING_FAULTS] = PVG_RING_RECORDS_FAULTS,
   [PVG_RING_NOTABLE] = PVG_RING_RECORDS_NOTABLE,
   [PVG_RING_BUSY] = PVG_RING_RECORDS_BUSY,
};

/* An event's ring, by its code. */
static const uint8_t event_ring[PVG_EVENT_CODES] = {
#define X(code, name, class, ring, format) [code] = PVG_RING_##ring,
   PVG_EVENTS(X)
#undef X
};

/* How many files a user's folder keeps, and how old one of a process that
 * is gone may get. */
#define PVG_SCOPE_FILES_KEPT 48
#define PVG_SCOPE_FILE_AGE   (24 * 60 * 60)

/* The devices there are, for a fault said with no device at hand, and for a
 * further device's file name. */
static simple_mtx_t scope_lock = SIMPLE_MTX_INITIALIZER;
static struct pvg_device *scope_devices[8];

static uint64_t
realtime_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_REALTIME, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

/* The dictionary, as snprintf writes: returns its length, whatever fits. */
static size_t
write_dictionary(char *out, size_t size, uint32_t waits_offset)
{
   size_t at = 0;
#define SAY(...)                                                               \
   at += snprintf(out && at < size ? out + at : NULL,                          \
                  out && at < size ? size - at : 0, __VA_ARGS__)
   SAY("kk-pvg-scope %u\n", PVG_SCOPE_VERSION);
   SAY("# counter INDEX NAME KIND UNIT TEXT\n");
#define X(name, kind, unit, text)                                              \
   SAY("counter %u %s %s %s %s\n", PVG_N_##name, #name, #kind, #unit, text);
   PVG_COUNTERS(X)
#undef X
   SAY("# event CODE NAME CLASS RING FORMAT\n");
#define X(code, name, class, ring, format)                                     \
   SAY("event %u %s %s %s %s\n", code, #name, #class,                          \
       ring_names[PVG_RING_##ring], format);
   PVG_EVENTS(X)
#undef X
   /* A reader of before takes neither line for anything. */
   SAY("# waits OFFSET PLACES BYTES: each place is tid u32, kind u32, since "
       "(realtime ns) u64, number u64, spare u64; kind 0 is no wait\n");
   SAY("waits %u %u %u\n", waits_offset, PVG_SCOPE_WAITS,
       (unsigned)sizeof(struct pvg_scope_wait));
   SAY("# wait KIND NAME TEXT\n");
#define X(kind, name, text) SAY("wait %u %s %s\n", kind, #name, text);
   PVG_WAITS(X)
#undef X
#undef SAY
   return at;
}

/* The user's folder under /dev/shm, theirs alone, or -1. */
static int
open_folder(void)
{
   char path[64];
   snprintf(path, sizeof(path), "/dev/shm/kk-pvg-%u", (unsigned)geteuid());
   if (mkdir(path, 0700) && errno != EEXIST)
      return -1;
   int fd = open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
   if (fd < 0)
      return -1;
   struct stat st;
   if (fstat(fd, &st) || st.st_uid != geteuid() || (st.st_mode & 077)) {
      close(fd);
      return -1;
   }
   return fd;
}

/* Whether the process that wrote a file is gone. A device holds a lock on
 * its file for as long as it is there, and the kernel lets go of it when
 * the process ends however it ends. A process number would not say: a
 * program in a container has one of its own namespace. */
static bool
writer_gone(int fd)
{
   return flock(fd, LOCK_EX | LOCK_NB) == 0;
}

/* Removes the files of processes that are gone and older than a day, and
 * the oldest of the gone beyond what a folder keeps. */
static void
clean_folder(int folder)
{
   struct {
      char name[64];
      time_t time;
   } gone[256];
   unsigned gone_count = 0, total = 0;
   time_t now = time(NULL);

   int copy = openat(folder, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
   DIR *dir = copy >= 0 ? fdopendir(copy) : NULL;
   if (dir == NULL) {
      if (copy >= 0)
         close(copy);
      return;
   }
   struct dirent *entry;
   while ((entry = readdir(dir)) != NULL) {
      if (entry->d_name[0] == '.' || strlen(entry->d_name) >= 64)
         continue;
      total++;
      int fd = openat(folder, entry->d_name,
                      O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
      if (fd < 0)
         continue;
      struct stat st;
      bool is_gone =
         fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && writer_gone(fd);
      close(fd);
      if (!is_gone)
         continue;
      if (now - st.st_mtime > PVG_SCOPE_FILE_AGE) {
         if (unlinkat(folder, entry->d_name, 0) == 0)
            total--;
      } else if (gone_count < ARRAY_SIZE(gone)) {
         strcpy(gone[gone_count].name, entry->d_name);
         gone[gone_count++].time = st.st_mtime;
      }
   }
   closedir(dir);

   while (total > PVG_SCOPE_FILES_KEPT && gone_count) {
      unsigned oldest = 0;
      for (unsigned i = 1; i < gone_count; i++) {
         if (gone[i].time < gone[oldest].time)
            oldest = i;
      }
      unlinkat(folder, gone[oldest].name, 0);
      gone[oldest] = gone[--gone_count];
      total--;
   }
}

/* The program's short name, of letters a file name takes anywhere. */
static void
program_name(char name[32])
{
   const char *process = util_get_process_name();
   size_t n = 0;
   for (; process && process[n] && n < 31; n++) {
      char c = process[n];
      bool plain = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                   (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '_';
      name[n] = plain ? c : '_';
   }
   if (n == 0)
      name[n++] = '_';
   name[n] = 0;
}

/* Makes and locks the device's file: PID.NAME for the process's first
 * device, PID.NAME.2 for its second and so on. A process never writes a
 * name twice: a program that lost its device and made another keeps the
 * file that says how. A file of that name whose writer is gone, a process
 * of the same number before this one, is written anew; one whose writer is
 * there, a process of the same number in another namespace, is left alone
 * and the next name taken. */
static int
open_file(int folder, const char *name, char file[80])
{
   static unsigned made;
   for (unsigned tries = 0; tries < 8; tries++) {
      unsigned n = p_atomic_inc_return(&made);
      if (n == 1)
         snprintf(file, 80, "%u.%s", (unsigned)getpid(), name);
      else
         snprintf(file, 80, "%u.%s.%u", (unsigned)getpid(), name, n);
      int fd = openat(folder, file,
                      O_RDWR | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC,
                      0600);
      if (fd < 0)
         return -1;
      struct stat st;
      if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && writer_gone(fd))
         return fd;
      close(fd);
   }
   return -1;
}

static void
build_id_text(char text[48])
{
   const struct build_id_note *note =
      build_id_find_nhdr_for_addr(build_id_text);
   unsigned length = note ? build_id_length(note) : 0;
   const uint8_t *data = note ? build_id_data(note) : NULL;
   for (unsigned i = 0; i < length && 2 * i + 2 < 48; i++)
      snprintf(text + 2 * i, 3, "%02x", data[i]);
}

/* Maps a new file and writes all of it but the counters and records, which
 * start as zero. Returns false, with nothing left behind, when the folder
 * or the memory is not to be had. */
static bool
make_file(struct pvg_device *dev)
{
   struct pvg_scope *scope = &dev->scope;
   int folder = open_folder();
   if (folder < 0)
      return false;
   clean_folder(folder);

   char name[32], file_name[80];
   program_name(name);
   int fd = open_file(folder, name, file_name);
   if (fd < 0) {
      close(folder);
      return false;
   }

   /* The longest the dictionary gets, whatever the waits' offset is. */
   size_t dict_bytes = write_dictionary(NULL, 0, UINT32_MAX) + 1;
   uint32_t rings_offset = sizeof(struct pvg_scope_head);
   uint32_t counters_offset =
      rings_offset + PVG_RING_COUNT * sizeof(struct pvg_scope_ring);
   uint32_t events_offset = counters_offset + PVG_N_COUNT * sizeof(uint64_t);
   uint32_t records_offset =
      align(events_offset + PVG_EVENT_CODES * sizeof(uint64_t), 64);
   uint32_t waits_offset = records_offset;
   for (unsigned r = 0; r < PVG_RING_COUNT; r++)
      waits_offset += ring_records[r] * sizeof(struct pvg_scope_record);
   uint32_t dict_offset =
      waits_offset + PVG_SCOPE_WAITS * sizeof(struct pvg_scope_wait);
   uint64_t bytes = align64(dict_offset + dict_bytes, 4096);

   /* All of the file's memory is taken now: a page of /dev/shm that is not
    * to be had when it is first written would end the program. */
   uint8_t *file = MAP_FAILED;
   if (ftruncate(fd, 0) == 0 && ftruncate(fd, bytes) == 0 &&
       posix_fallocate(fd, 0, bytes) == 0)
      file = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
   if (file == MAP_FAILED) {
      unlinkat(folder, file_name, 0);
      close(folder);
      close(fd);
      return false;
   }
   close(folder);

   struct pvg_scope_head *head = (struct pvg_scope_head *)file;
   head->version = PVG_SCOPE_VERSION;
   head->head_bytes = sizeof(*head);
   head->file_bytes = bytes;
   head->pid = getpid();
   head->uid = geteuid();
   head->start_ns = realtime_ns();
   memcpy(head->name, name, sizeof(head->name));
   snprintf(head->build, sizeof(head->build),
            "Mesa " PACKAGE_VERSION "%s " PVG_SCOPE_ARCH, MESA_GIT_SHA1);
   build_id_text(head->build_id);
   head->uapi_version = dev->uapi_version;
   head->max_objects = dev->max_objects;
   head->max_resources = dev->max_resources;
   head->max_buffers = dev->max_buffers;
   head->task_bytes = dev->task_bytes;
   head->counters_offset = counters_offset;
   head->counter_count = PVG_N_COUNT;
   head->events_offset = events_offset;
   head->event_codes = PVG_EVENT_CODES;
   head->dict_offset = dict_offset;
   head->dict_bytes =
      write_dictionary((char *)file + dict_offset, dict_bytes, waits_offset);
   head->rings_offset = rings_offset;
   head->ring_count = PVG_RING_COUNT;
   head->ring_head_bytes = sizeof(struct pvg_scope_ring);
   head->record_bytes = sizeof(struct pvg_scope_record);

   struct pvg_scope_ring *rings =
      (struct pvg_scope_ring *)(file + rings_offset);
   for (unsigned r = 0; r < PVG_RING_COUNT; r++) {
      rings[r].offset = records_offset;
      rings[r].records = ring_records[r];
      snprintf(rings[r].name, sizeof(rings[r].name), "%s", ring_names[r]);
      records_offset += ring_records[r] * sizeof(struct pvg_scope_record);
   }
   memcpy(head->magic, PVG_SCOPE_MAGIC, sizeof(head->magic));

   scope->file = file;
   scope->file_bytes = bytes;
   scope->fd = fd;
   scope->counts = (uint64_t *)(file + counters_offset);
   scope->event_counts = (uint64_t *)(file + events_offset);
   scope->waits = (struct pvg_scope_wait *)(file + waits_offset);
   snprintf(scope->path, sizeof(scope->path), "/dev/shm/kk-pvg-%u/%s",
            (unsigned)geteuid(), file_name);
   return true;
}

/* A program that ends by exit seldom gives its device back first. Its file
 * says so, and a file with neither this nor an end is one of a process that
 * fell or was killed. A child the program forked has the mapping too, and
 * its exit is not the program's: it says nothing. */
static void
say_exit(void)
{
   simple_mtx_lock(&scope_lock);
   for (unsigned i = 0; i < ARRAY_SIZE(scope_devices); i++) {
      struct pvg_device *dev = scope_devices[i];
      struct pvg_scope_head *head = dev ? dev->scope.file : NULL;
      if (head && head->pid == (uint32_t)getpid())
         pvg_scope_event(dev, PVG_E_process_exit, PVG_NUMS(0));
   }
   simple_mtx_unlock(&scope_lock);
}

void
pvg_scope_init(struct pvg_device *dev)
{
   struct pvg_scope *scope = &dev->scope;
   scope->fd = -1;

   /* Read once, for every device of the process. */
   static int on = -1;
   if (on < 0) {
      const char *value = getenv("KK_PVG_SCOPE");
      on = !(value && strcmp(value, "0") == 0);
   }
   if (!on || !make_file(dev)) {
      /* No file: the counts are the device's own, for KK_PVG_STATS. */
      scope->own = calloc(PVG_N_COUNT + PVG_EVENT_CODES, sizeof(uint64_t));
      scope->counts = scope->own;
      scope->event_counts = scope->counts ? scope->counts + PVG_N_COUNT : NULL;
   }

   simple_mtx_lock(&scope_lock);
   static bool at_exit;
   if (!at_exit) {
      at_exit = true;
      atexit(say_exit);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(scope_devices); i++) {
      if (scope_devices[i] == NULL) {
         scope_devices[i] = dev;
         break;
      }
   }
   simple_mtx_unlock(&scope_lock);

   pvg_scope_event(dev, PVG_E_task_start,
                   PVG_NUMS(dev->uapi_version, dev->max_objects - 1,
                            dev->max_resources, dev->task_bytes));
   if (scope->file)
      pvg_stacks_init(scope->path);
}

void
pvg_scope_fini(struct pvg_device *dev)
{
   struct pvg_scope *scope = &dev->scope;
   /* A device that could not be set up has none. */
   if (scope->counts == NULL)
      return;
   pvg_scope_event(dev, PVG_E_task_end, PVG_NUMS(0));

   simple_mtx_lock(&scope_lock);
   for (unsigned i = 0; i < ARRAY_SIZE(scope_devices); i++) {
      if (scope_devices[i] == dev)
         scope_devices[i] = NULL;
   }
   simple_mtx_unlock(&scope_lock);

   if (scope->file) {
      struct pvg_scope_head *head = scope->file;
      p_atomic_set(&head->end_ns, realtime_ns());
      munmap(scope->file, scope->file_bytes);
      futimens(scope->fd, NULL);
      /* Closing lets go of the lock: the file is one of a writer gone. */
      close(scope->fd);
   }
   free(scope->own);
   memset(scope, 0, sizeof(*scope));
   scope->fd = -1;
}

static uint32_t
thread_id(void)
{
   static __thread uint32_t tid;
   if (tid == 0)
      tid = syscall(SYS_gettid);
   return tid;
}

static struct pvg_scope_wait *
wait_take(struct pvg_scope *scope, enum pvg_wait kind, uint64_t number)
{
   struct pvg_scope_wait *waits = scope->waits;
   if (waits == NULL)
      return NULL;
   uint32_t tid = thread_id();
   /* A thread mostly finds the place it had: few threads wait at once. */
   for (unsigned i = 0; i < PVG_SCOPE_WAITS; i++) {
      struct pvg_scope_wait *wait = &waits[(tid + i) % PVG_SCOPE_WAITS];
      if (p_atomic_read(&wait->tid) != 0 ||
          p_atomic_cmpxchg(&wait->tid, 0, tid) != 0)
         continue;
      wait->number = number;
      wait->since_ns = realtime_ns();
      p_atomic_set(&wait->kind, kind);
      return wait;
   }
   return NULL;
}

struct pvg_scope_wait *
pvg_wait_begin(struct pvg_device *dev, enum pvg_wait kind, uint64_t number)
{
   if (dev)
      return wait_take(&dev->scope, kind, number);
   struct pvg_scope_wait *wait = NULL;
   simple_mtx_lock(&scope_lock);
   for (unsigned i = 0; i < ARRAY_SIZE(scope_devices) && wait == NULL; i++) {
      if (scope_devices[i])
         wait = wait_take(&scope_devices[i]->scope, kind, number);
   }
   simple_mtx_unlock(&scope_lock);
   return wait;
}

void
pvg_wait_end(struct pvg_device *dev, struct pvg_scope_wait *wait)
{
   if (wait == NULL)
      return;
   if (dev) {
      p_atomic_set(&wait->kind, 0);
      p_atomic_set(&wait->tid, 0);
      return;
   }
   /* The device the place was taken of may be gone, and its file with it. */
   simple_mtx_lock(&scope_lock);
   for (unsigned i = 0; i < ARRAY_SIZE(scope_devices); i++) {
      struct pvg_scope_wait *waits =
         scope_devices[i] ? scope_devices[i]->scope.waits : NULL;
      if (waits && wait >= waits && wait < waits + PVG_SCOPE_WAITS) {
         p_atomic_set(&wait->kind, 0);
         p_atomic_set(&wait->tid, 0);
      }
   }
   simple_mtx_unlock(&scope_lock);
}

/* The record itself. Threads take places one after another with one atomic
 * add and write each its own; nothing waits. A reader that comes while one
 * is written sees its seq as 0 and leaves it out. */
static void
write_record(struct pvg_scope *scope, enum pvg_scope_code code,
             const uint64_t numbers[5])
{
   struct pvg_scope_head *head = scope->file;
   uint8_t *file = scope->file;
   struct pvg_scope_ring *ring =
      (struct pvg_scope_ring *)(file + head->rings_offset) + event_ring[code];
   uint64_t seq = p_atomic_fetch_add(&ring->written, 1);
   struct pvg_scope_record *record =
      (struct pvg_scope_record *)(file + ring->offset) +
      (seq & (ring->records - 1));
   uint64_t now = realtime_ns();
   p_atomic_set(&record->seq, 0);
   record->time_ns = now;
   record->tid = thread_id();
   record->code = code;
   memcpy(record->numbers, numbers, sizeof(record->numbers));
   p_atomic_set(&record->seq, seq + 1);

   /* The file's time says when it was last written, for the cleaning of a
    * later day: a mapping's writes do not move it. Once a minute is enough. */
   uint64_t before = p_atomic_read(&scope->touched);
   if (now - before > 60ull * 1000000000ull &&
       p_atomic_cmpxchg(&scope->touched, before, now) == before)
      futimens(scope->fd, NULL);
}

void
pvg_scope_event(struct pvg_device *dev, enum pvg_scope_code code,
                const uint64_t numbers[5])
{
   struct pvg_scope *scope = &dev->scope;
   if (scope->counts == NULL || (unsigned)code >= PVG_EVENT_CODES)
      return;
   uint64_t count = p_atomic_inc_return(&scope->event_counts[code]);
   if (scope->file == NULL)
      return;
   /* A fault that comes with every draw would push out all the others. */
   if (event_ring[code] == PVG_RING_FAULTS && count > 64 &&
       !util_is_power_of_two_or_zero64(count))
      return;
   write_record(scope, code, numbers);
}

void
pvg_scope_fault(struct pvg_device *dev, enum pvg_scope_code code,
                const uint64_t numbers[5], bool *said, const char *format, ...)
{
   if (dev) {
      pvg_scope_event(dev, code, numbers);
   } else {
      /* No device at hand: one there is has the record. Under the lock a
       * device's end takes too, so its file is not let go of meanwhile. */
      simple_mtx_lock(&scope_lock);
      for (unsigned i = 0; i < ARRAY_SIZE(scope_devices); i++) {
         if (scope_devices[i]) {
            pvg_scope_event(scope_devices[i], code, numbers);
            break;
         }
      }
      simple_mtx_unlock(&scope_lock);
   }
   if (*said)
      return;
   *said = true;
   char text[512];
   va_list args;
   va_start(args, format);
   vsnprintf(text, sizeof(text), format, args);
   va_end(args);
   fprintf(stderr, "kk-pvg[E%u]: %s\n", (unsigned)code, text);
}

void
pvg_scope_lost(struct pvg_device *dev, enum pvg_scope_code cause, uint64_t stamp,
               const char *message)
{
   simple_mtx_lock(&dev->lock);
   bool first = pvg_read(dev, lost) == 0;
   if (first) {
      pvg_set(dev, lost_code, cause);
      pvg_set(dev, lost_ns, realtime_ns());
      pvg_set(dev, lost, 1);
   }
   simple_mtx_unlock(&dev->lock);
   if (!first)
      return;
   pvg_scope_event(dev, PVG_E_device_lost, PVG_NUMS(cause, stamp));
   fprintf(stderr, "kk-pvg[E%u]: the device is lost: %s (E%u, submit %llu)\n",
           (unsigned)PVG_E_device_lost, message ? message : "",
           (unsigned)cause, (unsigned long long)stamp);
}
