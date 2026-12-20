/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Persistent Metal 4 pipeline archive store and SHA-256 MTLLibrary cache for
 * native macOS libvulkan_kosmickrisp.dylib.
 *
 * Uses two separate MTL4Compiler instances:
 *  - builder: pipelineDataSetSerializer = nil, throttled to 32 concurrent
 *    builds, looks up opened MTL4Archives.
 *  - archiver: owns an MTL4PipelineDataSetSerializer (CaptureBinaries) and
 *    runs strictly serially on a QOS_CLASS_BACKGROUND queue, avoiding the
 *    macOS 27.2 Metal XPC crash when concurrent builds share a serializer.
 *
 * Manual retain/release (non-ARC) to match the rest of libvulkan_kosmickrisp.
 */

#include "kk_mtl_archive.h"

#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#define KK_MTL_ARCHIVE_EXT           "mtl4archive"
#define KK_MTL_ARCHIVE_IN_FLIGHT     32
#define KK_MTL_ARCHIVE_SAVE_DELAY_S  3ULL
#define KK_MTL_ARCHIVE_GENERATIONS   32u
#define KK_MTL_ARCHIVE_STORE_MB      512ULL
#define KK_MTL_ARCHIVE_LIB_CACHE_MAX 256u
#define KK_MTL_ARCHIVE_QUEUE_MAX     128u

struct kk_mtl_archive {
   id<MTLDevice> device;
   id<MTL4Compiler> builder;

   /* Owned exclusively by store->archive_queue after open(). */
   id<MTL4Compiler> archiver;
   id<MTL4PipelineDataSetSerializer> serializer;
   bool archiver_enabled;

   /* Protected by lookup_mtx (readers take retained snapshots before Metal calls). */
   pthread_mutex_t lookup_mtx;
   NSArray<id<MTL4Archive>> *lookup_archives;
   NSArray<NSURL *> *archive_urls;
   NSUInteger lookup_archives_count;
   _Atomic uint64_t archive_used_mask;
   MTL4CompilerTaskOptions *task_options;

   NSURL *store_url;
   NSURL *work_url;
   uint64_t cap_bytes;

   dispatch_semaphore_t build_slots;
   dispatch_queue_t archive_queue;
   dispatch_group_t archive_group;
   dispatch_group_t timer_group;
   dispatch_source_t save_timer;
   _Atomic uint64_t last_timer_arm_ns;

   /* Bounded in-flight archiver backlog. */
   _Atomic uint32_t archive_pending;
   uint32_t archive_queue_max;

   /* Serialized on archive_queue. */
   uint64_t dirty;

   /* Bounded LRU SHA-256 MTLLibrary cache with in-flight deduplication. */
   pthread_mutex_t lib_mtx;
   pthread_cond_t lib_cond;
   NSMutableDictionary<NSData *, id<MTLLibrary>> *libraries;
   NSMutableOrderedSet<NSData *> *libraries_lru;
   NSMutableSet<NSData *> *libraries_inflight;
   NSUInteger lib_cache_max;

   bool log_close;
   uint64_t open_ns;

   struct {
      uint32_t archives_loaded;
      _Atomic uint64_t archive_bytes;
      _Atomic uint64_t library_hits;
      _Atomic uint64_t library_misses;
      _Atomic uint64_t library_evictions;
      _Atomic uint64_t library_purges;
      _Atomic uint64_t archive_hits;
      _Atomic uint64_t archive_misses;
      _Atomic uint64_t archived;
      _Atomic uint64_t archive_dropped;
      _Atomic uint64_t saves;
      _Atomic uint64_t pipeline_build_ns;
   } stats;
};

struct kk_store_entry {
   NSUInteger idx;
   double mtime;
};

static uint64_t
kk_now_ns(void)
{
   return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static uint64_t
kk_file_size(NSURL *url)
{
   struct stat st;
   if (!url || stat(url.fileSystemRepresentation, &st) != 0)
      return 0;
   return (uint64_t)st.st_size;
}

static double
kk_file_mtime(NSURL *url)
{
   struct stat st;
   if (!url || stat(url.fileSystemRepresentation, &st) != 0)
      return -1e30;
   return (double)st.st_mtimespec.tv_sec +
          (double)st.st_mtimespec.tv_nsec * 1e-9;
}

static int
kk_store_entry_newest_first(const void *a, const void *b)
{
   const struct kk_store_entry *x = (const struct kk_store_entry *)a;
   const struct kk_store_entry *y = (const struct kk_store_entry *)b;
   return (y->mtime > x->mtime) - (y->mtime < x->mtime);
}

/* Full 64-hex-character SHA-256 of a file's contents; nil on read error. */
static NSString *
kk_file_sha256(NSURL *url)
{
   NSData *data = [NSData dataWithContentsOfURL:url
                                        options:NSDataReadingMappedIfSafe
                                          error:nil];
   if (!data)
      return nil;

   uint8_t digest[CC_SHA256_DIGEST_LENGTH];
   CC_SHA256_CTX ctx;
   CC_SHA256_Init(&ctx);
   for (NSUInteger at = 0; at < data.length;) {
      NSUInteger chunk = data.length - at;
      if (chunk > (1UL << 30))
         chunk = (1UL << 30);
      CC_SHA256_Update(&ctx, (const uint8_t *)data.bytes + at, (CC_LONG)chunk);
      at += chunk;
   }
   CC_SHA256_Final(digest, &ctx);

   NSMutableString *hex =
      [NSMutableString stringWithCapacity:CC_SHA256_DIGEST_LENGTH * 2];
   for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++)
      [hex appendFormat:@"%02x", digest[i]];
   return hex;
}

static NSURL *
kk_resolve_store_url(id<MTLDevice> dev)
{
   const char *override_dir = getenv("GUESTHOUSE_KOSM_VK_ARCHIVE_DIR");
   if (override_dir && override_dir[0] != '\0')
      return [NSURL fileURLWithPath:[NSString stringWithUTF8String:override_dir]
                        isDirectory:YES];

   /* Keep split pipelines alongside the helper's other per-instance caches.
    * The kit supplies its own support directory but inherits the Mac's HOME. */
   const char *support = getenv("GUESTHOUSE_SUPPORT_DIR");
   const char *home = getenv("HOME");
   NSString *base_dir = nil;
   if (support && support[0] != '\0') {
      base_dir = [[NSString stringWithUTF8String:support]
         stringByAppendingPathComponent:@"kosm/vk-split-pipelines"];
   } else if (home && home[0] != '\0') {
      base_dir = [[NSString stringWithUTF8String:home]
         stringByAppendingPathComponent:
            @"Library/Application Support/Guesthouse/kosm/vk-split-pipelines"];
   } else {
      NSURL *app_sup = [[[NSFileManager defaultManager]
         URLsForDirectory:NSApplicationSupportDirectory
                inDomains:NSUserDomainMask] firstObject];
      if (!app_sup)
         return nil;
      base_dir = [[app_sup URLByAppendingPathComponent:
                              @"Guesthouse/kosm/vk-split-pipelines"
                                           isDirectory:YES] path];
   }

   char os_build[64] = "os";
   size_t n = sizeof(os_build) - 1;
   if (sysctlbyname("kern.osversion", os_build, &n, NULL, 0) == 0 && n > 0)
      os_build[n] = '\0';

   NSString *gpu_arch = dev.architecture.name;
   if (!gpu_arch || gpu_arch.length == 0)
      gpu_arch = @"gpu";

   NSString *subdir = [NSString stringWithFormat:@"%s-%@", os_build, gpu_arch];
   NSCharacterSet *bad =
      [NSCharacterSet characterSetWithCharactersInString:@"/: "];
   subdir = [[subdir componentsSeparatedByCharactersInSet:bad]
      componentsJoinedByString:@"_"];

   NSString *full = [base_dir stringByAppendingPathComponent:subdir];
   return [NSURL fileURLWithPath:full isDirectory:YES];
}

/* Private per-process work directory on the same volume as store_url so Metal
 * never reads a file evicted by another process and serializeAsArchive's
 * temporary files + atomic rename stay on the same filesystem. */
static NSURL *
kk_prepare_work_dir(NSURL *store_url)
{
   NSFileManager *fm = [NSFileManager defaultManager];
   NSURL *work_root = [store_url URLByAppendingPathComponent:@".work"
                                                 isDirectory:YES];
   if (![fm createDirectoryAtURL:work_root
      withIntermediateDirectories:YES
                       attributes:nil
                            error:nil])
      return nil;

   /* Reap stale work directories left by crashed processes. */
   NSArray<NSURL *> *existing =
      [fm contentsOfDirectoryAtURL:work_root
        includingPropertiesForKeys:nil
                           options:0
                             error:nil];
   for (NSURL *dir in existing) {
      NSString *owner = dir.lastPathComponent.stringByDeletingPathExtension;
      pid_t pid = (pid_t)owner.intValue;
      NSUUID *uuid = [[NSUUID alloc] initWithUUIDString:dir.pathExtension];
      bool stale = (pid > 0 &&
                    [owner isEqualToString:[NSString stringWithFormat:@"%d", pid]] &&
                    uuid != nil && kill(pid, 0) < 0 && errno == ESRCH);
      [uuid release];
      if (stale)
         [fm removeItemAtURL:dir error:nil];
   }

   NSString *session = [NSString stringWithFormat:@"%d.%@", getpid(),
                                                  [[NSUUID UUID] UUIDString]];
   NSURL *session_dir = [work_root URLByAppendingPathComponent:session
                                                   isDirectory:YES];
   if (mkdir(session_dir.fileSystemRepresentation, 0700) != 0)
      return nil;
   return session_dir;
}

/* Lists *.mtl4archive files in store_url sorted most-recently-used first. */
static NSMutableArray<NSURL *> *
kk_store_files(NSURL *store_url)
{
   NSFileManager *fm = [NSFileManager defaultManager];
   NSArray<NSURL *> *all = [fm contentsOfDirectoryAtURL:store_url
                             includingPropertiesForKeys:nil
                                                options:0
                                                  error:nil];
   NSMutableArray<NSURL *> *raw = [NSMutableArray arrayWithCapacity:all.count];
   struct kk_store_entry *entries =
      all.count ? calloc(all.count, sizeof(*entries)) : NULL;
   const double cutoff = (double)time(NULL) - 3600.0;
   size_t n = 0;

   for (NSURL *u in all) {
      NSString *name = u.lastPathComponent;
      if ([name isEqualToString:@".work"])
         continue;
      if ([u.pathExtension isEqualToString:@KK_MTL_ARCHIVE_EXT]) {
         if (entries) {
            entries[n].idx = raw.count;
            entries[n].mtime = kk_file_mtime(u);
         }
         [raw addObject:u];
         n++;
      } else if ([u.pathExtension isEqualToString:@"opening"]) {
         if (![fm fileExistsAtPath:u.path.stringByDeletingPathExtension])
            [fm removeItemAtURL:u error:nil];
      } else if (kk_file_mtime(u) < cutoff) {
         [fm removeItemAtURL:u error:nil];
      }
   }

   if (entries && n > 1)
      qsort(entries, n, sizeof(*entries), kk_store_entry_newest_first);

   NSMutableArray<NSURL *> *sorted = [NSMutableArray arrayWithCapacity:n];
   for (size_t i = 0; i < n; i++)
      [sorted addObject:[raw objectAtIndex:(entries ? entries[i].idx : i)]];
   free(entries);
   return sorted;
}

static NSMutableArray<NSURL *> *
kk_store_trim(struct kk_mtl_archive *store, NSURL *keep)
{
   NSFileManager *fm = [NSFileManager defaultManager];
   uint64_t bytes = keep ? kk_file_size(keep) : 0;
   unsigned count = keep ? 1u : 0u;
   bool full = false;
   NSMutableArray<NSURL *> *kept = [NSMutableArray array];

   for (NSURL *u in kk_store_files(store->store_url)) {
      if (keep && [u.lastPathComponent isEqualToString:keep.lastPathComponent])
         continue;
      uint64_t sz = kk_file_size(u);
      full = full || count >= KK_MTL_ARCHIVE_GENERATIONS ||
             bytes + sz > store->cap_bytes;
      if (full) {
         [fm removeItemAtURL:u error:nil];
         continue;
      }
      bytes += sz;
      count++;
      [kept addObject:u];
   }
   return kept;
}

static void
kk_store_load_archives(struct kk_mtl_archive *store)
{
   NSFileManager *fm = [NSFileManager defaultManager];
   if (![fm createDirectoryAtURL:store->store_url
      withIntermediateDirectories:YES
                       attributes:nil
                            error:nil])
      return;

   NSURL *work = kk_prepare_work_dir(store->store_url);
   if (!work)
      return;
   store->work_url = [work retain];

   NSArray<NSURL *> *files = kk_store_trim(store, nil);
   const size_t nfiles = files.count;
   if (nfiles == 0)
      return;

   NSURL **pins = calloc(nfiles, sizeof(NSURL *));
   uint64_t *sizes = calloc(nfiles, sizeof(uint64_t));
   if (!pins || !sizes) {
      free(pins);
      free(sizes);
      return;
   }

   /* Pin and verify SHA-256 across archive files in parallel before passing
    * any file to Metal (damaged files can crash newArchiveWithURL). */
   NSURL *work_url = store->work_url;
   dispatch_apply(
      nfiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
      ^(size_t i) {
         @autoreleasepool {
            NSURL *u = [files objectAtIndex:i];
            NSURL *pin =
               [work_url URLByAppendingPathComponent:u.lastPathComponent];
            if (link(u.fileSystemRepresentation, pin.fileSystemRepresentation) != 0) {
               if (errno == ENOENT)
                  return;
               if (![[NSFileManager defaultManager] copyItemAtURL:u
                                                            toURL:pin
                                                            error:nil])
                  return;
            }
            NSString *stem =
               u.lastPathComponent.stringByDeletingPathExtension;
            NSString *hash = kk_file_sha256(pin);
            if (!hash || ![hash isEqualToString:stem]) {
               unlink(pin.fileSystemRepresentation);
               unlink(u.fileSystemRepresentation);
               return;
            }
            sizes[i] = kk_file_size(pin);
            pins[i] = [pin retain];
         }
      });

   NSMutableArray<id<MTL4Archive>> *loaded =
      [NSMutableArray arrayWithCapacity:nfiles];
   NSMutableArray<NSURL *> *urls = [NSMutableArray arrayWithCapacity:nfiles];
   uint64_t total_bytes = 0;

   for (size_t i = 0; i < nfiles; i++) {
      NSURL *pin = pins[i];
      if (!pin)
         continue;
      NSURL *u = [files objectAtIndex:i];

      /* Crash marker around Metal archive open. */
      NSURL *marker = [u URLByAppendingPathExtension:@"opening"];
      const char *mpath = marker.fileSystemRepresentation;
      int mfd = open(mpath, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
      if (mfd < 0) {
         if (errno == EEXIST) {
            NSString *by = [NSString stringWithContentsOfURL:marker
                                                    encoding:NSUTF8StringEncoding
                                                       error:nil];
            if (by && by.intValue > 0 && by.intValue != getpid() &&
                (kill(by.intValue, 0) == 0 || errno != ESRCH)) {
               unlink(pin.fileSystemRepresentation);
               [pin release];
               continue;
            }
            unlink(pin.fileSystemRepresentation);
            unlink(u.fileSystemRepresentation);
            unlink(mpath);
         } else {
            unlink(pin.fileSystemRepresentation);
         }
         [pin release];
         continue;
      }
      char pidbuf[32];
      int pidlen = snprintf(pidbuf, sizeof(pidbuf), "%d", getpid());
      if (pidlen > 0)
         (void)write(mfd, pidbuf, (size_t)pidlen);
      close(mfd);

      NSError *err = nil;
      id<MTL4Archive> a = [store->device newArchiveWithURL:pin error:&err];
      unlink(mpath);
      if (!a) {
         unlink(pin.fileSystemRepresentation);
         unlink(u.fileSystemRepresentation);
         [pin release];
         continue;
      }
      [loaded addObject:a];
      [a release];
      [urls addObject:pin];
      [pin release];
      total_bytes += sizes[i];
   }

   free(pins);
   free(sizes);

   if (loaded.count > 0) {
      store->lookup_archives = [[NSArray alloc] initWithArray:loaded];
      store->archive_urls = [[NSArray alloc] initWithArray:urls];
      store->lookup_archives_count = loaded.count;
      store->stats.archives_loaded = (uint32_t)loaded.count;
      atomic_store(&store->stats.archive_bytes, total_bytes);
   }
}

static void
kk_archive_arm_idle_timer(struct kk_mtl_archive *store, bool throttle)
{
   if (!store->save_timer)
      return;
   if (throttle) {
      uint64_t now = kk_now_ns();
      uint64_t prev =
         atomic_load_explicit(&store->last_timer_arm_ns, memory_order_relaxed);
      if (now - prev < 250ULL * NSEC_PER_MSEC)
         return;
      if (!atomic_compare_exchange_strong_explicit(
             &store->last_timer_arm_ns, &prev, now,
             memory_order_relaxed, memory_order_relaxed))
         return;
   }
   dispatch_source_set_timer(
      store->save_timer,
      dispatch_time(DISPATCH_TIME_NOW,
                    KK_MTL_ARCHIVE_SAVE_DELAY_S * NSEC_PER_SEC),
      DISPATCH_TIME_FOREVER, 250ULL * NSEC_PER_MSEC);
}

static void
kk_archive_purge_libraries(struct kk_mtl_archive *store)
{
   @autoreleasepool {
      pthread_mutex_lock(&store->lib_mtx);
      NSUInteger count = store->libraries.count;
      if (count > 0) {
         [store->libraries removeAllObjects];
         [store->libraries_lru removeAllObjects];
      }
      pthread_mutex_unlock(&store->lib_mtx);
      if (count > 0)
         atomic_fetch_add(&store->stats.library_purges, count);
   }
}

/* Must only run on store->archive_queue (or during open()). */
static bool
kk_archive_ensure_archiver_locked(struct kk_mtl_archive *store)
{
   if (store->archiver && store->serializer)
      return true;
   if (!store->work_url)
      return false;

   [store->archiver release];
   store->archiver = nil;
   [store->serializer release];
   store->serializer = nil;

   MTL4PipelineDataSetSerializerDescriptor *sd =
      [MTL4PipelineDataSetSerializerDescriptor new];
   sd.configuration =
      MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
   store->serializer =
      [store->device newPipelineDataSetSerializerWithDescriptor:sd];
   [sd release];
   if (!store->serializer)
      return false;

   MTL4CompilerDescriptor *ad = [MTL4CompilerDescriptor new];
   ad.label = @"kk.vk.archiver";
   ad.pipelineDataSetSerializer = store->serializer;
   NSError *err = nil;
   store->archiver = [store->device newCompilerWithDescriptor:ad error:&err];
   [ad release];
   if (!store->archiver) {
      fprintf(stderr,
              "kk-archive: failed to create archiver MTL4Compiler: %s\n",
              err ? err.localizedDescription.UTF8String : "unknown");
      [store->serializer release];
      store->serializer = nil;
      return false;
   }
   return true;
}

/* Must only run on store->archive_queue. */
static void
kk_archive_release_archiver_locked(struct kk_mtl_archive *store)
{
   [store->archiver release];
   store->archiver = nil;
   [store->serializer release];
   store->serializer = nil;
}

/* Pin and attach a newly flushed generation so lookups in the same process hit
 * it without waiting for restart. Must only run on store->archive_queue. */
static void
kk_archive_attach_generation_locked(struct kk_mtl_archive *store, NSURL *dst)
{
   if (!dst || !store->work_url)
      return;

   pthread_mutex_lock(&store->lookup_mtx);
   NSUInteger cur_count = store->lookup_archives_count;
   pthread_mutex_unlock(&store->lookup_mtx);
   if (cur_count >= KK_MTL_ARCHIVE_GENERATIONS)
      return;

   NSURL *pin = [store->work_url URLByAppendingPathComponent:dst.lastPathComponent];
   if (link(dst.fileSystemRepresentation, pin.fileSystemRepresentation) != 0) {
      if (errno == EEXIST)
         return; /* Already pinned and loaded. */
      if (![[NSFileManager defaultManager] copyItemAtURL:dst
                                                   toURL:pin
                                                   error:nil])
         return;
   }

   NSError *err = nil;
   id<MTL4Archive> a = [store->device newArchiveWithURL:pin error:&err];
   if (!a) {
      unlink(pin.fileSystemRepresentation);
      return;
   }

   pthread_mutex_lock(&store->lookup_mtx);
   NSArray<id<MTL4Archive>> *old_archives = store->lookup_archives;
   NSArray<NSURL *> *old_urls = store->archive_urls;
   MTL4CompilerTaskOptions *old_opts = store->task_options;

   if (store->lookup_archives_count >= KK_MTL_ARCHIVE_GENERATIONS) {
      pthread_mutex_unlock(&store->lookup_mtx);
      [a release];
      unlink(pin.fileSystemRepresentation);
      return;
   }

   NSMutableArray<id<MTL4Archive>> *new_archives =
      old_archives ? [old_archives mutableCopy]
                   : [[NSMutableArray alloc] initWithCapacity:1];
   NSMutableArray<NSURL *> *new_urls =
      old_urls ? [old_urls mutableCopy]
               : [[NSMutableArray alloc] initWithCapacity:1];
   [new_archives addObject:a];
   [new_urls addObject:pin];

   NSArray<id<MTL4Archive>> *immut_archives =
      [[NSArray alloc] initWithArray:new_archives];
   NSArray<NSURL *> *immut_urls = [[NSArray alloc] initWithArray:new_urls];
   [new_archives release];
   [new_urls release];

   MTL4CompilerTaskOptions *new_opts = [MTL4CompilerTaskOptions new];
   new_opts.lookupArchives = immut_archives;

   store->lookup_archives = immut_archives;
   store->archive_urls = immut_urls;
   store->lookup_archives_count = immut_archives.count;
   store->task_options = new_opts;
   pthread_mutex_unlock(&store->lookup_mtx);

   [a release];
   [old_archives release];
   [old_urls release];
   [old_opts release];
}

static MTL4CompilerTaskOptions *
kk_archive_copy_task_options(struct kk_mtl_archive *store)
{
   pthread_mutex_lock(&store->lookup_mtx);
   MTL4CompilerTaskOptions *opts = [store->task_options retain];
   pthread_mutex_unlock(&store->lookup_mtx);
   return opts;
}

static id<MTLComputePipelineState>
kk_archive_lookup_compute(struct kk_mtl_archive *store,
                          MTL4ComputePipelineDescriptor *desc);

static id<MTLRenderPipelineState>
kk_archive_lookup_render(struct kk_mtl_archive *store,
                         MTL4RenderPipelineDescriptor *desc);

/* Must only run on store->archive_queue. */
static void
kk_archive_flush_locked(struct kk_mtl_archive *store)
{
   if (!store->dirty || !store->archiver || !store->serializer ||
       !store->work_url)
      return;

   @autoreleasepool {
      NSFileManager *fm = [NSFileManager defaultManager];
      NSURL *tmp = [store->work_url URLByAppendingPathComponent:@"archive.new"];
      [fm removeItemAtURL:tmp error:nil];

      NSError *err = nil;
      if (![store->serializer serializeAsArchiveAndFlushToURL:tmp error:&err]) {
         fprintf(stderr, "kk-archive: serialize failed: %s\n",
                 err ? err.localizedDescription.UTF8String : "unknown");
         return;
      }

      uint64_t bytes = kk_file_size(tmp);
      if (bytes == 0) {
         [fm removeItemAtURL:tmp error:nil];
         store->dirty = 0;
         kk_archive_release_archiver_locked(store);
         return;
      }

      NSString *hash = kk_file_sha256(tmp);
      if (!hash) {
         [fm removeItemAtURL:tmp error:nil];
         return;
      }

      NSString *fname = [hash stringByAppendingPathExtension:@KK_MTL_ARCHIVE_EXT];
      NSURL *dst = [store->store_url URLByAppendingPathComponent:fname];

      if (![fm createDirectoryAtURL:store->store_url
         withIntermediateDirectories:YES
                          attributes:nil
                               error:nil]) {
         fprintf(stderr, "kk-archive: mkdir failed: %s\n", strerror(errno));
         [fm removeItemAtURL:tmp error:nil];
         return;
      }

      struct stat dst_st;
      bool existed = (stat(dst.fileSystemRepresentation, &dst_st) == 0);
      if (existed) {
         [fm removeItemAtURL:tmp error:nil];
         utimes(dst.fileSystemRepresentation, NULL);
      } else if (rename(tmp.fileSystemRepresentation,
                        dst.fileSystemRepresentation) != 0) {
         fprintf(stderr, "kk-archive: rename failed: %s\n", strerror(errno));
         [fm removeItemAtURL:tmp error:nil];
         return;
      } else {
         atomic_fetch_add(&store->stats.archive_bytes, bytes);
      }

      store->dirty = 0;
      atomic_fetch_add(&store->stats.saves, 1);

      /* Each flush after resetting the serializer is an independent immutable
       * generation; never delete earlier generations here beyond store_trim. */
      kk_store_trim(store, dst);
      kk_archive_attach_generation_locked(store, dst);

      /* Release Metal's in-RAM serialized binary set; recreated lazily on next miss. */
      kk_archive_release_archiver_locked(store);
   }
}

static void
kk_archive_enqueue(struct kk_mtl_archive *store, MTL4PipelineDescriptor *desc,
                   bool is_compute)
{
   if (!store->archiver_enabled || !desc || store->archive_queue_max == 0)
      return;

   uint32_t pending =
      atomic_load_explicit(&store->archive_pending, memory_order_relaxed);
   for (;;) {
      if (pending >= store->archive_queue_max) {
         atomic_fetch_add(&store->stats.archive_dropped, 1);
         return;
      }
      if (atomic_compare_exchange_weak_explicit(
             &store->archive_pending, &pending, pending + 1,
             memory_order_acq_rel, memory_order_relaxed))
         break;
   }

   /* Copy the descriptor so the caller can release/modify its own immediately
    * without racing with the asynchronous background archiver. */
   MTL4PipelineDescriptor *copy = [desc copy];
   if (!copy) {
      atomic_fetch_sub_explicit(&store->archive_pending, 1, memory_order_release);
      return;
   }

   dispatch_group_enter(store->archive_group);
   dispatch_async(store->archive_queue, ^{
      @autoreleasepool {
         id existing =
            is_compute
               ? (id)kk_archive_lookup_compute(
                    store, (MTL4ComputePipelineDescriptor *)copy)
               : (id)kk_archive_lookup_render(
                    store, (MTL4RenderPipelineDescriptor *)copy);
         if (existing) {
            [existing release];
         } else if (kk_archive_ensure_archiver_locked(store)) {
            MTL4CompilerTaskOptions *opts = kk_archive_copy_task_options(store);
            NSError *err = nil;
            id pso = nil;
            if (is_compute) {
               pso = [store->archiver
                  newComputePipelineStateWithDescriptor:
                     (MTL4ComputePipelineDescriptor *)copy
                                    compilerTaskOptions:opts
                                                  error:&err];
            } else {
               pso = [store->archiver
                  newRenderPipelineStateWithDescriptor:copy
                                   compilerTaskOptions:opts
                                                 error:&err];
            }
            [opts release];
            if (pso) {
               [pso release];
               store->dirty++;
               atomic_fetch_add(&store->stats.archived, 1);
               kk_archive_arm_idle_timer(store, false);
            }
         }
         atomic_fetch_sub_explicit(&store->archive_pending, 1,
                                   memory_order_release);
         dispatch_group_leave(store->archive_group);
      }
   });
   /* The heap-copied block retained `copy`; drop our local +1 reference. */
   [copy release];
}

static id<MTLComputePipelineState>
kk_archive_lookup_compute(struct kk_mtl_archive *store,
                          MTL4ComputePipelineDescriptor *desc)
{
   pthread_mutex_lock(&store->lookup_mtx);
   NSArray<id<MTL4Archive>> *archives = [store->lookup_archives retain];
   NSArray<NSURL *> *urls = [store->archive_urls retain];
   pthread_mutex_unlock(&store->lookup_mtx);

   id<MTLComputePipelineState> result = nil;
   NSUInteger count = archives.count;
   for (NSUInteger i = 0; i < count; i++) {
      id<MTL4Archive> a = [archives objectAtIndex:i];
      id<MTLComputePipelineState> p =
         [a newComputePipelineStateWithDescriptor:desc error:nil];
      if (p) {
         if (i < 64) {
            uint64_t bit = 1ULL << i;
            if (!(atomic_fetch_or(&store->archive_used_mask, bit) & bit)) {
               NSURL *u = [urls objectAtIndex:i];
               utimes(u.fileSystemRepresentation, NULL);
            }
         }
         result = p;
         break;
      }
   }
   [archives release];
   [urls release];
   return result;
}

static id<MTLRenderPipelineState>
kk_archive_lookup_render(struct kk_mtl_archive *store,
                         MTL4RenderPipelineDescriptor *desc)
{
   pthread_mutex_lock(&store->lookup_mtx);
   NSArray<id<MTL4Archive>> *archives = [store->lookup_archives retain];
   NSArray<NSURL *> *urls = [store->archive_urls retain];
   pthread_mutex_unlock(&store->lookup_mtx);

   id<MTLRenderPipelineState> result = nil;
   NSUInteger count = archives.count;
   for (NSUInteger i = 0; i < count; i++) {
      id<MTL4Archive> a = [archives objectAtIndex:i];
      id<MTLRenderPipelineState> p =
         [a newRenderPipelineStateWithDescriptor:desc error:nil];
      if (p) {
         if (i < 64) {
            uint64_t bit = 1ULL << i;
            if (!(atomic_fetch_or(&store->archive_used_mask, bit) & bit)) {
               NSURL *u = [urls objectAtIndex:i];
               utimes(u.fileSystemRepresentation, NULL);
            }
         }
         result = p;
         break;
      }
   }
   [archives release];
   [urls release];
   return result;
}

struct kk_mtl_archive *
kk_mtl_archive_open(mtl_device *dev)
{
   if (!dev)
      return NULL;

   const char *enable = getenv("GUESTHOUSE_KOSM_VK_ARCHIVE");
   if (enable && strcmp(enable, "0") == 0)
      return NULL;

   @autoreleasepool {
      uint64_t t0 = kk_now_ns();
      struct kk_mtl_archive *store = calloc(1, sizeof(*store));
      if (!store)
         return NULL;

      id<MTLDevice> mtl_dev = (id<MTLDevice>)dev;
      store->device = [mtl_dev retain];

      const char *log_env = getenv("GUESTHOUSE_KOSM_VK_ARCHIVE_LOG");
      bool log_open = !(log_env && strcmp(log_env, "0") == 0);
      store->log_close = log_open;

      const char *mb_env = getenv("GUESTHOUSE_KOSM_VK_ARCHIVE_MB");
      uint64_t cap_mb =
         (mb_env && atoll(mb_env) > 0) ? (uint64_t)atoll(mb_env)
                                       : KK_MTL_ARCHIVE_STORE_MB;
      store->cap_bytes = cap_mb << 20;

      store->lib_cache_max = KK_MTL_ARCHIVE_LIB_CACHE_MAX;
      const char *lib_max_env = getenv("GUESTHOUSE_KOSM_LIB_CACHE_MAX");
      if (lib_max_env && lib_max_env[0] != '\0') {
         char *end = NULL;
         errno = 0;
         unsigned long val = strtoul(lib_max_env, &end, 10);
         if (errno == 0 && end != lib_max_env && *end == '\0')
            store->lib_cache_max = (NSUInteger)val;
      }

      store->archive_queue_max = KK_MTL_ARCHIVE_QUEUE_MAX;
      const char *q_max_env = getenv("GUESTHOUSE_KOSM_ARCHIVE_QUEUE_MAX");
      if (q_max_env && q_max_env[0] != '\0') {
         char *end = NULL;
         errno = 0;
         unsigned long val = strtoul(q_max_env, &end, 10);
         if (errno == 0 && end != q_max_env && *end == '\0')
            store->archive_queue_max = (uint32_t)(val > 4096ul ? 4096ul : val);
      }

      pthread_mutex_init(&store->lookup_mtx, NULL);
      pthread_mutex_init(&store->lib_mtx, NULL);
      pthread_cond_init(&store->lib_cond, NULL);
      store->libraries = [[NSMutableDictionary alloc] init];
      store->libraries_lru = [[NSMutableOrderedSet alloc] init];
      store->libraries_inflight = [[NSMutableSet alloc] init];
      store->build_slots = dispatch_semaphore_create(KK_MTL_ARCHIVE_IN_FLIGHT);
      store->archive_queue = dispatch_queue_create(
         "kk.vk.archiver",
         dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,
                                                 QOS_CLASS_BACKGROUND, 0));
      store->archive_group = dispatch_group_create();
      store->timer_group = dispatch_group_create();

      /* Builder compiler: no serializer, throttled by build_slots. */
      MTL4CompilerDescriptor *bd = [MTL4CompilerDescriptor new];
      bd.label = @"kk.vk.builder";
      bd.pipelineDataSetSerializer = nil;
      NSError *err = nil;
      store->builder = [store->device newCompilerWithDescriptor:bd error:&err];
      [bd release];
      if (!store->builder) {
         fprintf(stderr, "kk-archive: failed to create builder MTL4Compiler: %s\n",
                 err ? err.localizedDescription.UTF8String : "unknown");
         kk_mtl_archive_close(store);
         return NULL;
      }

      /* Load existing *.mtl4archive generations from the store directory. */
      NSURL *resolved = kk_resolve_store_url(store->device);
      if (resolved) {
         store->store_url = [resolved retain];
         kk_store_load_archives(store);
      }

      store->task_options = [MTL4CompilerTaskOptions new];
      if (store->lookup_archives_count > 0)
         store->task_options.lookupArchives = store->lookup_archives;

      /* Verify Metal 4 archiver availability once at open; release again after
       * each idle flush so serialized binaries do not accumulate in RAM. */
      if (store->work_url && kk_archive_ensure_archiver_locked(store))
         store->archiver_enabled = true;

      /* Always run the idle timer so store->libraries is purged after idle
       * bursts even on 100% archive-hit runs. */
      store->save_timer = dispatch_source_create(
         DISPATCH_SOURCE_TYPE_TIMER, 0, 0, store->archive_queue);
      dispatch_source_set_timer(store->save_timer, DISPATCH_TIME_FOREVER,
                                DISPATCH_TIME_FOREVER, 0);
      dispatch_source_set_event_handler(store->save_timer, ^{
         kk_archive_flush_locked(store);
         if (store->dirty == 0)
            kk_archive_purge_libraries(store);
      });
      dispatch_group_t tg = store->timer_group;
      dispatch_group_enter(tg);
      dispatch_source_set_cancel_handler(store->save_timer, ^{
         dispatch_group_leave(tg);
      });
      dispatch_resume(store->save_timer);

      store->open_ns = kk_now_ns() - t0;
      if (log_open) {
         fprintf(stderr,
                 "kk-archive: %s: %u archives, %llu bytes (open %.1f ms)\n",
                 store->store_url ? store->store_url.path.UTF8String : "(none)",
                 store->stats.archives_loaded,
                 (unsigned long long)atomic_load(&store->stats.archive_bytes),
                 store->open_ns / 1e6);
      }
      return store;
   }
}

void
kk_mtl_archive_close(struct kk_mtl_archive *store)
{
   if (!store)
      return;

   /* Drain all queued archiver compilations, then cancel timer & flush. */
   if (store->archive_group)
      dispatch_group_wait(store->archive_group, DISPATCH_TIME_FOREVER);

   if (store->archive_queue) {
      dispatch_sync(store->archive_queue, ^{
         if (store->save_timer)
            dispatch_source_cancel(store->save_timer);
         kk_archive_flush_locked(store);
         kk_archive_purge_libraries(store);
      });
   }

   if (store->timer_group)
      dispatch_group_wait(store->timer_group, DISPATCH_TIME_FOREVER);

   @autoreleasepool {
      if (store->log_close) {
         struct kk_mtl_archive_stats st;
         kk_mtl_archive_stats(store, &st);
         fprintf(stderr,
                 "kk-archive: %s: %u archives, %llu bytes, "
                 "hits=%llu misses=%llu saved=%llu dropped=%llu "
                 "lib_hits=%llu lib_misses=%llu lib_evict=%llu lib_purge=%llu "
                 "build=%.2f ms\n",
                 store->store_url ? store->store_url.path.UTF8String : "(none)",
                 st.archives_loaded, (unsigned long long)st.archive_bytes,
                 (unsigned long long)st.archive_hits,
                 (unsigned long long)st.archive_misses,
                 (unsigned long long)st.saves,
                 (unsigned long long)st.archive_dropped,
                 (unsigned long long)st.library_hits,
                 (unsigned long long)st.library_misses,
                 (unsigned long long)st.library_evictions,
                 (unsigned long long)st.library_purges,
                 st.pipeline_build_ns / 1e6);
      }

      if (store->save_timer) {
         dispatch_release(store->save_timer);
         store->save_timer = nil;
      }
      if (store->timer_group) {
         dispatch_release(store->timer_group);
         store->timer_group = nil;
      }
      if (store->archive_group) {
         dispatch_release(store->archive_group);
         store->archive_group = nil;
      }
      if (store->archive_queue) {
         dispatch_release(store->archive_queue);
         store->archive_queue = nil;
      }
      if (store->build_slots) {
         dispatch_release(store->build_slots);
         store->build_slots = nil;
      }

      [store->libraries release];
      [store->libraries_lru release];
      [store->libraries_inflight release];
      pthread_cond_destroy(&store->lib_cond);
      pthread_mutex_destroy(&store->lib_mtx);

      [store->task_options release];
      [store->archiver release];
      [store->serializer release];
      [store->builder release];
      [store->lookup_archives release];
      [store->archive_urls release];
      pthread_mutex_destroy(&store->lookup_mtx);

      if (store->work_url) {
         NSURL *work_root = [store->work_url URLByDeletingLastPathComponent];
         [[NSFileManager defaultManager] removeItemAtURL:store->work_url
                                                   error:nil];
         /* Remove .work if empty (ignore error if another process uses it). */
         rmdir(work_root.fileSystemRepresentation);
         [store->work_url release];
      }
      [store->store_url release];
      [store->device release];
   }

   free(store);
}

mtl_library *
kk_mtl_archive_new_library(struct kk_mtl_archive *store, const char *src,
                           enum mtl_language_version msl_version,
                           enum mtl_math_mode math_mode,
                           enum mtl_math_floating_point_functions math_fp_fns)
{
   if (!store || !src)
      return NULL;

   @autoreleasepool {
      size_t src_len = strlen(src);

      /* SHA-256 key over (msl_source, msl_len, msl_version, math_mode, math_fp_fns). */
      uint8_t digest[CC_SHA256_DIGEST_LENGTH];
      CC_SHA256_CTX ctx;
      CC_SHA256_Init(&ctx);
      uint64_t hdr[4] = {
         (uint64_t)src_len,
         (uint64_t)msl_version,
         (uint64_t)math_mode,
         (uint64_t)math_fp_fns,
      };
      CC_SHA256_Update(&ctx, hdr, sizeof(hdr));
      for (size_t at = 0; at < src_len;) {
         size_t chunk = src_len - at;
         if (chunk > (1UL << 30))
            chunk = (1UL << 30);
         CC_SHA256_Update(&ctx, src + at, (CC_LONG)chunk);
         at += chunk;
      }
      CC_SHA256_Final(digest, &ctx);

      NSData *key = [[NSData alloc] initWithBytes:digest length:sizeof(digest)];

      pthread_mutex_lock(&store->lib_mtx);
      for (;;) {
         id<MTLLibrary> cached = [store->libraries objectForKey:key];
         if (cached) {
            [cached retain];
            NSUInteger idx = [store->libraries_lru indexOfObject:key];
            if (idx != NSNotFound && idx + 1 < store->libraries_lru.count) {
               [store->libraries_lru removeObjectAtIndex:idx];
               [store->libraries_lru addObject:key];
            }
            pthread_mutex_unlock(&store->lib_mtx);
            [key release];
            atomic_fetch_add(&store->stats.library_hits, 1);
            return (mtl_library *)cached;
         }
         if (![store->libraries_inflight containsObject:key]) {
            [store->libraries_inflight addObject:key];
            break;
         }
         pthread_cond_wait(&store->lib_cond, &store->lib_mtx);
      }
      pthread_mutex_unlock(&store->lib_mtx);

      NSString *ns_src = [[NSString alloc] initWithBytes:src
                                                  length:src_len
                                                encoding:NSUTF8StringEncoding];
      if (!ns_src) {
         ns_src = [[NSString alloc] initWithBytes:src
                                           length:src_len
                                         encoding:NSASCIIStringEncoding];
      }

      MTLCompileOptions *opts = [MTLCompileOptions new];
      if (msl_version)
         opts.languageVersion = (MTLLanguageVersion)msl_version;
      opts.mathMode = (MTLMathMode)math_mode;
      opts.mathFloatingPointFunctions =
         (MTLMathFloatingPointFunctions)math_fp_fns;

      MTL4LibraryDescriptor *desc = [MTL4LibraryDescriptor new];
      desc.source = ns_src;
      desc.options = opts;

      NSError *err = nil;
      id<MTLLibrary> lib = nil;
      if (ns_src) {
         dispatch_semaphore_wait(store->build_slots, DISPATCH_TIME_FOREVER);
         lib = [store->builder newLibraryWithDescriptor:desc error:&err];
         dispatch_semaphore_signal(store->build_slots);
      }

      [desc release];
      [opts release];
      [ns_src release];

      uint64_t evicted = 0;
      bool cached_now = false;
      pthread_mutex_lock(&store->lib_mtx);
      [store->libraries_inflight removeObject:key];
      if (lib) {
         if (store->lib_cache_max > 0) {
            if ([store->libraries objectForKey:key]) {
               NSUInteger idx = [store->libraries_lru indexOfObject:key];
               if (idx != NSNotFound)
                  [store->libraries_lru removeObjectAtIndex:idx];
            }
            [store->libraries setObject:lib forKey:key];
            [store->libraries_lru addObject:key];
            while (store->libraries_lru.count > store->lib_cache_max) {
               NSData *old_key = [store->libraries_lru objectAtIndex:0];
               [store->libraries removeObjectForKey:old_key];
               [store->libraries_lru removeObjectAtIndex:0];
               evicted++;
            }
            cached_now = true;
         }
         atomic_fetch_add(&store->stats.library_misses, 1);
      } else {
         fprintf(stderr, "kk-archive: failed to create MTLLibrary: %s\n",
                 err ? err.localizedDescription.UTF8String : "invalid source");
      }
      pthread_cond_broadcast(&store->lib_cond);
      pthread_mutex_unlock(&store->lib_mtx);

      if (evicted > 0)
         atomic_fetch_add(&store->stats.library_evictions, evicted);
      if (cached_now)
         kk_archive_arm_idle_timer(store, true);

      [key release];
      return (mtl_library *)lib;
   }
}

mtl_compute_pipeline_state *
kk_mtl_archive_new_compute_pipeline(struct kk_mtl_archive *store,
                                    mtl_function_descriptor *function,
                                    uint64_t max_total_threads_per_threadgroup)
{
   if (!store || !function)
      return NULL;

   @autoreleasepool {
      MTL4ComputePipelineDescriptor *desc = [MTL4ComputePipelineDescriptor new];
      desc.computeFunctionDescriptor = (MTL4FunctionDescriptor *)function;
      desc.maxTotalThreadsPerThreadgroup = max_total_threads_per_threadgroup;

      uint64_t t0 = kk_now_ns();
      bool hit = false;
      id<MTLComputePipelineState> pipeline = nil;

      pipeline = kk_archive_lookup_compute(store, desc);
      if (pipeline)
         hit = true;

      if (!pipeline) {
         MTL4CompilerTaskOptions *opts = kk_archive_copy_task_options(store);
         NSError *err = nil;
         dispatch_semaphore_wait(store->build_slots, DISPATCH_TIME_FOREVER);
         pipeline =
            [store->builder newComputePipelineStateWithDescriptor:desc
                                              compilerTaskOptions:opts
                                                            error:&err];
         dispatch_semaphore_signal(store->build_slots);
         [opts release];

         if (!pipeline) {
            fprintf(stderr,
                    "kk-archive: failed to create MTLComputePipelineState: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
         } else {
            kk_archive_enqueue(store, desc, true);
         }
      }

      uint64_t dt = kk_now_ns() - t0;
      if (pipeline) {
         atomic_fetch_add(&store->stats.pipeline_build_ns, dt);
         if (hit)
            atomic_fetch_add(&store->stats.archive_hits, 1);
         else
            atomic_fetch_add(&store->stats.archive_misses, 1);
      }

      [desc release];
      return (mtl_compute_pipeline_state *)pipeline;
   }
}

mtl_render_pipeline_state *
kk_mtl_archive_new_render_pipeline(struct kk_mtl_archive *store,
                                   mtl_render_pipeline_descriptor *descriptor)
{
   if (!store || !descriptor)
      return NULL;

   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc =
         (MTL4RenderPipelineDescriptor *)descriptor;

      uint64_t t0 = kk_now_ns();
      bool hit = false;
      id<MTLRenderPipelineState> pipeline = nil;

      pipeline = kk_archive_lookup_render(store, desc);
      if (pipeline)
         hit = true;

      if (!pipeline) {
         MTL4CompilerTaskOptions *opts = kk_archive_copy_task_options(store);
         NSError *err = nil;
         dispatch_semaphore_wait(store->build_slots, DISPATCH_TIME_FOREVER);
         pipeline =
            [store->builder newRenderPipelineStateWithDescriptor:desc
                                             compilerTaskOptions:opts
                                                           error:&err];
         dispatch_semaphore_signal(store->build_slots);
         [opts release];

         if (!pipeline) {
            fprintf(stderr,
                    "kk-archive: failed to create MTLRenderPipelineState: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
         } else {
            kk_archive_enqueue(store, desc, false);
         }
      }

      uint64_t dt = kk_now_ns() - t0;
      if (pipeline) {
         atomic_fetch_add(&store->stats.pipeline_build_ns, dt);
         if (hit)
            atomic_fetch_add(&store->stats.archive_hits, 1);
         else
            atomic_fetch_add(&store->stats.archive_misses, 1);
      }

      return (mtl_render_pipeline_state *)pipeline;
   }
}

void
kk_mtl_archive_stats(const struct kk_mtl_archive *store,
                     struct kk_mtl_archive_stats *out)
{
   if (!out)
      return;
   memset(out, 0, sizeof(*out));
   if (!store)
      return;

   out->archives_loaded = store->stats.archives_loaded;
   out->archive_bytes = atomic_load(&store->stats.archive_bytes);
   out->library_hits = atomic_load(&store->stats.library_hits);
   out->library_misses = atomic_load(&store->stats.library_misses);
   out->archive_hits = atomic_load(&store->stats.archive_hits);
   out->archive_misses = atomic_load(&store->stats.archive_misses);
   out->archived = atomic_load(&store->stats.archived);
   out->saves = atomic_load(&store->stats.saves);
   out->pipeline_build_ns = atomic_load(&store->stats.pipeline_build_ns);
   out->archive_dropped = atomic_load(&store->stats.archive_dropped);
   out->library_evictions = atomic_load(&store->stats.library_evictions);
   out->library_purges = atomic_load(&store->stats.library_purges);
}
