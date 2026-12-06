/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom helper: libraries, pipelines, the pipeline archive. See
 * kosm_host_pipeline.h and PROTOCOL.md section 8.
 *
 * Metal 4 throughout, as this tree's bridge .m files. Two MTL4Compilers of our
 * own: the builder, which builds every pipeline asynchronously (many at once
 * in Metal's compiler service); and the archiver, whose
 * MTL4PipelineDataSetSerializer collects the archive to be: each pipeline the
 * builder made is built once more there, one at a time on a background queue
 * (it hits Metal's cache), because a serializer on a compiler with several
 * asynchronous builds in flight crashes inside Metal (macOS 27.2: 5
 * concurrent builds, SIGSEGV/SIGTRAP in MTLSchedulerRequest's XPC block; 1 or
 * 2 did not).
 *
 * Archives come in generations: ARCHIVE (the path) and ARCHIVE.<n>, all opened
 * at start (an MTL4Archive opens in 1-3 ms) as the lookup archives of both
 * compilers. A serializer only holds what its own process built, so each
 * process writes a generation of its own holding only the pipelines none of
 * the opened archives had (checked with MTL4Archive's own lookup, which never
 * compiles); a process that built nothing new writes nothing. The newest
 * KOSM_PIPELINE_GENERATIONS stay; older ones are removed at start (their
 * pipelines are built again once and land in a new generation).
 * Nothing here asks Metal to fail on an archive miss (crashes when
 * asynchronous).
 *
 * Needs ARC (-fobjc-arc); this tree's other .m files are built without it.
 */
#if !__has_feature(objc_arc)
#error "kosm_host_pipeline.m needs -fobjc-arc"
#endif

#include "kosm_host_pipeline.h"

#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#import <objc/runtime.h>

#include <mach/mach_time.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

#define KOSM_PIPELINE_DEFAULT_ID  "com.ruxn.guesthouse.pvg-host"
#define KOSM_PIPELINE_ARCHIVE_NAME "kosm-pipelines.mtl4archive"
#define KOSM_PIPELINE_SAVE_DELAY_S 3
#define KOSM_PIPELINE_GENERATIONS 16
/* Builds the queue keeps in Metal's compiler at once. The rest
 * wait in the queue, where a draw that needs one can still start it first
 * (kosm_host_pipeline_get): with every build handed over at once, a waited-for
 * one stood behind the whole burst at QoS utility (a cold CS2 load: about
 * 1,000 pipelines, against the kernel's 30 s fence limit). Enough to keep
 * the compiler service on every core: on the M5, 716 cold pipelines were
 * ready 3-6 % later at 32 than with no limit, 7-8 % at 12; the waited-for
 * last one 41-43 ms instead of 1.5-1.7 s. */
#ifndef KOSM_PIPELINE_IN_FLIGHT
#define KOSM_PIPELINE_IN_FLIGHT   32
#endif

/* Test only (not in the header): the record has no vertex descriptor, since
 * KosmicKrisp fetches vertices in the shader; older AIR sets with [[stage_in]]
 * need one. Returns an MTLVertexDescriptor or nil. */
id (*kosm_host_pipeline_test_vertex_descriptor)(mtl_function_descriptor *vertex);

enum { PL_QUEUED = 0, PL_BUILT = 1, PL_REFUSED = 2 };

struct kosm_host_pipelines {
   id<MTLDevice> device;
   id<MTL4Compiler> compiler;    /* builder, no serializer */
   id<MTL4Compiler> archiver;    /* nil: no archive */
   id<MTL4PipelineDataSetSerializer> serializer; /* the archiver's */
   NSArray<id<MTL4Archive>> *archives;           /* opened at start, newest first */
   MTL4CompilerTaskOptions *options;
   NSURL *url;                   /* the base path */
   NSURL *own;                   /* this process's generation, once saved */
   uint64_t own_bytes;
   dispatch_queue_t queue;       /* builds, QoS utility */
   dispatch_queue_t urgent;      /* builds a waiter started, QoS user-initiated */
   dispatch_semaphore_t slots;   /* builds of the queue in Metal's compiler */
   dispatch_queue_t save_queue;  /* archiver builds and saves, QoS background */
   dispatch_group_t inflight;    /* every queued build */
   os_unfair_lock lib_lock;
   NSMutableDictionary<NSData *, id<MTLLibrary>> *libraries;
   _Atomic uint64_t dirty;       /* builds since the last save */
   _Atomic uint64_t generation;  /* bumps at each build end, for the save delay */
   _Atomic int pending;          /* builds and archiver builds not ended */
   struct {
      _Atomic uint64_t libraries, library_hits, library_refused, queued,
         built, refused, waits, wait_ns, wait_max_ns, saves, archive_bytes,
         hurried, build_ns, build_max_ns, archive_hits, archived;
   } st;
   uint64_t archive_open_ns;
   dispatch_source_t reporter;   /* GUESTHOUSE_KOSM_STATS_MS: a line of the counters */
   FILE *dump;                   /* GUESTHOUSE_KOSM_PIPELINE_DUMP: what was asked for */
   NSString *dump_dir;
   os_unfair_lock dump_lock;
};

struct kosm_host_pipeline {
   _Atomic int refs;
   _Atomic int state;
   void *object;                  /* +1, CFBridgingRetain'd */
   dispatch_group_t done;
   struct kosm_host_pipelines *owner;
   /* the build is started once, by the queue or by a waiter */
   _Atomic int started;
   bool slot;                     /* it holds one of the queue's slots */
   dispatch_block_t start;        /* hands the build to Metal's compiler */
   uint64_t start_ns;             /* when it was handed over */
   uint32_t max_threads;          /* compute: maxTotalThreadsPerThreadgroup */
};

static uint64_t
now_ns(void)
{
   return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static void
max_store(_Atomic uint64_t *a, uint64_t v)
{
   uint64_t o = atomic_load_explicit(a, memory_order_relaxed);
   while (o < v && !atomic_compare_exchange_weak(a, &o, v))
      ;
}

static uint64_t
file_size(NSURL *url)
{
   NSNumber *n = [[NSFileManager defaultManager] attributesOfItemAtPath:url.path error:nil][NSFileSize];
   return n.unsignedLongLongValue;
}

static NSURL *
archive_url(const char *path)
{
   if (!path)
      path = getenv("GUESTHOUSE_KOSM_ARCHIVE");
   if (path)
      return path[0] ? [NSURL fileURLWithPath:@(path)] : nil;
   NSString *ident = [NSBundle mainBundle].bundleIdentifier ?: @KOSM_PIPELINE_DEFAULT_ID;
   NSURL *caches = [[NSFileManager defaultManager] URLsForDirectory:NSCachesDirectory
                                                          inDomains:NSUserDomainMask].firstObject;
   NSURL *dir = [caches URLByAppendingPathComponent:ident isDirectory:YES];
   [[NSFileManager defaultManager] createDirectoryAtURL:dir withIntermediateDirectories:YES
                                             attributes:nil error:nil];
   return [dir URLByAppendingPathComponent:@KOSM_PIPELINE_ARCHIVE_NAME];
}

/* ARCHIVE and ARCHIVE.<n> beside it, newest first; the oldest beyond
 * KOSM_PIPELINE_GENERATIONS are removed. */
static NSArray<id<MTL4Archive>> *
open_generations(struct kosm_host_pipelines *p)
{
   NSFileManager *fm = [NSFileManager defaultManager];
   NSURL *dir = p->url.URLByDeletingLastPathComponent;
   NSString *base = p->url.lastPathComponent;
   NSMutableArray<NSURL *> *files = [NSMutableArray array];
   for (NSURL *u in [fm contentsOfDirectoryAtURL:dir includingPropertiesForKeys:@[ NSURLContentModificationDateKey ]
                                          options:0 error:nil]) {
      NSString *n = u.lastPathComponent;
      if ([n isEqual:base] || ([n hasPrefix:[base stringByAppendingString:@"."]] && ![n hasSuffix:@".new"]))
         [files addObject:u];
   }
   [files sortUsingComparator:^NSComparisonResult(NSURL *a, NSURL *b) {
      NSDate *da = nil, *db = nil;
      [a getResourceValue:&da forKey:NSURLContentModificationDateKey error:nil];
      [b getResourceValue:&db forKey:NSURLContentModificationDateKey error:nil];
      return [db compare:da];
   }];
   NSMutableArray<id<MTL4Archive>> *out = [NSMutableArray array];
   uint64_t t0 = now_ns(), bytes = 0;
   for (NSUInteger i = 0; i < files.count; i++) {
      if (i >= KOSM_PIPELINE_GENERATIONS) {
         [fm removeItemAtURL:files[i] error:nil];
         continue;
      }
      NSError *err = nil;
      id<MTL4Archive> a = [p->device newArchiveWithURL:files[i] error:&err];
      if (!a) {
         fprintf(stderr, "kosm: pipeline archive %s not opened: %s\n", files[i].path.UTF8String,
                 err.localizedDescription.UTF8String);
         continue;
      }
      [out addObject:a];
      bytes += file_size(files[i]);
   }
   p->archive_open_ns = out.count ? now_ns() - t0 : 0;
   p->st.archive_bytes = bytes;
   return out;
}

static bool
in_archives(struct kosm_host_pipelines *p, MTL4PipelineDescriptor *d, bool compute)
{
   for (id<MTL4Archive> a in p->archives) {
      id o = compute ? (id)[a newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)d error:nil]
                     : (id)[a newRenderPipelineStateWithDescriptor:d error:nil];
      if (o)
         return true;
   }
   return false;
}

/* GUESTHOUSE_KOSM_STATS_MS: every so many ms one line of the counters on
 * stderr, while they move (beside the helper's own stats line). */
static void
report_start(struct kosm_host_pipelines *p)
{
   const char *e = getenv("GUESTHOUSE_KOSM_STATS_MS");
   uint64_t ms = e ? strtoull(e, NULL, 10) : 0;
   if (!ms)
      return;
   p->reporter = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0,
      dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
   dispatch_source_set_timer(p->reporter, dispatch_time(DISPATCH_TIME_NOW, ms * NSEC_PER_MSEC),
                             ms * NSEC_PER_MSEC, ms * NSEC_PER_MSEC / 10);
   __block uint64_t last = 0;
   dispatch_source_set_event_handler(p->reporter, ^{
      uint64_t moved = p->st.queued + p->st.built + p->st.refused + p->st.waits + p->st.libraries +
                       p->st.library_hits + p->st.archive_hits + p->st.archived + p->st.saves;
      if (moved == last)
         return;
      last = moved;
      fprintf(stderr,
              "kosm pipelines unix=%.3f libraries %llu library_hits %llu queued %llu built %llu refused %llu "
              "build_ms %.1f build_max_ms %.1f waits %llu hurried %llu wait_ms %.1f wait_max_ms %.1f "
              "in_archive %llu archived %llu saves %llu archive_bytes %llu\n",
              clock_gettime_nsec_np(CLOCK_REALTIME) / 1e9, (unsigned long long)p->st.libraries,
              (unsigned long long)p->st.library_hits, (unsigned long long)p->st.queued,
              (unsigned long long)p->st.built, (unsigned long long)p->st.refused, p->st.build_ns / 1e6,
              p->st.build_max_ns / 1e6, (unsigned long long)p->st.waits, (unsigned long long)p->st.hurried,
              p->st.wait_ns / 1e6, p->st.wait_max_ns / 1e6, (unsigned long long)p->st.archive_hits,
              (unsigned long long)p->st.archived, (unsigned long long)p->st.saves,
              (unsigned long long)p->st.archive_bytes);
   });
   dispatch_resume(p->reporter);
}

/* GUESTHOUSE_KOSM_PIPELINE_DUMP=DIR (debugging): every library's bytes as
 * DIR/lib-<key>.bin and one line a library and a pipeline in
 * DIR/pipelines-<pid>.txt, enough to ask for the same again without a guest. */
static char dump_key_tag;

static void
dump_start(struct kosm_host_pipelines *p)
{
   const char *dir = getenv("GUESTHOUSE_KOSM_PIPELINE_DUMP");
   if (!dir || !dir[0])
      return;
   p->dump_dir = @(dir);
   [[NSFileManager defaultManager] createDirectoryAtPath:p->dump_dir withIntermediateDirectories:YES
                                              attributes:nil error:nil];
   p->dump = fopen([NSString stringWithFormat:@"%@/pipelines-%d.txt", p->dump_dir, getpid()].UTF8String, "a");
   p->dump_lock = OS_UNFAIR_LOCK_INIT;
}

static NSString *
hex(const void *bytes, size_t n)
{
   NSMutableString *s = [NSMutableString stringWithCapacity:n * 2];
   for (size_t i = 0; i < n; i++)
      [s appendFormat:@"%02x", ((const uint8_t *)bytes)[i]];
   return s;
}

static void
dump_line(struct kosm_host_pipelines *p, NSString *line)
{
   os_unfair_lock_lock(&p->dump_lock);
   fprintf(p->dump, "%.3f %s\n", now_ns() / 1e6, line.UTF8String);
   fflush(p->dump);
   os_unfair_lock_unlock(&p->dump_lock);
}

/* "<library key> <name>" of a function descriptor, "- -" for none */
static NSString *
dump_function(MTL4FunctionDescriptor *f)
{
   if (![f isKindOfClass:[MTL4LibraryFunctionDescriptor class]])
      return @"- -";
   MTL4LibraryFunctionDescriptor *l = (MTL4LibraryFunctionDescriptor *)f;
   NSData *k = l.library ? objc_getAssociatedObject(l.library, &dump_key_tag) : nil;
   return [NSString stringWithFormat:@"%@ %@", k ? hex(k.bytes, k.length) : @"-", l.name ?: @"-"];
}

struct kosm_host_pipelines *
kosm_host_pipelines_create(mtl_device *device, const char *archive_path)
{
   @autoreleasepool {
      struct kosm_host_pipelines *p = calloc(1, sizeof(*p));
      p->device = (__bridge id<MTLDevice>)device;
      p->url = archive_url(archive_path);
      p->lib_lock = OS_UNFAIR_LOCK_INIT;
      p->libraries = [NSMutableDictionary dictionary];
      p->inflight = dispatch_group_create();
      p->queue = dispatch_queue_create("kosm.pipelines",
         dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
      p->urgent = dispatch_queue_create("kosm.pipelines.urgent",
         dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_CONCURRENT, QOS_CLASS_USER_INITIATED, 0));
      p->slots = dispatch_semaphore_create(KOSM_PIPELINE_IN_FLIGHT);
      p->save_queue = dispatch_queue_create("kosm.pipelines.save",
         dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_BACKGROUND, 0));

      NSError *err = nil;
      MTL4CompilerDescriptor *cd = [MTL4CompilerDescriptor new];
      cd.label = @"kosm";
      if (p->url) {
         /* Binaries only: with descriptors too, serializeAsArchiveAndFlushToURL
          * fails (no error given). */
         MTL4PipelineDataSetSerializerDescriptor *sd = [MTL4PipelineDataSetSerializerDescriptor new];
         sd.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
         p->serializer = [p->device newPipelineDataSetSerializerWithDescriptor:sd];
         MTL4CompilerDescriptor *ad = [MTL4CompilerDescriptor new];
         ad.label = @"kosm archiver";
         ad.pipelineDataSetSerializer = p->serializer;
         p->archiver = [p->device newCompilerWithDescriptor:ad error:&err];
         if (!p->archiver) {
            fprintf(stderr, "kosm: no archiver: %s\n", err.localizedDescription.UTF8String);
            p->serializer = nil;
         }

         p->archives = open_generations(p);
      }
      p->compiler = [p->device newCompilerWithDescriptor:cd error:&err];
      if (!p->compiler) {
         fprintf(stderr, "kosm: no MTL4Compiler: %s\n", err.localizedDescription.UTF8String);
         free(p);
         return NULL;
      }
      p->options = [MTL4CompilerTaskOptions new];
      if (p->archives.count)
         p->options.lookupArchives = p->archives;
      dump_start(p);
      report_start(p);
      return p;
   }
}

/* Libraries */

mtl_library *
kosm_host_library_get(struct kosm_host_pipelines *p, const struct kosm_create_library *rec,
                     const void *bytes)
{
   @autoreleasepool {
      uint32_t kind = kosm_hdr_arg(rec->hdr);
      uint8_t key[CC_SHA256_DIGEST_LENGTH + 16];
      uint32_t extra[4] = {kind, rec->msl_version, rec->math_mode, rec->math_fp_functions};
      CC_SHA256(bytes, rec->size, key);
      memcpy(key + CC_SHA256_DIGEST_LENGTH, extra, sizeof(extra));
      NSData *k = [NSData dataWithBytes:key length:sizeof(key)];

      os_unfair_lock_lock(&p->lib_lock);
      id<MTLLibrary> lib = p->libraries[k];
      os_unfair_lock_unlock(&p->lib_lock);
      if (lib) {
         atomic_fetch_add(&p->st.library_hits, 1);
         return (__bridge_retained void *)lib;
      }

      NSError *err = nil;
      if (kind == KOSM_LIBRARY_METALLIB) {
         dispatch_data_t d = dispatch_data_create(bytes, rec->size, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
         lib = [p->device newLibraryWithData:d error:&err];
      } else if (kind == KOSM_LIBRARY_MSL) {
         /* Debug and fallback form: compiles here, on the calling thread. */
         NSString *src = [[NSString alloc] initWithBytes:bytes length:strnlen(bytes, rec->size)
                                                encoding:NSUTF8StringEncoding];
         MTLCompileOptions *o = [MTLCompileOptions new];
         o.languageVersion = (MTLLanguageVersion)rec->msl_version;
         o.mathMode = (MTLMathMode)rec->math_mode;
         o.mathFloatingPointFunctions = (MTLMathFloatingPointFunctions)rec->math_fp_functions;
         MTL4LibraryDescriptor *ld = [MTL4LibraryDescriptor new];
         ld.source = src;
         ld.options = o;
         lib = src ? [p->compiler newLibraryWithDescriptor:ld error:&err] : nil;
      }
      if (!lib) {
         atomic_fetch_add(&p->st.library_refused, 1);
         fprintf(stderr, "kosm: library %u (%u bytes, kind %u) refused: %s\n", rec->id, rec->size,
                 kind, err ? err.localizedDescription.UTF8String : "unknown kind");
         return NULL;
      }
      os_unfair_lock_lock(&p->lib_lock);
      id<MTLLibrary> had = p->libraries[k];
      if (had)
         lib = had; /* another thread made it meanwhile */
      else
         p->libraries[k] = lib;
      os_unfair_lock_unlock(&p->lib_lock);
      if (p->dump && !had) {
         objc_setAssociatedObject(lib, &dump_key_tag, k, OBJC_ASSOCIATION_RETAIN);
         NSString *name = hex(key, sizeof(key));
         [[NSData dataWithBytes:bytes length:rec->size]
            writeToFile:[NSString stringWithFormat:@"%@/lib-%@.bin", p->dump_dir, name] atomically:YES];
         dump_line(p, [NSString stringWithFormat:@"L %@ %u %u %u %u %u", name, kind, rec->size, rec->msl_version,
                                                 rec->math_mode, rec->math_fp_functions]);
      }
      atomic_fetch_add(had ? &p->st.library_hits : &p->st.libraries, 1);
      return (__bridge_retained void *)lib;
   }
}

/* Saving */

static void
save_now(struct kosm_host_pipelines *p)
{
   uint64_t dirty = atomic_exchange(&p->dirty, 0);
   if (!dirty || !p->archiver)
      return;
   @autoreleasepool {
      if (!p->own) {
         NSString *n = [NSString stringWithFormat:@"%@.%llx-%d", p->url.lastPathComponent,
                                                  (unsigned long long)clock_gettime_nsec_np(CLOCK_REALTIME), getpid()];
         p->own = [[NSFileManager defaultManager] fileExistsAtPath:p->url.path]
                     ? [p->url.URLByDeletingLastPathComponent URLByAppendingPathComponent:n]
                     : p->url;
      }
      NSURL *tmp = [p->own URLByAppendingPathExtension:@"new"];
      [[NSFileManager defaultManager] removeItemAtURL:tmp error:nil];
      NSError *err = nil;
      if (![p->serializer serializeAsArchiveAndFlushToURL:tmp error:&err]) {
         fprintf(stderr, "kosm: pipeline archive not saved: %s\n", err.localizedDescription.UTF8String);
         atomic_fetch_add(&p->dirty, dirty);
         return;
      }
      uint64_t bytes = file_size(tmp);
      if (rename(tmp.fileSystemRepresentation, p->own.fileSystemRepresentation) != 0) {
         fprintf(stderr, "kosm: pipeline archive not moved into place: %s\n", strerror(errno));
         return;
      }
      atomic_fetch_add(&p->st.archive_bytes, bytes - p->own_bytes);
      p->own_bytes = bytes;
      atomic_fetch_add(&p->st.saves, 1);
   }
}

void
kosm_host_pipelines_save(struct kosm_host_pipelines *p)
{
   dispatch_sync(p->save_queue, ^{ save_now(p); });
}

/* A save a few seconds after the last build of a burst, never during one. */
static void
save_later(struct kosm_host_pipelines *p)
{
   if (!p->archiver)
      return;
   uint64_t gen = atomic_load(&p->generation);
   dispatch_after(dispatch_time(DISPATCH_TIME_NOW, KOSM_PIPELINE_SAVE_DELAY_S * NSEC_PER_SEC),
                  p->save_queue, ^{
                     if (atomic_load(&p->generation) == gen && atomic_load(&p->pending) == 0)
                        save_now(p);
                  });
}

/* Pipelines */

/* The archiver builds what the builder built, one at a time, then a save
 * follows a few seconds after the last. */
static void
archive_later(struct kosm_host_pipelines *p, MTL4PipelineDescriptor *d, bool compute)
{
   atomic_fetch_add(&p->pending, 1);
   dispatch_group_enter(p->inflight);
   dispatch_async(p->save_queue, ^{
      @autoreleasepool {
         NSError *e = nil;
         bool had = in_archives(p, d, compute);
         id o = had ? nil : compute
            ? (id)[p->archiver newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)d
                                                 compilerTaskOptions:p->options error:&e]
            : (id)[p->archiver newRenderPipelineStateWithDescriptor:d compilerTaskOptions:p->options
                                                               error:&e];
         if (had)
            atomic_fetch_add(&p->st.archive_hits, 1);
         if (o) {
            atomic_fetch_add(&p->dirty, 1);
            atomic_fetch_add(&p->st.archived, 1);
         }
         atomic_fetch_add(&p->generation, 1);
         bool last = atomic_fetch_sub(&p->pending, 1) == 1;
         dispatch_group_leave(p->inflight);
         if (last)
            save_later(p);
      }
   });
}

static void
pipeline_ended(struct kosm_host_pipeline *pl, id object, NSError *err, const char *what,
               MTL4PipelineDescriptor *d)
{
   struct kosm_host_pipelines *p = pl->owner;
   if (pl->slot)
      dispatch_semaphore_signal(p->slots);
   uint64_t took = now_ns() - pl->start_ns;
   atomic_fetch_add(&p->st.build_ns, took);
   max_store(&p->st.build_max_ns, took);
   if (object) {
      if (what[0] == 'c')
         pl->max_threads = (uint32_t)((id<MTLComputePipelineState>)object).maxTotalThreadsPerThreadgroup;
      pl->object = (__bridge_retained void *)object;
      atomic_fetch_add(&p->st.built, 1);
      if (p->archiver)
         archive_later(p, d, what[0] == 'c');
      atomic_store_explicit(&pl->state, PL_BUILT, memory_order_release);
   } else {
      atomic_fetch_add(&p->st.refused, 1);
      fprintf(stderr, "kosm: %s pipeline refused: %s\n", what,
              err ? err.localizedDescription.UTF8String : "no function");
      atomic_store_explicit(&pl->state, PL_REFUSED, memory_order_release);
   }
   atomic_fetch_add(&p->generation, 1);
   atomic_fetch_sub(&p->pending, 1);
   pl->start = nil;
   dispatch_group_leave(pl->done);
   dispatch_group_leave(p->inflight);
   kosm_host_pipeline_release(pl);
}

/* The queue's turn: start the build unless a waiter did. Holds a slot
 * while it is in Metal's compiler. */
static void
queue_start(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl)
{
   if (atomic_load_explicit(&pl->started, memory_order_acquire))
      return;
   dispatch_semaphore_wait(p->slots, DISPATCH_TIME_FOREVER);
   int no = 0;
   if (!atomic_compare_exchange_strong(&pl->started, &no, 1)) {
      dispatch_semaphore_signal(p->slots);
      return;
   }
   pl->slot = true;
   dispatch_block_t start = pl->start; /* pipeline_ended clears the field */
   start();
}

static struct kosm_host_pipeline *
pipeline_new(struct kosm_host_pipelines *p)
{
   struct kosm_host_pipeline *pl = calloc(1, sizeof(*pl));
   pl->refs = 2; /* the caller's and the build's */
   pl->owner = p;
   pl->done = dispatch_group_create();
   dispatch_group_enter(pl->done);
   dispatch_group_enter(p->inflight);
   atomic_fetch_add(&p->pending, 1);
   atomic_fetch_add(&p->st.queued, 1);
   return pl;
}

struct kosm_host_pipeline *
kosm_host_pipeline_render(struct kosm_host_pipelines *p, const struct kosm_create_render_pipeline *rec,
                         mtl_function_descriptor *vertex, mtl_function_descriptor *fragment)
{
   struct kosm_host_pipeline *pl = pipeline_new(p);
   struct kosm_create_render_pipeline r = *rec;
   MTL4FunctionDescriptor *vs = (__bridge MTL4FunctionDescriptor *)vertex;
   MTL4FunctionDescriptor *fs = (__bridge MTL4FunctionDescriptor *)fragment;
   if (p->dump)
      dump_line(p, [NSString stringWithFormat:@"R %@ %@ %@", hex(&r, sizeof(r)), dump_function(vs),
                                              dump_function(fs)]);
   pl->start = ^{
      @autoreleasepool {
         pl->start_ns = now_ns();
         if (!vs) {
            pipeline_ended(pl, nil, nil, "render", nil);
            return;
         }
         MTL4RenderPipelineDescriptor *d = [MTL4RenderPipelineDescriptor new];
         d.vertexFunctionDescriptor = vs;
         d.fragmentFunctionDescriptor = fs;
         if (kosm_host_pipeline_test_vertex_descriptor)
            d.vertexDescriptor = kosm_host_pipeline_test_vertex_descriptor(vertex);
         d.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)r.topology_class;
         d.rasterSampleCount = r.raster_samples ? r.raster_samples : 1;
         d.rasterizationEnabled = r.rasterization != 0;
         d.maxVertexAmplificationCount = r.max_amplification ? r.max_amplification : 1;
         uint32_t pl_arg = kosm_hdr_arg(r.hdr);
         for (unsigned i = 0; i < KOSM_MAX_COLOR; i++) {
            if (!r.color_format[i])
               continue;
            MTL4RenderPipelineColorAttachmentDescriptor *c = d.colorAttachments[i];
            c.pixelFormat = (MTLPixelFormat)r.color_format[i];
            const struct kosm_blend *b = &r.blend[i];
            if (pl_arg & 1u)
               c.writeMask = (MTLColorWriteMask)(b->pad & 0xfu);
            c.blendingState = b->enabled ? MTL4BlendStateEnabled : MTL4BlendStateDisabled;
            if (b->enabled) {
               c.sourceRGBBlendFactor = b->src_rgb;
               c.destinationRGBBlendFactor = b->dst_rgb;
               c.rgbBlendOperation = b->op_rgb;
               c.sourceAlphaBlendFactor = b->src_alpha;
               c.destinationAlphaBlendFactor = b->dst_alpha;
               c.alphaBlendOperation = b->op_alpha;
            }
         }
         /* depth_format, stencil_format: MTL4RenderPipelineDescriptor has none. */
         [p->compiler newRenderPipelineStateWithDescriptor:d
                                       compilerTaskOptions:p->options
                                         completionHandler:^(id<MTLRenderPipelineState> s, NSError *e) {
                                            pipeline_ended(pl, s, e, "render", d);
                                         }];
      }
   };
   dispatch_async(p->queue, ^{ queue_start(p, pl); });
   return pl;
}

struct kosm_host_pipeline *
kosm_host_pipeline_compute(struct kosm_host_pipelines *p, const struct kosm_create_compute_pipeline *rec,
                          mtl_function_descriptor *function)
{
   struct kosm_host_pipeline *pl = pipeline_new(p);
   uint32_t max_threads = rec->max_threads;
   MTL4FunctionDescriptor *fn = (__bridge MTL4FunctionDescriptor *)function;
   if (p->dump)
      dump_line(p, [NSString stringWithFormat:@"C %u %@", max_threads, dump_function(fn)]);
   pl->start = ^{
      @autoreleasepool {
         pl->start_ns = now_ns();
         if (!fn) {
            pipeline_ended(pl, nil, nil, "compute", nil);
            return;
         }
         MTL4ComputePipelineDescriptor *d = [MTL4ComputePipelineDescriptor new];
         d.computeFunctionDescriptor = fn;
         if (max_threads)
            d.maxTotalThreadsPerThreadgroup = max_threads;
         [p->compiler newComputePipelineStateWithDescriptor:d
                                        compilerTaskOptions:p->options
                                          completionHandler:^(id<MTLComputePipelineState> s, NSError *e) {
                                             pipeline_ended(pl, s, e, "compute", d);
                                          }];
      }
   };
   dispatch_async(p->queue, ^{ queue_start(p, pl); });
   return pl;
}

uint32_t
kosm_host_pipeline_max_threads(const struct kosm_host_pipeline *pl)
{
   return atomic_load_explicit(&pl->state, memory_order_acquire) == PL_BUILT ? pl->max_threads : 0;
}

void
kosm_host_attachment_depth_plane(void *descriptor, uint32_t plane, bool resolve)
{
   MTLRenderPassAttachmentDescriptor *d = (__bridge MTLRenderPassAttachmentDescriptor *)descriptor;
   if (resolve)
      d.resolveDepthPlane = plane;
   else
      d.depthPlane = plane;
}

void
kosm_host_visibility_accumulate(void *descriptor)
{
   MTL4RenderPassDescriptor *d = (__bridge MTL4RenderPassDescriptor *)descriptor;
   d.visibilityResultType = MTLVisibilityResultTypeAccumulate;
}

bool
kosm_host_pipeline_ready(const struct kosm_host_pipeline *pl)
{
   return atomic_load_explicit(&pl->state, memory_order_acquire) != PL_QUEUED;
}

void *
kosm_host_pipeline_get(struct kosm_host_pipeline *pl)
{
   int s = atomic_load_explicit(&pl->state, memory_order_acquire);
   if (s == PL_QUEUED) {
      struct kosm_host_pipelines *p = pl->owner;
      uint64_t t0 = now_ns();
      /* still in the queue, so start it now, ahead of the queue and at
       * user-initiated QoS (the compiler service runs a request at its
       * sender's QoS), without a slot */
      int no = 0;
      if (atomic_compare_exchange_strong(&pl->started, &no, 1)) {
         atomic_fetch_add(&p->st.hurried, 1);
         dispatch_async(p->urgent, pl->start);
      }
      dispatch_group_wait(pl->done, DISPATCH_TIME_FOREVER);
      uint64_t w = now_ns() - t0;
      atomic_fetch_add(&p->st.waits, 1);
      atomic_fetch_add(&p->st.wait_ns, w);
      max_store(&p->st.wait_max_ns, w);
      s = atomic_load_explicit(&pl->state, memory_order_acquire);
   }
   return s == PL_BUILT ? pl->object : NULL;
}

void
kosm_host_pipeline_retain(struct kosm_host_pipeline *pl)
{
   atomic_fetch_add(&pl->refs, 1);
}

void
kosm_host_pipeline_release(struct kosm_host_pipeline *pl)
{
   if (atomic_fetch_sub(&pl->refs, 1) != 1)
      return;
   if (pl->object)
      CFRelease(pl->object);
   pl->done = nil;
   free(pl);
}

void
kosm_host_pipelines_stats(struct kosm_host_pipelines *p, struct kosm_host_pipeline_stats *o)
{
   o->libraries = p->st.libraries;
   o->library_hits = p->st.library_hits;
   o->library_refused = p->st.library_refused;
   o->queued = p->st.queued;
   o->built = p->st.built;
   o->refused = p->st.refused;
   o->waits = p->st.waits;
   o->wait_ns = p->st.wait_ns;
   o->wait_max_ns = p->st.wait_max_ns;
   o->hurried = p->st.hurried;
   o->archive_open_ns = p->archive_open_ns;
   o->archive_bytes = p->st.archive_bytes;
   o->saves = p->st.saves;
   o->build_ns = p->st.build_ns;
   o->build_max_ns = p->st.build_max_ns;
   o->archive_hits = p->st.archive_hits;
   o->archived = p->st.archived;
}

void
kosm_host_pipelines_destroy(struct kosm_host_pipelines *p)
{
   if (!p)
      return;
   if (p->reporter)
      dispatch_source_cancel(p->reporter);
   dispatch_group_wait(p->inflight, DISPATCH_TIME_FOREVER);
   kosm_host_pipelines_save(p);
   if (p->dump)
      fclose(p->dump);
   @autoreleasepool {
      p->reporter = nil;
      p->dump_dir = nil;
      p->device = nil;
      p->compiler = nil;
      p->archiver = nil;
      p->serializer = nil;
      p->archives = nil;
      p->own = nil;
      p->options = nil;
      p->url = nil;
      p->queue = nil;
      p->urgent = nil;
      p->slots = nil;
      p->save_queue = nil;
      p->inflight = nil;
      p->libraries = nil;
   }
   free(p);
}
