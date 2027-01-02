/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Opt-in per-pipeline timing trace (GUESTHOUSE_KOSM_PIPELINE_TRACE=1): logs
 * pipeline ID, shader function/library IDs, first-build time, encode wait,
 * archive lookup/hit, and archive build time together on stderr. Zero cost
 * when unset (a single cached bool check). Included by kosm_host_pipeline.m.
 */

static char trace_lib_hash_tag;

enum {
   KOSM_TRACE_ARCH_SKIP = 0,
   KOSM_TRACE_ARCH_PENDING = 1,
   KOSM_TRACE_ARCH_DONE = 2,
};

static void
trace_start(struct kosm_host_pipelines *p)
{
   const char *e = getenv("GUESTHOUSE_KOSM_PIPELINE_TRACE");
   p->trace = e && e[0] == '1' && e[1] == '\0';
}

static void
trace_tag_library(struct kosm_host_pipelines *p, id<MTLLibrary> lib,
                  const struct kosm_create_library *rec)
{
   if (__builtin_expect(!p->trace, 1) || !lib || !rec)
      return;
   uint64_t h = ((uint64_t)rec->hash_hi << 32) | (uint64_t)rec->hash_lo;
   objc_setAssociatedObject(lib, &trace_lib_hash_tag, @(h), OBJC_ASSOCIATION_RETAIN);
}

static uint64_t
trace_fn_lib_hash(MTL4FunctionDescriptor *f)
{
   while ([f isKindOfClass:[MTL4SpecializedFunctionDescriptor class]])
      f = ((MTL4SpecializedFunctionDescriptor *)f).functionDescriptor;
   if (![f isKindOfClass:[MTL4LibraryFunctionDescriptor class]])
      return 0;
   id<MTLLibrary> lib = ((MTL4LibraryFunctionDescriptor *)f).library;
   return lib ? [objc_getAssociatedObject(lib, &trace_lib_hash_tag) unsignedLongLongValue] : 0;
}

static void
trace_init(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl,
           uint32_t guest_id, const char *kind,
           uint32_t fn0, uint32_t fn1, uint32_t fn2,
           MTL4FunctionDescriptor *f0, MTL4FunctionDescriptor *f1,
           MTL4FunctionDescriptor *f2)
{
   if (__builtin_expect(!p->trace, 1))
      return;
   pl->trace.seq = atomic_fetch_add_explicit(&p->trace_seq, 1, memory_order_relaxed) + 1;
   pl->trace.id = guest_id;
   pl->trace.kind = kind;
   pl->trace.queued_ns = now_ns();
   pl->trace.fn_id[0] = fn0;
   pl->trace.fn_id[1] = fn1;
   pl->trace.fn_id[2] = fn2;
   pl->trace.lib_hash[0] = trace_fn_lib_hash(f0);
   pl->trace.lib_hash[1] = trace_fn_lib_hash(f1);
   pl->trace.lib_hash[2] = trace_fn_lib_hash(f2);
}

static void
trace_mark_archive_queued(struct kosm_host_pipeline *pl)
{
   if (pl)
      atomic_store_explicit(&pl->trace.archive_state, KOSM_TRACE_ARCH_PENDING, memory_order_release);
}

static void
trace_record_built(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl,
                   const char *what, uint64_t took_ns)
{
   if (__builtin_expect(!p->trace, 1))
      return;
   pl->trace.kind = what;
   pl->trace.build_ns = took_ns;
}

static void
trace_log_built(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl,
                bool ok, bool arch_queued)
{
   if (__builtin_expect(!p->trace, 1))
      return;
   uint64_t queue_ns = pl->start_ns >= pl->trace.queued_ns ? pl->start_ns - pl->trace.queued_ns : 0;
   fprintf(stderr,
           "kosm: pipe seq=%llu id=%u kind=%s event=built ok=%d large=%llu "
           "queue_ms=%.2f build_ms=%.2f arch_queued=%d fns=%u,%u,%u libs=%016llx,%016llx,%016llx\n",
           (unsigned long long)pl->trace.seq, pl->trace.id, pl->trace.kind ?: "?",
           ok ? 1 : 0, (unsigned long long)pl->large_bytes,
           queue_ns / 1e6, pl->trace.build_ns / 1e6, arch_queued ? 1 : 0,
           pl->trace.fn_id[0], pl->trace.fn_id[1], pl->trace.fn_id[2],
           (unsigned long long)pl->trace.lib_hash[0],
           (unsigned long long)pl->trace.lib_hash[1],
           (unsigned long long)pl->trace.lib_hash[2]);
}

static void
trace_log_wait(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl,
               uint64_t wait_ns, bool hurried)
{
   if (__builtin_expect(!p->trace, 1))
      return;
   atomic_fetch_add_explicit(&pl->trace.wait_ns, wait_ns, memory_order_relaxed);
   atomic_fetch_add_explicit(&pl->trace.waits, 1, memory_order_relaxed);
   int astate = atomic_load_explicit(&pl->trace.archive_state, memory_order_acquire);
   const char *aname = astate == KOSM_TRACE_ARCH_DONE ? "done"
                     : astate == KOSM_TRACE_ARCH_PENDING ? "pending" : "skip";
   bool ahit = astate == KOSM_TRACE_ARCH_DONE &&
               atomic_load_explicit(&pl->trace.archive_hit, memory_order_relaxed);
   uint64_t abuild = astate == KOSM_TRACE_ARCH_DONE
                     ? atomic_load_explicit(&pl->trace.archive_build_ns, memory_order_relaxed) : 0;
   fprintf(stderr,
           "kosm: pipe seq=%llu id=%u kind=%s event=wait wait_ms=%.2f build_ms=%.2f "
           "hurried=%d arch_state=%s arch_hit=%d arch_build_ms=%.2f\n",
           (unsigned long long)pl->trace.seq, pl->trace.id, pl->trace.kind ?: "?",
           wait_ns / 1e6, pl->trace.build_ns / 1e6, hurried ? 1 : 0,
           aname, ahit ? 1 : 0, abuild / 1e6);
}

static void
trace_log_archive(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl,
                  bool hit, bool archived, uint64_t lookup_ns, uint64_t build_ns)
{
   if (!pl)
      return;
   atomic_store_explicit(&pl->trace.archive_hit, hit, memory_order_relaxed);
   atomic_store_explicit(&pl->trace.archived, archived, memory_order_relaxed);
   atomic_store_explicit(&pl->trace.archive_build_ns, build_ns, memory_order_relaxed);
   atomic_store_explicit(&pl->trace.archive_state, KOSM_TRACE_ARCH_DONE, memory_order_release);
   uint64_t wait_ns = atomic_load_explicit(&pl->trace.wait_ns, memory_order_relaxed);
   uint32_t waits = atomic_load_explicit(&pl->trace.waits, memory_order_relaxed);
   fprintf(stderr,
           "kosm: pipe seq=%llu id=%u kind=%s event=archive build_ms=%.2f wait_ms=%.2f "
           "waits=%u arch_hit=%d archived=%d arch_lookup_ms=%.2f arch_build_ms=%.2f\n",
           (unsigned long long)pl->trace.seq, pl->trace.id, pl->trace.kind ?: "?",
           pl->trace.build_ns / 1e6, wait_ns / 1e6, waits,
           hit ? 1 : 0, archived ? 1 : 0, lookup_ns / 1e6, build_ns / 1e6);
}
