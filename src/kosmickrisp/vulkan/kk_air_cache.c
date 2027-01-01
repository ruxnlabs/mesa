/* SPDX-License-Identifier: MIT */

/* A linked shader owns a Metal pipeline. Only the library of one function
 * can be shared across links, after varying, mesh and poly lowering. */
#include "kk_air.h"
#include "kk_cmd_buffer.h"
#include "kk_shader_stats.h"
#include "kosmickrisp/compiler/nir_to_msl.h"
#include "nir_serialize.h"
#include "nir_to_air.h"
#include "util/blob.h"
#include "util/disk_cache.h"
#include "util/hash_table.h"
#include "util/list.h"
#include "util/mesa-blake3.h"
#include "util/u_math.h"

#include "c11/threads.h"

struct kk_air_key {
   blake3_hash hash;
};
DERIVE_HASH_TABLE(kk_air_key)

struct kk_air_entry {
   struct kk_air_key key;
   struct list_head link;
   cnd_t ready;
   unsigned users;
   bool building;
   size_t size;
   void *library;
};

struct kk_air_cache {
   struct disk_cache *disk;
   mtx_t lock;
   struct hash_table entries;
   struct list_head idle;
   size_t bytes, max_bytes;
};

struct kk_air_cache *
kk_air_cache_create(struct disk_cache *disk, size_t max_bytes)
{
   struct kk_air_cache *cache = calloc(1, sizeof(*cache));
   if (!cache || mtx_init(&cache->lock, mtx_plain) != thrd_success) {
      free(cache);
      return NULL;
   }
   cache->disk = disk;
   cache->max_bytes = max_bytes;
   kk_air_key_table_init(&cache->entries, NULL);
   list_inithead(&cache->idle);
   return cache;
}

static void
free_entry(struct kk_air_entry *entry)
{
   assert(!entry->users);
   cnd_destroy(&entry->ready);
   free(entry->library);
   free(entry);
}

void
kk_air_cache_destroy(struct kk_air_cache *cache)
{
   if (!cache)
      return;
   hash_table_foreach(&cache->entries, h)
      free_entry(h->data);
   _mesa_hash_table_fini(&cache->entries, NULL);
   mtx_destroy(&cache->lock);
   free(cache);
}

static bool
make_key(nir_shader *nir, const struct air_options *options, struct kk_air_key *key)
{
   /* nir_serialize omits compiler options. Only accept the driver's fixed
    * options, including copies in other translation units. The disk cache
    * already keys on the build and physical device. */
   if (!nir->options || memcmp(nir->options, &kk_nir_options, sizeof(kk_nir_options)))
      return false;

   struct blob blob;
   blob_init(&blob);
   /* Keep variable names and locations, shader_info, constants and XFB. */
   nir_serialize(&blob, nir, false);
   if (blob.out_of_memory) {
      blob_finish(&blob);
      return false;
   }

   /* Every variable option set below, without pointer values or padding. */
   const uint32_t fields[] = {
      options->max_mesh_workgroups, options->ray_query,
      options->atomic64_locks_offset, options->query_sbt_offset,
      kk_air_constants_as_array(), nir->global_mem_size,
   };
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, "kk-air-v1", sizeof("kk-air-v1"));
   _mesa_blake3_update(&ctx, options->function, strlen(options->function) + 1);
   _mesa_blake3_update(&ctx, fields, sizeof(fields));
   _mesa_blake3_update(&ctx, blob.data, blob.size);
   _mesa_blake3_final(&ctx, key->hash);
   blob_finish(&blob);
   return true;
}

/* Reserve the key before looking on disk. A waiter pins the entry before
 * sleeping, so even a library larger than the budget reaches every waiter. */
static struct kk_air_entry *
acquire(struct kk_air_cache *cache, const struct kk_air_key *key, bool *build)
{
   mtx_lock(&cache->lock);
   struct hash_entry *h = _mesa_hash_table_search(&cache->entries, key);
   struct kk_air_entry *entry;
   if (h) {
      entry = h->data;
      if (entry->users == 0) {
         list_del(&entry->link);
         cache->bytes -= entry->size;
      }
      entry->users++;
      if (unlikely(kk_shader_stats_enabled) && entry->building)
         p_atomic_inc(&kk_stats.waits);
      while (entry->building)
         cnd_wait(&entry->ready, &cache->lock);
      *build = false;
   } else {
      entry = calloc(1, sizeof(*entry));
      if (entry && cnd_init(&entry->ready) != thrd_success) {
         free(entry);
         entry = NULL;
      }
      if (entry) {
         entry->key = *key;
         if (_mesa_hash_table_insert(&cache->entries, &entry->key, entry)) {
            entry->users = 1;
            entry->building = true;
         } else {
            free_entry(entry);
            entry = NULL;
         }
      }
      *build = true;
   }
   mtx_unlock(&cache->lock);
   return entry;
}

static void
release(struct kk_air_cache *cache, struct kk_air_entry *entry)
{
   mtx_lock(&cache->lock);
   entry->users--;
   if (entry->users == 0) {
      if (!entry->library) {
         /* A failed compile left the table when it failed. */
         free_entry(entry);
      } else {
         list_addtail(&entry->link, &cache->idle);
         cache->bytes += entry->size;
         while (!list_is_empty(&cache->idle) &&
                (cache->bytes > cache->max_bytes ||
                 _mesa_hash_table_num_entries(&cache->entries) > 4096)) {
            struct kk_air_entry *old =
               list_first_entry(&cache->idle, struct kk_air_entry, link);
            list_del(&old->link);
            cache->bytes -= old->size;
            _mesa_hash_table_remove_key(&cache->entries, &old->key);
            free_entry(old);
         }
      }
   }
   mtx_unlock(&cache->lock);
}

/* Mesa checks the stored blob. Also check the length in the MTLB header
 * before passing it on to the bridge. */
static bool
valid_library(const uint8_t *library, size_t size)
{
   if (size < 88 || size > UINT32_MAX || memcmp(library, "MTLB", 4))
      return false;
   uint64_t length;
   memcpy(&length, library + 16, sizeof(length));
   return util_le64_to_cpu(length) == size;
}

static enum kk_air_result
build_entry(struct disk_cache *disk, struct kk_air_entry *entry,
            nir_shader *nir, const struct air_options *options)
{
   cache_key key;
   if (disk) {
      uint64_t start = kk_shader_time();
      disk_cache_compute_key(disk, &entry->key, sizeof(entry->key), key);
      void *library = disk_cache_get(disk, key, &entry->size);
      kk_shader_elapsed(&kk_stats.disk_get_ns, start);
      if (library && valid_library(library, entry->size)) {
         entry->library = library;
         return KK_AIR_DISK_HIT;
      }
      free(library);
   }

   entry->library = kk_air_build_library(nir, options, &entry->size);
   if (!entry->library)
      return KK_AIR_FAILED;
   if (disk) {
      uint64_t start = kk_shader_time();
      /* A file that is there is never written again, so one that could not be
       * read has to go first, or it would miss for ever. */
      disk_cache_remove(disk, key);
      disk_cache_put(disk, key, entry->library, entry->size, NULL);
      kk_shader_elapsed(&kk_stats.disk_put_ns, start);
   }
   return KK_AIR_COMPILED;
}

enum kk_air_result
kk_compile_air(struct kk_air_cache *cache, nir_shader *nir,
               struct msl_compile_data *data, uint32_t max_mesh_workgroups,
               bool ray_query)
{
   struct air_timings timings = {0};
   const struct air_options options = {
      .function = "main_entrypoint",
      .timings = unlikely(kk_shader_stats_enabled) ? &timings : NULL,
      .max_mesh_workgroups = max_mesh_workgroups,
      .ray_query = ray_query,
      .atomic64_locks_offset = kk_air_atomic64_lock_bytes()
         ? offsetof(struct kk_root_descriptor_table, atomic_locks) : 0,
#ifdef KK_QUERY_SBT_OFFSET
      .query_sbt_offset = KK_QUERY_SBT_OFFSET,
#endif
   };
   struct kk_air_key key;
   struct kk_air_entry local = {0}, *entry = NULL;
   bool build = true;
   uint64_t start = kk_shader_time();
   bool keyed = cache && make_key(nir, &options, &key);
   kk_shader_elapsed(&kk_stats.key_ns, start);
   if (keyed) {
      start = kk_shader_time();
      entry = acquire(cache, &key, &build);
      kk_shader_elapsed(&kk_stats.lookup_ns, start);
   }
   if (!entry)
      entry = &local;

   enum kk_air_result result;
   if (build) {
      result = build_entry(entry == &local ? NULL : cache->disk, entry, nir, &options);
      if (entry != &local) {
         mtx_lock(&cache->lock);
         entry->building = false;
         /* Those who wait share the failure, but the next caller tries again
          * and does not find it here for as long as one of them is left. */
         if (!entry->library)
            _mesa_hash_table_remove_key(&cache->entries, &entry->key);
         cnd_broadcast(&entry->ready);
         mtx_unlock(&cache->lock);
      }
   } else {
      result = entry->library ? KK_AIR_MEMORY_HIT : KK_AIR_FAILED;
   }

   /* kk_shader moves and frees each stage independently. The entry point
    * is fixed and 'later' is a property of the pipeline requesting it. */
   if (entry->library) {
      char *code = ralloc_memdup(NULL, entry->library, entry->size);
      char *name = ralloc_strdup(NULL, options.function);
      if (!code || !name) {
         ralloc_free(code);
         ralloc_free(name);
         result = KK_AIR_FAILED;
      } else {
         data->code = code;
         data->code_size = entry->size;
         data->entrypoint_name = name;
      }
   }
   if (entry == &local)
      free(local.library);
   else
      release(cache, entry);
   if (unlikely(kk_shader_stats_enabled)) {
      bool fragment = nir->info.stage == MESA_SHADER_FRAGMENT;
      switch (result) {
      case KK_AIR_FAILED:
         p_atomic_inc(&kk_stats.failed);
         break;
      case KK_AIR_COMPILED:
         p_atomic_inc(&kk_stats.compiled);
         if (fragment)
            p_atomic_inc(&kk_stats.fs_compiled);
         p_atomic_add(&kk_stats.optimize_ns, timings.optimize_ns);
         p_atomic_add(&kk_stats.write_ns, timings.write_ns);
         break;
      case KK_AIR_MEMORY_HIT:
         p_atomic_inc(&kk_stats.memory_hits);
         if (fragment)
            p_atomic_inc(&kk_stats.fs_memory_hits);
         break;
      case KK_AIR_DISK_HIT:
         p_atomic_inc(&kk_stats.disk_hits);
         if (fragment)
            p_atomic_inc(&kk_stats.fs_disk_hits);
         break;
      }
   }
   return result;
}
