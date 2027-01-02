/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 */
#pragma once

/* Included by kosm_host_decode.c. One worker per opted-in host takes the
 * page mapping and no-copy buffer creation off the ring thread. Nothing on
 * the worker publishes a pointer, answers the guest or edits residency.
 * Keep small maps and every SURFACE on the ring thread. */
#define KH_MAP_MIN (8u << 20)
#define KH_MAP_QUEUE_MAX 64u

struct kh_mapper {
   pthread_t thread;
   pthread_mutex_t lock;
   pthread_cond_t cond;
   struct kh_map_job *head, *tail;
   uint32_t waiting;
   uint64_t completed, bytes; /* worker only, read at shutdown after join */
   bool stop;
};

static void *
mapper_main(void *arg)
{
   struct kosm_host *h = arg;
   struct kh_mapper *m = h->mapper;
   pthread_setname_np("kosm-map");
   kh_apply_thread_qos(h, "kosm-map", kh_bg_qos(NULL), NULL);
   for (;;) {
      pthread_mutex_lock(&m->lock);
      while (!m->head && !m->stop)
         pthread_cond_wait(&m->cond, &m->lock);
      struct kh_map_job *j = m->head;
      if (!j) {
         pthread_mutex_unlock(&m->lock);
         return NULL;
      }
      m->head = j->queued;
      if (!m->head)
         m->tail = NULL;
      m->waiting--;
      pthread_mutex_unlock(&m->lock);

      if (atomic_load(&h->stop) || atomic_load(&j->ctx->refused)) {
         j->status = KOSM_ERR_REGION;
      } else {
         void *pool = kh_x_pool_push();
         j->status = region_map(j->ctx, &j->rn, j->region);
         kh_x_pool_drain(&pool);
         if (j->status == KOSM_ERR_NONE) {
            m->completed++;
            m->bytes += j->rn.size;
         }
      }
      /* Last access to the job and context. A detached context can be
       * destroyed by the closer as soon as its last job is done. */
      atomic_store_explicit(&j->done, true, memory_order_release);
      kosm_host_kick(h);
   }
}

void
kh_mapper_start(struct kosm_host *h)
{
   const char *opt = getenv("GUESTHOUSE_KOSM_MAP_ASYNC");
   if (opt && strcmp(opt, "0") == 0)
      return;
   /* The dump needs a PAGES table before the corresponding kernel record.
    * With no kick pipe a sleeping ring could miss completion for 50 ms. */
   if (kh_dump_on() || h->kick_pipe[1] < 0)
      return;
   struct kh_mapper *m = calloc(1, sizeof(*m));
   if (!m || pthread_mutex_init(&m->lock, NULL))
      goto fail;
   if (!pthread_cond_init(&m->cond, NULL)) {
      h->mapper = m;
      pthread_attr_t attr;
      pthread_attr_init(&attr);
      const char *qname = NULL;
      const qos_class_t qos = kh_bg_qos(&qname);
      if (qos != QOS_CLASS_UNSPECIFIED)
         pthread_attr_set_qos_class_np(&attr, qos, 0);
      int rc = pthread_create(&m->thread, &attr, mapper_main, h);
      pthread_attr_destroy(&attr);
      if (!rc) {
         kh_log(h, KOSM_HOST_LOG_INFO,
                "mapping regions of %u MiB or more asynchronously (qos=%s)",
                KH_MAP_MIN >> 20, qname);
         return;
      }
      h->mapper = NULL;
      pthread_cond_destroy(&m->cond);
   }
   pthread_mutex_destroy(&m->lock);
fail:
   free(m);
   kh_log(h, KOSM_HOST_LOG_WARN, "no mapper thread, mapping regions inline");
}

/* No more producers. Finish the current job and mark the rest done before
 * the closer and the remaining contexts lose their mappings. */
void
kh_mapper_stop(struct kosm_host *h)
{
   struct kh_mapper *m = h->mapper;
   if (!m)
      return;
   pthread_mutex_lock(&m->lock);
   m->stop = true;
   pthread_cond_signal(&m->cond);
   pthread_mutex_unlock(&m->lock);
   pthread_join(m->thread, NULL);
   kh_log(h, KOSM_HOST_LOG_INFO, "mapped %llu regions asynchronously (%llu bytes)",
          (unsigned long long)m->completed, (unsigned long long)m->bytes);
   pthread_cond_destroy(&m->cond);
   pthread_mutex_destroy(&m->lock);
   free(m);
   h->mapper = NULL;
}

/* Ring thread. Only the newest generation can still own the slot. */
static struct kh_map_job *
map_find(struct kh_ctx *c, uint32_t id)
{
   struct kh_map_job *last = NULL;
   for (struct kh_map_job *j = c->maps; j; j = j->next)
      if (j->rn.region == id)
         last = j;
   return last;
}

/* Fall back to the synchronous path on allocation failure or a full FIFO. */
static bool
map_queue(struct kh_ctx *c, const struct kosm_k_region_new *rn, struct kh_region *r)
{
   struct kh_mapper *m = c->host->mapper;
   struct kh_map_job *j = calloc(1, sizeof(*j));
   if (!j)
      return false;
   j->ctx = c;
   j->rn = *rn;
   j->region = r;
   atomic_init(&j->done, false);

   pthread_mutex_lock(&m->lock);
   if (m->waiting >= KH_MAP_QUEUE_MAX) {
      pthread_mutex_unlock(&m->lock);
      free(j);
      return false;
   }
   if (m->tail)
      m->tail->queued = j;
   else
      m->head = j;
   m->tail = j;
   m->waiting++;
   pthread_cond_signal(&m->cond);
   pthread_mutex_unlock(&m->lock);

   if (c->maps_tail)
      c->maps_tail->next = j;
   else
      c->maps = j;
   c->maps_tail = j;
   return true;
}

/* Ring thread, or the closer after detach and the last job's completion.
 * A free received during a map leaves its region private. Discard its
 * buffer before kh_reap can acknowledge that free or a later one. */
bool
kh_maps_finish(struct kh_ctx *c, bool publish)
{
   bool work = false;
   bool unblocked_free = false;
   while (c->maps && atomic_load_explicit(&c->maps->done, memory_order_acquire)) {
      struct kh_map_job *j = c->maps;
      struct kh_region *r = j->region;
      const uint32_t status = j->free_seq ? KOSM_ERR_REGION : j->status;
      const uint64_t gpu = status == KOSM_ERR_NONE ? r->gpu : 0;
      if (publish && status == KOSM_ERR_NONE)
         region_publish(c, r);
      else
         region_discard(c, r);
      if (publish && !j->superseded)
         region_answer(c, &j->rn, gpu, status);
      if (j->free_seq)
         unblocked_free = true;
      /* A dump replay may write the region as soon as the list empties. */
      if (!j->next)
         c->maps_tail = NULL;
      atomic_store_explicit(&c->maps, j->next, memory_order_release);
      free(j);
      work = true;
   }
   if (publish && unblocked_free)
      atomic_fetch_add_explicit(&c->reap_seq, 1, memory_order_release);
   return work;
}
