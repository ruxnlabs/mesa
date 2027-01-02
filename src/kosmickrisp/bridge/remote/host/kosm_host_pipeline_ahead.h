/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * An encode thread learns which pipeline a draw needs when it gets to that draw, and
 * waits for one at a time. The pipelines of a program's first picture stand in the queue
 * behind everything asked for before, also by programs that have ended: Steam's replay of
 * recorded shaders left 2,000 to 9,000 builds there. Each was then started only by the draw
 * that needed it: Counter-Strike 2 waited 230 times in a row, 26 ms in the median, and its
 * first picture stood for 10 s and more (M6).
 *
 * So whoever waits also starts the next builds of the same program, in the order they
 * were asked for and at user-initiated like the one waited for: as many as Metal's
 * compiler works on at once. Large kernels are left out: they have places of
 * their own (kosm_host_pipeline_raise.h). Included by kosm_host_pipeline.m.
 */

static struct open_builds *
open_builds(struct kosm_host_pipelines *p, uint64_t program)
{
   return &p->open[(program ^ program >> 32) % KOSM_OPEN_LISTS];
}

/* pl has no start yet: one who waits for another of its program may start it. */
static void
open_add(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl)
{
   if (!pl->program || pl->large_bytes)
      return;
   os_unfair_lock_lock(&p->open_lock);
   /* a shared pipeline (render_slot) can have been started by another waiter already */
   if (!atomic_load(&pl->started)) {
      TAILQ_INSERT_TAIL(open_builds(p, pl->program), pl, open_link);
      pl->open = true;
   }
   os_unfair_lock_unlock(&p->open_lock);
}

/* True for the one caller who is to start pl. It is off the list then. */
static bool
take_start(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl)
{
   int no = 0;
   if (!atomic_compare_exchange_strong(&pl->started, &no, 1))
      return false;
   os_unfair_lock_lock(&p->open_lock);
   if (pl->open)
      TAILQ_REMOVE(open_builds(p, pl->program), pl, open_link);
   pl->open = false;
   os_unfair_lock_unlock(&p->open_lock);
   return true;
}

/* A program begins to wait for `waited`: fills the places for what it needs next. Once for
 * each wait and not again while it lasts: Metal takes what is newer and more urgent first, so
 * a steady stream could hold up an older build that the one waited for needs a shader of. */
static void
start_ahead(struct kosm_host_pipelines *p, struct kosm_host_pipeline *waited)
{
   if (!waited->program)
      return;
   struct open_builds *list = open_builds(p, waited->program);
   for (;;) {
      struct kosm_host_pipeline *pl = NULL;
      os_unfair_lock_lock(&p->open_lock);
      if (p->ahead_in < p->ahead_most) {
         TAILQ_FOREACH (pl, list, open_link) {
            int no = 0;
            /* who loses against another start leaves it on the list to that one */
            if (pl->program == waited->program && atomic_compare_exchange_strong(&pl->started, &no, 1))
               break;
         }
      }
      if (pl) {
         TAILQ_REMOVE(list, pl, open_link);
         pl->open = false;
         pl->ahead = true;
         p->ahead_in++;
      }
      os_unfair_lock_unlock(&p->open_lock);
      if (!pl)
         return;
      atomic_fetch_add(&p->st.ahead, 1);
      dispatch_async(p->urgent, pl->start);
   }
}

/* The build of pl has ended: its place is free. */
static void
ahead_ended(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl)
{
   if (!pl->ahead)
      return;
   os_unfair_lock_lock(&p->open_lock);
   p->ahead_in--;
   os_unfair_lock_unlock(&p->open_lock);
}
