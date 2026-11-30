/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Stacks on demand: where every thread of the process is, asked from
 * outside, with no debugger. A program under an emulator has none that sees
 * through it, and the kernel says of a sleeping thread only "futex".
 *
 * The process's first scope file NAME (pvg_scope.h) starts a thread of the
 * library's own, which sleeps until a file NAME.stacks.ask appears beside
 * it. It then sends one signal to each other thread in turn. The handler
 * runs as the program's own code, with the program's registers (under FEX
 * the x86 ones): it says them and stands, the asking thread copies the
 * stack's top from the process's memory, and lets it go on. From the copy
 * come the frames: the chain of frame pointers where there is one, and
 * every word that points behind a call instruction of a mapped file, since
 * a game's code keeps no frame pointer. Each is said as MODULE+0xOFFSET, and
 * by the nearest name the loader knows. With each thread goes what the
 * kernel says it is in (/proc/self/task/TID/syscall) and the words at a
 * futex's address, so that a thread which waits for a mutex names the thread
 * that holds it. All of it goes to NAME.stacks, and the ask is removed. tools/pvg-scope/scope stacks asks and reads, and
 * names our own functions from the library's debug information.
 *
 * What the look costs a thread: a signal, some milliseconds in the handler.
 * A wait in a futex goes on (SA_RESTART); a poll, a sleep or a wait with a
 * time limit returns EINTR as for any signal. A thread that keeps the signal
 * blocked is said as such, with its name.
 *
 * KK_PVG_STACKS=0: no thread and no handler. KK_PVG_STACKS=N: signal N
 * instead of the first of SIGRTMIN+13, +14, +15 the program has no handler
 * for. The handler is looked at again before each ask: when the program has
 * put its own there, no signal is sent.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "pvg_private.h"

#include "util/detect_arch.h"

#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/inotify.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

/* How much of a stack's top is read, and how many frames of it are said. */
#define STACK_BYTES (128u * 1024u)
#define FRAMES_MOST 96u
#define NAMES_MOST  2048u

enum {
   LOOK_NONE,
   LOOK_ASKED,  /* the signal is sent */
   LOOK_STANDS, /* the handler has said the registers and waits */
   LOOK_GO,     /* the stack is copied */
   LOOK_LEFT,   /* the handler returns */
};

static struct {
   int sig;
   char ask[160], out[160], tmp[160], folder[64];
   uint32_t tid;   /* the thread asked */
   uint32_t state; /* LOOK_* */
   uint64_t pc, sp, fp, lr;
   int mem; /* /proc/self/mem, where process_vm_readv is not to be had */
} stacks;

static void
sleep_ms(unsigned ms)
{
   struct timespec t = {.tv_sec = ms / 1000, .tv_nsec = (ms % 1000) * 1000000l};
   nanosleep(&t, NULL);
}

/* Nothing here but system calls and atomics: it runs wherever the thread
 * was. */
static void
stacks_handler(int sig, siginfo_t *info, void *context)
{
   int saved = errno;
   if ((uint32_t)syscall(SYS_gettid) != p_atomic_read(&stacks.tid) ||
       p_atomic_read(&stacks.state) != LOOK_ASKED) {
      /* A signal of an ask given up, which came when the thread let it. */
      errno = saved;
      return;
   }
   ucontext_t *uc = context;
#if DETECT_ARCH_X86_64
   stacks.pc = uc->uc_mcontext.gregs[REG_RIP];
   stacks.sp = uc->uc_mcontext.gregs[REG_RSP];
   stacks.fp = uc->uc_mcontext.gregs[REG_RBP];
   stacks.lr = 0;
#elif DETECT_ARCH_AARCH64
   stacks.pc = uc->uc_mcontext.pc;
   stacks.sp = uc->uc_mcontext.sp;
   stacks.fp = uc->uc_mcontext.regs[29];
   stacks.lr = uc->uc_mcontext.regs[30];
#else
   (void)uc;
   stacks.pc = stacks.sp = stacks.fp = stacks.lr = 0;
#endif
   if (p_atomic_cmpxchg(&stacks.state, LOOK_ASKED, LOOK_STANDS) == LOOK_ASKED) {
      /* Two seconds at most, should the asking thread be gone. */
      for (unsigned i = 0;
           i < 2000 && p_atomic_read(&stacks.state) == LOOK_STANDS; i++)
         sleep_ms(1);
      p_atomic_set(&stacks.state, LOOK_LEFT);
   }
   errno = saved;
}

/* Memory of the process's own, by a call that answers with an error where
 * a read would fault. Returns the bytes read from `address` on. */
static size_t
read_memory(uint64_t address, void *to, size_t bytes)
{
   static int vm_ok = 1;
   if (vm_ok) {
      struct iovec local = {.iov_base = to, .iov_len = bytes};
      struct iovec remote = {.iov_base = (void *)(uintptr_t)address,
                             .iov_len = bytes};
      ssize_t n = syscall(SYS_process_vm_readv, getpid(), &local, 1ul, &remote,
                          1ul, 0ul);
      if (n >= 0)
         return n;
      if (errno != ENOSYS && errno != EPERM)
         return 0;
      vm_ok = 0;
      stacks.mem = open("/proc/self/mem", O_RDONLY | O_CLOEXEC);
   }
   if (stacks.mem < 0)
      return 0;
   ssize_t n = pread(stacks.mem, to, bytes, address);
   return n > 0 ? n : 0;
}

struct map {
   uint64_t start, end, offset;
   bool x, w, file, used;
   int8_t code; /* -1 not asked yet */
   char path[192];
};

static struct map *maps;
static unsigned map_count;

static void
read_maps(void)
{
   free(maps);
   maps = NULL;
   map_count = 0;
   unsigned room = 0;
   FILE *f = fopen("/proc/self/maps", "r");
   if (f == NULL)
      return;
   char line[512];
   while (fgets(line, sizeof(line), f)) {
      unsigned long long start, end, offset;
      char perms[8];
      int at = 0;
      if (sscanf(line, "%llx-%llx %7s %llx %*s %*s %n", &start, &end, perms,
                 &offset, &at) < 4)
         continue;
      if (map_count == room) {
         room = room ? 2 * room : 1024;
         struct map *more = realloc(maps, room * sizeof(*maps));
         if (more == NULL)
            break;
         maps = more;
      }
      struct map *m = &maps[map_count++];
      memset(m, 0, sizeof(*m));
      m->start = start;
      m->end = end;
      m->offset = offset;
      m->x = perms[2] == 'x';
      m->w = perms[1] == 'w';
      m->code = -1;
      size_t n = at ? strlen(line + at) : 0;
      if (n && line[at + n - 1] == '\n')
         n--;
      if (n >= sizeof(m->path))
         n = sizeof(m->path) - 1;
      memcpy(m->path, line + at, n);
      m->file = m->path[0] == '/' && strncmp(m->path, "/dev/", 5) != 0 &&
                strncmp(m->path, "/memfd:", 7) != 0 &&
                strncmp(m->path, "/SYSV", 5) != 0;
   }
   fclose(f);
}

static struct map *
find_map(uint64_t address)
{
   unsigned low = 0, high = map_count;
   while (low < high) {
      unsigned mid = (low + high) / 2;
      if (address < maps[mid].start)
         high = mid;
      else if (address >= maps[mid].end)
         low = mid + 1;
      else
         return &maps[mid];
   }
   return NULL;
}

/* The mappings of one file lie one after the other. */
static struct map *
first_of_file(struct map *m)
{
   while (m > maps && m[-1].file && strcmp(m[-1].path, m->path) == 0)
      m--;
   return m;
}

/* Whether a mapping holds code a thread can be in: one that may be executed,
 * or, of a file none of whose mappings says so (an emulator runs it and
 * maps it as data), any that is not written. */
static bool
is_code(struct map *m)
{
   if (m->code >= 0)
      return m->code;
   bool code = m->x;
   if (!code && m->file && !m->w) {
      code = true;
      struct map *o = first_of_file(m);
      for (; o < maps + map_count && o->file && strcmp(o->path, m->path) == 0;
           o++) {
         if (o->x)
            code = false;
      }
   }
   m->code = code;
   return code;
}

/* Whether the instruction before `address` is a call: what a return address
 * on a stack has before it, and a word that only looks like an address into
 * code seldom has. */
static bool
after_call(uint64_t address)
{
   uint8_t b[8];
   if (read_memory(address - 8, b, 8) != 8)
      return false;
#if DETECT_ARCH_X86_64
#define MOD(m)  ((m) >> 6)
#define REG(m)  (((m) >> 3) & 7)
#define RM(m)   ((m) & 7)
   if (b[3] == 0xe8) /* call rel32 */
      return true;
   if (b[6] == 0xff && REG(b[7]) == 2 &&
       (MOD(b[7]) == 3 || (MOD(b[7]) == 0 && RM(b[7]) != 4 && RM(b[7]) != 5)))
      return true; /* call reg, call [reg] */
   if (b[5] == 0xff && REG(b[6]) == 2 &&
       ((MOD(b[6]) == 1 && RM(b[6]) != 4) || (MOD(b[6]) == 0 && RM(b[6]) == 4)))
      return true; /* call [reg+disp8], call [base+index] */
   if (b[4] == 0xff && REG(b[5]) == 2 && MOD(b[5]) == 1 && RM(b[5]) == 4)
      return true; /* call [base+index+disp8] */
   if (b[2] == 0xff && REG(b[3]) == 2 &&
       ((MOD(b[3]) == 2 && RM(b[3]) != 4) || (MOD(b[3]) == 0 && RM(b[3]) == 5)))
      return true; /* call [reg+disp32], call [rip+disp32] */
   if (b[1] == 0xff && REG(b[2]) == 2 && MOD(b[2]) == 2 && RM(b[2]) == 4)
      return true; /* call [base+index+disp32] */
   return false;
#undef MOD
#undef REG
#undef RM
#elif DETECT_ARCH_AARCH64
   uint32_t insn;
   memcpy(&insn, b + 4, 4);
   return (insn & 0xfc000000u) == 0x94000000u || /* bl */
          (insn & 0xfffffc1fu) == 0xd63f0000u || /* blr */
          (insn & 0xfefff800u) == 0xd63f0800u;   /* blraa and its kin */
#else
   return true;
#endif
}

static uint64_t names[NAMES_MOST];
static unsigned name_count;

/* One frame's line: how it was found, the address, the module and the
 * offset in it, and where on the stack the word lay. */
static void
say_frame(FILE *out, const char *how, uint64_t address, struct map *m,
          int64_t at)
{
   if (m) {
      struct map *first = m->file ? first_of_file(m) : m;
      const char *base = strrchr(m->path, '/');
      m->used = first->used = true;
      fprintf(out, " %s 0x%llx %s+0x%llx", how, (unsigned long long)address,
              m->path[0] ? (base && m->file ? base + 1 : m->path) : "anon",
              (unsigned long long)(address - (first->start - first->offset)));
   } else {
      fprintf(out, " %s 0x%llx -", how, (unsigned long long)address);
   }
   if (at >= 0)
      fprintf(out, " sp+0x%llx", (unsigned long long)at);
   fputc('\n', out);
   if (m && name_count < NAMES_MOST)
      names[name_count++] = address;
}

static void
say_thread(FILE *out, uint32_t tid, const char *name, uint64_t *stack)
{
   uint64_t pc = stacks.pc, sp = stacks.sp, fp = stacks.fp, lr = stacks.lr;
   size_t bytes = 0;
   /* A page at a time from the second on: the stack may end anywhere. */
   while (bytes < STACK_BYTES) {
      size_t want = MIN2(STACK_BYTES - bytes, 4096 - ((sp + bytes) & 4095));
      size_t got = read_memory(sp + bytes, (uint8_t *)stack + bytes, want);
      bytes += got;
      if (got < want)
         break;
   }
   /* The thread goes on from here; the rest is the copy's. */
   p_atomic_set(&stacks.state, LOOK_GO);
   for (unsigned i = 0;
        i < 3000 && p_atomic_read(&stacks.state) != LOOK_LEFT; i++)
      sleep_ms(1);

   size_t words = bytes / 8;
   fprintf(out,
           "thread %u %s: pc 0x%llx sp 0x%llx fp 0x%llx, %zu bytes of stack\n",
           tid, name, (unsigned long long)pc, (unsigned long long)sp,
           (unsigned long long)fp, bytes);
   say_frame(out, "pc", pc, find_map(pc), -1);
   if (lr && find_map(lr) && is_code(find_map(lr)))
      say_frame(out, "lr", lr, find_map(lr), -1);

   /* The chain of frame pointers, as far as it stays in the copy and goes
    * up: where its return addresses lie. */
   uint64_t chain[64];
   unsigned chain_count = 0;
   for (uint64_t f = fp; chain_count < ARRAY_SIZE(chain);) {
      if (f < sp || (f & 7) || f + 16 > sp + bytes)
         break;
      uint64_t next = stack[(f - sp) / 8], ret = stack[(f - sp) / 8 + 1];
      struct map *m = find_map(ret);
      if (m == NULL || !is_code(m))
         break;
      chain[chain_count++] = (f - sp) / 8 + 1;
      if (next <= f)
         break;
      f = next;
   }

   unsigned said = 0, c = 0;
   for (size_t i = 0; i < words && said < FRAMES_MOST; i++) {
      bool chained = c < chain_count && chain[c] == i;
      if (chained)
         c++;
      uint64_t word = stack[i];
      if (word < 4096)
         continue;
      struct map *m = find_map(word);
      if (m == NULL || !is_code(m))
         continue;
      if (!chained && !after_call(word))
         continue;
      /* "fp": the frame pointers lead here. "ra": a word behind a call. */
      say_frame(out, chained ? "fp" : "ra", word, m, i * 8);
      said++;
   }
   fflush(out);
}

static void
thread_text(uint32_t tid, const char *what, char *text, size_t size)
{
   char path[64];
   snprintf(path, sizeof(path), "/proc/self/task/%u/%s", tid, what);
   text[0] = 0;
   int fd = open(path, O_RDONLY | O_CLOEXEC);
   if (fd < 0)
      return;
   ssize_t n = read(fd, text, size - 1);
   close(fd);
   text[n > 0 ? n : 0] = 0;
}

static void
answer(void)
{
   FILE *out = fopen(stacks.tmp, "w");
   if (out == NULL)
      return;
   struct timespec now;
   clock_gettime(CLOCK_REALTIME, &now);
#if DETECT_ARCH_X86_64
   const char *arch = "x86_64";
#elif DETECT_ARCH_AARCH64
   const char *arch = "aarch64";
#else
   const char *arch = "other";
#endif
   fprintf(out, "kk-pvg-stacks 1\npid %u\narch %s\nsignal %d\ntime %llu\n",
           (unsigned)getpid(), arch, stacks.sig,
           (unsigned long long)now.tv_sec * 1000000000ull + now.tv_nsec);

   read_maps();
   name_count = 0;
   struct map *ours = find_map((uintptr_t)answer);
   if (ours) {
      const char *base = strrchr(ours->path, '/');
      fprintf(out, "ours %s\n", base ? base + 1 : ours->path);
   }

   /* The program may have put a handler of its own there since. */
   struct sigaction now_set;
   bool handler_ours = sigaction(stacks.sig, NULL, &now_set) == 0 &&
                       (now_set.sa_flags & SA_SIGINFO) &&
                       now_set.sa_sigaction == stacks_handler;
   if (!handler_ours)
      fprintf(out, "note the handler of signal %d is no longer the "
                   "library's: no thread was asked\n", stacks.sig);

   uint64_t *stack = malloc(STACK_BYTES);
   uint32_t self = syscall(SYS_gettid);
   DIR *dir = opendir("/proc/self/task");
   struct dirent *entry;
   while (dir && stack && (entry = readdir(dir)) != NULL) {
      uint32_t tid = strtoul(entry->d_name, NULL, 10);
      if (tid == 0 || tid == self)
         continue;
      char name[32];
      thread_text(tid, "comm", name, sizeof(name));
      name[strcspn(name, "\n")] = 0;
      for (char *c = name; *c; c++) {
         if (*c == ' ')
            *c = '_';
      }
      if (name[0] == 0)
         strcpy(name, "?");

      /* What the kernel says the thread is in, before the signal takes it
       * out: the system call's number and arguments in the machine's own
       * numbering (under an emulator not the library's), and the words at
       * the first argument, which for a futex is what is waited on: a
       * pthread mutex has its owner's thread there. */
      char sys[256];
      thread_text(tid, "syscall", sys, sizeof(sys));
      sys[strcspn(sys, "\n")] = 0;
      unsigned long long nr = 0, arg0 = 0;
      uint32_t at[4];
      bool words = sscanf(sys, "%llu %llx", &nr, &arg0) == 2 && arg0 > 4096 &&
                   read_memory(arg0, at, sizeof(at)) == sizeof(at);

      bool stands = false;
      if (handler_ours) {
         p_atomic_set(&stacks.tid, tid);
         p_atomic_set(&stacks.state, LOOK_ASKED);
         if (syscall(SYS_tgkill, getpid(), tid, stacks.sig) == 0) {
            for (unsigned i = 0; i < 300 && !stands; i++) {
               stands = p_atomic_read(&stacks.state) == LOOK_STANDS;
               if (!stands)
                  sleep_ms(1);
            }
         }
         /* Given up, unless the handler came this moment. */
         if (!stands)
            stands = p_atomic_cmpxchg(&stacks.state, LOOK_ASKED, LOOK_NONE) !=
                     LOOK_ASKED;
      }
      if (stands) {
         say_thread(out, tid, name, stack);
      } else {
         /* What the kernel says of it: the blocked signals among it. */
         char status[2048], *blocked;
         thread_text(tid, "status", status, sizeof(status));
         blocked = strstr(status, "SigBlk:");
         if (blocked)
            blocked[strcspn(blocked, "\n")] = 0;
         fprintf(out, "thread %u %s: no answer in 300 ms (%s)\n", tid, name,
                 blocked ? blocked : "gone");
      }
      if (sys[0])
         fprintf(out, " sys %s\n", sys);
      if (words)
         fprintf(out, " words 0x%llx %08x %08x %08x %08x\n", arg0, at[0], at[1],
                 at[2], at[3]);
      p_atomic_set(&stacks.state, LOOK_NONE);
   }
   if (dir)
      closedir(dir);
   free(stack);

   /* The modules the frames lie in, with where each is mapped. */
   for (unsigned i = 0; i < map_count; i++) {
      struct map *m = &maps[i];
      if (m->used && (!m->file || first_of_file(m) == m))
         fprintf(out, "module 0x%llx %s\n",
                 (unsigned long long)(m->start - m->offset),
                 m->path[0] ? m->path : "anon");
   }
   /* Whole from here: what follows may wait for the loader's lock, which a
    * thread that hangs may hold. */
   fprintf(out, "frames-end\n");
   fflush(out);
   rename(stacks.tmp, stacks.out);

   /* The nearest name the loader knows for each address: of what a module
    * hands out, so a function it keeps to itself is said by the one before
    * it. */
   for (unsigned i = 0; i < name_count; i++) {
      Dl_info info;
      if (dladdr((void *)(uintptr_t)names[i], &info) && info.dli_sname)
         fprintf(out, "name 0x%llx %s+0x%llx\n", (unsigned long long)names[i],
                 info.dli_sname,
                 (unsigned long long)(names[i] - (uintptr_t)info.dli_saddr));
   }
   fprintf(out, "end\n");
   fclose(out);
}

static void *
stacks_thread(void *data)
{
   prctl(PR_SET_NAME, "kk-pvg-stacks");
   int notify = inotify_init1(IN_CLOEXEC);
   if (notify < 0 ||
       inotify_add_watch(notify, stacks.folder, IN_CREATE | IN_MOVED_TO) < 0) {
      if (notify >= 0)
         close(notify);
      return NULL;
   }
   for (;;) {
      /* Anything new in the folder: is it the ask? One that came before
       * the watch is seen the first time round. */
      if (access(stacks.ask, F_OK) == 0) {
         answer();
         unlink(stacks.ask);
         continue;
      }
      char events[4096];
      if (read(notify, events, sizeof(events)) < 0 && errno != EINTR)
         break;
   }
   close(notify);
   return NULL;
}

void
pvg_stacks_init(const char *scope_path)
{
   static simple_mtx_t lock = SIMPLE_MTX_INITIALIZER;
   static bool tried;
   simple_mtx_lock(&lock);
   bool first = !tried;
   tried = true;
   simple_mtx_unlock(&lock);
   if (!first)
      return;

   const char *value = getenv("KK_PVG_STACKS");
   int asked = value ? atoi(value) : -1;
   if (asked == 0)
      return;

   const char *slash = strrchr(scope_path, '/');
   if (slash == NULL || (size_t)(slash - scope_path) >= sizeof(stacks.folder) ||
       strlen(scope_path) + 16 > sizeof(stacks.ask))
      return;
   memcpy(stacks.folder, scope_path, slash - scope_path);
   snprintf(stacks.ask, sizeof(stacks.ask), "%s.stacks.ask", scope_path);
   snprintf(stacks.out, sizeof(stacks.out), "%s.stacks", scope_path);
   snprintf(stacks.tmp, sizeof(stacks.tmp), "%s.stacks.tmp", scope_path);
   stacks.mem = -1;

   /* The handler and the thread are the library's code: it stays loaded
    * from here on, whatever the loader is told. */
   Dl_info self;
   if (!dladdr((void *)(uintptr_t)pvg_stacks_init, &self) ||
       self.dli_fname == NULL || dlopen(self.dli_fname, RTLD_NOW) == NULL)
      return;

   /* A signal the program has no handler for, and does not ignore. */
   int first_sig = asked > 0 ? asked : SIGRTMIN + 13;
   int last_sig = asked > 0 ? asked : SIGRTMIN + 15;
   for (int sig = first_sig; sig <= last_sig && stacks.sig == 0; sig++) {
      struct sigaction old;
      if (sig >= SIGRTMAX || sigaction(sig, NULL, &old) != 0 ||
          (old.sa_flags & SA_SIGINFO) || old.sa_handler != SIG_DFL)
         continue;
      struct sigaction act = {.sa_sigaction = stacks_handler,
                              .sa_flags = SA_SIGINFO | SA_RESTART};
      sigemptyset(&act.sa_mask);
      if (sigaction(sig, &act, NULL) == 0)
         stacks.sig = sig;
   }
   if (stacks.sig == 0)
      return;

   /* The thread takes none of the program's signals. */
   sigset_t all, before;
   sigfillset(&all);
   pthread_sigmask(SIG_BLOCK, &all, &before);
   pthread_t thread;
   if (pthread_create(&thread, NULL, stacks_thread, NULL) == 0)
      pthread_detach(thread);
   pthread_sigmask(SIG_SETMASK, &before, NULL);
}
