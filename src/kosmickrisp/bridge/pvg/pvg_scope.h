/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * The scope: what the bridge says of itself, always, with no switch to set
 * and no program to start anew.
 *
 * Each device has a file, /dev/shm/kk-pvg-UID/PID.NAME (a process's second
 * device PID.NAME.2 and so on), which it maps and writes in place:
 * - a head: who and what build this is, and the device's limits;
 * - counters: how much of everything there is now, was at most, was ever;
 * - a count for each event's code;
 * - rings of the last events, each a record of a time, a thread, a code
 *   and five numbers;
 * - the waits: a place for each thread that is now in a wait of ours that
 *   can last, with what it waits for and since when;
 * - a dictionary: the counters' names, the events' names and formats and the
 *   waits' as text, and where the waits lie, so that a reader needs no table
 *   of its own.
 * The mapping is the file's, so what was written is still there after the
 * process aborted or was killed, with no signal handler: a flight recorder.
 * bridge/pvg/kk-pvg-scope reads it, in the guest or on a copy elsewhere.
 *
 * KK_PVG_SCOPE=0 makes no file and no ring. The counters are kept in memory
 * then, since KK_PVG_STATS says its lines from them.
 *
 * The two tables below are the origin of every name, code and format: of the
 * enums here, of the dictionary in the file, and of the code in a line of
 * the journal ("kk-pvg[E20]: ...").
 */

#ifndef PVG_SCOPE_H
#define PVG_SCOPE_H 1

#include "util/u_atomic.h"

#include <stdbool.h>
#include <stdint.h>

struct pvg_device;

/* The counters: a name, a kind, a unit and what it is.
 * - count: only grows;
 * - gauge: what there is now;
 * - most: the most a gauge, or one thing, ever was.
 * A counter's place in the file may change with the layout's version, its
 * name does not: a reader goes by the name. New ones go where they belong. */
#define PVG_COUNTERS(X)                                                        \
   X(ids, gauge, -, "object numbers in use")                                   \
   X(ids_most, most, -, "the most object numbers in use at once")              \
   X(ids_heap, gauge, -, "object numbers of heaps and slabs")                  \
   X(ids_texture, gauge, -, "object numbers of textures")                      \
   X(ids_surface_texture, gauge, -, "object numbers of surfaces' textures")    \
   X(ids_view, gauge, -, "object numbers of views of textures")                \
   X(ids_sampler, gauge, -, "object numbers of samplers")                      \
   X(ids_function, gauge, -, "object numbers of shader functions")             \
   X(ids_pipeline, gauge, -, "object numbers of pipelines")                    \
   X(ids_depth_stencil, gauge, -, "object numbers of depth and stencil states")\
   X(bo_bytes, gauge, bytes, "bytes of the buffer objects made")               \
   X(bo_bytes_most, most, bytes, "the most bytes of buffer objects at once")   \
   X(bo_refused, count, -, "buffer objects the kernel driver refused")         \
   X(command_bytes, gauge, bytes, "bytes of the buffer objects for commands")  \
   X(command_bytes_most, most, bytes, "the most such bytes at once")           \
   X(command_pool_bytes, gauge, bytes, "of them in the pool, no submit's")     \
   X(command_memory, gauge, bytes, "bytes command buffers mapped to write in") \
   X(command_memory_used, gauge, bytes, "of them written since their begin")   \
   X(command_memory_given, count, -, "calls that gave such memory back")       \
   X(heaps, gauge, -, "heaps a submit may name: slabs and heaps alone")        \
   X(heaps_most, most, -, "the most such heaps at once")                       \
   X(heaps_always, count, -, "heaps named always for an address handed out")   \
   X(textures, gauge, -, "textures a submit may name, surfaces' with them")    \
   X(textures_most, most, -, "the most such textures at once")                 \
   X(texture_bytes, gauge, bytes, "bytes of buffer objects textures lie over") \
   X(texture_bytes_most, most, bytes, "the most such bytes at once")           \
   X(texture_bytes_spared, gauge, bytes,                                       \
     "bytes textures of memory without pages would lie over")                  \
   X(texture_bytes_spared_most, most, bytes, "the most such bytes at once")    \
   X(pageless_bytes, gauge, bytes, "bytes of the memory without pages")        \
   X(pageless_bytes_most, most, bytes, "the most such bytes at once")          \
   X(zero_bytes, gauge, bytes,                                                 \
     "bytes of the buffer objects of zeroes such textures lie over")           \
   X(views_whole, gauge, -, "views with a number that are their 2D texture whole")\
   X(views_spared, gauge, -, "such views that stand by their texture's number")\
   X(views_late, count, -, "views made that take a number when first needed")  \
   X(views_late_numbered, count, -, "of them, needed and given their number")  \
   X(views_late_never, count, -, "of them, let go and never given a number")   \
   X(views_late_waiting, gauge, -, "views there are that have no number yet")  \
   X(surface_textures, gauge, -, "textures over surfaces")                     \
   X(slabs_made, count, -, "slabs made")                                       \
   X(slabs, gauge, -, "slabs there are")                                       \
   X(slabs_most, most, -, "the most slabs at once")                            \
   X(slab_bytes, gauge, bytes, "bytes the slabs hold")                         \
   X(slab_bytes_most, most, bytes, "the most bytes the slabs held")            \
   X(slab_used, gauge, bytes, "bytes of the pieces in the slabs")              \
   X(slab_used_most, most, bytes, "the most bytes of pieces in the slabs")     \
   X(slab_pieces, count, -, "heaps made as a piece of a slab")                 \
   X(heaps_large, count, -, "heaps alone for being too large for a piece")     \
   X(heaps_asked, count, -, "heaps alone for being asked for so")              \
   X(command_buffers, count, -, "command buffers committed")                   \
   X(whole, count, -, "command buffers that named all the device has")         \
   X(whole_kernel, count, -, "of them for a kernel given addresses")           \
   X(whole_stages, count, -, "of them for a geometry or tessellation stage")   \
   X(whole_predicate, count, -, "of them for conditional rendering")           \
   X(whole_update_after_bind, count, -,                                        \
     "of them for a set that may change after it is bound")                    \
   X(whole_memory, count, -, "of them for a fill of memory by address")        \
   X(whole_address, count, -, "of them for an address in no heap")             \
   X(segments_most, most, -, "the most segments one command buffer had")       \
   X(chunks_most, most, -, "the most buffer objects one command buffer had")   \
   X(segment_bytes_most, most, bytes, "the longest segment")                   \
   X(segments_cut, count, -,                                                   \
     "blit segments ended where their list would pass a submit's")             \
   X(submits, count, -, "submits made, those not sent with them")              \
   X(submit_segments, count, -, "segments handed to the kernel driver")        \
   X(submit_bytes, count, bytes, "bytes of those segments")                    \
   X(resources_most, most, -, "the most resources one submit named")           \
   X(submits_split, count, -, "times a submit was halved for its long list")   \
   X(submits_long, count, -, "submits that named more than 256 resources")     \
   X(name_bytes, count, bytes,                                                 \
     "bytes segments spent on naming what their shaders reach")                \
   X(segments_whole, count, -, "segments that named every texture")            \
   X(segments_named_by, count, -,                                              \
     "segments that left every texture's name to an earlier segment")          \
   X(segments_pieces, count, -,                                                \
     "segments that only name a piece of every texture")                       \
   X(submits_cut_pieces, count, -,                                             \
     "submits ended early so that the pieces and their segment share one")     \
   X(submits_not_sent, count, -, "submits not sent for their long list")       \
   X(submits_refused, count, -, "submits the kernel driver refused")           \
   X(waits, count, -, "waits for a submit that was not done yet")              \
   X(wait_ns, count, ns, "time spent in those waits")                          \
   X(wait_ns_most, most, ns, "the longest such wait")                          \
   X(waits_long, count, -, "waits longer than a tenth of a second")            \
   X(queue_submits, count, -, "vkQueueSubmit calls")                           \
   X(queue_submit_ns, count, ns, "time in them, each as a whole")              \
   X(queue_submit_ns_most, most, ns, "the longest of them")                    \
   X(presents, count, -, "vkQueuePresentKHR calls")                            \
   X(present_ns, count, ns, "time in them, each as a whole")                   \
   X(present_ns_most, most, ns, "the longest of them")                         \
   X(commit_ns, count, ns, "time in the bridge's commits, in those calls")     \
   X(submit_lock_wait_ns, count, ns,                                           \
     "of it, a submit waiting for the submit lock")                            \
   X(submit_lock_held_ns, count, ns,                                           \
     "of it, a submit holding the lock: its list, its copy, the kernel's call")\
   X(submit_ioctl_ns, count, ns, "of that, in the kernel driver's call")       \
   X(times_waits, count, -,                                                    \
     "commits that slept until timestamps before them were written")           \
   X(times_wait_ns, count, ns, "time in those sleeps")                         \
   X(event_waits_submit, count, -,                                             \
     "a vkQueueSubmit slept until an event had its value")                     \
   X(event_wait_submit_ns, count, ns, "time in those sleeps")                  \
   X(event_wait_submit_ns_most, most, ns, "the longest of them")               \
   X(event_waits_ordered, count, -,                                            \
     "waits of a vkQueueSubmit left to the ring's order: no sleep")            \
   X(event_waits_queue, count, -,                                              \
     "waits of a vkQueueSubmit left to the queue's thread: a gate on its list")\
   X(event_wait_queue_ns, count, ns, "time the queue's thread slept at gates") \
   X(commits_held, count, -,                                                   \
     "commits held back behind a gate and sent by the queue's thread")         \
   X(destroys, count, -, "objects with a number destroyed")                    \
   X(destroy_ns, count, ns, "time their callers spent on it")                  \
   X(destroy_ns_most, most, ns, "the longest a caller spent")                  \
   X(destroy_lock_wait_ns, count, ns,                                          \
     "of it, waiting for the submit lock")                                     \
   X(destroys_late, count, -, "of them left to the device's thread")           \
   X(destroy_ioctls, count, -, "the kernel driver's destroy calls")            \
   X(destroy_ioctl_ns, count, ns, "time in them, whoever called")              \
   X(destroy_ioctl_ns_most, most, ns, "the longest of them")                   \
   X(destroy_refused, count, -, "of them the kernel driver refused")           \
   X(destroy_reaps, count, -, "times the device's thread or a caller emptied " \
                              "the list of numbers let go")                    \
   X(ids_dead, gauge, -,                                                       \
     "object numbers let go that the kernel driver has yet to be told of")     \
   X(ids_dead_most, most, -, "the most of them at once")                       \
   X(functions, count, -, "shader functions handed to the device")             \
   X(functions_let_go, count, -, "of them let go once their pipeline was made")\
   X(pipelines, count, -, "pipelines made")                                    \
   X(pipeline_ns, count, ns, "time the bridge spent making pipelines")         \
   X(shaders_compiled, count, -, "shaders compiled")                           \
   X(shaders_cached, count, -, "shaders taken from a cache")                   \
   X(shader_ns, count, ns, "time spent compiling shaders and pipelines")       \
   X(occlusion_queries, gauge, -, "occlusion queries in the pools there are")  \
   X(occlusion_queries_most, most, -, "the most occlusion queries at once")    \
   X(occlusion_queries_limit, gauge, -,                                        \
     "occlusion queries the device's table holds")                             \
   X(occlusion_pools_refused, count, -,                                        \
     "query pools refused for asking for more than the table had free")        \
   X(passes_cut_queries, count, -,                                             \
     "passes cut where their queries went on in another visibility buffer")    \
   X(query_results_wait, count, -,                                             \
     "query results asked for with the wait flag")                             \
   X(query_results_nowait, count, -,                                           \
     "query results asked for without the wait flag")                          \
   X(query_results_not_ready, count, -, "of them answered as not ready")       \
   X(query_waits_given_up, count, -,                                           \
     "waits for a query given up after two seconds: the device is lost")       \
   X(query_resets, count, -, "resets of queries, in a command or at once")     \
   X(query_resets_queries, count, -, "queries those resets named")             \
   X(query_not_ready_pool, gauge, -,                                           \
     "the last answer of not ready: its pool, numbered as the pools were made")\
   X(query_not_ready_query, gauge, -, "and its query in the pool")             \
   X(query_not_ready_type, gauge, -,                                           \
     "and the pool's type: 0 occlusion, 2 timestamp")                          \
   X(query_not_ready_row, gauge, -,                                            \
     "how often that query was answered so in a row, no other between")        \
   X(query_not_ready_run, gauge, -,                                            \
     "answers of not ready since one asked without the wait was ready")        \
   X(query_not_ready_run_most, most, -, "the most such answers one after "     \
                                        "another")                             \
   X(query_not_ready_ns, gauge, ns,                                            \
     "how long those answers have gone on, read at every 1024th")              \
   X(query_not_ready_ns_most, most, ns, "the longest they went on")            \
   X(event_status_asked, count, -, "vkGetEventStatus calls")                   \
   X(event_status_unset_run, gauge, -,                                         \
     "of them the last ones that all said not set, one after another")         \
   X(event_status_unset_run_most, most, -, "the most such one after another")  \
   X(timeline_values_asked, count, -,                                          \
     "a timeline semaphore's value asked for, with no wait")                   \
   X(timeline_values_same_run, gauge, -,                                       \
     "of them the last ones that all read the value before, one after "        \
     "another")                                                                \
   X(timeline_values_same_run_most, most, -,                                   \
     "the most such one after another")                                        \
   X(swapchains, count, -, "swapchains made")                                  \
   X(frames, count, -, "images presented")                                     \
   X(presents_with_id, count, -, "images presented with a present id")         \
   X(present_waits, count, -, "waits for a present's id")                      \
   X(present_waits_out, count, -, "of them those whose time ran out")          \
   X(present_wait_ns, count, ns, "time spent in those waits")                  \
   X(present_wait_ns_most, most, ns, "the longest such wait")                  \
   X(present_ids, count, -, "present ids a wait found there")                  \
   X(present_id_ns, count, ns,                                                 \
     "time from those presents' calls to their ids being found there")         \
   X(present_id_ns_most, most, ns, "the longest such time")                    \
   X(lost, gauge, -, "1 when the device is lost")                              \
   X(lost_ns, gauge, ns, "when it was lost, realtime")                         \
   X(lost_code, gauge, -, "the code of what led to the loss")

enum pvg_counter {
#define X(name, kind, unit, text) PVG_N_##name,
   PVG_COUNTERS(X)
#undef X
   PVG_N_COUNT,
};

/* The rings. Events of one ring push out only each other: a fault of ten
 * minutes ago is still there after ten thousand submits.
 * - faults: what the journal has a line for, and a lost device. A code that
 *   repeats is recorded for its first 64 times and then for each time that
 *   is a power of two; its count has them all.
 * - notable: what is worth a record and comes now and then.
 * - busy: what comes with every frame. */
enum pvg_scope_ring_id {
   PVG_RING_FAULTS,
   PVG_RING_NOTABLE,
   PVG_RING_BUSY,
   PVG_RING_COUNT,
};

#define PVG_RING_RECORDS_FAULTS  512u
#define PVG_RING_RECORDS_NOTABLE 1024u
#define PVG_RING_RECORDS_BUSY    2048u

/* The events: a code, a name, a class, a ring and a format for the record's
 * five numbers ({0} to {4}; {0:x} in hexadecimal, {0:code} an event's code
 * as its name, {0:ms} nanoseconds as milliseconds).
 * - class E: a fault. pvg_fault writes its line in the journal, with the
 *   code, and its record.
 * - class I: said only in the ring.
 * A code is never given another meaning, and one no longer used is not used
 * again: journals and reports are compared by it. New ones take a number
 * that is free. */
#define PVG_EVENTS(X)                                                          \
   X(1, task_start, I, NOTABLE,                                                \
     "the device was made: interface {0}, {1} object numbers, {2} resources "  \
     "a submit, a task of {3} bytes")                                          \
   X(2, task_end, I, NOTABLE, "the device was given back")                     \
   X(3, submit, I, BUSY,                                                       \
     "submit {0}: {1} segments, {2} resources, {3} bytes")                     \
   X(4, wait_long, I, NOTABLE, "submit {0} was waited for {1:ms} ms")          \
   X(5, pipeline, I, NOTABLE,                                                  \
     "pipeline {0} made in {1:ms} ms (1 render, 2 compute: {2})")              \
   X(6, shaders, I, NOTABLE, "{0} shaders compiled in {1:ms} ms")              \
   X(7, swapchain, I, NOTABLE,                                                 \
     "a swapchain of {0}x{1} with at least {2} images: VkResult -{3}")         \
   X(8, swapchain_gone, I, NOTABLE,                                            \
     "presenting answered VkResult -{0}")                                      \
   X(9, bo_refused, I, NOTABLE,                                                \
     "a buffer object of {0} bytes was refused: errno {1} (1 heap, 2 "         \
     "surface, 3 library, 4 commands, 5 dma-buf taken in, 6 the pool for "     \
     "commands, 7 zeroes for textures without pages: {2})")                                                         \
   X(10, object_refused, I, NOTABLE,                                           \
     "object {0} of the wire's kind {1} was refused: errno {2}")               \
   X(12, process_exit, I, NOTABLE,                                             \
     "the process ends by exit, the device still there")                       \
   X(13, swapchain_asked, I, NOTABLE,                                          \
     "a swapchain is asked for: VkFormat {0}, colour space {1}, usage "        \
     "{2:x}, flags {3:x}, present mode {4}")                                   \
   X(11, device_lost, E, FAULTS,                                               \
     "the device is lost for {0:code}, at submit {1}")                         \
   /* The device and its numbers. */                                           \
   X(20, no_object_number, E, FAULTS,                                          \
     "the task has no free object number: {0} of {1} in use")                  \
   X(21, buffer_no_copy, E, FAULTS,                                            \
     "memory of the program's own can't be a buffer yet: {0} bytes")           \
   X(22, occlusion_queries_full, E, FAULTS,                                    \
     "a query pool of {0} occlusion queries is refused: {1} of the device's "  \
     "{2} are in use")                                                         \
   /* Submits, and what a loss is put down to. */                              \
   X(30, submit_not_sent, E, FAULTS,                                           \
     "{0} segments of a submit name {1} resources, and the device takes "      \
     "{2}: it is not sent (1 render, 2 compute, 4 blit: {3}; {4} of the "      \
     "names are heaps, the others textures)")                                  \
   X(31, submit_refused, E, FAULTS,                                            \
     "a submit of {0} resources in {1} segments was refused: errno {2}")       \
   X(32, device_refused, I, FAULTS,                                            \
     "the device refused submit {0}")                                          \
   X(33, wait_failed, I, FAULTS, "waiting for submit {0} failed: errno {1}")   \
   X(34, lose_at, I, FAULTS, "a loss made by KK_PVG_LOSE_AT")                  \
   X(35, commit_no_memory, I, FAULTS,                                          \
     "no memory for a commit's resource list")                                 \
   X(36, command_not_written, I, FAULTS,                                       \
     "a command buffer the bridge could not write was committed")              \
   X(37, timed_submit_failed, I, FAULTS,                                       \
     "submit {0}, which ends at a timestamp, failed: errno {1}")               \
   X(38, names_in_other_submit, E, FAULTS,                                     \
     "segment {0} leaves its textures to a segment before its submit, "        \
     "which begins at {1} and has {2} segments and {3} resources: it is "      \
     "not sent")                                                               \
   /* A command buffer's memory. */                                            \
   X(40, segments_no_memory, E, FAULTS,                                        \
     "no memory for a command buffer's next segments")                         \
   X(41, segment_too_long, E, FAULTS,                                          \
     "a segment is longer than the memory it was given")                       \
   X(43, commit_no_segments, E, FAULTS,                                        \
     "no buffer object for the {0} segments of a submit, from the command "    \
     "buffer's segment {1} on: it is not sent")                                \
   X(42, timestamp_no_heap, E, FAULTS,                                         \
     "a timestamp's address lies in no heap: {0:x}")                           \
   /* What an encoder writes. */                                               \
   X(50, table_address_no_heap, E, FAULTS,                                     \
     "an address in the argument table lies in no heap: {0:x}")                \
   X(51, segment_list_long, E, FAULTS,                                         \
     "a segment names {0} heaps, {1} textures and {2} surfaces' textures "     \
     "(everything for kinds {3:x})")                                           \
   X(52, segment_list_too_long, E, FAULTS,                                     \
     "a segment would name {0} resources, and a submit takes {1}")             \
   X(53, surface_views_left_out, E, FAULTS,                                    \
     "a segment names {0} views over surfaces, and {1} more are not read "     \
     "by its shaders")                                                         \
   X(54, render_command_no_room, E, FAULTS,                                    \
     "a render command does not fit a segment")                                \
   X(55, compute_pipeline_no_code, E, FAULTS,                                  \
     "a compute pipeline with no code is not sent")                            \
   X(56, dispatch_empty_group, E, FAULTS, "a dispatch with an empty group")    \
   X(57, indirect_dispatch_no_heap, E, FAULTS,                                 \
     "an indirect dispatch's address lies in no heap: {0:x}")                  \
   X(58, dispatch_threads_indirect, E, FAULTS,                                 \
     "a dispatch of threads from an indirect buffer has no counterpart")       \
   X(59, render_pipeline_no_code, E, FAULTS,                                   \
     "a render pipeline with no code is not sent")                             \
   X(60, visibility_no_buffer, E, FAULTS,                                      \
     "a visibility mode with no visibility buffer")                            \
   X(66, visibility_offset_far, E, FAULTS,                                     \
     "a visibility result at {0:x} of its heap, and the host writes none "     \
     "from {1:x} on: the query reads 0")                                       \
   X(67, query_never_ready, E, FAULTS,                                         \
     "query {1} of pool {0} (type {2}, {3} queries) and others were "          \
     "answered as not ready {4} times in two seconds with none ready "         \
     "between: a program that asks so spins")                                  \
   X(68, query_wait_given_up, E, FAULTS,                                       \
     "a wait for query {1} of pool {0} (type {2}, {3} queries) was given up "  \
     "after {4:ms} ms: the Vulkan part takes the device for lost")             \
   X(61, vertex_amplification, E, FAULTS,                                      \
     "vertex amplification has no counterpart: {0}")                           \
   X(62, draw_arguments_no_room, E, FAULTS, "no room for a draw's arguments")  \
   X(63, index_buffer_no_heap, E, FAULTS,                                      \
     "an index buffer's address lies in no heap: {0:x}")                       \
   X(64, indirect_draw_no_heap, E, FAULTS,                                     \
     "an indirect draw's address lies in no heap: {0:x}")                      \
   X(65, indirect_indexed_draw_no_heap, E, FAULTS,                             \
     "an indirect draw's or its indices' address lies in no heap: {0:x} "      \
     "and {1:x}")                                                              \
   /* Heaps and textures. */                                                   \
   X(69, pageless_use, E, FAULTS,                                              \
     "memory without pages was asked for what needs pages (1 a texture "       \
     "over a buffer, 2 a dma-buf: {0}), {1} bytes")                            \
   X(70, dma_buf_no_info, E, FAULTS,                                           \
     "taking in a dma-buf needs BO_INFO of the interface's version 3, and "    \
     "one of this device: errno {0}, flags {1:x}")                             \
   X(71, dma_buf_of_piece, E, FAULTS,                                          \
     "a dma-buf of a heap that is a piece of a slab is not given")             \
   X(72, surface_texture_shape, E, FAULTS,                                     \
     "a surface's texture is one level of {0}x{1} in BGRA8 unorm, and this "   \
     "is {2}x{3} format {4}")                                                  \
   X(73, texture_type, E, FAULTS,                                              \
     "a texture of type {0} with {1} samples is not written yet: format "     \
     "{2}, {3} levels, {4} layers")                                            \
   X(74, linear_texture_type, E, FAULTS,                                       \
     "a texture over a buffer of type {0} is not written")                     \
   X(75, view_type, E, FAULTS, "a view of type {0} is not written")            \
   X(76, view_refused, E, FAULTS,                                              \
     "a view of part of a texture needs object kind 8, which the kernel "      \
     "driver refused: errno {0}")                                              \
   X(77, texture_read, E, FAULTS,                                              \
     "reading a texture from the host is not written yet")                     \
   X(78, texture_write, E, FAULTS,                                             \
     "writing a texture from the host is not written yet")                     \
   X(79, view_no_number, E, FAULTS,                                            \
     "a view of texture {0} in format {1}, type {2}, got no object number "    \
     "when it was first needed ({3}: 0 it reads as no texture, 1 as its "      \
     "texture, 2 its pass is not sent)")                                       \
   /* Shaders, pipelines' descriptors and samplers. */                         \
   X(80, shading_language, E, FAULTS,                                          \
     "Metal's shading language is not compiled in the guest")                  \
   X(81, no_rasterization, E, FAULTS,                                          \
     "a pipeline with no rasterization is not written yet")                    \
   X(82, sampler_lod_bias, E, FAULTS,                                          \
     "a sampler's bias on the level of detail is not written")                 \
   X(83, sampler_reduction, E, FAULTS,                                         \
     "a sampler's reduction mode is not written")                               \
   /* What the Vulkan part does with no word of its own. */                    \
   X(84, vulkan_lost, E, FAULTS,                                               \
     "the Vulkan part takes the device for lost (1 a submit came after the "   \
     "loss: it is turned away and what it would signal is never signalled, "   \
     "2 a wait for a sync file failed: {0}), errno {1}")                       \
   /* What was dropped without a word before, and what is refused. */         \
   X(85, place_failed, E, FAULTS,                                              \
     "the submit that places {0} resources, {1} samplers and {2} views "       \
     "failed: errno {3}; the first of them is object {4}, which is not made")  \
   X(86, depth_bounds, E, FAULTS,                                              \
     "depth bounds were set, {0} to {1} in millionths: the wire has no "       \
     "command for them and the test is not made")                              \
   X(87, table_binding_dropped, E, FAULTS,                                     \
     "an address for binding {0} of an argument table, which has {1}: "        \
     "dropped")                                                                \
   X(88, feedback_handler_dropped, E, FAULTS,                                  \
     "a commit's options take {0} feedback handlers and one more was "         \
     "added: it is never called")                                              \
   X(89, table_address_zero, E, FAULTS,                                        \
     "address 0 was set for binding {0} of an argument table: its buffer "     \
     "is not bound")                                                           \
   X(96, destroy_refused, E, FAULTS,                                           \
     "the kernel driver refused to destroy object {0}, of kind {1}: errno "    \
     "{2}; its number is not given out again")                                 \
   X(90, heap_too_large, E, FAULTS,                                            \
     "a heap of {0} bytes was asked for and the kernel driver's largest "      \
     "buffer object is {1}")

enum pvg_scope_code {
#define X(code, name, class, ring, format) PVG_E_##name = code,
   PVG_EVENTS(X)
#undef X
};

/* A count for each code up to here; the head says how many, so the number
 * may grow. */
#define PVG_EVENT_CODES 128u

/* The waits: every place of ours where a thread sleeps for what another
 * thread, the kernel driver or the window system brings, and the Vulkan
 * calls a program sleeps in. A thread that enters one takes a place in the
 * file's table and gives it back when it leaves, so a reader sees who is in
 * what, for what number and since when, with no signal and no debugger: a
 * hang with every thread asleep is read from it. A kind, a name and a text
 * with {0} for the wait's number. A kind is never given another meaning. */
#define PVG_WAITS(X)                                                           \
   X(1, submit_done, "the kernel driver's WAIT for submit {0}")                \
   X(2, event, "value {0} of a fence's or a semaphore's event, which the "     \
               "queue's thread signals after the submits before it, or the "   \
               "program")                                                      \
   X(3, timestamps, "the queue's thread, which writes the timestamps of the "  \
                    "submits before")                                          \
   X(4, sync_file, "a sync file of another device's or the kernel driver's")   \
   X(10, wait_for_fences, "vkWaitForFences on {0} fences")                     \
   X(11, wait_semaphores, "vkWaitSemaphores on {0} semaphores")                \
   X(12, acquire_image, "vkAcquireNextImageKHR")                               \
   X(13, present, "vkQueuePresentKHR of {0} swapchains")                       \
   X(14, queue_submit, "vkQueueSubmit of {0} batches")                         \
   X(15, queue_wait_idle, "vkQueueWaitIdle")                                   \
   X(16, device_wait_idle, "vkDeviceWaitIdle")                                 \
   X(17, query_results, "vkGetQueryPoolResults with the wait flag, from "      \
                        "query {0} on")                                        \
   X(18, present_id, "vkWaitForPresentKHR for present id {0}")

enum pvg_wait {
#define X(kind, name, text) PVG_W_##name = kind,
   PVG_WAITS(X)
#undef X
};

/* A place in the table. `tid` is taken first and given back last; a reader
 * takes a place for a wait while `kind` is not 0. */
struct pvg_scope_wait {
   uint32_t tid;
   uint32_t kind;
   uint64_t since_ns; /* realtime */
   uint64_t number;
   uint64_t spare;
};

#define PVG_SCOPE_WAITS 128u

/* What a device has of the scope. `counts` and `event_counts` are in the
 * file, or in memory of the device's own when there is no file: who counts
 * does not ask which. `file` is the mapping, or NULL. */
struct pvg_scope {
   uint64_t *counts;
   uint64_t *event_counts;
   void *file;
   uint64_t file_bytes;
   int fd;
   void *own; /* the counts' memory when there is no file */
   uint64_t touched; /* when the file's time was last set */
   struct pvg_scope_wait *waits; /* in the file, or NULL */
   char path[128]; /* the file's, for what is written beside it */
};

/* The counters. A count is added to by any thread; a gauge is set or moved
 * by whoever holds the lock of what it counts, and read by anyone. */
static inline uint64_t *
pvg_counter(struct pvg_scope *scope, enum pvg_counter counter)
{
   return &scope->counts[counter];
}

#define pvg_count(dev, name, n)                                                \
   p_atomic_add(pvg_counter(&(dev)->scope, PVG_N_##name), (uint64_t)(n))
#define pvg_read(dev, name)                                                    \
   p_atomic_read(pvg_counter(&(dev)->scope, PVG_N_##name))
#define pvg_set(dev, name, value)                                              \
   p_atomic_set(pvg_counter(&(dev)->scope, PVG_N_##name), (uint64_t)(value))
/* Up or down: a gauge. */
#define pvg_move(dev, name, n)                                                 \
   p_atomic_add(pvg_counter(&(dev)->scope, PVG_N_##name),                      \
                (uint64_t)(int64_t)(n))
/* The most a thing was. Two threads that both bring a new most may leave
 * the smaller of the two: where that matters a lock is held. */
#define pvg_most(dev, name, value)                                             \
   do {                                                                        \
      uint64_t *_most = pvg_counter(&(dev)->scope, PVG_N_##name);              \
      uint64_t _value = (value);                                               \
      if (_value > p_atomic_read(_most))                                       \
         p_atomic_set(_most, _value);                                          \
   } while (0)

/* The five numbers of a record. */
#define PVG_NUMS(...) ((const uint64_t[5]){__VA_ARGS__})

/* Makes the device's file, once its limits are known, and says the task's
 * start; without a file (KK_PVG_SCOPE=0, or /dev/shm cannot be used) only
 * the counts are there. pvg_scope_fini says the task's end and lets go of
 * the mapping; the file stays. */
void pvg_scope_init(struct pvg_device *dev);
void pvg_scope_fini(struct pvg_device *dev);

/* One record in the event's ring, and one more in its count. */
void pvg_scope_event(struct pvg_device *dev, enum pvg_scope_code code,
                     const uint64_t numbers[5]);

/* A fault: its record, and its line in the journal the first time this
 * place says it ("kk-pvg[E20]: " and the text). `dev` may be NULL where a
 * call has no device at hand: the record then goes to a device there is. */
void pvg_scope_fault(struct pvg_device *dev, enum pvg_scope_code code,
                     const uint64_t numbers[5], bool *said, const char *format,
                     ...) __attribute__((format(printf, 5, 6)));

#define pvg_fault(dev, code, numbers, ...)                                     \
   do {                                                                        \
      static bool _said;                                                       \
      pvg_scope_fault(dev, code, numbers, &_said, __VA_ARGS__);                \
   } while (0)

/* The device is lost, for `cause`, an event its place has recorded: said
 * once for a device, in the journal, in the ring and in the counters.
 * `stamp` is the submit it came out at, or 0. */
void pvg_scope_lost(struct pvg_device *dev, enum pvg_scope_code cause,
                    uint64_t stamp, const char *message);

/* A thread enters a wait and leaves it. `dev` may be NULL where the place
 * has none (an event): the wait then goes to a device there is. The answer
 * is NULL when there is no file or no place free, and pvg_wait_end takes
 * that. Two atomic writes each; a wait inside a wait takes a place of its
 * own. */
struct pvg_scope_wait *pvg_wait_begin(struct pvg_device *dev,
                                      enum pvg_wait kind, uint64_t number);
void pvg_wait_end(struct pvg_device *dev, struct pvg_scope_wait *wait);

/* Stacks on demand (pvg_stacks.c): a thread of the library's own that, when
 * a file NAME.stacks.ask appears beside the scope's file NAME, writes every
 * thread's stack into NAME.stacks. Started with the process's first scope
 * file; KK_PVG_STACKS=0 starts none. */
void pvg_stacks_init(const char *scope_path);

#endif /* PVG_SCOPE_H */
