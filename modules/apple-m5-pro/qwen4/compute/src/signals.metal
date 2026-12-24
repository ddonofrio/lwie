#include <metal_stdlib>
using namespace metal;

// Lets a dispatch start on what the one before it has finished, instead of
// waiting for all of it. The host puts this source before that of a kernel that
// takes part, and src/signals.rs keeps the counts.
//
// The kernels before add the columns that they finish to a count for every
// COLUMNS of them. A later threadgroup polls the counts that it needs. No barrier
// stands between the two dispatches, so the rows between them are in coherent
// memory. If a count does not come in time, the threadgroup marks the pass as
// lost and goes on with wrong rows, and the host runs the pass again.
#define SIGNALS 1
#define COHERENT coherent(device)

constant constexpr uint COUNTED = 128;

struct Counts {
    atomic_uint lost;
    atomic_uint tiles;        // threadgroups of an early mix that ended
    atomic_uint gates;        // of the product of `ssm_beta_alpha`
    atomic_uint streams[16];  // columns added into the streams
    atomic_uint inputs[96];   // columns that the recurrent step reads
};

// Every thread of a group calls the two functions below, outside any branch that
// some of them skip.

// Counts `columns` finished columns.
inline void finish(device atomic_uint &count, uint columns, uint thread_index) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (thread_index == 0) atomic_fetch_add_explicit(&count, columns, memory_order_relaxed);
}

// Polls until the count has `wanted` columns. For one thread of a group.
inline void poll(device atomic_uint &count, uint wanted, uint polls, device Counts &counts) {
    for (uint i = 0; i < polls; ++i) {
        if (atomic_load_explicit(&count, memory_order_relaxed) >= wanted) return;
        if (atomic_load_explicit(&counts.lost, memory_order_relaxed)) return;
    }
    atomic_store_explicit(&counts.lost, 1u, memory_order_relaxed);
}

// After `poll`, lets the whole group read what the count stands for.
inline void see() {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
}
