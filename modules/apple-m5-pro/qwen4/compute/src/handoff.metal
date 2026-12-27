// Cells between the host and a running command. `handoff.rs` explains the use.
//
// The memory scope between the host and a running kernel is not in Metal's public
// headers, so the source starts with `#pragma METAL internals : enable`.
#include <metal_stdlib>
using namespace metal;

constant constexpr thread_scope WITH_HOST = static_cast<thread_scope>(3);
typedef volatile coherent(system) device uint *HostWords;
typedef volatile coherent(system) device const uint *FromHost;
constant constexpr uint THREADS = 128;

inline void fence_with_host() { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, WITH_HOST); }

struct Gate {
    uint ticket, polls;
    uint words[2];  // that each target takes
};

// Waits until the cell has the ticket, and then gives the kernels after it what
// the host has written. The mail has the words of a gate that nobody opens, and
// after them those of an open one. Only this kernel decides which of the two the
// targets get, so a host that comes too late changes nothing. One threadgroup.
kernel void lwie_handoff_gate(
    FromHost cell [[buffer(0)]],
    FromHost mail [[buffer(1)]],
    HostWords answer [[buffer(2)]],
    device uint *first [[buffer(3)]],
    device uint *second [[buffer(4)]],
    constant Gate &gate [[buffer(5)]],
    uint thread_index [[thread_index_in_threadgroup]]) {
    threadgroup uint open;
    if (thread_index == 0) {
        open = 0;
        for (uint poll = 0; poll < gate.polls && !open; ++poll) {
            fence_with_host();
            open = *cell == gate.ticket;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fence_with_host();
    const uint all = gate.words[0] + gate.words[1], start = open ? all : 0;
    for (uint at = thread_index; at < all; at += THREADS) {
        const uint word = mail[start + at];
        if (at < gate.words[0]) first[at] = word;
        else second[at - gate.words[0]] = word;
    }
    if (thread_index == 0) {
        *answer = gate.ticket << 1 | open;
        fence_with_host();
    }
}

// Puts words where the host reads them while the command still runs. THREADS words
// for each threadgroup.
kernel void lwie_handoff_copy(
    device const uint *source [[buffer(0)]],
    HostWords target [[buffer(1)]],
    constant uint &words [[buffer(2)]],
    uint at [[thread_position_in_grid]]) {
    if (at < words) target[at] = source[at];
    fence_with_host();
}

// Tells the host that everything before it is done. One threadgroup of 32 threads.
kernel void lwie_handoff_ring(
    HostWords cell [[buffer(0)]],
    constant uint &ticket [[buffer(1)]],
    uint thread_index [[thread_index_in_threadgroup]]) {
    if (thread_index != 0) return;
    fence_with_host();
    *cell = ticket;
    fence_with_host();
}

// For the check at load.
kernel void lwie_handoff_probe(
    device const uint *room [[buffer(0)]],
    device uint *found [[buffer(1)]],
    uint at [[thread_position_in_grid]]) {
    found[at] = room[at];
}
