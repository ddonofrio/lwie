// What the choice kernels need of Metal, in plain C++ for one processor. `../choice_apart.rs`
// puts this file before the kernels.
//
// Each lane is a coroutine. A SIMD group runs alone up to the next wait of its
// threadgroup, and only then does the next one start. So a value that a SIMD group reads or
// overwrites too early is wrong each time, where a GPU shows it now and then.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <sys/types.h>
#include <ucontext.h>
#include <unistd.h>
#include <vector>

#define kernel
#define device
#define constant const
#define thread
// The rewritten sources declare the memory of a threadgroup with `GROUP_MEMORY`.
#define threadgroup
#define GROUP_MEMORY static __attribute__((section("group_memory")))
extern char __start_group_memory[], __stop_group_memory[];

typedef unsigned char uchar;
typedef _Float16 half;

namespace apart {

constexpr uint LANES = 32;

[[noreturn]] inline void broken(const char *what) {
    fprintf(stderr, "%s\n", what);
    exit(3);
}

enum class State { Ready, AtSimd, AtGroup, Ended };

struct Lane {
    ucontext_t context;
    std::unique_ptr<char[]> stack;
    State state;
    uint turn;
};

struct Slots {
    alignas(16) char bytes[2][LANES][16];
};

inline ucontext_t scheduler;
inline std::vector<Lane> lanes;
inline std::vector<Slots> slots;
inline uint current;
inline bool backward = false;
inline const std::function<void(uint, uint, uint)> *body;

inline void pause(State state) {
    lanes[current].state = state;
    swapcontext(&lanes[current].context, &scheduler);
}

inline void enter() {
    const uint index = current;
    (*body)(index, index / LANES, index % LANES);
    lanes[index].state = State::Ended;
    // `uc_link` goes back to the scheduler.
}

inline uint count_of(uint simd, State state) {
    uint count = 0;
    for (uint lane = 0; lane < LANES; ++lane) {
        count += lanes[simd * LANES + lane].state == state;
    }
    return count;
}

// Runs a SIMD group up to the next wait of its threadgroup.
inline void run_simd(uint simd) {
    while (true) {
        for (uint lane = 0; lane < LANES; ++lane) {
            current = simd * LANES + lane;
            if (lanes[current].state == State::Ready) {
                swapcontext(&scheduler, &lanes[current].context);
            }
        }
        const uint waiting = count_of(simd, State::AtSimd);
        if (waiting == 0) {
            return;
        }
        if (waiting != LANES) {
            broken("The lanes of a SIMD group went separate ways");
        }
        for (uint lane = 0; lane < LANES; ++lane) {
            lanes[simd * LANES + lane].state = State::Ready;
        }
    }
}

// Runs `groups` threadgroups one after the other. `kernel_of` gets a thread's place in its
// group, its SIMD group, its lane, and the number of the group.
template <typename Kernel>
void dispatch(uint groups, uint threads, Kernel kernel_of) {
    constexpr size_t STACK = 128 << 10;
    if (lanes.size() < threads) {
        lanes.resize(threads);
        slots.resize(threads / LANES);
    }
    for (uint group = 0; group < groups; ++group) {
        // A group finds anything in its memory. These bits are no number and the largest count.
        memset(__start_group_memory, 0xff, __stop_group_memory - __start_group_memory);
        const std::function<void(uint, uint, uint)> own = [&](uint index, uint simd, uint lane) { kernel_of(group, index, simd, lane); };
        body = &own;
        for (uint i = 0; i < threads; ++i) {
            Lane &lane = lanes[i];
            if (!lane.stack) {
                lane.stack.reset(new char[STACK]);
            }
            getcontext(&lane.context);
            lane.context.uc_stack.ss_sp = lane.stack.get();
            lane.context.uc_stack.ss_size = STACK;
            lane.context.uc_link = &scheduler;
            makecontext(&lane.context, enter, 0);
            lane.state = State::Ready;
            lane.turn = 0;
        }
        while (true) {
            const uint simds = threads / LANES;
            uint ended = 0;
            for (uint i = 0; i < simds; ++i) {
                const uint simd = backward ? simds - 1 - i : i;
                run_simd(simd);
                ended += count_of(simd, State::Ended);
            }
            if (ended == threads) {
                break;
            }
            if (ended != 0) {
                broken("Some threads of a group ended while others wait for them");
            }
            for (uint i = 0; i < threads; ++i) {
                lanes[i].state = State::Ready;
            }
        }
    }
}

// Every lane gives a value and gets those of all the lanes. A lane passes no turn before
// all have read the one before, so two places for each are enough.
template <typename T>
const T *shared(T value) {
    static_assert(sizeof(T) <= 16);
    Lane &lane = lanes[current];
    char(*turn)[16] = slots[current / LANES].bytes[lane.turn++ % 2];
    memcpy(turn[current % LANES], &value, sizeof(T));
    pause(State::AtSimd);
    static T values[LANES];
    for (uint i = 0; i < LANES; ++i) {
        memcpy(&values[i], turn[i], sizeof(T));
    }
    return values;
}

} // namespace apart

namespace metal {

template <typename T, uint N>
struct alignas(sizeof(T) * N) vec;

template <typename T>
struct alignas(sizeof(T) * 2) vec<T, 2> {
    T x, y;
    vec() = default;
    vec(T all) : x(all), y(all) {}
    vec(T x, T y) : x(x), y(y) {}
    T &operator[](uint i) { return (&x)[i]; }
    const T &operator[](uint i) const { return (&x)[i]; }
};

template <typename T>
struct alignas(sizeof(T) * 4) vec<T, 4> {
    T x, y, z, w;
    vec() = default;
    vec(T all) : x(all), y(all), z(all), w(all) {}
    template <typename U>
    explicit vec(const vec<U, 4> &from) : x(from.x), y(from.y), z(from.z), w(from.w) {}
    T &operator[](uint i) { return (&x)[i]; }
    const T &operator[](uint i) const { return (&x)[i]; }
};

template <typename T, uint N, typename F>
vec<T, N> each(const vec<T, N> &a, const vec<T, N> &b, F f) {
    vec<T, N> out;
    for (uint i = 0; i < N; ++i) {
        out[i] = f(a[i], b[i]);
    }
    return out;
}

template <typename T, uint N>
vec<T, N> operator+(const vec<T, N> &a, const vec<T, N> &b) { return each(a, b, [](T a, T b) { return T(a + b); }); }
template <typename T, uint N>
vec<T, N> operator*(const vec<T, N> &a, const vec<T, N> &b) { return each(a, b, [](T a, T b) { return T(a * b); }); }
template <typename T, uint N>
vec<T, N> &operator+=(vec<T, N> &a, const vec<T, N> &b) { return a = a + b; }
template <typename T, uint N>
vec<T, N> operator<<(const vec<T, N> &a, int by) { return each(a, a, [by](T a, T) { return T(a << by); }); }

typedef vec<float, 2> float2;
typedef vec<float, 4> float4;
typedef vec<uint, 2> uint2;
typedef vec<uint, 4> uint4;
typedef vec<ushort, 4> ushort4;

template <typename To, typename From>
To as_type(From from) {
    static_assert(sizeof(To) == sizeof(From));
    To to;
    memcpy(&to, &from, sizeof(To));
    return to;
}

struct bfloat {
    ushort bits;
    operator float() const { return as_type<float>(uint(bits) << 16); }
};

template <typename T>
T max(T a, T b) { return a < b ? b : a; }
template <typename T>
T min(T a, T b) { return b < a ? b : a; }
template <typename T, uint N>
vec<T, N> max(vec<T, N> a, vec<T, N> b) { return each(a, b, [](T a, T b) { return max(a, b); }); }
inline float clamp(float value, float low, float high) { return min(max(value, low), high); }
inline float abs(float value) { return fabsf(value); }
inline float sqrt(float value) { return sqrtf(value); }
inline float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
inline uint popcount(uint value) { return uint(__builtin_popcount(value)); }
inline uint clz(uint value) { return value == 0 ? 32 : uint(__builtin_clz(value)); }
inline uint ctz(uint value) { return value == 0 ? 32 : uint(__builtin_ctz(value)); }
namespace precise {
inline float divide(float a, float b) { return a / b; }
inline float sqrt(float value) { return sqrtf(value); }
inline float rint(float value) { return rintf(value); }
} // namespace precise

enum class mem_flags { mem_device = 1, mem_threadgroup = 2 };
inline mem_flags operator|(mem_flags a, mem_flags b) { return mem_flags(int(a) | int(b)); }
inline void simdgroup_barrier(mem_flags) { apart::pause(apart::State::AtSimd); }
inline void threadgroup_barrier(mem_flags) { apart::pause(apart::State::AtGroup); }

struct atomic_uint {
    uint value;
};
enum memory_order { memory_order_relaxed };
inline uint atomic_load_explicit(const atomic_uint *at, memory_order) { return at->value; }
inline void atomic_store_explicit(atomic_uint *at, uint value, memory_order) { at->value = value; }
inline void atomic_fetch_add_explicit(atomic_uint *at, uint value, memory_order) { at->value += value; }
inline void atomic_fetch_and_explicit(atomic_uint *at, uint value, memory_order) { at->value &= value; }
inline void atomic_fetch_or_explicit(atomic_uint *at, uint value, memory_order) { at->value |= value; }
inline void atomic_fetch_max_explicit(atomic_uint *at, uint value, memory_order) { at->value = max(at->value, value); }

template <typename T, typename F>
T folded(T value, uint count, T from, F f) {
    const T *all = apart::shared(value);
    for (uint i = 0; i < count; ++i) {
        from = f(from, all[i]);
    }
    return from;
}

template <typename T>
T simd_sum(T value) { return folded(value, apart::LANES, T(0), [](T a, T b) { return a + b; }); }
template <typename T>
T simd_prefix_exclusive_sum(T value) { return folded(value, apart::current % apart::LANES, T(0), [](T a, T b) { return a + b; }); }
inline uint simd_or(uint value) { return folded(value, apart::LANES, 0u, [](uint a, uint b) { return a | b; }); }
template <typename T>
T simd_max(T value) { return folded(value, apart::LANES, value, [](T a, T b) { return max(a, b); }); }
template <typename T>
T simd_min(T value) { return folded(value, apart::LANES, value, [](T a, T b) { return min(a, b); }); }
template <typename T>
T simd_shuffle(T value, ushort from) {
    if (from >= apart::LANES) {
        apart::broken("A lane reads one that does not exist");
    }
    return apart::shared(value)[from];
}
template <typename T>
T simd_shuffle_xor(T value, ushort with) { return simd_shuffle(value, ushort((apart::current % apart::LANES) ^ with)); }

// The part of tensors that a product of a SIMD group takes: rows that lie one after the other.
template <typename T, uint N>
struct array {
    T values[N];
    T operator[](uint i) const { return values[i]; }
};
template <typename, int WIDTH_, int ROWS_>
struct extents {
    static constexpr int WIDTH = WIDTH_, COUNT = ROWS_;
};
struct tensor_inline {};
template <typename T, typename Extents, typename>
struct tensor {
    typedef Extents Sizes;
    T *from;
    int stride;
    tensor(T *from, Extents, array<int, 2> strides) : from(from), stride(strides[1]) {}
    float at(uint row, uint column) const { return float(from[row * uint(stride) + column]); }
};

} // namespace metal

namespace mpp::tensor_ops {

using metal::array;

struct matmul2d_descriptor {
    enum class mode { multiply, multiply_accumulate };
    int rows, columns, inner;
    bool left_turned, right_turned, relaxed;
    mode how;
    constexpr matmul2d_descriptor(int rows, int columns, int inner, bool left_turned, bool right_turned, bool relaxed, mode how)
        : rows(rows), columns(columns), inner(inner), left_turned(left_turned), right_turned(right_turned), relaxed(relaxed), how(how) {}
};
struct execution_simdgroup {};

// A lane holds one column of the product.
template <int ROWS_HELD>
struct Column {
    float values[ROWS_HELD];
    uint get_capacity() const { return ROWS_HELD; }
    bool is_valid_element(uint) const { return true; }
    array<int, 2> get_multidimensional_index(uint i) const { return {int(apart::current % apart::LANES), int(i)}; }
    float &operator[](uint i) { return values[i]; }
};

template <matmul2d_descriptor D, typename>
struct matmul2d {
    static_assert(D.columns == int(apart::LANES) && !D.left_turned && D.right_turned && D.how == matmul2d_descriptor::mode::multiply);

    template <typename Left, typename Right, typename>
    Column<D.rows> get_destination_cooperative_tensor() const {
        static_assert(Left::Sizes::COUNT == D.rows && Right::Sizes::COUNT == D.columns);
        static_assert(Left::Sizes::WIDTH == D.inner && Right::Sizes::WIDTH == D.inner);
        return {};
    }

    template <typename Left, typename Right>
    void run(const Left &left, const Right &right, Column<D.rows> &out) const {
        // The lanes of the group pass a product together.
        apart::pause(apart::State::AtSimd);
        for (int row = 0; row < D.rows; ++row) {
            float sum = 0;
            for (int i = 0; i < D.inner; ++i) {
                sum += left.at(uint(row), uint(i)) * right.at(apart::current % apart::LANES, uint(i));
            }
            out.values[row] = sum;
        }
    }
};

} // namespace mpp::tensor_ops
