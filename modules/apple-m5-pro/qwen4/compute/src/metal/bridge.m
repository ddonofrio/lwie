// The Metal calls of mod.rs. A function that returns an object gives one
// reference to the caller, who releases it with lwie_qwen4_release.
#import <Metal/Metal.h>
#include <libproc.h>
#include <mach/mach.h>
#include <mach/vm_page_size.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    const void *buffer;
    size_t offset;
} Binding;

static void write_text(char *out, size_t capacity, NSString *text) {
    strlcpy(out, text.UTF8String ?: "Metal gave no reason", capacity);
}

const void *lwie_qwen4_device(void) {
    return (__bridge_retained const void *)MTLCreateSystemDefaultDevice();
}

const void *lwie_qwen4_queue(const void *device) {
    @autoreleasepool {
        return (__bridge_retained const void *)[(__bridge id<MTLDevice>)device newCommandQueue];
    }
}

void lwie_qwen4_name(const void *device, char *name, size_t capacity) {
    @autoreleasepool {
        write_text(name, capacity, ((__bridge id<MTLDevice>)device).name);
    }
}

uint64_t lwie_qwen4_allocated(const void *device) {
    return ((__bridge id<MTLDevice>)device).currentAllocatedSize;
}

size_t lwie_qwen4_largest_buffer(const void *device) {
    return ((__bridge id<MTLDevice>)device).maxBufferLength;
}

uint64_t lwie_qwen4_working_set(const void *device) {
    return ((__bridge id<MTLDevice>)device).recommendedMaxWorkingSetSize;
}

// The set of a queue's resident buffers, or null before macOS 15.
const void *lwie_qwen4_residency(const void *device, const void *raw_queue) {
    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)raw_queue;
            id<MTLResidencySet> set =
                [(__bridge id<MTLDevice>)device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new]
                                                                        error:NULL];
            if (!set) return NULL;
            [queue addResidencySet:set];
            return (__bridge_retained const void *)set;
        }
    }
    return NULL;
}

// With the set on the queue, Metal checks all of its memory before every command.
void lwie_qwen4_attach(const void *raw_queue, const void *raw_set, bool attached) {
    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)raw_queue;
            id<MTLResidencySet> set = (__bridge id<MTLResidencySet>)raw_set;
            if (attached) {
                [queue addResidencySet:set];
            } else {
                [queue removeResidencySet:set];
            }
        }
    }
}

void lwie_qwen4_residency_add(const void *raw_set, const void *buffer) {
    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            id<MTLResidencySet> set = (__bridge id<MTLResidencySet>)raw_set;
            [set addAllocation:(__bridge id<MTLBuffer>)buffer];
            [set commit];
            // Without this the first command that commits would pay for it.
            [set requestResidency];
        }
    }
}

// Metal keeps this for about two seconds only.
void lwie_qwen4_residency_request(const void *raw_set) {
    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            [(__bridge id<MTLResidencySet>)raw_set requestResidency];
        }
    }
}

void lwie_qwen4_residency_remove(const void *raw_set, const void *buffer) {
    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            id<MTLResidencySet> set = (__bridge id<MTLResidencySet>)raw_set;
            [set removeAllocation:(__bridge id<MTLBuffer>)buffer];
            [set commit];
        }
    }
}

const void *lwie_qwen4_buffer(const void *device, size_t length) {
    @autoreleasepool {
        return (__bridge_retained const void *)
            [(__bridge id<MTLDevice>)device newBufferWithLength:length options:MTLResourceStorageModeShared];
    }
}

uint8_t *lwie_qwen4_contents(const void *raw_buffer) {
    // The caller owns the buffer for as long as it uses the bytes.
    id<MTLBuffer> buffer __attribute__((objc_precise_lifetime)) = (__bridge id<MTLBuffer>)raw_buffer;
    return buffer.contents;
}

// Where kernels see the buffer, or zero before macOS 13.
uint64_t lwie_qwen4_address(const void *buffer) {
    if (@available(macOS 13.0, *)) return ((__bridge id<MTLBuffer>)buffer).gpuAddress;
    return 0;
}

static NSString *string(const uint8_t *bytes, size_t length) {
    return [[NSString alloc] initWithBytes:bytes length:length encoding:NSUTF8StringEncoding];
}

const void *lwie_qwen4_library(const void *device, const uint8_t *source, size_t length,
                               const uint8_t *const *names, const size_t *lengths, const int64_t *values,
                               size_t count, bool safe, char *error, size_t capacity) {
    @autoreleasepool {
        NSMutableDictionary<NSString *, NSObject *> *macros = [NSMutableDictionary new];
        for (size_t i = 0; i < count; ++i) {
            macros[string(names[i], lengths[i])] = @(values[i]);
        }
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.preprocessorMacros = macros;
        if (@available(macOS 15.0, *)) {
            options.mathMode = safe ? MTLMathModeSafe : MTLMathModeFast;
        } else if (safe) {
            write_text(error, capacity, @"safe math needs macOS 15");
            return NULL;
        }
        // The default follows the SDK of the host program. Ask for the newest.
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) options.languageVersion = MTLLanguageVersion4_0;
#endif
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
        if (@available(macOS 27.0, *)) options.languageVersion = MTLLanguageVersion4_1;
#endif
        NSError *failure = nil;
        id<MTLLibrary> library = [(__bridge id<MTLDevice>)device newLibraryWithSource:string(source, length)
                                                                              options:options
                                                                                error:&failure];
        if (!library) write_text(error, capacity, failure.localizedDescription);
        return (__bridge_retained const void *)library;
    }
}

const void *lwie_qwen4_compiled_library(const void *device, const uint8_t *path, size_t length, char *error,
                                       size_t capacity) {
    @autoreleasepool {
        NSError *failure = nil;
        NSURL *file = [NSURL fileURLWithPath:string(path, length)];
        id<MTLLibrary> library = [(__bridge id<MTLDevice>)device newLibraryWithURL:file error:&failure];
        if (!library) write_text(error, capacity, failure.localizedDescription);
        return (__bridge_retained const void *)library;
    }
}

// The kernel of a name, or nil and the reason.
static id<MTLFunction> kernel(id<MTLLibrary> library, NSString *name, const uint32_t *constants, size_t count,
                              char *error, size_t capacity) {
    NSError *failure = nil;
    id<MTLFunction> function;
    if (count) {
        MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
        [values setConstantValues:constants type:MTLDataTypeUInt withRange:NSMakeRange(0, count)];
        function = [library newFunctionWithName:name constantValues:values error:&failure];
    } else {
        function = [library newFunctionWithName:name];
    }
    if (!function) write_text(error, capacity, failure ? failure.localizedDescription : @"the source has no kernel of this name");
    return function;
}

// The bytes of a file with the device's code of one kernel, or zero and the reason.
uint64_t lwie_qwen4_code_bytes(const void *device, const void *library, const uint8_t *name, size_t length,
                               char *error, size_t capacity, const uint32_t *constants, size_t count) {
    @autoreleasepool {
        id<MTLFunction> function = kernel((__bridge id<MTLLibrary>)library, string(name, length), constants, count, error, capacity);
        if (!function) return 0;
        NSError *failure = nil;
        id<MTLBinaryArchive> archive = [(__bridge id<MTLDevice>)device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new]
                                                                                              error:&failure];
        MTLComputePipelineDescriptor *descriptor = [MTLComputePipelineDescriptor new];
        descriptor.computeFunction = function;
        NSURL *file = [[NSURL fileURLWithPath:NSTemporaryDirectory()] URLByAppendingPathComponent:NSUUID.UUID.UUIDString];
        uint64_t bytes = 0;
        if (archive && [archive addComputePipelineFunctionsWithDescriptor:descriptor error:&failure] &&
            [archive serializeToURL:file error:&failure]) {
            bytes = [NSFileManager.defaultManager attributesOfItemAtPath:file.path error:&failure].fileSize;
        }
        if (!bytes) write_text(error, capacity, failure.localizedDescription);
        [NSFileManager.defaultManager removeItemAtURL:file error:nil];
        return bytes;
    }
}

const void *lwie_qwen4_pipeline(const void *device, const void *library, const uint8_t *name, size_t length,
                                size_t threads, char *error, size_t capacity, const uint32_t *constants,
                                size_t count) {
    @autoreleasepool {
        id<MTLFunction> function = kernel((__bridge id<MTLLibrary>)library, string(name, length), constants, count, error, capacity);
        if (!function) return NULL;
        NSError *failure = nil;
        id<MTLComputePipelineState> pipeline =
            [(__bridge id<MTLDevice>)device newComputePipelineStateWithFunction:function error:&failure];
        if (!pipeline) {
            write_text(error, capacity, failure.localizedDescription);
            return NULL;
        }
        if (pipeline.threadExecutionWidth != 32 || !threads || threads > pipeline.maxTotalThreadsPerThreadgroup) {
            NSString *reason = [NSString stringWithFormat:@"needs groups of %zu threads and SIMD groups of 32, and gets at most %lu and %lu",
                                threads, (unsigned long)pipeline.maxTotalThreadsPerThreadgroup,
                                (unsigned long)pipeline.threadExecutionWidth];
            write_text(error, capacity, reason);
            return NULL;
        }
        return (__bridge_retained const void *)pipeline;
    }
}

bool lwie_qwen4_begin(const void *queue, const void **command, const void **encoder) {
    @autoreleasepool {
        id<MTLCommandBuffer> buffer = [(__bridge id<MTLCommandQueue>)queue commandBuffer];
        id<MTLComputeCommandEncoder> pass = [buffer computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!pass) return false;
        *command = (__bridge_retained const void *)buffer;
        *encoder = (__bridge_retained const void *)pass;
        return true;
    }
}

// The number of groups comes from `groups`. Without a buffer there it is `lines` times
// the offset.
void lwie_qwen4_dispatch(const void *raw_encoder, const void *pipeline, const Binding *bindings, size_t count,
                         const uint8_t *constants, size_t length, Binding groups, size_t threads, size_t lines) {
    id<MTLComputeCommandEncoder> encoder = (__bridge id<MTLComputeCommandEncoder>)raw_encoder;
    [encoder setComputePipelineState:(__bridge id<MTLComputePipelineState>)pipeline];
    for (size_t i = 0; i < count; ++i) {
        [encoder setBuffer:(__bridge id<MTLBuffer>)bindings[i].buffer offset:bindings[i].offset atIndex:i];
    }
    if (length) [encoder setBytes:constants length:length atIndex:count];
    MTLSize size = MTLSizeMake(threads, 1, 1);
    if (groups.buffer) {
        [encoder dispatchThreadgroupsWithIndirectBuffer:(__bridge id<MTLBuffer>)groups.buffer
                                   indirectBufferOffset:groups.offset
                                  threadsPerThreadgroup:size];
    } else {
        [encoder dispatchThreadgroups:MTLSizeMake(groups.offset, lines, 1) threadsPerThreadgroup:size];
    }
}

// Makes the dispatches that follow find the buffers through their addresses.
void lwie_qwen4_use_all(const void *encoder, const void *const *buffers, size_t count) {
    const __unsafe_unretained id<MTLResource> *resources = (const __unsafe_unretained id<MTLResource> *)(const void *)buffers;
    [(__bridge id<MTLComputeCommandEncoder>)encoder useResources:resources
                                                           count:count
                                                           usage:MTLResourceUsageRead | MTLResourceUsageWrite];
}

void lwie_qwen4_barrier(const void *encoder) {
    [(__bridge id<MTLComputeCommandEncoder>)encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void lwie_qwen4_end(const void *encoder) {
    [(__bridge id<MTLComputeCommandEncoder>)encoder endEncoding];
}

void lwie_qwen4_commit(const void *command) {
    @autoreleasepool {
        [(__bridge id<MTLCommandBuffer>)command commit];
    }
}

// Whether the command has ended, with or without an error.
bool lwie_qwen4_ended(const void *command) {
    return ((__bridge id<MTLCommandBuffer>)command).status >= MTLCommandBufferStatusCompleted;
}

const void *lwie_qwen4_event(const void *device) {
    @autoreleasepool {
        return (__bridge_retained const void *)[(__bridge id<MTLDevice>)device newSharedEvent];
    }
}

uint64_t lwie_qwen4_event_value(const void *event) {
    return ((__bridge id<MTLSharedEvent>)event).signaledValue;
}

// After the encoder has ended and before the commit.
void lwie_qwen4_signal(const void *command, const void *event, uint64_t value) {
    [(__bridge id<MTLCommandBuffer>)command encodeSignalEvent:(__bridge id<MTLSharedEvent>)event value:value];
}

bool lwie_qwen4_wait(const void *raw_command, double *start, double *end, char *error, size_t capacity) {
    @autoreleasepool {
        id<MTLCommandBuffer> command = (__bridge id<MTLCommandBuffer>)raw_command;
        [command waitUntilCompleted];
        *start = command.GPUStartTime;
        *end = command.GPUEndTime;
        if (command.status == MTLCommandBufferStatusCompleted) return true;
        write_text(error, capacity, command.error.localizedDescription);
        return false;
    }
}

// When the host's part of Metal began and ended to schedule a command that has ended.
void lwie_qwen4_scheduling(const void *raw_command, double *start, double *end) {
    id<MTLCommandBuffer> command = (__bridge id<MTLCommandBuffer>)raw_command;
    *start = command.kernelStartTime;
    *end = command.kernelEndTime;
}

// Seconds on the clock of the times above, which does not run while the machine sleeps.
double lwie_qwen4_now(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
}

// Zero when the system does not answer.
uint64_t lwie_qwen4_footprint(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    kern_return_t result = task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count);
    return result == KERN_SUCCESS ? info.phys_footprint : 0;
}

// What the system counts as the energy of this process, in nanojoules. Zero when
// it does not answer.
uint64_t lwie_qwen4_energy(void) {
    struct rusage_info_v6 info;
    return proc_pid_rusage(getpid(), RUSAGE_INFO_V6, (rusage_info_t *)&info) == 0 ? info.ri_energy_nj : 0;
}

// Compressed bytes of this process, then free, file-backed, compressor, wired and
// anonymous bytes, and swapped-out bytes since the start of the system.
bool lwie_qwen4_memory_use(uint64_t *values) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS) return false;
    vm_statistics64_data_t system;
    count = HOST_VM_INFO64_COUNT;
    mach_port_t host = mach_host_self();
    kern_return_t result = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&system, &count);
    mach_port_deallocate(mach_task_self(), host);
    if (result != KERN_SUCCESS) return false;
    values[0] = info.compressed;
    values[1] = (uint64_t)system.free_count * vm_kernel_page_size;
    values[2] = (uint64_t)system.external_page_count * vm_kernel_page_size;
    values[3] = (uint64_t)system.compressor_page_count * vm_kernel_page_size;
    values[4] = (uint64_t)system.wire_count * vm_kernel_page_size;
    values[5] = (uint64_t)system.internal_page_count * vm_kernel_page_size;
    values[6] = system.swapouts * vm_kernel_page_size;
    return true;
}

void lwie_qwen4_release(const void *object) {
    @autoreleasepool {
        (void)(__bridge_transfer id)object;
    }
}
