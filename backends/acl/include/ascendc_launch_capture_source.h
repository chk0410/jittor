#pragma once
#include "runtime/launch_diagnostics.h"

namespace jittor {
inline void record_ascendc_launch_result(BackendStream stream, uint32 calls,
                                       int32 status, void* observed_stream) {
    if (calls != 1 || observed_stream != stream.handle || stream.device.index < 0)
        note_launch_capture_gap(BackendId::Acl, "ascendc_unobserved_submission");
    else
        record_sdk_launch_result(stream, status, "rtKernelLaunch");
}

// Embedded in each framework-owned generated library, so the kernel cache key
// includes this implementation. No interposition outside that library.
constexpr const char* ascendc_launch_capture_source = R"JT_CAPTURE(
#include <runtime/kernel.h>
namespace {
struct JtAscendcCaptureScope;
static thread_local JtAscendcCaptureScope* jt_ascendc_capture = nullptr;
struct JtAscendcCaptureScope {
    uint32_t* count;
    int32_t* status;
    void** stream;
    JtAscendcCaptureScope* previous;
    JtAscendcCaptureScope(uint32_t* n, int32_t* s, void** p)
        : count(n), status(s), stream(p), previous(jt_ascendc_capture) {
        if (count) { *count = 0; *status = 0; *stream = nullptr; }
        jt_ascendc_capture = this;
    }
    ~JtAscendcCaptureScope() { jt_ascendc_capture = previous; }
    JtAscendcCaptureScope(const JtAscendcCaptureScope&) = delete;
    JtAscendcCaptureScope& operator=(const JtAscendcCaptureScope&) = delete;
};
}
extern "C" rtError_t __real_rtKernelLaunch(const void*, uint32_t, void*,
                                          uint32_t, rtSmDesc_t*, rtStream_t);
extern "C" __attribute__((visibility("hidden")))
rtError_t __wrap_rtKernelLaunch(const void* stub, uint32_t blocks, void* args,
                               uint32_t bytes, rtSmDesc_t* sm, rtStream_t stream) {
    // Snapshot before the real call: a nested launch owns a different scope.
    auto* capture = jt_ascendc_capture;
    const rtError_t status = __real_rtKernelLaunch(stub, blocks, args, bytes, sm, stream);
    if (capture && capture->count) {
        if (*capture->count == 0) {
            *capture->status = status;
            *capture->stream = stream;
        }
        // Saturate: zero/one/multiple are the only supported cardinalities.
        if (*capture->count < 2) ++*capture->count;
    }
    return status;
}
)JT_CAPTURE";
} // namespace jittor
