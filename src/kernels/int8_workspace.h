// src/kernels/int8_workspace.h — scratch memory for the INT8 GEMM path
#pragma once
#include "utils/device_buffer.h"
#include <cstdint>

namespace fish::kernels {

// Owned by an engine and released with it. Not thread-safe: callers serialize
// inference on one stream.
struct Int8Workspace {
    DeviceBuffer<int8_t> x_q;
    DeviceBuffer<float> x_scale;
    DeviceBuffer<int32_t> partial;
    DeviceBuffer<float> accum;
    cudaEvent_t event_start = nullptr;  // profiling only
    cudaEvent_t event_stop = nullptr;

    Int8Workspace() = default;
    Int8Workspace(const Int8Workspace&) = delete;
    Int8Workspace& operator=(const Int8Workspace&) = delete;
    ~Int8Workspace() {
        if (event_start) cudaEventDestroy(event_start);
        if (event_stop) cudaEventDestroy(event_stop);
    }
};

}  // namespace fish::kernels
