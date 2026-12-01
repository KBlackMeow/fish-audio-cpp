// src/utils/device_buffer.h — RAII ownership of CUDA device memory
#pragma once
#include "utils/cuda_utils.h"
#include "utils/device_memory.h"
#include <cstddef>

namespace fish {

// Grow-only device allocation. Capacity and pointer are always consistent: a
// failed reserve() leaves the buffer empty, never dangling.
//
// cudaFree() synchronizes the device, so releasing a buffer that queued stream
// work still references is safe.
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t count) { reserve(count); }
    ~DeviceBuffer() { reset(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(other.ptr_), capacity_(other.capacity_) {
        other.ptr_ = nullptr;
        other.capacity_ = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            capacity_ = other.capacity_;
            other.ptr_ = nullptr;
            other.capacity_ = 0;
        }
        return *this;
    }

    // Ensure room for `count` elements. Contents are not preserved on growth.
    T* reserve(size_t count) {
        if (count <= capacity_) return ptr_;
        reset();
        T* p = nullptr;
        CUDA_CHECK(device_malloc(&p, count * sizeof(T)));
        ptr_ = p;
        capacity_ = count;
        return ptr_;
    }

    void reset() noexcept {
        if (ptr_) cudaFree(ptr_);
        ptr_ = nullptr;
        capacity_ = 0;
    }

    T* get() const { return ptr_; }
    size_t capacity() const { return capacity_; }

private:
    T* ptr_ = nullptr;
    size_t capacity_ = 0;
};

}  // namespace fish
