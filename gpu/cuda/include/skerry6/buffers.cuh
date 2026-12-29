#pragma once

#include <cstddef>
#include <cstdint>

namespace skerry6 {

struct DeviceBuffer {
    void* pointer;
    std::size_t bytes;
    std::int32_t device;
    std::int32_t stream;
};

}
