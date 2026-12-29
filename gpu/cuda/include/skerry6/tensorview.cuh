#pragma once

#include <cstddef>
#include <cstdint>

namespace skerry6 {

struct TensorView {
    void* data;
    std::size_t bytes;
    std::int64_t dims[4];
    std::int64_t strides[4];
    std::int32_t rank;
    std::int32_t device;
};

inline bool view_is_valid(const TensorView& view) {
    if (view.data == nullptr || view.bytes == 0 || view.rank < 1 || view.rank > 4) {
        return false;
    }
    for (std::int32_t i = 0; i < view.rank; ++i) {
        if (view.dims[i] <= 0 || view.strides[i] <= 0) {
            return false;
        }
    }
    return true;
}

}
