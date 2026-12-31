#include "skerry6/boxindex.hpp"

#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

namespace {

using skerry6::Box;
using skerry6::GridBoxIndex;

int status_for(const std::exception& error) {
    if (dynamic_cast<const std::length_error*>(&error) != nullptr) {
        return 4;
    }
    if (dynamic_cast<const std::out_of_range*>(&error) != nullptr) {
        return 3;
    }
    if (dynamic_cast<const std::invalid_argument*>(&error) != nullptr) {
        return 1;
    }
    if (dynamic_cast<const std::bad_alloc*>(&error) != nullptr) {
        return 6;
    }
    return 5;
}

bool read_box(const double* values, Box& out) {
    if (values == nullptr) {
        return false;
    }
    out = Box{values[0], values[1], values[2], values[3]};
    return skerry6::valid_box(out);
}

bool read_boxes(const double* values, int count, std::vector<Box>& out) {
    if (count <= 0) {
        return true;
    }
    if (values == nullptr) {
        return false;
    }
    out.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        const double* pointer = values + static_cast<std::size_t>(i) * 4U;
        Box box{pointer[0], pointer[1], pointer[2], pointer[3]};
        if (!skerry6::valid_box(box)) {
            return false;
        }
        out.push_back(box);
    }
    return true;
}

}

extern "C" {

const char* skerry6_backend_name() {
    return "cpp";
}

int skerry6_version(char* buffer, int capacity) {
    const char* version = "0.2.25";
    int length = static_cast<int>(std::strlen(version));
    if (buffer == nullptr || capacity <= 0) {
        return length;
    }
    int copy = length < capacity - 1 ? length : capacity - 1;
    std::memcpy(buffer, version, static_cast<std::size_t>(copy));
    buffer[copy] = '\0';
    return length;
}

int skerry6_box_iou(const double* a_values, const double* b_values, double* out) {
    Box a{};
    Box b{};
    if (out == nullptr || !read_box(a_values, a) || !read_box(b_values, b)) {
        return 1;
    }
    *out = skerry6::box_iou(a, b);
    return 0;
}

void* skerry6_index_create(double cell_size, long long max_cells, int* status) {
    if (status != nullptr) {
        *status = 0;
    }
    try {
        auto* index = new GridBoxIndex(cell_size, max_cells);
        return index;
    } catch (const std::exception& error) {
        if (status != nullptr) {
            *status = status_for(error);
        }
        return nullptr;
    }
}

void skerry6_index_destroy(void* handle) {
    delete static_cast<GridBoxIndex*>(handle);
}

int skerry6_index_add(void* handle, int item_id, const double* box_values) {
    if (handle == nullptr) {
        return 1;
    }
    Box box{};
    if (!read_box(box_values, box)) {
        return 1;
    }
    try {
        static_cast<GridBoxIndex*>(handle)->add(item_id, box);
        return 0;
    } catch (const std::exception& error) {
        return status_for(error);
    }
}

int skerry6_index_remove(void* handle, int item_id) {
    if (handle == nullptr) {
        return 1;
    }
    try {
        static_cast<GridBoxIndex*>(handle)->remove(item_id);
        return 0;
    } catch (const std::exception& error) {
        return status_for(error);
    }
}

int skerry6_index_query(void* handle, const double* box_values, double expansion, int** out_items, int* out_count) {
    if (out_items != nullptr) {
        *out_items = nullptr;
    }
    if (out_count != nullptr) {
        *out_count = 0;
    }
    if (handle == nullptr || out_items == nullptr || out_count == nullptr) {
        return 1;
    }
    Box box{};
    if (!read_box(box_values, box)) {
        return 1;
    }
    try {
        std::vector<int> result = static_cast<GridBoxIndex*>(handle)->query(box, expansion);
        if (result.empty()) {
            return 0;
        }
        if (result.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            return 4;
        }
        auto* data = static_cast<int*>(std::malloc(result.size() * sizeof(int)));
        if (data == nullptr) {
            return 6;
        }
        std::memcpy(data, result.data(), result.size() * sizeof(int));
        *out_items = data;
        *out_count = static_cast<int>(result.size());
        return 0;
    } catch (const std::exception& error) {
        return status_for(error);
    }
}

void skerry6_free_ints(int* pointer) {
    std::free(pointer);
}

void skerry6_free_doubles(double* pointer) {
    std::free(pointer);
}

int skerry6_index_stats(void* handle, long long* items, long long* cells, double* cell_size) {
    if (handle == nullptr || items == nullptr || cells == nullptr || cell_size == nullptr) {
        return 1;
    }
    auto* index = static_cast<GridBoxIndex*>(handle);
    *items = static_cast<long long>(index->size());
    *cells = static_cast<long long>(index->cell_count());
    *cell_size = index->cell_size();
    return 0;
}

int skerry6_greedy_assign(
    const int* track_ids,
    const double* track_boxes_values,
    const int* track_classes,
    int track_count,
    const int* det_classes,
    const double* det_boxes_values,
    int det_count,
    int class_aware,
    double iou_threshold,
    double cell_size,
    long long max_cells,
    int** out_pairs,
    double** out_ious,
    int* out_match_count) {
    if (out_pairs != nullptr) {
        *out_pairs = nullptr;
    }
    if (out_ious != nullptr) {
        *out_ious = nullptr;
    }
    if (out_match_count != nullptr) {
        *out_match_count = 0;
    }
    if (track_count < 0 || det_count < 0 || out_pairs == nullptr || out_ious == nullptr || out_match_count == nullptr) {
        return 1;
    }
    if ((track_count > 0 && (track_ids == nullptr || track_classes == nullptr || track_boxes_values == nullptr)) ||
        (det_count > 0 && (det_classes == nullptr || det_boxes_values == nullptr))) {
        return 1;
    }
    try {
        std::vector<int> ids;
        std::vector<int> classes;
        std::vector<int> detection_classes;
        std::vector<Box> track_boxes;
        std::vector<Box> det_boxes;
        ids.reserve(static_cast<std::size_t>(track_count));
        classes.reserve(static_cast<std::size_t>(track_count));
        detection_classes.reserve(static_cast<std::size_t>(det_count));
        for (int i = 0; i < track_count; ++i) {
            ids.push_back(track_ids[i]);
            classes.push_back(track_classes[i]);
        }
        for (int i = 0; i < det_count; ++i) {
            detection_classes.push_back(det_classes[i]);
        }
        if (!read_boxes(track_boxes_values, track_count, track_boxes) || !read_boxes(det_boxes_values, det_count, det_boxes)) {
            return 1;
        }
        std::vector<skerry6::Match> matches = skerry6::greedy_assign(
            ids,
            track_boxes,
            classes,
            detection_classes,
            det_boxes,
            class_aware != 0,
            iou_threshold,
            cell_size,
            max_cells);
        if (matches.empty()) {
            return 0;
        }
        if (matches.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            return 4;
        }
        auto* pairs = static_cast<int*>(std::malloc(matches.size() * 2U * sizeof(int)));
        auto* overlaps = static_cast<double*>(std::malloc(matches.size() * sizeof(double)));
        if (pairs == nullptr || overlaps == nullptr) {
            std::free(pairs);
            std::free(overlaps);
            return 6;
        }
        for (std::size_t i = 0; i < matches.size(); ++i) {
            pairs[i * 2U] = matches[i].track_id;
            pairs[i * 2U + 1U] = matches[i].det_index;
            overlaps[i] = matches[i].iou;
        }
        *out_pairs = pairs;
        *out_ious = overlaps;
        *out_match_count = static_cast<int>(matches.size());
        return 0;
    } catch (const std::exception& error) {
        return status_for(error);
    }
}

}
