#include "skerry6/boxindex.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace skerry6 {

namespace {

bool intersects(const Box& a, const Box& b) {
    return a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;
}

double cell_coordinate(double value, double cell_size) {
    double raw = std::floor(value / cell_size);
    if (!std::isfinite(raw) || raw < -1.0e9 || raw > 1.0e9) {
        throw std::length_error("box coordinate maps outside index range");
    }
    return raw;
}

}

bool valid_box(const Box& box) {
    if (!std::isfinite(box.x0) || !std::isfinite(box.y0) || !std::isfinite(box.x1) || !std::isfinite(box.y1)) {
        return false;
    }
    return box.x1 > box.x0 && box.y1 > box.y0;
}

double box_iou(const Box& a, const Box& b) {
    double x0 = std::max(a.x0, b.x0);
    double y0 = std::max(a.y0, b.y0);
    double x1 = std::min(a.x1, b.x1);
    double y1 = std::min(a.y1, b.y1);
    if (x1 <= x0 || y1 <= y0) {
        return 0.0;
    }
    double intersection = (x1 - x0) * (y1 - y0);
    double area_a = std::max(0.0, a.x1 - a.x0) * std::max(0.0, a.y1 - a.y0);
    double area_b = std::max(0.0, b.x1 - b.x0) * std::max(0.0, b.y1 - b.y0);
    double union_area = area_a + area_b - intersection;
    if (union_area <= 0.0) {
        return 0.0;
    }
    return intersection / union_area;
}

GridBoxIndex::GridBoxIndex(double cell_size, long long max_cells)
    : cell_size_(cell_size), max_cells_(max_cells) {
    if (!std::isfinite(cell_size) || cell_size <= 0.0) {
        throw std::invalid_argument("cell_size must be positive and finite");
    }
    if (max_cells < 1) {
        throw std::invalid_argument("max_query_cells must be at least 1");
    }
}

GridBoxIndex::CellKey GridBoxIndex::key(int cx, int cy) const {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(cx)) << 32U) |
           static_cast<std::uint32_t>(cy);
}

std::vector<GridBoxIndex::CellKey> GridBoxIndex::cells_for(const Box& box) const {
    long long x0 = static_cast<long long>(cell_coordinate(box.x0, cell_size_));
    long long y0 = static_cast<long long>(cell_coordinate(box.y0, cell_size_));
    long long x1 = static_cast<long long>(cell_coordinate(box.x1, cell_size_));
    long long y1 = static_cast<long long>(cell_coordinate(box.y1, cell_size_));
    long long width = x1 - x0 + 1;
    long long height = y1 - y0 + 1;
    if (width <= 0 || height <= 0 || width > max_cells_ || height > max_cells_ || width * height > max_cells_) {
        throw std::length_error("box spans too many index cells");
    }
    std::vector<CellKey> result;
    result.reserve(static_cast<std::size_t>(width * height));
    for (long long cx = x0; cx <= x1; ++cx) {
        for (long long cy = y0; cy <= y1; ++cy) {
            result.push_back(key(static_cast<int>(cx), static_cast<int>(cy)));
        }
    }
    return result;
}

void GridBoxIndex::add(int item_id, const Box& box) {
    if (!valid_box(box)) {
        throw std::invalid_argument("box must have finite coordinates and positive area");
    }
    if (items_.find(item_id) != items_.end()) {
        throw std::invalid_argument("item_id is already indexed");
    }
    std::vector<CellKey> keys = cells_for(box);
    items_.emplace(item_id, box);
    item_cells_.emplace(item_id, keys);
    for (CellKey cell : keys) {
        cells_[cell].push_back(item_id);
    }
}

void GridBoxIndex::remove(int item_id) {
    auto item = items_.find(item_id);
    if (item == items_.end()) {
        throw std::out_of_range("item_id is not indexed");
    }
    items_.erase(item);
    auto keys = item_cells_.find(item_id);
    if (keys != item_cells_.end()) {
        for (CellKey cell : keys->second) {
            auto bucket = cells_.find(cell);
            if (bucket == cells_.end()) {
                continue;
            }
            auto& entries = bucket->second;
            entries.erase(std::remove(entries.begin(), entries.end(), item_id), entries.end());
            if (entries.empty()) {
                cells_.erase(bucket);
            }
        }
        item_cells_.erase(keys);
    }
}

std::vector<int> GridBoxIndex::query(const Box& box, double expansion) const {
    if (!valid_box(box)) {
        throw std::invalid_argument("query box must have finite coordinates and positive area");
    }
    if (!std::isfinite(expansion) || expansion < 0.0) {
        throw std::invalid_argument("expansion must not be negative");
    }
    Box expanded{box.x0 - expansion, box.y0 - expansion, box.x1 + expansion, box.y1 + expansion};
    std::vector<int> seen;
    for (CellKey cell : cells_for(expanded)) {
        auto bucket = cells_.find(cell);
        if (bucket != cells_.end()) {
            seen.insert(seen.end(), bucket->second.begin(), bucket->second.end());
        }
    }
    std::sort(seen.begin(), seen.end());
    seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
    std::vector<int> result;
    result.reserve(seen.size());
    for (int item_id : seen) {
        if (intersects(expanded, items_.at(item_id))) {
            result.push_back(item_id);
        }
    }
    return result;
}

std::size_t GridBoxIndex::size() const {
    return items_.size();
}

std::size_t GridBoxIndex::cell_count() const {
    return cells_.size();
}

double GridBoxIndex::cell_size() const {
    return cell_size_;
}

std::vector<Match> greedy_assign(
    const std::vector<int>& track_ids,
    const std::vector<Box>& track_boxes,
    const std::vector<int>& track_classes,
    const std::vector<int>& det_classes,
    const std::vector<Box>& det_boxes,
    bool class_aware,
    double iou_threshold,
    double cell_size,
    long long max_cells) {
    if (track_ids.size() != track_boxes.size() || track_ids.size() != track_classes.size()) {
        throw std::invalid_argument("track inputs must have equal length");
    }
    if (det_classes.size() != det_boxes.size()) {
        throw std::invalid_argument("detection inputs must have equal length");
    }
    if (!std::isfinite(iou_threshold) || iou_threshold < 0.0 || iou_threshold > 1.0) {
        throw std::invalid_argument("iou_threshold must be in [0, 1]");
    }
    if (!std::isfinite(cell_size) || cell_size <= 0.0) {
        throw std::invalid_argument("cell_size must be positive and finite");
    }
    if (max_cells < 1) {
        throw std::invalid_argument("max_query_cells must be at least 1");
    }
    const std::size_t track_count = track_ids.size();
    const std::size_t det_count = det_boxes.size();
    if (track_count == 0 || det_count == 0) {
        return {};
    }
    std::unordered_map<int, std::size_t> lookup;
    lookup.reserve(track_count * 2U + 1U);
    lookup.max_load_factor(0.7f);
    for (std::size_t i = 0; i < track_count; ++i) {
        if (lookup.emplace(track_ids[i], i).second == false) {
            throw std::invalid_argument("track ids must be unique");
        }
    }
    auto cell_range = [&](const Box& box, long long& x0, long long& y0, long long& x1, long long& y1) {
        x0 = static_cast<long long>(cell_coordinate(box.x0, cell_size));
        y0 = static_cast<long long>(cell_coordinate(box.y0, cell_size));
        x1 = static_cast<long long>(cell_coordinate(box.x1, cell_size));
        y1 = static_cast<long long>(cell_coordinate(box.y1, cell_size));
        long long width = x1 - x0 + 1;
        long long height = y1 - y0 + 1;
        if (width <= 0 || height <= 0 || width > max_cells || height > max_cells || width * height > max_cells) {
            throw std::length_error("box spans too many index cells");
        }
    };
    std::unordered_map<std::uint64_t, std::vector<int>> cells;
    cells.reserve(track_count * 2U + 1U);
    cells.max_load_factor(0.7f);
    for (std::size_t i = 0; i < track_count; ++i) {
        if (!valid_box(track_boxes[i])) {
            throw std::invalid_argument("box must have finite coordinates and positive area");
        }
        long long x0 = 0;
        long long y0 = 0;
        long long x1 = 0;
        long long y1 = 0;
        cell_range(track_boxes[i], x0, y0, x1, y1);
        for (long long cx = x0; cx <= x1; ++cx) {
            for (long long cy = y0; cy <= y1; ++cy) {
                std::uint64_t key = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(static_cast<int>(cx))) << 32U) |
                                    static_cast<std::uint32_t>(static_cast<int>(cy));
                cells[key].push_back(static_cast<int>(i));
            }
        }
    }
    struct Candidate {
        int track_id;
        int track_index;
        int det_index;
        double iou;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(det_count * 8U);
    std::vector<int> seen(track_count, -1);
    for (std::size_t det_index = 0; det_index < det_count; ++det_index) {
        if (!valid_box(det_boxes[det_index])) {
            throw std::invalid_argument("box must have finite coordinates and positive area");
        }
        const int stamp = static_cast<int>(det_index);
        auto consider = [&](std::size_t track_index) {
            if (seen[track_index] == stamp) {
                return;
            }
            seen[track_index] = stamp;
            if (class_aware && track_classes[track_index] != det_classes[det_index]) {
                return;
            }
            double overlap = box_iou(track_boxes[track_index], det_boxes[det_index]);
            if (overlap >= iou_threshold) {
                candidates.push_back(Candidate{track_ids[track_index], static_cast<int>(track_index), static_cast<int>(det_index), overlap});
            }
        };
        if (iou_threshold <= 0.0) {
            for (std::size_t track_index = 0; track_index < track_count; ++track_index) {
                consider(track_index);
            }
            continue;
        }
        long long x0 = 0;
        long long y0 = 0;
        long long x1 = 0;
        long long y1 = 0;
        cell_range(det_boxes[det_index], x0, y0, x1, y1);
        for (long long cx = x0; cx <= x1; ++cx) {
            for (long long cy = y0; cy <= y1; ++cy) {
                std::uint64_t key = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(static_cast<int>(cx))) << 32U) |
                                    static_cast<std::uint32_t>(static_cast<int>(cy));
                auto bucket = cells.find(key);
                if (bucket == cells.end()) {
                    continue;
                }
                for (int track_index : bucket->second) {
                    consider(static_cast<std::size_t>(track_index));
                }
            }
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (a.iou != b.iou) {
            return a.iou > b.iou;
        }
        if (a.track_id != b.track_id) {
            return a.track_id < b.track_id;
        }
        return a.det_index < b.det_index;
    });
    std::vector<char> matched_tracks(track_count, 0);
    std::vector<char> matched_detections(det_count, 0);
    std::vector<Match> result;
    result.reserve(std::min(track_count, det_count));
    for (const Candidate& candidate : candidates) {
        if (matched_tracks[static_cast<std::size_t>(candidate.track_index)] != 0 || matched_detections[static_cast<std::size_t>(candidate.det_index)] != 0) {
            continue;
        }
        matched_tracks[static_cast<std::size_t>(candidate.track_index)] = 1;
        matched_detections[static_cast<std::size_t>(candidate.det_index)] = 1;
        result.push_back(Match{candidate.track_id, candidate.det_index, candidate.iou});
    }
    return result;
}

}
