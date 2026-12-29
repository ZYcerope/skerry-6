#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace skerry6 {

struct Box {
    double x0;
    double y0;
    double x1;
    double y1;
};

struct Match {
    int track_id;
    int det_index;
    double iou;
};

bool valid_box(const Box& box);
double box_iou(const Box& a, const Box& b);

class GridBoxIndex {
public:
    GridBoxIndex(double cell_size, long long max_cells);
    void add(int item_id, const Box& box);
    void remove(int item_id);
    std::vector<int> query(const Box& box, double expansion) const;
    std::size_t size() const;
    std::size_t cell_count() const;
    double cell_size() const;

private:
    using CellKey = std::uint64_t;

    CellKey key(int cx, int cy) const;
    std::vector<CellKey> cells_for(const Box& box) const;

    double cell_size_;
    long long max_cells_;
    std::unordered_map<int, Box> items_;
    std::unordered_map<int, std::vector<CellKey>> item_cells_;
    std::unordered_map<CellKey, std::vector<int>> cells_;
};

std::vector<Match> greedy_assign(
    const std::vector<int>& track_ids,
    const std::vector<Box>& track_boxes,
    const std::vector<int>& track_classes,
    const std::vector<int>& det_classes,
    const std::vector<Box>& det_boxes,
    bool class_aware,
    double iou_threshold,
    double cell_size,
    long long max_cells);

}
