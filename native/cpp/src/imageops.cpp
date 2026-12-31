#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace {

constexpr double kLumaR = 0.299;
constexpr double kLumaG = 0.587;
constexpr double kLumaB = 0.114;
constexpr int kHistogramBins = 1 << 18;

struct DisjointSet {
    std::vector<int> parent;
    DisjointSet() : parent(1, 0) {}
    int add() {
        int label = static_cast<int>(parent.size());
        parent.push_back(label);
        return label;
    }
    int find(int value) {
        int root = value;
        while (parent[static_cast<std::size_t>(root)] != root) {
            root = parent[static_cast<std::size_t>(root)];
        }
        while (parent[static_cast<std::size_t>(value)] != root) {
            int next = parent[static_cast<std::size_t>(value)];
            parent[static_cast<std::size_t>(value)] = root;
            value = next;
        }
        return root;
    }
    void unite(int first, int second) {
        int a = find(first);
        int b = find(second);
        if (a == b) {
            return;
        }
        if (a < b) {
            parent[static_cast<std::size_t>(b)] = a;
        } else {
            parent[static_cast<std::size_t>(a)] = b;
        }
    }
};

double histogram_quantile(const std::vector<std::uint32_t>& histogram, double low, double high, double total, double quantile) {
    if (total <= 0.0) {
        return 0.0;
    }
    const double target = quantile * (total - 1.0);
    const std::size_t bins = histogram.size();
    double cumulative = 0.0;
    for (std::size_t index = 0; index < bins; ++index) {
        double count = static_cast<double>(histogram[index]);
        if (cumulative + count > target) {
            double fraction = count > 0.0 ? (target - cumulative) / count : 0.0;
            double position = (static_cast<double>(index) + fraction) / static_cast<double>(bins - 1);
            return low + position * (high - low);
        }
        cumulative += count;
    }
    return high;
}

inline std::size_t histogram_index(double value, double low, double high) {
    double normalized = (value - low) / (high - low);
    if (!std::isfinite(normalized) || normalized < 0.0) {
        normalized = 0.0;
    }
    if (normalized > 1.0) {
        normalized = 1.0;
    }
    std::size_t bin = static_cast<std::size_t>(normalized * static_cast<double>(kHistogramBins - 1));
    if (bin >= static_cast<std::size_t>(kHistogramBins)) {
        bin = static_cast<std::size_t>(kHistogramBins - 1);
    }
    return bin;
}

int connected_components_impl(
    const unsigned char* binary,
    int width,
    int height,
    const float* probability,
    std::int32_t** out_labels,
    std::int32_t** out_stats,
    double** out_scores,
    int* out_count) {
    if (binary == nullptr || width <= 0 || height <= 0 || out_stats == nullptr || out_scores == nullptr || out_count == nullptr) {
        return 1;
    }
    const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (pixels > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        return 4;
    }
    std::vector<std::int32_t> provisional(pixels, 0);
    int next_label = 1;
    DisjointSet sets;
    for (int y = 0; y < height; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
        for (int x = 0; x < width; ++x) {
            const std::size_t index = row + static_cast<std::size_t>(x);
            if (binary[index] == 0) {
                continue;
            }
            int left = 0;
            int up = 0;
            if (x > 0) {
                left = provisional[index - 1U];
            }
            if (y > 0) {
                up = provisional[index - static_cast<std::size_t>(width)];
            }
            if (left == 0 && up == 0) {
                provisional[index] = sets.add();
                next_label = static_cast<int>(sets.parent.size());
            } else if (left != 0 && up == 0) {
                provisional[index] = left;
            } else if (left == 0 && up != 0) {
                provisional[index] = up;
            } else {
                provisional[index] = std::min(left, up);
                sets.unite(left, up);
            }
        }
    }
    std::vector<int> root_to_final(static_cast<std::size_t>(next_label), 0);
    int component_count = 0;
    for (std::size_t index = 0; index < pixels; ++index) {
        if (provisional[index] == 0) {
            continue;
        }
        int root = sets.find(provisional[index]);
        if (root_to_final[static_cast<std::size_t>(root)] == 0) {
            ++component_count;
            root_to_final[static_cast<std::size_t>(root)] = component_count;
        }
        provisional[index] = root_to_final[static_cast<std::size_t>(root)];
    }
    std::vector<std::int32_t> stats(static_cast<std::size_t>(component_count) * 7U, 0);
    std::vector<double> score_sum(static_cast<std::size_t>(component_count) + 1U, 0.0);
    for (int component = 0; component < component_count; ++component) {
        std::int32_t* entry = stats.data() + static_cast<std::size_t>(component) * 7U;
        entry[0] = component + 1;
        entry[1] = width;
        entry[2] = height;
        entry[3] = -1;
        entry[4] = -1;
        entry[5] = 0;
        entry[6] = 0;
    }
    for (int y = 0; y < height; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
        for (int x = 0; x < width; ++x) {
            const std::size_t index = row + static_cast<std::size_t>(x);
            const int label = provisional[index];
            if (label == 0) {
                continue;
            }
            std::int32_t* entry = stats.data() + static_cast<std::size_t>(label - 1) * 7U;
            if (x < entry[1]) {
                entry[1] = x;
            }
            if (y < entry[2]) {
                entry[2] = y;
            }
            if (x > entry[3]) {
                entry[3] = x;
            }
            if (y > entry[4]) {
                entry[4] = y;
            }
            entry[5] += 1;
            if (probability != nullptr) {
                score_sum[static_cast<std::size_t>(label)] += static_cast<double>(probability[index]);
            }
        }
    }
    for (int component = 0; component < component_count; ++component) {
        std::int32_t* entry = stats.data() + static_cast<std::size_t>(component) * 7U;
        entry[3] += 1;
        entry[4] += 1;
        entry[6] = entry[3] - entry[1];
        double mean = entry[5] > 0 ? score_sum[static_cast<std::size_t>(component) + 1U] / static_cast<double>(entry[5]) : 0.0;
        score_sum[static_cast<std::size_t>(component)] = mean;
    }
    auto* labels_out = out_labels != nullptr ? static_cast<std::int32_t*>(std::malloc(pixels * sizeof(std::int32_t))) : nullptr;
    auto* stats_out = stats.empty() ? nullptr : static_cast<std::int32_t*>(std::malloc(stats.size() * sizeof(std::int32_t)));
    auto* scores_out = component_count > 0 ? static_cast<double*>(std::malloc(static_cast<std::size_t>(component_count) * sizeof(double))) : nullptr;
    if ((out_labels != nullptr && labels_out == nullptr) || (!stats.empty() && stats_out == nullptr) || (component_count > 0 && scores_out == nullptr)) {
        std::free(labels_out);
        std::free(stats_out);
        std::free(scores_out);
        return 6;
    }
    if (labels_out != nullptr) {
        std::memcpy(labels_out, provisional.data(), pixels * sizeof(std::int32_t));
    }
    if (stats_out != nullptr) {
        std::memcpy(stats_out, stats.data(), stats.size() * sizeof(std::int32_t));
    }
    if (component_count > 0) {
        std::memcpy(scores_out, score_sum.data(), static_cast<std::size_t>(component_count) * sizeof(double));
    }
    if (out_labels != nullptr) {
        *out_labels = labels_out;
    }
    *out_stats = stats_out;
    *out_scores = scores_out;
    *out_count = component_count;
    return 0;
}

}

extern "C" {

int skerry6_component_stats(
    const unsigned char* binary,
    int width,
    int height,
    const float* probability,
    std::int32_t** out_labels,
    std::int32_t** out_stats,
    double** out_scores,
    int* out_count) {
    if (out_labels != nullptr) {
        *out_labels = nullptr;
    }
    if (out_stats != nullptr) {
        *out_stats = nullptr;
    }
    if (out_scores != nullptr) {
        *out_scores = nullptr;
    }
    if (out_count != nullptr) {
        *out_count = 0;
    }
    try {
        return connected_components_impl(binary, width, height, probability, out_labels, out_stats, out_scores, out_count);
    } catch (const std::bad_alloc&) {
        return 6;
    } catch (...) {
        return 5;
    }
}

int skerry6_rle_encode(const unsigned char* values, long long length, std::int32_t** out_counts, int* out_count) {
    if (out_counts != nullptr) {
        *out_counts = nullptr;
    }
    if (out_count != nullptr) {
        *out_count = 0;
    }
    if (out_counts == nullptr || out_count == nullptr || length <= 0 || values == nullptr) {
        return 1;
    }
    try {
        std::vector<std::int32_t> counts;
        counts.reserve(64);
        unsigned char current = 0;
        std::int32_t run = 0;
        for (long long index = 0; index < length; ++index) {
            unsigned char value = values[index] != 0 ? 1U : 0U;
            if (value == current) {
                ++run;
            } else {
                counts.push_back(run);
                current = value;
                run = 1;
            }
        }
        counts.push_back(run);
        auto* data = static_cast<std::int32_t*>(std::malloc(counts.size() * sizeof(std::int32_t)));
        if (data == nullptr) {
            return 6;
        }
        std::memcpy(data, counts.data(), counts.size() * sizeof(std::int32_t));
        *out_counts = data;
        *out_count = static_cast<int>(counts.size());
        return 0;
    } catch (const std::bad_alloc&) {
        return 6;
    } catch (...) {
        return 5;
    }
}

int skerry6_quality_metrics(const unsigned char* rgb, int width, int height, double* out, int out_size) {
    if (out == nullptr || out_size < 16) {
        return 1;
    }
    if (width <= 0 || height <= 0 || rgb == nullptr) {
        return 1;
    }
    try {
        const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        std::unique_ptr<float[]> gray(new float[pixels]);
        static thread_local std::vector<std::uint32_t> luma_histogram(kHistogramBins, 0);
        static thread_local std::vector<std::uint32_t> residual_histogram(kHistogramBins, 0);
        static thread_local std::vector<std::uint32_t> mad_histogram(kHistogramBins, 0);
        std::fill(luma_histogram.begin(), luma_histogram.end(), 0);
        std::fill(residual_histogram.begin(), residual_histogram.end(), 0);
        std::fill(mad_histogram.begin(), mad_histogram.end(), 0);
        double sum_luma = 0.0;
        double sum_luma_sq = 0.0;
        double sum_r = 0.0;
        double sum_g = 0.0;
        double sum_b = 0.0;
        std::size_t dark_count = 0;
        std::size_t bright_count = 0;
        for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
            const std::size_t offset = pixel * 3U;
            double r = static_cast<double>(rgb[offset]);
            double g = static_cast<double>(rgb[offset + 1U]);
            double b = static_cast<double>(rgb[offset + 2U]);
            sum_r += r;
            sum_g += g;
            sum_b += b;
            double luma = kLumaR * r + kLumaG * g + kLumaB * b;
            gray[pixel] = static_cast<float>(luma);
            sum_luma += luma;
            sum_luma_sq += luma * luma;
            if (luma <= 5.0) {
                ++dark_count;
            }
            if (luma >= 250.0) {
                ++bright_count;
            }
            luma_histogram[histogram_index(luma, 0.0, 255.0)] += 1;
        }
        int rows = std::min(4, height);
        int cols = std::min(4, width);
        std::vector<int> row_cell(static_cast<std::size_t>(height), 0);
        std::vector<int> col_cell(static_cast<std::size_t>(width), 0);
        for (int r = 0; r < rows; ++r) {
            int y0 = (height * r) / rows;
            int y1 = std::min(height, std::max(y0 + 1, (height * (r + 1)) / rows));
            for (int y = y0; y < y1; ++y) {
                row_cell[static_cast<std::size_t>(y)] = r;
            }
        }
        for (int c = 0; c < cols; ++c) {
            int x0 = (width * c) / cols;
            int x1 = std::min(width, std::max(x0 + 1, (width * (c + 1)) / cols));
            for (int x = x0; x < x1; ++x) {
                col_cell[static_cast<std::size_t>(x)] = c;
            }
        }
        std::vector<double> cell_sums(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols), 0.0);
        std::vector<double> cell_counts(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols), 0.0);
        double laplacian_sum = 0.0;
        double laplacian_sq_sum = 0.0;
        double laplacian_count = 0.0;
        double gx_sq = 0.0;
        double gy_sq = 0.0;
        double h_boundary_sum = 0.0;
        double h_boundary_count = 0.0;
        double h_interior_sum = 0.0;
        double h_interior_count = 0.0;
        double v_boundary_sum = 0.0;
        double v_boundary_count = 0.0;
        double v_interior_sum = 0.0;
        double v_interior_count = 0.0;
        const bool has_laplacian = height >= 3 && width >= 3;
        for (int y = 0; y < height; ++y) {
            const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
            const int cell_row = row_cell[static_cast<std::size_t>(y)];
            for (int x = 0; x < width; ++x) {
                const std::size_t index = row + static_cast<std::size_t>(x);
                const double center = static_cast<double>(gray[index]);
                const std::size_t cell = static_cast<std::size_t>(cell_row) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(col_cell[static_cast<std::size_t>(x)]);
                cell_sums[cell] += center;
                cell_counts[cell] += 1.0;
                if (has_laplacian && y >= 1 && y < height - 1 && x >= 1 && x < width - 1) {
                    const double up = static_cast<double>(gray[index - static_cast<std::size_t>(width)]);
                    const double down = static_cast<double>(gray[index + static_cast<std::size_t>(width)]);
                    const double left = static_cast<double>(gray[index - 1U]);
                    const double right = static_cast<double>(gray[index + 1U]);
                    double lap = 4.0 * center - up - down - left - right;
                    laplacian_sum += lap;
                    laplacian_sq_sum += lap * lap;
                    laplacian_count += 1.0;
                    double residual = center - (up + down + left + right) * 0.25;
                    residual_histogram[histogram_index(residual, -255.0, 255.0)] += 1;
                }
                if (x < width - 1) {
                    double diff = static_cast<double>(gray[index + 1U]) - center;
                    gx_sq += diff * diff;
                    double absolute = std::fabs(diff);
                    if (x >= 7 && (x - 7) % 8 == 0) {
                        h_boundary_sum += absolute;
                        h_boundary_count += 1.0;
                    } else {
                        h_interior_sum += absolute;
                        h_interior_count += 1.0;
                    }
                }
                if (y < height - 1) {
                    double diff = static_cast<double>(gray[index + static_cast<std::size_t>(width)]) - center;
                    gy_sq += diff * diff;
                    double absolute = std::fabs(diff);
                    if (y >= 7 && (y - 7) % 8 == 0) {
                        v_boundary_sum += absolute;
                        v_boundary_count += 1.0;
                    } else {
                        v_interior_sum += absolute;
                        v_interior_count += 1.0;
                    }
                }
            }
        }
        const double count = static_cast<double>(pixels);
        const double mean_luma = sum_luma / count;
        double variance = sum_luma_sq / count - mean_luma * mean_luma;
        if (variance < 0.0) {
            variance = 0.0;
        }
        const double std_luma = std::sqrt(variance);
        const double p05 = histogram_quantile(luma_histogram, 0.0, 255.0, count, 0.05);
        const double p50 = histogram_quantile(luma_histogram, 0.0, 255.0, count, 0.5);
        const double p95 = histogram_quantile(luma_histogram, 0.0, 255.0, count, 0.95);
        double laplacian_variance = 0.0;
        if (laplacian_count > 0.0) {
            double mean_lap = laplacian_sum / laplacian_count;
            laplacian_variance = laplacian_sq_sum / laplacian_count - mean_lap * mean_lap;
            if (laplacian_variance < 0.0) {
                laplacian_variance = 0.0;
            }
        }
        double gx_energy = 0.0;
        double gy_energy = 0.0;
        if (height >= 2 && width >= 2) {
            gx_energy = gx_sq / (static_cast<double>(height) * static_cast<double>(width - 1));
            gy_energy = gy_sq / (static_cast<double>(height - 1) * static_cast<double>(width));
        }
        const double tenengrad = gx_energy + gy_energy;
        double anisotropy = 0.0;
        if (tenengrad > 1e-12) {
            anisotropy = std::fabs(gx_energy - gy_energy) / tenengrad;
        }
        double noise_sigma = 0.0;
        if (has_laplacian) {
            const double interior_total = static_cast<double>(height - 2) * static_cast<double>(width - 2);
            double residual_median = histogram_quantile(residual_histogram, -255.0, 255.0, interior_total, 0.5);
            for (int y = 1; y < height - 1; ++y) {
                const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
                for (int x = 1; x < width - 1; ++x) {
                    const std::size_t index = row + static_cast<std::size_t>(x);
                    double center = static_cast<double>(gray[index]);
                    double neighbors = (static_cast<double>(gray[index - static_cast<std::size_t>(width)]) + static_cast<double>(gray[index + static_cast<std::size_t>(width)]) + static_cast<double>(gray[index - 1U]) + static_cast<double>(gray[index + 1U])) * 0.25;
                    double deviation = std::fabs(center - neighbors - residual_median);
                    mad_histogram[histogram_index(deviation, 0.0, 510.0)] += 1;
                }
            }
            double mad = histogram_quantile(mad_histogram, 0.0, 510.0, interior_total, 0.5);
            noise_sigma = 1.4826 * mad;
        }
        double blockiness = 0.0;
        if (height >= 16 && width >= 16) {
            double boundary_total = h_boundary_count + v_boundary_count;
            double interior_total = h_interior_count + v_interior_count;
            if (boundary_total > 0.0 && interior_total > 0.0) {
                double boundary_mean = (h_boundary_sum + v_boundary_sum) / boundary_total;
                double interior_mean = (h_interior_sum + v_interior_sum) / interior_total;
                if (boundary_mean > 1e-9) {
                    blockiness = std::max(0.0, (boundary_mean - interior_mean) / boundary_mean);
                }
            }
        }
        double illumination_range = 0.0;
        {
            double low_mean = std::numeric_limits<double>::infinity();
            double high_mean = -std::numeric_limits<double>::infinity();
            for (std::size_t cell = 0; cell < cell_sums.size(); ++cell) {
                if (cell_counts[cell] > 0.0) {
                    double mean = cell_sums[cell] / cell_counts[cell];
                    low_mean = std::min(low_mean, mean);
                    high_mean = std::max(high_mean, mean);
                }
            }
            if (std::isfinite(low_mean) && std::isfinite(high_mean)) {
                illumination_range = high_mean - low_mean;
            }
        }
        out[0] = mean_luma;
        out[1] = std_luma;
        out[2] = p05;
        out[3] = p50;
        out[4] = p95;
        out[5] = static_cast<double>(dark_count) / count;
        out[6] = static_cast<double>(bright_count) / count;
        out[7] = laplacian_variance;
        out[8] = tenengrad;
        out[9] = anisotropy;
        out[10] = noise_sigma;
        out[11] = blockiness;
        out[12] = illumination_range;
        out[13] = sum_r / count;
        out[14] = sum_g / count;
        out[15] = sum_b / count;
        return 0;
    } catch (const std::bad_alloc&) {
        return 6;
    } catch (...) {
        return 5;
    }
}

int skerry6_surface_probability(const unsigned char* rgb, int width, int height, int window, double sensitivity, float* out, int out_size) {
    if (rgb == nullptr || out == nullptr || width <= 0 || height <= 0) {
        return 1;
    }
    if (window < 3 || window % 2 == 0) {
        return 1;
    }
    const long long required = static_cast<long long>(width) * static_cast<long long>(height);
    if (static_cast<long long>(out_size) < required) {
        return 1;
    }
    const long long padded_width_ll = static_cast<long long>(width) + static_cast<long long>(window) - 1LL;
    const long long padded_height_ll = static_cast<long long>(height) + static_cast<long long>(window) - 1LL;
    if (padded_width_ll > static_cast<long long>(std::numeric_limits<int>::max()) || padded_height_ll > static_cast<long long>(std::numeric_limits<int>::max())) {
        return 1;
    }
    if (!std::isfinite(sensitivity)) {
        return 1;
    }
    try {
        const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        if (width < 3 || height < 3) {
            std::memset(out, 0, pixels * sizeof(float));
            return 0;
        }
        const int radius = window / 2;
        const int padded_width = static_cast<int>(padded_width_ll);
        const int padded_height = static_cast<int>(padded_height_ll);
        const std::size_t padded_pixels = static_cast<std::size_t>(padded_width) * static_cast<std::size_t>(padded_height);
        std::unique_ptr<double[]> padded(new double[padded_pixels]);
        for (int py = 0; py < padded_height; ++py) {
            int sy = py - radius;
            if (sy < 0) {
                sy = -sy;
            }
            if (sy >= height) {
                sy = 2 * (height - 1) - sy;
            }
            if (sy < 0) {
                sy = 0;
            }
            if (sy >= height) {
                sy = height - 1;
            }
            const std::size_t padded_row = static_cast<std::size_t>(py) * static_cast<std::size_t>(padded_width);
            for (int px = 0; px < padded_width; ++px) {
                int sx = px - radius;
                if (sx < 0) {
                    sx = -sx;
                }
                if (sx >= width) {
                    sx = 2 * (width - 1) - sx;
                }
                if (sx < 0) {
                    sx = 0;
                }
                if (sx >= width) {
                    sx = width - 1;
                }
                const std::size_t source = (static_cast<std::size_t>(sy) * static_cast<std::size_t>(width) + static_cast<std::size_t>(sx)) * 3U;
                padded[padded_row + static_cast<std::size_t>(px)] = kLumaR * static_cast<double>(rgb[source]) + kLumaG * static_cast<double>(rgb[source + 1U]) + kLumaB * static_cast<double>(rgb[source + 2U]);
            }
        }
        const std::size_t integral_width = static_cast<std::size_t>(padded_width) + 1U;
        const std::size_t integral_height = static_cast<std::size_t>(padded_height) + 1U;
        const std::size_t integral_pixels = integral_width * integral_height;
        std::unique_ptr<double[]> integral(new double[integral_pixels]);
        std::unique_ptr<double[]> integral_sq(new double[integral_pixels]);
        std::memset(integral.get(), 0, integral_width * sizeof(double));
        std::memset(integral_sq.get(), 0, integral_width * sizeof(double));
        for (int py = 0; py < padded_height; ++py) {
            double row_sum = 0.0;
            double row_sq_sum = 0.0;
            const std::size_t padded_row = static_cast<std::size_t>(py) * static_cast<std::size_t>(padded_width);
            const std::size_t current_row = static_cast<std::size_t>(py + 1) * integral_width;
            const std::size_t previous_row = static_cast<std::size_t>(py) * integral_width;
            integral[current_row] = 0.0;
            integral_sq[current_row] = 0.0;
            for (int px = 0; px < padded_width; ++px) {
                double value = padded[padded_row + static_cast<std::size_t>(px)];
                row_sum += value;
                row_sq_sum += value * value;
                const std::size_t index = current_row + static_cast<std::size_t>(px + 1);
                integral[index] = integral[previous_row + static_cast<std::size_t>(px + 1)] + row_sum;
                integral_sq[index] = integral_sq[previous_row + static_cast<std::size_t>(px + 1)] + row_sq_sum;
            }
        }
        const double area = static_cast<double>(window) * static_cast<double>(window);
        for (int y = 0; y < height; ++y) {
            const std::size_t source_row = static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
            const std::size_t top = static_cast<std::size_t>(y) * integral_width;
            const std::size_t bottom = static_cast<std::size_t>(y + window) * integral_width;
            for (int x = 0; x < width; ++x) {
                const std::size_t left_index = static_cast<std::size_t>(x);
                const std::size_t right_index = static_cast<std::size_t>(x + window);
                double total = integral[bottom + right_index] - integral[top + right_index] - integral[bottom + left_index] + integral[top + left_index];
                double total_sq = integral_sq[bottom + right_index] - integral_sq[top + right_index] - integral_sq[bottom + left_index] + integral_sq[top + left_index];
                double local_mean = total / area;
                double local_square_mean = total_sq / area;
                double local_variance = local_square_mean - local_mean * local_mean;
                if (local_variance < 0.0) {
                    local_variance = 0.0;
                }
                double local_std = std::sqrt(local_variance);
                const std::size_t source = (source_row + static_cast<std::size_t>(x)) * 3U;
                double gray = kLumaR * static_cast<double>(rgb[source]) + kLumaG * static_cast<double>(rgb[source + 1U]) + kLumaB * static_cast<double>(rgb[source + 2U]);
                double dark_ridge = local_mean - gray;
                if (dark_ridge < 0.0) {
                    dark_ridge = 0.0;
                }
                double probability = 0.0;
                if (dark_ridge > 6.0) {
                    double response = dark_ridge / (local_std + 4.0);
                    probability = 1.0 / (1.0 + std::exp(-sensitivity * (response - 1.0)));
                }
                if (probability < 0.0) {
                    probability = 0.0;
                }
                if (probability > 1.0) {
                    probability = 1.0;
                }
                out[source_row + static_cast<std::size_t>(x)] = static_cast<float>(probability);
            }
        }
        return 0;
    } catch (const std::bad_alloc&) {
        return 6;
    } catch (...) {
        return 5;
    }
}

}
