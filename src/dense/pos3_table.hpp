// src/dense/pos3_table.hpp - host-only explicit 3D M-RoPE position table with linear continuation.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::dense {

struct Pos3Table {
    std::vector<int32_t> data;
    int64_t end = 0;
    int32_t next = 0;

    void fill(int64_t pos, int32_t rope_delta, int32_t* out) const {
        if (end == 0 || pos < 0) {
            const int32_t p = (int32_t) (pos + rope_delta);
            out[0] = out[1] = out[2] = p;
            return;
        }
        if (pos < end) {
            const int32_t* src = data.data() + (size_t) pos * 3;
            out[0] = src[0];
            out[1] = src[1];
            out[2] = src[2];
            return;
        }
        const int32_t p = (int32_t) (next + (pos - end));
        out[0] = out[1] = out[2] = p;
    }

    bool set(const int32_t* pos3, int n_pos, int at, int32_t next_cursor, int64_t max_context, std::string& err) {
        if (at < 0 || n_pos < 0 || max_context < 0 || at > max_context - n_pos || (n_pos > 0 && pos3 == nullptr)) {
            err = "explicit positions past the context";
            return false;
        }
        if (data.size() < (size_t) max_context * 3) data.resize((size_t) max_context * 3, 0);
        if (at > end) {
            const int32_t base = end == 0 ? 0 : next;
            for (int64_t p = end; p < at; ++p) {
                const int32_t v = (int32_t) (base + (p - end));
                int32_t* dst = data.data() + (size_t) p * 3;
                dst[0] = dst[1] = dst[2] = v;
            }
        }
        if (n_pos > 0) std::memcpy(data.data() + (size_t) at * 3, pos3, (size_t) n_pos * 3 * sizeof(int32_t));
        end = at + n_pos;
        next = next_cursor;
        return true;
    }

    void clear() {
        end = 0;
        next = 0;
    }

    void get_state(int64_t& e, int32_t& n) const {
        e = end;
        n = next;
    }

    void restore_state(int64_t e, int32_t n) {
        if (e < 0) e = 0;
        if (e > (int64_t) (data.size() / 3)) e = (int64_t) (data.size() / 3);
        end = e;
        next = n;
    }
};

}  // namespace basalt::dense
