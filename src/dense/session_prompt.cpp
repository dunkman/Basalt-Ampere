// src/dense/session_prompt.cpp - a dense session's prompt: its chunks, an image's encoding and its rows.
#include "input_rows.hpp"
#include "session_internal.hpp"

namespace basalt::dense {

Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens == 0) return {};
    const core::OnDevice on(m_.dev);   // the read may run on a worker thread (beside other sessions' windows)
    if (r.n_tokens < 0 || r.pos < 0 || r.pos > m_.o.max_context - r.n_tokens) return fail(m_.o.arch + ": the prompt passes the context");
    if (Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    if (Result s = settle(r.pos); !s.ok()) return s;
    cells_valid_ = std::min(cells_valid_, r.pos);
    invalidate_hidden_from(r.pos);
    int completed = 0;
    const auto progress = [&](int n) {
        completed = std::max(completed, n);
        if (r.progress) r.progress(n);
    };
    if (m_.split && !drafter_) {   // the layer split: the chunks pipelined over the two cards
        std::string err;
        if (!split_read(m_, st_, r.tokens, r.n_tokens, r.pos, progress, r.stop, err)) return fail(err);
        if (cells_valid_ == r.pos) cells_valid_ += completed;
        return {};
    }
    if (m_.prompt_split && pos3_.end == 0) {   // explicit M-RoPE positions use forward_chunk's pos3 table
        std::string err;
        if (prompt_split_read(*m_.prompt_split, m_, st_, r.tokens, r.n_tokens, r.pos, progress, r.stop, err)) {
            if (cells_valid_ == r.pos) cells_valid_ += completed;
            return {};
        }
        if (!err.empty()) return fail(err);
    }
    // the chunks run on the model's prompt stream (the lowest priority: decode windows of other sessions may run beside
    // them), after whatever the session queued; the session's own stream waits for them
    const cudaStream_t ps = m_.pre_stream;
    cudaEventRecord(m_.pre_in, st_.stream);
    cudaStreamWaitEvent(ps, m_.pre_in, 0);
    struct OnPrompt {
        SessionState& st;
        Model& m;
        cudaStream_t own, ps;
        ~OnPrompt() {
            cudaEventRecord(m.pre_out, ps);
            cudaStreamWaitEvent(own, m.pre_out, 0);
            st.stream = own;
        }
    } on_prompt{st_, m_, st_.stream, ps};
    st_.stream = ps;
    std::vector<int32_t> pos3;
    if (std::string e; !m_.ensure_chunk(e)) return fail(e);   // sets m_.chunk
    for (int at = 0; at < r.n_tokens;) {
        // the canonical chunk grid: a chunk ends at the next multiple of the chunk of the absolute position, or at the end of
        // the read, so a prompt's chunks are the same however its reads are cut (a resumed read, a batch admission's)
        const int64_t p = r.pos + at;
        const int n = (int) std::min<int64_t>(m_.chunk - p % m_.chunk, r.n_tokens - at);
        pos3.resize((size_t) n * 3);
        for (int t = 0; t < n; ++t) pos3_.fill(p + t, st_.rope_delta, pos3.data() + (size_t) t * 3);
        std::string err;
        if (!forward_chunk(m_, st_, r.tokens + at, nullptr, n, p, pos3.data(), err, r.beside)) return fail(err);
        if (cudaStreamSynchronize(st_.stream) != cudaSuccess) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
        if (cells_valid_ == p) cells_valid_ += n;
        at += n;
        if (r.progress) r.progress(at);
        if (at < r.n_tokens && r.stop && r.stop()) break;
    }
    return {};
}

Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    if (!m_.encoder) return {Status::NotImplemented, m_.o.arch + ": started without --vision"};
    vision::Image img;
    std::vector<uint8_t> alpha;
    std::string err;
    if (!vision::decode_image(data, bytes, img, err, vision::kMaxImagePixels, &alpha)) return fail(err);
    vision::over_white(img, alpha);
    const vision::Geometry geo;
    const vision::Size sz = vision::fit_size(img.w, img.h, geo);
    std::vector<float> planar, patches;
    vision::normalize_planar(vision::to_canvas(img, sz), planar);
    vision::patchify(planar, sz, geo, patches);
    if (Result r = encode_patches(patches, sz.w, sz.h, rows); !r.ok()) return r;
    n_rows = (int) (rows.size() / (size_t) g_.n_embd);
    grid = {sz.w / (geo.patch * geo.merge), sz.h / (geo.patch * geo.merge), sz.w, sz.h};
    return {};
}

Result Session::encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) {
    if (!m_.encoder) return {Status::NotImplemented, m_.o.arch + ": started without --vision"};
    std::string err;
    if (!m_.vision_attach((w / 16) * (h / 16) / 4, err)) return fail(err);
    if (!m_.encoder->encode(patches, vision::Size{w, h}, rows)) return fail("the vision encoder failed: " + m_.encoder->last_error());
    return {};
}

Result Session::set_input_rows(const float* rows, int n_rows, int at) {
    std::string err;
    if (!float32_to_bf16_rows(rows, n_rows, at, m_.w.n_input_rows, g_.n_embd, m_.w.input_rows, err))
        return fail(m_.o.arch + ": " + err);
    return {};
}

Result Session::set_hidden_capture(bool on, int& capacity) {
    capacity = 0;
    if (!on) {
        if (h_hidden_) {
            if (st_.stream) cudaStreamSynchronize(st_.stream);
            cudaFreeHost(h_hidden_);
            h_hidden_ = nullptr;
        }
        hidden_pos_.clear();
        if (own_hid_) {
            drop_graphs(st_);   // captured graphs bake st_.hid's address
            if (st_.hid == own_hid_) st_.hid = nullptr;
            cudaFree(own_hid_);
            own_hid_ = nullptr;
        }
        return {};
    }
    if (!h_hidden_) {
        const size_t H = (size_t) g_.n_embd;
        if (cudaHostAlloc((void**) &h_hidden_, kHiddenKept * H * sizeof(float), cudaHostAllocPortable) != cudaSuccess) {
            h_hidden_ = nullptr;
            return fail(m_.o.arch + ": out of page-locked memory for hidden rows");
        }
        if (!st_.hid && cudaMalloc((void**) &own_hid_, (size_t) kWindow * H * sizeof(float)) != cudaSuccess) {
            cudaFreeHost(h_hidden_);
            h_hidden_ = nullptr;
            own_hid_ = nullptr;
            return fail(m_.o.arch + ": out of device memory for hidden rows");
        }
        if (!st_.hid) {
            drop_graphs(st_);   // re-capture solo graphs so they write b.xn to own_hid_
            st_.hid = own_hid_;
        }
    }
    hidden_pos_.assign(kHiddenKept, -1);
    capacity = kHiddenKept;
    return {};
}

// Copies go out on the window's stream ahead of its picks: whoever receives the picks has the rows.
void Session::invalidate_hidden_from(int64_t pos) {
    if (!h_hidden_) return;
    for (int64_t& p : hidden_pos_)
        if (p >= pos) p = -1;
}

void Session::keep_hidden(int64_t pos, int T, cudaStream_t s) {
    if (!h_hidden_ || !st_.hid) return;
    const size_t H = (size_t) g_.n_embd;
    for (int t = 0; t < T;) {
        const int at = (int) ((pos + t) % kHiddenKept);
        const int n = std::min(T - t, kHiddenKept - at);
        const bool ok = cudaMemcpyAsync(h_hidden_ + (size_t) at * H, st_.hid + (size_t) t * H,
                                        (size_t) n * H * sizeof(float), cudaMemcpyDeviceToHost, s) == cudaSuccess;
        for (int i = 0; i < n; ++i) hidden_pos_[(size_t) (at + i)] = ok ? pos + t + i : -1;
        t += n;
    }
}

void Session::keep_hidden_path(int64_t pos, const int* path, int L, cudaStream_t s) {
    if (!h_hidden_ || !st_.hid || path == nullptr || L <= 0) return;
    const size_t H = (size_t) g_.n_embd;
    for (int k = 0; k < L; ++k) {
        const int at = (int) ((pos + k) % kHiddenKept);
        const bool ok = cudaMemcpyAsync(h_hidden_ + (size_t) at * H, st_.hid + (size_t) path[k] * H,
                                        H * sizeof(float), cudaMemcpyDeviceToHost, s) == cudaSuccess;
        hidden_pos_[(size_t) at] = ok ? pos + k : -1;
    }
    cudaStreamSynchronize(s);
}

Result Session::read_hidden_rows(int64_t pos, int n_rows, float* out) {
    if (!h_hidden_ || out == nullptr || pos < 0 || n_rows < 1 || n_rows > kHiddenKept)
        return fail(m_.o.arch + ": no such hidden rows");
    const size_t H = (size_t) g_.n_embd;
    for (int i = 0; i < n_rows; ++i) {
        const size_t at = (size_t) ((pos + i) % kHiddenKept);
        if (hidden_pos_[at] != pos + i)
            return fail(m_.o.arch + ": the hidden row of position " + std::to_string(pos + i) + " is not kept");
        std::memcpy(out + (size_t) i * H, h_hidden_ + at * H, H * sizeof(float));
    }
    return {};
}

Result Session::set_pos3(const int32_t* pos3, int n_pos, int at, int32_t next_cursor) {
    if (m_.split) return fail(m_.o.arch + ": explicit positions are not supported on a layer split");
    std::string err;
    if (!pos3_.set(pos3, n_pos, at, next_cursor, m_.o.max_context, err))
        return fail(m_.o.arch + ": " + err);
    return {};
}

void Session::clear_pos3() { pos3_.clear(); }
void Session::get_pos3_state(int64_t& end, int32_t& next) const { pos3_.get_state(end, next); }
void Session::restore_pos3_state(int64_t end, int32_t next) { pos3_.restore_state(end, next); }

Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid image_grid,
                                   const model::PrefillCallbacks&) {
    if (n_rows == 0) return {};
    if (n_rows < 0 || pos < 0 || pos > m_.o.max_context - n_rows) return fail(m_.o.arch + ": the image passes the context");
    if (Result b = kv_back(pos + n_rows); !b.ok()) return b;
    if (Result s = settle(pos); !s.ok()) return s;
    cells_valid_ = std::min(cells_valid_, pos);
    invalidate_hidden_from(pos);
    // one grid of merged rows: row j at (t, h, w) = (p, p + j / nx, p + j % nx), the text after it at p + max(nx, ny)
    const int64_t p = pos + st_.rope_delta;
    const int nx = image_grid.nx > 0 ? image_grid.nx : 0, ny = image_grid.ny > 0 ? image_grid.ny : 0;
    const bool grid = nx > 0 && ny > 0 && (int64_t) nx * ny == n_rows;
    std::vector<int32_t> pos3;
    if (std::string e; !m_.ensure_chunk(e)) return fail(e);   // sets m_.chunk
    for (int at = 0; at < n_rows;) {
        const int n = std::min(m_.chunk, n_rows - at);
        pos3.resize((size_t) n * 3);
        for (int t = 0; t < n; ++t) {
            const int j = at + t;
            pos3[(size_t) t * 3] = (int32_t) (grid ? p : p + j);
            pos3[(size_t) t * 3 + 1] = (int32_t) (grid ? p + j / nx : p + j);
            pos3[(size_t) t * 3 + 2] = (int32_t) (grid ? p + j % nx : p + j);
        }
        std::string err;
        if (!forward_chunk(m_, st_, nullptr, rows + (size_t) at * g_.n_embd, n, pos + at, pos3.data(), err)) return fail(err);
        if (cudaStreamSynchronize(st_.stream) != cudaSuccess) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
        if (cells_valid_ == pos + at) cells_valid_ += n;
        at += n;
    }
    if (grid) st_.rope_delta += std::max(nx, ny) - n_rows;
    return {};
}

size_t Session::running_bytes() const {
    size_t ng = (size_t) m_.n_gdn;
    for (const Model* c = m_.split_model; c != nullptr; c = c->split_model) ng += (size_t) c->n_gdn;
    return kHeadBytes + ng * st_.gdn_floats * 4 + (drafter_ ? (size_t) g_.n_embd * 4 : 0) +
           (block_ ? st_.dk.size() * 2 * block_ring_bytes() : 0);
}

}  // namespace basalt::dense
