// Copyright (c) OpenMMLab. All rights reserved.
//
// Per-request epoch for block-diffusion drafters. `Observe` runs on the
// scheduler thread during BatchOp::kSetup; `ResetIfNew` runs on the executor
// thread and zeroes the drafter's committed context length when a new request
// is observed. This is the shared contract that replaces per-method
// context-reset heuristics.
#pragma once

#include <atomic>
#include <cstdint>

#include <cuda_runtime.h>

#include "src/turbomind/core/buffer.h"
#include "src/turbomind/engine/batch.h"
#include "src/turbomind/engine/request.h"

namespace turbomind {

class RequestEpoch {
public:
    template<class Env>
    void Observe(BatchOp op, Env& env)
    {
        if (op != BatchOp::kSetup) {
            return;
        }
        Buffer_<Sequence*> requests = env.at("requests").buffer();
        if (requests.size() == 0) {
            return;
        }
        const uint64_t id = requests[0]->req->unique_id;
        if (!have_id_ || id != id_) {
            id_      = id;
            have_id_ = true;
            epoch_.fetch_add(1, std::memory_order_release);
        }
    }

    void ResetIfNew(int* ctx_len, cudaStream_t stream)
    {
        const int epoch = epoch_.load(std::memory_order_acquire);
        if (epoch != local_epoch_) {
            local_epoch_ = epoch;
            cudaMemsetAsync(ctx_len, 0, sizeof(int), stream);
        }
    }

private:
    std::atomic<int> epoch_{0};
    int              local_epoch_{0};
    uint64_t         id_{0};
    bool             have_id_{false};
};

}  // namespace turbomind
