// SPDX-License-Identifier: MIT
#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include "xrt/experimental/xrt_elf.h"
#include "xrt/experimental/xrt_ext.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"

namespace npue::npu {

// One hardware context from a full ELF (compose_bert_elf.py) shared by the GEMM streams and
// the attention image, so a layer never switches xclbin contexts (R-0003).
class ElfContext {
    std::mutex mu;
    std::map<std::string, xrt::ext::kernel> kernels;
    std::string current;
    unsigned configures = 0;

public:
    xrt::device device{0u};
    xrt::elf elf;
    xrt::hw_context context;

    explicit ElfContext(const std::string& path) : elf(path), context(device, elf) {}

    xrt::ext::kernel& kernel(const std::string& name) {
        std::lock_guard<std::mutex> lock(mu);
        auto it = kernels.find(name);
        if (it == kernels.end()) it = kernels.emplace(name, xrt::ext::kernel(context, name)).first;
        return it->second;
    }

    // Only on a set change; alternate the two variants so each configure resets the array (F-0159).
    void configure(const std::string& set) {
        {
            std::lock_guard<std::mutex> lock(mu);
            if (current == set) return;
        }
        const auto name = "main:cfg_" + set + (configures % 2 ? "_b" : "_a");
        xrt::run run(kernel(name));
        run.start();
        if (run.wait() != ERT_CMD_STATE_COMPLETED)
            throw std::runtime_error("full ELF configure failed: " + name);
        std::lock_guard<std::mutex> lock(mu);
        ++configures;
        current = set;
    }

    // Another process's context may have run since our last dispatch; its configuration is not ours.
    void invalidate() {
        std::lock_guard<std::mutex> lock(mu);
        current.clear();
    }

    xrt::bo buffer(size_t bytes) { return xrt::ext::bo(device, bytes); }
};

inline std::shared_ptr<ElfContext>& full_elf() {
    static std::shared_ptr<ElfContext> context;
    return context;
}

}  // namespace npue::npu
