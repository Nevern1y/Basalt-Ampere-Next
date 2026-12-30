// Create large logical test packs without writing gigabytes of padding on Windows.
#pragma once
#include "basalt/platform/file.hpp"
#include <filesystem>
#include <span>
#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#include <io.h>
#include <winioctl.h>
#endif

namespace basalt::test {
inline std::string utf8(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return {text.begin(), text.end()};
}

inline bool write_sparse(const std::filesystem::path& path, std::span<const char> prefix, uint64_t size) {
    if (size < prefix.size()) return false;
    std::FILE* f = platform::open_file_utf8(utf8(path), "wb");
    if (!f) return false;
#if defined(_WIN32)
    HANDLE file = reinterpret_cast<HANDLE>(_get_osfhandle(platform::file_fd(f)));
    DWORD bytes = 0;
    if (!DeviceIoControl(file, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &bytes, nullptr)) {
        std::fclose(f);
        return false;
    }
#endif
    const auto written = std::fwrite(prefix.data(), 1, prefix.size(), f);
    if (std::fclose(f) || written != prefix.size()) return false;
    std::error_code ec;
    std::filesystem::resize_file(path, size, ec);
    return !ec;
}
}  // namespace basalt::test
