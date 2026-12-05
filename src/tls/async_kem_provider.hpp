#pragma once

#include "hykem/tls_bio.hpp"

#include <openssl/provider.h>

namespace hykem::tls_detail {

inline constexpr char provider_name[] = "hykem_async";

struct AsyncProvider {
    TlsKemSubmit submit;
    std::function<void(std::size_t)> notify;
    std::size_t connection = 0;
    std::size_t submissions = 0;
    bool aborting = false;
};

int provider_init(const OSSL_CORE_HANDLE*, const OSSL_DISPATCH*, const OSSL_DISPATCH**, void**);

}  // namespace hykem::tls_detail
