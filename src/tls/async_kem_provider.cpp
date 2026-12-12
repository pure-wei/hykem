#include "async_kem_provider.hpp"

#include <openssl/async.h>
#include <openssl/core_dispatch.h>
#include <openssl/core_names.h>
#include <openssl/params.h>

#include <atomic>
#include <cstring>
#include <new>

namespace hykem::tls_detail {
namespace {

struct Key { Group group; Bytes public_share; };
struct Encapsulate { AsyncProvider* provider; const Key* key = nullptr; };

template<Group group>
void* key_new(void*) { return new(std::nothrow) Key{group, {}}; }
void key_free(void* key) { delete static_cast<Key*>(key); }

int key_has(const void* vkey, int selection) {
    const auto& key = *static_cast<const Key*>(vkey);
    if (selection & OSSL_KEYMGMT_SELECT_PRIVATE_KEY) return 0;
    return !(selection & OSSL_KEYMGMT_SELECT_PUBLIC_KEY) || key.public_share.size() == spec(key.group).client_share_bytes;
}

int key_set(void* vkey, const OSSL_PARAM params[]) {
    auto& key = *static_cast<Key*>(vkey);
    const auto* p = OSSL_PARAM_locate_const(params, OSSL_PKEY_PARAM_ENCODED_PUBLIC_KEY);
    if (!p) return 1;
    if (!p->data || p->data_type != OSSL_PARAM_OCTET_STRING ||
        p->data_size != spec(key.group).client_share_bytes) return 0;
    const auto* first = static_cast<const unsigned char*>(p->data);
    try { key.public_share.assign(first, first + p->data_size); } catch (...) { return 0; }
    return 1;
}

const OSSL_PARAM* key_settable(void*) {
    static const OSSL_PARAM params[] = {OSSL_PARAM_octet_string(OSSL_PKEY_PARAM_ENCODED_PUBLIC_KEY, nullptr, 0),
                                        OSSL_PARAM_END};
    return params;
}

int key_get(void* vkey, OSSL_PARAM params[]) {
    auto& key = *static_cast<Key*>(vkey);
    const auto& dimensions = spec(key.group);
    auto* p = OSSL_PARAM_locate(params, OSSL_PKEY_PARAM_BITS);
    if (p && !OSSL_PARAM_set_int(p,static_cast<int>(8 * dimensions.ecdhe_secret_bytes))) return 0;
    p = OSSL_PARAM_locate(params, OSSL_PKEY_PARAM_SECURITY_BITS);
    if (p && !OSSL_PARAM_set_int(p,static_cast<int>(4 * dimensions.ecdhe_secret_bytes))) return 0;
    p = OSSL_PARAM_locate(params, OSSL_PKEY_PARAM_MAX_SIZE);
    if (p && !OSSL_PARAM_set_int(p,static_cast<int>(dimensions.server_share_bytes))) return 0;
    p = OSSL_PARAM_locate(params, OSSL_PKEY_PARAM_GROUP_NAME);
    if (p && !OSSL_PARAM_set_utf8_string(p,dimensions.name.data())) return 0;
    p = OSSL_PARAM_locate(params, OSSL_PKEY_PARAM_ENCODED_PUBLIC_KEY);
    if (p && !OSSL_PARAM_set_octet_string(p,key.public_share.data(),key.public_share.size())) return 0;
    return 1;
}

const OSSL_PARAM* key_gettable(void*) {
    static const OSSL_PARAM params[] = {
        OSSL_PARAM_int(OSSL_PKEY_PARAM_BITS,nullptr),
        OSSL_PARAM_int(OSSL_PKEY_PARAM_SECURITY_BITS,nullptr),
        OSSL_PARAM_int(OSSL_PKEY_PARAM_MAX_SIZE,nullptr),
        OSSL_PARAM_utf8_string(OSSL_PKEY_PARAM_GROUP_NAME,nullptr,0),
        OSSL_PARAM_octet_string(OSSL_PKEY_PARAM_ENCODED_PUBLIC_KEY,nullptr,0), OSSL_PARAM_END
    };
    return params;
}

template<Group group>
int gen_set(void*, const OSSL_PARAM params[]) {
    if (!params) return 1;
    const auto* p = OSSL_PARAM_locate_const(params,OSSL_PKEY_PARAM_GROUP_NAME);
    if (!p) return 1;
    const char* name = nullptr;
    // OpenSSL 4.1's built-in TLS-GROUP has an empty internal name.
    return OSSL_PARAM_get_utf8_string_ptr(p,&name) && name && (*name == '\0' || spec(group).name == name);
}

template<Group group>
void* gen_init(void* provider, int selection, const OSSL_PARAM params[]) {
    if ((selection & OSSL_KEYMGMT_SELECT_KEYPAIR) || !gen_set<group>(provider,params)) return nullptr;
    // libssl requests a parameters-only key, then sets the client wire share.
    return provider;
}

template<Group group>
void* gen(void*, OSSL_CALLBACK*, void*) { return key_new<group>(nullptr); }
void gen_cleanup(void*) {}

const OSSL_PARAM* gen_settable(void*, void*) {
    static const OSSL_PARAM params[] = {OSSL_PARAM_utf8_string(OSSL_PKEY_PARAM_GROUP_NAME,nullptr,0), OSSL_PARAM_END};
    return params;
}

template<Group group>
const char* key_operation(int) { return spec(group).name.data(); }

void* kem_new(void* instance) {
    return new(std::nothrow) Encapsulate{static_cast<AsyncProvider*>(instance)};
}
void kem_free(void* ctx) { delete static_cast<Encapsulate*>(ctx); }

template<Group group>
int kem_init(void* context, void* vkey, const OSSL_PARAM*) {
    const auto* key = static_cast<const Key*>(vkey);
    if (!key || key->group != group || !key_has(vkey,OSSL_KEYMGMT_SELECT_PUBLIC_KEY)) return 0;
    static_cast<Encapsulate*>(context)->key = key;
    return 1;
}

int encapsulate(void* context, unsigned char* ct, std::size_t* ct_bytes,
                unsigned char* ss, std::size_t* ss_bytes) {
    auto& op = *static_cast<Encapsulate*>(context);
    if (!op.key || !ct_bytes || !ss_bytes) return 0;
    const auto& dimensions = spec(op.key->group);
    if (!ct && !ss) {
        *ct_bytes = dimensions.server_share_bytes;
        *ss_bytes = dimensions.shared_secret_bytes;
        return 1;
    }
    if (!ct || !ss || *ct_bytes < dimensions.server_share_bytes || *ss_bytes < dimensions.shared_secret_bytes ||
        !ASYNC_get_current_job() || op.provider->aborting || !op.provider->submit) return 0;
    try {
        struct Pending {
            std::optional<TlsKemResult> result;
            std::atomic<bool> ready{false};
        };
        auto pending = std::make_shared<Pending>();
        op.provider->submit(op.key->public_share,
            [pending, notify = op.provider->notify, id = op.provider->connection](std::optional<TlsKemResult> result) {
                pending->result = std::move(result);
                pending->ready.store(true, std::memory_order_release);
                notify(id);
            });
        ++op.provider->submissions;
        while (!pending->ready.load(std::memory_order_acquire)) {
            if (op.provider->aborting || !ASYNC_pause_job()) return 0;
        }
        if (op.provider->aborting || !pending->result ||
            pending->result->share.size()!=dimensions.server_share_bytes ||
            pending->result->shared_secret.size()!=dimensions.shared_secret_bytes) return 0;
        std::memcpy(ct,pending->result->share.data(),dimensions.server_share_bytes);
        // This is the raw RFC 10024 secret. libssl runs the TLS key schedule
        // and the pending response wipes its private copy on destruction.
        std::memcpy(ss,pending->result->shared_secret.data(),dimensions.shared_secret_bytes);
        *ct_bytes = dimensions.server_share_bytes;
        *ss_bytes = dimensions.shared_secret_bytes;
        return 1;
    } catch (...) { return 0; }
}

// The matching PKMGMT and KEM are offered only in the dedicated server
// library context; the default provider supplies the original TLS-GROUP.
#define ENTRY(code, fn) {code, reinterpret_cast<void(*)()>(fn)}
template<Group group>
const OSSL_DISPATCH key_methods[] = {
    ENTRY(OSSL_FUNC_KEYMGMT_NEW,key_new<group>), ENTRY(OSSL_FUNC_KEYMGMT_FREE,key_free),
    ENTRY(OSSL_FUNC_KEYMGMT_HAS,key_has), ENTRY(OSSL_FUNC_KEYMGMT_SET_PARAMS,key_set),
    ENTRY(OSSL_FUNC_KEYMGMT_SETTABLE_PARAMS,key_settable), ENTRY(OSSL_FUNC_KEYMGMT_GET_PARAMS,key_get),
    ENTRY(OSSL_FUNC_KEYMGMT_GETTABLE_PARAMS,key_gettable), ENTRY(OSSL_FUNC_KEYMGMT_GEN_INIT,gen_init<group>),
    ENTRY(OSSL_FUNC_KEYMGMT_GEN_SET_PARAMS,gen_set<group>), ENTRY(OSSL_FUNC_KEYMGMT_GEN_SETTABLE_PARAMS,gen_settable),
    ENTRY(OSSL_FUNC_KEYMGMT_GEN,gen<group>), ENTRY(OSSL_FUNC_KEYMGMT_GEN_CLEANUP,gen_cleanup),
    ENTRY(OSSL_FUNC_KEYMGMT_QUERY_OPERATION_NAME,key_operation<group>), {0,nullptr}
};
// EVP 4.1 requires symmetric dispatch entries even for a public-key-only
// server. This provider imports no private key and rejects decapsulation.
int decap_init(void*, void*, const OSSL_PARAM*) { return 0; }
int decap(void*, unsigned char*, std::size_t*, const unsigned char*, std::size_t) { return 0; }

template<Group group>
const OSSL_DISPATCH kem_methods[] = {
    ENTRY(OSSL_FUNC_KEM_NEWCTX,kem_new), ENTRY(OSSL_FUNC_KEM_FREECTX,kem_free),
    ENTRY(OSSL_FUNC_KEM_ENCAPSULATE_INIT,kem_init<group>), ENTRY(OSSL_FUNC_KEM_ENCAPSULATE,encapsulate),
    ENTRY(OSSL_FUNC_KEM_DECAPSULATE_INIT,decap_init), ENTRY(OSSL_FUNC_KEM_DECAPSULATE,decap), {0,nullptr}
};
template<Group group>
OSSL_ALGORITHM group_algorithm(const OSSL_DISPATCH* methods) {
    return {spec(group).name.data(), "provider=hykem_async", methods, nullptr};
}

const OSSL_ALGORITHM key_algs[] = {
    group_algorithm<Group::x25519_mlkem768>(key_methods<Group::x25519_mlkem768>),
    group_algorithm<Group::p256_mlkem768>(key_methods<Group::p256_mlkem768>),
    group_algorithm<Group::p384_mlkem1024>(key_methods<Group::p384_mlkem1024>),
    {nullptr,nullptr,nullptr,nullptr},
};
const OSSL_ALGORITHM kem_algs[] = {
    group_algorithm<Group::x25519_mlkem768>(kem_methods<Group::x25519_mlkem768>),
    group_algorithm<Group::p256_mlkem768>(kem_methods<Group::p256_mlkem768>),
    group_algorithm<Group::p384_mlkem1024>(kem_methods<Group::p384_mlkem1024>),
    {nullptr,nullptr,nullptr,nullptr},
};

const OSSL_ALGORITHM* query(void*, int operation, int* no_cache) {
    *no_cache = 0;
    if (operation == OSSL_OP_KEYMGMT) return key_algs;
    if (operation == OSSL_OP_KEM) return kem_algs;
    return nullptr;
}

void teardown(void* ctx) { delete static_cast<AsyncProvider*>(ctx); }
const OSSL_DISPATCH methods[] = {ENTRY(OSSL_FUNC_PROVIDER_QUERY_OPERATION,query),
                                 ENTRY(OSSL_FUNC_PROVIDER_TEARDOWN,teardown),{0,nullptr}};
#undef ENTRY

}  // namespace

int provider_init(const OSSL_CORE_HANDLE*, const OSSL_DISPATCH*, const OSSL_DISPATCH** out, void** ctx) {
    *ctx = new(std::nothrow) AsyncProvider;
    *out = methods;
    return *ctx ? 1 : 0;
}

}  // namespace hykem::tls_detail
