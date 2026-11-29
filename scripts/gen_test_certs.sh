#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 2 ]]; then
    echo 'Usage: gen_test_certs.sh [CERT_DIRECTORY] [ecdsa|rsa]' >&2
    exit 2
fi

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
directory=${1:-"$repo_root/configs/certs"}
directory=${directory%/}
key_type=${2:-ecdsa}
openssl_bin=${OPENSSL:-openssl}

case "$key_type" in
    ecdsa) key_args=(-algorithm EC -pkeyopt ec_paramgen_curve:prime256v1) ;;
    rsa) key_args=(-algorithm RSA -pkeyopt rsa_keygen_bits:3072 -quiet) ;;
    *) echo "Unknown TLS test key type $key_type" >&2; exit 2 ;;
esac

reuse_certs() {
    [[ -s "$directory/ca.pem" && -s "$directory/server.pem" &&
       -s "$directory/server.key" && -s "$directory/key-type" ]] || return 1
    if [[ $(< "$directory/key-type") != "$key_type" ]]; then
        echo "Existing certificate key type differs from $key_type in $directory" >&2
        exit 1
    fi
    echo "Reusing fixed TLS test certificates in $directory"
}

if reuse_certs; then
    exit 0
fi

parent=$(dirname -- "$directory")
mkdir -p -- "$parent"
umask 077
staging=$(mktemp -d "$parent/.hykem-certs.XXXXXX")
cleanup() {
    if [[ -d "$staging" ]]; then
        rm -f -- "$staging/ca.key" "$staging/ca.pem" "$staging/server.key" \
            "$staging/server.pem" "$staging/server.csr" "$staging/server.ext" "$staging/key-type"
        rmdir -- "$staging"
    fi
}
trap cleanup EXIT

cat > "$staging/server.ext" <<'EOF'
[req]
distinguished_name=subject

[subject]

[server]
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature
extendedKeyUsage=serverAuth
subjectAltName=DNS:hykem.test
subjectKeyIdentifier=hash
authorityKeyIdentifier=keyid
EOF

"$openssl_bin" genpkey "${key_args[@]}" -out "$staging/ca.key"
"$openssl_bin" req -config "$staging/server.ext" -new -x509 -sha256 -days 3651 -set_serial 1 \
    -key "$staging/ca.key" -subj '/CN=hykem local test CA' -out "$staging/ca.pem" \
    -addext 'basicConstraints=critical,CA:TRUE,pathlen:0' \
    -addext 'keyUsage=critical,keyCertSign,cRLSign'
"$openssl_bin" genpkey "${key_args[@]}" -out "$staging/server.key"
"$openssl_bin" req -config "$staging/server.ext" -new -sha256 -key "$staging/server.key" \
    -subj '/CN=hykem.test' -out "$staging/server.csr"
"$openssl_bin" x509 -req -sha256 -days 3650 -set_serial 2 \
    -in "$staging/server.csr" -CA "$staging/ca.pem" -CAkey "$staging/ca.key" \
    -extfile "$staging/server.ext" -extensions server -out "$staging/server.pem"
"$openssl_bin" verify -purpose sslserver -verify_hostname hykem.test -CAfile "$staging/ca.pem" \
    "$staging/server.pem"
rm -- "$staging/ca.key" "$staging/server.csr" "$staging/server.ext"
printf '%s\n' "$key_type" > "$staging/key-type"

if mv -T -- "$staging" "$directory"; then
    echo "Created fixed TLS test certificates in $directory"
elif ! reuse_certs; then
    echo "Could not install TLS test certificates in $directory" >&2
    exit 1
fi
