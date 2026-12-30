#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

revision="$(git rev-parse HEAD)"
test "$revision" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"

version=4.2.2
archive="mpfr-$version.tar.xz"
fingerprint=A534BE3F83E241D918280AEB5831D11A0D4DB02A
archive_sha256=b67ba0383ef7e8a8563734e2e889ef5ec3c3b898a01d00fa0a6869ad81c6ce01
work="$PWD/build/m7-mpfr"
prefix="$work/install"
source_dir="$work/source/mpfr-$version"
build_dir="$work/build"
keyring="$work/gnupg"
compiler="${CC:-gcc}"
jobs="${M7_MPFR_JOBS:-8}"

for utility in curl gpg sha256sum tar make awk pkg-config timeout; do
  command -v "$utility" >/dev/null
done
command -v "$compiler" >/dev/null
mkdir -p "$work/downloads" "$work/source" "$build_dir" "$keyring"
chmod 700 "$keyring"
printf 'REVISION=%s MPFR_VERSION=%s PREFIX=%s\n' "$revision" "$version" "$prefix"

url="https://www.mpfr.org/mpfr-$version"
curl --proto '=https' --tlsv1.2 --fail --location --show-error --silent \
  --retry 3 "$url/$archive" --output "$work/downloads/$archive"
curl --proto '=https' --tlsv1.2 --fail --location --show-error --silent \
  --retry 3 "$url/$archive.asc" --output "$work/downloads/$archive.asc"
printf '%s  %s\n' "$archive_sha256" "$work/downloads/$archive" | sha256sum --check

timeout 90s gpg --batch --homedir "$keyring" \
  --keyserver hkps://keyserver.ubuntu.com --recv-keys "$fingerprint"
actual_fingerprint="$(gpg --batch --homedir "$keyring" --with-colons \
  --fingerprint "$fingerprint" | awk -F: '$1 == "fpr" { print $10; exit }')"
test "$actual_fingerprint" = "$fingerprint"
gpg --batch --homedir "$keyring" --status-fd 1 --verify \
  "$work/downloads/$archive.asc" "$work/downloads/$archive" \
  > "$work/signature.log" 2>&1 || {
  cat "$work/signature.log"
  exit 1
}
awk -v expected="$fingerprint" '
  $1 == "[GNUPG:]" && $2 == "VALIDSIG" &&
    ($3 == expected || $NF == expected) { found = 1 }
  END { exit !found }
' "$work/signature.log"
grep '\[GNUPG:\] VALIDSIG' "$work/signature.log"
printf 'SIGNATURE_FINGERPRINT=%s VERIFIED=YES\n' "$actual_fingerprint"

if test ! -f "$source_dir/configure"; then
  tar -xf "$work/downloads/$archive" -C "$work/source"
fi
if test ! -f "$build_dir/config.status"; then
  (
    cd "$build_dir"
    CC="$compiler" CFLAGS=-O2 "$source_dir/configure" \
      --prefix="$prefix" --libdir="$prefix/lib" \
      > "$work/configure.log" 2>&1
  ) || { tail -n 80 "$work/configure.log"; exit 1; }
fi
make -C "$build_dir" --jobs "$jobs" > "$work/build.log" 2>&1 || {
  tail -n 80 "$work/build.log"
  exit 1
}
make -C "$build_dir" --jobs "$jobs" check > "$work/check.log" 2>&1 || {
  tail -n 80 "$work/check.log"
  exit 1
}
tail -n 18 "$work/check.log"
make -C "$build_dir" install > "$work/install.log" 2>&1 || {
  tail -n 80 "$work/install.log"
  exit 1
}

test -f "$prefix/include/mpfr.h"
test -f "$prefix/lib/libmpfr.so"
cat > "$work/version.c" <<'C'
#include <stdio.h>
#include <string.h>
#include <mpfr.h>
int main(void) {
  const char *runtime = mpfr_get_version();
  printf("MPFR_HEADER=%s MPFR_RUNTIME=%s\n", MPFR_VERSION_STRING, runtime);
  return strcmp(MPFR_VERSION_STRING, runtime) == 0 ? 0 : 1;
}
C
"$compiler" -I"$prefix/include" "$work/version.c" \
  "$prefix/lib/libmpfr.so" -Wl,-rpath,"$prefix/lib" -lgmp \
  -o "$work/version"
"$work/version"
printf 'MPFR_LICENSE_FILES\n'
sha256sum "$source_dir/COPYING" "$source_dir/COPYING.LESSER"
printf 'MPFR_ARCHIVE_SHA256\n'
sha256sum "$work/downloads/$archive"
printf 'GMP_VERSION=' 
pkg-config --modversion gmp
printf 'COMPILER_VERSION=' 
"$compiler" -dumpfullversion
test -z "$(git status --porcelain)"
printf 'GIT_STATUS=CLEAN MPFR_PREPARED=YES PREFIX=%s\n' "$prefix"
