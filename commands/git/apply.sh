#!/bin/sh
# Applies molecule's WASI portability patches to a libgit2 v1.9.1 source tree.
# Usage: apply.sh <libgit2-source-dir>. Idempotent: each patch checks its marker.
set -eu
L=${1:?usage: apply.sh <libgit2-source-dir>}
HERE=$(cd "$(dirname "$0")" && pwd)
PROCESS_PATCH="$HERE/patches/wasi-process.c"
SOCKET_PATCH="$HERE/patches/wasi-socket.c"

# 1. No passwd database on WASI: get_passwd_home reports "unavailable", so
#    libgit2 falls back to $HOME as it already does when the lookup fails.
if ! grep -q "molecule-wasi" "$L/src/libgit2/sysdir.c"; then
  perl -0pi -e 's/# include <pwd.h>/# ifndef __wasi__ \/* molecule-wasi *\/\n#  include <pwd.h>\n# endif/' "$L/src/libgit2/sysdir.c"
  perl -0pi -e 's/(static int get_passwd_home\(git_str \*out, uid_t uid\)\n\{\n)/$1#ifdef __wasi__\n\tGIT_UNUSED(out);\n\tGIT_UNUSED(uid);\n\tgit_error_set(GIT_ERROR_OS, "no passwd database on WASI");\n\treturn -1;\n#else\n/' "$L/src/libgit2/sysdir.c"
  perl -0pi -e 's/(out:\n\tgit__free\(buf\);\n\treturn error;\n)(\})/$1#endif\n$2/' "$L/src/libgit2/sysdir.c"
fi

# 2. POLLPRI is absent from wasi-libc; it only widens socket error polling.
if ! grep -q "molecule-wasi" "$L/src/libgit2/streams/socket.c"; then
  perl -0pi -e 's/(#include "streams\/socket.h"\n)/$1\n#ifndef POLLPRI \/* molecule-wasi *\/\n# define POLLPRI 0\n#endif\n/' "$L/src/libgit2/streams/socket.c"
fi

# 3. No processes on WASI: the unix process API is replaced by a stub that
#    reports "unsupported" (used only by SSH-exec and credential helpers).
#    The stub is copied into the libgit2 tree so the include stays relative.
if ! grep -q "molecule-wasi" "$L/src/util/unix/process.c"; then
  cp "$PROCESS_PATCH" "$L/src/util/wasi-process.c"
  { printf '#ifdef __wasi__ /* molecule-wasi */\n# include "../wasi-process.c"\n#else\n'; cat "$L/src/util/unix/process.c"; printf '#endif\n'; } > "$L/src/util/unix/process.c.molecule"
  mv "$L/src/util/unix/process.c.molecule" "$L/src/util/unix/process.c"
fi

# 4. Compile out the entire builtin socket stream on WASI, not just its
# constructor: otherwise reachable helpers can still import wasi:sockets.
if ! grep -q "molecule-wasi-socket" "$L/src/libgit2/streams/socket.c"; then
  cp "$SOCKET_PATCH" "$L/src/libgit2/streams/wasi-socket.c"
  { printf '#ifdef __wasi__ /* molecule-wasi-socket */\n# include "wasi-socket.c"\n#else\n'; cat "$L/src/libgit2/streams/socket.c"; printf '\n#endif\n'; } > "$L/src/libgit2/streams/socket.c.molecule"
  mv "$L/src/libgit2/streams/socket.c.molecule" "$L/src/libgit2/streams/socket.c"
fi

# Preserve an explicit no-tags fetch option; upstream clone otherwise forces all tags.
if ! grep -q 'molecule-preserve-tag-option' "$L/src/libgit2/clone.c"; then
  perl -0pi -e 's/if \(!options\.fetch_opts\.depth\)/if (!options.fetch_opts.depth \&\& options.fetch_opts.download_tags == GIT_REMOTE_DOWNLOAD_TAGS_UNSPECIFIED) \/* molecule-preserve-tag-option *\//' "$L/src/libgit2/clone.c"
fi

grep -c "molecule-wasi" "$L/src/libgit2/sysdir.c" "$L/src/libgit2/streams/socket.c" "$L/src/util/unix/process.c"
