import { getArguments, getEnvironment, initialCwd } from 'wasi:cli/environment@0.2.12';
import { exitWithCode } from 'wasi:cli/exit@0.2.12';
import { getStdin } from 'wasi:cli/stdin@0.2.12';
import { getStdout } from 'wasi:cli/stdout@0.2.12';
import { getStderr } from 'wasi:cli/stderr@0.2.12';
import { subscribeDuration, now as monotonicNow } from 'wasi:clocks/monotonic-clock@0.2.12';
import { getDirectories } from 'wasi:filesystem/preopens@0.2.12';
import { list as hostListTools, invoke as hostInvokeTool, invokeBatch as hostInvokeBatch } from 'molecule:tools/call@0.1.0';
import * as acorn from 'acorn';
import { transform as sucraseTransform } from 'sucrase';

const PRETTY_JSON_THRESHOLD = 1024;
const READ_CHUNK_SIZE = 65536;
const MAX_READ_FILE_BYTES = 16 * 1024 * 1024;

function formatJsonOutput(value) {
  if (typeof value === 'string') return value;
  const compact = JSON.stringify(value);
  if (compact === undefined) return '';
  return compact.length <= PRETTY_JSON_THRESHOLD
    ? JSON.stringify(value, null, 2)
    : compact;
}

const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

class ExitSignal {
  constructor(code) {
    this.code = code | 0;
  }
}

// ---------------------------------------------------------------------------
// Low-level WASI I/O helpers (always acquired at runtime, never at Wizer init)
// ---------------------------------------------------------------------------

function writeStream(stream, data) {
  const bytes =
    typeof data === 'string'
      ? textEncoder.encode(data)
      : data instanceof Uint8Array
        ? data
        : new Uint8Array(data);
  // WASI blocking-write-and-flush permits at most 4096 bytes per call.
  for (let offset = 0; offset < bytes.length; offset += 4096) {
    const slice = bytes.subarray(offset, Math.min(offset + 4096, bytes.length));
    stream.blockingWriteAndFlush(slice);
  }
}

function formatBytes(bytes) {
  const value = typeof bytes === 'bigint' ? bytes : BigInt(Math.floor(bytes));
  if (value >= 1024n * 1024n) {
    const mib = Number(value) / (1024 * 1024);
    return `${value} bytes (${Number.isInteger(mib) ? mib : mib.toFixed(1)} MiB)`;
  }
  if (value >= 1024n) {
    const kib = Number(value) / 1024;
    return `${value} bytes (${Number.isInteger(kib) ? kib : kib.toFixed(1)} KiB)`;
  }
  return `${value} bytes`;
}

function createFileTooLargeError(target, size, maxBytes, { exact = true } = {}) {
  const sizeBig = typeof size === 'bigint' ? size : BigInt(Math.floor(size));
  const sizeDesc = exact
    ? formatBytes(sizeBig)
    : `more than ${formatBytes(maxBytes)} (at least ${formatBytes(sizeBig)})`;
  const err = new RangeError(
    `ERR_FS_FILE_TOO_LARGE: cannot read entire '${target}' into memory (${sizeDesc} exceeds the ${formatBytes(maxBytes)} whole-file cap). Use a bounded range read (fs.openSync + fs.readSync + fs.closeSync) or inspect/stream the file outside fs.readFile.`,
  );
  err.code = 'ERR_FS_FILE_TOO_LARGE';
  err.path = target;
  err.size = sizeBig <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(sizeBig) : sizeBig;
  err.maxBytes = maxBytes;
  return err;
}

function concatChunks(chunks, total) {
  if (chunks.length === 0) return new Uint8Array(0);
  if (chunks.length === 1) return chunks[0];
  const out = new Uint8Array(total);
  let pos = 0;
  for (let i = 0; i < chunks.length; i++) {
    out.set(chunks[i], pos);
    pos += chunks[i].length;
    chunks[i] = null;
  }
  return out;
}

function getStatSize(fileDesc) {
  if (typeof fileDesc?.stat !== 'function') return undefined;
  try {
    const st = fileDesc.stat();
    if (!st || (st.type !== undefined && st.type !== 'regular-file')) return undefined;
    if (typeof st.size === 'bigint') {
      return st.size >= 0n ? st.size : undefined;
    }
    if (typeof st.size === 'number' && Number.isFinite(st.size) && st.size >= 0) {
      return BigInt(Math.floor(st.size));
    }
  } catch {
    // Fall back to the streaming byte cap when stat is unavailable.
  }
  return undefined;
}

function readAllStdin(maxBytes = MAX_READ_FILE_BYTES) {
  const stdin = getStdin();
  const chunks = [];
  let total = 0;
  for (;;) {
    try {
      const requestLen = total < maxBytes ? Math.min(READ_CHUNK_SIZE, maxBytes - total + 1) : 1;
      const chunk = stdin.blockingRead(BigInt(requestLen));
      if (chunk.length === 0) break;
      const nextTotal = total + chunk.length;
      if (nextTotal > maxBytes) {
        throw createFileTooLargeError('<stdin>', nextTotal, maxBytes, { exact: false });
      }
      chunks.push(chunk);
      total = nextTotal;
    } catch (err) {
      if (err?.code === 'ERR_FS_FILE_TOO_LARGE') throw err;
      const payload = err?.payload;
      if (payload === 'closed' || payload?.tag === 'closed') break;
      throw err;
    }
  }
  return concatChunks(chunks, total);
}

function sleepSyncMs(ms) {
  const clamped = Math.max(0, Math.floor(Number(ms) || 0));
  if (clamped === 0) return;
  const pollable = subscribeDuration(BigInt(clamped) * 1_000_000n);
  pollable.block();
}

// ---------------------------------------------------------------------------
// POSIX path implementation (node:path)
// ---------------------------------------------------------------------------

function normalizePath(p) {
  if (!p) return '.';
  const isAbs = p.startsWith('/');
  const trailingSlash = p.endsWith('/') && p.length > 1;
  const parts = p.split('/');
  const stack = [];
  for (const part of parts) {
    if (!part || part === '.') continue;
    if (part === '..') {
      if (stack.length > 0 && stack[stack.length - 1] !== '..') {
        stack.pop();
      } else if (!isAbs) {
        stack.push('..');
      }
    } else {
      stack.push(part);
    }
  }
  let res = (isAbs ? '/' : '') + stack.join('/');
  if (!res) res = isAbs ? '/' : '.';
  else if (trailingSlash && !res.endsWith('/')) res += '/';
  return res;
}

function joinPath(...segments) {
  const filtered = segments.filter((s) => typeof s === 'string' && s.length > 0);
  if (filtered.length === 0) return '.';
  return normalizePath(filtered.join('/'));
}

function isAbsolutePath(p) {
  return typeof p === 'string' && p.startsWith('/');
}

function dirnamePath(p) {
  if (!p) return '.';
  let trimmed = p.replace(/\/+$/, '');
  if (!trimmed) return p.startsWith('/') ? '/' : '.';
  const idx = trimmed.lastIndexOf('/');
  if (idx < 0) return '.';
  if (idx === 0) return '/';
  return trimmed.slice(0, idx);
}

function basenamePath(p, ext) {
  if (!p) return '';
  const trimmed = p.replace(/\/+$/, '');
  const idx = trimmed.lastIndexOf('/');
  let base = idx >= 0 ? trimmed.slice(idx + 1) : trimmed;
  if (ext && base.endsWith(ext) && base.length > ext.length) {
    base = base.slice(0, base.length - ext.length);
  }
  return base;
}

function extnamePath(p) {
  const base = basenamePath(p);
  const idx = base.lastIndexOf('.');
  if (idx <= 0) return '';
  return base.slice(idx);
}

function relativePath(from, to) {
  const a = normalizePath(from).split('/').filter(Boolean);
  const b = normalizePath(to).split('/').filter(Boolean);
  let i = 0;
  while (i < a.length && i < b.length && a[i] === b[i]) i++;
  const up = Array(a.length - i).fill('..');
  const down = b.slice(i);
  return [...up, ...down].join('/') || '.';
}

function createPathModule(getCwd) {
  const resolve = (...segments) => {
    let acc = '';
    for (let i = segments.length - 1; i >= 0; i--) {
      const seg = segments[i];
      if (!seg) continue;
      acc = acc ? `${seg}/${acc}` : seg;
      if (seg.startsWith('/')) break;
    }
    if (!acc.startsWith('/')) {
      acc = `${getCwd()}/${acc}`;
    }
    const norm = normalizePath(acc);
    return norm.length > 1 && norm.endsWith('/') ? norm.slice(0, -1) : norm;
  };
  const mod = {
    sep: '/',
    delimiter: ':',
    normalize: normalizePath,
    join: joinPath,
    resolve,
    isAbsolute: isAbsolutePath,
    dirname: dirnamePath,
    basename: basenamePath,
    extname: extnamePath,
    relative: (from, to) => relativePath(resolve(from), resolve(to)),
    parse: (p) => {
      const dir = dirnamePath(p);
      const base = basenamePath(p);
      const ext = extnamePath(base);
      const name = ext ? base.slice(0, -ext.length) : base;
      return { root: p.startsWith('/') ? '/' : '', dir, base, ext, name };
    },
  };
  mod.posix = mod;
  mod.default = mod;
  return mod;
}

// ---------------------------------------------------------------------------
// WASI Filesystem VFS (node:fs + node:fs/promises)
// ---------------------------------------------------------------------------

const FS_CONSTANTS = {
  O_RDONLY: 0,
  O_WRONLY: 1,
  O_RDWR: 2,
  O_CREAT: 64,
  O_EXCL: 128,
  O_TRUNC: 512,
  O_APPEND: 1024,
  F_OK: 0,
  R_OK: 4,
  W_OK: 2,
  X_OK: 1,
};

function mapWasiFsError(err, op, path) {
  const raw = typeof err?.payload === 'string' ? err.payload : String(err?.message ?? err);
  const codeMap = {
    'no-entry': ['ENOENT', -2],
    exist: ['EEXIST', -17],
    'is-directory': ['EISDIR', -21],
    'not-directory': ['ENOTDIR', -20],
    'not-empty': ['ENOTEMPTY', -39],
    access: ['EACCES', -13],
    'not-permitted': ['EPERM', -1],
    'read-only': ['EROFS', -30],
    invalid: ['EINVAL', -22],
    'bad-descriptor': ['EBADF', -9],
    'cross-device': ['EXDEV', -18],
  };
  const [code, errno] = codeMap[raw] ?? ['EIO', -5];
  const e = new Error(`${code}: ${raw}, ${op} '${path}'`);
  e.code = code;
  e.errno = errno;
  e.syscall = op;
  e.path = path;
  return e;
}

function createFsModules(getCwd, pathMod) {
  const rawDirs = getDirectories();
  const preopens = rawDirs.map(([desc, rawName]) => {
    const cleaned = rawName === '.' ? '.' : normalizePath(rawName).replace(/\/+$/, '') || '/';
    return { desc, prefix: cleaned };
  });
  const dotPreopen = preopens.find((p) => p.prefix === '.');
  const absPreopens = preopens
    .filter((p) => p.prefix.startsWith('/'))
    .sort((a, b) => b.prefix.length - a.prefix.length);

  function resolvePreopen(rawPath) {
    if (typeof rawPath !== 'string') {
      throw Object.assign(new TypeError('path must be a string'), { code: 'ERR_INVALID_ARG_TYPE' });
    }
    if (!rawPath.startsWith('/')) {
      const rel = normalizePath(rawPath).replace(/^\/+/, '');
      if (dotPreopen && !rel.startsWith('..')) {
        return { dir: dotPreopen.desc, rel: rel === '.' ? '' : rel, abs: pathMod.resolve(rawPath) };
      }
    }
    const abs = pathMod.resolve(rawPath);
    for (const p of absPreopens) {
      if (abs === p.prefix) {
        return { dir: p.desc, rel: '', abs };
      }
      if (p.prefix === '/') {
        return { dir: p.desc, rel: abs.slice(1), abs };
      }
      if (abs.startsWith(p.prefix + '/')) {
        return { dir: p.desc, rel: abs.slice(p.prefix.length + 1), abs };
      }
    }
    throw mapWasiFsError({ payload: 'no-entry' }, 'open', rawPath);
  }

  // Open file-descriptor table (for openSync / closeSync / readFileSync(fd))
  let nextFd = 10;
  const openFds = new Map();

  function statToNode(s) {
    const mtimeMs = s.dataModificationTimestamp
      ? Number(s.dataModificationTimestamp.seconds) * 1000 +
        Math.floor(s.dataModificationTimestamp.nanoseconds / 1_000_000)
      : 0;
    return {
      size: Number(s.size),
      mtimeMs,
      mtime: new Date(mtimeMs),
      isFile: () => s.type === 'regular-file',
      isDirectory: () => s.type === 'directory',
      isSymbolicLink: () => s.type === 'symbolic-link',
    };
  }

  function readDescriptorAll(fileDesc, target, maxBytes = MAX_READ_FILE_BYTES) {
    const statSize = getStatSize(fileDesc);
    if (statSize !== undefined && statSize > BigInt(maxBytes)) {
      throw createFileTooLargeError(target, statSize, maxBytes, { exact: true });
    }
    const expected = statSize !== undefined ? Number(statSize) : 0;
    let direct = expected > 0 ? new Uint8Array(expected) : null;
    const chunks = [];
    let total = 0;
    let offset = 0n;
    for (;;) {
      const requestLen = total < maxBytes ? Math.min(READ_CHUNK_SIZE, maxBytes - total + 1) : 1;
      const [chunk, eof] = fileDesc.read(BigInt(requestLen), offset);
      if (chunk.length > 0) {
        const nextTotal = total + chunk.length;
        if (nextTotal > maxBytes) {
          throw createFileTooLargeError(target, nextTotal, maxBytes, { exact: false });
        }
        if (direct !== null) {
          if (nextTotal <= direct.length) {
            direct.set(chunk, total);
          } else {
            if (total > 0) chunks.push(direct.slice(0, total));
            direct = null;
            chunks.push(chunk);
          }
        } else {
          chunks.push(chunk);
        }
        total = nextTotal;
        offset += BigInt(chunk.length);
      }
      if (eof || chunk.length === 0) break;
    }
    if (direct !== null) {
      return total === direct.length ? direct : direct.slice(0, total);
    }
    return concatChunks(chunks, total);
  }

  function writeDescriptorAll(fileDesc, bytes) {
    let offset = 0n;
    while (offset < BigInt(bytes.length)) {
      const slice = bytes.subarray(Number(offset));
      const written = fileDesc.write(slice, offset);
      if (written === 0n) break;
      offset += written;
    }
  }

  function statSync(p) {
    const { dir, rel } = resolvePreopen(p);
    try {
      const s = rel === '' ? dir.stat() : dir.statAt({ symlinkFollow: true }, rel);
      return statToNode(s);
    } catch (err) {
      throw mapWasiFsError(err, 'stat', p);
    }
  }

  function existsSync(p) {
    try {
      statSync(p);
      return true;
    } catch {
      return false;
    }
  }

  function decodeBytes(bytes, options) {
    const enc = typeof options === 'string' ? options : options?.encoding;
    if (enc) {
      const lower = enc.toLowerCase();
      if (lower === 'utf8' || lower === 'utf-8') {
        return textDecoder.decode(bytes);
      }
      if (lower === 'base64') {
        let bin = '';
        for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
        return btoa(bin);
      }
    }
    return bytes;
  }

  function readFileSync(p, options) {
    if (p === 0) {
      return decodeBytes(readAllStdin(), options);
    }
    if (typeof p === 'number') {
      const entry = openFds.get(p);
      if (!entry) throw mapWasiFsError({ payload: 'bad-descriptor' }, 'read', String(p));
      try {
        return decodeBytes(readDescriptorAll(entry.desc, entry.path), options);
      } catch (err) {
        if (err?.code === 'ERR_FS_FILE_TOO_LARGE') throw err;
        throw mapWasiFsError(err, 'read', entry.path);
      }
    }
    const { dir, rel } = resolvePreopen(p);
    let file;
    try {
      file = dir.openAt({ symlinkFollow: true }, rel, {}, { read: true });
      const bytes = readDescriptorAll(file, p);
      return decodeBytes(bytes, options);
    } catch (err) {
      if (err?.code === 'ERR_FS_FILE_TOO_LARGE') throw err;
      throw mapWasiFsError(err, 'open', p);
    } finally {
      file?.[Symbol.dispose]?.();
    }
  }

  function writeFileSync(p, data, _options) {
    const bytes =
      typeof data === 'string'
        ? textEncoder.encode(data)
        : data instanceof Uint8Array
          ? data
          : data instanceof ArrayBuffer
            ? new Uint8Array(data)
            : textEncoder.encode(String(data));
    const { dir, rel } = resolvePreopen(p);
    let file;
    try {
      file = dir.openAt(
        { symlinkFollow: true },
        rel,
        { create: true, truncate: true },
        { write: true },
      );
      writeDescriptorAll(file, bytes);
    } catch (err) {
      throw mapWasiFsError(err, 'open', p);
    } finally {
      file?.[Symbol.dispose]?.();
    }
  }

  function appendFileSync(p, data) {
    const existing = existsSync(p) ? readFileSync(p) : new Uint8Array(0);
    const extra = typeof data === 'string' ? textEncoder.encode(data) : new Uint8Array(data);
    const merged = new Uint8Array(existing.length + extra.length);
    merged.set(existing, 0);
    merged.set(extra, existing.length);
    writeFileSync(p, merged);
  }

  function mkdirSync(p, options) {
    const recursive = Boolean(options?.recursive);
    const { dir, rel } = resolvePreopen(p);
    if (!rel) return;
    if (!recursive) {
      try {
        dir.createDirectoryAt(rel);
      } catch (err) {
        throw mapWasiFsError(err, 'mkdir', p);
      }
      return;
    }
    const parts = rel.split('/').filter(Boolean);
    let cur = '';
    for (const part of parts) {
      cur = cur ? `${cur}/${part}` : part;
      try {
        dir.createDirectoryAt(cur);
      } catch (err) {
        if (err?.payload === 'exist') continue;
        // Also tolerate if already a directory via stat
        try {
          const st = dir.statAt({ symlinkFollow: true }, cur);
          if (st.type === 'directory') continue;
        } catch {
          // fall through
        }
        throw mapWasiFsError(err, 'mkdir', p);
      }
    }
  }

  function readdirSync(p, options) {
    const { dir, rel } = resolvePreopen(p);
    let target = dir;
    let shouldDispose = false;
    try {
      if (rel !== '') {
        target = dir.openAt({ symlinkFollow: true }, rel, { directory: true }, { read: true });
        shouldDispose = true;
      }
      const stream = target.readDirectory();
      const out = [];
      try {
        for (;;) {
          const entry = stream.readDirectoryEntry();
          if (!entry) break;
          if (entry.name === '.' || entry.name === '..') continue;
          if (options?.withFileTypes) {
            out.push({
              name: entry.name,
              isFile: () => entry.type === 'regular-file',
              isDirectory: () => entry.type === 'directory',
              isSymbolicLink: () => entry.type === 'symbolic-link',
            });
          } else {
            out.push(entry.name);
          }
        }
      } finally {
        stream?.[Symbol.dispose]?.();
      }
      return out;
    } catch (err) {
      throw mapWasiFsError(err, 'scandir', p);
    } finally {
      if (shouldDispose) target?.[Symbol.dispose]?.();
    }
  }

  function unlinkSync(p) {
    const { dir, rel } = resolvePreopen(p);
    try {
      dir.unlinkFileAt(rel);
    } catch (err) {
      throw mapWasiFsError(err, 'unlink', p);
    }
  }

  function rmdirSync(p) {
    const { dir, rel } = resolvePreopen(p);
    try {
      dir.removeDirectoryAt(rel);
    } catch (err) {
      throw mapWasiFsError(err, 'rmdir', p);
    }
  }

  function rmSync(p, options) {
    const force = Boolean(options?.force);
    const recursive = Boolean(options?.recursive);
    let st;
    try {
      st = statSync(p);
    } catch (err) {
      if (force && err.code === 'ENOENT') return;
      throw err;
    }
    if (st.isDirectory()) {
      if (!recursive) {
        rmdirSync(p);
        return;
      }
      for (const name of readdirSync(p)) {
        rmSync(joinPath(p, name), { recursive: true, force });
      }
      rmdirSync(p);
    } else {
      unlinkSync(p);
    }
  }

  function renameSync(oldPath, newPath) {
    const src = resolvePreopen(oldPath);
    const dst = resolvePreopen(newPath);
    try {
      src.dir.renameAt(src.rel, dst.dir, dst.rel);
    } catch (err) {
      throw mapWasiFsError(err, 'rename', `${oldPath} -> ${newPath}`);
    }
  }

  function openSync(p, flags = 'r') {
    const { dir, rel } = resolvePreopen(p);
    const openFlags = {};
    const descFlags = {};
    if (typeof flags === 'number') {
      if (flags & FS_CONSTANTS.O_CREAT) openFlags.create = true;
      if (flags & FS_CONSTANTS.O_EXCL) openFlags.exclusive = true;
      if (flags & FS_CONSTANTS.O_TRUNC) openFlags.truncate = true;
      const acc = flags & 3;
      if (acc === FS_CONSTANTS.O_RDONLY) descFlags.read = true;
      else if (acc === FS_CONSTANTS.O_WRONLY) descFlags.write = true;
      else {
        descFlags.read = true;
        descFlags.write = true;
      }
    } else {
      const f = String(flags);
      if (f.includes('r')) descFlags.read = true;
      if (f.includes('w') || f.includes('a') || f.includes('+')) descFlags.write = true;
      if (f.includes('w') || f.includes('a')) openFlags.create = true;
      if (f.includes('w')) openFlags.truncate = true;
      if (f.includes('x')) openFlags.exclusive = true;
    }
    try {
      const desc = dir.openAt({ symlinkFollow: true }, rel, openFlags, descFlags);
      const fd = nextFd++;
      openFds.set(fd, { desc, path: p, pos: 0n });
      return fd;
    } catch (err) {
      throw mapWasiFsError(err, 'open', p);
    }
  }

  function readSync(fd, buffer, offset = 0, length = undefined, position = null) {
    if (fd === 0) {
      throw mapWasiFsError({ payload: 'invalid' }, 'read', '0');
    }
    const entry = openFds.get(fd);
    if (!entry) throw mapWasiFsError({ payload: 'bad-descriptor' }, 'read', String(fd));
    if (!(buffer instanceof Uint8Array)) {
      throw Object.assign(new TypeError('buffer must be a Uint8Array'), {
        code: 'ERR_INVALID_ARG_TYPE',
      });
    }
    let readOffset = offset;
    let readLength = length;
    let readPos = position;
    if (typeof offset === 'object' && offset !== null) {
      readOffset = offset.offset ?? 0;
      readLength = offset.length ?? buffer.byteLength - readOffset;
      readPos = offset.position ?? null;
    } else if (readLength === undefined) {
      readLength = buffer.byteLength - readOffset;
    }
    if (!Number.isInteger(readOffset) || readOffset < 0 || readOffset > buffer.byteLength) {
      throw new RangeError('offset is out of bounds');
    }
    if (
      !Number.isInteger(readLength) ||
      readLength < 0 ||
      readOffset + readLength > buffer.byteLength
    ) {
      throw new RangeError('length is out of bounds');
    }
    if (readLength === 0) return 0;

    const useExplicitPos = readPos !== null && readPos !== undefined && readPos !== -1;
    let cursor;
    if (useExplicitPos) {
      if (typeof readPos === 'bigint') {
        if (readPos < 0n) throw new RangeError('position must be non-negative');
        cursor = readPos;
      } else if (Number.isInteger(readPos) && readPos >= 0) {
        cursor = BigInt(readPos);
      } else {
        throw new RangeError('position must be a non-negative integer');
      }
    } else {
      cursor = entry.pos;
    }

    let total = 0;
    try {
      while (total < readLength) {
        const want = BigInt(Math.min(READ_CHUNK_SIZE, readLength - total));
        const [chunk, eof] = entry.desc.read(want, cursor);
        if (chunk.length > 0) {
          const take = Math.min(chunk.length, readLength - total);
          buffer.set(take === chunk.length ? chunk : chunk.subarray(0, take), readOffset + total);
          total += take;
          cursor += BigInt(take);
        }
        if (eof || chunk.length === 0) break;
      }
    } catch (err) {
      throw mapWasiFsError(err, 'read', entry.path);
    }
    if (!useExplicitPos) {
      entry.pos = cursor;
    }
    return total;
  }

  function closeSync(fd) {
    const entry = openFds.get(fd);
    if (entry) {
      openFds.delete(fd);
      entry.desc?.[Symbol.dispose]?.();
    }
  }

  const promises = {
    mkdir: async (p, opts) => mkdirSync(p, opts),
    readFile: async (p, opts) => readFileSync(p, opts),
    writeFile: async (p, data, opts) => writeFileSync(p, data, opts),
    appendFile: async (p, data) => appendFileSync(p, data),
    stat: async (p) => statSync(p),
    readdir: async (p, opts) => readdirSync(p, opts),
    unlink: async (p) => unlinkSync(p),
    rmdir: async (p) => rmdirSync(p),
    rm: async (p, opts) => rmSync(p, opts),
    rename: async (a, b) => renameSync(a, b),
  };
  promises.default = promises;

  const fs = {
    constants: FS_CONSTANTS,
    existsSync,
    statSync,
    lstatSync: statSync,
    readFileSync,
    writeFileSync,
    appendFileSync,
    mkdirSync,
    readdirSync,
    unlinkSync,
    rmdirSync,
    rmSync,
    renameSync,
    openSync,
    readSync,
    closeSync,
    promises,
  };
  fs.default = fs;
  return { fs, promises };
}

// ---------------------------------------------------------------------------
// Bun global + FormData Bun.file bridge + Web API polyfills
// ---------------------------------------------------------------------------

const BUN_FILE_SYM = Symbol('molecule.bun.file');

function guessMime(p) {
  const ext = extnamePath(p).toLowerCase();
  const map = {
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.webp': 'image/webp',
    '.gif': 'image/gif',
    '.svg': 'image/svg+xml',
    '.pdf': 'application/pdf',
    '.json': 'application/json',
    '.txt': 'text/plain',
    '.md': 'text/markdown',
    '.html': 'text/html',
    '.csv': 'text/csv',
    '.xml': 'application/xml',
    '.zip': 'application/zip',
    '.mp3': 'audio/mpeg',
    '.wav': 'audio/wav',
    '.mp4': 'video/mp4',
  };
  return map[ext] ?? 'application/octet-stream';
}

function installPolyfills(fs) {
  // 1. ReadableStream async iterator (needed by snapotter.ts `for await (const chunk of res.body)`)
  if (
    typeof ReadableStream !== 'undefined' &&
    !ReadableStream.prototype[Symbol.asyncIterator]
  ) {
    ReadableStream.prototype[Symbol.asyncIterator] = async function* () {
      const reader = this.getReader();
      try {
        for (;;) {
          const { done, value } = await reader.read();
          if (done) return;
          yield value;
        }
      } finally {
        reader.releaseLock();
      }
    };
  }

  // 2. AbortSignal.timeout polyfill (needed by polymarket.ts)
  if (typeof AbortSignal !== 'undefined' && typeof AbortSignal.timeout !== 'function') {
    AbortSignal.timeout = function timeout(ms) {
      const ctrl = new AbortController();
      if (typeof setTimeout === 'function') {
        setTimeout(() => ctrl.abort(new Error(`Timeout after ${ms}ms`)), ms);
      }
      return ctrl.signal;
    };
  }

  // 3. SharedArrayBuffer + Atomics.wait sleep shim (needed by sources.ts `sleepSync`)
  if (typeof globalThis.SharedArrayBuffer === 'undefined') {
    globalThis.SharedArrayBuffer = ArrayBuffer;
  }
  const origAtomics = globalThis.Atomics;
  if (!origAtomics || typeof origAtomics.wait !== 'function') {
    globalThis.Atomics = {
      ...(origAtomics || {}),
      wait(_arr, _idx, _val, timeoutMs) {
        sleepSyncMs(timeoutMs);
        return 'timed-out';
      },
    };
  } else {
    const origWait = origAtomics.wait.bind(origAtomics);
    origAtomics.wait = function wait(arr, idx, val, timeoutMs) {
      try {
        return origWait(arr, idx, val, timeoutMs);
      } catch {
        sleepSyncMs(timeoutMs);
        return 'timed-out';
      }
    };
  }

  // 4. performance.now() over monotonic clock if missing
  if (typeof globalThis.performance === 'undefined') {
    globalThis.performance = {
      now: () => Number(monotonicNow()) / 1_000_000,
    };
  }

  // 5. FormData.prototype.append/set support for Bun.file() objects
  if (typeof FormData !== 'undefined' && !FormData.prototype.__moleculePatched) {
    const origAppend = FormData.prototype.append;
    const origSet = FormData.prototype.set;
    const unwrap = (value, filename) => {
      if (value && value[BUN_FILE_SYM]) {
        const filePath = value[BUN_FILE_SYM];
        const bytes = fs.readFileSync(filePath);
        const type = value.type || guessMime(filePath);
        const name = filename ?? basenamePath(filePath);
        const blob =
          typeof File !== 'undefined'
            ? new File([bytes], name, { type })
            : new Blob([bytes], { type });
        return [blob, name];
      }
      return [value, filename];
    };
    FormData.prototype.append = function append(key, value, filename) {
      const [v, fn] = unwrap(value, filename);
      return fn !== undefined ? origAppend.call(this, key, v, fn) : origAppend.call(this, key, v);
    };
    FormData.prototype.set = function set(key, value, filename) {
      const [v, fn] = unwrap(value, filename);
      return fn !== undefined ? origSet.call(this, key, v, fn) : origSet.call(this, key, v);
    };
    FormData.prototype.__moleculePatched = true;
  }
}

function createBunGlobal(fs) {
  return {
    version: '1.0.0-molecule',
    file(filePath, opts = {}) {
      const type = opts.type || guessMime(filePath);
      const obj = {
        [BUN_FILE_SYM]: filePath,
        name: filePath,
        type,
        get size() {
          try {
            return fs.statSync(filePath).size;
          } catch {
            return 0;
          }
        },
        async exists() {
          return fs.existsSync(filePath);
        },
        async bytes() {
          return fs.readFileSync(filePath);
        },
        async arrayBuffer() {
          const b = fs.readFileSync(filePath);
          return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
        },
        async text() {
          return fs.readFileSync(filePath, 'utf-8');
        },
        async json() {
          return JSON.parse(fs.readFileSync(filePath, 'utf-8'));
        },
      };
      return obj;
    },
    async write(dest, input) {
      const target = typeof dest === 'string' ? dest : dest?.[BUN_FILE_SYM];
      if (!target) throw new Error('Bun.write: unsupported destination');
      let bytes;
      if (typeof input === 'string') {
        bytes = textEncoder.encode(input);
      } else if (input instanceof Uint8Array) {
        bytes = input;
      } else if (input instanceof ArrayBuffer) {
        bytes = new Uint8Array(input);
      } else if (input && typeof input.arrayBuffer === 'function') {
        bytes = new Uint8Array(await input.arrayBuffer());
      } else if (input && input[BUN_FILE_SYM]) {
        bytes = fs.readFileSync(input[BUN_FILE_SYM]);
      } else {
        bytes = textEncoder.encode(String(input));
      }
      fs.writeFileSync(target, bytes);
      return bytes.length;
    },
    async sleep(ms) {
      sleepSyncMs(ms);
    },
    sleepSync(ms) {
      sleepSyncMs(ms);
    },
  };
}

// ---------------------------------------------------------------------------
// molecule:tools/call bridge (CodeMode `tools`, Cloudflare-style `mcp` proxy, `tool` CLI)
// ---------------------------------------------------------------------------

function parseJsonSafe(text) {
  if (typeof text !== 'string' || !text.trim()) return undefined;
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}

function createToolsBridge() {
  let cachedSpecs = null;
  const list = () => {
    const raw = hostListTools();
    cachedSpecs = raw.map((t) => ({
      name: t.name,
      title: t.title ?? undefined,
      description: t.description,
      parameters: parseJsonSafe(t.parametersJson) ?? {},
      outputSchema: t.outputSchemaJson ? parseJsonSafe(t.outputSchemaJson) : undefined,
      annotations: t.annotationsJson ? parseJsonSafe(t.annotationsJson) : undefined,
    }));
    return cachedSpecs;
  };

  const normalizeOutput = (name, res) => {
    const raw = {
      text: res.text,
      blocks: res.blocks ?? [],
      structured: res.structuredJson ? parseJsonSafe(res.structuredJson) : undefined,
      meta: res.metaJson ? parseJsonSafe(res.metaJson) : undefined,
      isError: Boolean(res.isError),
    };
    if (raw.isError) {
      throw new Error(raw.text || `tool ${name} failed`);
    }
    if (raw.structured !== undefined) {
      if (typeof raw.structured === 'string') {
        const inner = parseJsonSafe(raw.structured);
        if (inner !== undefined) return inner;
      }
      return raw.structured;
    }
    const parsed = parseJsonSafe(raw.text);
    return parsed !== undefined ? parsed : raw.text;
  };

  const callRaw = (name, args = {}) => {
    const argsJson = typeof args === 'string' ? args : JSON.stringify(args ?? {});
    const res = hostInvokeTool(name, argsJson);
    return {
      text: res.text,
      blocks: res.blocks ?? [],
      structured: res.structuredJson ? parseJsonSafe(res.structuredJson) : undefined,
      meta: res.metaJson ? parseJsonSafe(res.metaJson) : undefined,
      isError: Boolean(res.isError),
    };
  };

  const call = (name, args = {}) => {
    const raw = callRaw(name, args);
    if (raw.isError) {
      throw new Error(raw.text || `tool ${name} failed`);
    }
    if (raw.structured !== undefined) return raw.structured;
    const parsed = parseJsonSafe(raw.text);
    return parsed !== undefined ? parsed : raw.text;
  };

  // Microtask batcher: concurrent calls queued in the same tick (e.g. via
  // `Promise.all([mcp.a.x(), mcp.b.y()])` or `Promise.allSettled(...)`) flush
  // through one `molecule:tools/call.invoke-batch` host call, where Rust fans
  // out read-only calls concurrently on Tokio while keeping writes ordered.
  let pendingBatch = [];
  let batchScheduled = false;

  const flushBatch = () => {
    batchScheduled = false;
    const batch = pendingBatch;
    pendingBatch = [];
    if (batch.length === 0) return;

    if (batch.length === 1 || typeof hostInvokeBatch !== 'function') {
      for (const item of batch) {
        try {
          const res = hostInvokeTool(item.name, item.argsJson);
          item.resolve(normalizeOutput(item.name, res));
        } catch (err) {
          const msg = err?.payload ?? err?.message ?? String(err);
          item.reject(new Error(typeof msg === 'string' ? msg : JSON.stringify(msg)));
        }
      }
      return;
    }

    let outcomes;
    try {
      outcomes = hostInvokeBatch(
        batch.map((item) => ({ name: item.name, argsJson: item.argsJson })),
      );
    } catch (err) {
      const msg = err?.payload ?? err?.message ?? String(err);
      const error = new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
      for (const item of batch) item.reject(error);
      return;
    }

    for (let i = 0; i < batch.length; i++) {
      const item = batch[i];
      const out = outcomes[i];
      if (!out) {
        item.reject(new Error(`missing batch result for ${item.name}`));
        continue;
      }
      if (out.tag === 'err') {
        item.reject(new Error(String(out.val || `tool ${item.name} failed`)));
        continue;
      }
      const val = out.tag === 'ok' ? out.val : out;
      try {
        item.resolve(normalizeOutput(item.name, val));
      } catch (err) {
        item.reject(err);
      }
    }
  };

  const callAsync = (name, args = {}) => {
    const argsJson = typeof args === 'string' ? args : JSON.stringify(args ?? {});
    return new Promise((resolve, reject) => {
      pendingBatch.push({ name, argsJson, resolve, reject });
      if (!batchScheduled) {
        batchScheduled = true;
        queueMicrotask(flushBatch);
      }
    });
  };

  const batch = (calls) =>
    Promise.all(
      (calls || []).map((c) => callAsync(c.name, c.arguments ?? c.args ?? {})),
    );

  // Cloudflare CodeMode style proxy: `mcp.<server>.<tool>(args)`
  const resolveServerTool = (server, tool) => {
    const specs = cachedSpecs ?? list();
    const candidates = [
      `mcp__${server}__${tool}`,
      `${server}__${tool}`,
      `${server}_${tool}`,
      tool,
    ];
    for (const c of candidates) {
      if (specs.some((s) => s.name === c)) return c;
    }
    return `mcp__${server}__${tool}`;
  };

  const parseToolPath = (toolName) => {
    if (toolName.startsWith('mcp__')) {
      const rest = toolName.slice(5);
      const sep = rest.indexOf('__');
      if (sep > 0) {
        const server = rest.slice(0, sep);
        const method = rest.slice(sep + 2);
        return { server, method, path: `${server}.${method}` };
      }
    }
    return { server: '', method: toolName, path: toolName };
  };

  const buildSignature = (spec) =>
    `function ${spec.name}(args: ${schemaToTs(spec.parameters)}): ${
      spec.outputSchema ? schemaToTs(spec.outputSchema) : 'unknown'
    }`;

  const describe = (name) => {
    const specs = cachedSpecs ?? list();
    const needle = String(name || '').trim();
    if (!needle) return undefined;
    let spec = specs.find((t) => t.name === needle);
    if (!spec && needle.includes('.')) {
      const dot = needle.indexOf('.');
      const srv = needle.slice(0, dot);
      const meth = needle.slice(dot + 1);
      const resolved = resolveServerTool(srv, meth);
      spec = specs.find((t) => t.name === resolved);
    }
    if (!spec) {
      spec = specs.find((t) => t.name.endsWith(`__${needle}`));
    }
    if (!spec) return undefined;
    const { server, method, path } = parseToolPath(spec.name);
    return {
      ...spec,
      server,
      method,
      path,
      readOnly: Boolean(spec.annotations?.readOnlyHint),
      signature: buildSignature(spec),
    };
  };

  // Weighted multi-field search adapted from @cloudflare/codemode/connectors/search.ts.
  // Returns lightweight summaries + TypeScript signatures without dumping raw JSON Schemas.
  const normalizeSearchText = (value) =>
    String(value || '')
      .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
      .replace(/[_./:-]+/g, ' ')
      .toLowerCase()
      .trim();

  const tokenizeSearch = (value) =>
    normalizeSearchText(value)
      .split(/[^a-z0-9]+/)
      .filter(Boolean);

  const scoreField = (queryNorm, queryTokens, rawText, weight) => {
    const raw = normalizeSearchText(rawText);
    if (!raw) return { score: 0, matched: new Set(), exactPhrase: false };
    const tokens = tokenizeSearch(raw);
    let score = 0;
    const matched = new Set();
    const exactPhrase = queryNorm.length > 0 && raw.includes(queryNorm);
    if (queryNorm.length > 0) {
      if (raw === queryNorm) score += weight * 14;
      else if (raw.startsWith(queryNorm)) score += weight * 9;
      else if (exactPhrase) score += weight * 6;
    }
    for (const qt of queryTokens) {
      if (tokens.includes(qt)) {
        score += weight * 4;
        matched.add(qt);
      } else if (tokens.some((c) => c.startsWith(qt) || qt.startsWith(c))) {
        score += weight * 2;
        matched.add(qt);
      } else if (raw.includes(qt)) {
        score += weight;
        matched.add(qt);
      }
    }
    return { score, matched, exactPhrase };
  };

  const toSearchSummary = (spec, score) => {
    const { server, method, path } = parseToolPath(spec.name);
    return {
      name: spec.name,
      server,
      method,
      path,
      description: spec.description,
      readOnly: Boolean(spec.annotations?.readOnlyHint),
      signature: buildSignature(spec),
      ...(score !== undefined ? { score } : {}),
    };
  };

  const search = (query = '', limit = 10) => {
    const specs = cachedSpecs ?? list();
    const max = Math.max(1, Math.min(Number(limit) || 10, 50));
    const queryNorm = normalizeSearchText(query);
    const queryTokens = tokenizeSearch(query);
    if (queryTokens.length === 0) {
      return specs.slice(0, max).map((s) => toSearchSummary(s));
    }
    const minCoverage = queryTokens.length <= 2 ? 1 : 0.6;
    const scored = [];
    for (const s of specs) {
      const { server, method, path } = parseToolPath(s.name);
      const fields = [
        scoreField(queryNorm, queryTokens, path, 12),
        scoreField(queryNorm, queryTokens, method, 10),
        scoreField(queryNorm, queryTokens, server, 8),
        scoreField(queryNorm, queryTokens, s.description || '', 5),
      ];
      const matched = new Set();
      let score = 0;
      let exactPhrase = false;
      for (const f of fields) {
        score += f.score;
        if (f.exactPhrase) exactPhrase = true;
        for (const t of f.matched) matched.add(t);
      }
      if (matched.size === 0) continue;
      const coverage = matched.size / queryTokens.length;
      if (coverage < minCoverage && !exactPhrase) continue;
      score += coverage === 1 ? 25 : Math.round(coverage * 10);
      const pathTokens = tokenizeSearch(path);
      const methodTokens = tokenizeSearch(method);
      if (pathTokens[0] === queryTokens[0] || methodTokens[0] === queryTokens[0]) {
        score += 8;
      }
      if (normalizeSearchText(path) === queryNorm || normalizeSearchText(method) === queryNorm) {
        score += 20;
      }
      scored.push({ score, spec: s });
    }
    scored.sort((a, b) => b.score - a.score || a.spec.name.localeCompare(b.spec.name));
    return scored.slice(0, max).map((x) => toSearchSummary(x.spec, x.score));
  };

  const mcp = new Proxy(
    {},
    {
      get(_target, serverProp) {
        if (typeof serverProp !== 'string') return undefined;
        return new Proxy(
          {},
          {
            get(_t2, toolProp) {
              if (typeof toolProp !== 'string') return undefined;
              return (args = {}) => callAsync(resolveServerTool(serverProp, toolProp), args);
            },
          },
        );
      },
    },
  );

  return {
    list,
    describe,
    search,
    call,
    callAsync,
    batch,
    callRaw,
    mcp,
  };
}

function formatPropKey(key) {
  return /^[A-Za-z_$][A-Za-z0-9_$]*$/.test(key) ? key : JSON.stringify(key);
}

function resolveJsonPointer(root, ref) {
  if (typeof ref !== 'string' || !ref.startsWith('#')) return undefined;
  const parts = ref
    .slice(1)
    .split('/')
    .filter(Boolean)
    .map((p) => p.replace(/~1/g, '/').replace(/~0/g, '~'));
  let cur = root;
  for (const part of parts) {
    if (!cur || typeof cur !== 'object') return undefined;
    cur = cur[part];
  }
  return cur;
}

function schemaToTs(schema, root = schema, depth = 0, visited = new Set()) {
  if (!schema || typeof schema !== 'object' || depth > 4) return 'unknown';
  if (typeof schema.$ref === 'string') {
    if (visited.has(schema.$ref)) return 'unknown';
    visited.add(schema.$ref);
    const target = resolveJsonPointer(root, schema.$ref);
    const res = target ? schemaToTs(target, root, depth + 1, visited) : 'unknown';
    visited.delete(schema.$ref);
    return res;
  }
  if ('const' in schema) return JSON.stringify(schema.const);
  if (Array.isArray(schema.enum) && schema.enum.length > 0) {
    const items = schema.enum.slice(0, 12).map((v) => JSON.stringify(v));
    if (schema.enum.length > 12) items.push('...');
    return items.join(' | ');
  }
  for (const unionKey of ['anyOf', 'oneOf']) {
    if (Array.isArray(schema[unionKey]) && schema[unionKey].length > 0) {
      const parts = [...new Set(schema[unionKey].slice(0, 8).map((v) => schemaToTs(v, root, depth + 1, visited)))];
      return parts.join(' | ');
    }
  }
  if (Array.isArray(schema.allOf) && schema.allOf.length > 0) {
    const parts = [
      ...new Set(
        schema.allOf
          .slice(0, 6)
          .map((v) => schemaToTs(v, root, depth + 1, visited))
          .filter((t) => t !== 'unknown'),
      ),
    ];
    if (parts.length > 0) return parts.join(' & ');
  }
  const renderKind = (kind) => {
    if (kind === 'string') return 'string';
    if (kind === 'number' || kind === 'integer') return 'number';
    if (kind === 'boolean') return 'boolean';
    if (kind === 'null') return 'null';
    if (kind === 'array') {
      const item = schemaToTs(schema.items, root, depth + 1, visited);
      return item.includes(' | ') || item.includes(' & ') ? `(${item})[]` : `${item}[]`;
    }
    if (kind === 'object') {
      const entries = Object.entries(schema.properties || {}).sort(([a], [b]) => a.localeCompare(b));
      if (entries.length === 0) {
        if (schema.additionalProperties && typeof schema.additionalProperties === 'object') {
          return `Record<string, ${schemaToTs(schema.additionalProperties, root, depth + 1, visited)}>`;
        }
        return 'Record<string, unknown>';
      }
      const req = new Set(Array.isArray(schema.required) ? schema.required : []);
      const props = entries
        .slice(0, 24)
        .map(([k, v]) => `${formatPropKey(k)}${req.has(k) ? '' : '?'}: ${schemaToTs(v, root, depth + 1, visited)}`);
      if (entries.length > 24) props.push(`/* +${entries.length - 24} more */`);
      return `{ ${props.join('; ')} }`;
    }
    return 'unknown';
  };
  if (Array.isArray(schema.type)) {
    return [...new Set(schema.type.map(renderKind))].join(' | ');
  }
  if (typeof schema.type === 'string') {
    const base = renderKind(schema.type);
    return schema.nullable && base !== 'null' && !base.includes('null') ? `${base} | null` : base;
  }
  if (schema.properties) return renderKind('object');
  return 'unknown';
}

function runToolCli(args, tools, stdout, stderr) {
  const [sub, ...rest] = args;
  if (!sub || sub === '--help' || sub === '-h') {
    writeStream(
      stdout,
      'Usage:\n  tool list [--json]\n  tool describe <name>\n  tool call <name> [<json-args> | --stdin]\n',
    );
    return 0;
  }
  if (sub === 'list') {
    const items = tools.list();
    if (rest.includes('--json')) {
      writeStream(stdout, formatJsonOutput(items) + '\n');
    } else if (items.length === 0) {
      writeStream(stdout, '(no tools available)\n');
    } else {
      for (const t of items) {
        const desc = (t.description || '').split('\n')[0];
        writeStream(stdout, `${t.name}${desc ? ` — ${desc}` : ''}\n`);
      }
    }
    return 0;
  }
  if (sub === 'describe') {
    const name = rest[0];
    if (!name) {
      writeStream(stderr, 'tool describe: missing tool name\n');
      return 2;
    }
    const spec = tools.describe(name);
    if (!spec) {
      writeStream(stderr, `tool describe: unknown tool '${name}'\n`);
      return 1;
    }
    writeStream(stdout, formatJsonOutput(spec) + '\n');
    return 0;
  }
  if (sub === 'call') {
    const name = rest[0];
    if (!name) {
      writeStream(stderr, 'tool call: missing tool name\n');
      return 2;
    }
    let rawArgs = rest[1] ?? '{}';
    if (rawArgs === '--stdin' || rawArgs === '-') {
      rawArgs = textDecoder.decode(readAllStdin()).trim() || '{}';
    }
    try {
      const res = tools.callRaw(name, rawArgs);
      if (res.structured !== undefined) {
        writeStream(stdout, formatJsonOutput(res.structured) + '\n');
      } else if (res.text) {
        writeStream(stdout, res.text.endsWith('\n') ? res.text : res.text + '\n');
      }
      return res.isError ? 1 : 0;
    } catch (err) {
      const msg = err?.payload ?? err?.message ?? String(err);
      writeStream(stderr, `tool call ${name}: ${msg}\n`);
      return 1;
    }
  }
  writeStream(stderr, `tool: unknown subcommand '${sub}'\n`);
  return 2;
}

// ---------------------------------------------------------------------------
// Module loader & TypeScript/JS executor (powered by bundled sucrase)
// ---------------------------------------------------------------------------

// StarlingMonkey is compiled without ICU, so ES Unicode property escapes like
// `\p{L}` and `\p{N}` throw SyntaxError in RegExp. Detect support at runtime
// and lower common Unicode property escapes cleanly when absent.
const HAS_UNICODE_PROPS = (() => {
  try {
    new RegExp("\\p{L}", "u");
    return true;
  } catch {
    return false;
  }
})();

const UNICODE_PROP_RANGES = {
  L: "A-Za-z\\u00AA\\u00B5\\u00BA\\u00C0-\\u00D6\\u00D8-\\u00F6\\u00F8-\\u02C1\\u02C6-\\u02D1\\u02E0-\\u02E4\\u02EC\\u02EE\\u0370-\\u0374\\u0376-\\u0377\\u037A-\\u037D\\u037F\\u0386\\u0388-\\u038A\\u038C\\u038E-\\u03A1\\u03A3-\\u03F5\\u03F7-\\u0481\\u048A-\\u052F\\u0531-\\u0556\\u0559\\u0560-\\u0588\\u05D0-\\u05EA\\u05EF-\\u05F2\\u0620-\\u064A\\u066E-\\u066F\\u0671-\\u06D3\\u06D5\\u06E5-\\u06E6\\u06EE-\\u06EF\\u06FA-\\u06FC\\u06FF\\u0904-\\u0939\\u093D\\u0950\\u0958-\\u0961\\u0971-\\u0980\\u3041-\\u3096\\u30A1-\\u30FA\\u3400-\\u4DBF\\u4E00-\\u9FFF\\uAC00-\\uD7AF",
  Letter: "A-Za-z\\u00AA\\u00B5\\u00BA\\u00C0-\\u00D6\\u00D8-\\u00F6\\u00F8-\\u02C1\\u0370-\\u052F\\u05D0-\\u05EA\\u0620-\\u064A\\u3041-\\u30FA\\u4E00-\\u9FFF\\uAC00-\\uD7AF",
  Lu: "A-Z\\u00C0-\\u00D6\\u00D8-\\u00DE\\u0391-\\u03A9\\u0410-\\u042F",
  Ll: "a-z\\u00DF-\\u00F6\\u00F8-\\u00FF\\u03B1-\\u03C9\\u0430-\\u044F",
  N: "0-9\\u00B2-\\u00B3\\u00B9\\u00BC-\\u00BE\\u0660-\\u0669\\u06F0-\\u06F9",
  Number: "0-9\\u00B2-\\u00B3\\u00B9\\u00BC-\\u00BE\\u0660-\\u0669\\u06F0-\\u06F9",
  Nd: "0-9\\u0660-\\u0669\\u06F0-\\u06F9",
  Decimal_Number: "0-9",
  P: "!\"#%&'()*,-./:;?@\\[\\\\\\]_{}\\u2010-\\u2027\\u2030-\\u205E",
  Punctuation: "!\"#%&'()*,-./:;?@\\[\\\\\\]_{}\\u2010-\\u2027\\u2030-\\u205E",
  Z: " \\u00A0\\u1680\\u2000-\\u200A\\u2028\\u2029\\u202F\\u205F\\u3000",
  M: "\\u0300-\\u036F",
  ASCII: "\\x00-\\x7F",
  Hex_Digit: "0-9A-Fa-f",
};
UNICODE_PROP_RANGES.Alphabetic = UNICODE_PROP_RANGES.L;
UNICODE_PROP_RANGES.General_Category_L = UNICODE_PROP_RANGES.L;

function expandUnicodePropsInPattern(pattern) {
  let out = "";
  let inClass = false;
  for (let i = 0; i < pattern.length; i++) {
    const ch = pattern[i];
    if (ch === "\\" && i + 1 < pattern.length) {
      const next = pattern[i + 1];
      if ((next === "p" || next === "P") && pattern[i + 2] === "{") {
        const close = pattern.indexOf("}", i + 3);
        if (close > i + 3) {
          let name = pattern.slice(i + 3, close).trim();
          const eq = name.indexOf("=");
          if (eq >= 0) name = name.slice(eq + 1).trim();
          const range = UNICODE_PROP_RANGES[name];
          if (range) {
            if (inClass) {
              out += range;
            } else {
              out += next === "P" ? `[^${range}]` : `[${range}]`;
            }
            i = close;
            continue;
          }
        }
      }
      out += ch + next;
      i++;
      continue;
    }
    if (ch === "[") inClass = true;
    else if (ch === "]") inClass = false;
    out += ch;
  }
  return out;
}

function lowerUnicodeRegexLiterals(code) {
  if (HAS_UNICODE_PROPS || (!code.includes("\\p{") && !code.includes("\\P{"))) {
    return code;
  }
  // Scan JS tokens enough to distinguish strings/comments from regex literals.
  let out = "";
  let i = 0;
  let lastNonWs = "";
  const regexAllowedBefore = new Set(["", "(", "[", "{", ",", ";", ":", "=", "!", "&", "|", "?", "+", "-", "*", "%", "^", "~", "<", ">", "\n"]);
  while (i < code.length) {
    const ch = code[i];
    // Line comment
    if (ch === "/" && code[i + 1] === "/") {
      const end = code.indexOf("\n", i);
      if (end < 0) { out += code.slice(i); break; }
      out += code.slice(i, end + 1);
      i = end + 1;
      continue;
    }
    // Block comment
    if (ch === "/" && code[i + 1] === "*") {
      const end = code.indexOf("*/", i + 2);
      if (end < 0) { out += code.slice(i); break; }
      out += code.slice(i, end + 2);
      i = end + 2;
      continue;
    }
    // Strings & template literals
    if (ch === "'" || ch === "\"" || ch === "`") {
      const quote = ch;
      let j = i + 1;
      while (j < code.length) {
        if (code[j] === "\\") { j += 2; continue; }
        if (code[j] === quote) { j++; break; }
        j++;
      }
      out += code.slice(i, j);
      lastNonWs = quote;
      i = j;
      continue;
    }
    // Possible regex literal
    if (ch === "/" && regexAllowedBefore.has(lastNonWs)) {
      let j = i + 1;
      let inClass = false;
      let closed = false;
      while (j < code.length) {
        const c = code[j];
        if (c === "\\") { j += 2; continue; }
        if (c === "[") inClass = true;
        else if (c === "]") inClass = false;
        else if (c === "/" && !inClass) { closed = true; break; }
        else if (c === "\n" || c === "\r") break;
        j++;
      }
      if (closed) {
        const pattern = code.slice(i + 1, j);
        let k = j + 1;
        while (k < code.length && /[a-z]/i.test(code[k])) k++;
        const flags = code.slice(j + 1, k);
        const lowered = flags.includes("u") || flags.includes("v")
          ? expandUnicodePropsInPattern(pattern)
          : pattern;
        out += `/${lowered}/${flags}`;
        lastNonWs = "/";
        i = k;
        continue;
      }
    }
    out += ch;
    if (!/\s/.test(ch)) lastNonWs = ch;
    i++;
  }
  return out;
}

function createRuntime(rawArgs) {
  const stdout = getStdout();
  const stderr = getStderr();
  const envObj = Object.create(null);
  for (const [k, v] of getEnvironment()) {
    envObj[k] = v;
  }
  const cwdVal = initialCwd() || envObj.PWD || '/work';
  const getCwd = () => cwdVal;
  const pathMod = createPathModule(getCwd);
  const { fs, promises: fsPromises } = createFsModules(getCwd, pathMod);
  installPolyfills(fs);
  const Bun = createBunGlobal(fs);
  const tools = createToolsBridge();

  const osMod = {
    homedir: () => envObj.HOME || '/work',
    tmpdir: () => envObj.TMPDIR || '/work/tmp',
    platform: () => 'linux',
    arch: () => 'wasm32',
    EOL: '\n',
  };
  osMod.default = osMod;

  const urlMod = {
    URL,
    URLSearchParams,
    fileURLToPath: (u) => String(u).replace(/^file:\/\//, ''),
    pathToFileURL: (p) => new URL(`file://${pathMod.resolve(p)}`),
  };
  urlMod.default = urlMod;

  const processObj = {
    argv: rawArgs.slice(),
    env: envObj,
    pid: 1,
    platform: 'linux',
    arch: 'wasm32',
    version: 'v22.0.0',
    cwd: getCwd,
    exit(code = 0) {
      throw new ExitSignal(code);
    },
    stdout: {
      write(chunk) {
        writeStream(stdout, chunk);
        return true;
      },
      isTTY: false,
    },
    stderr: {
      write(chunk) {
        writeStream(stderr, chunk);
        return true;
      },
      isTTY: false,
    },
  };

  // Wire console.log / error / warn cleanly onto WASI stdout / stderr
  const formatVal = (v) => {
    if (typeof v === 'string') return v;
    if (v instanceof Error) return `${v.name}: ${v.message}${v.stack ? "\n" + v.stack : ""}`;
    try {
      return typeof v === 'object' && v !== null ? JSON.stringify(v) : String(v);
    } catch {
      return String(v);
    }
  };
  globalThis.console = {
    log: (...a) => writeStream(stdout, a.map(formatVal).join(' ') + '\n'),
    info: (...a) => writeStream(stdout, a.map(formatVal).join(' ') + '\n'),
    debug: (...a) => writeStream(stdout, a.map(formatVal).join(' ') + '\n'),
    warn: (...a) => writeStream(stderr, a.map(formatVal).join(' ') + '\n'),
    error: (...a) => writeStream(stderr, a.map(formatVal).join(' ') + '\n'),
  };
  globalThis.process = processObj;
  globalThis.Bun = Bun;
  globalThis.tools = tools;
  globalThis.mcp = tools.mcp;
  globalThis.fs = fs;
  globalThis.path = pathMod;
  globalThis.os = osMod;
  if (!HAS_UNICODE_PROPS && !globalThis.__moleculeRegExpPatched) {
    const NativeRegExp = globalThis.RegExp;
    const PatchedRegExp = function RegExp(pattern, flags) {
      try {
        return new NativeRegExp(pattern, flags);
      } catch (e) {
        if (typeof pattern === "string" && (pattern.includes("\\p{") || pattern.includes("\\P{"))) {
          return new NativeRegExp(expandUnicodePropsInPattern(pattern), flags);
        }
        throw e;
      }
    };
    PatchedRegExp.prototype = NativeRegExp.prototype;
    Object.setPrototypeOf(PatchedRegExp, NativeRegExp);
    globalThis.RegExp = PatchedRegExp;
    globalThis.__moleculeRegExpPatched = true;
  }

  const builtins = new Map([
    ['node:fs', fs],
    ['fs', fs],
    ['node:fs/promises', fsPromises],
    ['fs/promises', fsPromises],
    ['node:path', pathMod],
    ['path', pathMod],
    ['node:os', osMod],
    ['os', osMod],
    ['node:url', urlMod],
    ['url', urlMod],
    ['node:process', processObj],
    ['process', processObj],
    ['daimyo:tools', tools],
    ['molecule:tools', tools],
  ]);

  const moduleCache = new Map();

  function resolveModulePath(spec, fromDir) {
    const base = spec.startsWith('/') ? pathMod.normalize(spec) : pathMod.resolve(fromDir, spec);
    const candidates = [
      base,
      `${base}.ts`,
      `${base}.js`,
      `${base}.mjs`,
      `${base}.json`,
      `${base}/index.ts`,
      `${base}/index.js`,
    ];
    for (const c of candidates) {
      if (fs.existsSync(c)) {
        const st = fs.statSync(c);
        if (st.isFile()) return c;
      }
    }
    throw new Error(`Cannot find module '${spec}' from '${fromDir}'`);
  }

  
  function stripCodeFences(code) {
    const match = code.match(/^```(?:js|javascript|typescript|ts|tsx|jsx)?\s*\n([\s\S]*?)```\s*$/);
    return match ? match[1] : code;
  }

  // AST-based eval normalization adapted from @cloudflare/codemode/src/normalize.ts:
  // strips markdown fences, auto-invokes standalone `async () => { ... }` /
  // `export default` / single named functions, and splices `return (...)` onto a
  // trailing expression statement so LLM-generated snippets never silently return
  // `undefined`.
  function normalizeEvalJs(jsSource) {
    const source = jsSource.trim();
    if (!source) return '';
    try {
      const ast = acorn.parse(source, {
        ecmaVersion: 'latest',
        sourceType: 'module',
        allowReturnOutsideFunction: true,
        allowAwaitOutsideFunction: true,
      });
      if (ast.body.length === 0) return source;

      if (ast.body.length === 1 && ast.body[0].type === 'ExpressionStatement') {
        const expr = ast.body[0].expression;
        if (expr.type === 'ArrowFunctionExpression' || expr.type === 'FunctionExpression') {
          return `return await (${source.slice(expr.start, expr.end)})();`;
        }
      }

      if (ast.body.length === 1 && ast.body[0].type === 'ExportDefaultDeclaration') {
        const decl = ast.body[0].declaration;
        const inner = source.slice(decl.start, decl.end);
        if (decl.type === 'FunctionDeclaration' && !decl.id) {
          return `return await (${inner})();`;
        }
        if (decl.type === 'ClassDeclaration' && !decl.id) {
          return `return (${inner});`;
        }
        return normalizeEvalJs(inner);
      }

      if (ast.body.length === 1 && ast.body[0].type === 'FunctionDeclaration') {
        const name = ast.body[0].id?.name;
        if (name) {
          return `${source}\nreturn await ${name}();`;
        }
      }

      const last = ast.body[ast.body.length - 1];
      if (last?.type === 'ExpressionStatement') {
        const before = source.slice(0, last.start);
        const exprText = source.slice(last.expression.start, last.expression.end);
        return `${before}return (${exprText});`;
      }

      return source;
    } catch {
      return source;
    }
  }

  function transformCode(source, filePath, normalizeEval = false) {
    let stripped = source.replace(/^#!.*\n/, '');
    if (normalizeEval) {
      stripped = stripCodeFences(stripped.trim());
    }
    const isJs = filePath.endsWith('.js') || filePath.endsWith('.mjs');
    if (normalizeEval) {
      const tsStripped = isJs
        ? stripped
        : sucraseTransform(stripped, {
            transforms: ['typescript'],
            filePath,
            disableESTransforms: true,
          }).code;
      const normalized = normalizeEvalJs(tsStripped);
      const { code } = sucraseTransform(normalized, {
        transforms: ['imports'],
        filePath,
        disableESTransforms: true,
      });
      return lowerUnicodeRegexLiterals(code.replace(/\bimport\.meta\b/g, '__import_meta'));
    }
    const transforms = isJs ? ['imports'] : ['typescript', 'imports'];
    const { code } = sucraseTransform(stripped, { transforms, filePath, disableESTransforms: true });
    return lowerUnicodeRegexLiterals(code.replace(/\bimport\.meta\b/g, '__import_meta'));
  }

  function makeRequire(fromDir) {
    return function require(spec) {
      if (builtins.has(spec)) return builtins.get(spec);
      const resolved = resolveModulePath(spec, fromDir);
      if (moduleCache.has(resolved)) return moduleCache.get(resolved).exports;
      if (resolved.endsWith('.json')) {
        const data = JSON.parse(fs.readFileSync(resolved, 'utf-8'));
        moduleCache.set(resolved, { exports: data });
        return data;
      }
      const mod = { exports: {} };
      moduleCache.set(resolved, mod);
      const source = fs.readFileSync(resolved, 'utf-8');
      const code = transformCode(source, resolved);
      const dir = pathMod.dirname(resolved);
      const fn = new Function(
        'require',
        'exports',
        'module',
        '__import_meta',
        '__filename',
        '__dirname',
        code,
      );
      fn(
        makeRequire(dir),
        mod.exports,
        mod,
        { main: false, url: `file://${resolved}` },
        resolved,
        dir,
      );
      return mod.exports;
    };
  }

  async function execSource(source, filePath, isMain, normalizeEval = false) {
    const code = transformCode(source, filePath, normalizeEval);
    const dir = pathMod.dirname(filePath);
    const mod = { exports: {} };
    const fn = new AsyncFunction(
      'require',
      'exports',
      'module',
      '__import_meta',
      '__filename',
      '__dirname',
      code,
    );
    return await fn(
      makeRequire(dir),
      mod.exports,
      mod,
      { main: isMain, url: `file://${filePath}` },
      filePath,
      dir,
    );
  }

  return { stdout, stderr, fs, pathMod, processObj, tools, execSource };
}

export const run = {
  async run() {
    const rawArgs = getArguments();
    const binName = basenamePath(rawArgs[0] || 'js');
    const rest = rawArgs.slice(1);
    const rt = createRuntime(rawArgs);

    try {
      // 1. `tool` CLI mode (`tool list|describe|call`)
      if (binName === 'tool') {
        const code = runToolCli(rest, rt.tools, rt.stdout, rt.stderr);
        if (code !== 0) exitWithCode(code);
        return;
      }

      // 2. Inline eval / JS CodeMode (`js -e '<code>'`, `bun -e '<code>'`, `js --stdin`)
      if (rest.length === 0 || rest[0] === '--help' || rest[0] === '-h') {
        writeStream(
          rt.stdout,
          `Usage:\n  ${binName} <script.ts|js> [args...]\n  ${binName} -e <code> [args...]\n  ${binName} --stdin [args...]\n`,
        );
        return;
      }
      if (rest[0] === '--version' || rest[0] === '-v') {
        writeStream(rt.stdout, 'molecule-js 0.1.0 (StarlingMonkey)\n');
        return;
      }

      if (rest[0] === '-e' || rest[0] === '--eval' || rest[0] === '--stdin') {
        const isStdin = rest[0] === '--stdin';
        const code = isStdin ? textDecoder.decode(readAllStdin()) : (rest[1] ?? '');
        const scriptArgs = isStdin ? rest.slice(1) : rest.slice(2);
        rt.processObj.argv = [binName, '<eval>', ...scriptArgs];
        const result = await rt.execSource(code, `${rt.processObj.cwd()}/eval.ts`, true, true);
        if (result !== undefined) {
          writeStream(rt.stdout, formatJsonOutput(result) + '\n');
        }
        return;
      }

      // 3. Script execution (`bun [run] <script.ts|js> [args...]`)
      let idx = 0;
      if (rest[0] === 'run' && rest.length > 1) idx = 1;
      const scriptArg = rest[idx];
      const absScript = rt.pathMod.resolve(scriptArg);
      const scriptArgs = rest.slice(idx + 1);
      rt.processObj.argv = [binName, absScript, ...scriptArgs];
      const source = rt.fs.readFileSync(absScript, 'utf-8');
      await rt.execSource(source, absScript, true);
    } catch (err) {
      if (err instanceof ExitSignal) {
        if (err.code !== 0) exitWithCode(err.code);
        return;
      }
      const msg = err instanceof Error ? `${err.name}: ${err.message}${err.stack ? "\n" + err.stack : ""}` : String(err?.payload ?? err);
      writeStream(rt.stderr, `${msg}\n`);
      exitWithCode(1);
    }
  },
};
