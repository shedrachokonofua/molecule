import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import test from 'node:test';

const MAX_READ_FILE_BYTES = 16 * 1024 * 1024;
const enc = new TextEncoder();

const state = {
  args: ['js', '-e', 'return await globalThis.__runTest()'],
  files: new Map(),
  stdin: null,
  stdout: [],
  stderr: [],
  exitCode: 0,
};

function makeStubModule(code) {
  return {
    format: 'module',
    source: code,
    shortCircuit: true,
  };
}

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (
      specifier.startsWith('wasi:') ||
      specifier.startsWith('molecule:') ||
      specifier === 'acorn' ||
      specifier === 'sucrase'
    ) {
      return { url: `molecule-test:${specifier}`, shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
  load(url, context, nextLoad) {
    if (!url.startsWith('molecule-test:')) return nextLoad(url, context);
    const id = url.slice('molecule-test:'.length);
    switch (id) {
      case 'wasi:cli/environment@0.2.12':
        return makeStubModule(`
          export const getArguments = () => globalThis.__testState.args;
          export const getEnvironment = () => [['PWD', '/work'], ['HOME', '/work']];
          export const initialCwd = () => '/work';
        `);
      case 'wasi:cli/exit@0.2.12':
        return makeStubModule(`
          export const exitWithCode = (code) => {
            globalThis.__testState.exitCode = code;
            throw Object.assign(new Error('exit:' + code), { __isTestExit: true });
          };
        `);
      case 'wasi:cli/stdin@0.2.12':
        return makeStubModule(`
          export const getStdin = () => ({
            blockingRead(len) {
              const s = globalThis.__testState.stdin;
              if (!s) return new Uint8Array(0);
              return s.blockingRead(len);
            },
          });
        `);
      case 'wasi:cli/stdout@0.2.12':
        return makeStubModule(`
          export const getStdout = () => ({
            blockingWriteAndFlush(chunk) { globalThis.__testState.stdout.push(new Uint8Array(chunk)); },
          });
        `);
      case 'wasi:cli/stderr@0.2.12':
        return makeStubModule(`
          export const getStderr = () => ({
            blockingWriteAndFlush(chunk) { globalThis.__testState.stderr.push(new Uint8Array(chunk)); },
          });
        `);
      case 'wasi:clocks/monotonic-clock@0.2.12':
        return makeStubModule(`
          export const subscribeDuration = () => ({ block() {} });
          export const now = () => 0n;
        `);
      case 'wasi:filesystem/preopens@0.2.12':
        return makeStubModule(`
          export const getDirectories = () => [[globalThis.__testRootDir, '/work']];
        `);
      case 'molecule:tools/call@0.1.0':
        return makeStubModule(`
          export const list = () => [];
          export const invoke = () => { throw new Error('unused'); };
          export const invokeBatch = () => [];
        `);
      case 'acorn':
        return makeStubModule(`
          export const parse = () => { throw new Error('stub'); };
        `);
      case 'sucrase':
        return makeStubModule(`
          export const transform = (code) => ({ code });
        `);
      default:
        throw new Error(`Unexpected stub import: ${id}`);
    }
  },
});

function makeSyntheticFile(actualSize, { statSize = BigInt(actualSize), statThrows = false, type = 'regular-file' } = {}) {
  const entry = {
    actualSize,
    statCalls: 0,
    readCalls: 0,
    bytesRead: 0,
    readRanges: [],
    disposed: 0,
    stat() {
      entry.statCalls++;
      if (statThrows) throw { payload: 'not-supported' };
      return { type, size: statSize };
    },
    read(len, offset) {
      entry.readCalls++;
      if (type === 'directory') throw { payload: 'is-directory' };
      const start = Number(offset);
      const req = Number(len);
      if (start >= actualSize) return [new Uint8Array(0), true];
      const end = Math.min(actualSize, start + req);
      const count = end - start;
      const buf = new Uint8Array(count);
      for (let i = 0; i < count; i++) {
        buf[i] = (start + i) & 0xff;
      }
      entry.bytesRead += count;
      entry.readRanges.push([start, end]);
      return [buf, end >= actualSize];
    },
    [Symbol.dispose]() {
      entry.disposed++;
    },
  };
  return entry;
}

function makeTextFile(text) {
  const bytes = enc.encode(text);
  return {
    statCalls: 0,
    readCalls: 0,
    bytesRead: 0,
    stat() {
      this.statCalls++;
      return { type: 'regular-file', size: BigInt(bytes.length) };
    },
    read(len, offset) {
      this.readCalls++;
      const start = Number(offset);
      if (start >= bytes.length) return [new Uint8Array(0), true];
      const end = Math.min(bytes.length, start + Number(len));
      this.bytesRead += end - start;
      return [bytes.slice(start, end), end >= bytes.length];
    },
    [Symbol.dispose]() {},
  };
}

globalThis.__testState = state;
globalThis.__testRootDir = {
  openAt(_pathFlags, rel) {
    const file = state.files.get(rel);
    if (!file) throw { payload: 'no-entry' };
    return file;
  },
  statAt(_pathFlags, rel) {
    const file = state.files.get(rel);
    if (!file) throw { payload: 'no-entry' };
    return file.stat();
  },
};

const { run } = await import('../src/app.mjs');

async function execute(fn) {
  state.stdout = [];
  state.stderr = [];
  state.exitCode = 0;
  state.stdin = null;
  state.files.clear();
  globalThis.__runTest = fn;
  try {
    await run.run();
  } catch (err) {
    if (!err?.__isTestExit) throw err;
  }
  const dec = new TextDecoder();
  const stdout = state.stdout.map((c) => dec.decode(c)).join('');
  const stderr = state.stderr.map((c) => dec.decode(c)).join('');
  assert.equal(state.exitCode, 0, `unexpected exit ${state.exitCode}, stderr:\n${stderr}`);
  return { stdout, stderr };
}

test('oversized file fails fast at stat preflight without reading bytes', async () => {
  const size = 64 * 1024 * 1024;
  const archive = makeSyntheticFile(size);

  await execute(async () => {
    state.files.set('repo-head.tar.gz', archive);

    const checkErr = (err) => {
      assert.ok(err instanceof RangeError, `expected RangeError, got ${err}`);
      assert.equal(err.code, 'ERR_FS_FILE_TOO_LARGE');
      assert.equal(err.size, size);
      assert.equal(err.maxBytes, MAX_READ_FILE_BYTES);
      assert.match(err.message, /repo-head\.tar\.gz/);
      assert.match(err.message, /67108864 bytes \(64 MiB\)/);
      assert.match(err.message, /16777216 bytes \(16 MiB\)/);
      assert.match(err.message, /fs\.openSync \+ fs\.readSync \+ fs\.closeSync/);
      return true;
    };

    assert.throws(() => fs.readFileSync('/work/repo-head.tar.gz'), checkErr);
    assert.throws(() => fs.readFileSync('/work/repo-head.tar.gz', 'utf-8'), checkErr);
    await assert.rejects(() => fs.promises.readFile('/work/repo-head.tar.gz'), checkErr);
    await assert.rejects(() => Bun.file('/work/repo-head.tar.gz').bytes(), checkErr);
    await assert.rejects(() => Bun.file('/work/repo-head.tar.gz').text(), checkErr);
    assert.equal(Bun.file('/work/repo-head.tar.gz').size, size);

    const fd = fs.openSync('/work/repo-head.tar.gz', 'r');
    try {
      assert.throws(() => fs.readFileSync(fd), checkErr);
    } finally {
      fs.closeSync(fd);
    }
  });

  assert.equal(archive.readCalls, 0);
  assert.equal(archive.bytesRead, 0);
});

test('running byte cap aborts oversized reads when stat is unavailable or under-reports', async () => {
  const noStat = makeSyntheticFile(MAX_READ_FILE_BYTES + 1024 * 1024, { statThrows: true });
  const staleStat = makeSyntheticFile(MAX_READ_FILE_BYTES + 4 * 1024 * 1024, { statSize: 1024n });

  await execute(async () => {
    state.files.set('nostat.tar.gz', noStat);
    state.files.set('growing.tar.gz', staleStat);

    const checkStreamErr = (path) => (err) => {
      assert.ok(err instanceof RangeError);
      assert.equal(err.code, 'ERR_FS_FILE_TOO_LARGE');
      assert.equal(err.path, path);
      assert.equal(err.maxBytes, MAX_READ_FILE_BYTES);
      assert.match(err.message, /more than 16777216 bytes \(16 MiB\)/);
      assert.match(err.message, /16777217 bytes/);
      return true;
    };

    assert.throws(() => fs.readFileSync('/work/nostat.tar.gz'), checkStreamErr('/work/nostat.tar.gz'));
    assert.throws(() => fs.readFileSync('/work/growing.tar.gz'), checkStreamErr('/work/growing.tar.gz'));
  });

  assert.equal(noStat.bytesRead, MAX_READ_FILE_BYTES + 1);
  assert.equal(staleStat.bytesRead, MAX_READ_FILE_BYTES + 1);
});

test('stdin read enforces the running byte cap', async () => {
  let pos = 0;
  const totalLimit = MAX_READ_FILE_BYTES + 512 * 1024;
  let bytesRead = 0;

  await execute(async () => {
    state.stdin = {
      blockingRead(len) {
        const req = Number(len);
        if (pos >= totalLimit) return new Uint8Array(0);
        const take = Math.min(req, totalLimit - pos);
        pos += take;
        bytesRead += take;
        return new Uint8Array(take);
      },
    };

    assert.throws(
      () => fs.readFileSync(0),
      (err) => {
        assert.ok(err instanceof RangeError);
        assert.equal(err.code, 'ERR_FS_FILE_TOO_LARGE');
        assert.equal(err.path, '<stdin>');
        return true;
      },
    );
  });

  assert.equal(bytesRead, MAX_READ_FILE_BYTES + 1);
});

test('exact cap succeeds and cap + 1 fails at preflight', async () => {
  const exact = makeSyntheticFile(MAX_READ_FILE_BYTES);
  const overByOne = makeSyntheticFile(MAX_READ_FILE_BYTES + 1);

  await execute(async () => {
    state.files.set('exact.bin', exact);
    state.files.set('over.bin', overByOne);

    const data = fs.readFileSync('/work/exact.bin');
    assert.equal(data.length, MAX_READ_FILE_BYTES);
    assert.equal(data[0], 0);
    assert.equal(data[data.length - 1], (MAX_READ_FILE_BYTES - 1) & 0xff);

    assert.throws(
      () => fs.readFileSync('/work/over.bin'),
      (err) => err instanceof RangeError && err.code === 'ERR_FS_FILE_TOO_LARGE',
    );
  });

  assert.equal(exact.bytesRead, MAX_READ_FILE_BYTES);
  assert.equal(overByOne.readCalls, 0);
});

test('bounded range reads via openSync/readSync/closeSync succeed on oversized files', async () => {
  const size = 64 * 1024 * 1024;
  const archive = makeSyntheticFile(size);

  await execute(async () => {
    state.files.set('repo-head.tar.gz', archive);

    const fd = fs.openSync('/work/repo-head.tar.gz', 'r');
    try {
      const header = new Uint8Array(128);
      const nHeader = fs.readSync(fd, header, 0, header.length, 0);
      assert.equal(nHeader, 128);
      assert.equal(header[0], 0);
      assert.equal(header[127], 127);

      const tailOffset = size - 64;
      const tail = new Uint8Array(64);
      const nTail = fs.readSync(fd, tail, 0, tail.length, tailOffset);
      assert.equal(nTail, 64);
      assert.equal(tail[0], tailOffset & 0xff);
      assert.equal(tail[63], (size - 1) & 0xff);

      const seqA = new Uint8Array(10);
      const seqB = new Uint8Array(10);
      assert.equal(fs.readSync(fd, seqA, 0, 10, null), 10);
      assert.equal(fs.readSync(fd, seqB, 0, 10, null), 10);
      assert.equal(seqA[0], 0);
      assert.equal(seqB[0], 10);
    } finally {
      fs.closeSync(fd);
    }
  });

  assert.equal(archive.bytesRead, 128 + 64 + 10 + 10);
  assert.equal(archive.disposed, 1);
});

test('normal files succeed and directories still report EISDIR', async () => {
  const note = makeTextFile('hello molecule');
  const dir = makeSyntheticFile(128 * 1024 * 1024, { type: 'directory' });

  await execute(async () => {
    state.files.set('note.txt', note);
    state.files.set('subdir', dir);

    assert.equal(fs.readFileSync('/work/note.txt', 'utf-8'), 'hello molecule');
    assert.equal(await fs.promises.readFile('/work/note.txt', 'utf-8'), 'hello molecule');
    assert.equal(await Bun.file('/work/note.txt').text(), 'hello molecule');

    assert.throws(
      () => fs.readFileSync('/work/subdir'),
      (err) => err.code === 'EISDIR',
    );
  });
});
