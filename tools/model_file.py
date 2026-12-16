"""Read and write the .basalt model file (the layout in include/basalt/core/model_format.hpp).

    w = ModelWriter(path)
    w.add_bytes("meta", json_bytes)
    w.add_file("experts", "/path/experts.bin")        # streamed and hashed while copied
    w.add_chunks("dense", chunk_iterator)             # streamed
    w.close()

    m = ModelFile(path)                               # version 2 only; versions=(1,) for the migration's input
    m.names(); m.section("meta") -> (offset, bytes); m.read("meta") -> bytes; m.verify("dense") -> bool

    append_section(path, "name", "/path/source", new_meta, undo_dir)   # no other section moves or changes
    undo_append(path, undo_dir)
"""
from __future__ import annotations

import hashlib
import os
import struct

MAGIC = b"BASALTMF"
VERSION = 2
MIGRATION = "tools/migrations/basalt_v1_to_v2.py"
SECTION_ALIGN = 2 << 20
HEADER_BYTES = 64 << 10
TENSOR_ALIGN = 4096                            # inside the `gguf` section
HEADER = struct.Struct("<8sIIQ40s")           # 64 bytes
ENTRY = struct.Struct("<64sQQ32s16s")         # 128 bytes
MAX_SECTIONS = (HEADER_BYTES - HEADER.size) // ENTRY.size
COPY_CHUNK = 64 << 20


def _align(n: int) -> int:
    return (n + SECTION_ALIGN - 1) // SECTION_ALIGN * SECTION_ALIGN


class Stream:
    """A part of `add_parts` produced on the fly: `size` bytes yielded by the iterable `chunks`."""

    def __init__(self, size: int, chunks):
        self.size, self.chunks = size, chunks


class ModelWriter:
    """Sections are appended in order; the header and table are written by close()."""

    def __init__(self, path: str, *, exclusive: bool = False):
        self.path = path
        self.f = open(path, "xb" if exclusive else "wb")
        try:
            self.f.write(b"\0" * HEADER_BYTES)
        except BaseException:
            self.f.close()
            raise
        self.entries: list[tuple[str, int, int, bytes]] = []

    def _start(self, name: str) -> int:
        if len(name.encode()) >= 64:
            raise ValueError(f"section name too long: {name}")
        if any(e[0] == name for e in self.entries):
            raise ValueError(f"duplicate section: {name}")
        if len(self.entries) >= MAX_SECTIONS:
            raise ValueError("too many sections")
        off = _align(self.f.tell())
        self.f.write(b"\0" * (off - self.f.tell()))
        return off

    def add_bytes(self, name: str, data: bytes) -> None:
        off = self._start(name)
        self.f.write(data)
        self.entries.append((name, off, len(data), hashlib.sha256(data).digest()))

    def add_file(self, name: str, src: str, offset: int = 0, size: int | None = None) -> None:
        """Copy `size` bytes of `src` from `offset` (the whole rest of the file by default)."""
        off = self._start(name)
        h = hashlib.sha256()
        left = (os.path.getsize(src) - offset) if size is None else size
        n = 0
        with open(src, "rb") as s:
            s.seek(offset)
            while left > 0:
                b = s.read(min(COPY_CHUNK, left))
                if not b:
                    raise IOError(f"{src}: short read")
                h.update(b)
                self.f.write(b)
                left -= len(b)
                n += len(b)
        self.entries.append((name, off, n, h.digest()))

    def add_chunks(self, name: str, chunks) -> int:
        """One section from an iterator of byte chunks (streamed, hashed as written).  Returns its size."""
        off = self._start(name)
        h = hashlib.sha256()
        n = 0
        for b in chunks:
            h.update(b)
            self.f.write(b)
            n += len(b)
        self.entries.append((name, off, n, h.digest()))
        return n

    def add_parts(self, name: str, parts, align: int = TENSOR_ALIGN) -> list[int]:
        """One section of several parts, each at a multiple of `align` (zero padded). A part is bytes, a Stream or
        (src_path, offset, size); returns each part's offset. The hash covers the whole section."""
        off = self._start(name)
        h = hashlib.sha256()
        pos, offsets = 0, []

        def put(b: bytes) -> None:
            nonlocal pos
            h.update(b)
            self.f.write(b)
            pos += len(b)

        for part in parts:
            pad = (-pos) % align
            if pad:
                put(b"\0" * pad)
            offsets.append(pos)
            if isinstance(part, (bytes, bytearray)):
                put(bytes(part))
                continue
            if isinstance(part, Stream):
                n0 = pos
                for b in part.chunks:
                    put(b)
                if pos - n0 != part.size:
                    raise IOError(f"stream part: {pos - n0} bytes, expected {part.size}")
                continue
            src, o, size = part
            left = size
            with open(src, "rb") as s:
                s.seek(o)
                while left > 0:
                    b = s.read(min(COPY_CHUNK, left))
                    if not b:
                        raise IOError(f"{src}: short read")
                    put(b)
                    left -= len(b)
        self.entries.append((name, off, pos, h.digest()))
        return offsets

    def close(self) -> None:
        end = self.f.tell()
        self.f.seek(0)
        self.f.write(HEADER.pack(MAGIC, VERSION, len(self.entries), end, b"\0" * 40))
        for name, off, n, digest in self.entries:
            self.f.write(ENTRY.pack(name.encode(), off, n, digest, b"\0" * 16))
        self.f.close()


def _sync(f) -> None:
    f.flush()
    os.fsync(f.fileno())


def _write_zeros(f, n: int) -> None:
    while n > 0:
        k = min(COPY_CHUNK, n)
        f.write(b"\0" * k)
        n -= k


def append_section(path: str, name: str, src: str, new_meta: bytes, undo_dir: str) -> None:
    """Adds a section to a file without moving or changing any other: the section and `new_meta` go past the file's end,
    then one write replaces the header and table, then the old meta's bytes, now a gap, are zeroed. Until that one write the
    file reads as it did. `undo_dir` (new) keeps what undo_append restores."""
    append_sections(path, {name: src}, new_meta, undo_dir)


def append_sections(path: str, sources: dict[str, str | bytes | Stream], new_meta: bytes, undo_dir: str,
                    *, replace: tuple[str, ...] = ()) -> None:
    """Publish related sections with one header change. Only explicitly named sections may be replaced."""
    m = ModelFile(path)
    if not sources or set(replace) != (sources.keys() & m.sections.keys()) or len(replace) != len(set(replace)):
        raise ValueError(f"{path}: invalid section update")
    for name, src in sources.items():
        if not name or name == "meta" or "\0" in name or len(name.encode()) >= 64:
            raise ValueError(f"{path}: cannot add a section named {name}")
        if not isinstance(src, (bytes, Stream)) and not os.path.isfile(src):
            raise FileNotFoundError(src)
    with open(path, "r+b") as f:
        head = f.read(HEADER_BYTES)
        magic, version, n, file_bytes, reserved = HEADER.unpack_from(head, 0)
        if n + len(sources) - len(replace) > MAX_SECTIONS:
            raise ValueError(f"{path}: the section table is full")
        if os.path.getsize(path) != file_bytes:
            raise ValueError(f"{path}: {os.path.getsize(path)} bytes, its table says {file_bytes}")
        for key in ("meta", *replace):
            if not m.verify(key):
                raise ValueError(f"{path}: its {key} section does not match its hash")
        os.makedirs(undo_dir)
        with open(os.path.join(undo_dir, "header.bin"), "wb") as u:
            u.write(head)
            _sync(u)
        for key in ("meta", *replace):
            with open(os.path.join(undo_dir, _backup_name(key)), "wb") as u:
                u.write(m.read(key))
                _sync(u)

        committed = False
        header_touched = False
        try:
            table = [(k, *v) for k, v in m.sections.items() if k != "meta" and k not in sources]
            f.seek(file_bytes)
            for name, src in {**sources, "meta": new_meta}.items():
                off = _align(f.tell())
                _write_zeros(f, off - f.tell())
                h = hashlib.sha256()
                if isinstance(src, bytes):
                    h.update(src)
                    f.write(src)
                elif isinstance(src, Stream):
                    for b in src.chunks:
                        h.update(b)
                        f.write(b)
                    if f.tell() - off != src.size:
                        raise ValueError(f"{path}: unexpected size for {name}")
                else:
                    with open(src, "rb") as s:
                        while b := s.read(COPY_CHUNK):
                            h.update(b)
                            f.write(b)
                table.append((name, off, f.tell() - off, h.digest()))
            end = f.tell()
            _sync(f)

            new_head = HEADER.pack(magic, version, len(table), end, reserved)
            new_head += b"".join(ENTRY.pack(k.encode(), o, b, d, b"\0" * 16) for k, o, b, d in table)
            new_head = new_head.ljust(HEADER_BYTES, b"\0")
            if replace or len(sources) > 1:
                with open(os.path.join(undo_dir, "headers.sha256"), "wb") as u:
                    u.write(hashlib.sha256(head + new_head).digest())
                    _sync(u)
            header_touched = True
            f.seek(0)
            f.write(new_head)
            _sync(f)
            committed = True
        except BaseException:
            if not committed:
                try:
                    if header_touched:
                        f.seek(0)
                        f.write(head)
                    f.truncate(file_bytes)
                    _sync(f)
                except OSError:
                    pass
            raise

        for key in ("meta", *replace):
            old_off, old_size = m.section(key)
            f.seek(old_off)
            _write_zeros(f, old_size)
        _sync(f)


def _backup_name(key: str) -> str:
    return "meta.bin" if key == "meta" else key.encode().hex() + ".bin"


def undo_append(path: str, undo_dir: str) -> None:
    """Restores the file append_section changed, bit for bit."""
    with open(os.path.join(undo_dir, "header.bin"), "rb") as u:
        head = u.read()
    if len(head) != HEADER_BYTES:
        raise ValueError(f"{undo_dir}: not what append_section kept")
    magic, version, n, file_bytes, _ = HEADER.unpack_from(head, 0)
    if magic != MAGIC or version != VERSION or n > MAX_SECTIONS:
        raise ValueError(f"{undo_dir}: not what append_section kept")
    old_sections: dict[str, tuple[int, int, bytes]] = {}
    for i in range(n):
        raw_name, off, size, digest, _ = ENTRY.unpack_from(head, HEADER.size + i * ENTRY.size)
        old_sections[raw_name.rstrip(b"\0").decode()] = (off, size, digest)
    if "meta" not in old_sections:
        raise ValueError(f"{undo_dir}: not what append_section kept")
    cur = ModelFile(path)
    applied = os.path.join(undo_dir, "headers.sha256")
    batch = os.path.isfile(applied)
    if batch:
        with open(applied, "rb") as u, open(path, "rb") as f:
            if u.read() != hashlib.sha256(head + f.read(HEADER_BYTES)).digest() or not old_sections.keys() <= cur.sections.keys():
                raise ValueError(f"{path}: does not match {undo_dir}")
    restore = []
    for k, (off, size, digest) in old_sections.items():
        if k != "meta" and cur.sections.get(k) == old_sections[k]:
            continue
        if k != "meta" and (not batch or cur.section(k)[0] < file_bytes):
            raise ValueError(f"{path}: does not match {undo_dir} (section {k})")
        backup = _backup_name(k)
        with open(os.path.join(undo_dir, backup), "rb") as u:
            data = u.read()
        if off < HEADER_BYTES or off + size > file_bytes or len(data) != size or hashlib.sha256(data).digest() != digest:
            raise ValueError(f"{undo_dir}: {backup} does not match header.bin")
        restore.append((off, data))
    if not batch and cur.sections != old_sections and (
            len(cur.sections) != len(old_sections) + 1 or "meta" not in cur.sections or cur.section("meta")[0] < file_bytes):
        raise ValueError(f"{path}: does not match {undo_dir}")
    if os.path.getsize(path) < file_bytes:
        raise ValueError(f"{path}: shorter than {undo_dir}'s recorded size ({file_bytes})")
    with open(path, "r+b") as f:
        for off, data in restore:
            f.seek(off)
            f.write(data)
        _sync(f)
        f.seek(0)
        f.write(head)
        _sync(f)
        f.truncate(file_bytes)
        _sync(f)


class ModelFile:
    def __init__(self, path: str, versions: tuple[int, ...] = (VERSION,)):
        self.path = path
        with open(path, "rb") as f:
            head = f.read(HEADER_BYTES)
        magic, version, n, file_bytes, _ = HEADER.unpack_from(head, 0)
        if magic != MAGIC:
            raise ValueError(f"{path}: not a .basalt model file")
        if version not in versions:
            hint = f"; upgrade it with {MIGRATION}" if version < VERSION else ""
            raise ValueError(f"{path}: .basalt version {version}, this build reads version {VERSION}{hint}")
        self.version = version
        if os.path.getsize(path) < file_bytes:
            raise ValueError(f"{path}: truncated ({os.path.getsize(path)} of {file_bytes} bytes)")
        self.sections: dict[str, tuple[int, int, bytes]] = {}
        for i in range(n):
            name, off, size, digest, _ = ENTRY.unpack_from(head, HEADER.size + i * ENTRY.size)
            self.sections[name.rstrip(b"\0").decode()] = (off, size, digest)

    def names(self) -> list[str]:
        return list(self.sections)

    def section(self, name: str) -> tuple[int, int]:
        off, size, _ = self.sections[name]
        return off, size

    def read(self, name: str) -> bytes:
        off, size = self.section(name)
        with open(self.path, "rb") as f:
            f.seek(off)
            return f.read(size)

    def verify(self, name: str) -> bool:
        off, size, digest = self.sections[name]
        h = hashlib.sha256()
        with open(self.path, "rb") as f:
            f.seek(off)
            left = size
            while left > 0:
                b = f.read(min(COPY_CHUNK, left))
                if not b:
                    return False
                h.update(b)
                left -= len(b)
        return h.digest() == digest
