"""Local example helper, protocol v1; not an installed/released Melder package."""
import os
import struct

import pyarrow as pa

EOS = b"\xff\xff\xff\xff\x00\x00\x00\x00"


def environment(role, datasets):
    if os.environ.get("MELDER_IO_VERSION") != "1":
        raise ValueError("requires MELDER_IO_VERSION=1")
    if os.environ.get("MELDER_IO_ROLE") != role:
        raise ValueError("incorrect connector role")
    dataset = os.environ.get("MELDER_IO_DATASET")
    if dataset not in datasets or not os.environ.get("MELDER_IO_RUN_ID"):
        raise ValueError("invalid dataset or missing run ID")
    return dataset, os.environ["MELDER_IO_RUN_ID"]


def exact(stream, size):
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            raise ValueError("truncated IPC stream (missing explicit EOS)")
        data.extend(chunk)
    return bytes(data)


def strict_batches(stream, max_message=32 * 1024 * 1024):
    """Read modern encapsulated messages; PyArrow alone accepts premature EOF.

    A bounded message reader retains only schema and the current record batch.
    Dictionary messages are intentionally unsupported in this example.
    """
    schema = None
    while True:
        prefix = exact(stream, 8)
        marker, length = struct.unpack("<II", prefix)
        if marker != 0xFFFFFFFF:
            raise ValueError("modern IPC continuation marker required")
        if length == 0:
            if schema is None:
                raise ValueError("missing schema")
            if stream.read(1):
                raise ValueError("trailing bytes after EOS")
            return
        if length > max_message:
            raise ValueError("IPC metadata exceeds bound")
        metadata = exact(stream, length)
        # Read metadata with a synthetic empty body to discover the body size
        # using FlatBuffers' stable Message.bodyLength field (slot 3).
        root = struct.unpack_from("<I", metadata)[0]
        vtable = root - struct.unpack_from("<i", metadata, root)[0]
        vlen = struct.unpack_from("<H", metadata, vtable)[0]
        slot = struct.unpack_from("<H", metadata, vtable + 10)[0] if vlen >= 12 else 0
        body_size = struct.unpack_from("<q", metadata, root + slot)[0] if slot else 0
        if not 0 <= body_size <= max_message:
            raise ValueError("IPC body exceeds bound")
        message = pa.ipc.read_message(pa.BufferReader(prefix + metadata + exact(stream, body_size)))
        if message.type == "schema" and schema is None:
            schema = pa.ipc.read_schema(message)
        elif message.type == "record batch" and schema is not None:
            batch = pa.ipc.read_record_batch(message, schema)
            if batch.num_rows > 4096 or batch.nbytes > 16 * 1024 * 1024:
                raise ValueError("batch exceeds row/byte bound")
            yield batch
        else:
            raise ValueError("unexpected IPC message (dictionary encoding unsupported)")
