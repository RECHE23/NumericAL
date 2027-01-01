"""Sparse arrays in files: numerical.sparse's save_npz and load_npz, in scipy.sparse's format, NumPy's ``.npz`` archives written and read
without NumPy, and without pickle."""

import math as _math
import os as _os
import sys as _sys

import numerical as _nl
from numerical import _numerical
from numerical._sparse import _foreign, bsr_array, coo_array, csc_array, csr_array, dia_array, sparray

_MAGIC = b"\x93NUMPY"
_OWN = "<" if _sys.byteorder == "little" else ">"
_KINDS = {"bool": "|b1", "int64": _OWN + "i8", "float32": _OWN + "f4", "float64": _OWN + "f8", "complex64": _OWN + "c8", "complex128": _OWN + "c16"}
_KINDS_READ = ("b1", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "f2", "f4", "f8", "c8", "c16")
_FORMATS = {"csr": csr_array, "csc": csc_array, "coo": coo_array, "bsr": bsr_array, "dia": dia_array}


def _npy(descr, shape, data):
    """The bytes of a ``.npy`` file, version 1.0."""
    import struct
    header = f"{{'descr': {descr!r}, 'fortran_order': False, 'shape': {shape!r}, }}"
    header += " " * (-(len(header) + 11) % 64) + "\n"
    return _MAGIC + b"\x01\x00" + struct.pack("<H", len(header)) + header.encode("latin-1") + data


def _of_tensor(values):
    return _npy(_KINDS[values.dtype], values.shape, values.tobytes())


def _parsed(name, content):
    """The array of a ``.npy`` file: a Tensor, or a string of rank 0."""
    import ast
    import re
    import struct
    refusal = f"{name} is not an array of numbers in NumPy's format"
    if content[:6] != _MAGIC or len(content) < 12:
        raise ValueError(refusal)
    long = content[6] >= 2
    start = 12 if long else 10
    end = start + struct.unpack("<I" if long else "<H", content[8:start])[0]
    try:
        header = ast.literal_eval(content[start:end].decode("utf-8" if content[6] >= 3 else "latin-1").strip())
        descr, by_columns, shape = header["descr"], header["fortran_order"], tuple(header["shape"])
    except (ValueError, SyntaxError, KeyError, TypeError) as wrong:
        raise ValueError(refusal) from wrong
    kind = re.fullmatch(r"([<>|=])([a-zA-Z])(\d+)", descr) if isinstance(descr, str) else None
    if kind is None or any(type(extent) is not int or extent < 0 for extent in shape):
        raise ValueError(refusal)
    order, data = kind[1] if kind[1] in "<>" else _OWN, content[end:]
    if kind[2] in "SU" and shape == ():
        return data.decode({"S": "ascii", "U": "utf-32-le" if order == "<" else "utf-32-be"}[kind[2]]).rstrip("\0")
    name, size = kind[2] + kind[3], int(kind[3])
    count = _math.prod(shape)
    if name not in _KINDS_READ:
        raise ValueError(f"{refusal}: its dtype is {descr}")
    if len(data) != count * size:
        raise ValueError(f"{refusal}: it holds {len(data)} bytes for {count} elements")
    if name == "b1":
        values = _numerical._from_bytes("u1", False, data) != 0
    elif name in ("f2", "u8"):
        found = struct.unpack(f"{order}{count}{'e' if name == 'f2' else 'Q'}", data)
        values = _nl.asarray(found, dtype="float32" if name == "f2" else "int64")
    else:
        values = _numerical._from_bytes(name, order != _OWN, data)
    if by_columns and len(shape) > 1:
        return _nl.permute_dims(_nl.reshape(values, shape[::-1]), tuple(reversed(range(len(shape)))))
    return _nl.reshape(values, shape)


def save_npz(file, matrix, compressed=True):
    """Write a sparse array to a ``.npz`` file, as ``scipy.sparse.save_npz``, which reads it too.

    Args:
        file: The name of the file, ``.npz`` added where it does not end with it, or a binary file open for writing.
        matrix: The array, one of scipy.sparse's too.
        compressed: Whether to compress it.

    Examples:
        >>> import io
        >>> from numerical.sparse import csr_array, load_npz, save_npz
        >>> file = io.BytesIO()
        >>> save_npz(file, csr_array([[0.0, 3.0], [4.0, 0.0]]))
        >>> load_npz(file).toarray()
        numerical.Tensor([[0.0, 3.0],
                          [4.0, 0.0]], dtype=float64)
    """
    import zipfile
    if _foreign(matrix):
        matrix = _FORMATS.get(getattr(matrix, "format", None), coo_array)(matrix)
    if not isinstance(matrix, sparray):
        raise TypeError(f"save_npz writes a sparse array, not {type(matrix).__name__}")
    if matrix.format in ("lil", "dok"):  # SciPy has no file of either
        matrix = matrix.tocoo()
    if matrix.format in ("csr", "csc", "bsr"):
        parts = {"indices": matrix.indices, "indptr": matrix.indptr}
    elif matrix.format == "dia":
        parts = {"offsets": matrix.offsets}
    elif matrix.ndim == 2:
        parts = {"row": matrix.row, "col": matrix.col}
    else:
        parts = {"coords": _nl.stack(matrix.coords)}
    parts = {name: _of_tensor(values) for name, values in parts.items()}
    parts["format"] = _npy("|S3", (), matrix.format.encode("ascii"))
    parts["shape"] = _of_tensor(_nl.asarray(matrix.shape, dtype="int64"))
    parts["data"] = _of_tensor(matrix.data)
    parts["_is_array"] = _npy("|b1", (), b"\x01")
    if not hasattr(file, "write"):
        file = _os.fspath(file)
        file = file if file.endswith(".npz") else file + ".npz"
    with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED) as archive:
        for name, content in parts.items():
            entry = zipfile.ZipInfo(name + ".npy")  # of one date: one array, one file
            entry.compress_type = archive.compression
            entry.external_attr = 0o600 << 16
            archive.writestr(entry, content)


def load_npz(file):
    """Read a sparse array from a ``.npz`` file, as ``scipy.sparse.load_npz``: one of :func:`save_npz`'s, or of SciPy's.

    A file of one of SciPy's matrices gives the array of its format. Integers are read as int64, float16 as float32.

    Args:
        file: The name of the file, or a binary file open for reading.

    Returns:
        The array, in the format it was written in.

    Raises:
        OSError: for a file that cannot be read.
        ValueError: for one that holds no sparse array.
    """
    import zipfile
    import zlib
    try:
        with zipfile.ZipFile(file) as archive:
            names = [name for name in archive.namelist() if name.endswith(".npy")]
            try:
                read = [archive.read(name) for name in names]
            except OverflowError as far:  # an offset past what a 32-bit system addresses
                raise zipfile.BadZipFile("an entry past the end of the file") from far
        held = {name[:-4]: _parsed(name, content) for name, content in zip(names, read)}
    except (zipfile.BadZipFile, zlib.error, NotImplementedError, EOFError, RuntimeError) as wrong:  # damaged, or packed or locked as none is
        raise ValueError(f"The file {file} does not contain a sparse array or matrix.") from wrong
    form = held.get("format")
    if form is None or "data" not in held or "shape" not in held:
        raise ValueError(f"The file {file} does not contain a sparse array or matrix.")
    if form not in _FORMATS:
        raise ValueError(f'Unknown format "{form}"')
    names = {"dia": ("offsets",), "coo": ("coords",) if "coords" in held else ("row", "col")}.get(form, ("indices", "indptr"))
    missing = [name for name in names if name not in held]
    if missing:
        raise ValueError(f"The file {file} does not contain a sparse array or matrix: it has no {' nor '.join(missing)}.")
    parts = [held[name] for name in names]
    if form == "coo":
        parts = [tuple(parts[0]) if names == ("coords",) else tuple(parts)]
    return _FORMATS[form]((held["data"], *parts), shape=tuple(held["shape"].tolist()))
