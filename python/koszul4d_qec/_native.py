"""ctypes bindings for the native C++20 koszul4d-qec engine."""
from __future__ import annotations

import ctypes
import platform
from pathlib import Path
from typing import Optional

_LIB: Optional[ctypes.CDLL] = None


def _lib_candidates() -> list[Path]:
    pkg_dir = Path(__file__).resolve().parent
    root_dir = pkg_dir.parent.parent
    sys_name = platform.system()
    if sys_name == "Windows":
        names = ["koszul4d_qec.dll", "libkoszul4d_qec.dll"]
    elif sys_name == "Darwin":
        names = ["libkoszul4d_qec.dylib", "koszul4d_qec.dylib"]
    else:
        names = ["libkoszul4d_qec.so", "koszul4d_qec.so"]
    out: list[Path] = []
    for base in (pkg_dir, root_dir, root_dir / "build"):
        for name in names:
            out.append(base / name)
    return out


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.k4d_cert128_mitm.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.k4d_cert128_mitm.restype = ctypes.c_int

    lib.k4d_decoder_create.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
    ]
    lib.k4d_decoder_create.restype = ctypes.c_void_p

    lib.k4d_decoder_destroy.argtypes = [ctypes.c_void_p]
    lib.k4d_decoder_destroy.restype = None

    lib.k4d_decoder_memory_bytes.argtypes = [ctypes.c_void_p]
    lib.k4d_decoder_memory_bytes.restype = ctypes.c_uint64

    lib.k4d_decode_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.k4d_decode_batch.restype = ctypes.c_int

    lib.k4d_sparse_xor_matmul.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.k4d_sparse_xor_matmul.restype = None

    lib.k4d_has_avx2.argtypes = []
    lib.k4d_has_avx2.restype = ctypes.c_int

    lib.k4d_simd8_create.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.k4d_simd8_create.restype = ctypes.c_void_p

    lib.k4d_simd8_destroy.argtypes = [ctypes.c_void_p]
    lib.k4d_simd8_destroy.restype = None

    lib.k4d_simd8_memory_bytes.argtypes = [ctypes.c_void_p]
    lib.k4d_simd8_memory_bytes.restype = ctypes.c_uint64

    lib.k4d_simd8_decode_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.k4d_simd8_decode_batch.restype = ctypes.c_int

    lib.k4d_quant_create.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.k4d_quant_create.restype = ctypes.c_void_p

    lib.k4d_quant_destroy.argtypes = [ctypes.c_void_p]
    lib.k4d_quant_destroy.restype = None

    lib.k4d_quant_decode_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.k4d_quant_decode_batch.restype = ctypes.c_int
    return lib


def get_native_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    for cand in _lib_candidates():
        if cand.exists():
            _LIB = _bind(ctypes.CDLL(str(cand)))
            return _LIB
    searched = ", ".join(str(p) for p in _lib_candidates())
    raise FileNotFoundError(
        f"Native koszul4d-qec library not found. Build it via `make` (Linux/macOS) or "
        f"`./build_windows.ps1` (Windows). Searched: {searched}"
    )
