"""
SEG-Y Utility Functions
=======================
Conversion routines for IBM floating point, integer encoding,
and other SEG-Y specific data manipulation utilities.
"""

import numpy as np
import struct


def ibm_to_ieee(ibm: np.ndarray) -> np.ndarray:
    """
    Convert IBM 32-bit floating point to IEEE 754 float32.

    IBM float format:
      - Bit 31: sign
      - Bits 30-24: 7-bit exponent (excess-64, base-16)
      - Bits 23-0: 24-bit mantissa (base-16 fraction)

    Parameters
    ----------
    ibm : np.ndarray of uint32
        Array of IBM float values as unsigned 32-bit integers.

    Returns
    -------
    np.ndarray of float32
        IEEE 754 equivalent values.

    Examples
    --------
    >>> raw = np.frombuffer(bytes_data, dtype=">u4")
    >>> floats = ibm_to_ieee(raw)
    """
    ibm = np.asarray(ibm, dtype=np.uint32)

    # Extract sign, exponent, mantissa
    sign = (ibm >> 31) & 0x01
    exponent = (ibm >> 24) & 0x7F
    mantissa = (ibm & 0x00FFFFFF).astype(np.float64)

    # IBM mantissa is a fraction with implicit radix-16
    mantissa = mantissa / (1 << 24)

    # Convert: value = (-1)^sign * 16^(exponent - 64) * mantissa
    result = np.where(
        mantissa == 0,
        0.0,
        ((-1.0) ** sign.astype(np.float64)) *
        np.power(16.0, exponent.astype(np.float64) - 64.0) *
        mantissa
    )
    return result.astype(np.float32)


def ieee_to_ibm(ieee: np.ndarray) -> np.ndarray:
    """
    Convert IEEE 754 float32 to IBM 32-bit floating point.

    Parameters
    ----------
    ieee : np.ndarray of float32
        Array of IEEE float values.

    Returns
    -------
    np.ndarray of uint32
        IBM float representation as unsigned 32-bit integers.
    """
    ieee = np.asarray(ieee, dtype=np.float32)

    # Handle zeros
    ibm = np.zeros(ieee.shape, dtype=np.uint32)
    nonzero = ieee != 0.0

    if not np.any(nonzero):
        return ibm

    val = ieee[nonzero]
    sign = (val < 0).astype(np.uint32)
    val = np.abs(val)

    # Find IEEE exponent and mantissa
    exp = np.floor(np.log(val) / np.log(16)).astype(np.int32)
    mant = val / np.power(16.0, exp.astype(np.float64))

    # Adjust if mantissa >= 1
    overflow = mant >= 1.0
    exp[overflow] += 1
    mant[overflow] /= 16.0

    # Scale mantissa to 24 bits
    mant_int = np.round(mant * (1 << 24)).astype(np.uint32)

    # Clamp mantissa to 24 bits
    mant_int = np.clip(mant_int, 0, 0xFFFFFF)

    ibm_exp = (exp + 64).astype(np.uint32)
    ibm[nonzero] = (sign << 31) | (ibm_exp << 24) | mant_int

    return ibm


def bytes_to_int(raw: bytes, start: int, end: int,
                 endian: str = ">", signed: bool = True) -> int:
    """
    Extract an integer from a byte buffer.

    Parameters
    ----------
    raw : bytes
        The byte buffer.
    start : int
        Start byte (0-indexed).
    end : int
        End byte (exclusive).
    endian : str
        '>' for big-endian, '<' for little-endian.
    signed : bool
        Whether to interpret as signed integer.

    Returns
    -------
    int
    """
    n_bytes = end - start
    val = int.from_bytes(raw[start:end], byteorder="big" if endian == ">" else "little",
                         signed=signed)
    return val


def apply_scalar(value: float, scalar: int) -> float:
    """
    Apply SEG-Y scalar to a coordinate or elevation value.

    SEG-Y convention:
      - Positive scalar: multiply
      - Negative scalar: divide

    Parameters
    ----------
    value : float
        Raw header value.
    scalar : int
        SEG-Y scalar (e.g., scalco, scalel).

    Returns
    -------
    float
        Scaled value.
    """
    if scalar == 0:
        return float(value)
    elif scalar > 0:
        return float(value) * scalar
    else:
        return float(value) / abs(scalar)


def decode_ebcdic_header(raw: bytes) -> str:
    """
    Decode 3200-byte EBCDIC textual header to ASCII string.

    Parameters
    ----------
    raw : bytes
        3200-byte raw textual header.

    Returns
    -------
    str
        Human-readable 40-line × 80-char header text.
    """
    try:
        text = raw.decode("cp500")
    except Exception:
        text = raw.decode("ascii", errors="replace")

    lines = [text[i*80:(i+1)*80] for i in range(40)]
    return "\n".join(lines)


def encode_ebcdic_header(text: str) -> bytes:
    """
    Encode a text string into a 3200-byte EBCDIC textual header.

    Parameters
    ----------
    text : str
        Plain text, up to 40 lines of 80 characters each.

    Returns
    -------
    bytes
        3200-byte EBCDIC encoded header.
    """
    lines = text.split("\n")
    padded = []
    for line in lines[:40]:
        padded.append(line[:80].ljust(80))
    while len(padded) < 40:
        padded.append(" " * 80)
    full_text = "".join(padded)
    return full_text.encode("cp500")


def time_to_sample(time_ms: float, dt_ms: float) -> int:
    """
    Convert a time value to a sample index.

    Parameters
    ----------
    time_ms : float
        Time in milliseconds.
    dt_ms : float
        Sample interval in milliseconds.

    Returns
    -------
    int
        Sample index (zero-based).
    """
    return int(round(time_ms / dt_ms))


def sample_to_time(sample: int, dt_ms: float) -> float:
    """
    Convert a sample index to time in milliseconds.

    Parameters
    ----------
    sample : int
        Sample index (zero-based).
    dt_ms : float
        Sample interval in milliseconds.

    Returns
    -------
    float
        Time in milliseconds.
    """
    return sample * dt_ms


def compute_offset(sx: float, sy: float, gx: float, gy: float) -> float:
    """
    Compute source-receiver offset from coordinates.

    Parameters
    ----------
    sx, sy : float
        Source X, Y coordinates.
    gx, gy : float
        Receiver X, Y coordinates.

    Returns
    -------
    float
        Euclidean offset in the same units as the input coordinates.
    """
    return np.sqrt((gx - sx) ** 2 + (gy - sy) ** 2)


def fold_count(cdp_values: np.ndarray) -> dict:
    """
    Compute fold (number of traces) for each CDP.

    Parameters
    ----------
    cdp_values : np.ndarray
        Array of CDP numbers from trace headers.

    Returns
    -------
    dict
        {cdp_number: fold_count}
    """
    unique, counts = np.unique(cdp_values, return_counts=True)
    return dict(zip(unique.tolist(), counts.tolist()))
