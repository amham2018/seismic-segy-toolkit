"""
SEG-Y File Writer
=================
Writes seismic data and headers to SEG-Y Rev 1 format files.
Supports IBM float and IEEE float output formats.
"""

import numpy as np
import struct
import os
from typing import List, Dict, Optional
from .header import BinaryHeader, TraceHeader
from .utils import ieee_to_ibm, encode_ebcdic_header
from .reader import TRACE_HEADER_FIELDS


class SegyWriter:
    """
    Writes seismic data to SEG-Y format.

    Parameters
    ----------
    filepath : str
        Output file path.
    ns : int
        Number of samples per trace.
    dt_us : int
        Sample interval in microseconds (e.g., 2000 for 2 ms).
    sample_format : int
        SEG-Y sample format code:
          1 = IBM float (traditional)
          5 = IEEE float (modern default)
    endian : str
        '>' big-endian (default).

    Examples
    --------
    >>> writer = SegyWriter("output.segy", ns=1000, dt_us=2000)
    >>> writer.write_textual_header("Processing project: Example")
    >>> writer.write_traces(data_array, header_list)
    >>> writer.close()
    """

    TEXTUAL_HEADER_SIZE = 3200
    BINARY_HEADER_SIZE = 400
    TRACE_HEADER_SIZE = 240

    def __init__(self, filepath: str, ns: int, dt_us: int,
                 sample_format: int = 5, endian: str = ">"):
        self.filepath = filepath
        self.ns = ns
        self.dt_us = dt_us
        self.sample_format = sample_format
        self.endian = endian
        self._file = open(filepath, "wb")
        self._trace_count = 0
        self._textual_written = False
        self._binary_written = False

    def write_textual_header(self, text: str = ""):
        """
        Write the 3200-byte EBCDIC textual header.

        Parameters
        ----------
        text : str
            Header text. Will be formatted to 40 lines × 80 chars.
        """
        if not text:
            text = (
                "C 1 SEG-Y OUTPUT FILE\n"
                "C 2 Written by seismic-segy-toolkit\n"
                "C 3 \n" * 37
            )
        raw = encode_ebcdic_header(text)
        self._file.write(raw)
        self._textual_written = True

    def write_binary_header(self, fold: int = 1, tsort: int = 1):
        """
        Write the 400-byte binary file header.

        Parameters
        ----------
        fold : int
            CDP fold.
        tsort : int
            Trace sorting code (1=as recorded, 2=CDP ensemble, etc.)
        """
        if not self._textual_written:
            self.write_textual_header()

        bh = BinaryHeader()
        bh.hdt = self.dt_us
        bh.dto = self.dt_us
        bh.hns = self.ns
        bh.nso = self.ns
        bh.format = self.sample_format
        bh.fold = fold
        bh.tsort = tsort
        bh.revn = 0x0100  # Rev 1

        self._file.write(bh.to_bytes(self.endian))
        self._binary_written = True

    def write_trace(self, data: np.ndarray, header: Optional[Dict] = None):
        """
        Write a single seismic trace with its header.

        Parameters
        ----------
        data : np.ndarray, shape (ns,)
            Trace amplitude samples.
        header : dict, optional
            Trace header field values. Missing fields default to 0.
        """
        if not self._binary_written:
            self.write_binary_header()

        if len(data) != self.ns:
            raise ValueError(f"Trace length {len(data)} != expected {self.ns}")

        # Write trace header
        raw_hdr = self._encode_trace_header(header or {})
        self._file.write(raw_hdr)

        # Write samples
        raw_data = self._encode_samples(data.astype(np.float32))
        self._file.write(raw_data)

        self._trace_count += 1

    def write_traces(self, data: np.ndarray, headers: Optional[List[Dict]] = None):
        """
        Write multiple traces at once.

        Parameters
        ----------
        data : np.ndarray, shape (n_traces, ns)
            All trace amplitudes.
        headers : list of dict, optional
            Header values per trace.
        """
        n_traces = data.shape[0]
        if headers is None:
            headers = [{} for _ in range(n_traces)]

        for i in range(n_traces):
            self.write_trace(data[i], headers[i])

    def _encode_trace_header(self, header: Dict) -> bytes:
        """Encode trace header dict to 240 bytes."""
        buf = bytearray(self.TRACE_HEADER_SIZE)

        # Always set ns and dt
        header = dict(header)
        header.setdefault("ns", self.ns)
        header.setdefault("dt", self.dt_us)
        header.setdefault("tracl", self._trace_count + 1)
        header.setdefault("trid", 1)

        for field, (start, end, fmt) in TRACE_HEADER_FIELDS.items():
            val = header.get(field, 0)
            byte_start = start - 1
            size = struct.calcsize(fmt)
            try:
                struct.pack_into(self.endian + fmt, buf, byte_start, val)
            except (struct.error, Exception):
                pass  # Skip fields that can't be packed

        return bytes(buf)

    def _encode_samples(self, data: np.ndarray) -> bytes:
        """Encode float32 samples to bytes in the target format."""
        if self.sample_format == 5:
            # IEEE float
            return data.astype(np.dtype(self.endian + "f4")).tobytes()
        elif self.sample_format == 1:
            # IBM float
            ibm = ieee_to_ibm(data)
            return ibm.astype(np.dtype(self.endian + "u4")).tobytes()
        elif self.sample_format == 2:
            # 32-bit int
            return data.astype(np.dtype(self.endian + "i4")).tobytes()
        elif self.sample_format == 3:
            # 16-bit int
            return data.astype(np.dtype(self.endian + "i2")).tobytes()
        else:
            raise ValueError(f"Unsupported write format: {self.sample_format}")

    def close(self):
        """Flush and close the output file."""
        if self._file and not self._file.closed:
            self._file.flush()
            self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __repr__(self):
        return (f"SegyWriter('{self.filepath}', ns={self.ns}, "
                f"dt={self.dt_us}us, traces_written={self._trace_count})")
