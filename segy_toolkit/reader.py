"""
SEG-Y File Reader
=================
Reads SEG-Y Rev 1 and Rev 2 seismic data files.
Supports IBM float, IEEE float, 16-bit and 32-bit integer formats.
"""

import numpy as np
import struct
import os
from typing import Optional, List, Tuple, Dict, Generator
from .header import BinaryHeader, TraceHeader
from .utils import ibm_to_ieee, bytes_to_int


# SEG-Y standard byte locations for common trace headers
TRACE_HEADER_FIELDS = {
    "tracl":   (1,  4,  "i"),   # Trace sequence number within line
    "tracr":   (5,  8,  "i"),   # Trace sequence number within reel
    "fldr":    (9,  12, "i"),   # Field record number
    "tracf":   (13, 16, "i"),   # Trace number within field record
    "ep":      (17, 20, "i"),   # Energy source point number
    "cdp":     (21, 24, "i"),   # CDP ensemble number
    "cdpt":    (25, 28, "i"),   # Trace number within CDP ensemble
    "trid":    (29, 30, "h"),   # Trace identification code
    "nvs":     (31, 32, "h"),   # Number of vertically summed traces
    "nhs":     (33, 34, "h"),   # Number of horizontally stacked traces
    "duse":    (35, 36, "h"),   # Data use
    "offset":  (37, 40, "i"),   # Distance from source to receiver
    "gelev":   (41, 44, "i"),   # Receiver group elevation
    "selev":   (45, 48, "i"),   # Surface elevation at source
    "sdepth":  (49, 52, "i"),   # Source depth below surface
    "gdel":    (53, 56, "i"),   # Datum elevation at receiver group
    "sdel":    (57, 60, "i"),   # Datum elevation at source
    "swdep":   (61, 64, "i"),   # Water depth at source
    "gwdep":   (65, 68, "i"),   # Water depth at receiver group
    "scalel":  (69, 70, "h"),   # Scalar to apply to elevations/depths
    "scalco":  (71, 72, "h"),   # Scalar to apply to coordinates
    "sx":      (73, 76, "i"),   # Source X coordinate
    "sy":      (77, 80, "i"),   # Source Y coordinate
    "gx":      (81, 84, "i"),   # Group X coordinate
    "gy":      (85, 88, "i"),   # Group Y coordinate
    "counit":  (89, 90, "h"),   # Coordinate units
    "wevel":   (91, 92, "h"),   # Weathering velocity
    "swevel":  (93, 94, "h"),   # Subweathering velocity
    "sut":     (95, 96, "h"),   # Uphole time at source
    "gut":     (97, 98, "h"),   # Uphole time at receiver group
    "sstat":   (99, 100, "h"),  # Source static correction
    "gstat":   (101, 102, "h"), # Group static correction
    "tstat":   (103, 104, "h"), # Total static applied
    "laga":    (105, 106, "h"), # Lag time A
    "lagb":    (107, 108, "h"), # Lag time B
    "delrt":   (109, 110, "h"), # Delay recording time
    "muts":    (111, 112, "h"), # Mute time start
    "mute":    (113, 114, "h"), # Mute time end
    "ns":      (115, 116, "H"), # Number of samples in trace
    "dt":      (117, 118, "H"), # Sample interval in microseconds
    "gain":    (119, 120, "h"), # Gain type of field instruments
    "igc":     (121, 122, "h"), # Instrument gain constant
    "igi":     (123, 124, "h"), # Instrument early or initial gain
    "corr":    (125, 126, "h"), # Correlated
    "sfs":     (127, 128, "h"), # Sweep frequency at start
    "sfe":     (129, 130, "h"), # Sweep frequency at end
    "slen":    (131, 132, "h"), # Sweep length in ms
    "styp":    (133, 134, "h"), # Sweep type
    "stas":    (135, 136, "h"), # Sweep trace taper at start
    "stae":    (137, 138, "h"), # Sweep trace taper at end
    "tatyp":   (139, 140, "h"), # Taper type
    "afilf":   (141, 142, "h"), # Alias filter frequency
    "afils":   (143, 144, "h"), # Alias filter slope
    "nofilf":  (145, 146, "h"), # Notch filter frequency
    "nofils":  (147, 148, "h"), # Notch filter slope
    "lcf":     (149, 150, "h"), # Low-cut frequency
    "hcf":     (151, 152, "h"), # High-cut frequency
    "lcs":     (153, 154, "h"), # Low-cut slope
    "hcs":     (155, 156, "h"), # High-cut slope
    "year":    (157, 158, "h"), # Year data recorded
    "day":     (159, 160, "h"), # Day of year
    "hour":    (161, 162, "h"), # Hour of day
    "minute":  (163, 164, "h"), # Minute of hour
    "sec":     (165, 166, "h"), # Second of minute
    "timbas":  (167, 168, "h"), # Time basis code
    "trwf":    (169, 170, "h"), # Trace weighting factor
    "grnors":  (171, 172, "h"), # Geophone group number of roll switch
    "grnofr":  (173, 174, "h"), # Geophone group number of first trace
    "grnlof":  (175, 176, "h"), # Geophone group number of last trace
    "gaps":    (177, 178, "h"), # Gap size
    "otrav":   (179, 180, "h"), # Overtravel taper code
    "cdpx":    (181, 184, "i"), # X coordinate of CDP
    "cdpy":    (185, 188, "i"), # Y coordinate of CDP
    "iline":   (189, 192, "i"), # Inline number (3D)
    "xline":   (193, 196, "i"), # Crossline number (3D)
    "sp":      (197, 200, "i"), # Shotpoint number
    "scalsp":  (201, 202, "h"), # Scalar to apply to shot point number
    "trunit":  (203, 204, "h"), # Trace value measurement unit
}

# Sample format codes
SAMPLE_FORMAT = {
    1: ("IBM float",    4, None),
    2: ("32-bit int",   4, ">i4"),
    3: ("16-bit int",   2, ">i2"),
    5: ("IEEE float",   4, ">f4"),
    6: ("IEEE double",  8, ">f8"),
    8: ("8-bit int",    1, ">i1"),
}


class SegyReader:
    """
    Reads SEG-Y seismic data files (Rev 1 and Rev 2).

    Parameters
    ----------
    filepath : str
        Path to the SEG-Y file.
    endian : str
        Byte order: '>' for big-endian (default), '<' for little-endian.

    Examples
    --------
    >>> reader = SegyReader("seismic_data.segy")
    >>> data, headers = reader.read_all_traces()
    >>> print(f"Shape: {data.shape}, dt={reader.binary_header.dt} us")
    """

    TEXTUAL_HEADER_SIZE = 3200
    BINARY_HEADER_SIZE = 400
    TRACE_HEADER_SIZE = 240

    def __init__(self, filepath: str, endian: str = ">"):
        self.filepath = filepath
        self.endian = endian
        self._file = None
        self._filesize = os.path.getsize(filepath)

        self.textual_header: str = ""
        self.binary_header: Optional[BinaryHeader] = None
        self._num_traces: Optional[int] = None
        self._ns: Optional[int] = None
        self._dt: Optional[float] = None
        self._sample_format: Optional[int] = None

        self._parse_headers()

    def _parse_headers(self):
        """Parse textual and binary headers from the SEG-Y file."""
        with open(self.filepath, "rb") as f:
            # Read textual (EBCDIC or ASCII) header — 3200 bytes
            raw_text = f.read(self.TEXTUAL_HEADER_SIZE)
            try:
                self.textual_header = raw_text.decode("cp500")  # EBCDIC
            except Exception:
                self.textual_header = raw_text.decode("ascii", errors="replace")

            # Read binary header — 400 bytes
            raw_bin = f.read(self.BINARY_HEADER_SIZE)
            self.binary_header = BinaryHeader.from_bytes(raw_bin, self.endian)

        self._ns = self.binary_header.ns
        self._dt = self.binary_header.dt * 1e-6  # microseconds → seconds
        self._sample_format = self.binary_header.format

        # Compute number of traces
        fmt_info = SAMPLE_FORMAT.get(self._sample_format)
        if fmt_info is None:
            raise ValueError(f"Unsupported sample format code: {self._sample_format}")
        bytes_per_sample = fmt_info[1]
        data_bytes = self._filesize - self.TEXTUAL_HEADER_SIZE - self.BINARY_HEADER_SIZE
        trace_bytes = self.TRACE_HEADER_SIZE + self._ns * bytes_per_sample
        self._num_traces = data_bytes // trace_bytes

    @property
    def num_traces(self) -> int:
        return self._num_traces

    @property
    def ns(self) -> int:
        return self._ns

    @property
    def dt(self) -> float:
        """Sample interval in seconds."""
        return self._dt

    @property
    def time_axis(self) -> np.ndarray:
        """Two-way travel time axis in seconds."""
        return np.arange(self._ns) * self._dt

    def read_trace(self, trace_index: int) -> Tuple[np.ndarray, Dict]:
        """
        Read a single trace by index.

        Parameters
        ----------
        trace_index : int
            Zero-based trace index.

        Returns
        -------
        data : np.ndarray
            Trace amplitude samples.
        header : dict
            Parsed trace header values.
        """
        fmt_info = SAMPLE_FORMAT[self._sample_format]
        bytes_per_sample = fmt_info[1]
        trace_bytes = self.TRACE_HEADER_SIZE + self._ns * bytes_per_sample

        offset = (self.TEXTUAL_HEADER_SIZE + self.BINARY_HEADER_SIZE +
                  trace_index * trace_bytes)

        with open(self.filepath, "rb") as f:
            f.seek(offset)
            raw_hdr = f.read(self.TRACE_HEADER_SIZE)
            raw_data = f.read(self._ns * bytes_per_sample)

        header = self._parse_trace_header(raw_hdr)
        data = self._decode_samples(raw_data, bytes_per_sample)
        return data, header

    def read_all_traces(self) -> Tuple[np.ndarray, List[Dict]]:
        """
        Read all traces into memory.

        Returns
        -------
        data : np.ndarray, shape (num_traces, ns)
            All seismic amplitudes.
        headers : list of dict
            Trace headers for each trace.
        """
        data = np.zeros((self._num_traces, self._ns), dtype=np.float32)
        headers = []
        for i in range(self._num_traces):
            trace, hdr = self.read_trace(i)
            data[i] = trace
            headers.append(hdr)
        return data, headers

    def iter_traces(self) -> Generator[Tuple[np.ndarray, Dict], None, None]:
        """
        Memory-efficient generator that yields (data, header) per trace.

        Yields
        ------
        data : np.ndarray
        header : dict
        """
        for i in range(self._num_traces):
            yield self.read_trace(i)

    def read_cdp(self, cdp_number: int) -> Tuple[np.ndarray, List[Dict]]:
        """
        Read all traces belonging to a specific CDP gather.

        Parameters
        ----------
        cdp_number : int
            Target CDP number.

        Returns
        -------
        data : np.ndarray, shape (n_traces_in_cdp, ns)
        headers : list of dict
        """
        cdp_data = []
        cdp_headers = []
        for trace, hdr in self.iter_traces():
            if hdr.get("cdp") == cdp_number:
                cdp_data.append(trace)
                cdp_headers.append(hdr)
        if not cdp_data:
            raise ValueError(f"No traces found for CDP {cdp_number}")
        return np.array(cdp_data, dtype=np.float32), cdp_headers

    def _parse_trace_header(self, raw: bytes) -> Dict:
        """Parse 240-byte trace header into a dictionary."""
        header = {}
        for field, (start, end, fmt) in TRACE_HEADER_FIELDS.items():
            byte_start = start - 1
            size = end - start + 1 if fmt != "h" and fmt != "H" else 2
            raw_val = raw[byte_start: byte_start + size]
            try:
                val = struct.unpack(self.endian + fmt, raw_val)[0]
            except struct.error:
                val = 0
            header[field] = val
        return header

    def _decode_samples(self, raw: bytes, bytes_per_sample: int) -> np.ndarray:
        """Decode raw bytes to float32 samples."""
        fmt_info = SAMPLE_FORMAT[self._sample_format]
        if self._sample_format == 1:
            # IBM float — requires special conversion
            arr = np.frombuffer(raw, dtype=np.dtype(">u4"))
            return ibm_to_ieee(arr).astype(np.float32)
        elif fmt_info[2] is not None:
            arr = np.frombuffer(raw, dtype=np.dtype(fmt_info[2]))
            return arr.astype(np.float32)
        else:
            raise ValueError(f"Cannot decode format {self._sample_format}")

    def get_header_values(self, field: str) -> np.ndarray:
        """
        Extract a single header field from all traces.

        Parameters
        ----------
        field : str
            Header field name (e.g., 'cdp', 'offset', 'iline').

        Returns
        -------
        np.ndarray
            Array of header values, one per trace.
        """
        if field not in TRACE_HEADER_FIELDS:
            raise KeyError(f"Unknown header field: '{field}'. "
                           f"Available: {list(TRACE_HEADER_FIELDS.keys())}")
        values = []
        for _, hdr in self.iter_traces():
            values.append(hdr[field])
        return np.array(values)

    def __repr__(self):
        return (f"SegyReader('{self.filepath}', "
                f"traces={self.num_traces}, ns={self.ns}, dt={self.dt*1000:.3f} ms, "
                f"format={SAMPLE_FORMAT[self._sample_format][0]})")
