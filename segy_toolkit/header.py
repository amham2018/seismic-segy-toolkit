"""
SEG-Y Header Structures
=======================
Binary and trace header parsing for SEG-Y Rev 1/Rev 2 files.
"""

import struct
import numpy as np
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class BinaryHeader:
    """
    SEG-Y Binary File Header (400 bytes).

    All byte locations follow SEG-Y Rev 1 standard.
    """
    jobid: int = 0       # Bytes 3201-3204: Job identification number
    lino: int = 0        # Bytes 3205-3208: Line number
    reno: int = 0        # Bytes 3209-3212: Reel number
    ntrpr: int = 0       # Bytes 3213-3214: Number of data traces per record
    nart: int = 0        # Bytes 3215-3216: Number of auxiliary traces per record
    hdt: int = 0         # Bytes 3217-3218: Sample interval (us) in this file
    dto: int = 0         # Bytes 3219-3220: Sample interval (us) of original field recording
    hns: int = 0         # Bytes 3221-3222: Number of samples per trace in this file
    nso: int = 0         # Bytes 3223-3224: Number of samples per trace of original field recording
    format: int = 1      # Bytes 3225-3226: Data sample format code
    fold: int = 0        # Bytes 3227-3228: CDP fold
    tsort: int = 0       # Bytes 3229-3230: Trace sorting code
    vscode: int = 0      # Bytes 3231-3232: Vertical sum code
    hsfs: int = 0        # Bytes 3233-3234: Sweep frequency at start
    hsfe: int = 0        # Bytes 3235-3236: Sweep frequency at end
    hslen: int = 0       # Bytes 3237-3238: Sweep length (ms)
    hstyp: int = 0       # Bytes 3239-3240: Sweep type
    schn: int = 0        # Bytes 3241-3242: Trace number of sweep channel
    hstas: int = 0       # Bytes 3243-3244: Sweep trace taper at start (ms)
    hstae: int = 0       # Bytes 3245-3246: Sweep trace taper at end (ms)
    htatyp: int = 0      # Bytes 3247-3248: Taper type
    hcorr: int = 0       # Bytes 3249-3250: Correlated data traces
    bgrcv: int = 0       # Bytes 3251-3252: Binary gain recovered
    rcvm: int = 0        # Bytes 3253-3254: Amplitude recovery method
    mfeet: int = 1       # Bytes 3255-3256: Measurement system (1=meters, 2=feet)
    polyt: int = 0       # Bytes 3257-3258: Impulse signal polarity
    vpol: int = 0        # Bytes 3259-3260: Vibratory polarity code
    # Rev 2 extensions
    extnd: int = 0       # Bytes 3501-3502: Number of 3200-byte ext textual headers
    revn: int = 0x0100   # Bytes 3501-3502: SEG-Y Format Revision Number

    @property
    def ns(self) -> int:
        """Number of samples per trace."""
        return self.hns

    @property
    def dt(self) -> int:
        """Sample interval in microseconds."""
        return self.hdt

    @classmethod
    def from_bytes(cls, raw: bytes, endian: str = ">") -> "BinaryHeader":
        """
        Parse binary header from 400 bytes.

        Parameters
        ----------
        raw : bytes
            400-byte binary header block.
        endian : str
            '>' big-endian (default), '<' little-endian.
        """
        e = endian
        h = cls()
        h.jobid  = struct.unpack_from(e + "i", raw, 0)[0]
        h.lino   = struct.unpack_from(e + "i", raw, 4)[0]
        h.reno   = struct.unpack_from(e + "i", raw, 8)[0]
        h.ntrpr  = struct.unpack_from(e + "h", raw, 12)[0]
        h.nart   = struct.unpack_from(e + "h", raw, 14)[0]
        h.hdt    = struct.unpack_from(e + "H", raw, 16)[0]
        h.dto    = struct.unpack_from(e + "H", raw, 18)[0]
        h.hns    = struct.unpack_from(e + "H", raw, 20)[0]
        h.nso    = struct.unpack_from(e + "H", raw, 22)[0]
        h.format = struct.unpack_from(e + "h", raw, 24)[0]
        h.fold   = struct.unpack_from(e + "h", raw, 26)[0]
        h.tsort  = struct.unpack_from(e + "h", raw, 28)[0]
        h.mfeet  = struct.unpack_from(e + "h", raw, 54)[0]
        h.revn   = struct.unpack_from(e + "H", raw, 300)[0]

        # Default format to IEEE float if invalid
        if h.format not in (1, 2, 3, 5, 6, 8):
            h.format = 5

        # Default ns if missing
        if h.hns == 0:
            h.hns = h.nso

        return h

    def to_bytes(self, endian: str = ">") -> bytes:
        """Serialize binary header to 400 bytes."""
        buf = bytearray(400)
        e = endian
        struct.pack_into(e + "i", buf, 0,  self.jobid)
        struct.pack_into(e + "i", buf, 4,  self.lino)
        struct.pack_into(e + "i", buf, 8,  self.reno)
        struct.pack_into(e + "h", buf, 12, self.ntrpr)
        struct.pack_into(e + "h", buf, 14, self.nart)
        struct.pack_into(e + "H", buf, 16, self.hdt)
        struct.pack_into(e + "H", buf, 18, self.dto)
        struct.pack_into(e + "H", buf, 20, self.hns)
        struct.pack_into(e + "H", buf, 22, self.nso)
        struct.pack_into(e + "h", buf, 24, self.format)
        struct.pack_into(e + "h", buf, 26, self.fold)
        struct.pack_into(e + "h", buf, 28, self.tsort)
        struct.pack_into(e + "H", buf, 300, self.revn)
        return bytes(buf)

    def __repr__(self):
        return (f"BinaryHeader(ns={self.hns}, dt={self.hdt}us, "
                f"format={self.format}, fold={self.fold})")


@dataclass
class TraceHeader:
    """
    Convenience wrapper for a parsed SEG-Y trace header dictionary.
    Provides attribute-style access to header fields.
    """
    _data: Dict = field(default_factory=dict)

    def __getattr__(self, name: str):
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(f"TraceHeader has no field '{name}'")

    def __setattr__(self, name: str, value):
        if name == "_data":
            super().__setattr__(name, value)
        else:
            self._data[name] = value

    def get(self, key: str, default=None):
        return self._data.get(key, default)

    def keys(self):
        return self._data.keys()

    def items(self):
        return self._data.items()

    @classmethod
    def from_dict(cls, d: Dict) -> "TraceHeader":
        obj = cls()
        obj._data = d
        return obj

    def to_dict(self) -> Dict:
        return dict(self._data)

    @property
    def source_coord(self):
        """(sx, sy) as a tuple."""
        return (self._data.get("sx", 0), self._data.get("sy", 0))

    @property
    def receiver_coord(self):
        """(gx, gy) as a tuple."""
        return (self._data.get("gx", 0), self._data.get("gy", 0))

    @property
    def cdp_coord(self):
        """(cdpx, cdpy) as a tuple."""
        return (self._data.get("cdpx", 0), self._data.get("cdpy", 0))

    def __repr__(self):
        cdp = self._data.get("cdp", "?")
        offset = self._data.get("offset", "?")
        ns = self._data.get("ns", "?")
        return f"TraceHeader(cdp={cdp}, offset={offset}, ns={ns})"
