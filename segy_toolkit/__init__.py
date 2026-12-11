"""
seismic-segy-toolkit
====================
A Python toolkit for reading, writing, and quality-controlling SEG-Y seismic data files.

Author: Senior Geophysicist
License: Proprietary. See LICENSE.
"""

from .reader import SegyReader
from .writer import SegyWriter
from .header import TraceHeader, BinaryHeader
from .qc import SegyQC
from .utils import bytes_to_int, ibm_to_ieee, ieee_to_ibm

__version__ = "1.0.0"
__all__ = [
    "SegyReader",
    "SegyWriter",
    "TraceHeader",
    "BinaryHeader",
    "SegyQC",
    "bytes_to_int",
    "ibm_to_ieee",
    "ieee_to_ibm",
]
