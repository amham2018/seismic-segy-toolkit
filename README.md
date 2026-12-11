# seismic-segy-toolkit

A professional Python toolkit for reading, writing, and quality-controlling **SEG-Y seismic data files** (Rev 1 and Rev 2). Designed for production use in seismic data processing workflows.

## Features

- ✅ **Full SEG-Y Rev 1/Rev 2 support** — textual, binary, and trace headers
- ✅ **IBM float ↔ IEEE float conversion** — correct numerical handling
- ✅ **Memory-efficient streaming** — iterator-based reading for large files
- ✅ **CDP gather extraction** — read traces by CDP number
- ✅ **Header QC tools** — dead/noisy/clipped trace detection, fold maps
- ✅ **SEG-Y writer** — create compliant SEG-Y output from NumPy arrays
- ✅ **Amplitude & frequency statistics** — SNR, dominant frequency, bandwidth

## Installation

```bash
pip install numpy
git clone https://github.com/your-username/seismic-segy-toolkit.git
cd seismic-segy-toolkit
pip install -e .
```

## Quick Start

### Reading a SEG-Y file

```python
from segy_toolkit import SegyReader

reader = SegyReader("seismic_data.segy")
print(reader)
# SegyReader('seismic_data.segy', traces=5000, ns=1000, dt=2.000 ms, format=IBM float)

# Read all traces
data, headers = reader.read_all_traces()
print(data.shape)  # (5000, 1000)

# Memory-efficient iteration
for trace, header in reader.iter_traces():
    cdp = header["cdp"]
    offset = header["offset"]

# Read a single CDP gather
cdp_data, cdp_headers = reader.read_cdp(cdp_number=1234)
```

### Writing a SEG-Y file

```python
from segy_toolkit import SegyWriter
import numpy as np

data = np.random.randn(100, 1000).astype(np.float32)
headers = [{"cdp": i+1, "offset": 0, "iline": 10, "xline": i+1} for i in range(100)]

with SegyWriter("output.segy", ns=1000, dt_us=2000) as writer:
    writer.write_textual_header("C 1 Processed seismic line\nC 2 Project: Demo")
    writer.write_traces(data, headers)
```

### Quality Control

```python
from segy_toolkit import SegyReader, SegyQC

reader = SegyReader("data.segy")
data, headers = reader.read_all_traces()

qc = SegyQC(data, headers, dt=reader.dt)

# Find problematic traces
dead = qc.find_dead_traces()
noisy = qc.find_noisy_traces(n_sigma=5.0)
clipped = qc.find_clipped_traces()

# SNR estimate
snr = qc.signal_to_noise_ratio(
    signal_window=(0.5, 2.5),  # seconds
    noise_window=(0.0, 0.3)
)

# Full report
print(qc.full_report())
```

### Header Utilities

```python
from segy_toolkit.utils import ibm_to_ieee, apply_scalar, fold_count
import numpy as np

# Extract all CDP numbers
cdp_values = reader.get_header_values("cdp")

# Compute fold
fold = fold_count(cdp_values)
print(f"Min fold: {min(fold.values())}, Max fold: {max(fold.values())}")

# Apply coordinate scalar
sx_raw = headers[0]["sx"]
scalco = headers[0]["scalco"]
sx_real = apply_scalar(sx_raw, scalco)
```

## Supported Sample Formats

| Code | Format | Notes |
|------|--------|-------|
| 1 | IBM 32-bit float | Traditional, legacy |
| 2 | 32-bit integer | — |
| 3 | 16-bit integer | — |
| 5 | IEEE 32-bit float | Modern default |
| 6 | IEEE 64-bit float | Double precision |
| 8 | 8-bit integer | — |

## Architecture

```
segy_toolkit/
├── __init__.py       # Public API
├── reader.py         # SegyReader — SEG-Y file reading
├── writer.py         # SegyWriter — SEG-Y file writing
├── header.py         # BinaryHeader, TraceHeader dataclasses
├── qc.py             # SegyQC — quality control tools
└── utils.py          # IBM float conversion, scalars, utilities
```

## Requirements

- Python ≥ 3.8
- NumPy ≥ 1.20

## License

The current version is proprietary. See [LICENSE](LICENSE) for usage terms. Earlier versions retain their original license terms.

## Author

Senior Geophysicist — Seismic Data Processing & Imaging Engineer
