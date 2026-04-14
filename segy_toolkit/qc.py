"""
SEG-Y Quality Control (QC)
===========================
Tools for assessing data quality: dead traces, amplitude statistics,
fold maps, header consistency checks, and noise level estimation.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
import warnings


class SegyQC:
    """
    Quality control toolkit for SEG-Y seismic data.

    Parameters
    ----------
    data : np.ndarray, shape (n_traces, ns)
        Seismic amplitude data.
    headers : list of dict
        Corresponding trace headers.
    dt : float
        Sample interval in seconds.

    Examples
    --------
    >>> qc = SegyQC(data, headers, dt=0.002)
    >>> report = qc.full_report()
    >>> print(report)
    """

    def __init__(self, data: np.ndarray, headers: List[Dict], dt: float):
        self.data = np.asarray(data, dtype=np.float32)
        self.headers = headers
        self.dt = dt
        self.n_traces, self.ns = self.data.shape

    # ------------------------------------------------------------------
    # Dead / noisy trace detection
    # ------------------------------------------------------------------

    def find_dead_traces(self, threshold: float = 1e-10) -> np.ndarray:
        """
        Identify dead (zero or near-zero amplitude) traces.

        Parameters
        ----------
        threshold : float
            RMS amplitude below which a trace is considered dead.

        Returns
        -------
        np.ndarray of int
            Indices of dead traces.
        """
        rms = np.sqrt(np.mean(self.data ** 2, axis=1))
        return np.where(rms < threshold)[0]

    def find_noisy_traces(self, n_sigma: float = 5.0) -> np.ndarray:
        """
        Identify anomalously high-amplitude (noisy / spiked) traces.

        Parameters
        ----------
        n_sigma : float
            Number of standard deviations above the median RMS.

        Returns
        -------
        np.ndarray of int
            Indices of noisy traces.
        """
        rms = np.sqrt(np.mean(self.data ** 2, axis=1))
        median_rms = np.median(rms)
        std_rms = np.std(rms)
        return np.where(rms > median_rms + n_sigma * std_rms)[0]

    def find_clipped_traces(self, clip_fraction: float = 0.01) -> np.ndarray:
        """
        Identify traces with clipped amplitudes.
        Checks if a suspiciously large fraction of samples share the same
        maximum absolute value (suggesting ADC clipping).

        Parameters
        ----------
        clip_fraction : float
            Fraction of samples at max amplitude to flag as clipped.

        Returns
        -------
        np.ndarray of int
            Indices of likely-clipped traces.
        """
        clipped = []
        for i, trace in enumerate(self.data):
            max_val = np.max(np.abs(trace))
            if max_val == 0:
                continue
            frac = np.sum(np.abs(trace) == max_val) / self.ns
            if frac > clip_fraction:
                clipped.append(i)
        return np.array(clipped, dtype=int)

    # ------------------------------------------------------------------
    # Amplitude statistics
    # ------------------------------------------------------------------

    def amplitude_statistics(self) -> Dict:
        """
        Compute per-trace and global amplitude statistics.

        Returns
        -------
        dict with keys:
            'rms', 'peak', 'mean', 'std', 'global_rms', 'global_peak'
        """
        rms = np.sqrt(np.mean(self.data ** 2, axis=1))
        peak = np.max(np.abs(self.data), axis=1)
        mean = np.mean(self.data, axis=1)
        std = np.std(self.data, axis=1)

        return {
            "rms": rms,
            "peak": peak,
            "mean": mean,
            "std": std,
            "global_rms": float(np.sqrt(np.mean(self.data ** 2))),
            "global_peak": float(np.max(np.abs(self.data))),
            "global_mean": float(np.mean(self.data)),
        }

    def signal_to_noise_ratio(self,
                               signal_window: Tuple[float, float],
                               noise_window: Tuple[float, float]) -> np.ndarray:
        """
        Estimate per-trace signal-to-noise ratio.

        Parameters
        ----------
        signal_window : (t_start, t_end) in seconds
            Time window containing signal.
        noise_window : (t_start, t_end) in seconds
            Time window containing noise (pre-shot or far offsets).

        Returns
        -------
        np.ndarray
            SNR in dB for each trace.
        """
        def _window_rms(t_start, t_end):
            s = max(0, int(t_start / self.dt))
            e = min(self.ns, int(t_end / self.dt))
            return np.sqrt(np.mean(self.data[:, s:e] ** 2, axis=1))

        sig_rms = _window_rms(*signal_window)
        noi_rms = _window_rms(*noise_window)

        # Avoid division by zero
        noi_rms = np.where(noi_rms < 1e-30, 1e-30, noi_rms)
        snr = 20.0 * np.log10(sig_rms / noi_rms)
        return snr

    # ------------------------------------------------------------------
    # Header QC
    # ------------------------------------------------------------------

    def check_header_consistency(self) -> Dict:
        """
        Check for common header inconsistencies.

        Returns
        -------
        dict
            Issues found keyed by type.
        """
        issues = {}

        # Check ns consistency
        ns_vals = [h.get("ns", 0) for h in self.headers]
        if len(set(ns_vals)) > 1:
            issues["inconsistent_ns"] = list(set(ns_vals))

        # Check dt consistency
        dt_vals = [h.get("dt", 0) for h in self.headers]
        if len(set(dt_vals)) > 1:
            issues["inconsistent_dt"] = list(set(dt_vals))

        # Check for zero CDP numbers
        cdp_vals = np.array([h.get("cdp", 0) for h in self.headers])
        zero_cdp = np.sum(cdp_vals == 0)
        if zero_cdp > 0:
            issues["zero_cdp_count"] = int(zero_cdp)

        # Check for zero offsets on non-zero-offset data
        offsets = np.array([h.get("offset", 0) for h in self.headers])
        unique_offsets = np.unique(offsets)
        if len(unique_offsets) == 1 and unique_offsets[0] == 0 and self.n_traces > 1:
            issues["all_zero_offsets"] = True

        # Check trace ID codes
        trid_vals = np.array([h.get("trid", 1) for h in self.headers])
        aux_traces = np.sum(trid_vals != 1)
        if aux_traces > 0:
            issues["auxiliary_trace_count"] = int(aux_traces)

        return issues

    def fold_map(self) -> Dict[int, int]:
        """
        Compute acquisition fold per CDP.

        Returns
        -------
        dict
            {cdp_number: fold_count}
        """
        from collections import Counter
        cdp_vals = [h.get("cdp", 0) for h in self.headers]
        return dict(Counter(cdp_vals))

    def offset_distribution(self) -> np.ndarray:
        """
        Return sorted array of all unique offset values.

        Returns
        -------
        np.ndarray
        """
        offsets = np.array([h.get("offset", 0) for h in self.headers])
        return np.unique(offsets)

    # ------------------------------------------------------------------
    # Frequency QC
    # ------------------------------------------------------------------

    def dominant_frequency(self) -> np.ndarray:
        """
        Estimate dominant frequency for each trace via FFT.

        Returns
        -------
        np.ndarray
            Dominant frequency (Hz) for each trace.
        """
        freqs = np.fft.rfftfreq(self.ns, d=self.dt)
        specs = np.abs(np.fft.rfft(self.data, axis=1))
        dominant = freqs[np.argmax(specs, axis=1)]
        return dominant

    def spectral_bandwidth(self,
                            db_down: float = 20.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute low and high frequency limits at a given dB roll-off
        for each trace.

        Parameters
        ----------
        db_down : float
            Roll-off level in dB relative to peak spectrum.

        Returns
        -------
        f_low, f_high : np.ndarray, np.ndarray
            Low and high frequency limits in Hz.
        """
        freqs = np.fft.rfftfreq(self.ns, d=self.dt)
        specs = np.abs(np.fft.rfft(self.data, axis=1))
        threshold = np.max(specs, axis=1, keepdims=True) * 10 ** (-db_down / 20.0)

        f_low = np.zeros(self.n_traces)
        f_high = np.zeros(self.n_traces)

        for i in range(self.n_traces):
            above = np.where(specs[i] >= threshold[i, 0])[0]
            if len(above) > 0:
                f_low[i] = freqs[above[0]]
                f_high[i] = freqs[above[-1]]

        return f_low, f_high

    # ------------------------------------------------------------------
    # Full report
    # ------------------------------------------------------------------

    def full_report(self) -> str:
        """
        Generate a comprehensive QC text report.

        Returns
        -------
        str
            Multi-line QC report string.
        """
        lines = ["=" * 60, "SEISMIC DATA QC REPORT", "=" * 60]
        lines.append(f"Total traces     : {self.n_traces}")
        lines.append(f"Samples/trace    : {self.ns}")
        lines.append(f"Sample interval  : {self.dt*1000:.3f} ms")
        lines.append(f"Record length    : {self.ns * self.dt * 1000:.1f} ms")
        lines.append("")

        # Amplitude stats
        stats = self.amplitude_statistics()
        lines.append(f"Global RMS       : {stats['global_rms']:.4g}")
        lines.append(f"Global peak      : {stats['global_peak']:.4g}")
        lines.append(f"Global mean      : {stats['global_mean']:.4g}")
        lines.append("")

        # Dead / noisy traces
        dead = self.find_dead_traces()
        noisy = self.find_noisy_traces()
        clipped = self.find_clipped_traces()
        lines.append(f"Dead traces      : {len(dead)} ({100*len(dead)/self.n_traces:.1f}%)")
        lines.append(f"Noisy traces     : {len(noisy)} ({100*len(noisy)/self.n_traces:.1f}%)")
        lines.append(f"Clipped traces   : {len(clipped)} ({100*len(clipped)/self.n_traces:.1f}%)")
        lines.append("")

        # Header QC
        issues = self.check_header_consistency()
        if issues:
            lines.append("Header issues:")
            for k, v in issues.items():
                lines.append(f"  {k}: {v}")
        else:
            lines.append("Header QC       : PASSED (no issues found)")
        lines.append("=" * 60)

        return "\n".join(lines)
