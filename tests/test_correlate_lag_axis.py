"""Lag axis of noise_module.correlate().

The trimmed CCF has 2 * nkeep + 1 samples with zero lag at the centre index, where
nkeep = min(floor(maxlag / dt), Nfft // 2, Nfft - 1 - Nfft // 2): the cap keeps the
symmetric trace inside the Nfft-sample inverse-FFT output when maxlag is large.
Until this test was added, the trim used arange(-Nfft2 + 1, Nfft2) * dt while the
inverse FFT put zero lag at index Nfft // 2, so every CCF came out one sample late
for even Nfft and two samples late for odd Nfft (next_fast_len often returns odd
lengths, e.g. 1215 or 3375).
"""

import numpy as np
import pytest

from noisepy.seis.noise_module import _hermitian_irfft, correlate

DT = 0.02
MAXLAG = 2.0
NLAG = int(round(MAXLAG / DT))


def _spectra(x, nfft):
    return np.fft.rfft(x, nfft, axis=1)[:, : nfft // 2]


def _params(substack):
    return dict(dt=DT, maxlag=MAXLAG, cc_len=60.0, substack=substack, substack_len=60.0)


@pytest.mark.parametrize("nfft", [3000, 3375, 1215])
@pytest.mark.parametrize("substack", [False, True])
@pytest.mark.parametrize("shift", [3, 5, -7])
def test_cross_correlation_peak_at_true_lag(nfft, substack, shift):
    rng = np.random.default_rng(0)
    npts = 1200
    x = rng.standard_normal((4, npts))
    y = np.roll(x, shift, axis=1)  # y(t) = x(t - shift): peak of sum_t x(t) y(t + tau) at tau = +shift
    t_win = np.arange(4) * 60.0
    s, _, _ = correlate(
        np.conj(_spectra(x, nfft)), _spectra(y, nfft), _params(substack), nfft, t_win, is_autocorr=False
    )
    assert s.shape[1] == 2 * NLAG + 1
    for row in s:
        assert np.argmax(row) - NLAG == shift


@pytest.mark.parametrize("nfft", [3000, 3375])
def test_autocorrelation_symmetric_about_centre(nfft):
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 1200))
    X = _spectra(x, nfft)
    s, _, _ = correlate(np.conj(X), X, _params(False), nfft, np.arange(3) * 60.0, is_autocorr=True)
    s = s[0]
    k = np.arange(1, NLAG + 1)
    np.testing.assert_allclose(s[NLAG - k], s[NLAG + k], atol=1e-5 * np.abs(s).max())


@pytest.mark.parametrize("nfft", [8, 9, 1215])
def test_hermitian_irfft_zero_lag_index(nfft):
    # a flat spectrum is a delta at zero lag
    half = np.ones(nfft // 2, dtype=complex)
    out = _hermitian_irfft(half, nfft)
    assert np.argmax(out) == nfft // 2


@pytest.mark.parametrize("nfft", [600, 601])
def test_maxlag_beyond_half_window_stays_symmetric(nfft):
    # maxlag larger than the transform supports: the trace is capped, odd-length and centred
    rng = np.random.default_rng(2)
    x = rng.standard_normal((2, 500))
    X = _spectra(x, nfft)
    params = dict(dt=DT, maxlag=1e3, cc_len=60.0, substack=False, substack_len=60.0)
    s = correlate(np.conj(X), X, params, nfft, np.arange(2) * 60.0, is_autocorr=True)[0][0]
    assert s.size % 2 == 1
    c = s.size // 2
    k = np.arange(1, c + 1)
    np.testing.assert_allclose(s[c - k], s[c + k], atol=1e-5 * np.abs(s).max())
