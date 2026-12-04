"""Window bookkeeping in noise_module.correlate(): which windows are kept, and how they are counted.

substack=False: the 20x-median outlier test must rank windows by the peak of their
time-domain CCF, as the substack branches do, and ngood must count the windows that
were averaged. It used np.max on the complex spectrum and reported every window.
"""

import numpy as np
import pytest

from noisepy.seis.noise_module import correlate

DT = 0.02
CC_LEN = 30.0
NPTS = 1200
NFFT = 3000
SHIFT = 3


def _spectra(x):
    return np.fft.rfft(x, NFFT, axis=1)[:, : NFFT // 2]


def _windows(nwin, outliers=(), gain=10.0, seed=0):
    """nwin windows of noise and a copy delayed by SHIFT samples; rows in outliers scaled by gain."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((nwin, NPTS))
    y = np.roll(x, SHIFT, axis=1)
    for i in outliers:
        x[i] *= gain
        y[i] *= gain
    return np.conj(_spectra(x)), _spectra(y)


def _params(substack, substack_len=CC_LEN):
    return dict(dt=DT, maxlag=2.0, cc_len=CC_LEN, substack=substack, substack_len=substack_len)


def test_daily_stack_rejects_outlier_and_counts_kept_windows():
    nwin, bad = 20, 7
    f1, f2 = _windows(nwin, outliers=[bad])  # window 7 has 100x the CCF amplitude
    t = np.arange(nwin) * CC_LEN
    s, t_corr, n_corr = correlate(f1, f2, _params(False), NFFT, t, is_autocorr=False)
    assert n_corr == nwin - 1

    keep = np.delete(np.arange(nwin), bad)
    s_ref, _, n_ref = correlate(f1[keep], f2[keep], _params(False), NFFT, t[keep], is_autocorr=False)
    assert n_ref == nwin - 1
    np.testing.assert_allclose(s, s_ref, rtol=0, atol=1e-6 * np.abs(s_ref).max())
    assert t_corr == t[0]


def test_daily_stack_keeps_the_windows_the_substack_path_keeps():
    nwin = 20
    f1, f2 = _windows(nwin, outliers=[2, 11], seed=3)
    t = np.arange(nwin) * CC_LEN
    _, _, n_daily = correlate(f1, f2, _params(False), NFFT, t, is_autocorr=False)
    _, t_sub, n_sub = correlate(f1, f2, _params(True), NFFT, t, is_autocorr=False)
    assert n_daily == len(t_sub) == n_sub.sum() == nwin - 2


@pytest.mark.parametrize("nwin", [5, 20])
def test_daily_stack_counts_all_clean_windows(nwin):
    f1, f2 = _windows(nwin, seed=4)
    t = np.arange(nwin) * CC_LEN
    _, _, n_corr = correlate(f1, f2, _params(False), NFFT, t, is_autocorr=False)
    assert n_corr == nwin
