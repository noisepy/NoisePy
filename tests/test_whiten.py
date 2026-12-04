import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy
import scipy.signal
from scipy.fftpack import next_fast_len

from noisepy.seis.correlate import ConfigParameters
from noisepy.seis.io.datatypes import FreqNorm
from noisepy.seis.noise_module import (
    correlate,
    moving_ave,
    moving_ave_2D,
    noise_processing,
    whiten,
)


def whiten_original(data, fft_para: ConfigParameters):
    """
    This function takes 1-dimensional timeseries array, transforms to frequency domain using fft,
    whitens the amplitude of the spectrum in frequency domain between *freqmin* and *freqmax*
    and returns the whitened fft.
    PARAMETERS:
    ----------------------
    data: numpy.ndarray contains the 1D time series to whiten
    fft_para: ConfigParameters class containing all fft_cc parameters such as
        dt: The sampling space of the `data`
        freqmin: The lower frequency bound
        freqmax: The upper frequency bound
        smoothspect_N: integer, it defines the half window length to smooth
        freq_norm: whitening method between 'one-bit' and 'RMA'
    RETURNS:
    ----------------------
    FFTRawSign: numpy.ndarray contains the FFT of the whitened input trace between the frequency bounds
    """

    # Speed up FFT by padding to optimal size for FFTPACK
    if data.ndim == 1:
        axis = 0
    elif data.ndim == 2:
        axis = 1

    Nfft = int(next_fast_len(int(data.shape[axis])))

    Napod = 100
    Nfft = int(Nfft)
    freqVec = scipy.fftpack.fftfreq(Nfft, d=fft_para.dt)[: Nfft // 2]
    J = np.where((freqVec >= fft_para.freqmin) & (freqVec <= fft_para.freqmax))[0]
    low = J[0] - Napod
    if low <= 0:
        low = 1

    left = J[0]
    right = J[-1]
    high = J[-1] + Napod
    if high > Nfft / 2:
        high = int(Nfft // 2)

    FFTRawSign = scipy.fftpack.fft(data, Nfft, axis=axis)
    # Left tapering:
    if axis == 1:
        FFTRawSign[:, 0:low] *= 0
        FFTRawSign[:, low:left] = np.cos(np.linspace(np.pi / 2.0, np.pi, left - low)) ** 2 * np.exp(
            1j * np.angle(FFTRawSign[:, low:left])
        )
        # Pass band:
        if fft_para.freq_norm == FreqNorm.PHASE_ONLY:
            FFTRawSign[:, left:right] = np.exp(1j * np.angle(FFTRawSign[:, left:right]))
        elif fft_para.freq_norm == FreqNorm.RMA:
            for ii in range(data.shape[0]):
                tave = moving_ave(np.abs(FFTRawSign[ii, left:right]), fft_para.smoothspect_N)
                FFTRawSign[ii, left:right] = FFTRawSign[ii, left:right] / tave
        # Right tapering:
        FFTRawSign[:, right:high] = np.cos(np.linspace(0.0, np.pi / 2.0, high - right)) ** 2 * np.exp(
            1j * np.angle(FFTRawSign[:, right:high])
        )
        FFTRawSign[:, high : Nfft // 2] *= 0

        # Hermitian symmetry (because the input is real)
        FFTRawSign[:, -(Nfft // 2) + 1 :] = np.flip(np.conj(FFTRawSign[:, 1 : (Nfft // 2)]), axis=axis)
    else:
        FFTRawSign[0:low] *= 0
        FFTRawSign[low:left] = np.cos(np.linspace(np.pi / 2.0, np.pi, left - low)) ** 2 * np.exp(
            1j * np.angle(FFTRawSign[low:left])
        )
        # Pass band:
        if fft_para.freq_norm == FreqNorm.PHASE_ONLY:
            FFTRawSign[left:right] = np.exp(1j * np.angle(FFTRawSign[left:right]))
        elif fft_para.freq_norm == FreqNorm.RMA:
            tave = moving_ave(np.abs(FFTRawSign[left:right]), fft_para.smoothspect_N)
            FFTRawSign[left:right] = FFTRawSign[left:right] / tave
        # Right tapering:
        FFTRawSign[right:high] = np.cos(np.linspace(0.0, np.pi / 2.0, high - right)) ** 2 * np.exp(
            1j * np.angle(FFTRawSign[right:high])
        )
        FFTRawSign[high : Nfft // 2] *= 0

        # Hermitian symmetry (because the input is real)
        FFTRawSign[-(Nfft // 2) + 1 :] = FFTRawSign[1 : (Nfft // 2)].conjugate()[::-1]

    return FFTRawSign


# test case:
# the non-smoothed version of whitening needs to return the same as the original version.
# it is not expected that the smoothed version returns the same, so currently no test for that
# (would be good to add one based on some expected outcome)


def whiten1d(freq_norm: FreqNorm):
    # 1 D case
    fft_para = ConfigParameters()
    fft_para.sampling_rate = 1.0
    fft_para.freqmin = 0.01
    fft_para.freqmax = 0.2
    fft_para.smoothspect_N = 1
    fft_para.freq_norm = freq_norm

    data = np.random.random(1000)
    white_original = whiten_original(data, fft_para)
    white_new = whiten(data, fft_para)

    # A strict test does not work because the
    assert np.sqrt(np.sum((white_original[0:500] - white_new[0:500]) ** 2) / 500.0) < 0.01 * white_new.max()
    print("1D ok")
    return white_original, white_new


def whiten2d(freq_norm: FreqNorm):
    # 2 D case
    fft_para = ConfigParameters()
    fft_para.sampling_rate = 1.0
    fft_para.freqmin = 0.01
    fft_para.freqmax = 0.2
    fft_para.smoothspect_N = 1
    fft_para.freq_norm = freq_norm

    data = np.random.random((5, 1000))
    white_original = whiten_original(data, fft_para)
    white_new = whiten(data, fft_para)

    for i in range(5):
        assert (
            np.sqrt(np.sum((white_original[i, 0:500] - white_new[i, 0:500]) ** 2) / 500.0)
            < 0.01 * white_new[i, :].max()
        )
    print("2D ok")
    return white_original, white_new


def plot_1d(white_original, white_new):
    plt.plot(white_original[0:501].real)
    plt.plot(white_new.real)
    plt.show()
    plt.plot(white_original[100:500].real - white_new[100:500].real)
    plt.show()
    plt.plot(white_original[100:500].imag - white_new[100:500].imag)
    plt.show()


def plot_2d(white_original, white_new):
    for i in range(5):
        plt.plot(white_original[i, 0:501].real)
        plt.plot(white_new[i, :].real)
    plt.show()
    for i in range(5):
        plt.plot(white_original[i, 100:500].real - white_new[i, 100:500].real)
    plt.show()
    for i in range(5):
        plt.plot(white_original[i, 100:500].imag - white_new[i, 100:500].imag)
    plt.show()


# Use wrappers since test functions are not supposed to return values
@pytest.mark.parametrize("freqNorm", [FreqNorm.PHASE_ONLY, FreqNorm.RMA])
def test_whiten1d(freqNorm: FreqNorm):
    _, _ = whiten1d(freqNorm)


@pytest.mark.parametrize("freqNorm", [FreqNorm.PHASE_ONLY, FreqNorm.RMA])
def test_whiten2d(freqNorm: FreqNorm):
    _, _ = whiten2d(freqNorm)


# property tests: the whitened band must follow freq_norm, not smoothspect_N alone.
# PHASE_ONLY gives unit amplitude in the band for any smoothspect_N. RMA divides by the
# amplitude smoothed over smoothspect_N bins, which is phase-only when smoothspect_N <= 1.


def _whiten_config(freq_norm: FreqNorm, smoothspect_N: int) -> ConfigParameters:
    fft_para = ConfigParameters()
    fft_para.sampling_rate = 1.0
    fft_para.freqmin = 0.01
    fft_para.freqmax = 0.2
    fft_para.smoothspect_N = smoothspect_N
    fft_para.freq_norm = freq_norm
    return fft_para


def _red_noise(shape, seed):
    # AR(1) noise: the amplitude spectrum falls with frequency, so RMA output is not flat
    rng = np.random.default_rng(seed)
    return scipy.signal.lfilter([1.0], [1.0, -0.9], rng.standard_normal(shape), axis=-1)


@pytest.mark.parametrize("ndim", [1, 2])
@pytest.mark.parametrize("smoothspect_N", [1, 10])
@pytest.mark.parametrize("freq_norm", [FreqNorm.PHASE_ONLY, FreqNorm.RMA])
def test_whiten_band_follows_freq_norm(freq_norm: FreqNorm, smoothspect_N: int, ndim: int):
    fft_para = _whiten_config(freq_norm, smoothspect_N)
    data = _red_noise(1000 if ndim == 1 else (5, 1000), seed=7)
    nfft = next_fast_len(data.shape[-1])
    n_taper = 100
    freq = np.fft.fftfreq(nfft, d=fft_para.dt)
    ix0 = np.argmin(np.abs(freq - fft_para.freqmin))
    ix1 = np.argmin(np.abs(freq - fft_para.freqmax))
    ix00 = max(ix0 - n_taper, 0)
    ix11 = ix1 + n_taper

    raw = np.fft.fft(data, nfft, axis=-1)
    out = whiten(data, fft_para, n_taper=n_taper)
    band = out[..., ix0:ix1]  # untapered part of the band
    raw_band = raw[..., ix0:ix1]

    # the phase is kept in every case
    np.testing.assert_allclose(band / np.abs(band), raw_band / np.abs(raw_band), atol=1e-10)

    amp = np.abs(band)
    if freq_norm == FreqNorm.PHASE_ONLY or smoothspect_N <= 1:
        np.testing.assert_allclose(amp, 1.0, rtol=1e-10)
    else:
        smooth = moving_ave if ndim == 1 else moving_ave_2D
        expected = (np.abs(raw[..., ix00:ix11]) / smooth(np.abs(raw[..., ix00:ix11]), smoothspect_N))[
            ..., ix0 - ix00 : ix1 - ix00
        ]
        np.testing.assert_allclose(amp, expected, rtol=1e-8)
        assert np.ptp(amp) > 0.5  # RMA keeps amplitude fluctuations


@pytest.mark.parametrize("smoothspect_N", [1, 10])
def test_phase_only_autocorrelation_is_data_independent(smoothspect_N: int):
    # under phase-only whitening the autocorrelation is the band-pass kernel: two unrelated
    # inputs give the same output. This is why correlate warns for autocorrelation pairs.
    config = _whiten_config(FreqNorm.PHASE_ONLY, smoothspect_N)
    config.cc_len = 1000
    config.maxlag = 100
    config.substack = False
    autos = []
    for seed in (1, 2):
        white = noise_processing(config, _red_noise((4, 1000), seed=seed))
        Nfft = white.shape[1]
        fft1 = white[:, : Nfft // 2]
        corr, _, _ = correlate(np.conj(fft1), fft1, config, Nfft, np.arange(4.0), is_autocorr=True)
        autos.append(corr)
    np.testing.assert_allclose(autos[0], autos[1], rtol=1e-8, atol=1e-10 * np.abs(autos[0]).max())

    # RMA with smoothing keeps information about the data
    config.freq_norm = FreqNorm.RMA
    config.smoothspect_N = 10
    rma = []
    for seed in (1, 2):
        white = noise_processing(config, _red_noise((4, 1000), seed=seed))
        fft1 = white[:, : Nfft // 2]
        corr, _, _ = correlate(np.conj(fft1), fft1, config, Nfft, np.arange(4.0), is_autocorr=True)
        rma.append(corr)
    assert not np.allclose(rma[0], rma[1], rtol=1e-3)


if __name__ == "__main__":
    white_original, white_new = whiten1d()
    plot_1d(white_original, white_new)

    white_original, white_new = whiten2d()
    plot_2d(white_original, white_new)
