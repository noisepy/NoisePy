import numpy as np
import pytest
from obspy import Stream, Trace, UTCDateTime

from noisepy.seis.io.datatypes import (
    CCMethod,
    ChannelData,
    ConfigParameters,
    FreqNorm,
    TimeNorm,
)
from noisepy.seis.noise_module import (
    check_sample_gaps,
    cut_trace_make_stat,
    demean,
    detrend,
    mad,
    noise_processing,
    smooth_source_spect,
    taper,
)

data = [np.random.random(100), np.random.random(1000), np.random.random([2, 100]), np.random.random([2, 1000])]
data2 = [np.random.random(1000) + np.arange(1000) * 1e-3, np.random.random([2, 1000]) + np.arange(1000) * 1e-3]


@pytest.mark.parametrize("data", data)
def test_taper(data: np.ndarray):
    data_taper = taper(data)
    if data_taper.ndim == 1:
        assert np.isclose(data_taper[0], 0)
        assert np.isclose(data_taper[-1], 0)
    else:
        assert np.isclose(np.linalg.norm(data_taper[:, 0]), 0)
        assert np.isclose(np.linalg.norm(data_taper[:, -1]), 0)


@pytest.mark.parametrize("mask", [True, False])
def test_mad(mask: bool):
    data = np.random.random(500)
    if mask:
        ma = np.ma.masked_array(data, mask)
    else:
        ma = data
    mad(ma)


@pytest.mark.parametrize("data", data)
def test_demean(data: np.ndarray):
    data_demean = demean(data)
    if data_demean.ndim == 1:
        assert np.isclose(np.mean(data_demean), 0)
    else:
        assert np.isclose(np.linalg.norm(np.mean(data_demean, axis=1)), 0)


@pytest.mark.parametrize("data", data2)
def test_detrend(data: np.ndarray):
    data_detrend = detrend(data)
    if data_detrend.ndim == 1:
        npts = data_detrend.shape[0]
    else:
        npts = data_detrend.shape[1]

    X = np.ones((npts, 2))
    X[:, 0] = np.arange(0, npts) / npts
    Q, R = np.linalg.qr(X)
    rq = np.dot(np.linalg.inv(R), Q.transpose())
    coeff = np.dot(rq, data_detrend.T)
    assert np.isclose(np.linalg.norm(coeff), 0)


@pytest.mark.parametrize("freq_norm", [FreqNorm.NO, FreqNorm.RMA])
@pytest.mark.parametrize("time_norm", [TimeNorm.ONE_BIT, TimeNorm.RMA])
@pytest.mark.parametrize("smoothspect_N", [10, 1])
def test_noise_processing(time_norm: TimeNorm, freq_norm: FreqNorm, smoothspect_N: int):
    config = ConfigParameters()
    config.time_norm = time_norm
    config.freq_norm = freq_norm
    config.smoothspect_N = smoothspect_N
    dataS = np.random.random([2, 500])
    noise_processing(config, dataS)


@pytest.mark.parametrize("cc_method", [CCMethod.COHERENCY, CCMethod.DECONV, CCMethod.XCORR])
def test_smooth_source_spect(cc_method: CCMethod):
    config = ConfigParameters()
    config.cc_method = cc_method
    fft1 = np.random.random(500)
    smooth_source_spect(config, fft1)


def test_smooth_source_spect_unsupported_method():
    config = {"cc_method": "bogus", "smoothspect_N": 10}
    with pytest.raises(ValueError, match="unsupported cc_method 'bogus'; expected one of: xcorr, deconv, coherency"):
        smooth_source_spect(config, np.random.random(500))


@pytest.mark.parametrize("cc_method", [CCMethod.COHERENCY, CCMethod.DECONV])
def test_smooth_source_spect_whitened_band_is_finite(cc_method: CCMethod):
    # rma whitening zeroes every bin outside [freqmin - taper, freqmax + taper];
    # at fs 50 Hz and freqmax 10 Hz most of the half spectrum is exactly 0
    config = ConfigParameters()
    config.sampling_rate = 50.0
    config.freqmin = 1.0
    config.freqmax = 10.0
    config.time_norm = TimeNorm.NO
    config.freq_norm = FreqNorm.RMA
    config.smoothspect_N = 10
    config.cc_method = cc_method
    nwin = 4
    spec = noise_processing(config, np.random.default_rng(3).standard_normal((nwin, 3000)))
    Nfft2 = spec.shape[1] // 2
    fft1 = spec[:, :Nfft2]
    assert np.sum(fft1[0] == 0) > Nfft2 // 2

    sfft1 = smooth_source_spect(config, fft1)
    assert sfft1.shape == (nwin, Nfft2)
    assert np.all(np.isfinite(sfft1))
    # bins zeroed by whitening stay zero, in-band bins are kept
    assert np.all(sfft1[fft1 == 0] == 0)
    assert np.all(sfft1[np.abs(fft1) > 0.5] != 0)
    # the flattened input (as stored in NoiseFFT.fft) gives the same result
    flat = smooth_source_spect(config, fft1.reshape(-1), nwin=nwin)
    np.testing.assert_array_equal(flat.reshape(nwin, Nfft2), sfft1)


@pytest.mark.parametrize("cc_method", [CCMethod.COHERENCY, CCMethod.DECONV])
def test_smooth_source_spect_per_window(cc_method: CCMethod):
    # smoothing must not mix the last bins of one window with the first bins of the next
    config = ConfigParameters()
    config.cc_method = cc_method
    config.smoothspect_N = 10
    rng = np.random.default_rng(11)
    fft1 = rng.standard_normal((3, 200)) + 1j * rng.standard_normal((3, 200))
    fft1[1] *= 1e3
    sfft1 = smooth_source_spect(config, fft1)
    for i in range(fft1.shape[0]):
        np.testing.assert_allclose(sfft1[i], smooth_source_spect(config, fft1[i]), rtol=1e-12)


def test_check_sample_gaps():
    start_date_st1 = UTCDateTime("2021-01-01T00:00:00.0Z")
    start_date_st2 = UTCDateTime("2021-01-01T00:00:00.5Z")
    end_date_st = UTCDateTime("2021-01-01T00:02:00.0Z")

    st = Stream()
    st_checked = check_sample_gaps(st.copy(), start_date_st1, end_date_st)
    assert len(st_checked) == 0  # empty stream

    st = Stream([Trace(np.zeros(5), header={"starttime": start_date_st1, "sampling_rate": 10})])
    st_checked = check_sample_gaps(st.copy(), start_date_st1, end_date_st)
    assert len(st_checked) == 0  # too short

    st += Trace(np.zeros(600), header={"starttime": start_date_st2, "sampling_rate": 10.0001})
    st_checked = check_sample_gaps(st.copy(), start_date_st1, end_date_st)
    assert [t.stats.sampling_rate for t in st_checked] == [10.0]

    st[1].stats.starttime += 1000
    end_date_st += 1000
    st_checked = check_sample_gaps(st.copy(), start_date_st1, end_date_st)
    assert len(st_checked) == 0  # gap too big


def test_cut_trace_make_stat_timestamps_are_regular():
    """
    Regression test for issue #352 (fixed in PR #353): the window timestamps
    dataS_t must be float64. A float32 unix epoch at current dates (~1.7e9 s)
    only has ~256 s of resolution, so with step=300 the timestamp increments
    came out as 256/384 s instead of exactly 300 s.
    """
    config = ConfigParameters()
    config.sampling_rate = 20.0
    config.cc_len = 1800
    config.step = 300.0
    config.inc_hours = 1

    fs = int(config.sampling_rate)
    start = UTCDateTime("2025-06-01T00:00:00.0Z")
    data = np.random.default_rng(41).standard_normal(fs * 3600).astype(np.float32)
    tr = Trace(data, header={"sampling_rate": config.sampling_rate, "starttime": start})
    trace_stdS, dataS_t, dataS = cut_trace_make_stat(config, ChannelData(Stream([tr])))

    assert len(dataS_t) > 1
    # timestamps must stay float64 (issue #352) while waveform windows are float32
    assert dataS_t.dtype == np.float64
    assert dataS.dtype == np.float32
    assert dataS_t[0] == start.timestamp
    # the steps must be exactly regular
    assert np.all(np.diff(dataS_t) == config.step)
    # sanity check of the failure mode: in float32 the same timestamps are NOT regular
    assert not np.all(np.diff(dataS_t.astype(np.float32).astype(np.float64)) == config.step)
