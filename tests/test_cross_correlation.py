import os
from unittest.mock import Mock

import numpy as np
import obspy
import pytest
from datetimerange import DateTimeRange

from noisepy.seis.constants import NO_DATA_MSG
from noisepy.seis.correlate import (
    _filter_channel_data,
    _safe_read_data,
    compute_fft,
    cross_correlate,
    cross_correlation,
)
from noisepy.seis.io.datatypes import (
    CCMethod,
    Channel,
    ChannelData,
    ChannelType,
    ConfigParameters,
    FreqNorm,
    RmResp,
    Station,
    TimeNorm,
)
from noisepy.seis.io.s3store import SCEDCS3DataStore


def test_read_channels():
    CLOSEST_FREQ = 60
    sampling_rate = 40
    ch_data1 = []
    N = 5
    for f in [10, 39, CLOSEST_FREQ, 100]:
        cd = ChannelData.empty()
        cd.sampling_rate = f
        ch_data1.append(cd)

    cd = ChannelData.empty()
    cd.sampling_rate = 100
    ch_data2 = [cd]

    tuples = [(Channel("foo", Station("CI", "FOO")), cd) for cd in ch_data1] * N
    tuples += [(Channel("bar", Station("CI", "BAR")), cd) for cd in ch_data2] * N

    # we should pick the closest frequency that is >= to the target sampling_rate
    # 60 Hz in this case, for both stations
    # CI.FOO returns 60 Hz
    # CI.BAR returns nothing
    filtered = _filter_channel_data(tuples, sampling_rate, single_freq=True)
    assert N == len(filtered)
    assert [t[1].sampling_rate for t in filtered] == [CLOSEST_FREQ] * N

    # we should pick the closest frequency that is >= to the target sampling_rate
    # but might be different for each station
    # CI.FOO returns 60 Hz
    # CI.BAR returns 100 Hz
    filtered = _filter_channel_data(tuples, sampling_rate, single_freq=False)
    assert N * 2 == len(filtered)
    assert all([t[1].sampling_rate >= sampling_rate for t in filtered])


def test_safe_read_channels():
    store = Mock()
    store.read_data = Mock(side_effect=Exception("foo"))
    ch_data = _safe_read_data(store, "foo", "bar")
    assert ch_data.data.size == 0


def test_correlation_nodata():
    config = ConfigParameters()
    raw_store = Mock()
    raw_store.get_timespans.return_value = []
    cc_store = Mock()
    with pytest.raises(IOError) as excinfo:
        cross_correlate(raw_store, config, cc_store)
    assert NO_DATA_MSG in str(excinfo.value)


class MockCatalogMock:
    def get_full_channel(self, timespan: DateTimeRange, channel: Channel) -> Channel:
        return channel

    def get_inventory(self, timespan: DateTimeRange, station: Station) -> obspy.Inventory:
        net = station.network
        sta = station.name
        path = os.path.join(os.path.dirname(__file__), f"data/{net}/{net}_{sta}.xml")
        if os.path.exists(path):
            return obspy.read_inventory(path)
        else:
            return obspy.Inventory()


@pytest.mark.parametrize("rm_resp", [RmResp.NO, RmResp.INV])  # add tests for SPECTRUM, RESP and POLES_ZEROS
@pytest.mark.parametrize("cc_method", [CCMethod.XCORR, CCMethod.COHERENCY, CCMethod.DECONV])
@pytest.mark.parametrize("substack", [True, False])
@pytest.mark.parametrize("substack_windows", [1, 2])
@pytest.mark.parametrize("inc_hours", [0, 24])
@pytest.mark.parametrize("dpath", ["./data/cc", "./data/acc"])
def test_cross_correlation(
    rm_resp: RmResp, cc_method: CCMethod, substack: bool, substack_windows: int, inc_hours: int, dpath: str
):
    config = ConfigParameters()
    config.sampling_rate = 1.0
    config.rm_resp = rm_resp
    config.cc_method = cc_method
    config.inc_hours = inc_hours
    if substack:
        config.substack = substack
        config.substack_windows = substack_windows
    path = os.path.join(os.path.dirname(__file__), dpath)

    raw_store = SCEDCS3DataStore(path, MockCatalogMock())
    ts = raw_store.get_timespans()
    assert len(ts) == 1
    channels = raw_store.get_channels(ts[0])
    # fake the location so we don't have to download the inventory
    for c in channels:
        c.station.lat = 45
        c.station.lon = 45
        c.station.elevation = 45
    nsta = len(set([c.station.name for c in channels]))
    cc_store = Mock()
    cc_store.contains.return_value = False
    cross_correlate(raw_store, config, cc_store)
    expected_writes = nsta * (nsta + 1) / 2
    assert expected_writes == cc_store.append.call_count


@pytest.mark.parametrize("substack", [True, False])
@pytest.mark.parametrize("autocorr", [True, False])
def test_deconv_rma_finite_when_band_below_nyquist(substack: bool, autocorr: bool):
    """
    cc_method=deconv with freq_norm=rma used to return NaN whenever freqmax sits
    well below Nyquist: whitening zeroes the spectrum outside the band, the smoothed
    source amplitude is then 0 there, and smooth_source_spect divided 0 by 0.
    At fs 50 Hz and freqmax 10 Hz this left 791 of 1500 bins NaN per window, so the
    substacked output was empty (0 rows) and the daily stack was all NaN.
    The other cross-correlation tests run at fs 1 Hz with freqmax 2 Hz (above
    Nyquist), where no bin is zeroed, and did not see it.
    """
    config = ConfigParameters()
    config.sampling_rate = 50.0
    config.cc_len = 60
    config.step = 60.0
    config.inc_hours = 0
    config.maxlag = 10
    config.freqmin = 1.0
    config.freqmax = 10.0
    config.time_norm = TimeNorm.NO
    config.freq_norm = FreqNorm.RMA
    config.smoothspect_N = 10
    config.cc_method = CCMethod.DECONV
    config.substack = substack
    config.substack_windows = 1

    rng = np.random.default_rng(7)
    start = obspy.UTCDateTime("2023-02-01T00:00:00")
    npts = int(10 * config.cc_len * config.sampling_rate)
    common = rng.standard_normal(npts)
    channels, ffts = [], {}
    for i, sta in enumerate(["AAA", "BBB"]):
        data = (common + 0.5 * rng.standard_normal(npts)).astype(np.float32)
        tr = obspy.Trace(data, header={"sampling_rate": config.sampling_rate, "starttime": start})
        ffts[i] = compute_fft(config, ChannelData(obspy.Stream([tr])))
        channels.append(Channel(ChannelType("BHZ"), Station("XX", sta, lat=45, lon=45, elevation=0)))
    Nfft = ffts[0].length

    iiR = 0 if autocorr else 1
    result = cross_correlation(config, 0, iiR, channels, ffts, Nfft)
    assert result is not None
    corr = result[3]
    assert corr.ndim == 2 and corr.shape[0] > 0 and corr.shape[1] > 0
    assert np.all(np.isfinite(corr))
    assert np.max(np.abs(corr)) > 0
