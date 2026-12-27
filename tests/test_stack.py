from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import utils
from datetimerange import DateTimeRange
from utils import date_range

from noisepy.seis.io.datatypes import (
    ChannelType,
    ConfigParameters,
    CrossCorrelation,
    StackMethod,
    Station,
)
from noisepy.seis.noise_module import rotation
from noisepy.seis.stack import (
    stack_cross_correlations,
    stack_pair,
    stack_store_pair,
    validate_pairs,
)


def test_validate_pairs():
    ts = DateTimeRange("2021-01-01", "2021-01-02")
    pair = "BAK_BAK"
    assert not validate_pairs(3, pair, 1, ts, 5)
    assert not validate_pairs(3, pair, 0, ts, 5)
    assert validate_pairs(3, pair, 1, ts, 6)
    assert validate_pairs(3, pair, 0, ts, 9)
    with pytest.raises(Exception):
        validate_pairs(3, pair, 0, ts, 10)


# since stacking using the ProcessPoolExecutor the stores need to be serializable
class SerializableMock(MagicMock):
    def __reduce__(self):
        return (MagicMock, ())


def test_stack_error(caplog):
    ts = utils.date_range(1, 1, 2)
    config = ConfigParameters(start_date=ts.start_datetime, end_date=ts.end_datetime)
    sta = Station("CI", "BAK")
    cc_store = SerializableMock()
    cc_store.get_timespans.return_value = [ts]
    cc_store.get_station_pairs.return_value = [(sta, sta)]
    cc_store.read_correlations.return_value = []

    stack_store = SerializableMock()
    stack_store.get_station_pairs.return_value = []
    stack_store.contains.return_value = False
    with patch("noisepy.seis.stack.ProcessPoolExecutor") as mock_executor:
        mock_executor.return_value = ThreadPoolExecutor(1)
        stack_cross_correlations(cc_store, stack_store, config)
    assert any(str(sta) in rec.message for rec in caplog.records if rec.levelname == "ERROR")


def test_stack_contains():
    ts = utils.date_range(1, 1, 2)
    config = ConfigParameters(start_date=ts.start_datetime, end_date=ts.end_datetime)
    sta = Station("CI", "BAK")
    cc_store = SerializableMock()
    stack_store = SerializableMock()
    stack_store.contains.return_value = True
    # should not stack but succeed if stack_store contains the stack
    result = stack_store_pair(sta, sta, cc_store, stack_store, config)
    stack_store.append.assert_not_called()
    assert result


# ALL performs LINEAR + PWS + ROBUST
stackmethod = [
    StackMethod.LINEAR,
    StackMethod.PWS,
    StackMethod.ROBUST,
    StackMethod.AUTO_COVARIANCE,
    StackMethod.NROOT,
    StackMethod.SELECTIVE,
    StackMethod.ALL,
]


@pytest.mark.parametrize("stackmethod", stackmethod)
@pytest.mark.parametrize("substack", [True, False])
@pytest.mark.parametrize("rotation", [True])
def test_stack_pair(stackmethod, substack: bool, rotation: bool):
    ts = date_range(1, 1, 2)
    config = ConfigParameters(start_date=ts.start_datetime, end_date=ts.end_datetime)
    config.stack_method = stackmethod
    config.substack = substack
    config.rotation = rotation
    sta = Station("CI", "BAK")
    if substack:
        params = {"ngood": [1, 1], "time": [1548979200.0, 1548979300.0], "azi": 90.0, "baz": 270.0}
    else:
        params = {"ngood": 4, "time": 1548979200.0, "azi": 90.0, "baz": 270.0}
    cc_store = SerializableMock()

    data = np.random.rand(1, 8001)
    ch = [ChannelType(n) for n in ["BHE", "BHN", "BHZ"]]
    pairs = [(ch[0], ch[0]), (ch[0], ch[1]), (ch[0], ch[2]), (ch[1], ch[1]), (ch[1], ch[2]), (ch[2], ch[2])]

    ccs = [CrossCorrelation(p[0], p[1], params, data) for p in pairs]
    cc_store.read.return_value = ccs
    stacks = stack_pair(sta, sta, [ts, ts], cc_store, config)
    assert len(stacks) > 0
    ts2 = date_range(1, 20, 22)
    stacks = stack_pair(sta, sta, [ts2], cc_store, config)
    assert len(stacks) == 0

    data *= -1
    ccs = [CrossCorrelation(p[0], p[1], params, data) for p in pairs]
    cc_store.read.return_value = ccs
    stacks = stack_pair(sta, sta, [ts, ts], cc_store, config)
    assert len(stacks) == 0


@pytest.mark.parametrize("bigstack", [np.random.rand(9, 8000), np.random.rand(8, 8000)])
@pytest.mark.parametrize("locs", [{}, {"station": ["CI.BAK", "CI.SVD"], "angle": [0.0, 1.0]}])
def test_rotation(bigstack: np.ndarray, locs: dict):
    parameters = {
        "ngood": 4,
        "time": 1548979200.0,
        "azi": 90.0,
        "baz": 270.0,
        "station_source": "CI.BAK",
        "station_receiver": "CI.SVD",
    }
    rotated = rotation(bigstack, parameters, locs)
    if bigstack.shape[0] < 9:
        assert len(rotated) == 0
    else:
        assert rotated.shape == bigstack.shape


@pytest.mark.parametrize(
    "source, receiver, rotate",
    [
        ("12Z", "12Z", False),
        ("12Z", "12Z", True),
        ("ENZ", "12Z", True),
        ("ENZ", "ENZ", False),
        ("ENZ", "ENZ", True),
        ("1", "1", False),
    ],
)
def test_stack_recorded_components(source, receiver, rotate):
    ts = date_range(1, 1, 2)
    config = ConfigParameters(
        start_date=ts.start_datetime,
        end_date=ts.end_datetime,
        ncomp=len(source),
        substack=False,
        rotation=rotate,
        keep_substack=False,
        stack_method=StackMethod.LINEAR,
        maxlag=1,
    )
    src, rec = Station("XX", "A"), Station("XX", "B")
    # Reverse the input order so that rotation must use ENZ order, not store order.
    pairs = [s + r for s in source for r in receiver]
    values = {pair: i + 1 for i, pair in enumerate(pairs)}
    store = MagicMock()
    store.read.side_effect = [
        [
            CrossCorrelation(
                ChannelType("BH" + pair[0]),
                ChannelType("BH" + pair[1]),
                {"comp": pair, "time": 1609459200.0 + i * 3600, "ngood": 1, "azi": 90.0, "baz": 270.0},
                np.full(41, values[pair] + 2 * i, dtype=np.float32),
            )
            for pair in reversed(pairs)
        ]
        for i in range(2)
    ]
    stacks = stack_pair(src, rec, [ts, ts], store, config)
    by_comp = {s.component: s for s in stacks}
    expected = set(pairs)
    if rotate and source == receiver == "ENZ":
        expected.update(["ZR", "ZT", "ZZ_R", "RR", "RT", "RZ", "TR", "TT", "TZ"])
        np.testing.assert_allclose(by_comp["ZZ_R"].data, by_comp["ZZ"].data)
        np.testing.assert_allclose(by_comp["RR"].data, by_comp["EE"].data, atol=1e-6)
    assert set(by_comp) == expected
    assert len(stacks) == len(expected)
    for comp in pairs:
        assert by_comp[comp].parameters["comp"] == comp
        assert by_comp[comp].parameters["ngood"] == 2
        np.testing.assert_allclose(by_comp[comp].data, values[comp] + 1)


def test_numbered_substacks_are_preserved():
    ts = date_range(1, 1, 2)
    config = ConfigParameters(
        start_date=ts.start_datetime,
        end_date=ts.end_datetime,
        substack=True,
        rotation=False,
        keep_substack=True,
        stack_method=StackMethod.ALL,
        maxlag=1,
    )
    channels = [ChannelType("BH" + code) for code in "12Z"]
    # Use exactly representable timestamps to test substack retention independently of time precision.
    params = {"time": [1609459200.0, 1609488000.0], "ngood": [2, 3]}
    data = np.stack([np.arange(41), np.arange(41) + 1]).astype(np.float32)
    store = MagicMock()
    store.read.return_value = [CrossCorrelation(s, r, params, data) for s in channels for r in channels]

    stacks = stack_pair(Station("XX", "A"), Station("XX", "B"), [ts], store, config)
    assert len(stacks) == 9 * 5
    subset = {s.name: s for s in stacks if s.component == "12"}
    assert len(subset) == 5
    linear = subset[f"Allstack_{StackMethod.LINEAR.value}"]
    np.testing.assert_allclose(linear.data, data.mean(axis=0))
    assert linear.parameters["ngood"] == 5
    for index, stamp in enumerate(params["time"]):
        np.testing.assert_array_equal(subset[f"T{int(stamp)}"].data, data[index])
    assert store.read.return_value[-1].parameters == params
