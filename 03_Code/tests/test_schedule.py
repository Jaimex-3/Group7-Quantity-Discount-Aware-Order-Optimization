import pytest

from qdopt import DiscountType, PriceSchedule

PAIRS = [(1, 10.0), (100, 9.5), (500, 9.0)]


def test_tiers_and_lookup():
    s = PriceSchedule(PAIRS)
    assert [(t.lower, t.upper) for t in s.tiers] == [(1, 99), (100, 499), (500, None)]
    assert s.tier_index(1) == 0
    assert s.tier_index(99) == 0
    assert s.tier_index(100) == 1
    assert s.tier_index(499) == 1
    assert s.tier_index(500) == 2
    assert s.base_price == 10.0


def test_all_units_purchase_cost():
    s = PriceSchedule(PAIRS, DiscountType.ALL_UNITS)
    assert s.purchase_cost(99) == pytest.approx(990.0)
    assert s.purchase_cost(100) == pytest.approx(950.0)  # cheaper than 99 units!
    assert s.purchase_cost(500) == pytest.approx(4500.0)
    assert s.average_unit_cost(500) == pytest.approx(9.0)


def test_incremental_purchase_cost():
    s = PriceSchedule(PAIRS, DiscountType.INCREMENTAL)
    assert s.purchase_cost(99) == pytest.approx(990.0)
    assert s.purchase_cost(100) == pytest.approx(990.0 + 9.5)
    # 99 * 10 + 400 * 9.5 + 101 * 9 = 990 + 3800 + 909
    assert s.purchase_cost(600) == pytest.approx(5699.0)
    assert s.fixed_component(0) == 0.0
    # K_i = extra paid on earlier, dearer units compared with price p_i.
    assert s.fixed_component(1) == pytest.approx(99 * 0.5)  # 49.5
    assert s.fixed_component(2) == pytest.approx(99 * 1.0 + 400 * 0.5)  # 299


def test_incremental_cost_matches_unit_by_unit_sum():
    s = PriceSchedule([(1, 12.0), (50, 11.0), (120, 10.25), (400, 9.6)], "incremental")
    running = 0.0
    for q in range(1, 600):
        running += s.tier_price(q)
        assert s.purchase_cost(q) == pytest.approx(running)


def test_incremental_is_never_cheaper_than_all_units():
    au = PriceSchedule(PAIRS, "all_units")
    inc = PriceSchedule(PAIRS, "incremental")
    for q in range(1, 800):
        assert inc.purchase_cost(q) >= au.purchase_cost(q) - 1e-9


def test_breaks_are_sorted():
    s = PriceSchedule([(500, 9.0), (1, 10.0), (100, 9.5)])
    assert [b.min_qty for b in s.breaks] == [1, 100, 500]


@pytest.mark.parametrize(
    "pairs",
    [
        [],
        [(10, 5.0)],  # must start at 1
        [(1, 10.0), (100, 11.0)],  # price goes up
        [(1, 10.0), (1, 9.0)],  # duplicate min_qty
        [(1, 0.0)],  # non-positive price
    ],
)
def test_invalid_schedules_are_rejected(pairs):
    with pytest.raises(ValueError):
        PriceSchedule(pairs)


def test_unknown_discount_type_is_rejected():
    with pytest.raises(ValueError):
        PriceSchedule(PAIRS, "volume")
