import datetime as dt

import polars as pl
import pytest

from ml_lab.packs.targets import (
    make_excess_rank_targets,
    make_tbl_targets,
    purge_train_mask,
)


def _trading_days(start: dt.date, count: int) -> list[dt.date]:
    days: list[dt.date] = []
    cur = start
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur += dt.timedelta(days=1)
    return days


def test_tbl_day1_tp_not_overridden_by_later_both_hit() -> None:
    dates = _trading_days(dt.date(2025, 1, 2), 8)
    # Warmup bars 0..3: close=100, high=101, low=99 -> ATR(3) at idx 3 = 2.0, vol=0.02
    # pt_mult=1.5, sl_mult=1.5 -> TP=+0.03 (103.0), SL=-0.03 (97.0)
    highs = [101.0, 101.0, 101.0, 101.0, 104.0, 106.0, 100.5, 100.5]
    lows = [99.0, 99.0, 99.0, 99.0, 99.5, 95.0, 99.5, 99.5]
    closes = [100.0, 100.0, 100.0, 100.0, 103.5, 100.0, 100.0, 100.0]

    df = pl.DataFrame(
        {
            "symbol": ["BBCA.JK"] * len(dates),
            "date": dates,
            "high_adj": highs,
            "low_adj": lows,
            "close_adj": closes,
        }
    )

    out = make_tbl_targets(df, horizon=3, pt_mult=1.5, sl_mult=1.5, atr_window=3)
    row = out.filter(pl.col("entry_date") == dates[3])
    assert row.height == 1
    assert row["label"][0] == 2
    assert row["label_end_date"][0] == dates[4]
    assert row["ret_at_touch"][0] == pytest.approx(0.03, rel=1e-5)


def test_tbl_same_bar_both_hit_is_loss_and_tail_excluded() -> None:
    dates = _trading_days(dt.date(2025, 1, 2), 12)
    highs = [101.0] * 4 + [105.0] + [101.0] * 7
    lows = [99.0] * 4 + [95.0] + [99.0] * 7
    closes = [100.0] * 12

    df = pl.DataFrame(
        {
            "symbol": ["BBRI.JK"] * len(dates),
            "date": dates,
            "high_adj": highs,
            "low_adj": lows,
            "close_adj": closes,
        }
    )

    out = make_tbl_targets(df, horizon=3, pt_mult=1.5, sl_mult=1.5, atr_window=3)

    # Initial atr_window (3) warmup bars and last horizon (3) bars must be excluded
    assert out.height == 12 - 3 - 3
    entry_set = set(out["entry_date"].to_list())
    for d in dates[:3]:
        assert d not in entry_set
    for d in dates[-3:]:
        assert d not in entry_set

    # Every emitted row must strictly satisfy entry_date < label_end_date
    assert out.filter(pl.col("entry_date") >= pl.col("label_end_date")).height == 0

    # Day-1 both TP & SL hit at index 4 for entry index 3 resolves conservatively to LOSS (0)
    row = out.filter(pl.col("entry_date") == dates[3])
    assert row.height == 1
    assert row["label"][0] == 0
    assert row["label_end_date"][0] == dates[4]
    assert row["ret_at_touch"][0] == pytest.approx(-0.03, rel=1e-5)


def test_tbl_with_benchmark_subtracts_excess_return() -> None:
    dates = _trading_days(dt.date(2025, 2, 3), 8)
    # Warmup 0..3 -> ATR=2.0, vol=0.02, TP=+0.03, SL=-0.03
    # Day 4 (t+1): raw high=+3.5%, low=+1.0%, close=+3.2% -> raw hits TP
    highs = [101.0, 101.0, 101.0, 101.0, 103.5, 103.6, 103.6, 103.6]
    lows = [99.0, 99.0, 99.0, 99.0, 101.0, 101.5, 101.5, 101.5]
    closes = [100.0, 100.0, 100.0, 100.0, 103.2, 103.5, 103.5, 103.5]

    candles = pl.DataFrame(
        {
            "symbol": ["TLKM.JK"] * len(dates),
            "date": dates,
            "high_adj": highs,
            "low_adj": lows,
            "close_adj": closes,
        }
    )

    raw_out = make_tbl_targets(candles, horizon=3, pt_mult=1.5, sl_mult=1.5, atr_window=3)
    raw_row = raw_out.filter(pl.col("entry_date") == dates[3])
    assert raw_row["label"][0] == 2

    # Benchmark drifts +2.0% on t+1, flipping raw +3.5% TP to excess +1.5% NEUTRAL
    bench_neutral = pl.DataFrame(
        {
            "date": dates,
            "bench_ret": [0.0, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0],
        }
    )
    exc_out = make_tbl_targets(
        candles, horizon=3, pt_mult=1.5, sl_mult=1.5, atr_window=3, benchmark_df=bench_neutral
    )
    exc_row = exc_out.filter(pl.col("entry_date") == dates[3])
    assert exc_row["label"][0] == 1
    assert exc_row["label_end_date"][0] == dates[6]
    assert exc_row["ret_at_touch"][0] == pytest.approx(0.015, rel=1e-5)

    # Stronger benchmark rally (+8.0% on t+1) flips excess low return (0.01 - 0.08 = -0.07 <= -0.03) to LOSS (0)
    bench_loss = pl.DataFrame(
        {
            "date": dates,
            "bench_ret": [0.0, 0.0, 0.0, 0.0, 0.08, 0.0, 0.0, 0.0],
        }
    )
    loss_out = make_tbl_targets(
        candles, horizon=3, pt_mult=1.5, sl_mult=1.5, atr_window=3, benchmark_df=bench_loss
    )
    loss_row = loss_out.filter(pl.col("entry_date") == dates[3])
    assert loss_row["label"][0] == 0
    assert loss_row["label_end_date"][0] == dates[4]


def test_excess_rank_targets_quantiles_and_end_date() -> None:
    dates = _trading_days(dt.date(2025, 3, 3), 6)
    # 5 symbols with distinct 3-bar forward returns
    daily_factors = {
        "SYM0": 0.99,
        "SYM1": 1.00,
        "SYM2": 1.01,
        "SYM3": 1.02,
        "SYM4": 1.03,
    }
    rows: list[dict[str, object]] = []
    for sym, factor in daily_factors.items():
        price = 100.0
        for d in dates:
            rows.append(
                {
                    "symbol": sym,
                    "date": d,
                    "high_adj": price * 1.01,
                    "low_adj": price * 0.99,
                    "close_adj": price,
                }
            )
            price *= factor

    candles = pl.DataFrame(rows)
    bench = pl.DataFrame({"date": dates, "bench_ret": [0.005] * len(dates)})

    out = make_excess_rank_targets(candles, bench, horizon=3, n_quantiles=5)
    assert out.columns == [
        "entry_date",
        "symbol",
        "excess_ret",
        "rank_pct",
        "quantile",
        "label_end_date",
    ]
    # 6 bars with horizon=3 -> 3 valid entry dates * 5 symbols = 15 rows
    assert out.height == 15
    assert out.filter(pl.col("entry_date") >= pl.col("label_end_date")).height == 0

    day0 = out.filter(pl.col("entry_date") == dates[0]).sort("excess_ret")
    assert day0["symbol"].to_list() == ["SYM0", "SYM1", "SYM2", "SYM3", "SYM4"]
    assert day0["quantile"].to_list() == [0, 1, 2, 3, 4]
    rank_pcts = day0["rank_pct"].to_list()
    assert all(0.0 <= r <= 1.0 for r in rank_pcts)
    assert rank_pcts == sorted(rank_pcts)


def test_purge_train_mask_trading_days_and_hourly_embargo() -> None:
    # Part A: trading days (weekends skipped cleanly)
    days = _trading_days(dt.date(2025, 4, 1), 25)
    entry_dates = [days[i] for i in range(len(days) - 2)]
    label_end_dates = [days[i + 2] for i in range(len(days) - 2)]

    # Test fold is days[8..11]
    test_start = days[8]
    test_end = days[11]
    embargo_steps = 5

    mask = purge_train_mask(
        entry_dates=entry_dates,
        label_end_dates=label_end_dates,
        test_start_date=test_start,
        test_end_date=test_end,
        embargo_steps=embargo_steps,
    )
    assert len(mask) == len(entry_dates)

    # Pre-test: kept iff label_end_date < test_start (days[6] ends at days[8] -> False; days[5] ends at days[7] -> True)
    for i, (ent, end, keep) in enumerate(zip(entry_dates, label_end_dates, mask)):
        if ent < test_start:
            assert keep == (end < test_start), f"Pre-test mismatch at idx={i}"
        elif test_start <= ent <= test_end:
            assert keep is False, f"In-test sample should be False at idx={i}"
        else:
            # Post-test: days[12..16] (5 unique trading bars after test_end=days[11]) must be False; days[17+] True
            expected = i >= 12 + embargo_steps
            assert keep is expected, f"Post-test embargo mismatch at idx={i} ({ent})"

    # Part B: hourly datetime timestamps with embargo_steps=24
    t0 = dt.datetime(2025, 5, 1, 0, 0)
    hours = [t0 + dt.timedelta(hours=k) for k in range(60)]
    h_entries = hours[:-2]
    h_ends = hours[2:]
    h_test_start = hours[15]
    h_test_end = hours[20]

    h_mask = purge_train_mask(
        entry_dates=h_entries,
        label_end_dates=h_ends,
        test_start_date=h_test_start,
        test_end_date=h_test_end,
        embargo_steps=24,
        unique_index=hours,
    )
    for i, (ent, end, keep) in enumerate(zip(h_entries, h_ends, h_mask)):
        if ent < h_test_start:
            assert keep == (end < h_test_start)
        elif h_test_start <= ent <= h_test_end:
            assert keep is False
        else:
            # Next 24 hourly bars (hours[21..44]) are embargoed; hours[45+] are kept
            assert keep is (i >= 21 + 24)
