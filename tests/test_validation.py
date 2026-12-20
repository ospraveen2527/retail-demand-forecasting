
from src import data


def test_clean_data_passes_validation(env):
    assert all(data.validate(env["long"]).values())


def test_validation_catches_defects(env):
    bad = env["long"].copy()
    bad.loc[bad.index[5], "sales"] = -3
    assert not data.validate(bad)["no_negative_sales"]
    bad2 = env["long"].iloc[1:].reset_index(drop=True)
    assert not data.validate(bad2)["row_count_is_full_grid"]


def test_leading_zeros_are_inactive(env):
    d = env["long"]
    assert not d.loc[~d["is_active"], "sales"].any()
    first = d[d["is_active"]].groupby("id", observed=True)["date"].min()
    assert (first == d[d["is_active"]].groupby("id", observed=True)["first_sale_date"].first()).all()


def test_stockout_flags_only_long_zero_runs(env):
    d = env["long"]
    assert (d.loc[d["is_stockout"], "sales"] == 0).all()
