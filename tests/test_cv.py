import pandas as pd

from src.cv import make_folds, split_masks


def test_no_training_row_after_cut(env):
    f = env["feats"]
    folds, final = make_folds(f["date"], env["cfg"])
    for fold in folds + [final]:
        tr, va = split_masks(f, fold)
        assert f.loc[tr, "date"].max() <= fold["cut"]
        assert f.loc[va, "date"].min() > fold["cut"]
        assert not (tr & va).any()
        assert f.loc[va, "date"].nunique() == env["cfg"]["horizon"]


def test_folds_are_chronological_and_test_untouched(env):
    folds, final = make_folds(env["feats"]["date"], env["cfg"])
    cuts = [pd.Timestamp(x["cut"]) for x in folds]
    assert cuts == sorted(cuts)
    assert all(pd.Timestamp(x["val_end"]) <= pd.Timestamp(final["cut"]) for x in folds)   # CV never sees test window
    assert pd.Timestamp(final["val_end"]) == env["feats"]["date"].max()
