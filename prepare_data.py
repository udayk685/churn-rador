"""Part 2: turn raw account rows into model-ready features and split the data."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CATEGORICAL = ["plan", "billing_cycle", "industry"]
DROP = ["account_id", "churned"]  # an ID is a name tag, not a reason to leave


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """New columns that say the story more clearly than the raw numbers."""
    out = df.copy()
    # 3 of 10 seats used says more than "10 bought" and "3 active" on their own
    out["seat_utilization"] = (out.seats_active / out.seats_purchased).round(3)
    # not answering the survey is a signal of its own (silence often means "don't care")
    out["nps_missing"] = out.last_nps.isna().astype(int)
    # annual customer whose renewal is this month or next
    out["renewal_soon"] = ((out.billing_cycle == "Annual") & (out.months_to_renewal <= 1)).astype(int)
    # share of support tickets still open
    out["unresolved_ratio"] = np.where(out.support_tickets_90d > 0,
                                       out.unresolved_tickets / out.support_tickets_90d, 0).round(3)
    return out


def to_model_matrix(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Text columns become 0/1 columns (one-hot). Missing NPS stays empty: XGBoost handles it."""
    X = pd.get_dummies(add_features(df).drop(columns=[c for c in DROP if c in df]),
                       columns=CATEGORICAL, dtype=int)
    if columns is not None:  # make an uploaded CSV line up with the training columns
        X = X.reindex(columns=columns, fill_value=0)
    return X


def split(df: pd.DataFrame, seed: int = 42):
    """70% to learn, 15% to tune, 15% locked away for the final exam. Same churn rate in each."""
    train, rest = train_test_split(df, test_size=0.30, stratify=df.churned, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest.churned, random_state=seed)
    return train, val, test


if __name__ == "__main__":
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    raw = pd.read_csv(os.path.join(here, "data", "saas_accounts.csv"))
    train, val, test = split(raw)
    X_train = to_model_matrix(train)
    for name, part in [("train", train), ("validation", val), ("test", test)]:
        print(f"{name:<10} {len(part):>5} rows, churn {part.churned.mean():.1%}")
    print(f"{X_train.shape[1]} feature columns:", list(X_train.columns))
    f = add_features(raw)
    print("churn by seat use:", f.groupby(pd.cut(f.seat_utilization, [0, .3, .5, .7, 1])).churned.mean().round(3).to_dict())
    print("churn NPS missing vs answered:", f.groupby("nps_missing").churned.mean().round(3).to_dict())
