"""Train-fitted transforms for structural link-prediction features."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class StructuralTransform(TransformerMixin, BaseEstimator):
    """Select retained columns and apply the predeclared LR family transform."""

    def __init__(self, columns, family, dropped=None):
        self.columns = columns
        self.family = family
        self.dropped = dropped

    def fit(self, features, target=None):
        features = validate_data(self, features, dtype=np.float64, ensure_non_negative=True)
        if self.family not in ("A", "B") or self.dropped not in (*self.columns, None):
            raise ValueError("Unknown LR family or dropped feature.")
        if features.shape[1] != len(self.columns):
            raise ValueError("Unexpected input feature count.")
        self.indices_ = tuple(index for index, name in enumerate(self.columns) if name != self.dropped)
        self.columns_ = tuple(self.columns[index] for index in self.indices_)
        self.rules_ = {}
        for index, name in zip(self.indices_, self.columns_):
            rule = {"branch": "identity", "nonzero_median": None, "divisor": None}
            if self.family == "B":
                if name in ("CN", "AA"):
                    rule.update(branch="log1p", divisor=1.0)
                elif name in ("Katz", "PPR"):
                    column = features[:, index]
                    positive = column[column > 0]
                    if len(positive):
                        median = float(np.median(positive))
                        rule["nonzero_median"] = median
                        if median < 1:
                            rule.update(branch="scaled_log1p", divisor=median)
                        else:
                            rule.update(branch="log1p", divisor=1.0)
                    else:
                        rule["branch"] = "identity_all_zero_in_train"
            self.rules_[name] = rule
        return self

    def transform(self, features):
        check_is_fitted(self, "rules_")
        features = validate_data(self, features, reset=False, dtype=np.float64, ensure_non_negative=True)
        transformed = features[:, self.indices_].copy(order="C")
        for index, name in enumerate(self.columns_):
            divisor = self.rules_[name]["divisor"]
            if divisor is not None:
                transformed[:, index] = np.log1p(transformed[:, index] / divisor)
        return transformed
