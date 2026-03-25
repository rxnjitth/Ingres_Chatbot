"""
GroundwaterPredictor — Rewritten from scratch.

Design principles:
- Single data source: All_Years_Combined sheet from the new cleaned Excel.
- Model candidates: only extrapolation-safe polynomial + Ridge regression (degree 1-3).
- Model selection: Leave-One-Out cross-validation R² (honest metric, not training R²).
- Predictions: distinct values across future years (no flat lines).
- Accuracy: report LOO-CV R², not training R².
"""

import os
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import PolynomialFeatures

warnings.filterwarnings("ignore")

# ── paths ──────────────────────────────────────────────────────────────────────
DATA_PATH  = "data/INGRES_TamilNadu_Cleaned_2020_2025.xlsx"
MODEL_PATH = "models/groundwater_models.pkl"

# ── column names in the cleaned dataset ────────────────────────────────────────
COL_DISTRICT = "District"
COL_YEAR     = "Year"

FEATURE_COLS = [
    "Monsoon_Rainfall_Recharge",
    "Monsoon_Other_Recharge",
    "NonMonsoon_Rainfall_Recharge",
    "NonMonsoon_Other_Recharge",
    "Total_Annual_Recharge",
    "Total_Natural_Discharges",
    "Annual_Extractable_Resource",
    "Extraction_Irrigation",
    "Extraction_Industrial",
    "Extraction_Domestic",
    "Total_Extraction",
    "GW_Allocation_2025",
    "Net_GW_Availability",
    "Stage_of_Extraction_Pct",
]

# targets we predict per district
TARGET_COLS = [
    "Stage_of_Extraction_Pct",
    "Annual_Extractable_Resource",
    "Total_Extraction",
]

# districts with known data gaps (zeros) — excluded from model training
SKIP_DISTRICTS = {"NAGAPATTINAM"}


class GroundwaterPredictor:
    """Predict future groundwater metrics using LOO-CV validated polynomial regression."""

    def __init__(self):
        self.models: dict        = {}   # district → {target → model_obj}
        self.polys:  dict        = {}   # district → {target → PolynomialFeatures}
        self.loo_scores: dict    = {}   # district → {target → LOO-CV R²}
        self.best_degree: dict   = {}   # district → {target → degree}
        self.historical_data: pd.DataFrame | None = None
        self._stats: dict        = {}   # district → {year_min, year_range}

    # ── data loading ──────────────────────────────────────────────────────────

    def load_historical_data(self, path: str = DATA_PATH) -> bool:
        """Load and clean the All_Years_Combined sheet."""
        try:
            df = pd.read_excel(path, sheet_name="All_Years_Combined")
        except Exception as e:
            print(f"Error loading data: {e}")
            return False

        # normalise district names
        df[COL_DISTRICT] = df[COL_DISTRICT].astype(str).str.strip().str.upper()
        df[COL_YEAR]     = pd.to_numeric(df[COL_YEAR], errors="coerce")

        # drop rows with no district / year
        df = df[df[COL_DISTRICT].notna() & df[COL_YEAR].notna()]

        # convert numeric columns
        for col in FEATURE_COLS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # fill the 3 NaNs in Total_Annual_Recharge via forward/backward fill per district
        df = df.sort_values([COL_DISTRICT, COL_YEAR]).reset_index(drop=True)
        if "Total_Annual_Recharge" in df.columns:
            df["Total_Annual_Recharge"] = (
                df.groupby(COL_DISTRICT)["Total_Annual_Recharge"]
                .transform(lambda s: s.ffill().bfill())
            )

        # remove districts with all-zero target columns (e.g. NAGAPATTINAM data gap)
        valid_mask = (df[TARGET_COLS].fillna(0) != 0).any(axis=1)
        df = df[valid_mask]

        self.historical_data = df
        print(f"Loaded {len(df)} rows | years: {sorted(df[COL_YEAR].unique())} | districts: {df[COL_DISTRICT].nunique()}")
        return True

    # ── training ─────────────────────────────────────────────────────────────

    def train_district_models(self) -> bool:
        if self.historical_data is None:
            print("No data loaded.")
            return False

        df = self.historical_data
        districts = [d for d in df[COL_DISTRICT].unique() if d not in SKIP_DISTRICTS]

        print(f"\nTraining models for {len(districts)} districts …")
        trained = skipped = 0

        all_loo_scores = []

        for district in districts:
            ddf = df[df[COL_DISTRICT] == district].sort_values(COL_YEAR).copy()
            n   = len(ddf)

            if n < 3:
                skipped += 1
                continue

            years = ddf[COL_YEAR].values.astype(float)
            y_min   = years.min()
            y_range = max(years.max() - y_min, 1.0)

            self._stats[district] = {
                "year_min":   y_min,
                "year_range": y_range,
                "last":       ddf.iloc[-1].to_dict(),
            }

            self.models[district]      = {}
            self.polys[district]       = {}
            self.loo_scores[district]  = {}
            self.best_degree[district] = {}

            # normalised year feature (prevents numerical issues with poly features)
            X_year_norm = ((years - y_min) / y_range).reshape(-1, 1)

            for target in TARGET_COLS:
                if target not in ddf.columns:
                    continue
                y = ddf[target].values.astype(float)
                if np.any(np.isnan(y)):
                    continue
                if np.std(y) < 1e-6:   # constant series — skip
                    continue

                best_model  = None
                best_poly   = None
                best_degree = 1
                best_loo    = -np.inf

                # try polynomial degrees 1 → min(3, n-2)
                max_degree = min(3, n - 2)
                for deg in range(1, max_degree + 1):
                    poly = PolynomialFeatures(degree=deg, include_bias=True)
                    X    = poly.fit_transform(X_year_norm)

                    # LOO-CV score
                    loo       = LeaveOneOut()
                    loo_preds = np.zeros(n)
                    try:
                        for train_idx, test_idx in loo.split(X):
                            m = Ridge(alpha=1.0, fit_intercept=False)
                            m.fit(X[train_idx], y[train_idx])
                            loo_preds[test_idx] = m.predict(X[test_idx])
                        loo_r2 = r2_score(y, loo_preds)
                    except Exception:
                        loo_r2 = -np.inf

                    if loo_r2 > best_loo:
                        best_loo    = loo_r2
                        best_degree = deg
                        # refit on ALL data with best degree
                        best_poly   = PolynomialFeatures(degree=deg, include_bias=True)
                        X_all       = best_poly.fit_transform(X_year_norm)
                        best_model  = Ridge(alpha=1.0, fit_intercept=False)
                        best_model.fit(X_all, y)

                if best_model is not None:
                    self.models[district][target]      = best_model
                    self.polys[district][target]       = best_poly
                    self.loo_scores[district][target]  = max(best_loo, 0.0) * 100  # as %
                    self.best_degree[district][target] = best_degree
                    all_loo_scores.append(max(best_loo, 0.0) * 100)

            if self.models[district]:
                trained += 1

        if all_loo_scores:
            avg = np.mean(all_loo_scores)
            above_90 = sum(1 for s in all_loo_scores if s >= 90)
            above_70 = sum(1 for s in all_loo_scores if s >= 70)
            print(f"\n{'='*60}")
            print(f"Training complete | {trained} districts | {skipped} skipped")
            print(f"LOO-CV R² — avg: {avg:.1f}% | ≥90%: {above_90}/{len(all_loo_scores)} | ≥70%: {above_70}/{len(all_loo_scores)}")
            print(f"{'='*60}\n")

        return bool(self.models)

    # ── prediction ────────────────────────────────────────────────────────────

    def predict_future(self, district: str, years_ahead: int = 5) -> pd.DataFrame | None:
        district = district.upper().strip()
        if district not in self.models:
            return None

        stats   = self._stats[district]
        y_min   = stats["year_min"]
        y_range = stats["year_range"]

        future_years = np.arange(2026, 2026 + years_ahead, dtype=float)
        year_norm    = ((future_years - y_min) / y_range).reshape(-1, 1)

        rows = {"Year": future_years.astype(int), "District": district}

        for target, model in self.models[district].items():
            poly   = self.polys[district][target]
            X_pred = poly.transform(year_norm)
            preds  = model.predict(X_pred)

            # physical constraints
            if "Pct" in target or "Stage" in target:
                preds = np.clip(preds, 0.0, 300.0)
            else:
                preds = np.maximum(preds, 0.0)

            rows[target] = preds

        return pd.DataFrame(rows)

    def get_historical_trends(self, district: str) -> pd.DataFrame | None:
        if self.historical_data is None:
            return None
        district = district.upper().strip()
        ddf = self.historical_data[self.historical_data[COL_DISTRICT] == district]
        if ddf.empty:
            from difflib import get_close_matches
            matches = get_close_matches(district, self.historical_data[COL_DISTRICT].unique(), n=1, cutoff=0.6)
            if matches:
                ddf = self.historical_data[self.historical_data[COL_DISTRICT] == matches[0]]
        return ddf.sort_values(COL_YEAR) if not ddf.empty else None

    def predict_state_summary(self, years_ahead: int = 5) -> pd.DataFrame | None:
        if self.historical_data is None:
            return None

        summarise_cols = ["Total_Annual_Recharge", "Annual_Extractable_Resource", "Total_Extraction"]
        future_years   = list(range(2026, 2026 + years_ahead))
        rows = []

        for yr in future_years:
            row = {"Year": yr}
            for col in summarise_cols:
                if col not in self.historical_data.columns:
                    continue
                state_by_year = (
                    self.historical_data.groupby(COL_YEAR)[col].sum()
                )
                ys = state_by_year.index.values.astype(float)
                vs = state_by_year.values.astype(float)
                if len(ys) < 2:
                    continue
                y_min   = ys.min()
                y_range = max(ys.max() - y_min, 1.0)
                X_hist  = ((ys - y_min) / y_range).reshape(-1, 1)

                poly    = PolynomialFeatures(degree=min(2, len(ys) - 1), include_bias=True)
                X_h     = poly.fit_transform(X_hist)
                model   = Ridge(alpha=1.0, fit_intercept=False)
                model.fit(X_h, vs)

                x_fut   = np.array([[(yr - y_min) / y_range]])
                X_f     = poly.transform(x_fut)
                row[col] = float(np.maximum(model.predict(X_f)[0], 0.0))
            rows.append(row)

        return pd.DataFrame(rows)

    def get_model_accuracy(self, district: str, metric: str | None = None) -> float | None:
        district = district.upper().strip()
        if district not in self.loo_scores:
            return None
        scores = self.loo_scores[district]
        if metric:
            return scores.get(metric)
        return float(np.mean(list(scores.values()))) if scores else None

    # ── persistence ───────────────────────────────────────────────────────────

    def save_models(self, path: str = MODEL_PATH) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "models":      self.models,
            "polys":       self.polys,
            "loo_scores":  self.loo_scores,
            "best_degree": self.best_degree,
            "_stats":      self._stats,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        print(f"Models saved → {path}")

    def load_models(self, path: str = MODEL_PATH) -> bool:
        if not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.models      = data.get("models", {})
        self.polys       = data.get("polys", {})
        self.loo_scores  = data.get("loo_scores", {})
        self.best_degree = data.get("best_degree", {})
        self._stats      = data.get("_stats", {})
        return bool(self.models)

    # keep backward compat key that chatbot.py checks
    @property
    def model_accuracies(self):
        return self.loo_scores


# ── standalone training entry point ──────────────────────────────────────────
if __name__ == "__main__":
    p = GroundwaterPredictor()
    if p.load_historical_data():
        p.train_district_models()
        p.save_models()

        print("\n--- Sample predictions ---")
        for district in ["CHENNAI", "COIMBATORE", "MADURAI"]:
            pred = p.predict_future(district, years_ahead=5)
            if pred is not None:
                print(f"\n{district}:")
                print(pred[["Year", "Stage_of_Extraction_Pct"]].to_string(index=False))
                acc = p.get_model_accuracy(district)
                print(f"  LOO-CV accuracy: {acc:.1f}%")
            else:
                print(f"{district}: no model")
    else:
        print("Failed to load data.")
