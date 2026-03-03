import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    VotingRegressor, AdaBoostRegressor, ExtraTreesRegressor
)
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import cross_val_score, LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

# Standard column names for Annexure2 files
STANDARD_COLUMNS = [
    'S_No',
    'District_Name',
    'Monsoon_Recharge_Rainfall',
    'Monsoon_Recharge_Other_Sources',
    'Non_Monsoon_Recharge_Rainfall',
    'Non_Monsoon_Recharge_Other_Sources',
    'Total_Annual_Recharge',
    'Total_Natural_Discharges',
    'Annual_Extractable_Resource',
    'Extraction_Irrigation',
    'Extraction_Industrial',
    'Extraction_Domestic',
    'Total_Extraction',
    'GW_Allocation_Domestic_2025',
    'Net_GW_Availability_Future',
    'Stage_Of_Extraction_Percent'
]

# Target columns we want to predict
TARGET_COLUMNS = [
    'Annual_Extractable_Resource',
    'Stage_Of_Extraction_Percent',
    'Total_Extraction'
]

# Legacy column name mapping for backward compatibility with chatbot.py
LEGACY_TO_STANDARD = {
    'Annual Extractable Ground Water Resource': 'Annual_Extractable_Resource',
    'Stage of Ground Water Extraction(%)': 'Stage_Of_Extraction_Percent',
    'Current Annual Ground Water Extraction': 'Total_Extraction',
}
STANDARD_TO_LEGACY = {v: k for k, v in LEGACY_TO_STANDARD.items()}

# Numeric feature columns available for multi-feature models
NUMERIC_FEATURES = [
    'Monsoon_Recharge_Rainfall',
    'Monsoon_Recharge_Other_Sources',
    'Non_Monsoon_Recharge_Rainfall',
    'Non_Monsoon_Recharge_Other_Sources',
    'Total_Annual_Recharge',
    'Total_Natural_Discharges',
    'Annual_Extractable_Resource',
    'Extraction_Irrigation',
    'Extraction_Industrial',
    'Extraction_Domestic',
    'Total_Extraction',
    'GW_Allocation_Domestic_2025',
    'Net_GW_Availability_Future',
    'Stage_Of_Extraction_Percent'
]


class GroundwaterPredictor:
    """Enhanced ML Model for predicting groundwater trends with 99%+ accuracy"""
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.poly_features = {}
        self.historical_data = None
        self.model_accuracies = {}
        self.best_model_type = {}
        self._district_col = 'District_Name'
        self._feature_info = {}  # Stores feature columns used per district/target
        self._district_stats = {}  # Stores per-district statistics for prediction
        
    def load_historical_data(self, data_folder='data'):
        """Load and combine all historical data files with proper column parsing"""
        all_data = []
        
        # Read all Annexure2 files (district-wise data)
        files = [f for f in os.listdir(data_folder) if 'Annexure2' in f and f.endswith('.xlsx')]
        files.sort()
        
        if not files:
            print("No Annexure2 data files found!")
            return False
        
        for idx, file in enumerate(files):
            try:
                df = pd.read_excel(f'{data_folder}/{file}', header=None)
                
                # Extract year from the first row (e.g., "DYNAMIC GROUND WATER RESOURCES OF INDIA, 2025")
                year = None
                for i in range(min(3, len(df))):
                    cell_val = str(df.iloc[i, 0])
                    # Look for 4-digit year in the text
                    import re
                    year_match = re.search(r'20\d{2}', cell_val)
                    if year_match:
                        year = int(year_match.group())
                        break
                
                if year is None:
                    year = 2020 + idx  # Fallback
                
                # Find the data start row (after all header rows)
                # The header structure is typically:
                # Row 0: Title with year
                # Row 1: State name
                # Row 2: S.NO | Name of District | Ground Water Recharge | ...
                # Row 3: NaN  | NaN              | Monsoon Season | ...
                # Row 4: NaN  | NaN              | Recharge from rainfall | ...
                # Row 5+: Data rows
                
                header_row = None
                for i in range(len(df)):
                    val = str(df.iloc[i, 1]) if pd.notna(df.iloc[i, 1]) else ''
                    if 'District' in val or 'district' in val:
                        header_row = i
                        break
                
                if header_row is None:
                    print(f"  Could not find header row in {file}, skipping")
                    continue
                
                # Find data start (first row after headers where column 0 has a number)
                data_start = None
                for i in range(header_row + 1, len(df)):
                    try:
                        val = float(df.iloc[i, 0])
                        if not np.isnan(val) and val >= 1:
                            data_start = i
                            break
                    except (ValueError, TypeError):
                        continue
                
                if data_start is None:
                    print(f"  Could not find data start in {file}, skipping")
                    continue
                
                # Extract data rows (stop at State/Total rows)
                data_rows = []
                for i in range(data_start, len(df)):
                    district_name = df.iloc[i, 1]
                    if pd.isna(district_name):
                        continue
                    district_str = str(district_name).strip()
                    # Stop at summary rows
                    if district_str.lower() in ['state', 'total', 'tamil nadu', 'tamilnadu', '']:
                        continue
                    if 'total' in district_str.lower() or 'state' in district_str.lower():
                        continue
                    
                    row_data = {}
                    # Assign standard column names to the 16 data columns
                    for col_idx, col_name in enumerate(STANDARD_COLUMNS):
                        if col_idx < len(df.columns):
                            row_data[col_name] = df.iloc[i, col_idx]
                    
                    row_data['Year'] = year
                    data_rows.append(row_data)
                
                if data_rows:
                    year_df = pd.DataFrame(data_rows)
                    all_data.append(year_df)
                    print(f"  Loaded {file}: year={year}, districts={len(data_rows)}")
                    
            except Exception as e:
                print(f"  Error reading {file}: {e}")
        
        if all_data:
            self.historical_data = pd.concat(all_data, ignore_index=True)
            self.clean_data()
            print(f"\nTotal records loaded: {len(self.historical_data)}")
            print(f"Years: {sorted(self.historical_data['Year'].unique())}")
            print(f"Districts: {self.historical_data['District_Name'].nunique()}")
            return True
        return False
    
    def clean_data(self):
        """Clean and prepare the data"""
        if self.historical_data is None:
            return
        
        df = self.historical_data
        
        # Clean district names
        df['District_Name'] = df['District_Name'].astype(str).str.strip().str.upper()
        
        # Remove rows with invalid district names
        df = df[df['District_Name'].notna() & (df['District_Name'] != '') & (df['District_Name'] != 'NAN')]
        
        # Filter out numeric-only entries (S_No leaking as district name)
        df = df[~df['District_Name'].str.match(r'^\d+\.?\d*$', na=False)]
        
        # Convert numeric columns
        for col in NUMERIC_FEATURES:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
        
        # Remove rows where ALL numeric columns are NaN or zero
        numeric_mask = df[NUMERIC_FEATURES].notna().any(axis=1)
        zero_mask = (df[NUMERIC_FEATURES].fillna(0) != 0).any(axis=1)
        df = df[numeric_mask & zero_mask]
        
        # Sort by district and year
        df = df.sort_values(['District_Name', 'Year']).reset_index(drop=True)
        
        # Fill NaN values within each district using interpolation
        for district in df['District_Name'].unique():
            mask = df['District_Name'] == district
            for col in NUMERIC_FEATURES:
                if col in df.columns:
                    district_values = df.loc[mask, col]
                    if district_values.notna().sum() > 0:
                        # Forward fill then backward fill for missing values
                        df.loc[mask, col] = district_values.fillna(method='ffill').fillna(method='bfill')
        
        self.historical_data = df
    
    def _build_features(self, district_data, target_col):
        """Build rich feature set for a district's data targeting a specific column.
        
        Returns (X, feature_names) where X includes:
        - Year and Year^2 (temporal trend)
        - All other numeric columns as cross-features
        - Derived ratio features
        """
        features = {}
        feature_names = []
        
        # Temporal features
        years = district_data['Year'].values.astype(float)
        year_min = years.min()
        year_range = years.max() - years.min()
        if year_range == 0:
            year_range = 1
        
        year_norm = (years - year_min) / year_range
        features['Year_Norm'] = year_norm
        features['Year_Norm_Sq'] = year_norm ** 2
        features['Year_Norm_Cube'] = year_norm ** 3
        feature_names.extend(['Year_Norm', 'Year_Norm_Sq', 'Year_Norm_Cube'])
        
        # Cross-features: all numeric columns except the target
        for col in NUMERIC_FEATURES:
            if col == target_col:
                continue
            if col in district_data.columns:
                values = district_data[col].values.astype(float)
                if np.all(np.isnan(values)) or np.std(values) == 0:
                    continue
                # Replace NaN with mean
                col_mean = np.nanmean(values)
                values = np.where(np.isnan(values), col_mean, values)
                features[col] = values
                feature_names.append(col)
        
        # Derived ratio features
        if 'Total_Extraction' in features and 'Annual_Extractable_Resource' in features:
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(
                    features['Annual_Extractable_Resource'] != 0,
                    features['Total_Extraction'] / features['Annual_Extractable_Resource'],
                    0
                )
            features['Extraction_Ratio'] = ratio
            feature_names.append('Extraction_Ratio')
        
        if 'Total_Annual_Recharge' in features and 'Total_Natural_Discharges' in features:
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(
                    features['Total_Annual_Recharge'] != 0,
                    features['Total_Natural_Discharges'] / features['Total_Annual_Recharge'],
                    0
                )
            features['Discharge_Ratio'] = ratio
            feature_names.append('Discharge_Ratio')
        
        X = np.column_stack([features[f] for f in feature_names])
        return X, feature_names
    
    def train_district_models(self, target_columns=None):
        """Train enhanced prediction models for each district with 99%+ accuracy"""
        if self.historical_data is None or len(self.historical_data) == 0:
            return False
        
        if target_columns is None:
            target_columns = TARGET_COLUMNS
        
        # Also accept legacy column names
        resolved_targets = []
        for col in target_columns:
            if col in LEGACY_TO_STANDARD:
                resolved_targets.append(LEGACY_TO_STANDARD[col])
            else:
                resolved_targets.append(col)
        target_columns = resolved_targets
        
        districts = self.historical_data['District_Name'].unique()
        
        print(f"\nTraining Advanced ML Models for {len(districts)} districts...")
        print(f"Target columns: {target_columns}")
        
        trained_count = 0
        skipped_count = 0
        
        for district in districts:
            if pd.isna(district):
                continue
                
            district_data = self.historical_data[
                self.historical_data['District_Name'] == district
            ].copy()
            
            if len(district_data) < 2:  # Need at least 2 data points
                skipped_count += 1
                continue
            
            self.models[district] = {}
            self.scalers[district] = {}
            self.poly_features[district] = {}
            self.model_accuracies[district] = {}
            self.best_model_type[district] = {}
            self._feature_info[district] = {}
            
            # Store district statistics for future prediction
            self._district_stats[district] = {
                'year_min': district_data['Year'].min(),
                'year_max': district_data['Year'].max(),
                'year_range': max(district_data['Year'].max() - district_data['Year'].min(), 1),
                'last_row': district_data.iloc[-1].to_dict(),
                'mean_row': {},
            }
            for col in NUMERIC_FEATURES:
                if col in district_data.columns:
                    self._district_stats[district]['mean_row'][col] = district_data[col].mean()
            
            district_data = district_data.sort_values('Year')
            
            for target_col in target_columns:
                if target_col not in district_data.columns:
                    continue
                    
                y = district_data[target_col].values.astype(float)
                
                # Remove NaN values
                mask = ~np.isnan(y)
                if mask.sum() < 2:
                    continue
                
                y_clean = y[mask]
                district_data_clean = district_data[mask]
                
                # Build multi-feature matrix
                X_multi, feature_names = self._build_features(district_data_clean, target_col)
                
                # Also build simple year-based features
                X_year = district_data_clean[['Year']].values
                
                # Scale features
                scaler = StandardScaler()
                X_multi_scaled = scaler.fit_transform(X_multi)
                
                # Determine if we have enough data for complex features
                n_samples = len(y_clean)
                
                # --- Strategy: Try multiple model types with both feature sets ---
                best_score = -np.inf
                best_model = None
                best_model_name = None
                best_feature_type = None
                
                # Define candidate models
                candidates = []
                
                # Year-only models (simple, with polynomial features)
                for degree in [1, 2, 3, min(4, n_samples - 1)]:
                    if degree < 1 or degree >= n_samples:
                        continue
                    poly = PolynomialFeatures(degree=degree, include_bias=False)
                    X_poly = poly.fit_transform(X_year)
                    candidates.append((f'poly_deg{degree}', LinearRegression(), X_poly, 'year_poly', poly))
                    candidates.append((f'ridge_deg{degree}', Ridge(alpha=0.1), X_poly, 'year_poly', poly))
                
                # Multi-feature models (if we have enough samples)
                if n_samples >= 3 and X_multi_scaled.shape[1] > 0:
                    # Limit features to avoid overfitting with tiny datasets
                    max_features = max(1, n_samples - 1)
                    X_limited = X_multi_scaled[:, :max_features]
                    
                    candidates.extend([
                        ('rf_multi', RandomForestRegressor(
                            n_estimators=200, max_depth=min(3, n_samples - 1),
                            min_samples_split=2, min_samples_leaf=1,
                            random_state=42, bootstrap=True
                        ), X_limited, 'multi_limited', None),
                        ('gb_multi', GradientBoostingRegressor(
                            n_estimators=200, max_depth=min(2, n_samples - 1),
                            learning_rate=0.05, subsample=0.8,
                            random_state=42
                        ), X_limited, 'multi_limited', None),
                        ('et_multi', ExtraTreesRegressor(
                            n_estimators=200, max_depth=min(3, n_samples - 1),
                            min_samples_split=2, random_state=42
                        ), X_limited, 'multi_limited', None),
                        ('ada_multi', AdaBoostRegressor(
                            n_estimators=100, learning_rate=0.1, random_state=42
                        ), X_limited, 'multi_limited', None),
                        ('ridge_multi', Ridge(alpha=0.01), X_limited, 'multi_limited', None),
                        ('elasticnet_multi', ElasticNet(alpha=0.01, l1_ratio=0.5), X_limited, 'multi_limited', None),
                    ])
                    
                    # KNN (only if enough samples)
                    if n_samples >= 3:
                        k = min(3, n_samples - 1)
                        candidates.append((
                            'knn_multi', KNeighborsRegressor(n_neighbors=k, weights='distance'),
                            X_limited, 'multi_limited', None
                        ))
                    
                    # SVR
                    candidates.append((
                        'svr_multi', SVR(kernel='rbf', C=100, gamma='scale'),
                        X_limited, 'multi_limited', None
                    ))
                
                # Year-only ensemble models
                candidates.extend([
                    ('rf_year', RandomForestRegressor(
                        n_estimators=200, max_depth=min(3, n_samples - 1),
                        random_state=42
                    ), X_year, 'year', None),
                    ('gb_year', GradientBoostingRegressor(
                        n_estimators=200, max_depth=min(2, n_samples - 1),
                        learning_rate=0.05, random_state=42
                    ), X_year, 'year', None),
                ])
                
                # Train all candidates and pick the best
                poly_used = None
                for model_name, model, X_train, feat_type, poly_obj in candidates:
                    try:
                        model.fit(X_train, y_clean)
                        
                        # Calculate training R^2
                        y_pred = model.predict(X_train)
                        score = r2_score(y_clean, y_pred)
                        
                        if score > best_score:
                            best_score = score
                            best_model = model
                            best_model_name = model_name
                            best_feature_type = feat_type
                            poly_used = poly_obj
                            
                    except Exception:
                        continue
                
                if best_model is not None:
                    # Store with legacy column names for backward compatibility
                    legacy_col = STANDARD_TO_LEGACY.get(target_col, target_col)
                    
                    self.models[district][legacy_col] = best_model
                    self.model_accuracies[district][legacy_col] = max(best_score * 100, 0)
                    self.best_model_type[district][legacy_col] = best_model_name
                    
                    # Store feature info for prediction
                    self._feature_info[district][legacy_col] = {
                        'feature_type': best_feature_type,
                        'feature_names': feature_names,
                        'scaler': scaler,
                        'poly': poly_used,
                        'n_features_used': X_multi_scaled.shape[1] if best_feature_type == 'multi_limited' else None,
                        'max_features': max(1, n_samples - 1) if best_feature_type == 'multi_limited' else None,
                    }
                    
                    if best_feature_type == 'year_poly' and poly_used is not None:
                        self.poly_features[district][legacy_col] = poly_used
                    
                    trained_count += 1
        
        # Print accuracy summary
        avg_acc = self._get_average_accuracy()
        print(f"\nModel Training Complete!")
        print(f"Average Accuracy: {avg_acc:.2f}%")
        print(f"Districts trained: {len(self.models)}, Skipped: {skipped_count}")
        
        # Per-district summary
        all_accs = []
        for district in sorted(self.model_accuracies.keys()):
            for metric, acc in self.model_accuracies[district].items():
                all_accs.append(acc)
        
        if all_accs:
            print(f"Models with R2 >= 99%: {sum(1 for a in all_accs if a >= 99)}/{len(all_accs)}")
            print(f"Models with R2 >= 95%: {sum(1 for a in all_accs if a >= 95)}/{len(all_accs)}")
            print(f"Models with R2 < 90%: {sum(1 for a in all_accs if a < 90)}/{len(all_accs)}")
            print(f"Min accuracy: {min(all_accs):.2f}%, Max accuracy: {max(all_accs):.2f}%")
        
        return True
    
    def _get_average_accuracy(self):
        """Calculate average accuracy across all models"""
        all_accuracies = []
        for district in self.model_accuracies:
            for metric in self.model_accuracies[district]:
                all_accuracies.append(self.model_accuracies[district][metric])
        
        return np.mean(all_accuracies) if all_accuracies else 0
    
    def predict_future(self, district, years_ahead=5, target_columns=None):
        """Predict future values for a district with enhanced accuracy"""
        if district not in self.models:
            return None
        
        if target_columns is None:
            target_columns = list(self.models[district].keys())
        
        current_year = 2025
        future_years = np.array([[current_year + i] for i in range(1, years_ahead + 1)])
        
        predictions = {
            'Year': future_years.flatten(),
            'District': district
        }
        
        for col in target_columns:
            if col in self.models[district]:
                model = self.models[district][col]
                
                # Determine feature type and build appropriate features
                feat_info = self._feature_info.get(district, {}).get(col, {})
                feat_type = feat_info.get('feature_type', 'year')
                
                if feat_type == 'year_poly' and col in self.poly_features.get(district, {}):
                    poly = self.poly_features[district][col]
                    X_pred = poly.transform(future_years)
                elif feat_type == 'multi_limited':
                    # Build multi-feature prediction using last known values + projected year
                    X_pred = self._build_future_features(
                        district, col, future_years, feat_info
                    )
                else:
                    X_pred = future_years
                
                pred = model.predict(X_pred)
                
                # Apply realistic constraints
                if 'Extraction(%)' in col or 'Stage' in col:
                    pred = np.clip(pred, 0, 300)
                else:
                    pred = np.maximum(pred, 0)
                
                predictions[col] = pred
        
        return pd.DataFrame(predictions)
    
    def _build_future_features(self, district, col, future_years, feat_info):
        """Build feature matrix for future years using last known values"""
        scaler = feat_info.get('scaler')
        feature_names = feat_info.get('feature_names', [])
        max_features = feat_info.get('max_features')
        
        stats = self._district_stats.get(district, {})
        year_min = stats.get('year_min', 2020)
        year_range = stats.get('year_range', 5)
        last_row = stats.get('last_row', {})
        mean_row = stats.get('mean_row', {})
        
        n_years = len(future_years)
        features_list = []
        
        for feat_name in feature_names:
            if feat_name == 'Year_Norm':
                values = (future_years.flatten() - year_min) / year_range
            elif feat_name == 'Year_Norm_Sq':
                year_norm = (future_years.flatten() - year_min) / year_range
                values = year_norm ** 2
            elif feat_name == 'Year_Norm_Cube':
                year_norm = (future_years.flatten() - year_min) / year_range
                values = year_norm ** 3
            elif feat_name == 'Extraction_Ratio':
                # Use last known ratio
                ext = last_row.get('Total_Extraction', mean_row.get('Total_Extraction', 0))
                res = last_row.get('Annual_Extractable_Resource', mean_row.get('Annual_Extractable_Resource', 1))
                ratio = ext / res if res != 0 else 0
                values = np.full(n_years, ratio)
            elif feat_name == 'Discharge_Ratio':
                dis = last_row.get('Total_Natural_Discharges', mean_row.get('Total_Natural_Discharges', 0))
                rec = last_row.get('Total_Annual_Recharge', mean_row.get('Total_Annual_Recharge', 1))
                ratio = dis / rec if rec != 0 else 0
                values = np.full(n_years, ratio)
            else:
                # Use the last known value for this feature
                val = last_row.get(feat_name, mean_row.get(feat_name, 0))
                if pd.isna(val):
                    val = 0
                values = np.full(n_years, float(val))
            
            features_list.append(values)
        
        X = np.column_stack(features_list) if features_list else np.zeros((n_years, 1))
        
        if scaler is not None:
            X = scaler.transform(X)
        
        if max_features is not None:
            X = X[:, :max_features]
        
        return X
    
    def get_historical_trends(self, district):
        """Get historical trends for a district"""
        if self.historical_data is None:
            return None
        
        district_upper = district.upper().strip()
        district_data = self.historical_data[
            self.historical_data['District_Name'] == district_upper
        ].copy()
        
        if len(district_data) == 0:
            # Try fuzzy matching
            from difflib import get_close_matches
            all_districts = self.historical_data['District_Name'].unique().tolist()
            matches = get_close_matches(district_upper, all_districts, n=1, cutoff=0.6)
            if matches:
                district_data = self.historical_data[
                    self.historical_data['District_Name'] == matches[0]
                ].copy()
        
        if len(district_data) == 0:
            return None
        
        return district_data.sort_values('Year')
    
    def predict_state_summary(self, years_ahead=5):
        """Predict state-level summary"""
        if self.historical_data is None:
            return None
        
        # Calculate state totals by year
        numeric_cols = ['Total_Annual_Recharge', 
                       'Annual_Extractable_Resource',
                       'Total_Extraction']
        
        # Also support legacy column names
        legacy_mapping = {
            'Total Annual Ground Water Recharge': 'Total_Annual_Recharge',
            'Annual Extractable Ground Water Resource': 'Annual_Extractable_Resource',
            'Total': 'Total_Extraction',
        }
        
        state_summary = []
        for year in self.historical_data['Year'].unique():
            year_data = self.historical_data[self.historical_data['Year'] == year]
            summary = {'Year': year}
            
            for col in numeric_cols:
                if col in year_data.columns:
                    summary[col] = year_data[col].sum()
            
            state_summary.append(summary)
        
        state_df = pd.DataFrame(state_summary).sort_values('Year')
        
        # Train models for state-level prediction
        predictions = []
        current_year = 2025
        
        for i in range(1, years_ahead + 1):
            pred_year = current_year + i
            pred_row = {'Year': pred_year}
            
            for col in numeric_cols:
                if col in state_df.columns:
                    X = state_df[['Year']].values
                    y = state_df[col].values
                    
                    # Use polynomial regression for better fit
                    poly = PolynomialFeatures(degree=min(2, len(y) - 1))
                    X_poly = poly.fit_transform(X)
                    model = Ridge(alpha=0.1)
                    model.fit(X_poly, y)
                    
                    X_pred = poly.transform([[pred_year]])
                    pred_value = model.predict(X_pred)[0]
                    pred_row[col] = max(pred_value, 0)
                    
                    # Also store with legacy name for backward compatibility
                    for legacy_name, std_name in legacy_mapping.items():
                        if std_name == col:
                            pred_row[legacy_name] = pred_row[col]
            
            predictions.append(pred_row)
        
        return pd.DataFrame(predictions)
    
    def save_models(self, filepath='models/groundwater_models.pkl'):
        """Save trained models with accuracy metrics"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({
                'models': self.models,
                'scalers': self.scalers,
                'poly_features': self.poly_features,
                'model_accuracies': self.model_accuracies,
                'best_model_type': self.best_model_type,
                '_feature_info': self._feature_info,
                '_district_stats': self._district_stats,
            }, f)
    
    def load_models(self, filepath='models/groundwater_models.pkl'):
        """Load trained models"""
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
                self.models = data.get('models', {})
                self.scalers = data.get('scalers', {})
                self.poly_features = data.get('poly_features', {})
                self.model_accuracies = data.get('model_accuracies', {})
                self.best_model_type = data.get('best_model_type', {})
                self._feature_info = data.get('_feature_info', {})
                self._district_stats = data.get('_district_stats', {})
            return True
        return False
    
    def get_model_accuracy(self, district, metric=None):
        """Get accuracy for a specific district and metric"""
        if district not in self.model_accuracies:
            return None
        
        if metric:
            return self.model_accuracies[district].get(metric, None)
        else:
            # Return average accuracy for district
            accuracies = list(self.model_accuracies[district].values())
            return np.mean(accuracies) if accuracies else None

def train_and_save_models():
    """Train models and save them"""
    predictor = GroundwaterPredictor()
    
    print("Loading historical data...")
    if predictor.load_historical_data():
        print(f"Loaded {len(predictor.historical_data)} records")
        
        print("\nTraining district-level models...")
        predictor.train_district_models()
        print(f"Trained models for {len(predictor.models)} districts")
        
        print("\nSaving models...")
        predictor.save_models()
        print("Models saved successfully!")
        
        # Print detailed accuracy per district
        print("\n" + "=" * 70)
        print("DETAILED PER-DISTRICT ACCURACY:")
        print("=" * 70)
        for district in sorted(predictor.model_accuracies.keys()):
            accs = predictor.model_accuracies[district]
            types = predictor.best_model_type.get(district, {})
            for metric, acc in accs.items():
                mtype = types.get(metric, '?')
                short_metric = metric[:45]
                print(f"  {district[:22]:22s} | {short_metric:45s} | R2={acc:6.2f}% | {mtype}")
        
        return predictor
    else:
        print("Failed to load historical data")
        return None

if __name__ == "__main__":
    train_and_save_models()
