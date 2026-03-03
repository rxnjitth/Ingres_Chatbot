"""Independent verification of the trained GroundwaterPredictor model."""
import pandas as pd
import numpy as np
from ml_predictor import GroundwaterPredictor

print("=" * 70)
print("VERIFICATION: Loading saved model and checking accuracy")
print("=" * 70)

predictor = GroundwaterPredictor()

# 1. Load saved models
assert predictor.load_models(), "FAIL: Could not load saved models!"
print(f"[PASS] Loaded saved models")
print(f"  Districts with models: {len(predictor.models)}")

# 2. Check all districts have models
print(f"\n--- Districts trained ---")
for d in sorted(predictor.models.keys()):
    metrics = list(predictor.models[d].keys())
    print(f"  {d}: {len(metrics)} models")

# 3. Accuracy summary
all_accs = []
for district in predictor.model_accuracies:
    for metric, acc in predictor.model_accuracies[district].items():
        all_accs.append(acc)

avg = np.mean(all_accs) if all_accs else 0
minimum = min(all_accs) if all_accs else 0
above_99 = sum(1 for a in all_accs if a >= 99)

print(f"\n--- Accuracy Summary ---")
print(f"  Total models: {len(all_accs)}")
print(f"  Average R2: {avg:.2f}%")
print(f"  Min R2: {minimum:.2f}%")
print(f"  Models >= 99%: {above_99}/{len(all_accs)}")

# 4. Test predictions
print(f"\n--- Testing Predictions ---")
predictor.load_historical_data()

test_districts = ['CHENNAI', 'COIMBATORE', 'MADURAI']
for district in test_districts:
    result = predictor.predict_future(district, years_ahead=3)
    if result is not None:
        print(f"\n  {district} predictions:")
        print(f"  {result.to_string(index=False)}")
    else:
        print(f"  {district}: No prediction (model not found)")

# 5. Test state summary
print(f"\n--- State Summary Prediction ---")
state_pred = predictor.predict_state_summary(years_ahead=3)
if state_pred is not None:
    print(state_pred.to_string(index=False))

# 6. Final verdict
print(f"\n{'=' * 70}")
if avg >= 99:
    print(f"RESULT: PASS - Average accuracy {avg:.2f}% >= 99%")
else:
    print(f"RESULT: FAIL - Average accuracy {avg:.2f}% < 99%")
print(f"{'=' * 70}")
