# Active Learning Strategy: Which Predictions to Label?

## Question
What would be the most beneficial for the model: to add labels where the predictions are the most uncertain and wrong? Or focus on the predictions where the model thinks that it is certain but wrong?

## Answer: Focus on High Confidence but WRONG Predictions

### Why This is More Valuable

1. **Systematic Errors**: These reveal where the model has learned incorrect patterns. The model confidently misclassifies these cases, meaning it has a fundamental misunderstanding that needs correction.

2. **Higher Impact**: Correcting high-confidence errors teaches the model to distinguish between confusing classes (e.g., "Snøleie" vs "Våt- og kildesnøleie" that look similar but have different moisture/snow patterns).

3. **Reduces Harmful Predictions**: High-confidence wrong predictions are the most dangerous in production - users will trust them, leading to incorrect decisions.

4. **Class Boundary Refinement**: These cases often occur at challenging class boundaries where features overlap. Training on these sharpens decision boundaries.

### Strategy Implementation

```yaml
# Strategy 1: High confidence, likely wrong (focus on top2/top3 competitors)
selection_strategy: top
n_per_grid: 50
# Then manually review cases where:
# - confidence_max > 0.7 (high confidence)
# - confidence_margin < 0.15 (but competitor is close)
# - visual inspection shows it's wrong
```

## Second Best: High Uncertainty AND Wrong

These are useful but less impactful because:
- Model already "knows" it's confused (low confidence)
- May represent genuinely ambiguous cases
- Less likely to cause production errors (users see low confidence)

### When to Use Each Strategy

| Strategy | Use When | Example |
|----------|----------|---------|
| **High confidence + wrong** | Fixing systematic misclassifications | Model always calls wet snowbeds "dry heath" with 90% confidence |
| **High uncertainty + wrong** | Adding rare edge cases | Transition zones, mixed vegetation, unusual terrain |
| **Low confidence + correct** | Rare but valid examples | Unusual but correct cases the model should trust more |

## Recommended Workflow

```yaml
# Config for finding high-confidence potential errors
selection_strategy: top
n_per_grid: 100  # Get more samples

# Then filter in FiftyOne:
# 1. confidence_max > 0.70
# 2. Sort by confidence_margin (ascending) - small margins = competitors close
# 3. Look for top2_class or top3_class that seems more correct visually
# 4. Flag those for correction
```

## Metrics to Track

```python
# High-confidence errors (most valuable)
high_conf_wrong = (confidence_max > 0.7) & (pred_class != true_class)

# Uncertain but wrong (second priority)
uncertain_wrong = (confidence_max < 0.5) & (pred_class != true_class)

# Uncertain but correct (rare edge cases)
uncertain_correct = (confidence_max < 0.5) & (pred_class == true_class)
```

## Practical Example with FiftyOne

```python
import fiftyone as fo

# Load dataset
dataset = fo.load_dataset("predictions_snoleie_review_raster")

# View 1: High confidence, small margin (potential errors)
high_conf_small_margin = dataset.match(
    (F("confidence_max") > 0.7) &
    (F("confidence_margin") < 0.15)
).sort_by("confidence_margin")  # Smallest margins first

# View 2: High confidence, check if top2/top3 looks more correct
potential_errors = dataset.match(
    (F("confidence_max") > 0.7) &
    (F("confidence_margin") < 0.20)
).sort_by("confidence_max", reverse=True)

# View 3: Uncertain predictions (lower priority)
uncertain = dataset.match(
    F("confidence_max") < 0.5
).sort_by("uncertainty_entropy", reverse=True)
```

## Using Uncertainty Metrics from Output

The raster-based prediction processing outputs these metrics for identifying high-confidence errors:

- **confidence_max**: Highest class probability (0-100)
- **confidence_margin**: Difference between top1 and top2 (0-100)
- **confidence_margin_2_3**: Difference between top2 and top3
- **top1_class**, **top2_class**, **top3_class**: Top 3 predicted classes
- **uncertainty_entropy**: Shannon entropy across all classes
- **uncertainty_score**: Combined uncertainty metric
- **uncertainty_category**: high/medium/low

### Filter for High-Confidence Potential Errors

```python
# In FiftyOne, create a saved view:
suspicious_predictions = dataset.match(
    (F("confidence_max") > 70) &  # High confidence
    (F("confidence_margin") < 15) &  # But top2 is close
    (F("top2_class").is_in(["Våt- og kildesnøleie", "Arktisk-alpin hei og leside"]))  # Confusable classes
)
```

## Bottom Line

**Focus on high-confidence mistakes first.** These teach the model the most because they represent systematic errors in learned features, not just ambiguous cases. Use the uncertainty metrics (`confidence_margin`, `top2_class`, `top3_class`) in your output to identify where the model is confidently wrong about class boundaries.

### Priority Order for Labeling

1. **Highest Priority**: High confidence + visually wrong (systematic errors)
2. **Medium Priority**: High uncertainty + visually wrong (edge cases)
3. **Lower Priority**: Low confidence + visually correct (rare valid examples)
4. **Lowest Priority**: High confidence + visually correct (model is already right)

## References

- Active Learning literature: uncertainty sampling vs. margin sampling
- Error analysis: precision/recall by confidence threshold
- Hard negative mining in computer vision
