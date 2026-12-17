# Uncertainty Metrics in Predictions

This document describes all the uncertainty metrics automatically calculated by the `prepare-predictions` command and how they can be used to evaluate model predictions.

## Overview

When processing predictions, the tool automatically calculates comprehensive uncertainty metrics from the probability columns (NA-* columns). These metrics help identify:
- High-confidence predictions (for validation)
- Low-confidence predictions (for review/correction)
- Class confusion patterns (for model improvement)
- Areas of high uncertainty (for additional training data)

## Calculated Columns

### 1. `class_name` (String)

**Description:** The mapped class name from `class_id` using the QML style file or inline mapping.

**Source:** Mapped from `class_id` column using the class mapping configuration.

**Use Cases:**
- Filter predictions by class
- Human-readable class labels
- Required for `prepare-polygon` workflow

**Example Values:** `"Snøleie"`, `"Rabbe"`, `"Vann"`

---

### 2. `confidence_max` (Integer, 0-100)

**Description:** The highest probability among all classes for this prediction.

**Calculation:** `max(all NA-* probabilities)`

**Use Cases:**
- **High values (>70)**: Very confident predictions, good candidates for validation
- **Medium values (40-70)**: Moderate confidence, may need review
- **Low values (<40)**: Low confidence, likely errors or difficult cases

**Selection Strategy:**
- `selection_strategy: top` → Select highest `confidence_max` values
- `selection_strategy: bottom` → Select lowest `confidence_max` values

**Example:** If `NA-T32=85`, `NA-T33=10`, `NA-TA03=5`, then `confidence_max=85`

---

### 3. `confidence_top2_sum` (Integer, 0-100)

**Description:** Sum of the top 2 highest probabilities.

**Calculation:** `top1_prob + top2_prob`

**Use Cases:**
- **High values (>90)**: Model is certain, but may be confused between 2 classes
- **Medium values (60-90)**: Model sees multiple possibilities
- **Low values (<60)**: Model is very uncertain across many classes

**Interpretation:**
- High `confidence_top2_sum` with low `confidence_margin` → Class confusion
- Low `confidence_top2_sum` → General uncertainty

**Example:** If top probabilities are `85, 10, 5`, then `confidence_top2_sum=95`

---

### 4. `confidence_top3_sum` (Integer, 0-100)

**Description:** Sum of the top 3 highest probabilities.

**Calculation:** `top1_prob + top2_prob + top3_prob`

**Use Cases:**
- Identify if model is confused between 2-3 specific classes
- Distinguish between focused confusion vs. general uncertainty
- **High values (>95)**: Model narrows down to 2-3 classes
- **Low values (<80)**: Probability spread across many classes

**Example:** If top probabilities are `85, 10, 5`, then `confidence_top3_sum=100`

---

### 5. `confidence_margin` (Integer, 0-100)

**Description:** Difference between the top prediction and the second-best prediction.

**Calculation:** `top1_prob - top2_prob`

**Use Cases:**
- **High margin (>30)**: Clear winner, confident prediction
- **Medium margin (10-30)**: Some confusion between top 2 classes
- **Low margin (<10)**: Strong confusion, model can't decide

**Class Mixup Detection:**
- Low `confidence_margin` indicates the model is confused between the top 2 classes
- Use `class_mixup` mode to find these cases

**Example:** If `NA-T32=85`, `NA-T33=75`, then `confidence_margin=10` (confused!)

---

### 6. `confidence_margin_2_3` (Integer, 0-100)

**Description:** Difference between the 2nd and 3rd highest probabilities.

**Calculation:** `top2_prob - top3_prob`

**Use Cases:**
- Identify 3-way class confusion
- Distinguish between 2-class vs 3-class confusion patterns
- **Low values**: Model confused between 3 classes

**Example:** If probabilities are `50, 45, 40`, then `confidence_margin_2_3=5` (3-way confusion)

---

### 7. `uncertainty_entropy` (Float, 0-100)

**Description:** Normalized Shannon entropy of the probability distribution. Higher values indicate more uncertainty.

**Calculation:**
```python
# Normalize probabilities to sum to 1
probs_normalized = probabilities / sum(probabilities)

# Calculate Shannon entropy
entropy = -sum(p * log2(p) for p in probs_normalized)

# Normalize to 0-100 scale
max_entropy = log2(number_of_classes)
uncertainty_entropy = (entropy / max_entropy) * 100
```

**Use Cases:**
- **Low entropy (<30)**: Probability mass concentrated in few classes
- **Medium entropy (30-60)**: Moderate spread
- **High entropy (>60)**: Probability spread evenly across many classes

**Interpretation:**
- High entropy → Model is very uncertain, considers many classes equally likely
- Low entropy → Model is confident, even if the top prediction might be wrong

**Best for:** Finding generally uncertain predictions across all classes

---

### 8. `top1_class`, `top2_class`, `top3_class` (String)

**Description:** The NA-code (column name) of the class with the 1st, 2nd, and 3rd highest probabilities.

**Use Cases:**
- Identify which classes the model is confused between
- Analyze class confusion patterns
- Filter for specific class mixups

**Example:**
- `top1_class="NA-T32"` (Snøleie)
- `top2_class="NA-T33"` (Rabbe)
- `top3_class="NA-TA03"` (Nakent berg)

**Class Mixup Mode:**
Use these fields to find predictions where specific classes appear in top 3:
```yaml
selection_mode: class_mixup
mixup_classes: ["NA-T32", "NA-T33"]  # Find Snøleie/Rabbe confusion
```

---

### 9. `uncertainty_score` (Float, 0-100)

**Description:** Combined weighted uncertainty score. Higher values = more uncertain.

**Calculation:**
```python
uncertainty_score = (
    (100 - confidence_max) * 0.3 +      # 30% weight on low confidence
    (100 - confidence_margin) * 0.4 +   # 40% weight on small margin
    uncertainty_entropy * 0.3            # 30% weight on entropy
)
```

**Use Cases:**
- **Primary metric for `all_classes` selection mode**
- Combines multiple uncertainty signals into one score
- Useful for ranking predictions by overall uncertainty

**Interpretation:**
- **High score (>60)**: Very uncertain, good candidate for review
- **Medium score (30-60)**: Moderate uncertainty
- **Low score (<30)**: Confident prediction

**Selection:**
```yaml
selection_mode: all_classes
n_per_grid: 500  # Select 500 highest uncertainty_score per grid
```

---

### 10. `uncertainty_category` (String)

**Description:** Categorical label based on confidence and margin thresholds.

**Calculation:**
```python
if confidence_max >= 50 and confidence_margin >= 20:
    category = "confident"
elif confidence_max >= 30 and confidence_margin >= 10:
    category = "moderate"
else:
    category = "uncertain"
```

**Values:**
- `"confident"`: High confidence, clear winner
- `"moderate"`: Medium confidence or some confusion
- `"uncertain"`: Low confidence or strong confusion

**Use Cases:**
- Quick filtering in QGIS or FiftyOne
- Summary statistics (e.g., "80% confident, 15% moderate, 5% uncertain")
- Quality control thresholds

---

### 11. `grid_id` (Integer)

**Description:** Identifier of the 100km grid cell this prediction came from.

**Use Cases:**
- Track spatial distribution of selections
- Ensure balanced sampling across regions
- Debug grid-based processing

---

## Practical Usage Examples

### Example 1: Find High-Confidence Snøleie Predictions

**Goal:** Validate model performance on clear cases

**Strategy:**
```yaml
selection_mode: single_class
target_class: "Snøleie"
selection_strategy: top
n_per_grid: 500
```

**What to look for:**
- `confidence_max > 80`
- `confidence_margin > 30`
- `uncertainty_category = "confident"`

---

### Example 2: Find Snøleie/Rabbe Confusion

**Goal:** Improve model's ability to distinguish similar classes

**Strategy:**
```yaml
selection_mode: class_mixup
mixup_classes: ["NA-T32", "NA-T33"]  # Snøleie and Rabbe
n_per_grid: 500
```

**What to look for:**
- Low `confidence_margin` (<15)
- `top1_class` and `top2_class` are the mixup classes
- Medium to high `confidence_top2_sum` (>70)

---

### Example 3: Find Most Uncertain Predictions

**Goal:** Find difficult cases for additional training data

**Strategy:**
```yaml
selection_mode: all_classes
n_per_grid: 500
```

**What to look for:**
- High `uncertainty_score` (>60)
- High `uncertainty_entropy` (>50)
- Low `confidence_margin` (<20)
- `uncertainty_category = "uncertain"`

---

### Example 4: Find Low-Confidence Predictions of a Specific Class

**Goal:** Find potential errors in Snøleie predictions

**Strategy:**
```yaml
selection_mode: single_class
target_class: "Snøleie"
selection_strategy: bottom  # Lowest confidence
n_per_grid: 500
```

**What to look for:**
- Low `confidence_max` (<50)
- Low `confidence_margin` (<15)
- Check if `top2_class` or `top3_class` might be correct instead

---

## Filtering in QGIS

After running `prepare-predictions`, you can further filter the output GeoPackage in QGIS:

```sql
-- Very confident predictions
"confidence_max" > 80 AND "confidence_margin" > 30

-- Class confusion cases
"confidence_margin" < 15 AND "confidence_max" > 40

-- High uncertainty
"uncertainty_score" > 60

-- Specific class mixup
"top1_class" = 'NA-T32' AND "top2_class" = 'NA-T33'

-- Low confidence for a specific class
"class_name" = 'Snøleie' AND "confidence_max" < 50
```

---

## Filtering in FiftyOne

After running `prepare-polygon` and `visualize`, you can filter in FiftyOne using the custom fields:

1. Expand the detection fields in the sidebar
2. Add filters for:
   - `confidence_max`
   - `uncertainty_score`
   - `uncertainty_category`
   - `top1_class`, `top2_class`, `top3_class`

---

## Summary Table

| Metric | Range | High Value Means | Best For |
|--------|-------|------------------|----------|
| `confidence_max` | 0-100 | Very confident | Finding clear predictions |
| `confidence_margin` | 0-100 | Clear winner | Detecting class confusion |
| `confidence_top2_sum` | 0-100 | Focused on 2 classes | 2-class confusion |
| `confidence_top3_sum` | 0-100 | Focused on 3 classes | 3-class confusion |
| `uncertainty_entropy` | 0-100 | Very uncertain | General uncertainty |
| `uncertainty_score` | 0-100 | Very uncertain | Overall uncertainty ranking |

---

## Recommended Workflows

### Workflow 1: Model Validation
1. Select top 500 confident predictions per class
2. Review in FiftyOne
3. Calculate accuracy on these "easy" cases

### Workflow 2: Error Analysis
1. Select bottom 500 predictions per class (low confidence)
2. Review in FiftyOne
3. Identify systematic errors

### Workflow 3: Class Confusion Analysis
1. Select class mixup predictions for problematic class pairs
2. Review spatial patterns
3. Collect additional training data for these cases

### Workflow 4: Active Learning
1. Select most uncertain predictions (all_classes mode)
2. Manually label these difficult cases
3. Add to training set for next model iteration
