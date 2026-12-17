import geopandas as gpd
import numpy as np

labels_path = "/mnt/s/Projects/19097_Fjellkartlegging_NiN/Refereransedata/merged/nin3_labels_20241124.gpkg"  # noqa: E501

labels = gpd.read_file(labels_path)

# Calculate test size for each class (20% with max 20 samples)
test_indices = []
for class_name in labels["class"].unique():
    class_indices = labels[labels["class"] == class_name].index
    n_samples = min(
        20, int(len(class_indices) * 0.2)
    )  # Take 20% but max 20 samples
    test_indices.extend(
        np.random.choice(class_indices, size=n_samples, replace=False)
    )

# Create test and train sets
test_set = labels.loc[test_indices]

# Save the sets (optional)
test_set.to_file("nin3_labels_test_20241124.gpkg", driver="GPKG")

# Print total distribution
print("\nTotal distribution:")
print(labels["class"].value_counts())

# Print test set distribution
print("\nTest set class distribution:")
print(test_set["class"].value_counts())
