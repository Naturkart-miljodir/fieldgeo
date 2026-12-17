import torch
from tqdm import tqdm

from fjelz.dataloader import get_dataloader

# Initialize the dataloader using the s2 config
dataloader = get_dataloader(config_path="other/s2_config.yaml", mode="predict")

# Test the dataloader
sampler = dataloader.sampler
dataset = dataloader.dataset


def create_snow_mask(s2_data):
    """
    Creates a snow mask where:
    - Snow (class 11) = 1
    - Valid data (all other classes except 0,1) = 0
    - Invalid data (classes 0,1) = -1
    """
    snow_mask = torch.zeros_like(s2_data, dtype=torch.int8)
    snow_mask[s2_data == 11] = 1  # Snow class
    snow_mask[torch.isin(s2_data, torch.tensor([0, 1]))] = -1  # Invalid data
    return snow_mask


def calculate_time_weights(dates_tensor):
    """
    Calculate weights based on half the time gap to previous and next dates.
    Handles wrap-around for first and last dates.

    Args:
        dates_tensor: tensor of dates in YYYYMMDD format
    """
    # Convert YYYYMMDD format to number of days since epoch
    dates = dates_tensor.squeeze()  # Remove batch dimension
    years = (dates // 10000).long()
    months = ((dates % 10000) // 100).long()
    days = (dates % 100).long()

    # Convert to days since epoch using a simple approximation
    # (year * 365 + month * 30 + day)
    days_since_epoch = years * 365 + months * 30 + days

    n = len(days_since_epoch)
    weights = torch.zeros(n, dtype=torch.float32)

    for i in range(n):
        # Get gap to previous date (wrap to last if first)
        prev_idx = (i - 1) % n
        prev_gap = days_since_epoch[i] - days_since_epoch[prev_idx]
        if i == 0:  # If first date, use gap to last date in previous year
            prev_gap = prev_gap % 365  # Handle year wrap-around

        # Get gap to next date (wrap to first if last)
        next_idx = (i + 1) % n
        next_gap = days_since_epoch[next_idx] - days_since_epoch[i]
        if i == n - 1:  # If last date, use gap to first date in next year
            next_gap = next_gap % 365  # Handle year wrap-around

        # Weight is half of both gaps
        weights[i] = (prev_gap + next_gap) / 2

    return weights


def fill_nodata_snow_mask(snow_mask):
    """
    Fill nodata (-1) values in snow mask based on surrounding time values:
    - If prev and next are both snow (1) -> fill with 1
    - If prev and next are both no-snow (0) -> fill with 0
    - If mixed or both invalid -> fill with 0.5

    Args:
        snow_mask (torch.Tensor): Snow mask with values [-1, 0, 1]

    Returns:
        torch.Tensor: Filled snow mask with values [0, 0.5, 1]
    """

    # Roll tensor to get previous and next values
    prev_values = snow_mask.roll(1, dims=0)
    next_values = snow_mask.roll(-1, dims=0)

    # Create filled mask (convert to float for 0.5 values)
    filled_mask = snow_mask.float()

    # Find nodata positions
    nodata_mask = snow_mask == -1

    # Create conditions for filling
    both_snow = (prev_values == 1) & (next_values == 1)
    both_nosnow = (prev_values == 0) & (next_values == 0)

    # Fill values where we have nodata
    filled_mask[nodata_mask & both_snow] = 1.0
    filled_mask[nodata_mask & both_nosnow] = 0.0
    filled_mask[nodata_mask & ~(both_snow | both_nosnow)] = 0.5

    return filled_mask


for batch in tqdm(dataloader, desc="Processing batches"):
    s2_data = batch["s2"]
    s2_dates = batch["s2_dates"]

    # Create and fill snow mask
    snow_mask = create_snow_mask(s2_data)
    filled_snow_mask = fill_nodata_snow_mask(snow_mask)

    # Calculate time weights
    time_weights = calculate_time_weights(s2_dates)

    # Calculate weighted snow fraction (now including partial snow)
    weighted_snow = (
        filled_snow_mask.sum(dim=(0, 1)) * time_weights[:, None, None]
    )

    # Calculate final fraction (simplified since all pixels are now valid)
    weighted_snow_fraction = weighted_snow.sum(dim=0) / time_weights.sum()

    # Create mock item dictionary
    item = {
        "snow_pred": weighted_snow_fraction.unsqueeze(0),
        "index": batch["index"],
    }

    # Write prediction using sampler windows
    index = batch["index"]
    window = sampler.windows[index]
    dataset.write_prediction(
        item=item,
        window=window,
    )
