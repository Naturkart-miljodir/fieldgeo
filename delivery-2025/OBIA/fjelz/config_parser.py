from importlib import import_module
from pathlib import Path

import geopandas as gpd
import torch
import yaml
from loguru import logger


def instantiate_from_config(config):
    if isinstance(config, dict) and "class_path" in config:
        module_name, class_name = config["class_path"].rsplit(".", 1)
        module = import_module(module_name)
        cls = getattr(module, class_name)

        init_args = config.get("init_args", {})
        instantiated_args = {
            k: instantiate_from_config(v) for k, v in init_args.items()
        }

        return cls(**instantiated_args)
    elif isinstance(config, dict):
        return {k: instantiate_from_config(v) for k, v in config.items()}
    elif isinstance(config, list):
        return [instantiate_from_config(item) for item in config]
    else:
        return config


def apply_key_overrides(config, key_overrides):
    """Apply key-value overrides to a config dictionary.

    Args:
        config: Configuration dictionary to modify
        key_overrides: List of strings in format 'path.to.key=value'

    Returns:
        Modified config dictionary
    """
    for key_value in key_overrides:
        if "=" not in key_value:
            logger.warning(f"Invalid key-value pair: {key_value}. Skipping.")
            continue
        key_path, value = key_value.split("=", 1)
        keys = key_path.split(".")

        # Navigate to the nested key
        current = config
        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            current = current[k]

        # Try to convert value to appropriate type
        try:
            if value.lower() == "true":
                value = True
            elif value.lower() == "false":
                value = False
            elif value.isdigit():
                value = int(value)
            else:
                try:
                    value = float(value)
                except ValueError:
                    pass  # Keep as string
        except AttributeError:
            pass  # Keep as string if no lower() method

        current[keys[-1]] = value
        logger.info(f"Set {key_path} = {value}")

    return config


def get_dataloader(config_path, mode="train", key_overrides=None):
    # Load the configuration
    with open(config_path) as file:
        config = yaml.safe_load(file)

    # Apply key overrides if provided
    if key_overrides:
        config = apply_key_overrides(config, key_overrides)

    # Instantiate the dataloader
    dataset = instantiate_from_config(config[f"{mode}_dataset"])
    sampler = instantiate_from_config(config[f"{mode}_sampler"])
    sampler.initialize(dataset)
    dataloader = torch.utils.data.DataLoader(
        dataset, sampler=sampler, **config["dataloader_kwargs"]
    )
    return dataloader


def get_metrics(config_path, mode="test"):
    # Load the configuration
    with open(config_path) as file:
        config = yaml.safe_load(file)

    # Check if metrics exist for this mode
    metrics_key = f"{mode}_metrics"
    if metrics_key not in config:
        return {}

    # Instantiate metrics
    metrics_config = config[metrics_key]
    metrics = {}
    for name, metric_config in metrics_config.items():
        metrics[name] = instantiate_from_config(metric_config)
        metrics[name].reset()

    return metrics


if __name__ == "__main__":
    dataloader = get_dataloader(mode="train")
    for batch in dataloader:
        print(batch.keys())
        break
