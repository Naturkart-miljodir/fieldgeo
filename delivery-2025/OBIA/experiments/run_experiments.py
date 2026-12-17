#!/usr/bin/env python
"""
Experiment runner for fjellkartlegging sensitivity analysis.

Usage:
    uv run python run_experiments.py --all                    # Run all pending experiments
    uv run python run_experiments.py exp001 exp002            # Run specific experiments
    uv run python run_experiments.py --list                   # List all experiments
"""

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml
from loguru import logger


# Get paths relative to this script's location
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_EXPERIMENTS_FILE = SCRIPT_DIR / "configs" / "fjell_experiment_config_example.yaml"


def load_experiments(experiments_file):
    """Load experiments from YAML file."""
    if not experiments_file.exists():
        logger.error(f"Experiments file not found: {experiments_file}")
        sys.exit(1)

    with open(experiments_file) as f:
        data = yaml.safe_load(f)

    return data.get("experiments", {})


def save_experiments(experiments, experiments_file):
    """Save experiments back to YAML file."""
    with open(experiments_file, "w") as f:
        yaml.dump(
            {"experiments": experiments}, f, default_flow_style=False, sort_keys=False
        )


def list_experiments(experiments, group_filter=None):
    """List all experiments with their status."""
    # Filter by group if specified
    if group_filter:
        experiments = {
            exp_id: exp_data
            for exp_id, exp_data in experiments.items()
            if exp_data.get("group") == group_filter
        }
        if not experiments:
            logger.warning(f"No experiments found in group '{group_filter}'")
            return

    logger.info("Available experiments:")
    print("\n" + "=" * 80)
    for exp_id, exp_data in experiments.items():
        build_status = exp_data["build_status"]
        train_status = exp_data["train_status"]
        test_status = exp_data.get("test_status", "pending")

        # Status symbol
        if (
            build_status == "completed"
            and train_status == "completed"
            and test_status == "completed"
        ):
            status_symbol = "✓"
        elif build_status == "completed" and train_status == "completed":
            status_symbol = "◑"
        elif build_status == "completed":
            status_symbol = "◐"
        else:
            status_symbol = "○"

        print(f"{status_symbol} {exp_id:<10} - {exp_data['description']}")
        print(f"   Group: {exp_data.get('group', 'none')}")
        print(f"   Config: {exp_data['config_file']}")
        print(
            f"   Status: Build={build_status}, Train={train_status}, Test={test_status}"
        )
        if exp_data.get("date_run"):
            print(f"   Date: {exp_data['date_run']}")
        if exp_data.get("notes"):
            print(f"   Notes: {exp_data['notes']}")
        print()
    print("=" * 80 + "\n")


def validate_experiment_config(exp_id, exp_data):
    """Validate that experiment config has all required fields with valid values."""
    errors = []

    # Required fields
    required_fields = {
        "group": str,
        "config_file": str,
        "results_dir": str,
        "description": str,
        "build_status": str,
        "train_status": str,
        "test_status": str,
    }

    # Check required fields exist and have correct type
    for field, expected_type in required_fields.items():
        if field not in exp_data:
            errors.append(f"Missing required field: '{field}'")
        elif exp_data[field] is None:
            errors.append(f"Required field '{field}' cannot be null")
        elif not isinstance(exp_data[field], expected_type):
            errors.append(
                f"Field '{field}' must be of type {expected_type.__name__}, got {type(exp_data[field]).__name__}"
            )

    # Validate status values
    valid_statuses = ["pending", "completed"]
    for status_field in ["build_status", "train_status", "test_status"]:
        if status_field in exp_data and exp_data[status_field] not in valid_statuses:
            errors.append(
                f"Field '{status_field}' must be one of {valid_statuses}, got '{exp_data[status_field]}'"
            )

    # Validate test_datasets structure if present
    if "test_datasets" in exp_data:
        if not isinstance(exp_data["test_datasets"], list):
            errors.append("Field 'test_datasets' must be a list")
        else:
            for i, test_ds in enumerate(exp_data["test_datasets"]):
                if not isinstance(test_ds, dict):
                    errors.append(f"test_datasets[{i}] must be a dictionary")
                    continue
                if "name" not in test_ds:
                    errors.append(f"test_datasets[{i}] missing required field 'name'")
                if "shapes_path" not in test_ds:
                    errors.append(f"test_datasets[{i}] missing required field 'shapes_path'")

    # Check for deprecated fields and warn
    deprecated_fields = ["test_aoi_path", "splits_aoi_path"]
    for field in deprecated_fields:
        if field in exp_data:
            logger.warning(
                f"[{exp_id}] Field '{field}' is deprecated and not used by run_experiments.py"
            )

    return errors


def validate_experiment(exp_id, exp_data):
    """Validate that all required files exist for an experiment."""
    errors = []

    # Validate config structure first
    config_errors = validate_experiment_config(exp_id, exp_data)
    errors.extend(config_errors)

    # Check config file exists
    if "config_file" in exp_data:
        config_file = PROJECT_ROOT / exp_data["config_file"]
        if not config_file.exists():
            errors.append(f"Config file not found: {config_file}")

    # Check splits_path exists if provided
    if "splits_path" in exp_data and exp_data["splits_path"]:
        splits_path = Path(exp_data["splits_path"])
        if not splits_path.exists():
            errors.append(f"Splits file not found: {splits_path}")

    # Validate test dataset paths
    if "test_datasets" in exp_data and isinstance(exp_data["test_datasets"], list):
        for i, test_ds in enumerate(exp_data["test_datasets"]):
            if not isinstance(test_ds, dict):
                continue  # Skip if not a dict, already caught by config validation

            ds_name = test_ds.get("name", f"dataset_{i}")

            # Check shapes_path exists
            if "shapes_path" in test_ds:
                shapes_path = Path(test_ds["shapes_path"])
                if not shapes_path.exists():
                    errors.append(
                        f"Test dataset '{ds_name}': shapes_path not found: {shapes_path}"
                    )

            # Check aoi_path exists if provided
            if "aoi_path" in test_ds and test_ds["aoi_path"]:
                aoi_path = Path(test_ds["aoi_path"])
                if not aoi_path.exists():
                    errors.append(
                        f"Test dataset '{ds_name}': aoi_path not found: {aoi_path}"
                    )

    return errors


def get_git_commit_hash():
    """Get the current git commit hash."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=PROJECT_ROOT,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.warning("Could not retrieve git commit hash")
        return "unknown"


def run_subprocess_with_logging(command: list[str], exp_id: str, max_lines: int = 100) -> None:
    """
    Run subprocess with real-time console output AND error capture.

    Streams output to console in real-time, but also captures it in a buffer.
    If the command fails, the last N lines are logged to the log file.

    Args:
        command: Command to run
        exp_id: Experiment ID for logging context
        max_lines: Maximum lines to capture for error logging

    Raises:
        subprocess.CalledProcessError: If command fails
    """
    from collections import deque

    # Use deque with maxlen to keep only last N lines
    output_buffer = deque(maxlen=max_lines)

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1  # Line buffered
    )

    # Stream output line by line
    if process.stdout:
        for line in process.stdout:
            # Print to console in real-time
            print(line, end='')
            # Store in buffer for error logging
            output_buffer.append(line.rstrip())

    # Wait for process to complete
    return_code = process.wait()

    # If failed, log the captured output
    if return_code != 0:
        logger.error(f"[{exp_id}] Command failed with exit code {return_code}")
        logger.error(f"[{exp_id}] Failed command: {' '.join(str(c) for c in command)}")

        num_lines = len(output_buffer)
        if num_lines > 0:
            logger.error(f"[{exp_id}] Last {num_lines} lines of output:")
            for line in output_buffer:
                logger.error(f"[{exp_id}]   {line}")

        raise subprocess.CalledProcessError(return_code, command)


def run_experiment(exp_id, exp_data):
    """Run a single experiment with new workflow:
    1. Build train segments
    2. Train model with spatial splits
    3. Build and test on multiple test datasets
    """
    # Resolve config file path relative to project root
    config_file = PROJECT_ROOT / exp_data["config_file"]

    # Create experiment output directory using results_dir from config
    results_dir = Path(exp_data["results_dir"])
    output_dir = results_dir / exp_id
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Starting experiment: {exp_id}")
    logger.info(f"Description: {exp_data['description']}")
    logger.info(f"Config: {config_file}")
    logger.info(f"Output: {output_dir}")

    # Capture git commit hash at start of experiment
    git_hash = get_git_commit_hash()
    logger.info(f"Git commit: {git_hash}")

    build_status = exp_data.get("build_status", "pending")
    train_status = exp_data.get("train_status", "pending")
    test_status = exp_data.get("test_status", "pending")

    build_success = False
    train_success = False
    test_success = False

    # Model metadata variables
    num_features = None
    num_classes = None
    model_class = None
    latest_model = None

    try:
        # Step 1: Build TRAIN segments (skip if already completed)
        segments_path = output_dir / "segments_train.gpkg"

        if build_status == "completed" and segments_path.exists():
            logger.info(f"[{exp_id}] Step 1/4: Build train segments already completed, skipping...")
            build_success = True
        else:
            logger.info(f"[{exp_id}] Step 1/4: Building train segments...")
            build_cmd = [
                "uv",
                "run",
                "fjelz",
                "build",
                "-c",
                str(config_file),
                "--dataloader-mode",
                "train",
                "-o",
                str(output_dir),
            ]
            logger.debug(f"Running: {' '.join(build_cmd)}")
            run_subprocess_with_logging(build_cmd, exp_id)
            build_success = True
            logger.success(f"[{exp_id}] Build train segments completed successfully!")

        # Step 2: Train model with spatial splits (skip if already completed)
        model_eval_dir = output_dir / "model_eval"

        if train_status == "completed":
            logger.info(f"[{exp_id}] Step 2/4: Train already completed, skipping...")
            train_success = True

            # Find existing model for testing
            import glob
            import joblib

            model_files = glob.glob(str(model_eval_dir / "*_segmentation_model.pkl"))
            if model_files:
                latest_model = max(model_files, key=lambda x: Path(x).stat().st_mtime)
                logger.info(f"Found existing model for testing: {latest_model}")

                # Extract model metadata from existing model
                try:
                    model = joblib.load(latest_model)
                    num_classes = len(model.classes_)
                    num_features = model.n_features_in_
                    model_class = type(model).__name__
                    logger.info(
                        f"Model metadata: {model_class} with {num_features} features, {num_classes} classes"
                    )
                except Exception as e:
                    logger.warning(f"Could not extract model metadata: {e}")
                    num_features = None
                    num_classes = None
                    model_class = None
        else:
            logger.info(f"[{exp_id}] Step 2/4: Training model with spatial splits...")
            model_eval_dir.mkdir(parents=True, exist_ok=True)

            train_cmd = [
                "uv",
                "run",
                "fjelz",
                "train",
                "-s",
                str(segments_path),
                "-o",
                str(model_eval_dir),
            ]

            # Add splits_path if provided
            if "splits_path" in exp_data and exp_data["splits_path"]:
                splits_path = exp_data["splits_path"]
                logger.info(f"Using spatial splits from: {splits_path}")
                train_cmd.extend(["--splits-path", str(splits_path)])

            logger.debug(f"Running: {' '.join(train_cmd)}")
            run_subprocess_with_logging(train_cmd, exp_id)
            train_success = True
            logger.success(f"[{exp_id}] Train completed successfully!")

            # Extract model metadata after training
            if train_success:
                import joblib
                import glob

                # Find the most recently created model file
                model_files = glob.glob(
                    str(model_eval_dir / "*_segmentation_model.pkl")
                )
                if model_files:
                    latest_model = max(
                        model_files, key=lambda x: Path(x).stat().st_mtime
                    )
                    logger.info(f"Loading model to extract metadata: {latest_model}")

                    try:
                        model = joblib.load(latest_model)
                        num_classes = len(model.classes_)
                        num_features = model.n_features_in_
                        model_class = type(model).__name__
                        logger.info(
                            f"Model metadata: {model_class} with {num_features} features, {num_classes} classes"
                        )
                    except Exception as e:
                        logger.warning(f"Could not extract model metadata: {e}")
                        num_features = None
                        num_classes = None
                        model_class = None
                else:
                    logger.warning("No model file found to extract metadata")
                    num_features = None
                    num_classes = None
                    model_class = None
            else:
                num_features = None
                num_classes = None
                model_class = None

        # Step 3 & 4: Build and test on multiple test datasets
        if test_status == "completed":
            logger.info(f"[{exp_id}] Steps 3-4: Test already completed, skipping...")
            test_success = True
        elif build_success and train_success:
            # Get test datasets from config
            test_datasets = exp_data.get("test_datasets", [])

            if not test_datasets:
                logger.warning(f"[{exp_id}] No test_datasets specified, skipping testing")
                test_success = False
            else:
                logger.info(f"[{exp_id}] Steps 3-4: Testing model on {len(test_datasets)} dataset(s)...")
                all_tests_passed = True

                for test_ds in test_datasets:
                    ds_name = test_ds["name"]
                    shapes_path = test_ds["shapes_path"]
                    aoi_path = test_ds.get("aoi_path")  # Optional, defaults to shapes_path
                    buffer = test_ds.get("buffer")  # Optional buffer mask in pixels

                    logger.info(f"[{exp_id}] Testing on dataset: {ds_name}")

                    # Build test segments for this dataset
                    test_segments_filename = f"segments_test_{ds_name}.gpkg"
                    test_segments_path = output_dir / test_segments_filename

                    if not test_segments_path.exists():
                        logger.info(f"Building test segments for {ds_name}...")
                        build_cmd = [
                            "uv",
                            "run",
                            "fjelz",
                            "build",
                            "-c",
                            str(config_file),
                            "--dataloader-mode",
                            "test",
                            "--output-name",
                            test_segments_filename,
                            "-o",
                            str(output_dir),
                            "--key",
                            f"test_dataset.init_args.datasets.nin_ds.init_args.shapes_path={shapes_path}",
                        ]

                        # Set aoi_path using --key for both nin_ds and test_sampler
                        # If aoi_path is provided, use it; otherwise use shapes_path
                        effective_aoi_path = aoi_path if aoi_path else shapes_path
                        build_cmd.extend([
                            "--key",
                            f"test_dataset.init_args.datasets.nin_ds.init_args.aoi_path={effective_aoi_path}",
                            "--key",
                            f"test_sampler.init_args.aoi_path={effective_aoi_path}",
                        ])

                        if buffer is not None:
                            build_cmd.extend(["--buffer-mask", str(buffer)])
                            logger.info(f"Using buffer mask: {buffer} pixels")

                        logger.debug(f"Running: {' '.join(build_cmd)}")
                        run_subprocess_with_logging(build_cmd, exp_id)
                        logger.success(f"Test segments for {ds_name} built successfully!")
                    else:
                        logger.info(f"Using existing test segments at {test_segments_path}")

                    # Run test
                    test_results_dir = output_dir / f"test_results_{ds_name}"
                    test_results_dir.mkdir(parents=True, exist_ok=True)

                    test_cmd = [
                        "uv",
                        "run",
                        "fjelz",
                        "test",
                        "-m",
                        str(latest_model),
                        "-s",
                        str(test_segments_path),
                        "-t",
                        str(shapes_path),
                        "-o",
                        str(test_results_dir),
                    ]

                    logger.debug(f"Running: {' '.join(test_cmd)}")
                    run_subprocess_with_logging(test_cmd, exp_id)
                    logger.success(f"Test on {ds_name} completed successfully!")

                test_success = all_tests_passed
                if test_success:
                    logger.success(f"[{exp_id}] All tests completed successfully!")
        else:
            logger.warning(f"[{exp_id}] Skipping test step as build or train failed")

        if build_success and train_success and test_success:
            logger.success(f"[{exp_id}] Experiment completed successfully!")

        return {
            "build": build_success,
            "train": train_success,
            "test": test_success,
            "git_hash": git_hash,
            "num_features": num_features,
            "num_classes": num_classes,
            "model_class": model_class,
        }

    except subprocess.CalledProcessError as e:
        # Error details already logged by run_subprocess_with_logging
        logger.error(f"[{exp_id}] Experiment failed with subprocess error")
        return {
            "build": build_success,
            "train": train_success,
            "test": test_success,
            "git_hash": git_hash,
            "num_features": None,
            "num_classes": None,
            "model_class": None,
        }
    except Exception as e:
        logger.error(f"[{exp_id}] Unexpected error: {e}")
        # Log full traceback for unexpected errors
        import traceback
        logger.error(f"[{exp_id}] Traceback:\n{traceback.format_exc()}")
        return {
            "build": build_success,
            "train": train_success,
            "test": test_success,
            "git_hash": git_hash,
            "num_features": None,
            "num_classes": None,
            "model_class": None,
        }


def main():
    parser = argparse.ArgumentParser(
        description="Run sensitivity analysis experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --all                                Run all pending experiments
  %(prog)s --all --group input_data_2025q4      Run all pending in group
  %(prog)s exp001 exp002                        Run specific experiments
  %(prog)s --list                               List all experiments
  %(prog)s --list --group input_data_2025q4     List experiments in group
  %(prog)s --list-groups                        List all experiment groups
  %(prog)s --config experiments_custom.yaml --all    Use custom config file

Notes:
  - Each experiment must specify a 'results_dir' in its config
  - Use relative path 'results' for local repo or absolute path '/mnt/s/...' for network storage
  - Git commit hash is automatically captured when experiments complete
        """,
    )
    parser.add_argument(
        "experiment_ids",
        nargs="*",
        help="Specific experiment IDs to run (e.g., exp001 exp002)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all pending experiments (optionally filtered by --group)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all experiments and exit (optionally filtered by --group)",
    )
    parser.add_argument(
        "--list-groups",
        action="store_true",
        help="List all experiment groups and exit",
    )
    parser.add_argument(
        "--group",
        type=str,
        default=None,
        help="Filter experiments by group name",
    )
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default=None,
        help=f"Path to experiments config file (default: {DEFAULT_EXPERIMENTS_FILE.name})",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default=None,
        help="Directory to save log files (default: experiments/logs)",
    )

    args = parser.parse_args()

    # Set up file logging
    log_dir = Path(args.log_dir) if args.log_dir else SCRIPT_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Create log filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"run_experiments_{timestamp}.log"

    # Add file handler to logger (no compression, plain text files)
    logger.add(
        log_file,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
        level="DEBUG",
        rotation="10 MB",
        retention="30 days",
    )

    logger.info(f"Logging to file: {log_file}")

    # Resolve config file path
    if args.config:
        experiments_file = Path(args.config)
        if not experiments_file.is_absolute():
            # If relative path, resolve relative to configs directory
            experiments_file = SCRIPT_DIR / "configs" / experiments_file
    else:
        experiments_file = DEFAULT_EXPERIMENTS_FILE

    logger.info(f"Using experiments config: {experiments_file}")

    # Load experiments
    experiments = load_experiments(experiments_file)

    # List groups if requested
    if args.list_groups:
        groups = {}
        for exp_id, exp_data in experiments.items():
            group = exp_data.get("group", "ungrouped")
            if group not in groups:
                groups[group] = []
            groups[group].append(exp_id)

        print("\n" + "=" * 80)
        print("EXPERIMENT GROUPS")
        print("=" * 80)
        for group, exp_ids in sorted(groups.items()):
            print(f"\n{group} ({len(exp_ids)} experiments):")
            for exp_id in exp_ids:
                status = experiments[exp_id]
                build = status.get("build_status", "?")
                train = status.get("train_status", "?")
                test = status.get("test_status", "?")
                if (
                    build == "completed"
                    and train == "completed"
                    and test == "completed"
                ):
                    symbol = "✓"
                elif build == "completed" and train == "completed":
                    symbol = "◑"
                elif build == "completed":
                    symbol = "◐"
                else:
                    symbol = "○"
                print(f"  {symbol} {exp_id}")
        print("\n" + "=" * 80 + "\n")
        return

    # List experiments if requested
    if args.list:
        list_experiments(experiments, group_filter=args.group)
        return

    # Determine which experiments to run
    if args.all:
        # Filter by group if specified
        filtered_experiments = experiments
        if args.group:
            filtered_experiments = {
                exp_id: exp_data
                for exp_id, exp_data in experiments.items()
                if exp_data.get("group") == args.group
            }
            if not filtered_experiments:
                logger.error(f"No experiments found in group '{args.group}'")
                sys.exit(1)

        exp_ids_to_run = [
            exp_id
            for exp_id, exp_data in filtered_experiments.items()
            if (
                exp_data.get("build_status") == "pending"
                or exp_data.get("train_status") == "pending"
                or exp_data.get("test_status") == "pending"
            )
        ]
        if not exp_ids_to_run:
            logger.info("No pending experiments to run.")
            list_experiments(filtered_experiments)
            return

        group_msg = f" in group '{args.group}'" if args.group else ""
        logger.info(
            f"Running all pending experiments{group_msg}: {', '.join(exp_ids_to_run)}"
        )
    elif args.experiment_ids:
        exp_ids_to_run = args.experiment_ids
        # Validate experiment IDs
        invalid_ids = [exp_id for exp_id in exp_ids_to_run if exp_id not in experiments]
        if invalid_ids:
            logger.error(f"Invalid experiment IDs: {', '.join(invalid_ids)}")
            logger.info("Available experiments:")
            list_experiments(experiments)
            sys.exit(1)
    else:
        parser.print_help()
        sys.exit(1)

    # Validate all experiments before running
    logger.info(f"Validating {len(exp_ids_to_run)} experiment(s)...")
    validation_failed = False
    for exp_id in exp_ids_to_run:
        exp_data = experiments[exp_id]
        errors = validate_experiment(exp_id, exp_data)
        if errors:
            validation_failed = True
            logger.error(f"Validation failed for experiment '{exp_id}':")
            for error in errors:
                logger.error(f"  - {error}")

    if validation_failed:
        logger.error(
            "\nValidation failed! Please fix the errors above before running experiments."
        )
        sys.exit(1)

    logger.success("All experiments validated successfully!")

    # Run experiments
    logger.info(f"\nWill run {len(exp_ids_to_run)} experiment(s)")

    results = {}
    for exp_id in exp_ids_to_run:
        exp_data = experiments[exp_id]
        logger.info("\n" + "=" * 80)

        result = run_experiment(exp_id, exp_data)
        results[exp_id] = result

        # Update experiment status based on what completed
        if result["build"]:
            experiments[exp_id]["build_status"] = "completed"
        if result["train"]:
            experiments[exp_id]["train_status"] = "completed"
        if result["test"]:
            experiments[exp_id]["test_status"] = "completed"

        # Update date, git hash, and model metadata if fully completed
        if result["build"] and result["train"] and result["test"]:
            experiments[exp_id]["date_run"] = datetime.now().strftime("%Y-%m-%d")
            experiments[exp_id]["git_commit_hash"] = result["git_hash"]

            # Add model metadata if available
            if result["num_features"] is not None:
                experiments[exp_id]["num_features"] = result["num_features"]
            if result["num_classes"] is not None:
                experiments[exp_id]["num_classes"] = result["num_classes"]
            if result["model_class"] is not None:
                experiments[exp_id]["model_class"] = result["model_class"]

        save_experiments(experiments, experiments_file)
        logger.success(
            f"Updated {exp_id} status: build={experiments[exp_id]['build_status']}, train={experiments[exp_id]['train_status']}, test={experiments[exp_id].get('test_status', 'pending')}"
        )

    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("Experiment run summary:")
    for exp_id, result in results.items():
        build_status = "✓" if result["build"] else "✗"
        train_status = "✓" if result["train"] else "✗"
        test_status = "✓" if result["test"] else "✗"
        logger.info(
            f"  {exp_id}: Build {build_status}, Train {train_status}, Test {test_status}"
        )
    logger.info("=" * 80)

    # Exit with error code if any step failed
    all_success = all(r["build"] and r["train"] and r["test"] for r in results.values())
    if not all_success:
        sys.exit(1)


if __name__ == "__main__":
    main()
