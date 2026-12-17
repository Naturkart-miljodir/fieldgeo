"""TensorBoard logging utilities for fjelz metrics."""

import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from loguru import logger


def log_metrics_to_tensorboard(results, output_dir, class_names):
    """Log test metrics to TensorBoard.

    Args:
        results: Dictionary of metric names to values
        output_dir: Base output directory where tensorboard logs will be saved
    """
    logger.info("Logging metrics to TensorBoard")
    tensorboard_dir = os.path.join(output_dir, "tensorboard")
    os.makedirs(tensorboard_dir, exist_ok=True)

    with SummaryWriter(tensorboard_dir) as writer:
        for metric_name, metric_value in results.items():
            if torch.is_tensor(metric_value):
                if metric_value.ndim == 0:
                    # Scalar metric
                    writer.add_scalar(f"test/{metric_name}", metric_value.item(), 0)
                elif metric_value.ndim == 2:
                    # Confusion matrix - log as image
                    _log_confusion_matrix(
                        writer, metric_name, metric_value, class_names
                    )
            else:
                # Non-tensor values (e.g., regular numbers)
                if isinstance(metric_value, (int, float)):
                    writer.add_scalar(f"test/{metric_name}", metric_value, 0)

        writer.flush()

    logger.info(f"TensorBoard logs saved to {tensorboard_dir}")
    logger.info(f"View with: tensorboard --logdir {tensorboard_dir}")


def _log_confusion_matrix(writer, metric_name, confusion_matrix, class_names):
    """Log confusion matrix as image to TensorBoard.

    Args:
        writer: TensorBoard SummaryWriter
        metric_name: Name of the metric
        confusion_matrix: 2D tensor containing the confusion matrix
    """
    # Convert to numpy and create figure
    cm = confusion_matrix.cpu().numpy()
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    # Add text annotations
    thresh = cm.max() / 2.0
    # Choose format based on whether values are normalized (between 0-1) or raw counts
    fmt = ".2f" if cm.max() <= 1.0 else ".0f"
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], fmt),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )

    # Set labels and title
    ax.set_title(f"Confusion Matrix - {metric_name}", fontsize=14)
    ax.set_ylabel("True Class", fontsize=12)
    ax.set_xlabel("Predicted Class", fontsize=12)
    if cm.shape[0] == len(class_names):
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticklabels(class_names)

    plt.tight_layout()

    # Convert matplotlib figure to tensor for TensorBoard
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    buf = buf[:, :, :3]  # Remove alpha channel
    buf = np.transpose(buf, (2, 0, 1))  # HWC to CHW

    writer.add_image(f"test/{metric_name}", buf, 0)
    plt.close(fig)
