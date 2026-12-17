"""Test thread safety of configuration manager singleton."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from cdse_download.config.manager import ConfigManager
from cdse_download.config.manager import get_config_manager


@pytest.fixture
def reset_config_manager():
    """Reset the global config manager singleton before and after test."""
    from cdse_download.config import manager

    # Store original value
    original_manager = manager._config_manager

    # Reset for test
    manager._config_manager = None

    yield

    # Restore original value
    manager._config_manager = original_manager


def test_singleton_thread_safety(reset_config_manager):
    """Test that get_config_manager() is thread-safe and returns the same instance."""
    instances = []
    ready_event = threading.Event()

    def create_instance():
        """Create a config manager instance."""
        # Wait for all threads to be ready
        ready_event.wait()
        instance = get_config_manager()
        instances.append(instance)
        return instance

    # Create multiple threads trying to create the singleton
    num_threads = 20
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(create_instance) for _ in range(num_threads)]

        # Signal all threads to start at once
        ready_event.set()

        # Wait for all threads to complete
        for future in futures:
            future.result()

    # Check that all instances are the same
    assert len(instances) == num_threads
    unique_instances = set(id(instance) for instance in instances)
    assert (
        len(unique_instances) == 1
    ), f"Expected 1 unique instance, got {len(unique_instances)}"

    # All instances should be the same ConfigManager instance
    for instance in instances:
        assert isinstance(instance, ConfigManager)
        assert instance is instances[0]


def test_singleton_different_parameters(reset_config_manager):
    """Test that singleton ignores parameters after first creation."""
    # First call with specific parameters
    manager1 = get_config_manager(
        config_path="/tmp/test1.yml",
        profile="test1",
        auto_create_dirs=False,
    )

    # Second call with different parameters - should return same instance
    manager2 = get_config_manager(
        config_path="/tmp/test2.yml",
        profile="test2",
        auto_create_dirs=True,
    )

    assert manager1 is manager2
    assert manager1.config_path.name == "test1.yml"
    assert manager1.profile == "test1"
    assert manager1.auto_create_dirs is False


def test_singleton_multiple_calls(reset_config_manager):
    """Test that multiple calls to get_config_manager return the same instance."""
    manager1 = get_config_manager()
    manager2 = get_config_manager()
    manager3 = get_config_manager()

    assert manager1 is manager2
    assert manager2 is manager3
    assert manager1 is manager3


def test_singleton_with_different_threads(reset_config_manager):
    """Test that different threads get the same singleton instance."""
    instances = []

    def get_instance():
        instance = get_config_manager()
        instances.append(instance)

    # Create instances from different threads
    threads = []
    for _ in range(5):
        thread = threading.Thread(target=get_instance)
        threads.append(thread)
        thread.start()

    # Wait for all threads to complete
    for thread in threads:
        thread.join()

    # All instances should be the same
    assert len(instances) == 5
    for instance in instances:
        assert instance is instances[0]


def test_singleton_lock_behavior(reset_config_manager):
    """Test that the locking mechanism works correctly."""
    from cdse_download.config.manager import _config_manager_lock

    # Lock should be available initially
    assert _config_manager_lock.acquire(blocking=False)
    _config_manager_lock.release()

    # After getting the manager, lock should still be available
    manager = get_config_manager()
    assert _config_manager_lock.acquire(blocking=False)
    _config_manager_lock.release()

    # Should be able to get the manager again
    manager2 = get_config_manager()
    assert manager is manager2
