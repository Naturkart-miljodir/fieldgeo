"""Tests for status CLI command."""

from unittest.mock import Mock, patch
from click.testing import CliRunner

from alphaearth.cli import cli, status


class TestStatusCommand:
    """Test status CLI command."""

    def setup_method(self):
        """Set up test fixtures."""
        self.runner = CliRunner()

    def test_status_help(self):
        """Test status command help."""
        result = self.runner.invoke(cli, ["status", "--help"])
        assert result.exit_code == 0
        assert "Check status of Google Earth Engine export tasks" in result.output

    @patch("alphaearth.cli.AlphaEarthClient")
    @patch("ee.batch.Task.list")
    def test_status_no_tasks(self, mock_task_list, mock_client_class):
        """Test status command when no tasks exist."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        mock_task_list.return_value = []

        result = self.runner.invoke(status)

        assert result.exit_code == 0
        assert "No export tasks found" in result.output
        mock_client.authenticate.assert_called_once()

    @patch("alphaearth.cli.AlphaEarthClient")
    @patch("ee.batch.Task.list")
    def test_status_with_alphaearth_tasks(self, mock_task_list, mock_client_class):
        """Test status command with AlphaEarth export tasks."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client

        # Mock tasks
        mock_task1 = Mock()
        mock_task1.status.return_value = {
            "state": "COMPLETED",
            "description": "alphaearth_export_20240101",
            "creation_timestamp_ms": 1704067200000,  # 2024-01-01 00:00:00
            "update_timestamp_ms": 1704067800000,  # 2024-01-01 00:10:00
        }

        mock_task2 = Mock()
        mock_task2.status.return_value = {
            "state": "RUNNING",
            "description": "alphaearth_export_20230101",
            "creation_timestamp_ms": 1672531200000,  # 2023-01-01 00:00:00
            "progress": 75.5,
        }

        mock_task_list.return_value = [mock_task1, mock_task2]

        result = self.runner.invoke(status)

        assert result.exit_code == 0
        assert "AlphaEarth Export Tasks (2 found)" in result.output
        assert "✅ COMPLETED" in result.output
        assert "🟡 RUNNING" in result.output
        assert "alphaearth_export_20240101" in result.output
        assert "alphaearth_export_20230101" in result.output
        assert "Progress: 75.5%" in result.output
        assert "Ready for download from Google Drive" in result.output

    @patch("alphaearth.cli.AlphaEarthClient")
    @patch("ee.batch.Task.list")
    def test_status_running_filter(self, mock_task_list, mock_client_class):
        """Test status command with --running filter."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client

        # Mock tasks - mix of states
        mock_completed = Mock()
        mock_completed.status.return_value = {
            "state": "COMPLETED",
            "description": "alphaearth_export_completed",
            "creation_timestamp_ms": 1704067200000,
        }

        mock_running = Mock()
        mock_running.status.return_value = {
            "state": "RUNNING",
            "description": "alphaearth_export_running",
            "creation_timestamp_ms": 1704067200000,
        }

        mock_task_list.return_value = [mock_completed, mock_running]

        result = self.runner.invoke(status, ["--running"])

        assert result.exit_code == 0
        assert "AlphaEarth Export Tasks (1 found)" in result.output
        assert "alphaearth_export_running" in result.output
        assert "alphaearth_export_completed" not in result.output
        assert "🟡 RUNNING" in result.output

    @patch("alphaearth.cli.AlphaEarthClient")
    @patch("ee.batch.Task.list")
    def test_status_completed_filter(self, mock_task_list, mock_client_class):
        """Test status command with --completed filter."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client

        # Mock tasks - mix of states
        mock_completed = Mock()
        mock_completed.status.return_value = {
            "state": "COMPLETED",
            "description": "alphaearth_export_completed",
            "creation_timestamp_ms": 1704067200000,
        }

        mock_running = Mock()
        mock_running.status.return_value = {
            "state": "RUNNING",
            "description": "alphaearth_export_running",
            "creation_timestamp_ms": 1704067200000,
        }

        mock_task_list.return_value = [mock_completed, mock_running]

        result = self.runner.invoke(status, ["--completed"])

        assert result.exit_code == 0
        assert "AlphaEarth Export Tasks (1 found)" in result.output
        assert "alphaearth_export_completed" in result.output
        assert "alphaearth_export_running" not in result.output
        assert "✅ COMPLETED" in result.output

    @patch("alphaearth.cli.AlphaEarthClient")
    @patch("ee.batch.Task.list")
    def test_status_failed_task(self, mock_task_list, mock_client_class):
        """Test status command with failed task."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client

        mock_failed = Mock()
        mock_failed.status.return_value = {
            "state": "FAILED",
            "description": "alphaearth_export_failed",
            "creation_timestamp_ms": 1704067200000,
            "error_message": "Export quota exceeded",
        }

        mock_task_list.return_value = [mock_failed]

        result = self.runner.invoke(status)

        assert result.exit_code == 0
        assert "❌ FAILED" in result.output
        assert "Error: Export quota exceeded" in result.output

    @patch("alphaearth.cli.AlphaEarthClient")
    @patch("ee.batch.Task.list")
    def test_status_non_alphaearth_tasks_filtered(
        self, mock_task_list, mock_client_class
    ):
        """Test that non-AlphaEarth tasks are filtered out."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client

        # Mock tasks - one AlphaEarth, one other
        mock_alphaearth = Mock()
        mock_alphaearth.status.return_value = {
            "state": "COMPLETED",
            "description": "alphaearth_export_test",
            "creation_timestamp_ms": 1704067200000,
        }

        mock_other = Mock()
        mock_other.status.return_value = {
            "state": "COMPLETED",
            "description": "some_other_export",
            "creation_timestamp_ms": 1704067200000,
        }

        mock_task_list.return_value = [mock_alphaearth, mock_other]

        result = self.runner.invoke(status)

        assert result.exit_code == 0
        assert "AlphaEarth Export Tasks (1 found)" in result.output
        assert "alphaearth_export_test" in result.output
        assert "some_other_export" not in result.output

    @patch("alphaearth.cli.AlphaEarthClient")
    @patch("ee.batch.Task.list")
    def test_status_limit_option(self, mock_task_list, mock_client_class):
        """Test status command with --limit option."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client

        # Create 5 mock tasks
        mock_tasks = []
        for i in range(5):
            mock_task = Mock()
            mock_task.status.return_value = {
                "state": "COMPLETED",
                "description": f"alphaearth_export_task_{i}",
                "creation_timestamp_ms": 1704067200000 + i * 1000,
            }
            mock_tasks.append(mock_task)

        mock_task_list.return_value = mock_tasks

        result = self.runner.invoke(status, ["--limit", "2"])

        assert result.exit_code == 0
        assert "AlphaEarth Export Tasks (2 found)" in result.output
        assert "alphaearth_export_task_0" in result.output
        assert "alphaearth_export_task_1" in result.output
        assert "alphaearth_export_task_2" not in result.output

    @patch("alphaearth.cli.AlphaEarthClient")
    def test_status_authentication_error(self, mock_client_class):
        """Test status command with authentication error."""
        mock_client = Mock()
        mock_client.authenticate.side_effect = Exception("Auth failed")
        mock_client_class.return_value = mock_client

        result = self.runner.invoke(status)

        assert result.exit_code == 1
        assert "Error: Auth failed" in result.output

    @patch("alphaearth.cli.AlphaEarthClient")
    @patch("ee.batch.Task.list")
    def test_status_no_alphaearth_tasks(self, mock_task_list, mock_client_class):
        """Test status when no AlphaEarth tasks are found."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client

        # Mock non-AlphaEarth task
        mock_other = Mock()
        mock_other.status.return_value = {
            "state": "COMPLETED",
            "description": "some_other_export",
            "creation_timestamp_ms": 1704067200000,
        }

        mock_task_list.return_value = [mock_other]

        result = self.runner.invoke(status, ["--running"])

        assert result.exit_code == 0
        assert "No running AlphaEarth export tasks found" in result.output

    @patch("alphaearth.cli.AlphaEarthClient")
    @patch("ee.batch.Task.list")
    def test_status_with_project_id(self, mock_task_list, mock_client_class):
        """Test status command with project ID."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        mock_task_list.return_value = []

        result = self.runner.invoke(status, ["--project-id", "test-project"])

        assert result.exit_code == 0
        mock_client_class.assert_called_once_with("test-project")
