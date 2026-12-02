"""Test module for logging utilities."""

# pylint: disable=redefined-outer-name,unused-argument

import json
import logging
from io import StringIO
from unittest.mock import MagicMock, patch

import pytest

from survey_assist_utils import get_logger
from survey_assist_utils.logging.logging_utils import GKEJSONFormatter


@pytest.fixture
def mock_gcp_logging():
    """Mock GCP logging module."""
    with patch("google.cloud.logging.Client") as mock_client:
        mock_logger = MagicMock()
        mock_client.return_value.logger.return_value = mock_logger
        yield mock_logger


@pytest.fixture
def mock_google_auth():
    """Mock Google auth."""
    with patch("google.auth.default") as mock_auth:
        mock_credentials = MagicMock()
        mock_auth.return_value = (mock_credentials, "test-project")
        yield mock_auth


@pytest.fixture
def local_logger():
    """Create a local logger instance."""
    return get_logger("test_module")


@pytest.fixture
def gcp_logger(mock_gcp_logging):
    """Create a GCP logger instance."""
    with patch("os.environ.get", return_value="test-service"):
        return get_logger("test_module")


def test_logger_initialisation():
    """Test logger initialization."""
    logger = get_logger("test_module")
    assert logger.name == "test_module"
    assert logger.level == "INFO"


def test_module_name_formatting():
    """Test module name formatting and truncation."""
    # Test short name
    logger = get_logger("short_name")
    assert logger.name == "short_name"

    # Test long name
    long_name = "very_long_module_name_that_should_be_truncated"
    logger = get_logger(long_name)
    assert logger.name == "very_long_modul..."


def test_local_logging(local_logger):
    """Test local logging functionality."""
    with patch("logging.Logger.info") as mock_info:
        local_logger.info("Test message")
        mock_info.assert_called_once()

    with patch("logging.Logger.error") as mock_error:
        local_logger.error("Test error", extra={"context": "test"})
        mock_error.assert_called_once()


def test_gcp_logging(mock_gcp_logging, mock_google_auth):
    """Test GCP logging functionality."""
    with patch("os.environ.get", return_value="test-service"):
        logger = get_logger("test_module")
        logger.info("Test GCP message")
        assert mock_gcp_logging.log_text.called


def test_log_levels():
    """Test different log levels."""
    logger = get_logger("test_module", level="DEBUG")
    assert logger.level == "DEBUG"


def test_message_formatting():
    """Test message formatting with context."""
    logger = get_logger("test_module")
    logger.info("Test message", user_id="123", action="test")


def test_environment_detection():
    """Test environment detection logic."""
    # Test local environment
    with patch("os.environ.get", return_value=None):
        logger = get_logger("test_module")
        assert not hasattr(logger.logger, "log_text")  # Should be a local logger

    # Test GCP environment
    with patch("os.environ.get", return_value="test-service"), patch(
        "google.auth.default"
    ) as mock_auth, patch("google.cloud.logging.Client") as mock_client:
        mock_credentials = MagicMock()
        mock_auth.return_value = (mock_credentials, "test-project")
        mock_logger = MagicMock()
        mock_client.return_value.logger.return_value = mock_logger

        logger = get_logger("test_module")
        assert hasattr(logger.logger, "log_text")  # Should be a GCP logger


def test_log_format_no_duplicate_severity():
    """Test that log messages don't contain duplicate severity levels."""
    # Set up a string buffer to capture logs
    log_buffer = StringIO()
    handler = logging.StreamHandler(log_buffer)
    handler.setFormatter(logging.Formatter("%(message)s"))

    # Get the root logger and add our handler
    root_logger = logging.getLogger()
    root_logger.addHandler(handler)

    # Create a logger and log messages at different levels
    logger = get_logger("test_module")
    logger.info("Test info message")
    logger.warning("Test warning message")
    logger.error("Test error message")

    # Get the output
    output = log_buffer.getvalue()

    # Verify that the severity level only appears once in each log line
    for line in output.strip().split("\n"):
        if not line.strip():
            continue
        # Extract the JSON part (after the last ' - ')
        json_part = line.split(" - ", 3)[-1] if " - " in line else line
        log_data = json.loads(json_part)
        # Verify that severity is not in log_data
        assert "severity" not in log_data
        # Verify that the message doesn't contain the severity level
        assert not any(
            level in log_data["message"].lower()
            for level in ["info", "warning", "error", "critical", "debug"]
        )

    # Clean up
    root_logger.removeHandler(handler)


@pytest.fixture
def gke_env(monkeypatch):
    """Simulate a GKE pod: Kubernetes is set, Cloud Run is not."""
    monkeypatch.delenv("K_SERVICE", raising=False)
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")


def test_gke_logs_json_with_severity_to_stdout(gke_env, capsys):
    """On GKE, logs go to stdout as JSON with the right severity."""
    logger = get_logger("test_module")
    logger.info("Request completed", elapsed_time_ms=115.71)

    captured = capsys.readouterr()
    assert captured.err == ""

    log_data = json.loads(captured.out.strip())
    assert log_data["severity"] == "INFO"
    assert log_data["message"] == "Request completed"
    assert log_data["elapsed_time_ms"] == 115.71  # noqa: PLR2004
    assert log_data["logger"] == "test_module"


@pytest.mark.parametrize("level", ["debug", "info", "warning", "error", "critical"])
def test_gke_severity_matches_level(gke_env, capsys, level):
    """Each log level is written with the matching severity."""
    logger = get_logger("test_module", level="DEBUG")
    getattr(logger, level)("Test message")

    log_data = json.loads(capsys.readouterr().out.strip())
    assert log_data["severity"] == level.upper()


def test_cloud_run_takes_priority_over_gke(monkeypatch, mock_gcp_logging):
    """If both are set, the Cloud Run logger is still used."""
    monkeypatch.setenv("K_SERVICE", "test-service")
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")

    logger = get_logger("test_module")
    assert hasattr(logger.logger, "log_text")


def test_local_logging_unchanged(monkeypatch, capsys):
    """Outside GKE and Cloud Run, logs stay as plain text."""
    monkeypatch.delenv("K_SERVICE", raising=False)
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)

    logger = get_logger("test_module")
    logger.info("Local message")

    captured = capsys.readouterr()
    assert captured.out == ""
    assert " - INFO - test_module - " in captured.err


def test_gke_formatter_handles_plain_text():
    """A message that isn't JSON is still written as valid JSON."""
    record = logging.LogRecord(
        "test_module", logging.WARNING, __file__, 1, "plain text", None, None
    )
    log_data = json.loads(GKEJSONFormatter().format(record))
    assert log_data == {
        "message": "plain text",
        "severity": "WARNING",
        "logger": "test_module",
    }
