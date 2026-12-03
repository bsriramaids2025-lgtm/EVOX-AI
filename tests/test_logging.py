import logging
from pathlib import Path

from evox.utils.logging import get_logger


def test_logger_naming_and_no_duplicate_handlers() -> None:
    logger1 = get_logger("test_dup", level="DEBUG")
    handler_count_1 = len(logger1.handlers)

    logger2 = get_logger("evox.test_dup", level="INFO")
    handler_count_2 = len(logger2.handlers)

    assert logger1 is logger2
    assert logger1.name == "evox.test_dup"
    assert handler_count_1 == 1
    assert handler_count_2 == 1
    assert logger2.level == logging.INFO


def test_logger_file_output(tmp_path: Path) -> None:
    log_path = tmp_path / "evox_test.log"
    logger = get_logger("test_file", level="INFO", log_file=log_path)
    logger.info("Sprint 03 logging check")

    for handler in logger.handlers:
        handler.flush()

    assert log_path.is_file()
    content = log_path.read_text(encoding="utf-8")
    assert "Sprint 03 logging check" in content
    assert "evox.test_file" in content
