import sys
from pathlib import Path
from types import TracebackType

# .../src/object_detection_with_fasterrcnn
_PACKAGE_DIR = Path(__file__).resolve().parent.parent


def _in_package(filename: str) -> bool:
    try:
        return Path(filename).resolve().is_relative_to(_PACKAGE_DIR)
    except (OSError, ValueError):  # pseudo-files like "<frozen runpy>"
        return False


class CustomException(Exception):
    """Project exception that records where the problem happened.

    error_detail: the exception being wrapped, if any.
    stacklevel:   for direct raises, 1 = the line that raised; each helper
                  that raises on behalf of its caller adds 1 (like logging/warnings).
    """

    def __init__(self, message: str, error_detail: BaseException | None = None, stacklevel: int = 1) -> None:
        self.message = message
        self.error_detail = error_detail

        if error_detail is not None and error_detail.__traceback__ is not None:
            location = self._location_from_traceback(error_detail.__traceback__)
        else:
            location = self._location_from_caller(stacklevel)
        self.file_name, self.line_number, self.function_name = location

        super().__init__(self.__str__())

    @staticmethod
    def _location_from_caller(stacklevel: int) -> tuple[str, int | str, str]:
        # frame 0 = this method, 1 = __init__, 2 = the code that raised
        try:
            frame = sys._getframe(1 + stacklevel)
        except ValueError:  # stacklevel deeper than the stack
            return "Unknown", "Unknown", "Unknown"
        return frame.f_code.co_filename, frame.f_lineno, frame.f_code.co_name

    @staticmethod
    def _location_from_traceback(tb: TracebackType) -> tuple[str, int | str, str]:
        innermost = None
        last_in_package = None
        while tb is not None:
            innermost = tb
            if _in_package(tb.tb_frame.f_code.co_filename):
                last_in_package = tb
            tb = tb.tb_next
        chosen = last_in_package or innermost
        code = chosen.tb_frame.f_code
        return code.co_filename, chosen.tb_lineno, code.co_name

    def __str__(self) -> str:
        cause = (
            f"{type(self.error_detail).__name__}: {self.error_detail}"
            if self.error_detail is not None
            else "None"
        )
        return (
            f"{self.message} | Cause: {cause} | "
            f"Location: {self.file_name}:{self.line_number} in {self.function_name}()"
        )