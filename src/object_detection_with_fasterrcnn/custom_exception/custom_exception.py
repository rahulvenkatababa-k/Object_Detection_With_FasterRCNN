import sys


class CustomException(Exception):
    def __init__(self, message: str, error_detail: object = None):
        self.error_message = self.get_error_message(message, error_detail)
        super().__init__(self.error_message)

    @staticmethod
    def get_error_message(message: str, error_detail: object = None) -> str:
        tb = None
        error_msg = str(error_detail) if error_detail is not None else "No underlying exception"

        if isinstance(error_detail, BaseException):
            tb = error_detail.__traceback__
        elif error_detail is sys:
            _, _, tb = sys.exc_info()
            error_msg = "Raised directly"

        if tb is not None:
            while tb.tb_next:
                tb = tb.tb_next
            file_name = tb.tb_frame.f_code.co_filename
            line_number = tb.tb_lineno
        else:
            frame = sys._getframe(2)  
            file_name = frame.f_code.co_filename
            line_number = frame.f_lineno

        return (
            f"{message} | "
            f"Error : {error_msg} | "
            f"File Name : {file_name} | "
            f"Line Number : {line_number}"
        )

    def __str__(self) -> str:
        return self.error_message