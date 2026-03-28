class VerificationError(Exception):
    """Raised when a generated plan fails verification checks."""
    def __init__(self, message: str, spec: str = "Progress", fix: str | None = None):
        super().__init__(message)
        self.message = message
        self.spec = spec
        self.fix = fix


class ParserError(Exception):
    def __init__(self, msg: str):
        super().__init__(msg)
        self.msg = msg


class TokenizationError(SyntaxError):
    def __init__(self, msg: str):
        Exception.__init__(self, msg)
        self.msg = msg


class IncompleteContextError(Exception):
    def __init__(self, msg: str, missing_var: str):
        super().__init__(msg)
        self.msg = msg
        self.missing_vars = missing_var

class UnrecoverableError(Exception):
    """Raised when an error occurs that cannot be recovered from, such as a critical failure in the underlying system."""
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message