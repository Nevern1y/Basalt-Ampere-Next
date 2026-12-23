"""Local model discovery and supervised inference. Import no optional runtimes here."""


class Problem(ValueError):
    """A failed precondition, safe to handle before starting a stream."""

    def __init__(self, code: str, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details

    def payload(self) -> dict:
        error = {'type': 'invalid_request_error', 'code': self.code, 'message': self.message}
        return {'error': error, **({'details': self.details} if self.details else {})}
