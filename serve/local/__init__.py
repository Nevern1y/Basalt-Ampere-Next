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


SCENARIOS = ('agent', 'interactive', 'benchmark', 'low-ram')
KV_FORMATS = ('f32', 'fp16', 'int8', 'fp8', 'nvfp4', 'k8v4', 'k8v5', 'zha', 'compressed',
              'hybrid-kvarn7v6', 'hybrid-kvarn4', 'hybrid-kvarn4-lsa')

def resident(value):
    if value in ('host', 'auto'):
        return value
    if isinstance(value, str) and value.isascii() and value.isdigit():
        value = int(value)
    if type(value) is not int or not 0 <= value < 2**31:
        raise Problem('invalid_request', '--kv-resident takes a nonnegative cell count, host or auto')
    return value
