from cortex.errors import CortexError, ValidationError, NotFoundError, BackendUnavailableError


def test_domain_exception_codes():
    assert issubclass(ValidationError, CortexError)
    assert ValidationError.code == "VALIDATION_ERROR"
    assert NotFoundError.code == "NOT_FOUND"
    assert BackendUnavailableError.code == "BACKEND_UNAVAILABLE"
