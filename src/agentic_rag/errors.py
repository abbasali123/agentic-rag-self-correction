class RagError(Exception):
    """Base class for domain errors (mapped to HTTP codes by the API)."""


class ValidationError(RagError):
    pass


class NotFoundError(RagError):
    pass
