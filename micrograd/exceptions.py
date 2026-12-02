class ShapeBroadcastError(ValueError):
    """Raised when tensor shapes cannot be broadcast during operations."""
    pass

class ShapeMismatchError(ValueError):
    """Raised when matrix multiplication dimensions are incompatible."""
    pass