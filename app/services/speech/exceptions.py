"""Custom exception hierarchy for the Seamless speech and translation pipeline."""


class SpeechPipelineError(Exception):
    """Base exception for all speech pipeline errors."""
    pass


class ConfigurationError(SpeechPipelineError):
    """Raised when required credentials, endpoints, or language settings are missing."""
    pass


class TranslationError(SpeechPipelineError):
    """Raised when the translation request fails, times out, or returns an error."""
    pass


class RecognitionError(SpeechPipelineError):
    """Raised when Azure Speech recognition encounters a fatal cancellation or error."""
    pass


class SynthesisError(SpeechPipelineError):
    """Raised when Azure Speech synthesis fails or is canceled."""
    pass


class QueueCapacityError(SpeechPipelineError):
    """Raised when the internal audio queue exceeds capacity and drops items."""
    pass