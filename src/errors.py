"""Custom exception hierarchy for the Dungeon Master AI system."""


class DMAIError(Exception):
    """Base exception for all DM AI errors."""

    pass


class AudioInputError(DMAIError):
    """Microphone or audio capture failure."""

    pass


class VectorStoreError(DMAIError):
    """ChromaDB connection or query failure."""

    pass


class LLMConnectionError(DMAIError):
    """Ollama instance unreachable."""

    def __init__(self, url: str):
        super().__init__(f"Cannot reach Ollama at {url}")
        self.url = url


class CampaignNotFoundError(DMAIError):
    """No campaign found for the given identifier."""

    pass


class SpotifyAuthError(DMAIError):
    """Spotify OAuth flow failure."""

    pass


class CombatError(DMAIError):
    """Combat state error (invalid target, action outside combat, etc.)."""

    pass


class DiceNotationError(DMAIError):
    """Invalid dice notation string."""

    def __init__(self, notation: str):
        super().__init__(f"Invalid dice notation: {notation}")
        self.notation = notation


class AnnotationParseError(DMAIError):
    """Malformed campaign annotation."""

    def __init__(self, annotation: str, section_index: int):
        super().__init__(f"Malformed annotation in section {section_index}: {annotation}")
        self.annotation = annotation
        self.section_index = section_index


class PartyConfigError(DMAIError):
    """Invalid party configuration."""

    pass
