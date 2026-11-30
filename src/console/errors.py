"""The one error a console change raises when it is not possible; its text is shown to the person."""


class ActionError(ValueError):
    """The change is not possible; the text is shown to the person."""
