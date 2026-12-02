from enum import Enum


class Tags(str, Enum):
    """Tags used by chat history templates."""

    CHATBOTS = "chatbots"
    CONTEXT = "context"
    CHAT_HISTORY = "chat_history"
