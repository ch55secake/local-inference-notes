"""Allow an explicit file refresh without starting another chat client."""

from dialog import Conversation


class FileSession(Conversation):
    def __init__(self, document=None, *, chat=False):
        super().__init__(document, chat=chat)
        self.path = document

    def introduction(self):
        message = super().introduction()
        if self.path is not None:
            message += (
                " Type :reload to reread the file. A change clears earlier turns."
            )
        return message

    def reload_file(self):
        if self.path is None:
            return "Start with --context FILE to reload a document."
        try:
            updated = Conversation(self.path, chat=self.chat)
        except (ValueError, OSError) as exc:
            return f"Could not reload the document ({exc}). Kept the previous file and turns."
        if self.prefix == updated.prefix:
            return "The document is unchanged. Kept the current turns."
        self.prefix = updated.prefix
        self.reset()
        return (
            "Document reloaded. Earlier turns cleared."
            if self.chat
            else "Document reloaded."
        )
