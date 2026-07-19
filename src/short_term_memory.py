from collections import deque

class StoredMessage:
    def __init__(
        self,
        id,
        attachments,
        author,
        channel,
        content,
        created_at,
        mentions,
        steps_dump=None,
    ):
        self.id = id
        self.attachments = attachments
        self.author = author
        self.channel = channel
        self.content = content
        self.created_at = created_at
        self.mentions = mentions

        # nabemono internal state
        self.steps_dump = steps_dump or []

    @classmethod
    def from_discord(cls, message):
        return cls(
            id=message.id,
            attachments=list(message.attachments),
            author=message.author,
            channel=message.channel,
            content=message.content.replace("—", ""),
            created_at=message.created_at,
            mentions=list(message.mentions),
        )

class MemoryManager:
    def __init__(self, max_messages=10):
        self.max_messages = max_messages
        self._messages = {}

    """Add a new message and drop the oldest message when at capacity."""
    def add_message(self, message):
        stored_message = self._to_stored_message(message)
        if stored_message.channel.id not in self._messages:
            self._messages[stored_message.channel.id] = deque(maxlen=self.max_messages)
        self._messages.get(stored_message.channel.id).append(stored_message)

    def _to_stored_message(self, message):
        if isinstance(message, StoredMessage):
            return message
        return StoredMessage.from_discord(message)

    
    def dump_steps(self, message, steps):
        if message.channel.id in self._messages:
            for stored_message in self._messages.get(message.channel.id):
                if stored_message.id == message.id:
                    for step in steps:
                        stored_message.steps_dump.append(step.model_dump())
                    break

    """Return stored messages in chronological order.

    If exclude_last is True, the newest message is excluded.
     """
    def get_messages(self, channel_id, limit=None, exclude_last=False):
        messages = list(self._messages.get(channel_id, deque(maxlen=self.max_messages)))
        if limit is not None:
            messages = messages[-limit:]

        if exclude_last and messages:
            return messages[:-1]
        return messages
    
    """Edit the content of the most recent message."""
    def edit_last_message_content(self, channel_id, new_content):
        if self._messages.get(channel_id):
            last_message = self._messages.get(channel_id, deque(maxlen=self.max_messages))[-1]
            last_message.content = new_content

    """Remove and return the most recent message."""
    def pop(self, channel_id):
        if self._messages.get(channel_id):
            return self._messages.get(channel_id, deque(maxlen=self.max_messages)).pop()
        return None

    """Remove all stored messages."""
    def clear(self):
        self._messages.clear()

    def __len__(self):
        return len(self._messages)
