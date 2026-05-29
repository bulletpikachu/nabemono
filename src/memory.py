from collections import deque

class StoredMessage:
    def __init__(self, message):
        self.id = message.id
        self.attachments = message.attachments
        self.author = message.author
        self.channel = message.channel
        self.content = message.content
        self.created_at = message.created_at
        self.mentions = message.mentions


class MemoryManager:
    def __init__(self, max_messages=10):
        self.max_messages = max_messages
        self._messages = {}

    def add_message(self, message):
        """Add a new message and drop the oldest message when at capacity."""
        if message.channel.id not in self._messages:
            self._messages[message.channel.id] = deque(maxlen=self.max_messages)
        message.content = message.content.replace("—", "") # NO EM DASHES!!!
        self._messages.get(message.channel.id).append(message)

    def get_messages(self, channel_id, limit=None, exclude_last=False):
        """Return stored messages in chronological order.

        If exclude_last is True, the newest message is excluded.
        """
        messages = list(self._messages.get(channel_id, deque(maxlen=self.max_messages)))
        if limit is not None:
            messages = messages[-limit:]

        if exclude_last and messages:
            return messages[:-1]
        return messages
    
    def edit_last_message_content(self, channel_id, new_content):
        """Edit the content of the most recent message."""
        if self._messages.get(channel_id):
            last_message = self._messages.get(channel_id, deque(maxlen=self.max_messages))[-1]
            last_message.content = new_content

    def pop(self, channel_id):
        """Remove and return the most recent message."""
        if self._messages.get(channel_id):
            return self._messages.get(channel_id, deque(maxlen=self.max_messages)).pop()
        return None

    def clear(self):
        """Remove all stored messages."""
        self._messages.clear()

    def __len__(self):
        return len(self._messages)
