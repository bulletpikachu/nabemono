from collections import deque
import os
from pathlib import Path


class StoredImage:
    def __init__(
        self,
        attachment_id,
        filename,
        content_type,
        size,
        cache_path,
    ):
        self.attachment_id = attachment_id
        self.filename = filename
        self.content_type = content_type
        self.size = size
        self.cache_path = str(cache_path)
        # Set by src.vision.register while in short-term memory.
        self.image_id = None
        self.channel_id = None
        # Set during watermark compaction so older surviving images become
        # text markers without mutating the prompt prefix mid-cycle.
        self.inline_detached = False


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
        images=None,
        files=None,
        steps_dump=None,
        reply_context=None,
    ):
        self.id = id
        self.attachments = attachments
        self.author = author
        self.channel = channel
        self.content = content
        self.created_at = created_at
        self.mentions = mentions
        self.images = images or []
        self.files = files or []
        # The line describing the message this one replies to, if any
        # (src.prompts.reply_context_text). Kept so later prompts still show it.
        self.reply_context = reply_context

        # nabemono internal state
        self.steps_dump = steps_dump or []

    @classmethod
    def from_discord(cls, message):
        from src.prompts import reply_context_text

        reference = getattr(message, "reference", None)
        return cls(
            id=message.id,
            attachments=list(message.attachments),
            author=message.author,
            channel=message.channel,
            content=message.content.replace("—", ""),
            created_at=message.created_at,
            mentions=list(message.mentions),
            reply_context=reply_context_text(getattr(reference, "resolved", None), message),
        )

class MemoryManager:
    def __init__(
        self,
        max_messages=10,
        low_watermark=None,
        image_cache_dir=None,
        old_tool_result_max_chars=None,
        native_image_limit=None,
        native_image_total_max_bytes=None,
        max_context_chars=None,
    ):
        self.max_messages = max(1, int(max_messages))
        if low_watermark is None:
            self.low_watermark = self.max_messages
        else:
            self.low_watermark = max(1, min(int(low_watermark), self.max_messages))
        self.old_tool_result_max_chars = old_tool_result_max_chars
        self.native_image_limit = native_image_limit
        self.native_image_total_max_bytes = native_image_total_max_bytes
        self.max_context_chars = max_context_chars
        self.image_cache_dir = Path(
            image_cache_dir or os.getenv("IMAGE_CACHE_DIR", ".cache/images")
        )
        self._messages = {}

    async def add_message(self, message):
        """Add a new message and evict down to low_watermark when exceeding max_messages."""
        channel_id = message.channel.id
        if channel_id not in self._messages:
            self._messages[channel_id] = deque()
        channel_messages = self._messages[channel_id]

        stored_message = await self._to_stored_message(message)
        channel_messages.append(stored_message)

        evicted = False
        if len(channel_messages) > self.max_messages:
            self._evict_to_low_watermark(channel_messages)
            evicted = True

        over_chars = self._exceeds_context_chars(channel_messages)
        if evicted or over_chars or self._exceeds_inline_image_bytes(channel_messages):
            self._compact_channel(channel_messages)
            if (
                not evicted
                and over_chars
                and len(channel_messages) > self.low_watermark
                and self._exceeds_context_chars(channel_messages)
            ):
                self._evict_to_low_watermark(channel_messages)
                self._compact_channel(channel_messages)

    def _evict_to_low_watermark(self, channel_messages):
        while len(channel_messages) > self.low_watermark:
            oldest = channel_messages.popleft()
            self._release_cached_attachments(oldest)

    @staticmethod
    def _message_chars(message):
        total = len(getattr(message, "content", None) or "")
        for step in getattr(message, "steps_dump", None) or []:
            step_type = step.get("type")
            if step_type == "function_result":
                result = step.get("result")
                if isinstance(result, list):
                    total += sum(
                        len(block.get("text", ""))
                        for block in result
                        if isinstance(block, dict) and block.get("type") == "text"
                    )
                elif result:
                    total += len(str(result))
            elif step_type == "assistant_message":
                content = step.get("content")
                if isinstance(content, list):
                    total += sum(
                        len(block.get("text", ""))
                        for block in content
                        if isinstance(block, dict) and block.get("type") == "text"
                    )
                elif content:
                    total += len(str(content))
            elif step_type == "thought":
                summary = step.get("summary")
                if isinstance(summary, list):
                    total += sum(
                        len(block.get("text", ""))
                        for block in summary
                        if isinstance(block, dict) and block.get("type") == "text"
                    )
                elif summary:
                    total += len(str(summary))
        return total

    def _exceeds_context_chars(self, channel_messages):
        if not self.max_context_chars or self.max_context_chars <= 0:
            return False
        return sum(self._message_chars(msg) for msg in channel_messages) > self.max_context_chars

    def _exceeds_inline_image_bytes(self, channel_messages):
        if not self.native_image_total_max_bytes or self.native_image_total_max_bytes <= 0:
            return False
        from src.config import NATIVE_IMAGE_MAX_BYTES

        total = 0
        for msg in channel_messages:
            for image in getattr(msg, "images", None) or []:
                if getattr(image, "inline_detached", False):
                    continue
                size = int(getattr(image, "size", 0) or 0)
                if size <= NATIVE_IMAGE_MAX_BYTES:
                    total += size
        return total > self.native_image_total_max_bytes

    def _compact_channel(self, channel_messages):
        """Trim old tool results and detach older inline images on watermark compaction."""
        if self.old_tool_result_max_chars is not None:
            from src.prompts import trim_tool_result

            answered = [
                index
                for index, msg in enumerate(channel_messages)
                if any(
                    step.get("type") != "user_input"
                    for step in getattr(msg, "steps_dump", None) or []
                )
            ]
            if len(answered) > 1:
                for index in answered[:-1]:
                    msg = channel_messages[index]
                    msg.steps_dump = [
                        trim_tool_result(step, max_chars=self.old_tool_result_max_chars)
                        for step in msg.steps_dump
                    ]

        if self.native_image_limit is not None or self.native_image_total_max_bytes is not None:
            from src.config import NATIVE_IMAGE_MAX_BYTES

            images = [
                image
                for msg in channel_messages
                for image in getattr(msg, "images", None) or []
            ]
            limit = self.native_image_limit
            byte_cap = self.native_image_total_max_bytes
            kept_count = 0
            kept_bytes = 0
            for image in reversed(images):
                if getattr(image, "inline_detached", False):
                    continue
                size = int(getattr(image, "size", 0) or 0)
                if size > NATIVE_IMAGE_MAX_BYTES:
                    continue
                if limit is not None and kept_count >= limit:
                    image.inline_detached = True
                    continue
                if byte_cap is not None and kept_bytes + size > byte_cap:
                    image.inline_detached = True
                    continue
                kept_count += 1
                kept_bytes += size

    async def _to_stored_message(self, message):
        if isinstance(message, StoredMessage):
            return message
        stored_message = StoredMessage.from_discord(message)
        stored_message.images = await self._cache_images(message)
        stored_message.files = self._register_files(message)
        return stored_message

    def _register_files(self, message):
        from src import attachments as attachment_registry

        files = []
        for attachment in getattr(message, "attachments", None) or []:
            content_type = getattr(attachment, "content_type", None) or ""
            if content_type.startswith("image/"):
                continue
            stored_file = attachment_registry.StoredFile(
                attachment_id=getattr(attachment, "id", None),
                filename=getattr(attachment, "filename", "") or "attachment",
                content_type=content_type,
                size=getattr(attachment, "size", 0) or 0,
                attachment=attachment,
            )
            attachment_registry.register(stored_file, message.channel.id)
            files.append(stored_file)
        return files

    async def _cache_images(self, message):
        images = []
        for attachment in message.attachments:
            content_type = getattr(attachment, "content_type", None)
            if not content_type or not content_type.startswith("image/"):
                continue

            try:
                image_bytes = await attachment.read()
                cache_path = self._cache_path_for(message, attachment)
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_bytes(image_bytes)
            except Exception as error:
                print(
                    f"[IMAGE CACHE ERROR]: skipped attachment "
                    f"{getattr(attachment, 'id', 'unknown')}: {error}"
                )
                continue

            image = StoredImage(
                attachment_id=getattr(attachment, "id", None),
                filename=getattr(attachment, "filename", ""),
                content_type=content_type,
                size=getattr(attachment, "size", len(image_bytes)),
                cache_path=cache_path,
            )
            from src import vision

            vision.register(image, message.channel.id)
            images.append(image)
        return images

    def _cache_path_for(self, message, attachment):
        suffix = Path(getattr(attachment, "filename", "")).suffix
        return self.image_cache_dir / (
            f"{message.channel.id}-{message.id}-"
            f"{getattr(attachment, 'id', 'unknown')}{suffix}"
        )

    def _release_cached_attachments(self, message):
        self._delete_cached_images(message)
        for stored_file in getattr(message, "files", None) or []:
            if getattr(stored_file, "file_id", None):
                from src import attachments as attachment_registry

                attachment_registry.unregister(stored_file)

    def _delete_cached_images(self, message):
        for image in getattr(message, "images", []):
            if getattr(image, "image_id", None):
                from src import vision

                vision.unregister(image)
            try:
                Path(image.cache_path).unlink(missing_ok=True)
            except Exception as error:
                print(
                    f"[IMAGE CACHE ERROR]: failed to delete "
                    f"{image.cache_path}: {error}"
                )

    def dump_steps(self, message, steps):
        if message.channel.id in self._messages:
            for stored_message in self._messages.get(message.channel.id):
                if stored_message.id == message.id:
                    stored_message.steps_dump.extend(steps)
                    break

    def get_messages(self, channel_id):
        """Return stored messages in chronological order."""
        return list(self._messages.get(channel_id, ()))

    def clear(self):
        """Remove all stored messages."""
        for messages in self._messages.values():
            for message in messages:
                self._release_cached_attachments(message)
        self._messages.clear()
