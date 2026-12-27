import json
import os
import re
import tempfile
import uuid
from datetime import datetime
from typing import List, Dict, Optional, Any

_SAFE_CONV_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,127}$")


def _chmod_private(path: str, mode: int) -> None:
    """Best-effort private POSIX permissions for chat history files/dirs."""
    if os.name == "posix":
        try:
            os.chmod(path, mode)
        except OSError:
            pass

_BULKY_TOOL_FIELDS = frozenset({
    "rows", "rows_preview", "x", "y", "y_baseline", "y_bestfit",
    "residuals", "y_peaks", "grid_x", "grid_y", "grid_z",
    "values", "distance", "scores", "loadings",
    "spectrum_names", "selected_preview", "values_preview",
    "scores_preview", "weights_preview", "labels_preview",
    "spectra", "batch",
})

_BULKY_TOOL_DICTS = frozenset({
    "customization_properties", "style_presets", "matrix", "groups", "configuration",
})


def _strip_bulky_fields(obj: Any) -> Any:
    """Recursively replace large list/array and dict payloads with concise placeholders."""
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if k in _BULKY_TOOL_FIELDS and isinstance(v, list):
                out[k] = f"[omitted from older turn: {len(v)} items]"
            elif k in _BULKY_TOOL_DICTS and isinstance(v, dict) and len(v) > 6:
                out[k] = f"[omitted from older turn: {len(v)} keys]"
            else:
                out[k] = _strip_bulky_fields(v)
        return out
    if isinstance(obj, list):
        return [_strip_bulky_fields(item) for item in obj]
    return obj


def _compact_tool_content(content: str, max_chars: int = 1600) -> str:
    """Compact an older tool response for LLM context without touching disk logs."""
    if len(content) <= max_chars:
        return content

    marker = "\n\nDetails: "
    head = ""
    json_candidate = content
    if marker in content and not content.lstrip().startswith("{"):
        head, json_candidate = content.split(marker, 1)

    try:
        parsed = json.loads(json_candidate)
    except (TypeError, ValueError):
        parsed = None

    if isinstance(parsed, dict):
        compacted_json = json.dumps(
            _strip_bulky_fields(parsed),
            ensure_ascii=False,
            separators=(",", ": "),
        )
        compacted = (head + marker + compacted_json) if head else compacted_json
        if len(compacted) <= max_chars:
            return compacted
        return compacted[:max_chars] + "\n... [truncated older tool output; re-call tool if needed]"
    return content[:max_chars] + "\n... [truncated older tool output; re-call tool if needed]"


class MConversation:
    """Represents a single conversation stored as JSON."""

    def __init__(self, filepath: Optional[str] = None):
        self.id: str = str(uuid.uuid4())
        self.title: str = "New Conversation"
        self.pinned: bool = False
        self.created_at: str = datetime.now().isoformat()
        self.modified_at: str = self.created_at
        self.messages: List[Dict[str, Any]] = []
        self._filepath: Optional[str] = filepath
        
        if filepath and os.path.exists(filepath):
            self.load(filepath)

    @property
    def message_count(self) -> int:
        return len(self.messages)

    def add_message(
        self,
        role: str,
        content: str,
        reply_to_index: Optional[int] = None,
        is_hidden: bool = False,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        tool_call_id: Optional[str] = None,
        tool_name: Optional[str] = None,
        duration_ms: Optional[int] = None,
        is_error: Optional[bool] = None,
        usage: Optional[Dict[str, int]] = None,
    ) -> None:
        """Add a new message to the conversation."""
        if role == "error" and isinstance(content, str):
            from spectroview.settings.secrets import redact_sensitive_text

            content = redact_sensitive_text(content)
        msg = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "reply_to_index": reply_to_index,
            "is_hidden": is_hidden
        }
        if tool_calls is not None:
            msg["tool_calls"] = tool_calls
        if tool_call_id is not None:
            msg["tool_call_id"] = tool_call_id
        if tool_name is not None:
            msg["tool_name"] = tool_name
        if duration_ms is not None:
            msg["duration_ms"] = duration_ms
        if is_error is not None:
            msg["is_error"] = is_error
        if usage is not None:
            msg["usage"] = dict(usage)
            
        self.messages.append(msg)
        self.modified_at = datetime.now().isoformat()
        
        # Auto-title on first user message
        if role == "user" and self.title == "New Conversation":
            # Extract first line, up to 60 chars
            first_line = content.split('\n')[0].strip()
            if len(first_line) > 60:
                first_line = first_line[:57] + "..."
            if first_line:
                self.title = first_line

    def rename(self, new_title: str) -> None:
        self.title = new_title
        self.modified_at = datetime.now().isoformat()

    def set_pinned(self, pinned: bool) -> None:
        self.pinned = bool(pinned)
        self.modified_at = datetime.now().isoformat()

    def duplicate(self) -> 'MConversation':
        """Create a deep copy with a new ID and timestamps."""
        new_conv = MConversation()
        new_conv.title = f"{self.title} (Copy)"
        new_conv.pinned = False
        # Deep copy messages
        import copy
        new_conv.messages = copy.deepcopy(self.messages)
        # Update timestamps to now, but keep message timestamps as is
        new_conv.modified_at = datetime.now().isoformat()
        return new_conv

    def save(self, folder: Optional[str] = None, *, force: bool = False) -> bool:
        """Atomically write the conversation to a JSON file.

        Returns ``True`` when the file was written, ``False`` otherwise.
        """
        if not self.messages and not force:
            return False  # Don't save empty conversations unless explicitly requested

        if not _SAFE_CONV_ID_RE.match(str(self.id or "")):
            return False

        safe_title = re.sub(r'[^a-zA-Z0-9_\-]', '_', self.title)
        safe_title = safe_title[:40].strip('_')
        if not safe_title:
            safe_title = "Untitled"
        new_filename = f"{safe_title}_{self.id}.json"

        # If folder is provided, update filepath
        if folder:
            target_folder = os.path.realpath(folder)
            new_filepath = os.path.join(target_folder, new_filename)
        elif self._filepath:
            target_folder = os.path.realpath(os.path.dirname(self._filepath))
            new_filepath = os.path.join(target_folder, new_filename)
        else:
            return False  # Can't save without a path

        # Containment check: ensure resolved destination stays inside target_folder.
        resolved_new = os.path.realpath(new_filepath)
        if os.path.commonpath([target_folder, resolved_new]) != target_folder:
            return False

        old_filepath = self._filepath

        # Create dir if not exists
        folder_path = os.path.dirname(new_filepath)
        if folder_path and not os.path.exists(folder_path):
            try:
                os.makedirs(folder_path, mode=0o700, exist_ok=True)
                _chmod_private(folder_path, 0o700)
            except Exception as e:
                print(f"Error creating conversation folder: {e}")
                return False

        data = {
            "id": self.id,
            "title": self.title,
            "pinned": bool(self.pinned),
            "created_at": self.created_at,
            "modified_at": self.modified_at,
            "messages": self.messages
        }

        tmp_path: Optional[str] = None
        try:
            fd, tmp_path = tempfile.mkstemp(
                prefix=".conv_", suffix=".tmp", dir=folder_path or None
            )
            _chmod_private(tmp_path, 0o600)
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                f.flush()
            os.replace(tmp_path, new_filepath)
            _chmod_private(new_filepath, 0o600)
            tmp_path = None
        except Exception as e:
            print(f"Error saving conversation: {e}")
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            return False

        # Remove old file if filepath changed
        if (
            old_filepath
            and os.path.normcase(os.path.abspath(old_filepath))
            != os.path.normcase(os.path.abspath(new_filepath))
            and os.path.exists(old_filepath)
        ):
            try:
                os.remove(old_filepath)
            except Exception:
                pass

        self._filepath = new_filepath
        return True

    def load(self, filepath: str) -> None:
        """Deserialize from JSON."""
        self._filepath = filepath
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            self.id = data.get("id", self.id)
            self.title = data.get("title", self.title)
            self.pinned = bool(data.get("pinned", False))
            self.created_at = data.get("created_at", self.created_at)
            self.modified_at = data.get("modified_at", self.modified_at)
            self.messages = data.get("messages", [])
        except Exception as e:
            print(f"Error loading conversation {filepath}: {e}")

    def to_llm_messages(
        self,
        max_context_messages: Optional[int] = None,
        keep_recent_tool_turns: int = 1,
        max_context_chars: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """Convert to [{"role": ..., "content": ...}] format for the LLM API, including reply context.

        Tool results older than the most recent *keep_recent_tool_turns*
        assistant+tool exchanges are compacted via :func:`_compact_tool_content`
        to avoid context-window overflow during long multi-step workflows, while
        keeping ``self.messages`` (saved to disk) completely lossless. When
        *max_context_chars* is set, oldest complete message groups (never
        splitting an assistant ``tool_calls`` turn from its ``tool`` results)
        are dropped from the front until the total character budget is met.
        """
        llm_messages = []

        msgs_to_process = self.messages
        if max_context_messages is not None and max_context_messages > 0:
            # We want the last N messages
            start = max(0, len(self.messages) - max_context_messages)
            # ...but never starting on an orphan tool result. A "tool" message
            # is only valid immediately after the assistant message carrying
            # the matching tool_calls; slicing between them makes providers
            # reject the request. Widen the window backwards until the pair
            # is intact.
            while start > 0 and self.messages[start].get("role") == "tool":
                start -= 1
            msgs_to_process = self.messages[start:]

        tool_turn_starts = [
            i for i, m in enumerate(msgs_to_process)
            if m.get("role") == "assistant" and m.get("tool_calls")
        ]
        recent_cutoff = (
            tool_turn_starts[-keep_recent_tool_turns]
            if keep_recent_tool_turns > 0 and len(tool_turn_starts) >= keep_recent_tool_turns
            else 0
        )

        for idx, msg in enumerate(msgs_to_process):
            role = msg.get("role")
            content = msg.get("content", "")

            # Skip error messages from history context
            if role == "error":
                continue

            if role == "tool" and idx < recent_cutoff and isinstance(content, str):
                content = _compact_tool_content(content)

            reply_idx = msg.get("reply_to_index")
            if role == "user" and reply_idx is not None and 0 <= reply_idx < len(self.messages):
                # Prepend reply context
                replied_msg = self.messages[reply_idx]
                replied_content = replied_msg.get("content", "")

                # Truncate replied content if too long
                if len(replied_content) > 300:
                    replied_content = replied_content[:297] + "..."

                context_prefix = f"[Replying to AI message: \"{replied_content}\"]\n\n"
                content = context_prefix + content

            msg_dict = {"role": role, "content": content}
            if "tool_calls" in msg:
                msg_dict["tool_calls"] = msg["tool_calls"]
                if not content:
                    # Gemini's OpenAI-compatibility endpoint rejects an
                    # empty-string content on an assistant message that carries
                    # tool_calls (HTTP 400) — the field is optional there per
                    # the OpenAI schema. OpenAI/DeepSeek tolerate "", which is
                    # why only Gemini failed, and only from the second turn on.
                    msg_dict.pop("content")
            if "tool_call_id" in msg:
                msg_dict["tool_call_id"] = msg["tool_call_id"]

            llm_messages.append(msg_dict)

        if max_context_chars is not None and max_context_chars > 0:
            def _msg_size(m: Dict[str, Any]) -> int:
                size = len(str(m.get("content") or ""))
                if "tool_calls" in m:
                    try:
                        size += len(json.dumps(m["tool_calls"], ensure_ascii=False))
                    except (TypeError, ValueError):
                        size += len(str(m["tool_calls"]))
                return size

            total_chars = sum(_msg_size(m) for m in llm_messages)
            drop_idx = 0
            # Keep at least the newest message (or tool exchange) intact.
            last_tool_start = len(llm_messages) - 1
            while last_tool_start > 0 and llm_messages[last_tool_start].get("role") == "tool":
                last_tool_start -= 1

            while total_chars > max_context_chars and drop_idx < last_tool_start:
                end_drop = drop_idx + 1
                if llm_messages[drop_idx].get("tool_calls"):
                    while end_drop < len(llm_messages) and llm_messages[end_drop].get("role") == "tool":
                        end_drop += 1
                if end_drop > last_tool_start:
                    break
                for k in range(drop_idx, end_drop):
                    total_chars -= _msg_size(llm_messages[k])
                drop_idx = end_drop

            if drop_idx > 0:
                llm_messages = llm_messages[drop_idx:]

        return llm_messages
