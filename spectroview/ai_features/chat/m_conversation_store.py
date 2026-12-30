import os
import glob
import json
from typing import List, Dict, Optional

from spectroview.ai_features.chat.m_conversation import (
    MConversation,
    _SAFE_CONV_ID_RE,
    _chmod_private,
)

class ConversationSummary:
    """Lightweight representation of a conversation for lists."""
    def __init__(self, id: str, title: str, created_at: str, modified_at: str, message_count: int, filepath: str = "", pinned: bool = False):
        self.id = id
        self.title = title
        self.created_at = created_at
        self.modified_at = modified_at
        self.message_count = message_count
        self.filepath = filepath
        self.pinned = pinned

class MConversationStore:
    """Manages all conversations in the history folder."""

    def __init__(self, folder_path: str):
        self.folder_path = folder_path
        self._index: Dict[str, ConversationSummary] = {}
        self._file_cache: Dict[str, tuple[int, int, Optional[ConversationSummary]]] = {}
        
        if self.folder_path and not os.path.exists(self.folder_path):
            try:
                os.makedirs(self.folder_path, mode=0o700, exist_ok=True)
                _chmod_private(self.folder_path, 0o700)
            except Exception as e:
                print(f"Error creating history folder {self.folder_path}: {e}")
                
        self.scan_folder()

    def _is_valid_conv_id(self, conv_id: str) -> bool:
        return bool(isinstance(conv_id, str) and _SAFE_CONV_ID_RE.match(conv_id))

    def _is_contained_path(self, path: str) -> bool:
        if not self.folder_path or not path:
            return False
        try:
            root = os.path.realpath(self.folder_path)
            target = os.path.realpath(path)
            return os.path.commonpath([root, target]) == root
        except ValueError:
            return False

    def scan_folder(self) -> None:
        """Refresh index from disk, preferring the newest file per conversation ID."""
        self._index.clear()
        freshness: Dict[str, tuple[str, float]] = {}

        if not self.folder_path or not os.path.exists(self.folder_path):
            return

        json_files = glob.glob(os.path.join(self.folder_path, "*.json"))
        active_paths = set(json_files)
        for stale in list(self._file_cache):
            if stale not in active_paths:
                self._file_cache.pop(stale, None)

        for filepath in json_files:
            try:
                st = os.stat(filepath)
                stamp_sig = (st.st_mtime_ns, st.st_size)
                cached = self._file_cache.get(filepath)
                if cached is not None and cached[0] == stamp_sig[0] and cached[1] == stamp_sig[1]:
                    summary = cached[2]
                    if summary is None:
                        continue
                    conv_id = summary.id
                    created_at = summary.created_at
                    modified_at = summary.modified_at
                    mtime = st.st_mtime
                else:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = json.load(f)

                    conv_id = data.get("id")
                    if not conv_id:
                        self._file_cache[filepath] = (stamp_sig[0], stamp_sig[1], None)
                        continue

                    created_at = data.get("created_at", "")
                    modified_at = data.get("modified_at", "")
                    mtime = st.st_mtime
                    summary = ConversationSummary(
                        id=conv_id,
                        title=data.get("title", "Unknown Conversation"),
                        created_at=created_at,
                        modified_at=modified_at,
                        message_count=len(data.get("messages", [])),
                        filepath=filepath,
                        pinned=bool(data.get("pinned", False)),
                    )
                    self._file_cache[filepath] = (stamp_sig[0], stamp_sig[1], summary)

                stamp = (modified_at or created_at, mtime)
                if conv_id in freshness and stamp < freshness[conv_id]:
                    continue
                freshness[conv_id] = stamp
                self._index[conv_id] = summary
            except Exception as e:
                print(f"Error scanning {filepath}: {e}")

    def _cleanup_duplicate_files(self, conv_id: str, keep_filepath: str) -> None:
        """Remove any stale duplicate JSON files for *conv_id* besides *keep_filepath*."""
        if not self.folder_path or not keep_filepath or not self._is_valid_conv_id(conv_id):
            return
        keep_norm = os.path.normcase(os.path.abspath(keep_filepath))
        candidates = set(glob.glob(os.path.join(self.folder_path, f"*_{conv_id}.json")))
        exact = os.path.join(self.folder_path, f"{conv_id}.json")
        if os.path.exists(exact):
            candidates.add(exact)
        for path in candidates:
            if not self._is_contained_path(path):
                continue
            if os.path.normcase(os.path.abspath(path)) == keep_norm:
                continue
            try:
                os.remove(path)
            except OSError:
                pass

    def upsert_summary(self, conv: MConversation) -> None:
        """Insert or update the in-memory summary for *conv*."""
        existing = self._index.get(conv.id)
        if existing is not None:
            existing.title = conv.title
            existing.created_at = conv.created_at
            existing.modified_at = conv.modified_at
            existing.message_count = conv.message_count
            existing.filepath = conv._filepath or existing.filepath
            existing.pinned = bool(conv.pinned)
        else:
            self._index[conv.id] = ConversationSummary(
                id=conv.id,
                title=conv.title,
                created_at=conv.created_at,
                modified_at=conv.modified_at,
                message_count=conv.message_count,
                filepath=conv._filepath or "",
                pinned=bool(conv.pinned),
            )

    def list_conversations(self) -> List[ConversationSummary]:
        """Returns summaries sorted by pinned descending, then modified_at descending."""
        summaries = list(self._index.values())
        # Sort by pinned desc, then modified_at desc, then created_at desc
        summaries.sort(key=lambda s: (s.pinned, s.modified_at or s.created_at, s.created_at), reverse=True)
        return summaries

    def get_summary(self, conv_id: str) -> Optional[ConversationSummary]:
        """Return the cached summary for *conv_id*, or None if unknown."""
        return self._index.get(conv_id)

    def load_conversation(self, conv_id: str) -> Optional[MConversation]:
        """Load full conversation from disk."""
        if not self._is_valid_conv_id(conv_id):
            return None
        summary = self._index.get(conv_id)
        if summary and summary.filepath and self._is_contained_path(summary.filepath) and os.path.exists(summary.filepath):
            return MConversation(summary.filepath)
            
        filepath = os.path.join(self.folder_path, f"{conv_id}.json")
        if not os.path.exists(filepath):
            matches = glob.glob(os.path.join(self.folder_path, f"*_{conv_id}.json"))
            if matches:
                filepath = matches[0]
            else:
                return None
        if not self._is_contained_path(filepath):
            return None
            
        conv = MConversation(filepath)
        return conv

    def delete_conversation(self, conv_id: str) -> bool:
        """Delete conversation JSON file and remove from index."""
        if not self._is_valid_conv_id(conv_id):
            return False
        summary = self._index.get(conv_id)
        if summary and summary.filepath and self._is_contained_path(summary.filepath) and os.path.exists(summary.filepath):
            filepath = summary.filepath
        else:
            filepath = os.path.join(self.folder_path, f"{conv_id}.json")
            if not os.path.exists(filepath):
                matches = glob.glob(os.path.join(self.folder_path, f"*_{conv_id}.json"))
                if matches:
                    filepath = matches[0]
        if not self._is_contained_path(filepath):
            return False
                    
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
            if conv_id in self._index:
                del self._index[conv_id]
            return True
        except Exception as e:
            print(f"Error deleting conversation {conv_id}: {e}")
            return False

    def set_pinned(self, conv_id: str, pinned: bool) -> bool:
        """Toggle or update pinned state of a conversation on disk and in index."""
        conv = self.load_conversation(conv_id)
        if not conv:
            return False
        conv.set_pinned(pinned)
        if not conv.save(self.folder_path, force=True):
            return False
        if conv._filepath:
            self._cleanup_duplicate_files(conv_id, conv._filepath)
        self.upsert_summary(conv)
        return True

    def rename_conversation(self, conv_id: str, new_title: str) -> bool:
        """Rename a conversation on disk and update the in-memory index."""
        conv = self.load_conversation(conv_id)
        if not conv:
            return False
        conv.rename(new_title)
        if not conv.save(self.folder_path, force=True):
            return False
        if conv._filepath:
            self._cleanup_duplicate_files(conv_id, conv._filepath)
        self.upsert_summary(conv)
        return True

    def delete_all(self, keep_pinned: bool = True) -> int:
        """Delete all conversations, optionally preserving pinned ones. Returns count deleted."""
        deleted = 0
        for conv_id, summary in list(self._index.items()):
            if keep_pinned and summary.pinned:
                continue
            if self.delete_conversation(conv_id):
                deleted += 1
        return deleted

    def create_conversation(self) -> MConversation:
        """Create a new blank conversation."""
        conv = MConversation()
        # Save it immediately to generate the file
        conv.save(self.folder_path)
        
        # Add to index
        self._index[conv.id] = ConversationSummary(
            id=conv.id,
            title=conv.title,
            created_at=conv.created_at,
            modified_at=conv.modified_at,
            message_count=0,
            filepath=conv._filepath or "",
            pinned=False,
        )
        return conv

