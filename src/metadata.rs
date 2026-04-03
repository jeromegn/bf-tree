//! Persistent metadata for reopening a BfTree from an existing DB file.
//!
//! Written during `persist()`, read during `with_config()` startup.
//! Contains leaf page mappings and serialized inner nodes needed to
//! reconstruct the in-memory tree without full WAL replay.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::nodes::{InnerNode, InnerNodeBuilder, PageID, INNER_NODE_SIZE};
use crate::storage::PageLocation;
use crate::utils::{
    hash::{fx_hash_map, FxHashMap},
    inner_lock::ReadGuard,
    BfsVisitor, NodeInfo,
};
use crate::BfTree;

const META_MAGIC: &[u8; 8] = b"BFTMETA\0";
const META_VERSION: u32 = 1;

/// Metadata file path derived from DB file path.
pub(crate) fn meta_path(db_path: &Path) -> PathBuf {
    let mut p = db_path.to_path_buf();
    let name = p
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    p.set_file_name(format!("{}.meta", name));
    p
}

/// Persistent metadata written to disk.
pub(crate) struct TreeMetadata {
    /// Root page ID (raw u64, includes ROOT_IS_LEAF_MASK if applicable)
    pub root_page_id: u64,
    /// WAL cursor position at time of metadata write.
    /// WAL entries at positions >= this need to be replayed.
    pub wal_safe_cursor: u64,
    /// Leaf page mappings: (page_id_raw, disk_offset)
    pub leaf_mappings: Vec<(u64, usize)>,
    /// Serialized inner nodes: (old_pointer_value, 4KB data)
    /// old_pointer_value is used to remap child pointers during deserialization
    pub inner_nodes: Vec<(u64, Vec<u8>)>,
}

impl TreeMetadata {
    /// Write metadata to a file atomically (write tmp + rename).
    pub fn write_to_file(&self, path: &Path) -> std::io::Result<()> {
        let tmp_path = path.with_extension("meta.tmp");
        let mut f = std::fs::File::create(&tmp_path)?;

        // Header
        f.write_all(META_MAGIC)?;
        f.write_all(&META_VERSION.to_le_bytes())?;
        f.write_all(&self.root_page_id.to_le_bytes())?;
        f.write_all(&self.wal_safe_cursor.to_le_bytes())?;

        // Leaf mappings
        let leaf_count = self.leaf_mappings.len() as u64;
        f.write_all(&leaf_count.to_le_bytes())?;
        for &(pid_raw, offset) in &self.leaf_mappings {
            f.write_all(&pid_raw.to_le_bytes())?;
            f.write_all(&(offset as u64).to_le_bytes())?;
        }

        // Inner nodes
        let inner_count = self.inner_nodes.len() as u64;
        f.write_all(&inner_count.to_le_bytes())?;
        for (old_ptr, data) in &self.inner_nodes {
            f.write_all(&old_ptr.to_le_bytes())?;
            f.write_all(data)?;
        }

        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /// Read metadata from file. Returns None if file doesn't exist or is invalid.
    pub fn read_from_file(path: &Path) -> Option<Self> {
        let mut f = std::fs::File::open(path).ok()?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).ok()?;

        let mut pos = 0;

        // Magic
        if buf.len() < 8 || &buf[0..8] != META_MAGIC {
            return None;
        }
        pos += 8;

        // Version
        let version = u32::from_le_bytes(buf[pos..pos + 4].try_into().ok()?);
        if version != META_VERSION {
            return None;
        }
        pos += 4;

        // Root page ID
        let root_page_id = u64::from_le_bytes(buf[pos..pos + 8].try_into().ok()?);
        pos += 8;

        // WAL safe cursor
        let wal_safe_cursor = u64::from_le_bytes(buf[pos..pos + 8].try_into().ok()?);
        pos += 8;

        // Leaf mappings
        let leaf_count = u64::from_le_bytes(buf[pos..pos + 8].try_into().ok()?) as usize;
        pos += 8;
        let mut leaf_mappings = Vec::with_capacity(leaf_count);
        for _ in 0..leaf_count {
            if pos + 16 > buf.len() {
                return None;
            }
            let pid_raw = u64::from_le_bytes(buf[pos..pos + 8].try_into().ok()?);
            pos += 8;
            let offset = u64::from_le_bytes(buf[pos..pos + 8].try_into().ok()?) as usize;
            pos += 8;
            leaf_mappings.push((pid_raw, offset));
        }

        // Inner nodes
        let inner_count = u64::from_le_bytes(buf[pos..pos + 8].try_into().ok()?) as usize;
        pos += 8;
        let mut inner_nodes = Vec::with_capacity(inner_count);
        for _ in 0..inner_count {
            if pos + 8 + INNER_NODE_SIZE > buf.len() {
                return None;
            }
            let old_ptr = u64::from_le_bytes(buf[pos..pos + 8].try_into().ok()?);
            pos += 8;
            let data = buf[pos..pos + INNER_NODE_SIZE].to_vec();
            pos += INNER_NODE_SIZE;
            inner_nodes.push((old_ptr, data));
        }

        Some(Self {
            root_page_id,
            wal_safe_cursor,
            leaf_mappings,
            inner_nodes,
        })
    }
}

impl BfTree {
    /// Save tree metadata to a file for fast reopening.
    /// Called during persist() to enable restart without full WAL replay.
    pub(crate) fn save_metadata(&self, path: &Path) {
        let root_page_id = self.root_page_id.load(std::sync::atomic::Ordering::Acquire);

        let wal_safe_cursor = self
            .wal
            .as_ref()
            .map(|w| w.cursor_pos() as u64)
            .unwrap_or(0);

        // Collect leaf mappings — only Base pages (on disk).
        // Mini/Full pages are in CB and will be recovered from WAL.
        let mut leaf_mappings = Vec::new();
        let mut skipped_non_base = 0usize;
        let page_table_iter = self.storage.page_table.iter();
        for (entry, pid) in page_table_iter {
            if pid.is_id() {
                if let Ok(guard) = entry.page_location().try_read() {
                    match *guard {
                        PageLocation::Base(offset) => {
                            leaf_mappings.push((pid.raw(), offset));
                        }
                        _ => {
                            skipped_non_base += 1;
                        }
                    }
                }
            }
        }
        if skipped_non_base > 0 {
            eprintln!(
                "bf-tree: WARNING — {} pages still in CB during metadata save (data in WAL)",
                skipped_non_base
            );
        }

        // Collect inner nodes via BFS traversal.
        let mut inner_nodes = Vec::new();
        let visitor = BfsVisitor::new_inner_only(self);
        for node in visitor {
            match node {
                NodeInfo::Inner { ptr, .. } => {
                    if let Ok(inner) = ReadGuard::try_read(ptr) {
                        let old_ptr = ptr as u64;
                        let data = inner.as_ref().as_slice().to_vec();
                        inner_nodes.push((old_ptr, data));
                    }
                }
                _ => {}
            }
        }

        let metadata = TreeMetadata {
            root_page_id,
            wal_safe_cursor,
            leaf_mappings,
            inner_nodes,
        };

        eprintln!(
            "bf-tree: saving metadata — {} leaf pages, {} inner nodes, root=0x{:x}, wal_cursor={}",
            metadata.leaf_mappings.len(),
            metadata.inner_nodes.len(),
            metadata.root_page_id,
            metadata.wal_safe_cursor
        );
        if let Err(e) = metadata.write_to_file(path) {
            eprintln!("bf-tree: failed to write metadata: {}", e);
        }
    }

    /// Reconstruct the tree from a metadata file.
    /// Returns (root_page_id, reconstructed inner node pointers mapping)
    pub(crate) fn reconstruct_inner_nodes(
        meta: &TreeMetadata,
    ) -> (u64, FxHashMap<u64, *mut InnerNode>) {
        use std::collections::VecDeque;

        // Deserialize inner nodes and build old_ptr → new_ptr mapping.
        let mut ptr_map = fx_hash_map();
        for (old_ptr, data) in &meta.inner_nodes {
            let new_ptr = InnerNodeBuilder::new().build_from_slice(data);
            ptr_map.insert(*old_ptr, new_ptr);
        }

        // Remap child pointers: inner node children reference other inner nodes
        // by their old pointer values. Replace with new pointers.
        let mut root_page_id = meta.root_page_id;

        // Check if root is an inner node pointer (not a leaf page ID)
        let root_pid = unsafe { PageID::from_raw(root_page_id & !BfTree::ROOT_IS_LEAF_MASK) };
        eprintln!("bf-tree: reconstruct — root_page_id=0x{:x}, root_pid.raw()=0x{:x}, is_inner={}, is_id={}, ptr_map keys={:?}",
            root_page_id, root_pid.raw(), root_pid.is_inner_node_pointer(), root_pid.is_id(),
            ptr_map.keys().map(|k| format!("0x{:x}", k)).collect::<Vec<_>>());
        if root_pid.is_inner_node_pointer() && root_page_id & BfTree::ROOT_IS_LEAF_MASK == 0 {
            // Root is an inner node — remap it
            if let Some(&new_root) = ptr_map.get(&root_pid.raw()) {
                root_page_id = PageID::from_pointer(new_root).raw();
                eprintln!("bf-tree: remapped root to 0x{:x}", root_page_id);
            } else {
                eprintln!("bf-tree: WARNING — root pointer not found in inner node map!");
            }
        }

        // BFS to remap all child pointers
        let mut queue = VecDeque::new();
        for &new_ptr in ptr_map.values() {
            queue.push_back(new_ptr);
        }

        while let Some(node_ptr) = queue.pop_front() {
            let mut guard = match ReadGuard::try_read(node_ptr) {
                Ok(g) => match g.upgrade() {
                    Ok(w) => w,
                    Err(_) => continue,
                },
                Err(_) => continue,
            };

            if guard.as_ref().meta.children_is_leaf() {
                continue;
            }

            let child_count = guard.as_ref().get_child_iter().count();
            for idx in 0..child_count {
                let child_pid = guard.as_ref().get_child_iter().nth(idx).unwrap();
                if child_pid.is_inner_node_pointer() {
                    let old_ptr_val = child_pid.raw();
                    if let Some(&new_ptr) = ptr_map.get(&old_ptr_val) {
                        let new_pid = PageID::from_pointer(new_ptr);
                        guard.as_mut().update_at_pos(idx, new_pid);
                    }
                }
            }
        }

        (root_page_id, ptr_map)
    }
}

#[cfg(test)]
mod tests {
    use super::{meta_path, TreeMetadata, META_MAGIC};
    use crate::{BfTree, Config};

    #[test]
    fn tree_metadata_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tree.meta");
        let metadata = TreeMetadata {
            root_page_id: 42,
            wal_safe_cursor: 128,
            leaf_mappings: vec![(1, 4096), (2, 8192)],
            inner_nodes: vec![(99, vec![7u8; crate::nodes::INNER_NODE_SIZE])],
        };

        metadata.write_to_file(&path).unwrap();
        let restored = TreeMetadata::read_from_file(&path).expect("metadata should round-trip");

        assert_eq!(restored.root_page_id, metadata.root_page_id);
        assert_eq!(restored.wal_safe_cursor, metadata.wal_safe_cursor);
        assert_eq!(restored.leaf_mappings, metadata.leaf_mappings);
        assert_eq!(restored.inner_nodes, metadata.inner_nodes);
    }

    #[test]
    fn tree_metadata_rejects_invalid_magic() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tree.meta");
        std::fs::write(&path, b"not-a-valid-metadata-file").unwrap();

        assert!(TreeMetadata::read_from_file(&path).is_none());
        assert_ne!(
            &std::fs::read(&path).unwrap()[..META_MAGIC.len().min(8)],
            META_MAGIC
        );
    }

    #[test]
    fn save_metadata_writes_restart_file() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("tree.db");
        let metadata_path = meta_path(&db_path);
        let tree = BfTree::with_config(Config::new(&db_path, 64 * 1024), None).unwrap();

        for i in 0..64 {
            let key = format!("key-{i:04}");
            let value = format!("value-{i:04}");
            tree.insert(key.as_bytes(), value.as_bytes());
        }
        tree.persist();
        tree.save_metadata(&metadata_path);

        let restored = TreeMetadata::read_from_file(&metadata_path).expect("metadata should exist");
        assert!(
            !restored.leaf_mappings.is_empty(),
            "saved metadata should capture on-disk leaf mappings"
        );
    }
}
