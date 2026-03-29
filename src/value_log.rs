use std::fs::OpenOptions;
use std::io;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;
use std::path::Path;
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DurableValueRef {
    pub(crate) blob_pos: u64,
    pub(crate) value_len: u32,
}

impl DurableValueRef {
    pub(crate) const STORED_LEN: usize = std::mem::size_of::<u64>() + std::mem::size_of::<u32>();

    pub(crate) fn encode(self) -> [u8; Self::STORED_LEN] {
        let mut encoded = [0u8; Self::STORED_LEN];
        encoded[..8].copy_from_slice(&self.blob_pos.to_le_bytes());
        encoded[8..12].copy_from_slice(&self.value_len.to_le_bytes());
        encoded
    }

    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::STORED_LEN {
            return None;
        }
        let mut blob_pos = [0u8; 8];
        blob_pos.copy_from_slice(&bytes[..8]);
        let mut value_len = [0u8; 4];
        value_len.copy_from_slice(&bytes[8..12]);
        Some(Self {
            blob_pos: u64::from_le_bytes(blob_pos),
            value_len: u32::from_le_bytes(value_len),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum StoredValue {
    Inline(Vec<u8>),
    DurableRef(DurableValueRef),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StoredValueRef<'a> {
    Inline(&'a [u8]),
    DurableRef(DurableValueRef),
}

impl StoredValue {
    pub(crate) fn inline(value: impl Into<Vec<u8>>) -> Self {
        Self::Inline(value.into())
    }

    pub(crate) fn durable_ref(value_ref: DurableValueRef) -> Self {
        Self::DurableRef(value_ref)
    }

    pub(crate) fn as_ref(&self) -> StoredValueRef<'_> {
        match self {
            Self::Inline(value) => StoredValueRef::Inline(value),
            Self::DurableRef(value_ref) => StoredValueRef::DurableRef(*value_ref),
        }
    }

    pub(crate) fn logical_len(&self) -> usize {
        match self {
            Self::Inline(value) => value.len(),
            Self::DurableRef(value_ref) => value_ref.value_len as usize,
        }
    }

    pub(crate) fn physical_len(&self) -> usize {
        match self {
            Self::Inline(value) => value.len(),
            Self::DurableRef(_) => DurableValueRef::STORED_LEN,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.physical_len()
    }

    pub(crate) fn to_physical_bytes(&self) -> Vec<u8> {
        match self {
            Self::Inline(value) => value.clone(),
            Self::DurableRef(value_ref) => value_ref.encode().to_vec(),
        }
    }

    pub(crate) fn from_physical_bytes(bytes: &[u8], external_value_ref: bool) -> io::Result<Self> {
        if external_value_ref {
            let value_ref = DurableValueRef::decode(bytes).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid durable value ref encoding",
                )
            })?;
            Ok(Self::DurableRef(value_ref))
        } else {
            Ok(Self::Inline(bytes.to_vec()))
        }
    }

    pub(crate) fn materialize(
        &self,
        value_log: &ValueLog,
        out_buffer: &mut [u8],
    ) -> io::Result<usize> {
        match self {
            Self::Inline(value) => {
                if out_buffer.len() < value.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "output buffer too small for inline value",
                    ));
                }
                out_buffer[..value.len()].copy_from_slice(value);
                Ok(value.len())
            }
            Self::DurableRef(value_ref) => value_log.read_value_ref(*value_ref, out_buffer),
        }
    }
}

impl<'a> StoredValueRef<'a> {
    pub(crate) fn logical_len(self) -> usize {
        match self {
            Self::Inline(value) => value.len(),
            Self::DurableRef(value_ref) => value_ref.value_len as usize,
        }
    }

    pub(crate) fn physical_len(self) -> usize {
        match self {
            Self::Inline(value) => value.len(),
            Self::DurableRef(_) => DurableValueRef::STORED_LEN,
        }
    }

    pub(crate) fn durable_value_ref(self) -> Option<DurableValueRef> {
        match self {
            Self::Inline(_) => None,
            Self::DurableRef(value_ref) => Some(value_ref),
        }
    }

    pub(crate) fn as_inline(self) -> Option<&'a [u8]> {
        match self {
            Self::Inline(value) => Some(value),
            Self::DurableRef(_) => None,
        }
    }

    pub(crate) fn to_owned(self) -> StoredValue {
        match self {
            Self::Inline(value) => StoredValue::Inline(value.to_vec()),
            Self::DurableRef(value_ref) => StoredValue::DurableRef(value_ref),
        }
    }
}

fn write_all_at(file: &std::fs::File, mut buffer: &[u8], mut offset: u64) -> io::Result<()> {
    while !buffer.is_empty() {
        let written = file.write_at(buffer, offset)?;
        if written == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "failed to append to value log",
            ));
        }
        buffer = &buffer[written..];
        offset = offset.saturating_add(written as u64);
    }
    Ok(())
}

fn read_exact_at(file: &std::fs::File, mut buffer: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !buffer.is_empty() {
        let read = file.read_at(buffer, offset)?;
        if read == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short read from value log",
            ));
        }
        let (_, rest) = buffer.split_at_mut(read);
        buffer = rest;
        offset = offset.saturating_add(read as u64);
    }
    Ok(())
}

struct ValueLogState {
    file: std::fs::File,
    len: u64,
}

pub(crate) struct ValueLog {
    state: Mutex<ValueLogState>,
}

impl ValueLog {
    pub(crate) fn new(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&path)?;
        let len = file.metadata()?.len();
        Ok(Self {
            state: Mutex::new(ValueLogState { file, len }),
        })
    }

    pub(crate) fn append_blob(&self, values: &[u8]) -> io::Result<u64> {
        let mut state = self.state.lock().expect("value log poisoned");
        let pos = state.len;
        write_all_at(&state.file, values, pos)?;
        state.len = state.len.saturating_add(values.len() as u64);
        Ok(pos)
    }

    pub(crate) fn append_value(&self, value: &[u8]) -> io::Result<DurableValueRef> {
        let blob_pos = self.append_blob(value)?;
        Ok(DurableValueRef {
            blob_pos,
            value_len: value.len() as u32,
        })
    }

    pub(crate) fn read_blob_at(
        &self,
        blob_pos: u64,
        value_offset: usize,
        value_len: usize,
        out_buffer: &mut [u8],
    ) -> io::Result<usize> {
        let state = self.state.lock().expect("value log poisoned");
        let len = value_len.min(out_buffer.len());
        if len == 0 {
            return Ok(0);
        }
        let start = blob_pos.saturating_add(value_offset as u64);
        read_exact_at(&state.file, &mut out_buffer[..len], start)?;
        Ok(len)
    }

    pub(crate) fn read_value_ref(
        &self,
        value_ref: DurableValueRef,
        out_buffer: &mut [u8],
    ) -> io::Result<usize> {
        self.read_blob_at(
            value_ref.blob_pos,
            0,
            value_ref.value_len as usize,
            out_buffer,
        )
    }

    pub(crate) fn flush(&self) -> io::Result<()> {
        let state = self.state.lock().expect("value log poisoned");
        state.file.sync_data()
    }
}

#[cfg(test)]
mod tests {
    use super::{DurableValueRef, ValueLog};

    #[test]
    fn value_log_appends_and_reads_blobs() {
        let dir = tempfile::tempdir().unwrap();
        let log = ValueLog::new(dir.path().join("values.log")).unwrap();
        let pos1 = log.append_blob(b"abcdef").unwrap();
        let pos2 = log.append_blob(b"ghijkl").unwrap();
        assert_eq!(pos1, 0);
        assert_eq!(pos2, 6);

        let mut out = [0u8; 3];
        let len = log.read_blob_at(pos2, 1, 3, &mut out).unwrap();
        assert_eq!(len, 3);
        assert_eq!(&out, b"hij");
    }

    #[test]
    fn durable_value_ref_encodes_and_decodes() {
        let value_ref = DurableValueRef {
            blob_pos: 123,
            value_len: 456,
        };
        let encoded = value_ref.encode();
        assert_eq!(DurableValueRef::decode(&encoded), Some(value_ref));
    }
}
