// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

use crate::{
    nodes::leaf_node::OpType,
    value_log::{DurableValueRef, StoredValue, StoredValueRef},
};

use super::LogEntryImpl;

pub(crate) const BATCH_MARKER_OP_TYPE: u8 = 0xFE;
const BATCH_MARKER_MAGIC: &[u8; 8] = b"BFTBATCH";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BatchMarkerKind {
    Begin = 1,
    Commit = 2,
}

impl BatchMarkerKind {
    fn from_byte(value: u8) -> Option<Self> {
        match value {
            1 => Some(Self::Begin),
            2 => Some(Self::Commit),
            _ => None,
        }
    }
}

pub(crate) struct BatchMarker {
    kind: BatchMarkerKind,
}

impl BatchMarker {
    pub(crate) fn begin() -> Self {
        Self {
            kind: BatchMarkerKind::Begin,
        }
    }

    pub(crate) fn commit() -> Self {
        Self {
            kind: BatchMarkerKind::Commit,
        }
    }
}

pub(crate) fn parse_batch_marker(buffer: &[u8]) -> Option<BatchMarkerKind> {
    if buffer.len() != 5 + BATCH_MARKER_MAGIC.len() + 1 {
        return None;
    }

    let key_size = u16::from_le_bytes(buffer[0..2].try_into().ok()?) as usize;
    let value_size = u16::from_le_bytes(buffer[2..4].try_into().ok()?) as usize;
    if key_size != 0 || value_size != BATCH_MARKER_MAGIC.len() + 1 {
        return None;
    }
    if buffer[4] != BATCH_MARKER_OP_TYPE {
        return None;
    }
    if &buffer[5..5 + BATCH_MARKER_MAGIC.len()] != BATCH_MARKER_MAGIC {
        return None;
    }
    BatchMarkerKind::from_byte(buffer[5 + BATCH_MARKER_MAGIC.len()])
}

pub(crate) struct WriteOp<'a> {
    pub(crate) key: &'a [u8],
    pub(crate) value: StoredValueRef<'a>,
    pub(crate) op_type: OpType,
}

const WRITE_OP_EXTERNAL_VALUE_REF_FLAG: u8 = 0x01;

impl<'a> WriteOp<'a> {
    pub(crate) fn make_insert(key: &'a [u8], value: &'a [u8]) -> WriteOp<'a> {
        WriteOp {
            key,
            value: StoredValueRef::Inline(value),
            op_type: OpType::Insert,
        }
    }

    pub(crate) fn make_insert_value_ref(key: &'a [u8], value_ref: DurableValueRef) -> WriteOp<'a> {
        WriteOp {
            key,
            value: StoredValueRef::DurableRef(value_ref),
            op_type: OpType::Insert,
        }
    }

    pub(crate) fn make_delete(key: &'a [u8]) -> WriteOp<'a> {
        WriteOp {
            key,
            value: StoredValueRef::Inline(&[]),
            op_type: OpType::Delete,
        }
    }

    pub(crate) fn is_external_value_ref(&self) -> bool {
        matches!(self.value, StoredValueRef::DurableRef(_))
    }

    pub(crate) fn logical_value_len(&self) -> usize {
        self.value.logical_len()
    }

    pub(crate) fn to_owned_value(&self) -> StoredValue {
        self.value.to_owned()
    }
}

impl<'a> LogEntryImpl<'a> for WriteOp<'a> {
    fn log_size(&self) -> usize {
        // layout:
        // key_size | value_size | op_type | flags | key | value_or_ref
        let key_size = self.key.len();
        let value_size = self.value.physical_len();
        let op_type_size = std::mem::size_of::<OpType>() + std::mem::size_of::<u8>();

        std::mem::size_of::<u16>()
            + std::mem::size_of::<u16>()
            + op_type_size
            + key_size
            + value_size
    }

    fn write_to_buffer(&self, buffer: &mut [u8]) {
        debug_assert_eq!(buffer.len(), self.log_size());
        let key_len = self.key.len() as u16;
        let val_len = self.value.physical_len() as u16;
        let op_u8 = self.op_type as u8;
        buffer[0..2].copy_from_slice(key_len.to_le_bytes().as_ref());
        buffer[2..4].copy_from_slice(val_len.to_le_bytes().as_ref());
        buffer[4] = op_u8;
        buffer[5] = if self.is_external_value_ref() {
            WRITE_OP_EXTERNAL_VALUE_REF_FLAG
        } else {
            0
        };

        let key_offset = 6 + self.key.len();
        buffer[6..key_offset].copy_from_slice(self.key);
        match self.value {
            StoredValueRef::Inline(value) => {
                buffer[key_offset..].copy_from_slice(value);
            }
            StoredValueRef::DurableRef(value_ref) => {
                buffer[key_offset..].copy_from_slice(&value_ref.encode());
            }
        }
    }

    fn read_from_buffer(buffer: &'a [u8]) -> WriteOp<'a> {
        let key_size = u16::from_le_bytes(buffer[0..2].try_into().unwrap()) as usize;
        let value_size = u16::from_le_bytes(buffer[2..4].try_into().unwrap()) as usize;
        let op_type = unsafe { std::mem::transmute::<u8, OpType>(buffer[4]) };
        let flags = buffer[5];
        let key = &buffer[6..6 + key_size];
        let value = &buffer[6 + key_size..];
        assert_eq!(value.len(), value_size);
        let value = if (flags & WRITE_OP_EXTERNAL_VALUE_REF_FLAG) != 0 {
            let value_ref =
                DurableValueRef::decode(value).expect("invalid durable value ref in WAL entry");
            StoredValueRef::DurableRef(value_ref)
        } else {
            StoredValueRef::Inline(value)
        };
        WriteOp {
            key,
            value,
            op_type,
        }
    }
}

impl<'a> LogEntryImpl<'a> for BatchMarker {
    fn log_size(&self) -> usize {
        5 + BATCH_MARKER_MAGIC.len() + 1
    }

    fn write_to_buffer(&self, buffer: &mut [u8]) {
        debug_assert_eq!(buffer.len(), self.log_size());
        let value_len = (BATCH_MARKER_MAGIC.len() + 1) as u16;
        buffer[0..2].copy_from_slice(0u16.to_le_bytes().as_ref());
        buffer[2..4].copy_from_slice(value_len.to_le_bytes().as_ref());
        buffer[4] = BATCH_MARKER_OP_TYPE;
        buffer[5..5 + BATCH_MARKER_MAGIC.len()].copy_from_slice(BATCH_MARKER_MAGIC);
        buffer[5 + BATCH_MARKER_MAGIC.len()] = self.kind as u8;
    }

    fn read_from_buffer(buffer: &'a [u8]) -> Self {
        let kind = parse_batch_marker(buffer).expect("invalid batch marker encoding");
        Self { kind }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        parse_batch_marker, BatchMarker, BatchMarkerKind, WriteOp, WRITE_OP_EXTERNAL_VALUE_REF_FLAG,
    };
    use crate::{
        nodes::leaf_node::OpType,
        value_log::{DurableValueRef, StoredValueRef},
        wal::LogEntryImpl,
    };

    #[test]
    fn write_op_roundtrip_inline_value() {
        let op = WriteOp::make_insert(b"key", b"value");
        let mut buffer = vec![0u8; op.log_size()];
        op.write_to_buffer(&mut buffer);
        let restored = WriteOp::read_from_buffer(&buffer);

        assert_eq!(restored.key, b"key");
        assert_eq!(restored.value, StoredValueRef::Inline(b"value"));
        assert_eq!(restored.op_type, OpType::Insert);
        assert_eq!(buffer[5], 0);
    }

    #[test]
    fn write_op_roundtrip_external_value_ref() {
        let value_ref = DurableValueRef {
            blob_pos: 1234,
            value_len: 56,
        };
        let op = WriteOp::make_insert_value_ref(b"key", value_ref);
        let mut buffer = vec![0u8; op.log_size()];
        op.write_to_buffer(&mut buffer);
        let restored = WriteOp::read_from_buffer(&buffer);

        assert_eq!(restored.key, b"key");
        assert_eq!(restored.value, StoredValueRef::DurableRef(value_ref));
        assert_eq!(restored.op_type, OpType::Insert);
        assert_eq!(buffer[5], WRITE_OP_EXTERNAL_VALUE_REF_FLAG);
    }

    #[test]
    fn batch_marker_roundtrip_and_parse() {
        let marker = BatchMarker::commit();
        let mut buffer = vec![0u8; marker.log_size()];
        marker.write_to_buffer(&mut buffer);
        assert_eq!(parse_batch_marker(&buffer), Some(BatchMarkerKind::Commit));

        buffer[0] = 1;
        assert_eq!(parse_batch_marker(&buffer), None);
    }
}

pub(crate) enum LogEntry<'a> {
    Write(WriteOp<'a>),
    Split(SplitOp),
}

#[repr(u8)]
enum LogEntryTagVal {
    Write = 0,
    Split = 1,
}

impl LogEntryTagVal {
    fn size() -> usize {
        std::mem::size_of::<u8>()
    }
}

impl<'a> From<&LogEntry<'a>> for LogEntryTagVal {
    fn from(entry: &LogEntry<'a>) -> Self {
        match entry {
            LogEntry::Write(_) => LogEntryTagVal::Write,
            LogEntry::Split(_) => LogEntryTagVal::Split,
        }
    }
}

impl From<u8> for LogEntryTagVal {
    fn from(val: u8) -> Self {
        match val {
            0 => LogEntryTagVal::Write,
            1 => LogEntryTagVal::Split,
            _ => unreachable!(),
        }
    }
}

pub(crate) struct SplitOp {}

impl<'a> LogEntryImpl<'a> for LogEntry<'a> {
    fn log_size(&self) -> usize {
        let tag_size = LogEntryTagVal::size();
        let data_size = match self {
            LogEntry::Write(op) => op.log_size(),
            LogEntry::Split(_) => todo!(),
        };
        tag_size + data_size
    }

    fn write_to_buffer(&self, buffer: &mut [u8]) {
        buffer[0] = LogEntryTagVal::from(self) as u8;
        match self {
            LogEntry::Write(op) => op.write_to_buffer(&mut buffer[1..]),
            LogEntry::Split(_) => {
                todo!()
            }
        }
    }

    fn read_from_buffer(buffer: &'a [u8]) -> Self {
        let tag = LogEntryTagVal::from(buffer[0]);
        match tag {
            LogEntryTagVal::Write => LogEntry::Write(WriteOp::read_from_buffer(&buffer[1..])),
            LogEntryTagVal::Split => LogEntry::Split(SplitOp {}),
        }
    }
}
