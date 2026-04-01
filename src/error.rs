// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TreeError {
    Locked,
    CircularBufferFull,
    NeedRestart, // need to restart the operation, potentially will do SMO operations
    NeedRestartSplit,
}

impl TreeError {
    pub(crate) const fn is_need_restart(self) -> bool {
        matches!(self, Self::NeedRestart | Self::NeedRestartSplit)
    }

    pub(crate) const fn is_split_restart(self) -> bool {
        matches!(self, Self::NeedRestartSplit)
    }
}

#[derive(Debug, PartialEq, Eq, Clone)]
pub enum ConfigError {
    MinimumRecordSize(String),
    MaximumRecordSize(String),
    LeafPageSize(String),
    MaxKeyLen(String),
    CircularBufferSize(String),
    General(String),
}
