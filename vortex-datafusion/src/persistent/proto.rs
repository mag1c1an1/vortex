// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Wire serialization for distributed scans over [`VortexSource`].
//!
//! DataFusion's `PhysicalPlanType` protobuf oneof has no Vortex scan node, and
//! the decode arms for the built-in scan nodes are hardcoded in
//! `datafusion-proto`. A `DataSourceExec` wrapping a [`VortexSource`] is
//! therefore serialized through the extension-codec path: when a plan is
//! serialized, the default `FileSource::try_to_proto` hook returns `Ok(None)`
//! and DataFusion falls back to [`PhysicalExtensionCodec::try_encode`], wrapping
//! the plan in an opaque `PhysicalExtensionNode`.
//!
//! [`VortexScanCodec`] owns that extension payload. It contains:
//!
//! - the format-agnostic `FileScanExecConf` spine produced by
//!   `serialize_file_scan_config` (file groups, statistics, limit, projection,
//!   output ordering, output partitioning),
//! - a small Vortex-specific message with the pushed-down predicates and
//!   [`VortexTableOptions`], and
//! - the per-file [`VortexAccessPlan`]s. The shared spine serializes
//!   `PartitionedFile`s without their (type-erased) `extensions`, which is
//!   where access plans live, so they are carried alongside and re-attached on
//!   the decoding side. Files carrying any other extension are rejected:
//!   round-tripping them would silently change scan semantics.
//!
//! The receiver decodes the extension node through
//! [`PhysicalExtensionCodec::try_decode`], rebuilds a fresh [`VortexSource`]
//! from the serialized table schema, and re-attaches the spine.
//!
//! Register the codec on **both** the coordinator and every worker (with
//! `datafusion-proto` directly, or `datafusion-distributed` via
//! `SessionConfig::with_distributed_user_codec`). When multiple codecs are
//! composed, they are selected by position on the wire, so every process must
//! register them in the same order.
//!
//! Runtime state never crosses the wire and is rebuilt on the worker:
//!
//! - the [`VortexSession`] comes from the codec itself, so workers should
//!   construct the codec with the same session (codecs, expressions, ...) they
//!   would use for local scans;
//! - a custom [`ExpressionConvertor`] on the scanned source and a custom
//!   [`PhysicalExprAdapterFactory`] on the scan config come from the codec
//!   ([`VortexScanCodec::with_expression_convertor`] /
//!   [`VortexScanCodec::with_expr_adapter_factory`]); the payload records
//!   whether the scan requires each hook. Encoding fails when the coordinator
//!   side does not share the same hook instance, decoding fails when a
//!   required hook is missing, and hooks are installed only on scans that
//!   actually used them;
//! - the object store is resolved per file from the `TaskContext`'s runtime
//!   environment, which must have the store registered under the scan's
//!   `ObjectStoreUrl`;
//! - the [`VortexReaderFactory`], layout-reader caches, metrics registry, and
//!   file-metadata cache all fall back to their defaults.
//!
//! [`VortexReaderFactory`]: super::reader::VortexReaderFactory

use std::sync::Arc;

use datafusion_common::Result as DFResult;
use datafusion_common::internal_datafusion_err;
use datafusion_common::internal_err;
use datafusion_common::not_impl_err;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::source::DataSourceExec;
use datafusion_execution::TaskContext;
use datafusion_physical_expr::PhysicalExprRef;
use datafusion_physical_expr_adapter::PhysicalExprAdapterFactory;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_proto::physical_plan::PhysicalExtensionCodec;
use datafusion_proto::physical_plan::PhysicalPlanDecodeContext;
use datafusion_proto::physical_plan::PhysicalProtoConverterExtension;
use datafusion_proto::physical_plan::from_proto::parse_protobuf_file_scan_config;
use datafusion_proto::physical_plan::to_proto::serialize_file_scan_config;
use datafusion_proto::protobuf;
use prost::Message as _;
use roaring::RoaringTreemap;
use vortex::buffer::Buffer;
use vortex::scan::selection::Selection;
use vortex::scan::strict_sorted_buffer::StrictSortedBuffer;
use vortex::session::VortexSession;

use super::access_plan::VortexAccessPlan;
use super::format::VortexTableOptions;
use super::source::VortexSource;
use crate::convert::exprs::ExpressionConvertor;

/// Vortex-specific state serialized alongside the shared `FileScanExecConf`
/// spine.
///
/// This is the extension-node payload produced by [`VortexScanCodec`]; it is
/// never exchanged outside of a `PhysicalExtensionNode`.
#[allow(clippy::derive_partial_eq_without_eq)]
#[derive(Clone, PartialEq, prost::Message)]
pub(crate) struct VortexScanExecProto {
    /// Format-agnostic part of the scan: file groups, statistics, limit,
    /// projection, output ordering, and output partitioning.
    #[prost(message, optional, tag = "1")]
    pub(crate) base_conf: Option<protobuf::FileScanExecConf>,
    /// Predicate evaluated by the Vortex scan itself.
    #[prost(message, optional, tag = "2")]
    pub(crate) vortex_predicate: Option<protobuf::PhysicalExprNode>,
    /// Full predicate retained for file pruning.
    #[prost(message, optional, tag = "3")]
    pub(crate) full_predicate: Option<protobuf::PhysicalExprNode>,
    /// Whether the source committed to emitting rows in `output_ordering`.
    #[prost(bool, tag = "4")]
    pub(crate) ordered: bool,
    /// The number of bytes to read when parsing a file footer.
    #[prost(uint64, tag = "5")]
    pub(crate) footer_initial_read_size_bytes: u64,
    /// Whether projection pushdown into the Vortex scan is enabled.
    #[prost(bool, tag = "6")]
    pub(crate) projection_pushdown: bool,
    /// Whether predicate pushdown into the Vortex scan is enabled.
    #[prost(bool, tag = "7")]
    pub(crate) predicate_pushdown: bool,
    /// Intra-partition scan concurrency; `0` means the Vortex default.
    #[prost(uint64, tag = "8")]
    pub(crate) scan_concurrency: u64,
    /// Whether files must be read in the order the file groups list them.
    ///
    /// Not carried by the shared spine (`FileScanExecConf` has no such field
    /// and `FileScanConfig::try_from_proto` only re-derives it from
    /// `output_ordering`), so an explicitly order-sensitive scan with no
    /// output ordering would otherwise lose the flag and become eligible for
    /// file work stealing on the decoding side.
    #[prost(bool, tag = "10")]
    pub(crate) preserve_order: bool,
    /// Vortex access plans attached to individual files, keyed by
    /// `(group_index, file_index)` into the spine's file groups.
    #[prost(message, repeated, tag = "9")]
    pub(crate) access_plans: Vec<VortexFileAccessPlanProto>,
    /// Whether the scanned source used the coordinator's custom
    /// [`ExpressionConvertor`]. Without this flag a codec configured with a
    /// custom convertor would also install it on scans that ran with the
    /// default convertor on the coordinator.
    #[prost(bool, tag = "11")]
    pub(crate) requires_expression_convertor: bool,
    /// Whether the scan config carried the coordinator's custom
    /// [`PhysicalExprAdapterFactory`].
    #[prost(bool, tag = "12")]
    pub(crate) requires_expr_adapter: bool,
}

/// A [`VortexAccessPlan`] to re-attach to one file on the decoding side.
#[allow(clippy::derive_partial_eq_without_eq)]
#[derive(Clone, PartialEq, prost::Message)]
pub(crate) struct VortexFileAccessPlanProto {
    /// Index into the spine's `file_groups`.
    #[prost(uint64, tag = "1")]
    pub(crate) group_index: u64,
    /// Index of the file within its group.
    #[prost(uint64, tag = "2")]
    pub(crate) file_index: u64,
    /// Row selection carried by the access plan.
    #[prost(message, optional, tag = "3")]
    pub(crate) selection: Option<VortexSelectionProto>,
}

/// Wire representation of a [`Selection`].
#[allow(clippy::derive_partial_eq_without_eq)]
#[derive(Clone, PartialEq, prost::Message)]
pub(crate) struct VortexSelectionProto {
    #[prost(oneof = "selection_kind_proto::Kind", tags = "1, 2, 3, 4")]
    pub(crate) kind: Option<selection_kind_proto::Kind>,
}

/// Wire variants of a [`Selection`].
pub(crate) mod selection_kind_proto {
    /// A strictly increasing list of row indices.
    #[allow(clippy::derive_partial_eq_without_eq)]
    #[derive(Clone, PartialEq, prost::Message)]
    pub struct RowIndexListProto {
        #[prost(uint64, repeated, tag = "1")]
        pub indices: Vec<u64>,
    }

    #[allow(clippy::derive_partial_eq_without_eq)]
    #[derive(Clone, PartialEq, prost::Oneof)]
    pub enum Kind {
        /// Row indices to include; strictly increasing on the wire.
        #[prost(message, tag = "1")]
        IncludeByIndex(RowIndexListProto),
        /// Row indices to exclude; strictly increasing on the wire.
        #[prost(message, tag = "2")]
        ExcludeByIndex(RowIndexListProto),
        /// A `RoaringTreemap` of rows to include, in roaring's wire format.
        #[prost(bytes, tag = "3")]
        IncludeRoaring(Vec<u8>),
        /// A `RoaringTreemap` of rows to exclude, in roaring's wire format.
        #[prost(bytes, tag = "4")]
        ExcludeRoaring(Vec<u8>),
    }
}

/// [`PhysicalExtensionCodec`] that serializes `DataSourceExec` plans backed by
/// a [`VortexSource`].
///
/// Encode a plan on the coordinator with
/// `PhysicalPlanNode::try_from_physical_plan(plan, &codec)` and decode it on
/// the worker with `node.try_into_physical_plan(ctx, &codec)`. Any plan that is
/// not a Vortex file scan is rejected with an error so that composed codec
/// chains (e.g. `datafusion-distributed`'s) can route it to another codec.
/// Files carrying extensions other than [`VortexAccessPlan`] are rejected for
/// the same reason: silently dropping them would change what the worker scans.
///
/// # Example
///
/// ```no_run
/// use std::sync::Arc;
///
/// use datafusion_proto::physical_plan::AsExecutionPlan;
/// use datafusion_proto::protobuf::PhysicalPlanNode;
/// use prost::Message as _;
/// use vortex::VortexSessionDefault;
/// use vortex::session::VortexSession;
/// use vortex_datafusion::VortexScanCodec;
///
/// let codec = VortexScanCodec::new(VortexSession::default());
///
/// // Coordinator: ship `plan` (any ExecutionPlan) to the worker.
/// # let plan: Arc<dyn datafusion_physical_plan::ExecutionPlan> = todo!();
/// let node = PhysicalPlanNode::try_from_physical_plan(plan, &codec)?;
/// let bytes = node.encode_to_vec();
///
/// // Worker: rebuild the plan from the wire bytes.
/// # let bytes: Vec<u8> = bytes;
/// # let ctx = datafusion_execution::TaskContext::default();
/// let node = PhysicalPlanNode::decode(bytes.as_slice()).map_err(|e| {
///     datafusion_common::DataFusionError::External(Box::new(e))
/// })?;
/// let plan = node.try_into_physical_plan(&ctx, &codec)?;
/// # let _ = plan;
/// # Ok::<(), datafusion_common::DataFusionError>(())
/// ```
pub struct VortexScanCodec {
    /// Session used to rebuild [`VortexSource`]s on the decoding side.
    session: VortexSession,
    /// Optional custom [`ExpressionConvertor`] to install on decoded
    /// [`VortexSource`]s. Must match the convertor the coordinator configured,
    /// or the worker makes different pushdown/projection decisions.
    expression_convertor: Option<Arc<dyn ExpressionConvertor>>,
    /// Optional custom [`PhysicalExprAdapterFactory`] to install on decoded
    /// [`FileScanConfig`]s. Must match the adapter the coordinator configured
    /// via `FileScanConfigBuilder::with_expr_adapter`, or the worker rewrites
    /// pushed filters against the file's physical schema differently.
    expr_adapter_factory: Option<Arc<dyn PhysicalExprAdapterFactory>>,
}

impl std::fmt::Debug for VortexScanCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VortexScanCodec")
            .field("session", &self.session)
            .field(
                "has_expression_convertor",
                &self.expression_convertor.is_some(),
            )
            .field("expr_adapter_factory", &self.expr_adapter_factory)
            .finish()
    }
}

impl VortexScanCodec {
    /// Creates a new codec that rebuilds [`VortexSource`]s with `session`.
    pub fn new(session: VortexSession) -> Self {
        Self {
            session,
            expression_convertor: None,
            expr_adapter_factory: None,
        }
    }

    /// Sets the [`ExpressionConvertor`] installed on decoded [`VortexSource`]s.
    ///
    /// Sources created with a custom convertor via
    /// [`VortexSource::with_expression_convertor`] (directly, or through
    /// [`VortexFormat`] / [`VortexFormatFactory`]) cannot be encoded unless
    /// the codec shares that very convertor instance; the payload records the
    /// requirement and decoding fails on workers whose codec lacks it.
    ///
    /// [`VortexFormat`]: crate::persistent::format::VortexFormat
    /// [`VortexFormatFactory`]: crate::persistent::format::VortexFormatFactory
    pub fn with_expression_convertor(mut self, convertor: Arc<dyn ExpressionConvertor>) -> Self {
        self.expression_convertor = Some(convertor);
        self
    }

    /// Sets the [`PhysicalExprAdapterFactory`] installed on decoded
    /// [`FileScanConfig`]s.
    ///
    /// Scans built with `FileScanConfigBuilder::with_expr_adapter` cannot be
    /// encoded unless the codec carries that same adapter instance; the
    /// payload records the requirement and decoding fails on workers whose
    /// codec lacks it. Scans that ran with the default adapter are unaffected
    /// by the codec's own adapter.
    pub fn with_expr_adapter_factory(
        mut self,
        expr_adapter_factory: Arc<dyn PhysicalExprAdapterFactory>,
    ) -> Self {
        self.expr_adapter_factory = Some(expr_adapter_factory);
        self
    }
}

impl PhysicalExtensionCodec for VortexScanCodec {
    fn try_encode(
        &self,
        node: Arc<dyn ExecutionPlan>,
        buf: &mut Vec<u8>,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> DFResult<()> {
        // Errors must not append to `buf`: a composed codec sends the payload
        // of the first codec that succeeds, so partial output here would leak
        // into the next codec's payload.
        let Some(exec) = node.downcast_ref::<DataSourceExec>() else {
            return not_impl_err!("VortexScanCodec cannot encode {node:?}");
        };
        let Some(config) = exec.data_source().downcast_ref::<FileScanConfig>() else {
            return not_impl_err!("VortexScanCodec cannot encode a non-file DataSourceExec");
        };
        let Some(source) = config.file_source().downcast_ref::<VortexSource>() else {
            return not_impl_err!(
                "VortexScanCodec cannot encode a {} scan",
                config.file_source().file_type()
            );
        };

        // The hooks below cannot cross the wire and decide scan behavior on
        // the worker. The payload records whether the scan actually requires
        // each one, so (a) a scan that ran on defaults is not silently
        // switched to whatever hook the worker's codec carries, and (b) the
        // decoder can fail loudly when the worker forgot to configure the
        // hook the coordinator used. On the coordinator side, a required hook
        // must be the very instance the codec carries: identity is the only
        // checkable relation, and "some other custom hook" is just as
        // incompatible as the default.
        let custom_convertor = source.custom_expression_convertor();
        let requires_expression_convertor = custom_convertor.is_some();
        if let Some(convertor) = custom_convertor
            && !self
                .expression_convertor
                .as_ref()
                .is_some_and(|carried| Arc::ptr_eq(carried, convertor))
        {
            return not_impl_err!(
                "cannot serialize this Vortex scan: it uses a custom \
                 ExpressionConvertor, but the VortexScanCodec does not carry \
                 that same convertor; share one convertor instance between \
                 the source and VortexScanCodec::with_expression_convertor \
                 on every worker"
            );
        }

        // Same reasoning for the expression adapter: it rewrites pushed
        // filters for each file's physical schema (missing/reordered columns)
        // and cannot cross the wire. The shared spine never carries it, so a
        // worker without the codec-side adapter silently falls back to the
        // default and can fail or execute differently.
        let custom_adapter_factory = config.expr_adapter_factory.as_ref();
        let requires_expr_adapter = custom_adapter_factory.is_some();
        if let Some(adapter_factory) = custom_adapter_factory
            && !self
                .expr_adapter_factory
                .as_ref()
                .is_some_and(|carried| Arc::ptr_eq(carried, adapter_factory))
        {
            return not_impl_err!(
                "cannot serialize this Vortex scan: it uses a custom \
                 PhysicalExprAdapterFactory, but the VortexScanCodec does \
                 not carry that same adapter; share one adapter instance \
                 between the scan config and \
                 VortexScanCodec::with_expr_adapter_factory on every worker"
            );
        }

        let base_conf = serialize_file_scan_config(config, self, proto_converter)?;
        let vortex_predicate =
            encode_predicate(source.vortex_predicate.as_ref(), self, proto_converter)?;
        let full_predicate =
            encode_predicate(source.full_predicate.as_ref(), self, proto_converter)?;
        let access_plans = encode_access_plans(config)?;

        let proto = VortexScanExecProto {
            base_conf: Some(base_conf),
            vortex_predicate,
            full_predicate,
            ordered: source.ordered,
            footer_initial_read_size_bytes: source.options.footer_initial_read_size_bytes as u64,
            projection_pushdown: source.options.projection_pushdown,
            predicate_pushdown: source.options.predicate_pushdown,
            scan_concurrency: source
                .options
                .scan_concurrency
                .map_or(0, |concurrency| concurrency as u64),
            preserve_order: config.preserve_order,
            access_plans,
            requires_expression_convertor,
            requires_expr_adapter,
        };
        proto
            .encode(buf)
            .map_err(|e| internal_datafusion_err!("failed to encode Vortex scan: {e}"))
    }

    fn try_decode(
        &self,
        buf: &[u8],
        _inputs: &[Arc<dyn ExecutionPlan>],
        ctx: &TaskContext,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let proto = VortexScanExecProto::decode(buf)
            .map_err(|e| internal_datafusion_err!("failed to decode Vortex scan: {e}"))?;
        let options = decode_table_options(&proto)?;
        let base_conf = proto.base_conf.ok_or_else(|| {
            internal_datafusion_err!("VortexScanExecProto is missing required field 'base_conf'")
        })?;

        let table_schema = FileScanConfig::parse_table_schema_from_proto(&base_conf)?;
        // Predicates are stored against the table schema (the same schema they
        // refer to after `FileScanConfig::try_pushdown_filters` remaps them),
        // so decode them against the full table schema, not the projection.
        let table_schema_ref = Arc::clone(table_schema.table_schema());

        let decode_ctx = PhysicalPlanDecodeContext::new(ctx, self);
        let mut source =
            VortexSource::new(table_schema, self.session.clone()).with_options(options);
        // Install the convertor only when the payload says the scan actually
        // requires it, so a codec configured with a custom convertor never
        // changes the behavior of scans that ran on the coordinator's
        // default.
        if proto.requires_expression_convertor {
            let Some(convertor) = &self.expression_convertor else {
                return Err(internal_datafusion_err!(
                    "decoded Vortex scan requires a custom ExpressionConvertor, \
                     but this VortexScanCodec does not carry one; build the \
                     codec with VortexScanCodec::with_expression_convertor \
                     sharing the same convertor as on the coordinator"
                ));
            };
            source = source.with_expression_convertor(Arc::clone(convertor));
        }
        if let Some(node) = &proto.vortex_predicate {
            source.vortex_predicate = Some(proto_converter.proto_to_physical_expr(
                node,
                &table_schema_ref,
                &decode_ctx,
            )?);
        }
        if let Some(node) = &proto.full_predicate {
            source.full_predicate = Some(proto_converter.proto_to_physical_expr(
                node,
                &table_schema_ref,
                &decode_ctx,
            )?);
        }
        source.ordered = proto.ordered;

        let mut config = parse_protobuf_file_scan_config(
            &base_conf,
            &decode_ctx,
            proto_converter,
            Arc::new(source),
        )?;
        // The shared spine does not carry the expression adapter; reinstall
        // the codec-configured one only when the payload requires it.
        if proto.requires_expr_adapter {
            let Some(adapter_factory) = &self.expr_adapter_factory else {
                return Err(internal_datafusion_err!(
                    "decoded Vortex scan requires a custom \
                     PhysicalExprAdapterFactory, but this VortexScanCodec does \
                     not carry one; build the codec with \
                     VortexScanCodec::with_expr_adapter_factory sharing the \
                     same adapter as on the coordinator"
                ));
            };
            config = FileScanConfigBuilder::from(config)
                .with_expr_adapter(Some(Arc::clone(adapter_factory)))
                .build();
        }
        // `try_from_proto` re-derives `preserve_order` from `output_ordering`
        // only; restore an explicit flag that the spine does not carry.
        if proto.preserve_order && !config.preserve_order {
            config = FileScanConfigBuilder::from(config)
                .with_preserve_order(true)
                .build();
        }
        attach_access_plans(&mut config, proto.access_plans)?;
        Ok(DataSourceExec::from_data_source(config))
    }
}

fn encode_predicate(
    predicate: Option<&PhysicalExprRef>,
    codec: &dyn PhysicalExtensionCodec,
    proto_converter: &dyn PhysicalProtoConverterExtension,
) -> DFResult<Option<protobuf::PhysicalExprNode>> {
    predicate
        .map(|expr| proto_converter.physical_expr_to_proto(expr, codec))
        .transpose()
}

/// Extracts the per-file [`VortexAccessPlan`]s into the wire format.
///
/// The shared spine serializes `PartitionedFile`s without their
/// `extensions`, so any extension we do not explicitly carry must fail the
/// encode: dropping it would silently change what the decoding side scans.
fn encode_access_plans(config: &FileScanConfig) -> DFResult<Vec<VortexFileAccessPlanProto>> {
    let mut plans = Vec::new();
    for (group_index, group) in config.file_groups.iter().enumerate() {
        for (file_index, file) in group.iter().enumerate() {
            if file.extensions.is_empty() {
                continue;
            }
            let path = &file.object_meta.location;
            let Some(plan) = file.extensions.get::<VortexAccessPlan>() else {
                return not_impl_err!(
                    "cannot serialize file {path}: it carries a non-Vortex \
                     extension that would be lost on the decoding side"
                );
            };
            if file.extensions.len() != 1 {
                return not_impl_err!(
                    "cannot serialize file {path}: besides VortexAccessPlan it \
                     carries another extension that would be lost on the \
                     decoding side"
                );
            }
            plans.push(VortexFileAccessPlanProto {
                group_index: group_index as u64,
                file_index: file_index as u64,
                selection: Some(encode_selection(plan.selection())?),
            });
        }
    }
    Ok(plans)
}

fn encode_selection(selection: Option<&Selection>) -> DFResult<VortexSelectionProto> {
    use selection_kind_proto::Kind;

    let kind = match selection {
        None | Some(Selection::All) => None,
        Some(Selection::IncludeByIndex(indices)) => Some(Kind::IncludeByIndex(
            selection_kind_proto::RowIndexListProto {
                indices: indices.as_slice().to_vec(),
            },
        )),
        Some(Selection::ExcludeByIndex(indices)) => Some(Kind::ExcludeByIndex(
            selection_kind_proto::RowIndexListProto {
                indices: indices.as_slice().to_vec(),
            },
        )),
        Some(Selection::IncludeRoaring(rows)) => {
            Some(Kind::IncludeRoaring(serialize_roaring(rows)?))
        }
        Some(Selection::ExcludeRoaring(rows)) => {
            Some(Kind::ExcludeRoaring(serialize_roaring(rows)?))
        }
    };
    Ok(VortexSelectionProto { kind })
}

fn serialize_roaring(rows: &RoaringTreemap) -> DFResult<Vec<u8>> {
    let mut bytes = Vec::with_capacity(rows.serialized_size());
    rows.serialize_into(&mut bytes)
        .map_err(|e| internal_datafusion_err!("failed to serialize row selection: {e}"))?;
    Ok(bytes)
}

/// Re-attaches the serialized [`VortexAccessPlan`]s to the decoded file
/// groups.
fn attach_access_plans(
    config: &mut FileScanConfig,
    plans: Vec<VortexFileAccessPlanProto>,
) -> DFResult<()> {
    for plan in plans {
        let group_index = usize::try_from(plan.group_index).map_err(|_| {
            internal_datafusion_err!("access plan group index does not fit in usize")
        })?;
        let file_index = usize::try_from(plan.file_index).map_err(|_| {
            internal_datafusion_err!("access plan file index does not fit in usize")
        })?;
        let Some(group) = config.file_groups.get_mut(group_index) else {
            return internal_err!("access plan refers to unknown file group {group_index}");
        };
        // Mutate the file in place: `FileGroup` implements `IndexMut`, and a
        // clone-and-rebuild per plan is O(N²) for a group of N files with an
        // access plan each — and `FileGroup::new` also resets any group-level
        // statistics.
        if file_index >= group.files().len() {
            return internal_err!(
                "access plan refers to unknown file {file_index} in group {group_index}"
            );
        }
        group[file_index]
            .extensions
            .insert(decode_access_plan(plan)?);
    }
    Ok(())
}

fn decode_access_plan(proto: VortexFileAccessPlanProto) -> DFResult<VortexAccessPlan> {
    let Some(selection) = proto.selection else {
        return internal_err!("access plan is missing required field 'selection'");
    };
    Ok(VortexAccessPlan::default().with_selection(decode_selection(selection)?))
}

fn decode_selection(proto: VortexSelectionProto) -> DFResult<Selection> {
    use selection_kind_proto::Kind;

    let Some(kind) = proto.kind else {
        return Ok(Selection::All);
    };
    let selection = match kind {
        Kind::IncludeByIndex(indices) => Selection::IncludeByIndex(
            StrictSortedBuffer::try_new(Buffer::from_iter(indices.indices))
                .map_err(|e| internal_datafusion_err!("invalid row selection on the wire: {e}"))?,
        ),
        Kind::ExcludeByIndex(indices) => Selection::ExcludeByIndex(
            StrictSortedBuffer::try_new(Buffer::from_iter(indices.indices))
                .map_err(|e| internal_datafusion_err!("invalid row selection on the wire: {e}"))?,
        ),
        Kind::IncludeRoaring(bytes) => Selection::IncludeRoaring(
            RoaringTreemap::deserialize_from(bytes.as_slice())
                .map_err(|e| internal_datafusion_err!("invalid row selection on the wire: {e}"))?,
        ),
        Kind::ExcludeRoaring(bytes) => Selection::ExcludeRoaring(
            RoaringTreemap::deserialize_from(bytes.as_slice())
                .map_err(|e| internal_datafusion_err!("invalid row selection on the wire: {e}"))?,
        ),
    };
    Ok(selection)
}

/// Decodes the Vortex-specific table options from the wire.
///
/// Out-of-range `u64` values must fail rather than be clamped: on a 32-bit
/// worker a clamped footer size (→ `usize::MAX`, an enormous footer read) or
/// a defaulted concurrency masks an incompatible plan emitted by a 64-bit
/// coordinator. Only a successfully converted zero concurrency selects the
/// Vortex default.
fn decode_table_options(proto: &VortexScanExecProto) -> DFResult<VortexTableOptions> {
    let footer_initial_read_size_bytes = usize::try_from(proto.footer_initial_read_size_bytes)
        .map_err(|_| {
            internal_datafusion_err!(
                "footer_initial_read_size_bytes {} does not fit in usize on this platform",
                proto.footer_initial_read_size_bytes
            )
        })?;
    let scan_concurrency = usize::try_from(proto.scan_concurrency).map_err(|_| {
        internal_datafusion_err!(
            "scan_concurrency {} does not fit in usize on this platform",
            proto.scan_concurrency
        )
    })?;

    Ok(VortexTableOptions {
        footer_initial_read_size_bytes,
        projection_pushdown: proto.projection_pushdown,
        predicate_pushdown: proto.predicate_pushdown,
        scan_concurrency: (scan_concurrency != 0).then_some(scan_concurrency),
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::Int32Array;
    use arrow_array::RecordBatch;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::Schema;
    use datafusion_common::Result as DFResult;
    use datafusion_common::internal_datafusion_err;
    use datafusion_common::internal_err;
    use datafusion_datasource::PartitionedFile;
    use datafusion_datasource::TableSchema;
    use datafusion_datasource::file_groups::FileGroup;
    use datafusion_datasource::file_scan_config::FileScanConfig;
    use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
    use datafusion_datasource::memory::MemorySourceConfig;
    use datafusion_datasource::source::DataSourceExec;
    use datafusion_execution::TaskContext;
    use datafusion_execution::object_store::ObjectStoreUrl;
    use datafusion_expr::Operator;
    use datafusion_physical_expr::PhysicalSortExpr;
    use datafusion_physical_expr::expressions::binary;
    use datafusion_physical_expr::expressions::col;
    use datafusion_physical_expr::expressions::lit;
    use datafusion_physical_expr_adapter::DefaultPhysicalExprAdapterFactory;
    use datafusion_physical_expr_adapter::PhysicalExprAdapter;
    use datafusion_physical_expr_adapter::PhysicalExprAdapterFactory;
    use datafusion_physical_expr_common::sort_expr::LexOrdering;
    use datafusion_physical_plan::ExecutionPlan;
    use datafusion_physical_plan::PhysicalExpr;
    use datafusion_proto::physical_plan::AsExecutionPlan;
    use datafusion_proto::physical_plan::DefaultPhysicalProtoConverter;
    use datafusion_proto::physical_plan::PhysicalExtensionCodec;
    use datafusion_proto::protobuf;
    use prost::Message as _;
    use roaring::RoaringTreemap;
    use vortex::VortexSessionDefault;
    use vortex::buffer::Buffer;
    use vortex::scan::selection::Selection;
    use vortex::scan::strict_sorted_buffer::StrictSortedBuffer;
    use vortex::session::VortexSession;

    use super::VortexScanCodec;
    use super::VortexScanExecProto;
    use super::VortexSource;
    use super::VortexTableOptions;
    use super::decode_table_options;
    use crate::VortexAccessPlan;
    use crate::convert::exprs::DefaultExpressionConvertor;
    use crate::convert::exprs::ExpressionConvertor;
    use crate::convert::exprs::ProcessedProjection;

    /// Minimal custom convertor; only needs to be distinct from the default
    /// so `has_custom_expression_convertor` observes it.
    struct TrackingConvertor {
        inner: DefaultExpressionConvertor,
    }
    impl ExpressionConvertor for TrackingConvertor {
        fn can_be_pushed_down(&self, expr: &Arc<dyn PhysicalExpr>, schema: &Schema) -> bool {
            self.inner.can_be_pushed_down(expr, schema)
        }

        fn convert(&self, expr: &dyn PhysicalExpr) -> DFResult<vortex::expr::Expression> {
            self.inner.convert(expr)
        }

        fn split_projection(
            &self,
            source_projection: datafusion_physical_expr::projection::ProjectionExprs,
            input_schema: &Schema,
            output_schema: &Schema,
        ) -> DFResult<ProcessedProjection> {
            self.inner
                .split_projection(source_projection, input_schema, output_schema)
        }
    }

    /// Minimal custom adapter factory wrapping the default; only needs to be
    /// distinct so `config.expr_adapter_factory` identity is observable.
    #[derive(Debug)]
    struct TrackingAdapterFactory {
        inner: DefaultPhysicalExprAdapterFactory,
    }

    impl PhysicalExprAdapterFactory for TrackingAdapterFactory {
        fn create(
            &self,
            logical_file_schema: Arc<Schema>,
            physical_file_schema: Arc<Schema>,
        ) -> DFResult<Arc<dyn PhysicalExprAdapter>> {
            self.inner.create(logical_file_schema, physical_file_schema)
        }
    }

    /// Encodes and decodes `plan`, returning the decoded execution plan.
    fn roundtrip_plan(
        plan: Arc<dyn ExecutionPlan>,
        codec: &VortexScanCodec,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let node = protobuf::PhysicalPlanNode::try_from_physical_plan(plan, codec)?;
        let bytes = node.encode_to_vec();
        protobuf::PhysicalPlanNode::decode(bytes.as_slice())
            .map_err(|e| internal_datafusion_err!("failed to decode physical plan node: {e}"))?
            .try_into_physical_plan(&TaskContext::default(), codec)
    }

    /// Extracts the decoded `FileScanConfig` from a `DataSourceExec` plan.
    fn decoded_scan_config(
        plan: Arc<dyn ExecutionPlan>,
    ) -> DFResult<(Arc<Schema>, FileScanConfig)> {
        let Some(exec) = plan.downcast_ref::<DataSourceExec>() else {
            return internal_err!("decoded plan is not a DataSourceExec");
        };
        let Some(config) = exec.data_source().downcast_ref::<FileScanConfig>() else {
            return internal_err!("decoded data source is not a FileScanConfig");
        };
        Ok((exec.schema(), config.clone()))
    }

    fn selection_repr(selection: &Selection) -> String {
        match selection {
            Selection::All => "all".to_string(),
            Selection::IncludeByIndex(indices) => format!("include={:?}", indices.as_slice()),
            Selection::ExcludeByIndex(indices) => format!("exclude={:?}", indices.as_slice()),
            Selection::IncludeRoaring(rows) => format!("include_roaring={rows:?}"),
            Selection::ExcludeRoaring(rows) => format!("exclude_roaring={rows:?}"),
        }
    }

    fn assert_selection_eq(actual: &Selection, expected: &Selection) {
        assert_eq!(
            selection_repr(actual),
            selection_repr(expected),
            "selection did not survive the round-trip"
        );
    }

    fn file_selection(file: &PartitionedFile) -> DFResult<Selection> {
        let Some(plan) = file.extensions.get::<VortexAccessPlan>() else {
            return internal_err!("decoded file is missing its VortexAccessPlan");
        };
        Ok(plan.selection().cloned().unwrap_or(Selection::All))
    }

    #[test]
    fn roundtrip_vortex_scan_through_proto() -> DFResult<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Utf8, true),
        ]));

        let options = VortexTableOptions {
            footer_initial_read_size_bytes: 4096,
            projection_pushdown: true,
            predicate_pushdown: true,
            scan_concurrency: Some(4),
        };
        let mut source = VortexSource::new(
            TableSchema::from(Arc::clone(&schema)),
            VortexSession::default(),
        )
        .with_options(options);
        let vortex_predicate = binary(col("a", &schema)?, Operator::Gt, lit(10_i32), &schema)?;
        source.vortex_predicate = Some(Arc::clone(&vortex_predicate));
        let full_predicate = binary(col("b", &schema)?, Operator::Lt, lit("xyz"), &schema)?;
        source.full_predicate = Some(Arc::clone(&full_predicate));
        source.ordered = true;

        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .with_file(PartitionedFile::new("metrics.vortex", 1024))
                .with_limit(Some(100))
                .with_output_ordering(vec![
                    LexOrdering::new(vec![PhysicalSortExpr {
                        expr: col("a", &schema)?,
                        options: Default::default(),
                    }])
                    .ok_or_else(|| internal_datafusion_err!("ordering must not be empty"))?,
                ])
                .build();

        let expected_limit = config.limit;
        let expected_file_group_count = config.file_groups.len();
        let expected_ordering_count = config.output_ordering.len();
        let expected_statistics = config.statistics();

        let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(config);
        let codec = VortexScanCodec::new(VortexSession::default());
        let (output_schema, config) = decoded_scan_config(roundtrip_plan(plan, &codec)?)?;

        assert_eq!(output_schema, schema);
        assert_eq!(config.limit, expected_limit);
        assert_eq!(config.file_groups.len(), expected_file_group_count);
        assert_eq!(config.output_ordering.len(), expected_ordering_count);
        assert_eq!(config.statistics(), expected_statistics);

        let Some(source) = config.file_source().downcast_ref::<VortexSource>() else {
            return internal_err!("decoded file source is not a VortexSource");
        };
        assert_eq!(source.vortex_predicate, Some(vortex_predicate));
        assert_eq!(source.full_predicate, Some(full_predicate));
        assert!(source.ordered);
        assert_eq!(source.options.footer_initial_read_size_bytes, 4096);
        assert!(source.options.projection_pushdown);
        assert!(source.options.predicate_pushdown);
        assert_eq!(source.options.scan_concurrency, Some(4));

        Ok(())
    }

    #[test]
    fn roundtrip_access_plan_selections() -> DFResult<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let source = VortexSource::new(
            TableSchema::from(Arc::clone(&schema)),
            VortexSession::default(),
        );

        // Two file groups covering every `Selection` variant, plus a file
        // without an access plan.
        let include = StrictSortedBuffer::try_new(Buffer::from_iter(vec![0u64, 5, 9]))
            .map_err(|e| internal_datafusion_err!("{e}"))?;
        let exclude = StrictSortedBuffer::try_new(Buffer::from_iter(vec![2u64, 3]))
            .map_err(|e| internal_datafusion_err!("{e}"))?;
        let mut include_roaring = RoaringTreemap::new();
        include_roaring.insert(1u64);
        include_roaring.insert(4);
        include_roaring.insert(6);
        let mut exclude_roaring = RoaringTreemap::new();
        exclude_roaring.insert(0u64);
        exclude_roaring.insert(8);

        let selections = [
            None,
            Some(Selection::All),
            Some(Selection::IncludeByIndex(include)),
            Some(Selection::ExcludeByIndex(exclude)),
            Some(Selection::IncludeRoaring(include_roaring)),
            Some(Selection::ExcludeRoaring(exclude_roaring)),
        ];

        let with_plan = |selection: Option<Selection>| {
            let mut file = PartitionedFile::new("metrics.vortex", 1024);
            if let Some(selection) = selection {
                file.extensions
                    .insert(VortexAccessPlan::default().with_selection(selection));
            }
            file
        };

        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .with_file_groups(vec![
                    FileGroup::new(vec![
                        with_plan(selections[0].clone()),
                        with_plan(selections[1].clone()),
                        with_plan(selections[2].clone()),
                    ]),
                    FileGroup::new(vec![
                        with_plan(selections[3].clone()),
                        with_plan(selections[4].clone()),
                        with_plan(selections[5].clone()),
                    ]),
                ])
                // No output ordering here, so this exercises exactly the case
                // where an explicit `preserve_order` cannot be re-derived by
                // the spine.
                .with_preserve_order(true)
                .build();

        let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(config);
        let codec = VortexScanCodec::new(VortexSession::default());
        let (_, config) = decoded_scan_config(roundtrip_plan(plan, &codec)?)?;

        assert!(
            config.preserve_order,
            "explicit preserve_order did not survive the round-trip"
        );

        for (group_index, group) in config.file_groups.iter().enumerate() {
            for (file_index, file) in group.iter().enumerate() {
                let position = group_index * 3 + file_index;
                match &selections[position] {
                    None => assert!(file.extensions.is_empty()),
                    Some(expected) => {
                        assert_selection_eq(&file_selection(file)?, expected);
                    }
                }
            }
        }

        Ok(())
    }

    #[test]
    fn codec_rejects_non_vortex_plans() -> DFResult<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )?;
        // A `DataSourceExec` whose source is not a `FileScanConfig` (a memory
        // source), plus a plain built-in plan, must both be rejected without
        // writing any bytes so a composed codec can try the next codec.
        let memory_plan = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None)?;
        let filter_plan: Arc<dyn ExecutionPlan> = Arc::new(
            datafusion_physical_plan::empty::EmptyExec::new(Arc::new(Schema::empty())),
        );

        let codec = VortexScanCodec::new(VortexSession::default());
        let converter = DefaultPhysicalProtoConverter {};
        for plan in [memory_plan, filter_plan] {
            let mut buf = vec![];
            assert!(
                codec
                    .try_encode(Arc::clone(&plan), &mut buf, &converter)
                    .is_err(),
                "codec should not accept plans it does not own"
            );
            assert!(buf.is_empty(), "failed encode must not write bytes");
        }

        Ok(())
    }

    #[test]
    fn codec_rejects_foreign_file_extensions() -> DFResult<()> {
        struct Foreign;

        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let source = VortexSource::new(
            TableSchema::from(Arc::clone(&schema)),
            VortexSession::default(),
        );
        let mut file = PartitionedFile::new("metrics.vortex", 1024);
        file.extensions.insert(Foreign);
        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .with_file_groups(vec![FileGroup::new(vec![file])])
                .build();

        let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(config);
        let codec = VortexScanCodec::new(VortexSession::default());
        let mut buf = vec![];
        assert!(
            codec
                .try_encode(
                    Arc::clone(&plan),
                    &mut buf,
                    &DefaultPhysicalProtoConverter {}
                )
                .is_err(),
            "codec must reject file extensions it cannot carry across the wire"
        );
        assert!(buf.is_empty(), "failed encode must not write bytes");

        Ok(())
    }

    #[test]
    fn codec_rejects_source_with_custom_convertor_it_cannot_carry() -> DFResult<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let convertor: Arc<dyn ExpressionConvertor> = Arc::new(TrackingConvertor {
            inner: DefaultExpressionConvertor::default(),
        });
        let source = VortexSource::new(
            TableSchema::from(Arc::clone(&schema)),
            VortexSession::default(),
        )
        .with_expression_convertor(Arc::clone(&convertor));
        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .with_file(PartitionedFile::new("metrics.vortex", 1024))
                .build();
        let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(config);

        let mut buf = vec![];
        // A codec without a convertor must refuse to encode the source:
        // the worker would fall back to the default convertor and could
        // reject a predicate the coordinator accepted.
        let codec = VortexScanCodec::new(VortexSession::default());
        assert!(
            codec
                .try_encode(
                    Arc::clone(&plan),
                    &mut buf,
                    &DefaultPhysicalProtoConverter {}
                )
                .is_err(),
            "codec must reject sources with an uncarriable custom convertor"
        );
        assert!(buf.is_empty(), "failed encode must not write bytes");

        // A different custom convertor instance is just as incompatible as
        // the default: identity is the only checkable match.
        let codec = VortexScanCodec::new(VortexSession::default()).with_expression_convertor(
            Arc::new(TrackingConvertor {
                inner: DefaultExpressionConvertor::default(),
            }),
        );
        assert!(
            codec
                .try_encode(
                    Arc::clone(&plan),
                    &mut buf,
                    &DefaultPhysicalProtoConverter {}
                )
                .is_err(),
            "codec must reject sources whose convertor differs from its own"
        );
        assert!(buf.is_empty(), "failed encode must not write bytes");

        // A codec sharing the source's convertor instance encodes fine.
        let codec = VortexScanCodec::new(VortexSession::default())
            .with_expression_convertor(Arc::clone(&convertor));
        assert!(
            codec
                .try_encode(plan, &mut buf, &DefaultPhysicalProtoConverter {})
                .is_ok()
        );

        Ok(())
    }

    #[test]
    fn roundtrip_applies_codec_expression_convertor() -> DFResult<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let convertor: Arc<dyn ExpressionConvertor> = Arc::new(TrackingConvertor {
            inner: DefaultExpressionConvertor::default(),
        });
        let source = VortexSource::new(
            TableSchema::from(Arc::clone(&schema)),
            VortexSession::default(),
        )
        .with_expression_convertor(Arc::clone(&convertor));
        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .with_file(PartitionedFile::new("metrics.vortex", 1024))
                .build();
        let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(config);

        let codec = VortexScanCodec::new(VortexSession::default())
            .with_expression_convertor(Arc::clone(&convertor));
        let (_, config) = decoded_scan_config(roundtrip_plan(plan, &codec)?)?;

        let Some(source) = config.file_source().downcast_ref::<VortexSource>() else {
            return internal_err!("decoded file source is not a VortexSource");
        };
        assert!(
            Arc::ptr_eq(&source.effective_expression_convertor(), &convertor),
            "decoded source did not adopt the codec's expression convertor"
        );

        Ok(())
    }

    #[test]
    fn codec_rejects_source_with_custom_expr_adapter_it_cannot_carry() -> DFResult<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let adapter_factory: Arc<dyn PhysicalExprAdapterFactory> =
            Arc::new(TrackingAdapterFactory {
                inner: DefaultPhysicalExprAdapterFactory,
            });
        let source = VortexSource::new(
            TableSchema::from(Arc::clone(&schema)),
            VortexSession::default(),
        );
        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .with_file(PartitionedFile::new("metrics.vortex", 1024))
                .with_expr_adapter(Some(Arc::clone(&adapter_factory)))
                .build();
        let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(config);

        let mut buf = vec![];
        // A codec without an adapter factory must refuse to encode the scan:
        // the worker would fall back to the default adapter and rewrite
        // pushed filters differently.
        let codec = VortexScanCodec::new(VortexSession::default());
        assert!(
            codec
                .try_encode(
                    Arc::clone(&plan),
                    &mut buf,
                    &DefaultPhysicalProtoConverter {}
                )
                .is_err(),
            "codec must reject scans with an uncarriable custom expr adapter"
        );
        assert!(buf.is_empty(), "failed encode must not write bytes");

        // A different adapter instance is just as incompatible as the
        // default: identity is the only checkable match.
        let codec = VortexScanCodec::new(VortexSession::default()).with_expr_adapter_factory(
            Arc::new(TrackingAdapterFactory {
                inner: DefaultPhysicalExprAdapterFactory,
            }),
        );
        assert!(
            codec
                .try_encode(
                    Arc::clone(&plan),
                    &mut buf,
                    &DefaultPhysicalProtoConverter {}
                )
                .is_err(),
            "codec must reject scans whose adapter differs from its own"
        );
        assert!(buf.is_empty(), "failed encode must not write bytes");

        // A codec sharing the config's adapter instance encodes fine.
        let codec = VortexScanCodec::new(VortexSession::default())
            .with_expr_adapter_factory(Arc::clone(&adapter_factory));
        assert!(
            codec
                .try_encode(plan, &mut buf, &DefaultPhysicalProtoConverter {})
                .is_ok()
        );

        Ok(())
    }

    #[test]
    fn roundtrip_applies_codec_expr_adapter_factory() -> DFResult<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let adapter_factory: Arc<dyn PhysicalExprAdapterFactory> =
            Arc::new(TrackingAdapterFactory {
                inner: DefaultPhysicalExprAdapterFactory,
            });
        let source = VortexSource::new(
            TableSchema::from(Arc::clone(&schema)),
            VortexSession::default(),
        );
        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .with_file(PartitionedFile::new("metrics.vortex", 1024))
                .with_expr_adapter(Some(Arc::clone(&adapter_factory)))
                .build();
        let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(config);

        let codec = VortexScanCodec::new(VortexSession::default())
            .with_expr_adapter_factory(Arc::clone(&adapter_factory));
        let (_, config) = decoded_scan_config(roundtrip_plan(plan, &codec)?)?;

        assert!(
            config
                .expr_adapter_factory
                .as_ref()
                .is_some_and(|factory| Arc::ptr_eq(factory, &adapter_factory)),
            "decoded config did not adopt the codec's expression adapter factory"
        );

        Ok(())
    }

    #[test]
    fn roundtrip_default_scan_ignores_codec_hooks() -> DFResult<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let source = VortexSource::new(
            TableSchema::from(Arc::clone(&schema)),
            VortexSession::default(),
        );
        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .with_file(PartitionedFile::new("metrics.vortex", 1024))
                .build();
        let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(config);

        // A codec that carries hooks must not install them on scans that ran
        // with the coordinator's defaults: the payload records that no hook
        // is required, and the defaults must survive.
        let codec = VortexScanCodec::new(VortexSession::default())
            .with_expression_convertor(Arc::new(TrackingConvertor {
                inner: DefaultExpressionConvertor::default(),
            }))
            .with_expr_adapter_factory(Arc::new(TrackingAdapterFactory {
                inner: DefaultPhysicalExprAdapterFactory,
            }));
        let (_, config) = decoded_scan_config(roundtrip_plan(plan, &codec)?)?;

        let Some(source) = config.file_source().downcast_ref::<VortexSource>() else {
            return internal_err!("decoded file source is not a VortexSource");
        };
        assert!(
            source.custom_expression_convertor().is_none(),
            "decoded source installed a convertor the scan never required"
        );
        assert!(
            config.expr_adapter_factory.is_none(),
            "decoded config installed an adapter the scan never required"
        );

        Ok(())
    }

    #[test]
    fn decode_fails_when_required_convertor_missing() -> DFResult<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let convertor: Arc<dyn ExpressionConvertor> = Arc::new(TrackingConvertor {
            inner: DefaultExpressionConvertor::default(),
        });
        let source = VortexSource::new(
            TableSchema::from(Arc::clone(&schema)),
            VortexSession::default(),
        )
        .with_expression_convertor(Arc::clone(&convertor));
        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .with_file(PartitionedFile::new("metrics.vortex", 1024))
                .build();
        let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(config);

        // Encode with a convertor-carrying codec: the payload now says the
        // convertor is required (and nothing else is).
        let codec_with_convertor = VortexScanCodec::new(VortexSession::default())
            .with_expression_convertor(Arc::clone(&convertor));
        let mut buf = vec![];
        codec_with_convertor.try_encode(
            Arc::clone(&plan),
            &mut buf,
            &DefaultPhysicalProtoConverter {},
        )?;

        // A worker codec missing the convertor must fail loudly instead of
        // silently scanning with the default convertor. The scan requires no
        // other hook, so any failure is about the convertor.
        let hookless_codec = VortexScanCodec::new(VortexSession::default());
        assert!(
            hookless_codec
                .try_decode(
                    &buf,
                    &[],
                    &TaskContext::default(),
                    &DefaultPhysicalProtoConverter {},
                )
                .is_err(),
            "missing convertor must fail decode"
        );

        Ok(())
    }

    #[test]
    fn decode_fails_when_required_adapter_missing() -> DFResult<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let adapter_factory: Arc<dyn PhysicalExprAdapterFactory> =
            Arc::new(TrackingAdapterFactory {
                inner: DefaultPhysicalExprAdapterFactory,
            });
        let source = VortexSource::new(
            TableSchema::from(Arc::clone(&schema)),
            VortexSession::default(),
        );
        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .with_file(PartitionedFile::new("metrics.vortex", 1024))
                .with_expr_adapter(Some(Arc::clone(&adapter_factory)))
                .build();
        let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(config);

        // Encode with an adapter-carrying codec: the payload now says the
        // adapter is required (and nothing else is).
        let codec_with_adapter = VortexScanCodec::new(VortexSession::default())
            .with_expr_adapter_factory(Arc::clone(&adapter_factory));
        let mut buf = vec![];
        codec_with_adapter.try_encode(
            Arc::clone(&plan),
            &mut buf,
            &DefaultPhysicalProtoConverter {},
        )?;

        // A worker codec missing the adapter must fail loudly instead of
        // silently rewriting pushed filters with the default adapter. The
        // scan requires no other hook, so any failure is about the adapter.
        let hookless_codec = VortexScanCodec::new(VortexSession::default());
        assert!(
            hookless_codec
                .try_decode(
                    &buf,
                    &[],
                    &TaskContext::default(),
                    &DefaultPhysicalProtoConverter {},
                )
                .is_err(),
            "missing adapter must fail decode"
        );

        Ok(())
    }

    #[test]
    fn decode_table_options_maps_zero_concurrency_to_default() -> DFResult<()> {
        let proto = VortexScanExecProto {
            base_conf: None,
            vortex_predicate: None,
            full_predicate: None,
            ordered: false,
            footer_initial_read_size_bytes: 4096,
            projection_pushdown: true,
            predicate_pushdown: true,
            scan_concurrency: 0,
            preserve_order: false,
            access_plans: vec![],
            requires_expression_convertor: false,
            requires_expr_adapter: false,
        };

        let options = decode_table_options(&proto)?;

        assert_eq!(options.footer_initial_read_size_bytes, 4096);
        assert!(options.projection_pushdown);
        assert!(options.predicate_pushdown);
        assert_eq!(options.scan_concurrency, None);
        Ok(())
    }

    #[test]
    fn decode_table_options_roundtrips_max_footer_size() -> DFResult<()> {
        // The coordinator's `usize::MAX` must arrive intact on any platform:
        // `usize::MAX as u64` always fits, so no decode may silently clamp or
        // reinterpret it. Concurrency stays a value, never a silent default.
        let proto = VortexScanExecProto {
            base_conf: None,
            vortex_predicate: None,
            full_predicate: None,
            ordered: false,
            footer_initial_read_size_bytes: usize::MAX as u64,
            projection_pushdown: false,
            predicate_pushdown: false,
            scan_concurrency: 8,
            preserve_order: false,
            access_plans: vec![],
            requires_expression_convertor: false,
            requires_expr_adapter: false,
        };

        let options = decode_table_options(&proto)?;

        assert_eq!(options.footer_initial_read_size_bytes, usize::MAX);
        assert_eq!(options.scan_concurrency, Some(8));
        Ok(())
    }
}
