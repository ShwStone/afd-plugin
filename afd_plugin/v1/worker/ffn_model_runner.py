# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""FFN-side model runner for AFD GPU execution."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config import update_config as update_vllm_config
from vllm.distributed.parallel_state import get_world_group, graph_capture
from vllm.forward_context import DPMetadata, get_forward_context, set_forward_context
from vllm.model_executor.layers.rotary_embedding import _ROPE_DICT
from vllm.model_executor.model_loader import get_model_loader
from vllm.utils.mem_utils import DeviceMemoryProfiler
from vllm.v1.worker.workspace import reset_workspace_manager

from afd_plugin.compat.profiler import (
    create_afd_gpu_profiler,
    step_afd_gpu_profiler,
    stop_afd_gpu_profiler,
)
from afd_plugin.config import AFDConfig, parse_afd_config
from afd_plugin.connectors import (
    AFDConnectorFactory,
    AFDControlPayload,
    AFDControlPlane,
    AFDDPMetadata,
)
from afd_plugin.connectors.base import AFDControlPlaneClosedError
from afd_plugin.v1.worker.cuda_graph import (
    AFDCUDAGraphPolicy,
    AFDGraphRunMode,
    graph_run_mode,
    make_ffn_graph_key,
)
from afd_plugin.v1.worker.ffn_metadata import (
    _set_moe_layer_index,
    aggregate_ffn_token_counts,
    project_ffn_token_counts_to_dp,
)

if TYPE_CHECKING:
    from vllm.sequence import IntermediateTensors
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec


class GPUFFNModelRunner:
    """FFN model runner for AFD GPU execution.

    FFN steps are driven by the connector control plane rather than the vLLM
    scheduler. Worker admits deployment and supplies the resolved graph policy.
    GPU only supports control-plane-driven connectors, so the runner
    asserts ``connector.control_plane is not None`` at construction; connectors
    without a control plane (``control_plane is None``) are not supported.
    """

    afd_expected_role = "ffn"

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        *,
        afd_cudagraph_policy: AFDCUDAGraphPolicy,
    ) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.load_config = vllm_config.load_config
        self.device = device
        self.dtype = self.model_config.dtype
        self.afd_config = self.parse_config(vllm_config)
        self.afd_cudagraph_policy = afd_cudagraph_policy
        rank, local_rank = _resolve_world_ranks()
        self.connector = AFDConnectorFactory.create_connector(
            rank,
            local_rank,
            vllm_config,
            self.afd_config,
        )
        # TODO: Async GPU connector will be supported in the future
        assert self.connector.control_plane is not None, (
            "GPU model runner only supports control-plane-driven connectors"
        )

        self.model: Any | None = None
        self.model_memory_usage = 0
        self.num_layers = int(self.model_config.hf_text_config.num_hidden_layers)
        self.use_cuda_graph = bool(
            self.afd_cudagraph_policy.enable_ffn_graph_cache,
        )
        self._cuda_graphs: dict[tuple, dict[str, Any]] = {}
        self._graph_memory_pool: Any | None = None
        self._gdn_layer_prefixes: list[str] = []
        self._gdn_decode_state_indices: torch.Tensor | None = None
        self.prof = create_afd_gpu_profiler("ffn")

    @staticmethod
    def parse_config(vllm_config: VllmConfig) -> AFDConfig:
        return parse_afd_config(vllm_config, expected_role="ffn")

    def get_model(self) -> Any:
        return self.model

    def initialize_afd_connector(self) -> None:
        self.connector.init_afd_connector()

    def _is_selective_gdn_on_ffn(self) -> bool:
        return bool(
            getattr(getattr(self, "afd_config", None), "selective_gdn_on_ffn", False)
        )

    def load_model(self, *, load_dummy_weights: bool = False, **kwargs: Any) -> None:
        """Load the vLLM model."""

        model_loader = get_model_loader(self.load_config)
        with DeviceMemoryProfiler() as profiler:
            if self.model is None:
                self.model = model_loader.load_model(
                    vllm_config=self.vllm_config,
                    model_config=self.model_config,
                )
            else:
                model_loader.load_weights(
                    self.model,
                    model_config=self.model_config,
                )
        self.model_memory_usage = profiler.consumed_memory
        if self._is_selective_gdn_on_ffn():
            self._init_selective_gdn_caches()

    def profile_run(self) -> None:
        pass

    # Patch reason: vLLM 0.34.0 Worker.determine_available_memory calls
    # ``self.model_runner.profile_cudagraph_memory()`` on CUDA when the compile
    # config enables CUDA graphs (gpu_worker.py), and GPUFFNModelRunner does
    # not inherit that method from any native runner.
    # Patch functionality: report zero estimated CUDA graph memory so the
    # engine's memory planning is unchanged. The FFN runner captures its graphs
    # lazily from the connector loop after memory profiling, into its own
    # graph pool, so no graph memory belongs in the profiling estimate.
    # Signature: matches vLLM v0.34.0 GPUModelRunner.profile_cudagraph_memory
    # exactly: (self) -> int; 0 mirrors the upstream NONE-mode early return.
    # Upstream: vLLM v0.34.0, vllm/v1/worker/gpu/model_runner.py,
    # GPUModelRunner.profile_cudagraph_memory; commit
    # 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca.
    def profile_cudagraph_memory(self) -> int:
        return 0

    def reset_mm_cache(self) -> None:
        """Accept the worker startup multimodal-cache reset.

        AFD FFN runners do not allocate vLLM's multimodal budget or late
        interaction state, so there is no cache to release.
        """
        return None

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return {}

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        if not self._is_selective_gdn_on_ffn():
            return None
        self._init_selective_gdn_caches()
        return None

    def _init_selective_gdn_caches(self) -> None:
        """Allocate compact Mamba/GDN state caches on the FFN GPU for 1:3 AFD."""
        if self._gdn_decode_state_indices is not None:
            return
        assert self.model is not None
        max_seqs = int(self.vllm_config.scheduler_config.max_num_seqs)
        max_cg = max(64, int(self.vllm_config.compilation_config.max_cudagraph_capture_size or 64))
        # Slot 0 unused; 1..max_seqs for active requests; max_seqs+1..max_seqs+max_cg for CG padding scratch.
        num_slots = max_seqs + max_cg + 8
        inner = self.model.afd_inner_model()
        self._gdn_layer_prefixes = []
        for layer in inner.layers:
            if getattr(layer, "layer_type", None) == "linear_attention":
                gdn = layer.linear_attn
                shapes = tuple(gdn.get_state_shape())
                dtypes = tuple(gdn.get_state_dtype())
                states = tuple(
                    torch.zeros((num_slots, *sh), dtype=dt, device=self.device)
                    for sh, dt in zip(shapes, dtypes, strict=True)
                )
                gdn.kv_cache = states
                self._gdn_layer_prefixes.append(gdn.prefix)
        self._gdn_decode_state_indices = torch.zeros(
            max_cg,
            dtype=torch.int32,
            device=self.device,
        )

    def _build_selective_gdn_attn_metadata(
        self,
        gdn_step_meta: dict[str, Any] | None,
        num_tokens: int,
        *,
        is_graph_capturing: bool,
        is_warmup: bool,
    ) -> dict[str, Any]:
        from vllm.v1.attention.backends.utils import (
            compute_causal_conv1d_metadata,
        )
        from vllm.third_party.flash_linear_attention.ops.index import (
            prepare_chunk_indices,
            prepare_chunk_offsets,
        )
        from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

        if self._gdn_decode_state_indices is None:
            self._init_selective_gdn_caches()
        assert self._gdn_decode_state_indices is not None
        max_seqs = int(self.vllm_config.scheduler_config.max_num_seqs)
        pad_base = max_seqs + 1
        meta_in = gdn_step_meta or {
            "mode": "decode" if (is_graph_capturing or is_warmup) else "eager",
            "state_indices": [pad_base + k for k in range(num_tokens)] if (is_graph_capturing or is_warmup) else [pad_base],
            "query_lens": [num_tokens],
            "has_initial_state": [False],
            "is_prefilling": [True],
            "num_actual_tokens": num_tokens,
        }
        mode = meta_in.get("mode", "eager")
        if mode == "decode" or is_graph_capturing or is_warmup:
            if not is_graph_capturing:
                slots = meta_in["state_indices"][:num_tokens]
                if len(slots) < num_tokens:
                    slots = list(slots) + [pad_base + k for k in range(num_tokens - len(slots))]
                slots_cpu = torch.tensor(slots, dtype=torch.int32)
                self._gdn_decode_state_indices[:num_tokens].copy_(slots_cpu, non_blocking=False)
            gdn_meta = GDNAttentionMetadata(
                num_prefills=0,
                num_prefill_tokens=0,
                num_decodes=num_tokens,
                num_decode_tokens=num_tokens,
                num_spec_decodes=0,
                num_spec_decode_tokens=0,
                num_actual_tokens=num_tokens,
                non_spec_state_indices_tensor=self._gdn_decode_state_indices[:num_tokens],
            )
        else:
            slots = meta_in["state_indices"]
            qlens = meta_in["query_lens"]
            has_init = meta_in["has_initial_state"]
            is_pref = meta_in["is_prefilling"]
            num_actual = int(meta_in["num_actual_tokens"])
            # Count contiguous leading pure-decode rows (qlen==1, has_initial_state, not first-chunk prefill)
            num_decodes = 0
            for q, hi, ip in zip(qlens, has_init, is_pref, strict=True):
                if q == 1 and hi and (not ip):
                    num_decodes += 1
                else:
                    break
            num_reqs = len(qlens)
            num_prefills = num_reqs - num_decodes
            num_decode_tokens = num_decodes
            num_prefill_tokens = num_actual - num_decode_tokens

            qsl_list = [0]
            acc = 0
            for q in qlens:
                acc += int(q)
                qsl_list.append(acc)
            qsl_cpu = torch.tensor(qsl_list, dtype=torch.int32)
            qsl_gpu = qsl_cpu.to(self.device)
            state_idx_gpu = torch.tensor(slots, dtype=torch.int32, device=self.device)

            chunk_indices = None
            chunk_offsets = None
            prefill_qsl = None
            prefill_state_idx = None
            prefill_has_init = None
            has_init_gpu = None
            nums_dict = None
            batch_ptr = None
            token_chunk_offset_ptr = None
            if num_prefills > 0:
                if num_decodes > 0:
                    prefill_qsl = qsl_gpu[num_decodes:] - num_decode_tokens
                    prefill_qsl_cpu = qsl_cpu[num_decodes:] - num_decode_tokens
                    prefill_state_idx = state_idx_gpu[num_decodes:]
                else:
                    prefill_qsl = qsl_gpu
                    prefill_qsl_cpu = qsl_cpu
                    prefill_state_idx = state_idx_gpu
                chunk_indices = prepare_chunk_indices(prefill_qsl_cpu, FLA_CHUNK_SIZE).to(self.device)
                chunk_offsets = prepare_chunk_offsets(prefill_qsl_cpu, FLA_CHUNK_SIZE).to(self.device)
                has_init_gpu = torch.tensor(has_init, dtype=torch.bool, device=self.device)
                prefill_has_init = has_init_gpu[num_decodes:] if num_decodes > 0 else has_init_gpu
                nums_dict, batch_ptr, token_chunk_offset_ptr = compute_causal_conv1d_metadata(
                    qsl_cpu,
                    device=self.device,
                )
            gdn_meta = GDNAttentionMetadata(
                num_prefills=num_prefills,
                num_prefill_tokens=num_prefill_tokens,
                num_decodes=num_decodes,
                num_decode_tokens=num_decode_tokens,
                num_spec_decodes=0,
                num_spec_decode_tokens=0,
                num_actual_tokens=num_actual,
                has_initial_state=has_init_gpu,
                non_spec_query_start_loc=qsl_gpu,
                non_spec_state_indices_tensor=state_idx_gpu,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
                prefill_query_start_loc=prefill_qsl,
                prefill_state_indices=prefill_state_idx,
                prefill_has_initial_state=prefill_has_init,
                nums_dict=nums_dict,
                batch_ptr=batch_ptr,
                token_chunk_offset_ptr=token_chunk_offset_ptr,
            )
        return {prefix: gdn_meta for prefix in self._gdn_layer_prefixes}

    def execute_connector_driven_step(
        self, *, cancel_requested: Callable[[], bool]
    ) -> bool:
        """Receive one control payload and run the FFN step it describes.

        Blocks in the control plane until Attention rank 0 sends the next
        payload. Warmup and capture payloads go to ``capture_model`` when FFN
        CUDA graphs are enabled; every other payload (eager, replay, or an
        eager fallback for a replay without a captured key) goes to
        ``execute_model``. The step ends with a device synchronize so the
        caller only sees completed work.

        ``cancel_requested`` tells a cancelled receive apart from a broken
        control plane: when the control plane was closed on purpose (the
        caller set its stop flag before closing it) the method returns
        ``False``; any other closed or failed receive raises unchanged, so a
        peer or transport failure is never reported as a clean stop.

        Shared by ``AFDFFNWorker._run_ffn_server_loop`` and the standalone
        FFN service backend, so both drive identical capture, replay and
        synchronization order.
        """
        control_plane = self.connector.control_plane
        if control_plane is None:
            raise NotImplementedError(
                "GPU FFN only supports control-plane-driven connectors; "
                "connectors without a control plane (control_plane is None) "
                "are not supported.",
            )

        try:
            payload = control_plane.recv_dp_metadata_list()
        except AFDControlPlaneClosedError:
            if not cancel_requested():
                raise
            return False
        dp_metadata_list = payload.dp_metadata_list
        is_attn_graph_capturing = payload.is_graph_capturing
        is_warmup = payload.is_warmup
        is_graph_replaying = payload.is_graph_replaying
        gdn_step_meta = payload.gdn_step_meta

        if self.use_cuda_graph and (is_warmup or is_attn_graph_capturing):
            self.capture_model(
                dp_metadata_list=dp_metadata_list,
                is_warmup=is_warmup,
                is_attn_graph_capturing=is_attn_graph_capturing,
                gdn_step_meta=gdn_step_meta,
            )
        else:
            self.execute_model(
                dp_metadata_list=dp_metadata_list,
                is_graph_capturing=is_attn_graph_capturing,
                is_warmup=is_warmup,
                is_graph_replaying=is_graph_replaying,
                gdn_step_meta=gdn_step_meta,
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return True

    def execute_model(
        self,
        scheduler_output: SchedulerOutput | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        *,
        dp_metadata_list: dict[int, DPMetadata | AFDDPMetadata] | None = None,
        is_graph_capturing: bool = False,
        is_warmup: bool = False,
        is_graph_replaying: bool = False,
        gdn_step_meta: dict[str, Any] | None = None,
    ) -> None:
        step_afd_gpu_profiler(self.prof)
        if dp_metadata_list is None:
            raise RuntimeError("GPUFFNModelRunner requires dp_metadata_list")
        graph_key = make_ffn_graph_key(dp_metadata_list)
        cuda_graph_info = self._cuda_graphs.get(graph_key)
        run_mode = graph_run_mode(
            is_warmup=is_warmup,
            is_graph_capturing=is_graph_capturing,
            is_graph_replaying=is_graph_replaying,
            graph_enabled=bool(self.use_cuda_graph),
            graph_exists=cuda_graph_info is not None,
        )
        if run_mode is AFDGraphRunMode.REPLAY:
            if (
                self._is_selective_gdn_on_ffn()
                and gdn_step_meta is not None
                and self._gdn_decode_state_indices is not None
            ):
                slots = gdn_step_meta["state_indices"]
                n = len(slots)
                self._gdn_decode_state_indices[:n].copy_(
                    torch.tensor(slots, dtype=torch.int32),
                    non_blocking=False,
                )
            self._cuda_graphs[graph_key]["graph"].replay()
            return None

        extra_kwargs: dict[str, Any] = (
            {"gdn_step_meta": gdn_step_meta} if self._is_selective_gdn_on_ffn() else {}
        )
        self._ffn_forward(
            dp_metadata_list=dp_metadata_list,
            is_graph_capturing=is_graph_capturing,
            is_warmup=is_warmup,
            is_graph_replaying=is_graph_replaying,
            **extra_kwargs,
        )
        return None

    def _ffn_forward(
        self,
        *,
        dp_metadata_list: dict[int, DPMetadata | AFDDPMetadata],
        is_graph_capturing: bool = False,
        is_warmup: bool = False,
        is_graph_replaying: bool = False,
        update_connector_state: bool = True,
        gdn_step_meta: dict[str, Any] | None = None,
    ) -> torch.Tensor | None:
        if update_connector_state:
            self._update_connector_state(
                dp_metadata_list,
                is_graph_capturing=is_graph_capturing,
                is_warmup=is_warmup,
                is_graph_replaying=is_graph_replaying,
            )
        if self._is_selective_gdn_on_ffn():
            return self._ffn_forward_selective(
                dp_metadata_list=dp_metadata_list,
                is_graph_capturing=is_graph_capturing,
                is_warmup=is_warmup,
                gdn_step_meta=gdn_step_meta,
            )

        model = self.get_model()
        rank_ffn_output = None
        num_layers = max(int(self.num_layers or 0), 1)
        experts_layer_indices = frozenset(
            model.get_experts_layer_indices(),
        )
        layer_indices = (
            tuple(sorted(experts_layer_indices))
            if self.afd_config.compute_gate_on_attention
            else tuple(range(num_layers))
        )
        stage_ids = sorted(int(stage_idx) for stage_idx in dp_metadata_list) or [0]
        ffn_dp_metadata_list = {
            stage_idx: self._make_ffn_dp_metadata(dp_metadata_list[stage_idx])
            for stage_idx in stage_ids
        }
        # The wire slot carries one payload: either token ids or Attention-side
        # routing. Routing wins when the model declares it, because a sync
        # gate-on-Attention model does not need ids on the FFN side at all.
        recv_routing = model.afd_requires_attention_routing
        recv_input_ids = False if recv_routing else model.afd_requires_input_ids
        with _ffn_forward_context(self.vllm_config) as forward_context:
            for layer_idx in layer_indices:
                uses_remote_experts = layer_idx in experts_layer_indices
                routing_spec = (
                    model.get_experts_routing_spec(layer_idx)
                    if uses_remote_experts and self.afd_config.compute_gate_on_attention
                    else None
                )
                for stage_idx in stage_ids:
                    recv_kwargs: dict[str, Any] = {}
                    if routing_spec is not None:
                        recv_kwargs["routing_spec"] = routing_spec
                    if recv_routing:
                        recv_kwargs["recv_routing"] = True
                    elif recv_input_ids:
                        recv_kwargs["recv_input_ids"] = True
                    payload = self.connector.recv_attn_output(
                        ubatch_idx=stage_idx,
                        **recv_kwargs,
                    )
                    hidden_states = payload.hidden_states
                    context = payload.context
                    metadata = context.metadata
                    metadata.layer_idx = layer_idx
                    metadata.stage_idx = stage_idx
                    if forward_context is not None:
                        forward_context.dp_metadata = ffn_dp_metadata_list[
                            metadata.stage_idx
                        ]
                        forward_context.additional_kwargs["afd_metadata"] = metadata
                        _set_moe_layer_index(forward_context, layer_idx)
                    if (
                        uses_remote_experts
                        and self.afd_config.compute_gate_on_attention
                    ):
                        router_logits = payload.router_logits
                        assert router_logits is not None
                        rank_ffn_output = model.compute_experts_output(
                            hidden_states,
                            layer_idx,
                            router_logits,
                        )
                    else:
                        rank_ffn_output = self._execute_eager_mode(
                            hidden_states,
                            layer_idx,
                            input_ids=payload.input_ids,
                        )
                    self.connector.send_ffn_output(rank_ffn_output, context)
        return rank_ffn_output

    def _ffn_forward_selective(
        self,
        *,
        dp_metadata_list: dict[int, DPMetadata | AFDDPMetadata],
        is_graph_capturing: bool = False,
        is_warmup: bool = False,
        gdn_step_meta: dict[str, Any] | None = None,
    ) -> torch.Tensor | None:
        """1:3 selective hybrid FFN forward: run 3x GDN + all MoE locally, exchange only at Full Attention layers."""
        model = self.get_model()
        inner = model.afd_inner_model()
        stage_idx = 0
        ffn_dp_meta = self._make_ffn_dp_metadata(dp_metadata_list[stage_idx])
        num_tokens = int(dp_metadata_list[stage_idx].num_tokens_across_dp_cpu[0].item())
        gdn_attn_meta = self._build_selective_gdn_attn_metadata(
            gdn_step_meta,
            num_tokens,
            is_graph_capturing=is_graph_capturing,
            is_warmup=is_warmup,
        )
        with set_forward_context(attn_metadata=gdn_attn_meta, vllm_config=self.vllm_config):
            forward_context = get_forward_context()
            forward_context.dp_metadata = ffn_dp_meta
            # Exchange 0: Receive initial embeddings from Attention GPU.
            payload = self.connector.recv_attn_output(ubatch_idx=stage_idx)
            # Clone so residual stream never aliases connector's static recv buffer during CUDA Graph.
            hidden_states = payload.hidden_states.clone()
            residual: torch.Tensor | None = None
            ctx = payload.context
            forward_context.additional_kwargs["afd_metadata"] = ctx.metadata

            for layer_idx in range(inner.start_layer, inner.end_layer):
                layer = inner.layers[layer_idx]
                ctx.metadata.layer_idx = layer_idx
                ctx.metadata.stage_idx = stage_idx
                _set_moe_layer_index(forward_context, layer_idx)
                if layer.layer_type == "linear_attention":
                    hidden_states, residual = layer.run_local_gdn_and_moe(
                        hidden_states,
                        residual,
                    )
                else:
                    # Full-Attention boundary: pre-norm on FFN, send to Attention, receive attn_out, run post-norm + MoE.
                    normed_h, saved_residual = layer.run_full_pre_norm(
                        hidden_states,
                        residual,
                    )
                    self.connector.send_ffn_output(normed_h, ctx)
                    payload = self.connector.recv_attn_output(ubatch_idx=stage_idx)
                    ctx = payload.context
                    ctx.metadata.layer_idx = layer_idx
                    ctx.metadata.stage_idx = stage_idx
                    forward_context.additional_kwargs["afd_metadata"] = ctx.metadata
                    _set_moe_layer_index(forward_context, layer_idx)
                    hidden_states, residual = layer.run_full_post_and_moe(
                        payload.hidden_states,
                        saved_residual,
                    )

            # Final residual fold before returning to Attention GPU's final norm + lm_head.
            final_hidden = hidden_states + residual if residual is not None else hidden_states
            self.connector.send_ffn_output(final_hidden, ctx)
            return final_hidden

    def _update_connector_state(
        self,
        dp_metadata_list: dict[int, DPMetadata | AFDDPMetadata],
        *,
        is_graph_capturing: bool,
        is_warmup: bool,
        is_graph_replaying: bool,
    ) -> None:
        cast(
            AFDControlPlane, self.connector.control_plane
        ).update_state_from_dp_metadata(
            _make_dp_metadata_payload(
                dp_metadata_list,
                is_graph_capturing=is_graph_capturing,
                is_warmup=is_warmup,
                is_graph_replaying=is_graph_replaying,
            ),
        )

    def _execute_eager_mode(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        model = self.get_model()
        if input_ids is None:
            return model.compute_ffn_output(hidden_states, layer_idx)
        return model.compute_ffn_output(
            hidden_states,
            layer_idx,
            input_ids=input_ids,
        )

    def _make_ffn_dp_metadata(
        self,
        dp_metadata: DPMetadata | AFDDPMetadata,
    ) -> AFDDPMetadata:
        attention_counts = tuple(
            int(count) for count in dp_metadata.num_tokens_across_dp_cpu
        )
        ffn_counts = aggregate_ffn_token_counts(
            attention_counts,
            attention_size=int(self.connector.attn_size),
            ffn_size=int(self.connector.ffn_size),
        )
        dp_counts = project_ffn_token_counts_to_dp(
            ffn_counts,
            dp_size=int(self.vllm_config.parallel_config.data_parallel_size),
        )
        return AFDDPMetadata(num_tokens_across_dp_cpu=dp_counts)

    def update_config(self, overrides: dict[str, Any]) -> None:
        for config_name, config_overrides in overrides.items():
            config = getattr(self, config_name)
            updated_config = update_vllm_config(config, config_overrides)
            setattr(self, config_name, updated_config)

    def reload_weights(self) -> None:
        if self.model is None:
            raise RuntimeError("Cannot reload weights before model is loaded")
        self.load_model()

    def _dummy_run(
        self,
        cudagraph_runtime_mode: CUDAGraphMode,
        dp_metadata_list: dict[int, DPMetadata | AFDDPMetadata],
        is_attn_graph_capturing: bool,
        gdn_step_meta: dict[str, Any] | None = None,
    ) -> None:
        mode_name = getattr(cudagraph_runtime_mode, "name", str(cudagraph_runtime_mode))
        if mode_name.endswith(".FULL"):
            mode_name = "FULL"

        if mode_name == "FULL":
            if self._graph_memory_pool is None:
                self._graph_memory_pool = torch.cuda.graph_pool_handle()
            graph_key = make_ffn_graph_key(dp_metadata_list)
            cudagraph = torch.cuda.CUDAGraph()
            # DP metadata receive/update is a control-plane side effect and must
            # complete before CUDA graph capture starts.
            cast(
                AFDControlPlane, self.connector.control_plane
            ).update_state_from_dp_metadata(
                _make_dp_metadata_payload(
                    dp_metadata_list,
                    is_graph_capturing=is_attn_graph_capturing,
                ),
            )
            if self._is_selective_gdn_on_ffn() and self._gdn_decode_state_indices is not None:
                # Populate static decode slot buffer BEFORE entering CUDA graph capture (no H2D copy inside capture!).
                num_tok = int(dp_metadata_list[0].num_tokens_across_dp_cpu[0].item())
                pad_base = int(self.vllm_config.scheduler_config.max_num_seqs) + 1
                slots = (gdn_step_meta["state_indices"][:num_tok] if gdn_step_meta else [pad_base + k for k in range(num_tok)])
                self._gdn_decode_state_indices[:num_tok].copy_(torch.tensor(slots, dtype=torch.int32), non_blocking=False)
            extra_kwargs: dict[str, Any] = (
                {"gdn_step_meta": gdn_step_meta}
                if self._is_selective_gdn_on_ffn()
                else {}
            )
            with torch.cuda.graph(cudagraph, pool=self._graph_memory_pool):
                output = self._ffn_forward(
                    dp_metadata_list=dp_metadata_list,
                    is_graph_capturing=is_attn_graph_capturing,
                    update_connector_state=False,
                    **extra_kwargs,
                )
            self._cuda_graphs[graph_key] = {
                "graph": cudagraph,
                "input_hidden_states": output,
                "output": output,
            }
        else:
            extra_kwargs = (
                {"gdn_step_meta": gdn_step_meta}
                if self._is_selective_gdn_on_ffn()
                else {}
            )
            self._ffn_forward(
                dp_metadata_list=dp_metadata_list,
                is_graph_capturing=is_attn_graph_capturing,
                **extra_kwargs,
            )

    def capture_model(
        self,
        dp_metadata_list: dict[int, DPMetadata | AFDDPMetadata] | None = None,
        is_warmup: bool = False,
        is_attn_graph_capturing: bool = True,
        gdn_step_meta: dict[str, Any] | None = None,
    ) -> int:
        if not self.use_cuda_graph:
            return 0
        if dp_metadata_list is None:
            raise RuntimeError("GPUFFNModelRunner.capture_model requires metadata")

        start_free_gpu_memory = torch.cuda.mem_get_info()[0]
        if self._graph_memory_pool is None:
            self._graph_memory_pool = torch.cuda.graph_pool_handle()

        with graph_capture(device=self.device):
            if is_warmup:
                cast(
                    AFDControlPlane, self.connector.control_plane
                ).update_state_from_dp_metadata(
                    _make_dp_metadata_payload(
                        dp_metadata_list,
                        is_graph_capturing=False,
                        is_warmup=True,
                    ),
                )
                extra_kwargs: dict[str, Any] = (
                    {"gdn_step_meta": gdn_step_meta}
                    if self._is_selective_gdn_on_ffn()
                    else {}
                )
                self._ffn_forward(
                    dp_metadata_list=dp_metadata_list,
                    is_graph_capturing=False,
                    is_warmup=True,
                    update_connector_state=False,
                    **extra_kwargs,
                )
            else:
                self._dummy_run(
                    cudagraph_runtime_mode=CUDAGraphMode.FULL,
                    dp_metadata_list=dp_metadata_list,
                    is_attn_graph_capturing=is_attn_graph_capturing,
                    gdn_step_meta=gdn_step_meta,
                )

        end_free_gpu_memory = torch.cuda.mem_get_info()[0]
        cuda_graph_size = start_free_gpu_memory - end_free_gpu_memory
        return int(cuda_graph_size)

    def sample_tokens(self, grammar_output: Any = None) -> Any:
        raise RuntimeError("FFN runners do not sample tokens")

    def add_lora(self, lora_request: Any) -> bool:
        return False

    def remove_lora(self, lora_id: int) -> bool:
        return False

    def pin_lora(self, lora_id: int) -> bool:
        return False

    def list_loras(self) -> set[int]:
        return set()

    def reset_lora_state(self) -> None:
        """Keep the native weight-update hook; FFN owns no LoRA state."""

    @property
    def lora_config(self) -> None:
        return None

    @property
    def is_pooling_model(self) -> bool:
        return False

    def get_supported_tasks(self) -> tuple[Any, ...]:
        return ()

    # Patch reason: the FFN runner owns GPUModelRunner-equivalent CUDA state
    # without inheriting GPUModelRunner's shutdown implementation.
    # Patch functionality: mirror the pinned native GPU resource cleanup (the
    # portable subset; the FFN runner owns no KV caches or attention groups)
    # and then close AFD-owned profiler and connector resources.
    # Signature: matches GPUModelRunner.shutdown; no added parameters.
    # Upstream: vLLM v0.34.0, vllm/v1/worker/gpu/model_runner.py
    # Commit: 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
    def shutdown(self) -> None:
        # ### PATCH START: release native-equivalent and AFD-owned GPU state.
        stop_afd_gpu_profiler(self.prof)
        try:
            for graph_info in self._cuda_graphs.values():
                graph_info["graph"].reset()
            self._cuda_graphs.clear()
            self._graph_memory_pool = None
            self.vllm_config.compilation_config.static_forward_context.clear()
            self.model = None
            _ROPE_DICT.clear()
            reset_workspace_manager()
        finally:
            self.connector.close()
        # ### PATCH END: release native-equivalent and AFD-owned GPU state.


def _resolve_world_ranks() -> tuple[int, int]:
    group = get_world_group()
    return int(group.rank), int(group.local_rank)


@contextmanager
def _ffn_forward_context(vllm_config: VllmConfig):
    with set_forward_context(attn_metadata=None, vllm_config=vllm_config):
        yield get_forward_context()


def _make_dp_metadata_payload(
    dp_metadata_list: dict[int, DPMetadata | AFDDPMetadata],
    *,
    is_graph_capturing: bool = False,
    is_warmup: bool = False,
    is_graph_replaying: bool = False,
) -> AFDControlPayload:
    return AFDControlPayload(
        dp_metadata_list=dp_metadata_list,
        is_graph_capturing=is_graph_capturing,
        is_warmup=is_warmup,
        is_graph_replaying=is_graph_replaying,
    )


__all__ = ["GPUFFNModelRunner"]
