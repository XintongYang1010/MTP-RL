# Copyright (c) 2025. RL-aware MTP (Multi-Token Prediction) for slime.
# Subclasses Megatron GPTModel to support MTP CE+KL or PG-only training.

from collections import OrderedDict
import logging

import torch
import torch.nn.functional as F
from megatron.core import parallel_state
from megatron.core.config_logger import has_config_logger_enabled, log_config_to_disk
from megatron.core.tensor_parallel import gather_from_sequence_parallel_region
from megatron.core.transformer.multi_token_prediction import (
    MTPLossAutoScaler,
    MTPLossLoggingHelper,
    roll_tensor,
)
from megatron.core.models.gpt import GPTModel

logger = logging.getLogger(__name__)


class GPTModelMtpRL(GPTModel):
    """GPTModel with RL-aware MTP.

    When mtp_kwargs contains 'mtp_advantages', uses RL-specific MTP loss:
    - "ce_kl" mode: CE loss + KL divergence against detached target logits
    - "pg_only" mode: policy-gradient style token objective using mtp_advantages

    When mtp_advantages is absent (e.g. SFT), falls back to standard CE-only MTP.
    """

    def _align_like(self, x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if x.shape == ref.shape:
            return x
        if x.dim() == 2 and ref.dim() == 2 and x.shape[::-1] == ref.shape:
            return x.transpose(0, 1).contiguous()
        raise RuntimeError(
            f"Cannot align tensor shape {tuple(x.shape)} to reference shape {tuple(ref.shape)}"
        )

    def _roll_n(self, tensor, num_rolls, packed_seq_params=None, shift=-1):
        if tensor is None:
            return None

        rolled = tensor
        for _ in range(num_rolls):
            if packed_seq_params is not None and shift == 1:
                rolled = self._roll_packed_seq_right_one(rolled, packed_seq_params)
            else:
                rolled, _ = roll_tensor(
                    rolled,
                    shifts=shift,
                    dims=-1,
                    cp_group=self.cp_group,
                    packed_seq_params=packed_seq_params,
                )
        return rolled

    def _roll_packed_seq_right_one(self, tensor, packed_seq_params):
        """Right-shift each packed sequence independently by one token."""
        cp_size = self.cp_group.size() if self.cp_group is not None else 1
        if cp_size != 1:
            raise RuntimeError(
                "Step-mismatch fixing with packed sequences currently requires "
                "context_parallel_size == 1 when preparing next-step token ids."
            )

        cu_seqlens = packed_seq_params.cu_seqlens_q
        if cu_seqlens is None:
            raise RuntimeError("Packed sequence parameters must provide cu_seqlens_q.")

        rolled_tensor = tensor.clone()
        cu_seqlens_list = cu_seqlens.detach().cpu().tolist()
        for i in range(len(cu_seqlens_list) - 1):
            start_idx = cu_seqlens_list[i]
            end_idx = cu_seqlens_list[i + 1]
            if end_idx <= start_idx:
                continue
            seq_slice = tensor[..., start_idx:end_idx]
            rolled_seq = torch.roll(seq_slice, shifts=1, dims=-1)
            rolled_seq[..., :1] = 0
            rolled_tensor[..., start_idx:end_idx] = rolled_seq

        return rolled_tensor

    def _run_step_mismatch_fixed_mtp(
        self,
        hidden_states,
        input_ids,
        position_ids,
        attention_mask,
        inference_params,
        rotary_pos_emb,
        rotary_pos_cos,
        rotary_pos_sin,
        packed_seq_params,
        sequence_len_offset,
        embedding,
        output_layer,
        output_weight,
        runtime_gather_output,
        extra_block_kwargs,
        num_prediction_steps,
    ):
        """Unroll MTP across speculative steps while preserving layer-wise logic."""
        current_hidden_states = hidden_states

        for step_idx in range(num_prediction_steps):
            step_hidden_states = self.mtp(
                input_ids=input_ids,
                position_ids=position_ids,
                hidden_states=current_hidden_states,
                attention_mask=attention_mask,
                inference_params=inference_params,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                embedding=embedding,
                output_layer=output_layer,
                output_weight=output_weight,
                runtime_gather_output=runtime_gather_output,
                input_mode="teacher_forced",
                **(extra_block_kwargs or {}),
            )

            step_hidden_states_list = list(torch.chunk(step_hidden_states, 1 + self.config.mtp_num_layers, dim=0))
            step_base_hidden = step_hidden_states_list[0]
            step_layer_hidden_states = step_hidden_states_list[1:]
            if not step_layer_hidden_states:
                raise RuntimeError("Step-mismatch-fix MTP requires mtp_num_layers >= 1")

            for layer_idx, layer_hidden_states in enumerate(step_layer_hidden_states):
                yield {
                    "hidden_states": layer_hidden_states,
                    "reference_hidden_states": step_base_hidden,
                    "absolute_offset": step_idx + layer_idx + 2,
                    "tracker_idx": step_idx * self.config.mtp_num_layers + layer_idx,
                    "step_idx": step_idx,
                    "layer_idx": layer_idx,
                }

            current_hidden_states = step_layer_hidden_states[0]
            next_step_logits, _ = output_layer(
                current_hidden_states,
                weight=output_weight,
                runtime_gather_output=True,
            )
            predicted_token_ids = torch.argmax(next_step_logits.float(), dim=-1).transpose(0, 1).contiguous()
            input_ids = self._roll_n(
                predicted_token_ids,
                1,
                packed_seq_params=packed_seq_params,
                shift=1,
            )
            position_ids = self._roll_n(position_ids, 1, packed_seq_params=packed_seq_params)

    def _postprocess(
        self,
        hidden_states,
        input_ids,
        position_ids,
        labels,
        rotary_pos_emb,
        rotary_pos_cos,
        rotary_pos_sin,
        mtp_in_postprocess=None,
        loss_mask=None,
        decoder_input=None,
        attention_mask=None,
        inference_params=None,
        packed_seq_params=None,
        sequence_len_offset=None,
        runtime_gather_output=None,
        extra_block_kwargs=None,
        inference_context=None,
        mtp_kwargs=None,
    ):
        if mtp_kwargs is None:
            mtp_kwargs = {}

        in_inference_mode = inference_context is not None and not self.training
        if in_inference_mode:
            assert runtime_gather_output, "Inference must always gather TP logits"

        output_weight = None
        if self.share_embeddings_and_output_weights:
            output_weight = self.shared_embedding_or_output_weight()

        mtp_input_mode = mtp_kwargs.get("mtp_input_mode", "teacher_forced")
        enable_step_mismatch_fix = bool(
            mtp_kwargs.get("mtp_fix_step_mismatch", False) or mtp_input_mode == "self_fed"
        )
        requested_step_mismatch_steps = max(
            1,
            int(
                mtp_kwargs.get(
                    "mtp_step_mismatch_num_steps",
                    mtp_kwargs.get("mtp_self_fed_num_steps", self.config.mtp_num_layers or 1),
                )
            ),
        )
        mtp_outputs = None
        if mtp_in_postprocess and mtp_kwargs.get('mtp_labels', None) is not None:
            if enable_step_mismatch_fix:
                mtp_outputs = list(
                    self._run_step_mismatch_fixed_mtp(
                        hidden_states=hidden_states,
                        input_ids=input_ids,
                        position_ids=position_ids,
                        attention_mask=attention_mask,
                        inference_params=inference_params,
                        rotary_pos_emb=rotary_pos_emb,
                        rotary_pos_cos=rotary_pos_cos,
                        rotary_pos_sin=rotary_pos_sin,
                        packed_seq_params=packed_seq_params,
                        sequence_len_offset=sequence_len_offset,
                        embedding=self.embedding,
                        output_layer=self.output_layer,
                        output_weight=output_weight,
                        runtime_gather_output=runtime_gather_output,
                        extra_block_kwargs=extra_block_kwargs,
                        num_prediction_steps=requested_step_mismatch_steps,
                    )
                )
            else:
                hidden_states = self.mtp(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    inference_params=inference_params,
                    rotary_pos_emb=rotary_pos_emb,
                    rotary_pos_cos=rotary_pos_cos,
                    rotary_pos_sin=rotary_pos_sin,
                    packed_seq_params=packed_seq_params,
                    sequence_len_offset=sequence_len_offset,
                    embedding=self.embedding,
                    output_layer=self.output_layer,
                    output_weight=output_weight,
                    runtime_gather_output=runtime_gather_output,
                    input_mode="teacher_forced",
                    **(extra_block_kwargs or {}),
                )

        if not self.post_process:
            return hidden_states
        sequence_parallel_override = False
        use_rl_mtp = (
            self.config.mtp_num_layers
            and mtp_kwargs.get('mtp_labels') is not None
            and 'mtp_advantages' in mtp_kwargs
            and mtp_kwargs['mtp_advantages'] is not None
        )

        if self.config.mtp_num_layers and mtp_kwargs.get('mtp_labels', None) is not None:
            mtp_labels = mtp_kwargs['mtp_labels'].clone()
            mtp_labels, _ = roll_tensor(
                mtp_labels, shifts=-1, dims=-1,
                cp_group=self.cp_group,
                packed_seq_params=packed_seq_params,
            )

            hidden_states_list = None
            if mtp_outputs is None:
                hidden_states_list = torch.chunk(hidden_states, 1 + self.config.mtp_num_layers, dim=0)
                hidden_states = hidden_states_list[0]

            if loss_mask is None:
                loss_mask = torch.ones_like(mtp_labels, dtype=torch.float32)
            else:
                loss_mask = loss_mask.to(mtp_labels.device, dtype=torch.float32)
                loss_mask, _ = roll_tensor(
                    loss_mask, shifts=-1, dims=-1,
                    cp_group=self.cp_group,
                    packed_seq_params=packed_seq_params,
                )

            mtp_token_mask = mtp_kwargs.get("mtp_token_mask", None)
            if mtp_token_mask is None:
                mtp_token_mask = loss_mask.clone()
            else:
                mtp_token_mask = mtp_token_mask.to(mtp_labels.device, dtype=torch.float32)
                mtp_token_mask, _ = roll_tensor(
                    mtp_token_mask, shifts=-1, dims=-1,
                    cp_group=self.cp_group,
                    packed_seq_params=packed_seq_params,
                )

            mtp_advantages = mtp_kwargs.get("mtp_advantages", None)
            if mtp_advantages is not None and isinstance(mtp_advantages, (list, tuple)):
                mtp_advantages = torch.cat(mtp_advantages, dim=0)
            if mtp_advantages is not None:
                mtp_advantages = mtp_advantages.to(mtp_labels.device, dtype=torch.float32)
                mtp_advantages, _ = roll_tensor(
                    mtp_advantages, shifts=-1, dims=-1,
                    cp_group=self.cp_group,
                    packed_seq_params=packed_seq_params,
                )
            assert mtp_token_mask.shape == mtp_labels.shape, (
                f"mtp_token_mask shape {mtp_token_mask.shape} != mtp_labels shape {mtp_labels.shape}"
            )
            if loss_mask is not None:
                assert torch.all(mtp_token_mask <= loss_mask), (
                    "mtp_token_mask must be a subset of loss_mask"
                )
            if mtp_advantages is not None:
                assert mtp_advantages.shape == mtp_labels.shape, (
                    f"mtp_advantages shape {mtp_advantages.shape} != mtp_labels shape {mtp_labels.shape}"
                )

            original_mtp_labels = mtp_labels
            original_mtp_token_mask = mtp_token_mask
            original_mtp_advantages = mtp_advantages

            if mtp_outputs is not None:
                num_mtp_outputs = len(mtp_outputs)
                for mtp_output in mtp_outputs:
                    absolute_offset = mtp_output["absolute_offset"]
                    mtp_labels = self._roll_n(
                        original_mtp_labels,
                        absolute_offset,
                        packed_seq_params=packed_seq_params,
                    )
                    mtp_token_mask = self._roll_n(
                        original_mtp_token_mask,
                        absolute_offset,
                        packed_seq_params=packed_seq_params,
                    )
                    mtp_advantages = self._roll_n(
                        original_mtp_advantages,
                        absolute_offset,
                        packed_seq_params=packed_seq_params,
                    )

                    mtp_num_tokens = mtp_token_mask.sum().clamp_min(1.0)
                    mtp_logits, _ = self.output_layer(
                        mtp_output["hidden_states"],
                        weight=output_weight,
                        runtime_gather_output=runtime_gather_output,
                    )
                    mtp_loss_mode = mtp_kwargs.get("mtp_loss_mode", "ce_kl")

                    if use_rl_mtp:
                        if mtp_loss_mode == "pg_only":
                            mtp_neg_log_probs = self.compute_language_model_loss(mtp_labels, mtp_logits)
                            aligned_mask = self._align_like(mtp_token_mask, mtp_neg_log_probs).to(
                                dtype=mtp_neg_log_probs.dtype
                            )
                            if mtp_advantages is None:
                                adv = torch.zeros_like(mtp_neg_log_probs)
                            else:
                                adv = self._align_like(mtp_advantages, mtp_neg_log_probs).to(
                                    dtype=mtp_neg_log_probs.dtype
                                ).detach()
                            mtp_pg_coef = float(mtp_kwargs.get("mtp_pg_coef", 1.0))
                            combined_mtp_loss = mtp_pg_coef * adv * mtp_neg_log_probs
                            combined_mtp_loss = aligned_mask * combined_mtp_loss.to(aligned_mask.dtype)

                            if mtp_kwargs.get("mtp_pg_debug_log", False):
                                step_id = int(mtp_kwargs.get("step_id", 0))
                                interval = max(1, int(mtp_kwargs.get("mtp_pg_debug_log_interval", 1)))
                                if step_id % interval == 0:
                                    token_count = aligned_mask.sum().clamp_min(1.0)
                                    adv_mean = (adv * aligned_mask).sum() / token_count
                                    neglogp_mean = (mtp_neg_log_probs * aligned_mask).sum() / token_count
                                    pg_loss_mean = (combined_mtp_loss * aligned_mask).sum() / token_count
                                    if (
                                        parallel_state.get_data_parallel_rank(with_context_parallel=True) == 0
                                        and parallel_state.get_tensor_model_parallel_rank() == 0
                                    ):
                                        logger.info(
                                            "[MTP_PG_DEBUG] rollout_id=%s step_id=%s step=%s layer=%s offset=%s "
                                            "token_count=%.1f adv_mean=%.6f neglogp_mean=%.6f pg_loss_mean=%.6f",
                                            mtp_kwargs.get("rollout_id", -1),
                                            step_id,
                                            mtp_output["step_idx"],
                                            mtp_output["layer_idx"],
                                            absolute_offset,
                                            token_count.item(),
                                            adv_mean.item(),
                                            neglogp_mean.item(),
                                            pg_loss_mean.item(),
                                        )
                        else:
                            mtp_ce = self.compute_language_model_loss(mtp_labels, mtp_logits)
                            mtp_ce = torch.clamp(mtp_ce, min=0.0, max=50.0)

                            mtp_ce_coef = float(mtp_kwargs.get("mtp_ce_coef", 1.0))
                            mtp_kl_coef = float(mtp_kwargs.get("mtp_kl_coef", 0.0))
                            mtp_tvd_coef = float(mtp_kwargs.get("mtp_tvd_coef", 0.0))

                            if mtp_advantages is not None:
                                adv_gate = (mtp_advantages > 0).to(mtp_ce.dtype)
                            else:
                                adv_gate = torch.ones_like(mtp_token_mask, dtype=mtp_ce.dtype)

                            active_mtp_mask = mtp_token_mask.to(mtp_ce.dtype) * adv_gate
                            active_mtp_mask = self._align_like(active_mtp_mask, mtp_ce)
                            mtp_num_tokens = active_mtp_mask.sum().clamp_min(1.0)
                            mtp_ce = active_mtp_mask * mtp_ce

                            kl_mtp = torch.zeros_like(mtp_ce)
                            tvd_mtp = torch.zeros_like(mtp_ce)

                            if mtp_kl_coef != 0.0 or mtp_tvd_coef != 0.0:
                                ref_logits, _ = self.output_layer(
                                    mtp_output["reference_hidden_states"].detach(),
                                    weight=output_weight,
                                    runtime_gather_output=runtime_gather_output,
                                )

                                logit_clamp = 50.0
                                eps, T = 1e-6, 1.0
                                mtp_logits_f = mtp_logits.float().clamp(-logit_clamp, logit_clamp)
                                ref_logits_f = ref_logits.float().clamp(-logit_clamp, logit_clamp)

                                p_ref = torch.softmax(ref_logits_f / T, dim=-1).clamp(min=eps)
                                p_mtp = torch.softmax(mtp_logits_f / T, dim=-1).clamp(min=eps)

                                if mtp_kl_coef != 0.0:
                                    log_p_mtp = torch.log_softmax(mtp_logits_f / T, dim=-1)
                                    kl_mtp = F.kl_div(log_p_mtp, p_ref, reduction='none').mean(dim=-1) * (T ** 2)
                                    kl_mtp = torch.clamp(kl_mtp, min=0.0, max=10.0).to(mtp_ce.dtype)
                                    kl_mtp = self._align_like(kl_mtp, mtp_ce)
                                    kl_mtp = active_mtp_mask * kl_mtp

                                if mtp_tvd_coef != 0.0:
                                    tvd_mtp = 0.5 * torch.abs(p_ref - p_mtp).sum(dim=-1)
                                    tvd_mtp = torch.clamp(tvd_mtp, min=0.0, max=1.0).to(mtp_ce.dtype)
                                    mtp_tvd_loss_type = mtp_kwargs.get("mtp_tvd_loss_type", "raw")
                                    if mtp_tvd_loss_type == "neg_log_1m":
                                        tvd_mtp = -torch.log1p(-tvd_mtp.clamp(max=1.0 - 1e-6))
                                    elif mtp_tvd_loss_type != "raw":
                                        raise ValueError(f"Unsupported mtp_tvd_loss_type: {mtp_tvd_loss_type}")
                                    tvd_mtp = self._align_like(tvd_mtp, mtp_ce)
                                    tvd_mtp = active_mtp_mask * tvd_mtp

                            assert kl_mtp.shape == mtp_ce.shape, (
                                f"MTP KL loss shape {tuple(kl_mtp.shape)} must match CE shape {tuple(mtp_ce.shape)}"
                            )
                            assert tvd_mtp.shape == mtp_ce.shape, (
                                f"MTP TVD loss shape {tuple(tvd_mtp.shape)} must match CE shape {tuple(mtp_ce.shape)}"
                            )

                            combined_mtp_loss = (
                                mtp_ce_coef * mtp_ce
                                + mtp_kl_coef * kl_mtp
                                + mtp_tvd_coef * tvd_mtp
                            )
                            assert combined_mtp_loss.shape == mtp_ce.shape, (
                                "Combined MTP loss shape "
                                f"{tuple(combined_mtp_loss.shape)} must match CE shape {tuple(mtp_ce.shape)}"
                            )
                            combined_mtp_loss = torch.where(
                                torch.isfinite(combined_mtp_loss),
                                combined_mtp_loss,
                                torch.zeros_like(combined_mtp_loss),
                            )
                    else:
                        mtp_ce = self.compute_output_layer_and_language_model_loss(
                            mtp_output["hidden_states"],
                            labels=mtp_labels,
                            weight=self.shared_embedding_or_output_weight(),
                            sequence_parallel_enabled=self.output_layer.sequence_parallel,
                            column_parallel_linear=self.output_layer,
                            col_linear_kwargs={
                                'weight': output_weight.detach() if output_weight else None,
                                'runtime_gather_output': runtime_gather_output,
                            },
                        )
                        combined_mtp_loss = mtp_token_mask * mtp_ce

                    if self.training:
                        MTPLossLoggingHelper.save_loss_to_tracker(
                            torch.sum(combined_mtp_loss) / mtp_num_tokens,
                            mtp_output["tracker_idx"],
                            num_mtp_outputs,
                            avg_group=parallel_state.get_data_parallel_group(
                                with_context_parallel=True
                            ),
                        )

                    mtp_loss_scale = self.config.mtp_loss_scaling_factor / num_mtp_outputs
                    if self.config.calculate_per_token_loss:
                        hidden_states = MTPLossAutoScaler.apply(
                            hidden_states, mtp_loss_scale * combined_mtp_loss
                        )
                    else:
                        hidden_states = MTPLossAutoScaler.apply(
                            hidden_states, mtp_loss_scale * combined_mtp_loss / mtp_num_tokens
                        )
            else:
                for mtp_layer_number in range(self.config.mtp_num_layers):
                    mtp_labels, _ = roll_tensor(
                        mtp_labels, shifts=-1, dims=-1,
                        cp_group=self.cp_group,
                        packed_seq_params=packed_seq_params,
                    )
                    loss_mask, _ = roll_tensor(
                        loss_mask, shifts=-1, dims=-1,
                        cp_group=self.cp_group,
                        packed_seq_params=packed_seq_params,
                    )
                    mtp_token_mask, _ = roll_tensor(
                        mtp_token_mask, shifts=-1, dims=-1,
                        cp_group=self.cp_group,
                        packed_seq_params=packed_seq_params,
                    )
                    if mtp_advantages is not None:
                        mtp_advantages, _ = roll_tensor(
                            mtp_advantages, shifts=-1, dims=-1,
                            cp_group=self.cp_group,
                            packed_seq_params=packed_seq_params,
                        )

                    # Default denominator for branches that do not use adv>0 gating.
                    mtp_num_tokens = mtp_token_mask.sum().clamp_min(1.0)

                    if use_rl_mtp:
                        mtp_logits, _ = self.output_layer(
                            hidden_states_list[mtp_layer_number + 1],
                            weight=output_weight,
                            runtime_gather_output=runtime_gather_output,
                        )
                        mtp_loss_mode = mtp_kwargs.get("mtp_loss_mode", "ce_kl")
                        if mtp_loss_mode == "pg_only":
                            mtp_neg_log_probs = self.compute_language_model_loss(mtp_labels, mtp_logits)
                            aligned_mask = self._align_like(mtp_token_mask, mtp_neg_log_probs).to(
                                dtype=mtp_neg_log_probs.dtype
                            )
                            if mtp_advantages is None:
                                adv = torch.zeros_like(mtp_neg_log_probs)
                            else:
                                adv = self._align_like(mtp_advantages, mtp_neg_log_probs).to(
                                    dtype=mtp_neg_log_probs.dtype
                                ).detach()
                            mtp_pg_coef = float(mtp_kwargs.get("mtp_pg_coef", 1.0))
                            combined_mtp_loss = mtp_pg_coef * adv * mtp_neg_log_probs
                            combined_mtp_loss = aligned_mask * combined_mtp_loss.to(aligned_mask.dtype)

                            if mtp_kwargs.get("mtp_pg_debug_log", False):
                                step_id = int(mtp_kwargs.get("step_id", 0))
                                interval = max(1, int(mtp_kwargs.get("mtp_pg_debug_log_interval", 1)))
                                if step_id % interval == 0:
                                    token_count = aligned_mask.sum().clamp_min(1.0)
                                    adv_mean = (adv * aligned_mask).sum() / token_count
                                    neglogp_mean = (mtp_neg_log_probs * aligned_mask).sum() / token_count
                                    pg_loss_mean = (combined_mtp_loss * aligned_mask).sum() / token_count
                                    if (
                                        parallel_state.get_data_parallel_rank(with_context_parallel=True) == 0
                                        and parallel_state.get_tensor_model_parallel_rank() == 0
                                    ):
                                        logger.info(
                                            "[MTP_PG_DEBUG] rollout_id=%s step_id=%s layer=%s "
                                            "token_count=%.1f adv_mean=%.6f neglogp_mean=%.6f pg_loss_mean=%.6f",
                                            mtp_kwargs.get("rollout_id", -1),
                                            step_id,
                                            mtp_layer_number,
                                            token_count.item(),
                                            adv_mean.item(),
                                            neglogp_mean.item(),
                                            pg_loss_mean.item(),
                                        )
                        else:
                            mtp_ce = self.compute_language_model_loss(mtp_labels, mtp_logits)
                            mtp_ce = torch.clamp(mtp_ce, min=0.0, max=50.0)

                            mtp_ce_coef = float(mtp_kwargs.get("mtp_ce_coef", 1.0))
                            mtp_kl_coef = float(mtp_kwargs.get("mtp_kl_coef", 0.0))
                            mtp_tvd_coef = float(mtp_kwargs.get("mtp_tvd_coef", 0.0))

                            if mtp_advantages is not None:
                                adv_gate = (mtp_advantages > 0).to(mtp_ce.dtype)
                            else:
                                adv_gate = torch.ones_like(mtp_token_mask, dtype=mtp_ce.dtype)

                            active_mtp_mask = mtp_token_mask.to(mtp_ce.dtype) * adv_gate
                            active_mtp_mask = self._align_like(active_mtp_mask, mtp_ce)
                            mtp_num_tokens = active_mtp_mask.sum().clamp_min(1.0)
                            mtp_ce = active_mtp_mask * mtp_ce

                            kl_mtp = torch.zeros_like(mtp_ce)
                            tvd_mtp = torch.zeros_like(mtp_ce)

                            if mtp_kl_coef != 0.0 or mtp_tvd_coef != 0.0:
                                ref_logits, _ = self.output_layer(
                                    hidden_states.detach(),
                                    weight=output_weight,
                                    runtime_gather_output=runtime_gather_output,
                                )

                                logit_clamp = 50.0
                                eps, T = 1e-6, 1.0
                                mtp_logits_f = mtp_logits.float().clamp(-logit_clamp, logit_clamp)
                                ref_logits_f = ref_logits.float().clamp(-logit_clamp, logit_clamp)

                                p_ref = torch.softmax(ref_logits_f / T, dim=-1).clamp(min=eps)
                                p_mtp = torch.softmax(mtp_logits_f / T, dim=-1).clamp(min=eps)

                                if mtp_kl_coef != 0.0:
                                    log_p_mtp = torch.log_softmax(mtp_logits_f / T, dim=-1)
                                    kl_mtp = F.kl_div(log_p_mtp, p_ref, reduction='none').mean(dim=-1) * (T ** 2)
                                    kl_mtp = torch.clamp(kl_mtp, min=0.0, max=10.0).to(mtp_ce.dtype)
                                    kl_mtp = self._align_like(kl_mtp, mtp_ce)
                                    kl_mtp = active_mtp_mask * kl_mtp

                                if mtp_tvd_coef != 0.0:
                                    tvd_mtp = 0.5 * torch.abs(p_ref - p_mtp).sum(dim=-1)
                                    tvd_mtp = torch.clamp(tvd_mtp, min=0.0, max=1.0).to(mtp_ce.dtype)
                                    mtp_tvd_loss_type = mtp_kwargs.get("mtp_tvd_loss_type", "raw")
                                    if mtp_tvd_loss_type == "neg_log_1m":
                                        tvd_mtp = -torch.log1p(-tvd_mtp.clamp(max=1.0 - 1e-6))
                                    elif mtp_tvd_loss_type != "raw":
                                        raise ValueError(f"Unsupported mtp_tvd_loss_type: {mtp_tvd_loss_type}")
                                    tvd_mtp = self._align_like(tvd_mtp, mtp_ce)
                                    tvd_mtp = active_mtp_mask * tvd_mtp

                            assert kl_mtp.shape == mtp_ce.shape, (
                                f"MTP KL loss shape {tuple(kl_mtp.shape)} must match CE shape {tuple(mtp_ce.shape)}"
                            )
                            assert tvd_mtp.shape == mtp_ce.shape, (
                                f"MTP TVD loss shape {tuple(tvd_mtp.shape)} must match CE shape {tuple(mtp_ce.shape)}"
                            )

                            combined_mtp_loss = mtp_ce_coef * mtp_ce + mtp_kl_coef * kl_mtp + mtp_tvd_coef * tvd_mtp
                            assert combined_mtp_loss.shape == mtp_ce.shape, (
                                "Combined MTP loss shape "
                                f"{tuple(combined_mtp_loss.shape)} must match CE shape {tuple(mtp_ce.shape)}"
                            )
                            combined_mtp_loss = torch.where(
                                torch.isfinite(combined_mtp_loss),
                                combined_mtp_loss,
                                torch.zeros_like(combined_mtp_loss),
                            )
                    else:
                        mtp_ce = self.compute_output_layer_and_language_model_loss(
                            hidden_states_list[mtp_layer_number + 1],
                            labels=mtp_labels,
                            weight=self.shared_embedding_or_output_weight(),
                            sequence_parallel_enabled=self.output_layer.sequence_parallel,
                            column_parallel_linear=self.output_layer,
                            col_linear_kwargs={
                                'weight': output_weight.detach() if output_weight else None,
                                'runtime_gather_output': runtime_gather_output,
                            },
                        )
                        combined_mtp_loss = mtp_token_mask * mtp_ce

                    if self.training:
                        MTPLossLoggingHelper.save_loss_to_tracker(
                            torch.sum(combined_mtp_loss) / mtp_num_tokens,
                            mtp_layer_number,
                            self.config.mtp_num_layers,
                            avg_group=parallel_state.get_data_parallel_group(
                                with_context_parallel=True
                            ),
                        )

                    mtp_loss_scale = self.config.mtp_loss_scaling_factor / self.config.mtp_num_layers
                    if self.config.calculate_per_token_loss:
                        hidden_states = MTPLossAutoScaler.apply(
                            hidden_states, mtp_loss_scale * combined_mtp_loss
                        )
                    else:
                        hidden_states = MTPLossAutoScaler.apply(
                            hidden_states, mtp_loss_scale * combined_mtp_loss / mtp_num_tokens
                        )
                
        if in_inference_mode and inference_context.materialize_only_last_token_logits:
            if inference_context.is_static_batching():
                hidden_states = hidden_states[-1:, :, :]
            else:
                if self.output_layer.sequence_parallel:
                    hidden_states = gather_from_sequence_parallel_region(
                        hidden_states, group=self.pg_collection.tp
                    )
                    self.output_layer.sequence_parallel = False
                    sequence_parallel_override = True
                hidden_states = inference_context.last_token_logits(
                    hidden_states.squeeze(1).unsqueeze(0)
                ).unsqueeze(1)

        if has_config_logger_enabled(self.config) or labels is None:
            logits, _ = self.output_layer(
                hidden_states, weight=output_weight, runtime_gather_output=runtime_gather_output
            )
        else:
            logits = None

        if sequence_parallel_override:
            assert (
                in_inference_mode
                and inference_context.is_dynamic_batching()
                and inference_context.materialize_only_last_token_logits
            )
            self.output_layer.sequence_parallel = True

        if has_config_logger_enabled(self.config):
            payload = OrderedDict({
                'input_ids': input_ids,
                'position_ids': position_ids,
                'attention_mask': attention_mask,
                'decoder_input': decoder_input,
                'logits': logits,
            })
            log_config_to_disk(self.config, payload, prefix='input_and_logits')

        if labels is None:
            return logits.transpose(0, 1).contiguous()

        loss = self.compute_output_layer_and_language_model_loss(
            hidden_states,
            labels=labels,
            weight=self.shared_embedding_or_output_weight(),
            sequence_parallel_enabled=self.output_layer.sequence_parallel,
            column_parallel_linear=self.output_layer,
            col_linear_kwargs={
                'weight': output_weight,
                'runtime_gather_output': runtime_gather_output,
            },
        )
        return loss
