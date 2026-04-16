import re

from mbridge.core import register_model
from mbridge.models import Qwen2Bridge, Qwen2MoEBridge


@register_model("qwen2nextn")
class Qwen2NextNBridge(Qwen2Bridge):
    def _weight_name_mapping_mcore_to_hf(self, mcore_weights_name: str) -> list[str]:
        """Override to handle MTP layer mappings."""
        # Check if this is an MTP layer weight
        if "mtp" in mcore_weights_name:
            return self._convert_mtp_param(mcore_weights_name)

        # Otherwise use parent class mapping
        return super()._weight_name_mapping_mcore_to_hf(mcore_weights_name)

    def _convert_mtp_param(self, name: str) -> list[str]:
        """Convert MTP layer parameters from MCore to HF format."""
        # For now, assume single MTP layer support
        if "mtp.layers." not in name:
            raise NotImplementedError(f"Invalid MTP parameter name: {name}")

        # Get the MTP layer index
        parts = name.split(".")
        mtp_layer_idx = 0 # parts[2]  # mtp.layers.{idx}

        # Direct mappings for MTP-specific components
        direct_name_mapping = {
            f"mtp.layers.{mtp_layer_idx}.enorm.weight": f"model.enorm.weight",
            f"mtp.layers.{mtp_layer_idx}.hnorm.weight": f"model.hnorm.weight",
            f"mtp.layers.{mtp_layer_idx}.eh_proj.weight": f"model.eh_proj.weight",
            f"mtp.layers.{mtp_layer_idx}.eh_proj.bias": f"model.eh_proj.bias",
            f"mtp.layers.{mtp_layer_idx}.final_layernorm.weight": f"model.shared_head.norm.weight",
        }

        if name in direct_name_mapping:
            return [direct_name_mapping[name]]

        # Handle transformer components within MTP
        # Check if this is a transformer_layer component
        if "transformer_layer" in name:
            # Create a proxy name to use with parent class methods
            # Convert mtp.layers.{idx}.transformer_layer.* to decoder.layers.{idx}.*
            proxy_name = name.replace(
                f"mtp.layers.{mtp_layer_idx}.transformer_layer",
                f"decoder.layers.{mtp_layer_idx}",
            )

            if "self_attention" in proxy_name or "input_layernorm.weight" in proxy_name:
                convert_names = super()._weight_name_mapping_attention(proxy_name)
            elif "mlp" in proxy_name:
                convert_names = super()._weight_name_mapping_mlp(proxy_name)
            else:
                raise NotImplementedError(
                    f"Unsupported transformer component in MTP: {name}"
                )

            # Replace the layer index in converted names to point to mtp_layers
            convert_names = [
                cn.replace(
                    f"model.layers.{mtp_layer_idx}", f"model.mtp_layers.{mtp_layer_idx}"
                )
                for cn in convert_names
            ]
            return convert_names
        else:
            raise NotImplementedError(f"Unsupported MTP parameter name: {name}")
        return convert_names
