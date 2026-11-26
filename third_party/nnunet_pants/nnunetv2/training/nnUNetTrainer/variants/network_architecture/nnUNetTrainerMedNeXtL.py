"""Use official MedNeXt-L v1 architectures with the PanTS trainer."""

from torch._dynamo import OptimizedModule

from nnunetv2.custom_code.nnUNetTrainerPanCrop import nnUNetTrainer_onlyMirror01_PanCrop


class nnUNetTrainerMedNeXtLK3(nnUNetTrainer_onlyMirror01_PanCrop):
    kernel_size = 3

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager,
                                   num_input_channels, num_output_channels,
                                   enable_deep_supervision=True):
        patch_size = configuration_manager.patch_size
        if len(patch_size) != 3 or any(size % 16 for size in patch_size):
            raise ValueError('MedNeXt-L requires a 3D patch with dimensions divisible by 16')

        from nnunet_mednext import MedNeXtBlock, create_mednext_v1

        # Keep all heads in the state dict for strict loading by the predictor.
        network = create_mednext_v1(num_input_channels, num_output_channels, 'L', cls.kernel_size,
                                    deep_supervision=True)
        network.do_ds = enable_deep_supervision

        # Use non-reentrant block checkpointing for DDP and freeze the legacy dummy input.
        network.outside_block_checkpointing = False
        network.dummy_tensor.requires_grad_(False)
        if enable_deep_supervision:
            from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import apply_activation_checkpointing

            apply_activation_checkpointing(network, check_fn=lambda module: isinstance(module, MedNeXtBlock))
        return network

    def _get_deep_supervision_scales(self):
        if self.enable_deep_supervision:
            return [[1 / 2**level] * 3 for level in range(5)]
        return None

    def set_deep_supervision_enabled(self, enabled):
        network = self.network.module if self.is_ddp else self.network
        if isinstance(network, OptimizedModule):
            network = network._orig_mod
        network.do_ds = enabled


class nnUNetTrainerMedNeXtLK5(nnUNetTrainerMedNeXtLK3):
    kernel_size = 5
