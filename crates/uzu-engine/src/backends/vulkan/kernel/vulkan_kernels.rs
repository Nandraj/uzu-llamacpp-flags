use crate::backends::{
    common::{
        Backend, CommandBuffer, Kernels,
        gpu_types::moe::{MoeRoutingMode, MoeWeights},
        kernel::{Unsupported, moe::MoeKernel, tree_verify_blocks::TreeVerifyBlocks},
    },
    vulkan::{
        Error, VkAttentionKernel, VkContext, VkDeltaNetChunkedPrefill, VkDeltaNetUpdateKernel, VkLinearizeChain,
        VkLinearizeTree, VkMatmulKernel, VkRadixTopKSmall, VkTreeVerify, Vulkan,
    },
};

include!(concat!(env!("OUT_DIR"), "/vulkan.rs"));

pub struct VulkanKernels;

impl Kernels for VulkanKernels {
    type Backend = Vulkan;

    autogen_kernels!();
    type AttentionKernel = VkAttentionKernel;
    type IndexerKernel = Unsupported<Vulkan>;
    type DeltaNetChunkedPrefill = VkDeltaNetChunkedPrefill;
    type DeltaNetTreeVerify = TreeVerifyBlocks<Vulkan>;
    type DeltaNetUpdateKernel = VkDeltaNetUpdateKernel;
    type LinearizeChainKernel = VkLinearizeChain;
    type LinearizeTreeKernel = VkLinearizeTree;
    type MatmulKernel = VkMatmulKernel;
    type MoeKernel = Unsupported<Vulkan>;
    type RadixTopKSmall = VkRadixTopKSmall;
    type TreeVerifyKernel = VkTreeVerify;
}

impl MoeKernel for Unsupported<Vulkan> {
    type Backend = Vulkan;

    fn new(
        _context: &VkContext,
        _model_dim: u32,
        _hidden_dim: u32,
        _num_shared_experts: u32,
        _num_routed_total_experts: u32,
        _num_routed_active_experts: u32,
        _has_router_bias: bool,
        _routing_mode: MoeRoutingMode,
        _routed_scaling_factor: f32,
    ) -> Result<Self, Error> {
        Err(Error::NotSupported)
    }

    fn encode(
        &self,
        _input: &<Vulkan as Backend>::ScratchBuffer,
        _weights: MoeWeights<'_, Vulkan>,
        _output: &mut <Vulkan as Backend>::ScratchBuffer,
        _batch_dim: u32,
        _command_buffer: &mut <<Vulkan as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), Error> {
        unreachable!()
    }
}
