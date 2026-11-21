use uzu_engine_macros::gpu_type;

use crate::backends::common::Backend;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeRoutingMode {
    Softmax,
    Sigmoid,
    SigmoidBiasGating,
    SigmoidBiasWeights,
    SigmoidBiasBoth,
}

#[gpu_type]
pub struct MoeWeights<'a, B: Backend> {
    #[buffer(type = bf16)]
    pub router_weights: &'a B::GlobalGpuBuffer,
    #[buffer(type = bf16)]
    pub router_bias: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = f32)]
    pub expert_bias: Option<&'a B::GlobalGpuBuffer>,
    #[buffer(type = u8)]
    pub up_weights: &'a B::GlobalGpuBuffer,
    #[buffer(type = bf16)]
    pub up_scales: &'a B::GlobalGpuBuffer,
    #[buffer(type = u8)]
    pub up_zero_points: &'a B::GlobalGpuBuffer,
    #[buffer(type = i32)]
    pub up_output_signs: &'a B::GlobalGpuBuffer,
    #[buffer(type = i32)]
    pub down_input_signs: &'a B::GlobalGpuBuffer,
    #[buffer(type = u8)]
    pub down_weights: &'a B::GlobalGpuBuffer,
    #[buffer(type = bf16)]
    pub down_scales: &'a B::GlobalGpuBuffer,
    #[buffer(type = u8)]
    pub down_zero_points: &'a B::GlobalGpuBuffer,
    #[buffer(type = i32)]
    pub down_output_signs: &'a B::GlobalGpuBuffer,
}
