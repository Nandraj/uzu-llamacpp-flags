use crate::backends::common::{
    Backend, CommandBuffer, Kernels,
    gpu_types::moe::{MoeRoutingMode, MoeWeights},
};

pub trait MoeKernel: Sized + Send + Sync {
    type Backend: Backend<Kernels: Kernels<MoeKernel = Self>>;

    fn new(
        context: &<Self::Backend as Backend>::Context,
        model_dim: u32,
        hidden_dim: u32,
        num_shared_experts: u32,
        num_routed_total_experts: u32,
        num_routed_active_experts: u32,
        has_router_bias: bool,
        routing_mode: MoeRoutingMode,
        routed_scaling_factor: f32,
    ) -> Result<Self, <Self::Backend as Backend>::Error>;

    fn prepare_weights(
        &self,
        _router: &mut <Self::Backend as Backend>::GlobalGpuBuffer,
        _up: &mut <Self::Backend as Backend>::GlobalGpuBuffer,
        _down: &mut <Self::Backend as Backend>::GlobalGpuBuffer,
        _context: &<Self::Backend as Backend>::Context,
    ) -> impl Future<Output = Result<(), <Self::Backend as Backend>::Error>> + Send {
        std::future::ready(Ok(()))
    }

    fn encode(
        &self,
        input: &<Self::Backend as Backend>::ScratchBuffer,
        weights: MoeWeights<'_, Self::Backend>,
        output: &mut <Self::Backend as Backend>::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), <Self::Backend as Backend>::Error>;
}
