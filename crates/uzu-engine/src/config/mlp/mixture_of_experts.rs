use uzu_engine_macros::uzu_config;

use crate::config::{
    linear::LinearConfig,
    mlp::{dense_mlp::DenseMLPConfig, routing_function::AnyRoutingFunction},
};

fn default_routed_scaling_factor() -> f32 {
    1.0
}

#[uzu_config(super::MLPConfig)]
pub struct MixtureOfExpertsConfig {
    pub expert_config: DenseMLPConfig,
    pub router_config: LinearConfig,
    pub routing_function: AnyRoutingFunction,

    #[serde(rename = "num_routed_experts")]
    pub num_routed_total_experts: u32,
    #[serde(rename = "num_active_routed_experts")]
    pub num_routed_active_experts: u32,
    pub router_has_biases: bool,
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,

    pub num_shared_experts: u32,
    pub expert_hidden_dim: u32,
    pub gate_config: Option<LinearConfig>,
}

impl MixtureOfExpertsConfig {
    pub fn num_total_experts(&self) -> u32 {
        self.num_shared_experts + self.num_routed_total_experts
    }
}
