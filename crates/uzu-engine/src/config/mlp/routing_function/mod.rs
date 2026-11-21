use uzu_engine_macros::uzu_config_abstract;

pub mod sigmoid_routing;
pub mod softmax_routing;

#[uzu_config_abstract(sigmoid_routing::SigmoidRouting, softmax_routing::SoftmaxRouting)]
pub struct RoutingFunction;
