use std::sync::Arc;

use thiserror::Error;

use crate::{
    backends::{
        Backend,
        common::{
            CommandBuffer, CommandBufferEncoding, Context, CpuBuffer, GlobalBufferCpuGpu, Kernels,
            gpu_types::{
                hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
                moe::{MoeRoutingMode, MoeWeights},
            },
            kernel::moe::MoeKernel,
        },
    },
    config::{
        mlp::{
            mixture_of_experts::MixtureOfExpertsConfig,
            routing_function::{
                AnyRoutingFunction,
                sigmoid_routing::{RoutingBias, SigmoidRouting},
            },
        },
        weight_matrix::{
            AnyWeightMatrixSpec, Layout,
            full_precision_spec::FullPrecisionSpec,
            hybrid_spec::{AnyIncoherenceProcessorSpec, HadamardSpec, HybridSpec, IncoherenceProcessingMode},
            int_spec::IntSpec,
        },
    },
    data_type::DataType,
    encodable_block::{
        linear::InputRhtParameters,
        mlp::{Mlp, MlpEncodeError},
        weight_matrix::WeightMatrixError,
    },
    safetensors::{ParameterLoaderError, ParameterTree},
};

#[derive(Debug, Error)]
pub enum MoeMlpNewError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Parameter loader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("Weight matrix error: {0}")]
    WeightMatrix(#[from] WeightMatrixError<B>),
}

fn is_u4_h32_io_spec(spec: &AnyWeightMatrixSpec) -> bool {
    matches!(
        spec,
        AnyWeightMatrixSpec::HybridSpec(HybridSpec {
            quantization_spec,
            incoherence_spec: Some(AnyIncoherenceProcessorSpec::HadamardSpec(HadamardSpec {
                block_size: HADAMARD_TRANSFORM_BLOCK_SIZE,
                processing_mode: IncoherenceProcessingMode::InputOutput,
                ..
            })),
            ..
        }) if matches!(
            **quantization_spec,
            AnyWeightMatrixSpec::IntSpec(IntSpec {
                bits: 4,
                group_size: 64,
                is_symmetric: false,
                layout: Layout::OutputInput,
                ..
            })
        )
    )
}

pub struct MoeMlp<B: Backend> {
    model_dim: u32,
    kernel: <B::Kernels as Kernels>::MoeKernel,
    router_weights: B::GlobalGpuBuffer,
    router_bias: Option<B::GlobalGpuBuffer>,
    expert_bias: Option<B::GlobalGpuBuffer>,
    up_weights: B::GlobalGpuBuffer,
    up_scales: B::GlobalGpuBuffer,
    up_zero_points: B::GlobalGpuBuffer,
    up_output_signs: B::GlobalGpuBuffer,
    down_input_signs: B::GlobalGpuBuffer,
    down_weights: B::GlobalGpuBuffer,
    down_scales: B::GlobalGpuBuffer,
    down_zero_points: B::GlobalGpuBuffer,
    down_output_signs: B::GlobalGpuBuffer,
}

impl<B: Backend> MoeMlp<B> {
    pub async fn new(
        model_dimension: u32,
        hidden_dimension: u32,
        config: &MixtureOfExpertsConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<(Self, Option<InputRhtParameters<B>>), MoeMlpNewError<B>> {
        assert_eq!(hidden_dimension, config.expert_hidden_dim);

        let (routing_mode, has_expert_bias) = match &config.routing_function {
            AnyRoutingFunction::SoftmaxRouting(_) => (MoeRoutingMode::Softmax, false),
            AnyRoutingFunction::SigmoidRouting(SigmoidRouting {
                bias_mode: None,
                ..
            }) => (MoeRoutingMode::Sigmoid, false),
            AnyRoutingFunction::SigmoidRouting(SigmoidRouting {
                bias_mode: Some(RoutingBias::Gating),
                ..
            }) => (MoeRoutingMode::SigmoidBiasGating, true),
            AnyRoutingFunction::SigmoidRouting(SigmoidRouting {
                bias_mode: Some(RoutingBias::Weights),
                ..
            }) => (MoeRoutingMode::SigmoidBiasWeights, true),
            AnyRoutingFunction::SigmoidRouting(SigmoidRouting {
                bias_mode: Some(RoutingBias::Both),
                ..
            }) => (MoeRoutingMode::SigmoidBiasBoth, true),
        };
        let num_total_experts = config.num_total_experts();
        let up_output_dim = 2 * hidden_dimension;

        let router_tree = parameter_tree.subtree("router");
        let router_weights_tree = router_tree.subtree("weights");
        let router_spec = router_weights_tree.metadata::<AnyWeightMatrixSpec>("spec")?;
        let router_supported = matches!(
            &router_spec,
            AnyWeightMatrixSpec::HybridSpec(HybridSpec {
                quantization_spec,
                incoherence_spec: Some(AnyIncoherenceProcessorSpec::HadamardSpec(HadamardSpec {
                    block_size: HADAMARD_TRANSFORM_BLOCK_SIZE,
                    processing_mode: IncoherenceProcessingMode::Input,
                    ..
                })),
                ..
            }) if matches!(
                **quantization_spec,
                AnyWeightMatrixSpec::FullPrecisionSpec(FullPrecisionSpec {
                    layout: Layout::OutputInput,
                    ..
                })
            )
        );
        if !router_supported {
            return Err(WeightMatrixError::UnsupportedConfiguration(format!("{router_spec:?}")).into());
        }

        let mut router_weights = router_weights_tree
            .subtree("quantized")
            .read_buffer("weights", &[num_total_experts, model_dimension], DataType::BF16)
            .await?;

        let router_bias = if config.router_has_biases {
            Some(router_tree.read_buffer("biases", &[num_total_experts], DataType::BF16).await?)
        } else {
            None
        };
        let expert_bias = if has_expert_bias {
            Some(parameter_tree.read_buffer("expert_bias", &[config.num_routed_total_experts], DataType::F32).await?)
        } else {
            None
        };

        let router_input_signs =
            router_weights_tree.read_slice::<i32>("incoherence_signs.input_signs", &[model_dimension]).await?;
        let mut signs_staging =
            context.create_buffer_cpu_gpu(size_of_val(&*router_input_signs)).map_err(MoeMlpNewError::Backend)?;
        signs_staging.copyin(&router_input_signs);
        let input_hadamard_factors = signs_staging.handoff().map_err(MoeMlpNewError::Backend)?;

        // Up projection weights (IntSpec 4-bit asymmetric group_size=64 OutputInput + Hadamard-32 input_output).
        let up_weights_tree = parameter_tree.subtree("up_projection").subtree("weights");
        let up_spec = up_weights_tree.metadata::<AnyWeightMatrixSpec>("spec")?;
        if !is_u4_h32_io_spec(&up_spec) {
            return Err(WeightMatrixError::UnsupportedConfiguration(format!("{up_spec:?}")).into());
        }
        let up_input_signs =
            up_weights_tree.read_slice::<i32>("incoherence_signs.input_signs", &[model_dimension]).await?;
        if up_input_signs != router_input_signs {
            return Err(WeightMatrixError::UnsupportedConfiguration(
                "up_projection input_signs must match router input_signs".to_string(),
            )
            .into());
        }

        let up_groups = model_dimension.div_ceil(64);
        let padded_up_output_dim = up_output_dim.div_ceil(4) * 4;
        let up_q = up_weights_tree.subtree("quantized");
        let mut up_weights =
            up_q.read_buffer("weights", &[num_total_experts, up_output_dim, model_dimension / 2], DataType::U8).await?;
        let up_scales =
            up_q.read_buffer("scales", &[num_total_experts, up_groups, padded_up_output_dim], DataType::BF16).await?;
        let up_zero_points = up_q
            .read_buffer("zero_points", &[num_total_experts, up_groups, padded_up_output_dim / 2], DataType::U8)
            .await?;
        let up_output_signs =
            up_weights_tree.read_buffer("incoherence_signs.output_signs", &[up_output_dim], DataType::I32).await?;

        // Down projection weights (IntSpec 4-bit asymmetric group_size=64 OutputInput + Hadamard-32 input_output).
        let down_weights_tree = parameter_tree.subtree("down_projection").subtree("weights");
        let down_spec = down_weights_tree.metadata::<AnyWeightMatrixSpec>("spec")?;
        if !is_u4_h32_io_spec(&down_spec) {
            return Err(WeightMatrixError::UnsupportedConfiguration(format!("{down_spec:?}")).into());
        }

        let down_groups = hidden_dimension.div_ceil(64);
        let padded_down_output_dim = model_dimension.div_ceil(4) * 4;
        let down_q = down_weights_tree.subtree("quantized");
        let mut down_weights = down_q
            .read_buffer("weights", &[num_total_experts, model_dimension, hidden_dimension / 2], DataType::U8)
            .await?;
        let down_scales = down_q
            .read_buffer("scales", &[num_total_experts, down_groups, padded_down_output_dim], DataType::BF16)
            .await?;
        let down_zero_points = down_q
            .read_buffer("zero_points", &[num_total_experts, down_groups, padded_down_output_dim / 2], DataType::U8)
            .await?;
        let down_input_signs =
            down_weights_tree.read_buffer("incoherence_signs.input_signs", &[hidden_dimension], DataType::I32).await?;
        let down_output_signs =
            down_weights_tree.read_buffer("incoherence_signs.output_signs", &[model_dimension], DataType::I32).await?;

        let kernel = <B::Kernels as Kernels>::MoeKernel::new(
            context,
            model_dimension,
            hidden_dimension,
            config.num_shared_experts,
            config.num_routed_total_experts,
            config.num_routed_active_experts,
            config.router_has_biases,
            routing_mode,
            config.routed_scaling_factor,
        )
        .map_err(MoeMlpNewError::Backend)?;

        kernel
            .prepare_weights(&mut router_weights, &mut up_weights, &mut down_weights, context)
            .await
            .map_err(MoeMlpNewError::Backend)?;

        Ok((
            Self {
                model_dim: model_dimension,
                kernel,
                router_weights,
                router_bias,
                expert_bias,
                up_weights,
                up_scales,
                up_zero_points,
                up_output_signs,
                down_input_signs,
                down_weights,
                down_scales,
                down_zero_points,
                down_output_signs,
            },
            Some(InputRhtParameters::h32(Arc::new(input_hadamard_factors))),
        ))
    }
}

impl<B: Backend> Mlp<B> for MoeMlp<B> {
    fn encode(
        &self,
        input: B::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, MlpEncodeError<B>> {
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[batch_dim, self.model_dim], DataType::BF16)
            .map_err(MlpEncodeError::Backend)?;

        self.kernel
            .encode(
                &input,
                MoeWeights {
                    router_weights: &self.router_weights,
                    router_bias: self.router_bias.as_ref(),
                    expert_bias: self.expert_bias.as_ref(),
                    up_weights: &self.up_weights,
                    up_scales: &self.up_scales,
                    up_zero_points: &self.up_zero_points,
                    up_output_signs: &self.up_output_signs,
                    down_input_signs: &self.down_input_signs,
                    down_weights: &self.down_weights,
                    down_scales: &self.down_scales,
                    down_zero_points: &self.down_zero_points,
                    down_output_signs: &self.down_output_signs,
                },
                &mut output,
                batch_dim,
                command_buffer,
            )
            .map_err(MlpEncodeError::Backend)?;

        Ok(output)
    }
}
