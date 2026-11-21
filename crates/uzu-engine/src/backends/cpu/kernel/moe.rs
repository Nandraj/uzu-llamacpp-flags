use half::bf16;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef,
            gpu_types::{
                hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
                moe::{MoeRoutingMode, MoeWeights},
            },
            kernel::moe::MoeKernel,
        },
        cpu::{
            Cpu, buffer::CpuBufferExt, command_buffer::CpuCommandBufferEncoding, context::CpuContext, error::CpuError,
        },
    },
    utils::pointers::{SendPtr, SendPtrMut},
};

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn hadamard32_in_place(values: &mut [f32]) {
    let inv_sqrt32 = (32.0f32).sqrt().recip();
    for block in values.chunks_exact_mut(32) {
        let mut stride = 1;
        while stride < 32 {
            for base in (0..32).step_by(stride * 2) {
                for offset in 0..stride {
                    let a = block[base + offset];
                    let b = block[base + stride + offset];
                    block[base + offset] = a + b;
                    block[base + stride + offset] = a - b;
                }
            }
            stride *= 2;
        }
        for value in block {
            *value *= inv_sqrt32;
        }
    }
}

fn u4_matvec(
    input: &[f32],
    weights: &[u8],
    scales: &[bf16],
    zero_points: &[u8],
    expert: usize,
    in_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    let groups = in_dim.div_ceil(64);
    let padded_out_dim = out_dim.div_ceil(4) * 4;
    let row_bytes = in_dim / 2;
    let expert_weights = &weights[expert * out_dim * row_bytes..][..out_dim * row_bytes];
    let expert_scales = &scales[expert * groups * padded_out_dim..][..groups * padded_out_dim];
    let expert_zps = &zero_points[expert * groups * (padded_out_dim / 2)..][..groups * (padded_out_dim / 2)];

    let mut out = vec![0.0f32; out_dim];
    for (row, dst) in out.iter_mut().enumerate() {
        let w_row = &expert_weights[row * row_bytes..][..row_bytes];
        let mut acc = 0.0f32;
        for g in 0..groups {
            let scale = expert_scales[g * padded_out_dim + row].to_f32();
            let zp_byte = expert_zps[g * (padded_out_dim / 2) + row / 2];
            let zp = ((zp_byte >> (4 * (row & 1))) & 0xF) as f32;
            let k_start = g * 64;
            let k_end = (k_start + 64).min(in_dim);
            for k in k_start..k_end {
                let w_byte = w_row[k / 2];
                let nibble = ((w_byte >> (4 * (k & 1))) & 0xF) as f32;
                acc += input[k] * (nibble - zp) * scale;
            }
        }
        *dst = acc;
    }
    out
}

fn router_logits(
    input: &[f32],
    weights: &[bf16],
    router_bias: Option<&[bf16]>,
) -> Vec<f32> {
    let mut logits: Vec<f32> = weights
        .chunks_exact(input.len())
        .map(|row| input.iter().zip(row).map(|(&x, w)| x * w.to_f32()).sum())
        .collect();
    if let Some(bias) = router_bias {
        for (logit, &b) in logits.iter_mut().zip(bias.iter()) {
            *logit += b.to_f32();
        }
    }
    logits
}

fn route_token(
    logits: &[f32],
    num_shared: usize,
    num_routed_active: usize,
    routing_mode: MoeRoutingMode,
    expert_bias: Option<&[f32]>,
    routed_scaling_factor: f32,
) -> Vec<(usize, f32)> {
    let mut active = Vec::with_capacity(num_shared + num_routed_active);
    for shared in 0..num_shared {
        active.push((shared, sigmoid(logits[shared])));
    }

    let routed_logits = &logits[num_shared..];
    let num_routed = routed_logits.len();
    let mut gating = Vec::with_capacity(num_routed);
    let mut scores = Vec::with_capacity(num_routed);
    for (e, &logit) in routed_logits.iter().enumerate() {
        let (g, s) = match routing_mode {
            MoeRoutingMode::Softmax => (logit, logit),
            MoeRoutingMode::Sigmoid => {
                let s = sigmoid(logit);
                (s, s)
            },
            MoeRoutingMode::SigmoidBiasGating => {
                let s = sigmoid(logit);
                (s + expert_bias.unwrap()[e], s)
            },
            MoeRoutingMode::SigmoidBiasWeights => {
                let s = sigmoid(logit);
                (s, s + expert_bias.unwrap()[e])
            },
            MoeRoutingMode::SigmoidBiasBoth => {
                let s = sigmoid(logit) + expert_bias.unwrap()[e];
                (s, s)
            },
        };
        gating.push(g);
        scores.push(s);
    }

    let mut ranked: Vec<usize> = (0..num_routed).collect();
    ranked.sort_by(|&a, &b| gating[b].total_cmp(&gating[a]).then(a.cmp(&b)));
    let winners = &ranked[..num_routed_active];

    match routing_mode {
        MoeRoutingMode::Softmax => {
            let max_logit = scores[winners[0]];
            let exps: Vec<f32> = winners.iter().map(|&e| (scores[e] - max_logit).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (&e, w) in winners.iter().zip(exps) {
                active.push((num_shared + e, (w / sum) * routed_scaling_factor));
            }
        },
        _ => {
            let sum: f32 = winners.iter().map(|&e| scores[e]).sum();
            let denom = sum + 1e-6;
            for &e in winners {
                active.push((num_shared + e, (scores[e] / denom) * routed_scaling_factor));
            }
        },
    }
    active
}

fn buffer_ptr<T>(buf: impl BufferRef<Backend = Cpu>) -> SendPtr<T> {
    let (inner, range) = buf.parts();
    SendPtr(inner.cpu_address().as_ptr().cast::<T>().cast_const().wrapping_byte_add(range.start))
}

fn buffer_ptr_mut<T>(buf: impl BufferMut<Backend = Cpu>) -> SendPtrMut<T> {
    let (inner, range) = buf.parts();
    SendPtrMut(inner.cpu_address().as_ptr().cast::<T>().wrapping_byte_add(range.start))
}

pub struct CpuMoeKernel {
    model_dim: usize,
    hidden_dim: usize,
    num_shared_experts: usize,
    num_routed_total_experts: usize,
    num_routed_active_experts: usize,
    has_router_bias: bool,
    routing_mode: MoeRoutingMode,
    routed_scaling_factor: f32,
}

impl MoeKernel for CpuMoeKernel {
    type Backend = Cpu;

    fn new(
        _context: &CpuContext,
        model_dim: u32,
        hidden_dim: u32,
        num_shared_experts: u32,
        num_routed_total_experts: u32,
        num_routed_active_experts: u32,
        has_router_bias: bool,
        routing_mode: MoeRoutingMode,
        routed_scaling_factor: f32,
    ) -> Result<Self, CpuError> {
        assert!(
            model_dim.is_multiple_of(HADAMARD_TRANSFORM_BLOCK_SIZE)
                && hidden_dim.is_multiple_of(HADAMARD_TRANSFORM_BLOCK_SIZE)
        );
        Ok(Self {
            model_dim: model_dim as usize,
            hidden_dim: hidden_dim as usize,
            num_shared_experts: num_shared_experts as usize,
            num_routed_total_experts: num_routed_total_experts as usize,
            num_routed_active_experts: num_routed_active_experts as usize,
            has_router_bias,
            routing_mode,
            routed_scaling_factor,
        })
    }

    fn encode(
        &self,
        input: &<Cpu as Backend>::ScratchBuffer,
        weights: MoeWeights<'_, Cpu>,
        output: &mut <Cpu as Backend>::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut CpuCommandBufferEncoding,
    ) -> Result<(), CpuError> {
        let batch_dim = batch_dim as usize;
        let model_dim = self.model_dim;
        let hidden_dim = self.hidden_dim;
        let num_shared = self.num_shared_experts;
        let num_routed = self.num_routed_total_experts;
        let num_routed_active = self.num_routed_active_experts;
        let num_total = num_shared + num_routed;
        let routing_mode = self.routing_mode;
        let routed_scaling_factor = self.routed_scaling_factor;

        let input_ptr = buffer_ptr::<bf16>(input);
        let output_ptr = buffer_ptr_mut::<bf16>(output);
        let router_w_ptr = buffer_ptr::<bf16>(weights.router_weights);
        let router_bias_ptr = self.has_router_bias.then(|| buffer_ptr::<bf16>(weights.router_bias.unwrap()));
        let expert_bias_ptr = weights.expert_bias.map(buffer_ptr::<f32>);
        let up_w_ptr = buffer_ptr::<u8>(weights.up_weights);
        let up_s_ptr = buffer_ptr::<bf16>(weights.up_scales);
        let up_zp_ptr = buffer_ptr::<u8>(weights.up_zero_points);
        let up_out_signs_ptr = buffer_ptr::<i32>(weights.up_output_signs);
        let down_in_signs_ptr = buffer_ptr::<i32>(weights.down_input_signs);
        let down_w_ptr = buffer_ptr::<u8>(weights.down_weights);
        let down_s_ptr = buffer_ptr::<bf16>(weights.down_scales);
        let down_zp_ptr = buffer_ptr::<u8>(weights.down_zero_points);
        let down_out_signs_ptr = buffer_ptr::<i32>(weights.down_output_signs);

        command_buffer.push_command(move || {
            let up_out_dim = 2 * hidden_dim;
            let up_groups = model_dim.div_ceil(64);
            let padded_up_out = up_out_dim.div_ceil(4) * 4;
            let down_groups = hidden_dim.div_ceil(64);
            let padded_down_out = model_dim.div_ceil(4) * 4;

            let input = unsafe { std::slice::from_raw_parts(input_ptr.as_ptr(), batch_dim * model_dim) };
            let output = unsafe { std::slice::from_raw_parts_mut(output_ptr.as_ptr(), batch_dim * model_dim) };
            let router_w = unsafe { std::slice::from_raw_parts(router_w_ptr.as_ptr(), num_total * model_dim) };
            let router_bias = router_bias_ptr.map(|p| unsafe { std::slice::from_raw_parts(p.as_ptr(), num_total) });
            let expert_bias = expert_bias_ptr.map(|p| unsafe { std::slice::from_raw_parts(p.as_ptr(), num_routed) });
            let up_w =
                unsafe { std::slice::from_raw_parts(up_w_ptr.as_ptr(), num_total * up_out_dim * (model_dim / 2)) };
            let up_s = unsafe { std::slice::from_raw_parts(up_s_ptr.as_ptr(), num_total * up_groups * padded_up_out) };
            let up_zp =
                unsafe { std::slice::from_raw_parts(up_zp_ptr.as_ptr(), num_total * up_groups * (padded_up_out / 2)) };
            let up_out_signs = unsafe { std::slice::from_raw_parts(up_out_signs_ptr.as_ptr(), up_out_dim) };
            let down_in_signs = unsafe { std::slice::from_raw_parts(down_in_signs_ptr.as_ptr(), hidden_dim) };
            let down_w =
                unsafe { std::slice::from_raw_parts(down_w_ptr.as_ptr(), num_total * model_dim * (hidden_dim / 2)) };
            let down_s =
                unsafe { std::slice::from_raw_parts(down_s_ptr.as_ptr(), num_total * down_groups * padded_down_out) };
            let down_zp = unsafe {
                std::slice::from_raw_parts(down_zp_ptr.as_ptr(), num_total * down_groups * (padded_down_out / 2))
            };
            let down_out_signs = unsafe { std::slice::from_raw_parts(down_out_signs_ptr.as_ptr(), model_dim) };

            for token in 0..batch_dim {
                let x: Vec<f32> =
                    input[token * model_dim..(token + 1) * model_dim].iter().map(|v| v.to_f32()).collect();
                let logits = router_logits(&x, router_w, router_bias);
                let active = route_token(
                    &logits,
                    num_shared,
                    num_routed_active,
                    routing_mode,
                    expert_bias,
                    routed_scaling_factor,
                );

                let mut accum = vec![0.0f32; model_dim];
                for (expert, score) in active {
                    let mut up_gate = u4_matvec(&x, up_w, up_s, up_zp, expert, model_dim, up_out_dim);
                    hadamard32_in_place(&mut up_gate);
                    for (val, &sign) in up_gate.iter_mut().zip(up_out_signs.iter()) {
                        *val *= sign as f32;
                    }

                    let mut hidden: Vec<f32> = (0..hidden_dim)
                        .map(|h| silu(up_gate[hidden_dim + h]) * up_gate[h] * down_in_signs[h] as f32)
                        .collect();
                    hadamard32_in_place(&mut hidden);

                    let down = u4_matvec(&hidden, down_w, down_s, down_zp, expert, hidden_dim, model_dim);
                    for (dst, &val) in accum.iter_mut().zip(down.iter()) {
                        *dst += score * val;
                    }
                }

                hadamard32_in_place(&mut accum);
                let dst = &mut output[token * model_dim..(token + 1) * model_dim];
                for ((out_val, &val), &sign) in dst.iter_mut().zip(accum.iter()).zip(down_out_signs.iter()) {
                    *out_val = bf16::from_f32(val * sign as f32);
                }
            }
        });

        Ok(())
    }
}
