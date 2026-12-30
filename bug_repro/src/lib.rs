//! Scratch port of bunsen's `crates/dev/burn_bug_repro`, run against this burn checkout.
//!
//! Select one accelerator feature per run (`cpu`, `cuda`, `wgpu`, `vulkan`); without one, the
//! performance device is Flex. GPU runs stay on GPU 0: `CUDA_VISIBLE_DEVICES=0` and
//! `CUBECL_WGPU_DEFAULT_DEVICE='DiscreteGpu(0)'`.

pub mod support;

pub mod contiguous_gap;
pub mod contiguous_keep_remap;
pub mod empty_reshape;
pub mod half_conv;
pub mod half_conv_backward;
pub mod unfold;
pub mod wgpu_device_lost;
