//! Stand-ins for the bunsen helpers the repro used.

use burn::tensor::{DType, Device, FloatDType};
pub use burn_backend::{DTypeUsage, DTypeUsageSet};

/// The reference CPU device: Flex.
pub fn cpu_device() -> Device {
    Device::flex()
}

/// The accelerator selected by feature, else Flex.
#[allow(unreachable_code)]
pub fn performance_device() -> Device {
    #[cfg(feature = "cuda")]
    return Device::cuda(0);
    #[cfg(feature = "vulkan")]
    return Device::vulkan(burn::tensor::DeviceKind::DefaultDevice);
    #[cfg(feature = "wgpu")]
    return Device::wgpu(burn::tensor::DeviceKind::DefaultDevice);
    #[cfg(feature = "cpu")]
    return Device::cpu();
    Device::flex()
}

/// Whether an accelerator (non-Flex) feature is on.
pub const ACCELERATED: bool = cfg!(any(
    feature = "cuda",
    feature = "vulkan",
    feature = "wgpu",
    feature = "cpu"
));

/// What `device` does with `dtype`.
pub fn dtype_usage(device: &Device, dtype: impl Into<DType>) -> DTypeUsageSet {
    use burn_backend::Backend;
    burn_dispatch::Dispatch::dtype_usage(device.as_dispatch(), dtype.into())
}

/// Every float dtype, widest first.
pub const FLOAT_DTYPES: [FloatDType; 5] = [
    FloatDType::F64,
    FloatDType::F32,
    FloatDType::Flex32,
    FloatDType::F16,
    FloatDType::BF16,
];
