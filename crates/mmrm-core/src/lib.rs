//! Gaussian longitudinal models and controlled multiple imputation.
mod matrix;
use matrix::*;
mod cov;
pub use cov::Covariance;
mod fit;
pub use fit::*;
mod mi;
pub use mi::*;
pub type Result<T> = std::result::Result<T, &'static str>;
#[derive(Clone, Copy, Debug)]
pub struct Estimate {
    pub value: f64,
    pub variance: f64,
    pub df: f64,
}

mod robust;
pub use robust::*;
mod batch;
pub use batch::*;
