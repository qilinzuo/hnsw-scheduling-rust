#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    EmptyVector,
    DimensionMismatch { expected: usize, actual: usize },
    NonFiniteVector,
    InvalidConfiguration(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyVector => write!(f, "dimension and vector length must be positive"),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "expected {expected} dimensions, got {actual}")
            }
            Self::NonFiniteVector => write!(f, "vector contains NaN or infinity"),
            Self::InvalidConfiguration(reason) => write!(f, "invalid configuration: {reason}"),
        }
    }
}

impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
