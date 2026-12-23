use std::fmt;

#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    Io(String, std::io::Error),
    /// The model files are damaged or are not the model this engine was written for.
    Model(String),
    /// Something in the request or the options is not possible.
    Request(String),
    Cancelled,
    Internal(&'static str),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(what, e) => write!(f, "{what}: {e}"),
            Error::Model(m) => write!(f, "unsupported or damaged model: {m}"),
            Error::Request(m) => f.write_str(m),
            Error::Cancelled => f.write_str("cancelled"),
            Error::Internal(m) => write!(f, "internal error: {m}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(_, e) => Some(e),
            _ => None,
        }
    }
}

pub(crate) fn bad<T>(m: impl Into<String>) -> Result<T> {
    Err(Error::Model(m.into()))
}
