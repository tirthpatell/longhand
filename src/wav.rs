//! Reads 16 kHz WAV files. Everything else is ffmpeg's job.

const RATE: u32 = 16000;

/// The samples between -1 and 1, all channels mixed into one.
pub fn samples(file: &[u8]) -> Result<Vec<f32>, String> {
    if file.len() < 12 || &file[..4] != b"RIFF" || &file[8..12] != b"WAVE" {
        return Err("not a WAV file; ffmpeg can make one, see longhand --help".into());
    }
    let mut rest = &file[12..];
    let mut format = None;
    while let Some((head, body)) = rest.split_first_chunk::<8>() {
        let size = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
        let part = &body[..size.min(body.len())];
        match &head[..4] {
            b"fmt " if part.len() >= 16 => format = Some(Format::read(part)?),
            // A program writing into a pipe cannot know the length, and claims too much or nothing.
            b"data" => return format.ok_or("the WAV file does not say what it holds")?.samples(if size == 0 { body } else { part }),
            _ => {}
        }
        rest = body.get(size + size % 2..).unwrap_or_default();
    }
    Err("the WAV file holds no sound".into())
}

#[derive(Clone, Copy)]
struct Format {
    channels: usize,
    float: bool,
    /// Of one sample.
    bytes: usize,
}

impl Format {
    fn read(b: &[u8]) -> Result<Format, String> {
        let short = |at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
        let rate = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        // 0xfffe: the real kind comes later.
        let kind = if short(0) == 0xfffe && b.len() >= 26 { short(24) } else { short(0) };
        let (channels, bits) = (short(2) as usize, short(14));
        let float = kind == 3;
        if channels == 0 {
            return Err("the WAV file has no channels".into());
        }
        if !matches!((kind, bits), (1, 16 | 24 | 32) | (3, 32)) {
            return Err(format!("WAV of kind {kind} with {bits} bits is not supported; ffmpeg can convert it, see longhand --help"));
        }
        if rate != RATE {
            return Err(format!("the sound has {rate} samples a second, not {RATE}; ffmpeg can convert it, see longhand --help"));
        }
        Ok(Format { channels, float, bytes: bits as usize / 8 })
    }

    fn samples(self, data: &[u8]) -> Result<Vec<f32>, String> {
        let value = |b: &[u8]| match *b {
            [a, b] => i16::from_le_bytes([a, b]) as f32 / 32768.0,
            [a, b, c] => i32::from_le_bytes([0, a, b, c]) as f32 / 2147483648.0,
            [a, b, c, d] if self.float => f32::from_le_bytes([a, b, c, d]),
            [a, b, c, d] => i32::from_le_bytes([a, b, c, d]) as f32 / 2147483648.0,
            _ => 0.0,
        };
        let moment = |m: &[u8]| m.chunks_exact(self.bytes).map(value).sum::<f32>() / self.channels as f32;
        Ok(data.chunks_exact(self.bytes * self.channels).map(moment).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(kind: u16, channels: u16, rate: u32, bits: u16, data: &[u8], size: u32) -> Vec<u8> {
        let mut f = b"RIFF\0\0\0\0WAVELIST\x03\0\0\0abc\0fmt \x10\0\0\0".to_vec();
        f.extend([kind.to_le_bytes(), channels.to_le_bytes()].concat());
        f.extend([rate.to_le_bytes(), [0; 4]].concat());
        f.extend([[0, 0], bits.to_le_bytes()].concat());
        f.extend([&b"data"[..], &size.to_le_bytes(), data].concat());
        f
    }

    #[test]
    fn every_supported_kind() {
        let two = [0x00, 0x40, 0x00, 0xc0];
        assert_eq!(samples(&file(1, 1, 16000, 16, &two, 4)).unwrap(), [0.5, -0.5]);
        assert_eq!(samples(&file(1, 2, 16000, 16, &two, u32::MAX)).unwrap(), [0.0]);
        assert_eq!(samples(&file(1, 1, 16000, 16, &two, 0)).unwrap(), [0.5, -0.5]);
        assert_eq!(samples(&file(1, 1, 16000, 24, &[0, 0, 0x40, 9], 4)).unwrap(), [0.5]);
        assert_eq!(samples(&file(1, 1, 16000, 32, &[0, 0, 0, 0xc0], 4)).unwrap(), [-0.5]);
        assert_eq!(samples(&file(3, 1, 16000, 32, &0.25f32.to_le_bytes(), 4)).unwrap(), [0.25]);
    }

    #[test]
    fn everything_else_is_an_error() {
        let good = file(1, 1, 16000, 16, &[0; 8], 8);
        for wrong in [file(1, 1, 44100, 16, &[], 0), file(1, 0, 16000, 16, &[], 0), file(6, 1, 16000, 8, &[], 0), b"ID3".to_vec(), good[..40].to_vec()] {
            assert!(samples(&wrong).is_err());
        }
        for cut in 0..good.len() {
            let _ = samples(&good[..cut]);
        }
    }
}
