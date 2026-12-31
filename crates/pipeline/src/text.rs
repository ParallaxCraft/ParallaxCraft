//! The text of a file that the user wrote, or saved from the output of a program.

use std::io::{Error, ErrorKind, Result};

/// The text of the bytes of a file: UTF-8 with or without a byte order mark, or UTF-16 with one,
/// as `>` of Windows PowerShell 5.1 writes it. The mark is not part of the text. Bytes that are
/// not in the encoding are refused, never replaced.
pub fn decode_text(bytes: &[u8]) -> Result<String> {
    let bad = |encoding: &str| Error::new(ErrorKind::InvalidData, format!("the text is not {encoding}"));
    let utf16 = |rest: &[u8], unit: fn([u8; 2]) -> u16| {
        let (pairs, odd) = rest.as_chunks::<2>();
        let units: Vec<u16> = pairs.iter().copied().map(unit).collect();
        String::from_utf16(&units).ok().filter(|_| odd.is_empty()).ok_or_else(|| bad("UTF-16"))
    };
    match bytes {
        [0xFF, 0xFE, rest @ ..] => utf16(rest, u16::from_le_bytes),
        [0xFE, 0xFF, rest @ ..] => utf16(rest, u16::from_be_bytes),
        [0xEF, 0xBB, 0xBF, rest @ ..] | rest => {
            std::str::from_utf8(rest).map(str::to_owned).map_err(|_| bad("UTF-8"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One text in each encoding that Windows programs save reads the same, with no byte order
    /// mark left in front of it.
    #[test]
    fn a_text_reads_the_same_in_every_encoding() {
        let text = "größe 𝄞\r\n";
        let utf16 = |unit: fn(u16) -> [u8; 2]| text.encode_utf16().flat_map(unit).collect::<Vec<u8>>();
        for bytes in [
            text.as_bytes().to_vec(),
            [b"\xEF\xBB\xBF", text.as_bytes()].concat(),
            [b"\xFF\xFE".to_vec(), utf16(u16::to_le_bytes)].concat(),
            [b"\xFE\xFF".to_vec(), utf16(u16::to_be_bytes)].concat(),
        ] {
            assert_eq!(decode_text(&bytes).unwrap(), text, "{bytes:02x?}");
        }
    }

    /// Bytes in no such encoding are refused, not read as other characters: an ANSI file, a
    /// UTF-16 file cut inside a unit, and one cut inside a surrogate pair.
    #[test]
    fn bytes_that_are_not_text_are_refused() {
        for (bytes, says) in [
            (&b"gr\xF6\xDFe"[..], "not UTF-8"),
            (b"\xEF\xBB\xBFgr\xF6\xDFe", "not UTF-8"),
            (b"\xFF\xFEa\0b", "not UTF-16"),
            (b"\xFE\xFF\xD8\x34", "not UTF-16"),
        ] {
            let e = decode_text(bytes).unwrap_err().to_string();
            assert!(e.contains(says), "{bytes:02x?}: {e}");
        }
    }
}
