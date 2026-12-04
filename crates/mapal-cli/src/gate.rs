//! `mapal test`'s composed-bound gate (ADR-0041 D3, ADR-0049 D1): the
//! compiled realization's printed text against the exact face's, each float
//! print by [`mapal_ir::face_admits`] with its composed bound and, past the
//! format's range, its values (`mapal_interp::Bound::past`) — the gate every
//! default-face check shares, read from the bounds themselves rather than
//! their printed shape.

use mapal_interp::Bound;

/// `got` against `exact` token by token, `bounds` one a print in print
/// order: a float print by [`mapal_ir::face_admits`]; a string, an integer
/// or a bool byte-equal (no deviation on any face). `Some(why)` at the first
/// token that fails.
pub(crate) fn composed_gate(exact: &str, got: &str, bounds: &[Bound]) -> Option<String> {
    // Each exact token's print: a float's bound, else `None` (a text print:
    // one entry per whitespace token of its text).
    let mut per: Vec<Option<&Bound>> = Vec::new();
    for b in bounds {
        match &b.text {
            Some(t) => per.extend(t.split_whitespace().map(|_| None)),
            None => per.push(Some(b)),
        }
    }
    let (w, g): (Vec<&str>, Vec<&str>) = (
        exact.split_whitespace().collect(),
        got.split_whitespace().collect(),
    );
    if w.len() != g.len() || per.len() != w.len() {
        return Some(format!("{} tokens, want {}", g.len(), w.len()));
    }
    w.iter().zip(&g).zip(&per).find_map(|((x, y), b)| {
        let ok = match (b, x.parse::<f64>(), y.parse::<f64>()) {
            (Some(b), Ok(p), Ok(q)) => mapal_ir::face_admits(q, p, b.total, b.past.as_ref()),
            _ => x == y,
        };
        (!ok).then(|| match b {
            Some(b) => format!(
                "{y} vs {x} beyond {:e}{}",
                b.total,
                b.past
                    .map(|v| format!(" (past the range: {})", v.token()))
                    .unwrap_or_default()
            ),
            None => format!("{y} != {x}"),
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mapal_ir::FaceValues;

    fn float(total: f64, past: Option<FaceValues>, newline: bool) -> Bound {
        Bound {
            total,
            past,
            newline,
            ..Bound::default()
        }
    }

    fn text(t: &str, newline: bool) -> Bound {
        Bound {
            text: Some(t.to_string()),
            newline,
            ..Bound::default()
        }
    }

    /// Inside the range D2 numerically (the last bits a realization moves);
    /// past it the values (`face_admits`; as `run_bound` gives them, each
    /// end widened by an `f32` print's own rounding): a finite fused value
    /// against the exact face's infinity where the values hold it, never the
    /// other infinity or `NaN`; text and integers byte-equal.
    #[test]
    fn floats_by_face_admits_text_by_bytes() {
        let bounds = [
            text("y", false),
            float(1e33, None, true),
            float(
                0.0,
                Some(
                    FaceValues {
                        lo: 3.3e38,
                        hi: f64::from(f32::MAX),
                        pinf: true,
                        ..FaceValues::NONE
                    }
                    .printed(2f64.powi(-24), 2f64.powi(-150)),
                ),
                true,
            ),
            text("0e0", true),
        ];
        let exact = "y -3.2623826e35\ninf\n7\n";
        assert_eq!(composed_gate(exact, exact, &bounds), None);
        let last_bits = "y -3.2599917e35\n340282350000000000000000000000000000000\n7\n";
        assert_eq!(composed_gate(exact, last_bits, &bounds), None);
        for bad in [
            "y -3.2e36\ninf\n7\n",
            "y -3.2623826e35\n-inf\n7\n",
            "y -3.2623826e35\nNaN\n7\n",
            "y -3.2623826e35\n1\n7\n",
            "y -3.2623826e35\ninf\n8\n",
            "x -3.2623826e35\ninf\n7\n",
            "y -3.2623826e35\ninf\n",
        ] {
            assert!(composed_gate(exact, bad, &bounds).is_some(), "{bad}");
        }
    }
}
