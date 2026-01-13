use std::collections::HashMap;

use pyo3::ffi::PyPreConfig_InitIsolatedConfig;
use pyo3::prelude::*;
use pyo3::types::PyAny;
use pyo3::Bound;
use rayon::prelude::*;
use crate::utils::extract_string_list;

/// Compute corpus-level Word Error Rate (WER)
#[pyfunction]
pub fn mtwer<'py>(py_ref: Bound<'py, PyAny>, py_hyp: Bound<'py, PyAny>) -> PyResult<f64> {
    let refs = extract_string_list(py_ref)?;
    let hyps = extract_string_list(py_hyp)?;

    if refs.len() != hyps.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "Reference and hypothesis lists must be the same length",
        ));
    }

    // Use Rayon to parallelize the computation
    let (total_error, total_words) = refs
        .par_iter()
        .zip(hyps.par_iter())
        .map(|(r, h)| {
            let r_tokens: Vec<&str> = r.split_whitespace().collect();
            let h_tokens: Vec<&str> = h.split_whitespace().collect();

            let (r_tokens, r_spks) = filter_tag_tokens(r_tokens);
            let (h_tokens, h_spks) = filter_tag_tokens(h_tokens);
            
            let (distance, mattr) = levenshtein_distance_with_attr(&r_tokens, &h_tokens, &r_spks, &h_spks);

            (distance + mattr, r_tokens.len())
        })
        .reduce(
            || (0usize, 0usize), // Identity value for reduction
            |(dist1, words1), (dist2, words2)| (dist1 + dist2, words1 + words2), // Combine results
        );

    Ok(total_error as f64 / total_words.max(1) as f64) // Avoid divide-by-zero; returns 0.0 if ref is empty
}

fn filter_tag_tokens(tokens: Vec<&str>) -> (Vec<&str>, Vec<usize>) {
    let mut spks: Vec<usize> = vec![0; tokens.len()];

    let mut token_map: HashMap<&str, usize> = HashMap::new();
    let mut pos: Vec<(usize, usize)> = Vec::new();

    for i in 0..tokens.len() {
        if !tokens[i].contains('<') {
            continue
        }

        if !token_map.contains_key(tokens[i]) {
            token_map.insert(tokens[i], token_map.len());
        }
        let k = *token_map.get(tokens[i]).unwrap();
        pos.push((i - pos.len(), k));
    }

    for (i, spk) in pos {
        spks[i..].fill(spk);
    }

    let tokens: Vec<&str> = tokens.into_iter().filter(|s| s[0..].chars().next().unwrap() != '<').collect();

    (tokens, spks)
}

fn levenshtein_distance_with_attr(
    a: &[&str], 
    b: &[&str],
    a_speakers: &[usize],
    b_speakers: &[usize]
) -> (usize, usize) {
    let m = a.len();
    let n = b.len();
    
    if m == 0 { return (n, 0); }
    if n == 0 { return (m, 0); }
    
    let mut prev = vec![(0usize, 0usize); n + 1];
    let mut curr = vec![(0usize, 0usize); n + 1];
    
    for j in 0..=n {
        prev[j] = (j, 0);
    }
    
    for i in 1..=m {
        curr[0] = (i, 0);
        
        for j in 1..=n {
            let word_match = a[i - 1] == b[j - 1];
            let speaker_match = a_speakers[i - 1] == b_speakers[j - 1];
            
            if word_match && speaker_match {
                curr[j] = prev[j - 1];
            } else if word_match && !speaker_match {
                curr[j] = (prev[j - 1].0, prev[j - 1].1 + 1);
            } else {
                // deletion insertion substitution
                let (del_dist, del_attr) = prev[j];
                let (ins_dist, ins_attr) = curr[j - 1];
                let (sub_dist, sub_attr) = prev[j - 1];
                
                let min_dist = del_dist.min(ins_dist).min(sub_dist) + 1;
                
                // Choose minimum distance. If tie, minimum ATTR
                let attr = if del_dist + 1 == min_dist {
                    del_attr
                } else if ins_dist + 1 == min_dist {
                    ins_attr
                } else {
                    sub_attr
                };
                
                curr[j] = (min_dist, attr);
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}
