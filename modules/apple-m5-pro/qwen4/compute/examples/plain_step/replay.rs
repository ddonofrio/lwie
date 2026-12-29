//! The passes in which `score` reads a text.

use lwie_qwen4_metal::dense_product::MOST_ROWS;
use serde_json::Value;

/// The rows of a pass before they have tokens, as a generation recorded them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shape {
    pub parents: Vec<Option<usize>>,
    /// The path that stays in the text.
    pub kept: Vec<usize>,
}

impl Shape {
    /// From `{"parents": [-1, 0, 0], "kept": [0, 2]}`. Other fields do not count.
    fn read(value: &Value) -> Option<Self> {
        let numbers = |name| {
            value[name]
                .as_array()?
                .iter()
                .map(Value::as_i64)
                .collect::<Option<Vec<i64>>>()
        };
        let parents = numbers("parents")?
            .into_iter()
            .map(|parent| {
                if parent == -1 {
                    Some(None)
                } else {
                    usize::try_from(parent).ok().map(Some)
                }
            })
            .collect::<Option<Vec<_>>>()?;
        let kept: Vec<_> = numbers("kept")?
            .into_iter()
            .map(|row| usize::try_from(row).ok())
            .collect::<Option<_>>()?;
        let earlier = parents
            .iter()
            .enumerate()
            .all(|(row, parent)| parent.map_or(row == 0, |parent| parent < row));
        let path = kept.first() == Some(&0)
            && kept.last()? < &parents.len()
            && kept
                .windows(2)
                .all(|pair| parents.get(pair[1]) == Some(&Some(pair[0])));
        (earlier && path && parents.len() <= MOST_ROWS).then_some(Self { parents, kept })
    }

    /// Each line of JSON is a reply with the index of its `prompt` and its `passes`.
    /// Gives the passes of all the replies to each of the prompts, in order.
    pub fn read_all(lines: &str, prompts: usize) -> Result<Vec<Vec<Self>>, String> {
        let mut all = vec![Vec::new(); prompts];
        for (index, line) in lines
            .lines()
            .enumerate()
            .filter(|(_, line)| !line.trim().is_empty())
        {
            let wrong = |what: &str| format!("Line {} of the passes {what}", index + 1);
            let value: Value = serde_json::from_str(line)
                .map_err(|error| wrong(&format!("is no JSON: {error}")))?;
            let prompt = value["prompt"]
                .as_u64()
                .ok_or_else(|| wrong("names no prompt"))?;
            let own = all
                .get_mut(prompt as usize)
                .ok_or_else(|| wrong(&format!("is for prompt {prompt}, which has no text")))?;
            for (pass, value) in value["passes"]
                .as_array()
                .ok_or_else(|| wrong("has no passes"))?
                .iter()
                .enumerate()
            {
                own.push(Self::read(value).ok_or_else(|| {
                    wrong(&format!(
                        "has no tree with a kept path from row 0 in pass {pass}"
                    ))
                })?);
            }
        }
        match all.iter().position(Vec::is_empty) {
            Some(text) => Err(format!("No line has passes for text {text}")),
            None => Ok(all),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Pass {
    pub tokens: Vec<u32>,
    pub parents: Vec<Option<usize>>,
    pub kept: Vec<usize>,
}

impl Pass {
    fn chain(tokens: &[u32]) -> Self {
        let rows = 0..tokens.len();
        Self {
            tokens: tokens.to_vec(),
            parents: rows.clone().map(|row| row.checked_sub(1)).collect(),
            kept: rows.collect(),
        }
    }
}

/// The text in chains of `rows` tokens.
pub fn chains(text: &[u32], rows: usize) -> Vec<Pass> {
    text.chunks(rows).map(Pass::chain).collect()
}

/// The likely tokens after each prefix of a text, from the length of its prompt
/// on: the lines of `fidelity.py choices` for the text `index`.
pub fn choices(
    lines: &str,
    index: usize,
    prompt: usize,
    length: usize,
) -> Result<Vec<Vec<u32>>, String> {
    let mut all = vec![Vec::new(); length - prompt];
    for line in lines.lines() {
        let numbers = line
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<Vec<u32>, _>>()
            .map_err(|error| format!("The choices: {error}"))?;
        if let [text, prefix, tokens @ ..] = numbers.as_slice() {
            if *text as usize == index {
                if let Some(own) = (*prefix as usize)
                    .checked_sub(prompt)
                    .and_then(|at| all.get_mut(at))
                {
                    *own = tokens.to_vec();
                }
            }
        }
    }
    match all.iter().position(|tokens| tokens.len() < MOST_ROWS) {
        Some(at) => Err(format!(
            "The choices have fewer than {MOST_ROWS} tokens after token {} of text {index}",
            prompt + at
        )),
        None => Ok(all),
    }
}

/// The text in passes of these shapes, from the last token of the prompt on, where
/// a generation starts. The tokens before it come one by one. The kept rows have the
/// tokens of the text. A refused row has the likeliest token at its own place in the
/// text that is neither the text's nor that of another child of the same row. After
/// the last shape comes the first again, and a chain ends the text.
pub fn replay(text: &[u32], prompt: usize, shapes: &[Shape], choices: &[Vec<u32>]) -> Vec<Pass> {
    let mut passes = chains(&text[..prompt - 1], 1);
    let mut at = prompt - 1;
    for shape in shapes.iter().cycle() {
        if shape.kept.len() > text.len() - at {
            break;
        }
        let mut depths: Vec<usize> = Vec::with_capacity(shape.parents.len());
        let mut tokens = Vec::with_capacity(shape.parents.len());
        for (row, &parent) in shape.parents.iter().enumerate() {
            let depth = parent.map_or(0, |parent| depths[parent] + 1);
            depths.push(depth);
            tokens.push(if shape.kept.contains(&row) {
                text[at + depth]
            } else {
                // Past the end of the text the last choices serve again.
                let place = (at + depth).min(text.len() - 1);
                let before = (0..row)
                    .filter(|other| shape.parents[*other] == parent && !shape.kept.contains(other))
                    .count();
                *choices[place - prompt]
                    .iter()
                    .filter(|&&token| token != text[place])
                    .nth(before)
                    .expect("a pass has fewer refused rows than a place has choices")
            });
        }
        passes.push(Pass {
            tokens,
            parents: shape.parents.clone(),
            kept: shape.kept.clone(),
        });
        at += shape.kept.len();
    }
    passes.extend(chains(&text[at..], MOST_ROWS));
    passes
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINES: &str = r#"{"prompt": 1, "seed": 5, "passes": [{"parents": [-1], "kept": [0]}]}
{"prompt": 0, "passes": [{"parents": [-1, 0, 0, 2, 2, 0], "kept": [0, 2], "missing": 3}, {"parents": [-1, 0], "kept": [0]}]}

{"prompt": 1, "passes": [{"parents": [-1, 0], "kept": [0, 1]}]}"#;

    #[test]
    fn the_replies_to_a_prompt_join() {
        let all = Shape::read_all(LINES, 2).unwrap();
        assert_eq!(
            all[0][0],
            Shape {
                parents: vec![None, Some(0), Some(0), Some(2), Some(2), Some(0)],
                kept: vec![0, 2]
            }
        );
        assert_eq!(
            all[1]
                .iter()
                .map(|shape| shape.kept.len())
                .collect::<Vec<_>>(),
            [1, 2]
        );
        assert!(
            Shape::read_all(LINES, 1).is_err(),
            "a prompt without a text"
        );
        assert!(Shape::read_all(LINES, 3).is_err(), "a text without passes");
    }

    #[test]
    fn a_shape_is_one_tree_with_a_kept_path_from_its_root() {
        let rows = MOST_ROWS as i64;
        let wide: Vec<_> = (0..=rows).map(|row| row - 1).collect();
        for (parents, kept) in [
            (vec![], vec![]),
            (vec![-1], vec![]),
            (vec![-1, -1], vec![0]),
            (vec![-1, 1], vec![0]),
            (vec![-1, -2], vec![0]),
            (vec![-1, 0, 1], vec![0, 2]),
            (vec![-1, 0], vec![1]),
            (vec![-1, 0], vec![0, 1, 2]),
            (wide, vec![0]),
        ] {
            assert_eq!(
                Shape::read(&serde_json::json!({"parents": parents, "kept": kept})),
                None,
                "{parents:?} {kept:?}"
            );
        }
    }

    #[test]
    fn a_replay_reads_the_text_once_and_guesses_beside_it() {
        let text: Vec<u32> = (10..20).collect();
        // After each prefix the text's own token is the second choice.
        let choices: Vec<Vec<u32>> = (3..10)
            .map(|place| {
                [100 + place, 10 + place]
                    .into_iter()
                    .chain(200..220)
                    .collect()
            })
            .collect();
        let shapes = Shape::read_all(LINES, 2).unwrap();
        let passes = replay(&text, 3, &shapes[0], &choices);
        let kept: Vec<_> = passes
            .iter()
            .flat_map(|pass| pass.kept.iter().map(|&row| pass.tokens[row]))
            .collect();
        assert_eq!(kept, text);
        assert_eq!(passes[..2], [Pass::chain(&[10]), Pass::chain(&[11])]);
        // Row 1 stands at token 3, the rows below row 2 at token 4.
        assert_eq!(passes[2].tokens, [12, 103, 13, 104, 200, 200]);
        assert_eq!(passes[3].tokens, [14, 105]);
        assert_eq!(passes.last().unwrap().kept.len(), 2);
        assert!(passes
            .iter()
            .all(|pass| pass.tokens.len() == pass.parents.len()));
    }

    #[test]
    fn a_replay_ends_where_the_text_ends() {
        let text: Vec<u32> = (10..15).collect();
        let choices = vec![(0..30).collect::<Vec<u32>>(); 2];
        let shape = Shape {
            parents: vec![None, Some(0), Some(1), Some(2)],
            kept: vec![0, 1, 2],
        };
        let passes = replay(&text, 3, std::slice::from_ref(&shape), &choices);
        assert_eq!(passes.last().unwrap().tokens, [12, 13, 14, 0]);
        // One token is left, fewer than the shape keeps.
        let choices = vec![(0..30).collect::<Vec<u32>>(); 3];
        assert_eq!(
            replay(&[10, 11, 12, 13, 14, 15], 3, &[shape], &choices)
                .last()
                .unwrap(),
            &Pass::chain(&[15])
        );
    }

    #[test]
    fn the_choices_cover_every_scored_prefix() {
        let line = |text: usize, prefix: usize| {
            format!(
                "{text} {prefix} {}\n",
                (0..20)
                    .map(|token| (token + prefix as u32).to_string())
                    .collect::<Vec<_>>()
                    .join(" ")
            )
        };
        let lines = [line(0, 2), line(1, 3), line(1, 2)].concat();
        let own = choices(&lines, 1, 2, 4).unwrap();
        assert_eq!((own.len(), own[0][0], own[1][0]), (2, 2, 3));
        assert!(choices(&lines, 0, 2, 4).is_err());
    }
}
