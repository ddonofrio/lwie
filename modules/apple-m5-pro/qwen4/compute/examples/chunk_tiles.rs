//! Counts what the routed experts of a prompt chunk compute, from recorded routes: how
//! many rows an expert gets, and how many rows of the matrix units have no token.
//!
//!     cargo run --release --example chunk_tiles -- <record folder>... [--rows 32,64,128,256,512,1024,2048]
//!
//! Every block and every whole chunk of the records counts once. `decodes` are the tiles
//! of 32 rows, each of which decodes an expert's weights. The two shares are the rows
//! without a token among those that the matrix units multiply, in sets of 16 rows, as
//! the prompt pass has them, and of 8, the fewest that they take.

use lwie_qwen4_metal::memory::EXPERT_BYTES;
use lwie_qwen4_metal::routing::{read, BLOCKS, EXPERTS, USED};
use std::error::Error;
use std::path::Path;

/// Rows of a tile of the prompt pass, which shares one decode.
const TILE: usize = 32;

#[derive(Default)]
struct Count {
    /// Chunks of a block.
    chunks: usize,
    experts: usize,
    /// Experts with 1 or 2 rows, 3 to 8, 9 to 16, 17 to 32, and more.
    by_rows: [usize; 5],
    decodes: usize,
    sets: [usize; 2],
}

impl Count {
    fn add(&mut self, rows: usize) {
        self.experts += 1;
        self.by_rows[[2, 8, 16, 32]
            .iter()
            .take_while(|&&most| rows > most)
            .count()] += 1;
        self.decodes += rows.div_ceil(TILE);
        self.sets[0] += rows.div_ceil(16);
        self.sets[1] += rows.div_ceil(8);
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut sizes = vec![32, 64, 128, 256, 512, 1024, 2048];
    let (mut folders, mut arguments) = (Vec::new(), std::env::args().skip(1));
    while let Some(argument) = arguments.next() {
        if argument == "--rows" {
            sizes = arguments
                .next()
                .ok_or("--rows needs a value")?
                .split(',')
                .map(str::parse)
                .collect::<Result<_, _>>()?;
        } else {
            folders.push(argument);
        }
    }
    if folders.is_empty() || sizes.contains(&0) {
        return Err("Pass at least one folder of recorded routes, and sizes above 0".into());
    }
    let sessions = folders
        .iter()
        .map(|folder| read(Path::new(folder)))
        .collect::<Result<Vec<_>, _>>()?;
    println!("rows\tchunks\texperts\trows an expert\t1-2\t3-8\t9-16\t17-32\tmore\tdecodes\tMB of weights\tempty of 16 %\tempty of 8 %");
    for rows in sizes {
        let mut count = Count::default();
        for session in sessions.iter().flatten() {
            for first in (0..session.tokens.len() / rows).map(|chunk| chunk * rows) {
                for block in 0..BLOCKS {
                    let mut uses = [0; EXPERTS];
                    (first..first + rows)
                        .flat_map(|token| session.chosen(token, block))
                        .for_each(|&expert| uses[usize::from(expert)] += 1);
                    count.chunks += 1;
                    uses.into_iter()
                        .filter(|&rows| rows > 0)
                        .for_each(|rows| count.add(rows));
                }
            }
        }
        if count.chunks == 0 {
            println!("{rows}\t0");
            continue;
        }
        let routes = count.chunks * rows * USED;
        let mean = |all: usize| all as f64 / count.chunks as f64;
        let empty = |sets: usize, size: usize| 100.0 * (1.0 - routes as f64 / (sets * size) as f64);
        print!(
            "{rows}\t{}\t{:.1}\t{:.1}",
            count.chunks / BLOCKS,
            mean(count.experts),
            routes as f64 / count.experts as f64
        );
        count
            .by_rows
            .iter()
            .for_each(|&experts| print!("\t{:.1}", mean(experts)));
        println!(
            "\t{:.1}\t{:.0}\t{:.0}\t{:.0}",
            mean(count.decodes),
            mean(count.experts) * EXPERT_BYTES as f64 / 1e6,
            empty(count.sets[0], 16),
            empty(count.sets[1], 8)
        );
    }
    Ok(())
}
