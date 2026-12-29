//! The routed experts of a prompt chunk on the device: the sort of the routes, the
//! tiles of a part, the two products and the sum. `experts.metal` explains them.

use super::{places, ExpertForm, Part, EXPERTS_SOURCE, EXPERT_TILES_SOURCE};
use crate::expert_step::pairs;
use crate::expert_store::SLOTS_SOURCE;
use crate::metal::{Buffer, Command, Device, Library, Pipeline, View};
use std::io;

/// Words before the tiles of a `Work` of experts.metal.
const TILE_COUNTS: usize = 12;

/// The two products, for the experts of the store or those of a room.
struct Products {
    inputs: Pipeline,
    outputs: Pipeline,
}

pub struct PromptExperts {
    form: ExpertForm,
    sort: Pipeline,
    /// Threadgroups of the sort.
    sort_groups: usize,
    tiles: Pipeline,
    sum: Pipeline,
    /// Of the store, and of a room.
    products: [Products; 2],
    pairs: Buffer,
}

/// The rows of a chunk and what their experts leave.
pub struct Operands<'a> {
    pub rows: usize,
    /// The rows in BF16.
    pub input: &'a View,
    /// The experts of each row and their weights, with that of the shared expert last.
    pub chosen: &'a View,
    pub weights: &'a View,
    /// What `encode_sort` writes: 257 words, and 16 bits a route.
    pub firsts: &'a View,
    pub routes: &'a View,
    /// `work_bytes`, `hidden_bytes` and `output_bytes`.
    pub work: &'a View,
    pub hidden: &'a View,
    pub outputs: &'a View,
    /// The output of the block, f32.
    pub output: &'a View,
}

/// The list of tiles, the product with gate and up, and the one with down.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Tiles,
    Inputs,
    Outputs,
}

impl PromptExperts {
    /// `spread_sort` shares the sort among 32 threadgroups, with the same result.
    pub fn new(device: &Device, form: ExpertForm, spread_sort: bool) -> io::Result<Self> {
        if let Some(problem) = form.problem() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, problem));
        }
        let [stored, staged] = [
            Self::library(device, form, 4)?,
            Self::library(device, form, 0)?,
        ];
        let products = |library: &Library| {
            let [(inputs, input_threads), (outputs, output_threads)] = form.kernels();
            io::Result::Ok(Products {
                inputs: library.pipeline(inputs, input_threads)?,
                outputs: library.pipeline(outputs, output_threads)?,
            })
        };
        Ok(Self {
            form,
            sort: stored.pipeline(
                if spread_sort {
                    "lwie_prompt_sort_spread"
                } else {
                    "lwie_prompt_sort"
                },
                256,
            )?,
            sort_groups: if spread_sort { 32 } else { 1 },
            tiles: stored.pipeline("lwie_prompt_tiles", 256)?,
            sum: stored.pipeline("lwie_prompt_experts_sum", 128)?,
            products: [products(&stored)?, products(&staged)?],
            pairs: device.buffer_of(&pairs())?,
        })
    }

    /// The kernels over the order of the store, 4, or of the file, 0.
    pub(crate) fn library(device: &Device, form: ExpertForm, layout: i64) -> io::Result<Library> {
        let source = format!(
            "{SLOTS_SOURCE}{}\n{EXPERTS_SOURCE}\n{EXPERT_TILES_SOURCE}",
            include_str!("../expert_pass.metal")
        );
        let mut macros = vec![("LAYOUT", layout)];
        macros.extend(form.macros());
        device.library(&source, &macros)
    }

    pub fn form(&self) -> ExpertForm {
        self.form
    }

    pub fn work_bytes(form: ExpertForm, rows: usize) -> usize {
        (TILE_COUNTS + 3 * places(rows, form.sets)) * size_of::<u32>()
    }

    /// Sorts the routes of a chunk by expert.
    pub fn encode_sort(
        &self,
        command: &mut Command,
        chosen: &View,
        firsts: &View,
        routes: &View,
        rows: usize,
    ) {
        command.dispatch(
            &self.sort,
            &[chosen, firsts, routes],
            &[rows as u32],
            self.sort_groups,
        );
    }

    /// Runs the experts of a part: `chunks` finds those of the store, and `room` has
    /// the others. With `sums` it adds them, and no expert with a smaller number may be left.
    pub fn encode(
        &self,
        command: &mut Command,
        part: &Part,
        chunks: &View,
        room: Option<&View>,
        operands: &Operands<'_>,
        sums: bool,
    ) -> io::Result<()> {
        for stage in [Stage::Tiles, Stage::Inputs, Stage::Outputs] {
            if stage != Stage::Tiles {
                command.barrier();
            }
            self.encode_stage(command, stage, part, chunks, room, operands)?;
        }
        if sums {
            command.barrier();
            self.encode_sum(command, part, operands);
        }
        Ok(())
    }

    /// One of the three stages of `encode`, which reads what the one before wrote.
    pub fn encode_stage(
        &self,
        command: &mut Command,
        stage: Stage,
        part: &Part,
        chunks: &View,
        room: Option<&View>,
        operands: &Operands<'_>,
    ) -> io::Result<()> {
        let Operands {
            rows,
            input,
            firsts,
            routes,
            work,
            hidden,
            outputs,
            ..
        } = *operands;
        let words = part.words(rows, self.form.sets);
        if stage == Stage::Tiles {
            command.dispatch(&self.tiles, &[firsts, work], &words, 1);
            return Ok(());
        }
        // A part without a room binds the input there, which no kernel of the store reads.
        let staged = room.unwrap_or(input);
        for (kind, runs) in [part.stored(), room.is_some()].into_iter().enumerate() {
            if !runs {
                continue;
            }
            let groups = |product: usize| work.part((2 * kind + product) * 12, 12);
            let own = &self.products[kind];
            if stage == Stage::Inputs {
                let views = [
                    chunks,
                    staged,
                    input,
                    routes,
                    work,
                    hidden,
                    &self.pairs.whole(),
                ];
                command.dispatch_indirect(&own.inputs, &views, &words, &groups(0)?);
            } else {
                command.dispatch_indirect(
                    &own.outputs,
                    &[chunks, staged, hidden, routes, work, outputs],
                    &words,
                    &groups(1)?,
                );
            }
        }
        Ok(())
    }

    /// Adds the experts of a part into the output of the block.
    pub fn encode_sum(&self, command: &mut Command, part: &Part, operands: &Operands<'_>) {
        let Operands {
            rows,
            chosen,
            weights,
            outputs,
            output,
            ..
        } = *operands;
        command.dispatch(
            &self.sum,
            &[chosen, weights, outputs, output],
            &part.words(rows, self.form.sets),
            rows,
        );
    }
}
