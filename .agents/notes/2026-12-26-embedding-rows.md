# Leave the Qwen3.5 token table out of the GPU's wired memory

Commands bind 32,768 resident rows in place of the 248,320 of the token table, which stays mapped from the model file. [MEM-01](../investigations/mem-01.md) records the forms considered and the measurement: 0.8 to 1.0 GiB less at 10,000 and 50,000 tokens, below llama.cpp while a reply is written, prose with MTP included.

- `NativeModel::load` maps the table when its source offers a file (`ModelSource`). Another reader loads it as before.
- The drafts that eight sequences make together read the resident rows too.
- Drafts over the full vocabulary read the resident rows too. The ones that follow a token without a row are repeated once it has one.
- A draft list that began before a trim of the rows is treated the same way.
- Each sequence of a joint command repeats its own drafts. `drafts_of_two_lanes_without_rows_are_repeated_in_both` checks it on the device.
- The hidden states, replies and drafts must equal those of the resident table. `a_mapped_table_leaves_the_bits_of_a_resident_one` checks it on the device.
