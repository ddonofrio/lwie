# Leave the Qwen3.5 token table out of the GPU's wired memory

Commands bind 32,768 resident rows in place of the 248,320 of the token table, which stays mapped from the model file. [MEM-01](../investigations/mem-01.md) records the forms considered, the calculated saving of 0.87 GiB and what the device must confirm.

- `NativeModel::load` maps the table when its source offers a file (`ModelSource`). Another reader loads it as before.
- The drafts that eight sequences make together read the resident rows too.
- The device run also places the passing peaks of 0.3 GiB in time.
- A draft list that began before a trim of the rows reads the mapped table.
- The hidden states, replies and drafts must equal those of the resident table. `a_mapped_table_leaves_the_bits_of_a_resident_one` checks it on the device.
- The turn on the Mac is one request with MTP beside main and one without, after the device checks.
