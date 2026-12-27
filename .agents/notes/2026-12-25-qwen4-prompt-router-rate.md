# Bring the rows of a prompt's router nearer to the matrix units

Date: 2026-12-25

The router of a prompt does the same runs of the matrix units as Splash's kernel and took longer in another session. A count of both kernels found one difference, the way of the rows: LWIE reads twice the bytes, writes them once before, and comes back to a row only after 32 threadgroups ([QWEN4-91](../investigations/qwen4-91.md)).

- **Four forms follow from the count, all off.** `router_near` and `router_direct` keep every bit. `router_joined` keeps the exactness. `router_rounded` rounds the rows and leaves out a product.
- **Checked in the emulation only.** The scores of every mix of the forms were compared with sums in f64, and those of the first two with each other bit by bit.
- **Open.** The times on the Mac mini, with the fan at its maximum, and the fidelity gate for `router_rounded`.
