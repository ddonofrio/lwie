# Give passes of five and six rows a width of their own

A step with four drafts verifies five rows, and the engine ran them in the exact kernels of eight. The products of eight rows take 45.3 ms on the M5 Pro and those of four 30.7, so three empty rows cost most of the difference. It is the main reason why prose with four drafts generated slower than llama.cpp in report v4.

The exact kernels are now also built for five and six rows, from the same template, with their own shapes. The products of five rows take 31.6 ms, and every value keeps the bits of the one-row kernel. A joint pass takes these widths too, unless the matrix units run it. The check of the lane plan now requires the best plan of all, because a long context can make more drafts pay, not fewer.

The whole passes, the replies beside llama.cpp and the six-row kernels are not measured on the Mac yet, and the costs of both widths in the pass policy are estimates until then. [SPEC-05](../investigations/spec-05.md) has the figures and the open work.
