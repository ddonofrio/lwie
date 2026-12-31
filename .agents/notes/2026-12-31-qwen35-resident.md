# Keep the memory of Qwen3.5 resident between requests

Metal lets the memory of an idle session go after one to two seconds, and the next request waited 150 to 180 ms for it ([PREFILL-08](../investigations/prefill-08.md)).

A served model now puts all its memory in residency sets. From the first request on, [a thread](../../modules/apple-m5-pro/qwen3.5/compute/src/residency.rs) asks for them every 500 ms while no reply runs, until the model unloads. The maintainer chose no limit of time, as in oMLX, over three minutes, the default of llama.cpp. Asking only when a request arrives was tried first and brought back too little, because the call blocks. The thread ends before the sets and the buffers are released. `LWIE_KEEP_RESIDENT_SECONDS` sets a limit after the last request, and zero gives the memory back between requests.

Asking at load made the first request about 100 ms shorter, but a loaded model that had served nothing then held 3.8 GiB more than before. So nothing is asked until a request comes. From then on about 12 GiB stay wired and other programs cannot take them.

Qwen4 had the same requests with a fixed end 10 minutes after the last command ([QWEN4-58](../investigations/qwen4-58.md)). It now takes the same default and setting. There they cost 6% to 7% of a processor core for as long as the model is loaded.
