# Keep the memory of Qwen3.5 resident between requests

Metal lets the memory of an idle session go after one to two seconds, and the next request waited 150 to 180 ms for it. The first request of a load waited about 100 ms for the caches and the work space ([PREFILL-08](../investigations/prefill-08.md)).

A served model now puts all its memory in residency sets at load. [A thread](../../modules/apple-m5-pro/qwen3.5/compute/src/residency.rs) asks for them every 500 ms while no reply runs, and stops ten minutes after the last request. Asking only when a request arrives was tried first and brought back too little, because the call blocks. The thread ends before the sets and the buffers are released. `LWIE_KEEP_RESIDENT_SECONDS` sets another time, and zero gives the memory back between requests.
