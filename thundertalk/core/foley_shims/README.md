Stand-ins put on `sys.path` only inside the HunyuanVideo-Foley worker
(`core/foley_worker.py`). The upstream DAC audio VAE imports `audiotools`
(descript-audiotools) and `argbind` at module level, but inference only uses
`DAC.decode`, which is plain PyTorch. The real packages would pull TensorBoard,
gRPC and Matplotlib into the download for names that are never called. These
modules provide just those names; calling anything else raises.
