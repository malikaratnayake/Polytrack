# Running on a cluster

Polytrack needs no display. On the cluster:

```bash
pip install "polytrack @ git+https://github.com/malikaratnayake/Polytrack"
polytrack init site_a.yaml --videos /data/site_a --output /scratch/site_a --model bees.pt
polytrack check site_a.yaml
```

Use the copy of [`examples/run_tracking.slurm`](../examples/run_tracking.slurm)
as a job script; its last step is `polytrack run site_a.yaml`.

- **Time limits.** When the limit is reached, Polytrack saves the tracks found so
  far and ends with code 143. Submit the same job again: finished videos are
  skipped and the interrupted one is done again.
- **Several videos at once.** The GPU is idle for much of each video, so try
  `--workers 2` and raise `--cpus-per-task`. With several GPUs, add
  `--gpu-ids 0,1`.
- **Did it work?** `polytrack status site_a.yaml` lists every video. The exit
  code is 1 if any video failed; the end of the log says which, and why.
- **Two jobs, one folder.** A video that another job is working on is refused, so
  results are never mixed. To split a batch over jobs, give each its own videos.
- **`libGL.so.1` is missing:** load your cluster's OpenGL module, or ask for the
  `libgl1` package.
