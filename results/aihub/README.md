AI Hub jobs for the three builds the guide ships (NHWC input; `_nchw` logs are an earlier
layout, not used). Made by scripts/aihub_compile.py (Step 1 commands in the README).

- dmcount_qnrf_960x544_{float,w8a8,w8a8_qio}.jobs.json: the job ids each build came from.
- jobs_status.log: every one of those jobs reported SUCCESS on AI Hub (read back with
  qai_hub.get_job(id).get_status()).
- compile_qnrf_960x544_{float,w8a8}.log end in a traceback, "Model file has not yet been
  uploaded": the script asked for the compiled model before AI Hub had stored it. The
  compile had succeeded; the TFLite files were downloaded from the same job ids afterwards.
  The float log also shows a first job with --force_channel_last_output that failed; the
  shipped float build is job jpv8772mg without that option. The _qio build has no console
  log; its job ids are in its .jobs.json.

The w8a8 and w8a8_qio builds share their ONNX and quantize jobs (j5wk41lj5, j57m97wv5);
only the compile differs. Read back from AI Hub on 2026-12-11 with
`qai_hub.get_job("j57m97wv5").calibration_dataset.download()`: 33 calibration images
(the README's `--limit 33`).

The README's Step 1 calibration snippet, run on 2026-12-11 in a scratch folder against
~/Datasets/mot/MOT16, copied exactly the 24 MOT16 files of the original calib/ folder
(same names; the 9 stock frames are the reader's own scenes in the README).

On 2026-12-24 the float and w8a8_qio builds were compiled again from the README's Step 1 commands in a
fresh Python 3.12 environment with requirements.txt: ONNX j56kln36g and jgojq31q5, quantize jp4z0vj8g,
TFLite jp1rxeq85 (float) and jgljr3ej5 (w8a8_qio), all SUCCESS. Step 2's check of that w8a8_qio build is
results/npu_vs_ref/w8a8_qio_maccpu_rebuild.json. The board runs use the builds of 2026-12-10.
