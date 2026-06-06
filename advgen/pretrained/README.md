# Pretrained trajectory generator checkpoint

Place the DenseTNT checkpoint here before running full KG-ASG generation:

```text
advgen/pretrained/densetnt.bin
```

The checkpoint is intentionally not committed because it is larger than GitHub's
regular 100 MB single-file limit. The entry scripts support `--smoke_test` so a
fresh checkout can still verify imports, paths, and bundled sample data without
downloading the full checkpoint.
