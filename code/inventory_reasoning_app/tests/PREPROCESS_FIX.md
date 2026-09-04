# MobileCLIP preprocessing correction

Baseline backup commit: `21dc76d`. Git excludes models, datasets, outputs,
virtual environments and local credentials/configuration.

Query crops and reference images now receive centered white square padding
before the official resize/center crop/normalization. This preserves the full
aspect ratio and silhouette, including ends of long tools. The padding transform
is included in the cache fingerprint, invalidating old prototype embeddings.
Qwen processing, model weights and fusion alpha are unchanged.

Validation: all 5 contract tests pass, including portrait, landscape, square and
odd-size input geometry, white padding, unchanged pixels and cache invalidation.
Real inference on the four saved SAM crops from test/3.jpeg rebuilt 179
prototypes (6 lack images), with fusion alpha unchanged at 0.5.

Restart an already-running WebUI to load the new code. This input correction
does not establish general classification accuracy or confirm invisible specs.
