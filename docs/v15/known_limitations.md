# Known limitations

- No trained SDX generative checkpoint is in the tree.
- Helper-wave modules inflate the file count; most are unwired.
- AudioDiT uses uncompressed STFT tokens.
- VideoDiT is untrained.
- Photopea live automation is blocked on a CDP bridge.
- Blender adapter falls back when Blender is missing.
- Genesis POC results are not recorded.
- Creative collaboration still does not require answers. Flow generate needs a local checkpoint. Multimodal RAG is still one retrieval pass.
- Performance numbers in this V15 pass were not remeasured on GPU.
- Legacy checkpoints still need a pickle fallback to load.
- Learned image, audio, video, and 3D quality is unmeasured. Sampler and wiring fixes do not change that.
