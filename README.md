# make-cdb

Prepare `compile_commands.json` for clangd 23 with Pixi or Conda toolchains.

```sh
make-clangd-db SOURCE DESTINATION
```

`SOURCE` and `DESTINATION` are required and must refer to different files.

- `--prefix PATH` selects the environment explicitly. By default, the tool checks the compiler path first, then `CONDA_PREFIX`.
- `--cuda-gpu-arch ARCH` sets the CUDA architecture for NVCC entries, for example `sm_89`. By default, the tool infers it from NVCC flags.

Run `make-clangd-db --help` for all options.
