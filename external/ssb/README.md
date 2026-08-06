# Generating Data

First ensure the CMake project is built. Then run the following commands:

```shell
python3 util.py gen 10
python3 util.py transform 10
python3 util.py sort 10
```

# Acknowledgements

- `./dbgen`: [Star Schema Benchmark](https://www.cs.umb.edu/~poneil/StarSchemaB.PDF), with source code from [here](https://github.com/vadimtk/ssb-dbgen).
- `./gpudb`: [The Yin and Yang of Processing Data Warehousing Queries on GPU Devices](https://www.vldb.org/pvldb/vol6/p817-yuan.pdf), with source code from [here](https://github.com/anilshanbhag/GPUDB).
- `./util.py`, `./gpudb/convert.py`: [FastLanesGPU](https://github.com/cwida/FastLanesGPU).
