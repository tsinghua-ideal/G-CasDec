#include <iostream>

#include <boost/program_options.hpp>

#include "casdec/util/benchmark.hpp"
#include "casdec/util/cuda.hpp"
#include "casdec/util/tool.hpp"

#include "common.hpp"
#include "kernel.cuh"

template <int BLOCK_THREADS, int ITEMS_PER_THREAD>
__global__ void runBinKernel(unsigned long long *global_sum,
                             uint *col_block_start,
                             size_t col_block_start_stride, uint *col_data,
                             size_t col_data_stride, int num_entries) {
  col_block_start += blockIdx.y * col_block_start_stride;
  col_data += blockIdx.y * col_data_stride;

  typedef cub::BlockReduce<int, BLOCK_THREADS> BlockReduceInt;

  int tile_size = BLOCK_THREADS * ITEMS_PER_THREAD;
  int tile_idx = blockIdx.x;
  int tile_offset = tile_idx * tile_size;

  // Allocate shared memory for BlockLoad
  __shared__ union TempStorage {
    uint shared_buffer[750];
    typename BlockReduceInt::TempStorage reduce;
  } temp_storage;

  // Load a segment of consecutive items that are blocked across threads
  int col_block[ITEMS_PER_THREAD];

  int num_tiles = (num_entries + tile_size - 1) / tile_size;
  int num_tile_items = tile_size;
  bool is_last_tile = false;
  if (tile_idx == num_tiles - 1) {
    num_tile_items = num_entries - tile_offset;
    is_last_tile = true;
  }

  LoadBinPack<BLOCK_THREADS, ITEMS_PER_THREAD>(
      col_block_start, col_data, temp_storage.shared_buffer, col_block,
      is_last_tile, num_tile_items);

  __syncthreads();

  unsigned long long sum = 0;
  for (int i = 0; i < ITEMS_PER_THREAD; i++)
    sum += col_block[i];
  /*col_block[0] + col_block[1] + col_block[2] + col_block[3];*/
  unsigned long long aggregate = BlockReduceInt(temp_storage.reduce).Sum(sum);

  __syncthreads();

  if (threadIdx.x == 0) {
    atomicAdd(global_sum, aggregate);
  }
}

void runBin(size_t num_reps, uint *col_block_start,
            size_t col_block_start_stride, uint *col_data,
            size_t col_data_stride, int num_items,
            unsigned long long *global_sum, cudaStream_t stream) {
  const int tile_size = 512;
  runBinKernel<128, 4>
      <<<dim3((num_items + tile_size - 1) / tile_size, num_reps), 128, 0,
         stream>>>(global_sum, col_block_start, col_block_start_stride,
                   col_data, col_data_stride, num_items);
}

template <int BLOCK_THREADS, int ITEMS_PER_THREAD>
__global__ void runDBinKernel(unsigned long long *global_sum,
                              uint *col_block_start,
                              size_t col_block_start_stride, uint *col_data,
                              size_t col_data_stride, int num_entries) {
  col_block_start += blockIdx.y * col_block_start_stride;
  col_data += blockIdx.y * col_data_stride;

  typedef cub::BlockReduce<int, BLOCK_THREADS> BlockReduceInt;

  int tile_size = BLOCK_THREADS * ITEMS_PER_THREAD;
  int tile_idx = blockIdx.x;
  int tile_offset = tile_idx * tile_size;

  __shared__ union TempStorage {
    uint shared_buffer[750];
    typename BlockReduceInt::TempStorage reduce;
  } temp_storage;

  // Load a segment of consecutive items that are blocked across threads
  int col_block[ITEMS_PER_THREAD];

  int num_tiles = (num_entries + tile_size - 1) / tile_size;
  int num_tile_items = tile_size;
  bool is_last_tile = false;
  if (tile_idx == num_tiles - 1) {
    num_tile_items = num_entries - tile_offset;
    is_last_tile = true;
  }

  LoadDBinPack<BLOCK_THREADS, ITEMS_PER_THREAD>(
      col_block_start, col_data, temp_storage.shared_buffer, col_block,
      is_last_tile, num_tile_items);

  __syncthreads();

  unsigned long long sum = 0;
  for (int i = 0; i < ITEMS_PER_THREAD; i++)
    sum += col_block[i];
  /*col_block[0] + col_block[1] + col_block[2] + col_block[3];*/
  unsigned long long aggregate = BlockReduceInt(temp_storage.reduce).Sum(sum);

  __syncthreads();

  if (threadIdx.x == 0) {
    atomicAdd(global_sum, aggregate);
  }
}

void runDBin(size_t num_reps, uint *col_block_start,
             size_t col_block_start_stride, uint *col_data,
             size_t col_data_stride, int num_items,
             unsigned long long *global_sum, cudaStream_t stream) {
  const int tile_size = 512;
  runDBinKernel<128, 4>
      <<<dim3((num_items + tile_size - 1) / tile_size, num_reps), 128, 0,
         stream>>>(global_sum, col_block_start, col_block_start_stride,
                   col_data, col_data_stride, num_items);
}

template <int BLOCK_THREADS, int ITEMS_PER_THREAD>
__global__ void runRBinKernel(unsigned long long *global_sum,
                              uint *val_block_start,
                              size_t val_block_start_stride, uint *val_data,
                              size_t val_data_stride, uint *rl_block_start,
                              size_t rl_block_start_stride, uint *rl_data,
                              size_t rl_data_stride, int num_entries) {
  val_block_start += blockIdx.y * val_block_start_stride;
  val_data += blockIdx.y * val_data_stride;
  rl_block_start += blockIdx.y * rl_block_start_stride;
  rl_data += blockIdx.y * rl_data_stride;

  typedef cub::BlockReduce<int, BLOCK_THREADS> BlockReduceInt;

  int tile_size = BLOCK_THREADS * ITEMS_PER_THREAD;
  int tile_idx = blockIdx.x;
  int tile_offset = tile_idx * tile_size;

  __shared__ union TempStorage {
    uint shared_buffer[1024];
    typename BlockReduceInt::TempStorage reduce;
  } temp_storage;

  // Load a segment of consecutive items that are blocked across threads
  int val_block[ITEMS_PER_THREAD];
  int rl_block[ITEMS_PER_THREAD];

  int num_tiles = (num_entries + tile_size - 1) / tile_size;
  int num_tile_items = tile_size;
  bool is_last_tile = false;
  if (tile_idx == num_tiles - 1) {
    num_tile_items = num_entries - tile_offset;
    is_last_tile = true;
  }

  LoadRBinPack<BLOCK_THREADS, ITEMS_PER_THREAD>(
      val_block_start, rl_block_start, val_data, rl_data,
      temp_storage.shared_buffer, val_block, rl_block, is_last_tile,
      num_tile_items);

  __syncthreads();

  unsigned long long sum = 0;
  for (int i = 0; i < ITEMS_PER_THREAD; i++)
    sum += val_block[i];
  /*val_block[0] + val_block[1] + val_block[2] + val_block[3];*/
  unsigned long long aggregate = BlockReduceInt(temp_storage.reduce).Sum(sum);

  __syncthreads();

  if (threadIdx.x == 0) {
    atomicAdd(global_sum, aggregate);
  }
}

void runRBin(size_t num_reps, uint *val_block_start,
             size_t val_block_start_stride, uint *val_data,
             size_t val_data_stride, uint *rl_block_start,
             size_t rl_block_start_stride, uint *rl_data, size_t rl_data_stride,
             int num_items, unsigned long long *global_sum,
             cudaStream_t stream) {
  const int tile_size = 512;
  runRBinKernel<128, 4>
      <<<dim3((num_items + tile_size - 1) / tile_size, num_reps), 128, 0,
         stream>>>(global_sum, val_block_start, val_block_start_stride,
                   val_data, val_data_stride, rl_block_start,
                   rl_block_start_stride, rl_data, rl_data_stride, num_items);
}

int main(int argc, char **argv) {
  namespace po = boost::program_options;

  po::options_description desc("Options");
  desc.add_options()("help,h", "Print help message");
  desc.add_options()("input,i", po::value<std::string>(), "Input directory");
  desc.add_options()("output,o", po::value<std::string>(), "Output file");
  desc.add_options()("output-benchmark", po::value<std::string>(),
                     "Output benchmark result file");

  po::variables_map vm;
  po::store(po::parse_command_line(argc, argv, desc), vm);
  po::notify(vm);

  if (vm.count("help")) {
    std::cerr << desc << std::endl;
    return 0;
  }

  if (!vm.count("input")) {
    std::cerr << "Error: No input directory specified." << std::endl;
    return 1;
  }
  std::filesystem::path inputDir = vm["input"].as<std::string>();

  size_t nTup = 0;
  std::string method;
  {
    auto metadataFile = inputDir / "metadata.txt";
    std::ifstream metadata(metadataFile);
    metadata >> nTup;
    metadata >> method;
  }

  casdec::Buffer<std::byte> compressed1, offsets1, compressed2, offsets2;
  if (method == "bin") {
    std::cerr << "Using BinPack." << std::endl;
    compressed1 = casdec::readBufferFromFile(inputDir / "data.bin");
    offsets1 = casdec::readBufferFromFile(inputDir / "data.binoff");
  } else if (method == "dbin") {
    std::cerr << "Using Delta BinPack." << std::endl;
    compressed1 = casdec::readBufferFromFile(inputDir / "data.dbin");
    offsets1 = casdec::readBufferFromFile(inputDir / "data.dbinoff");
  } else if (method == "rbin") {
    std::cerr << "Using RLE BinPack." << std::endl;
    compressed1 = casdec::readBufferFromFile(inputDir / "data.valbin");
    offsets1 = casdec::readBufferFromFile(inputDir / "data.valbinoff");
    compressed2 = casdec::readBufferFromFile(inputDir / "data.rlbin");
    offsets2 = casdec::readBufferFromFile(inputDir / "data.rlbinoff");
  } else {
    std::cerr << "Error: Unknown compression method: " << method << std::endl;
    return 1;
  }

  const size_t nVec = (nTup + 1023) / 1024;
  const size_t nVecDesired = casdec::benchmark::getDesiredNumVectors();
  auto numRepetitions =
      std::min((nVecDesired + nVec - 1) / nVec, static_cast<size_t>(512));

  auto numTotalRuns = casdec::benchmark::getDefaultNumTotalRuns();

  casdec::benchmark::Stream stream;

  auto aggregated = casdec::Buffer<unsigned long long>(numTotalRuns);

  // Replicate compressed data if needed.
  auto [compressed1Replicated, compressed1SizeAligned] =
      casdec::replicateBuffer(compressed1, numRepetitions, stream);
  auto [offsets1Replicated, offsets1SizeAligned] =
      casdec::replicateBuffer(offsets1, numRepetitions, stream);
  auto [compressed2Replicated, compressed2SizeAligned] =
      casdec::replicateBuffer(compressed2, numRepetitions, stream);
  auto [offsets2Replicated, offsets2SizeAligned] =
      casdec::replicateBuffer(offsets2, numRepetitions, stream);

  auto bench = casdec::benchmark::benchmarkKernel(
      [&](unsigned i) {
        if (method == "bin") {
          runBin(numRepetitions, (uint *)offsets1Replicated.readDevice(),
                 offsets1SizeAligned / sizeof(uint),
                 (uint *)compressed1Replicated.readDevice(),
                 compressed1SizeAligned / sizeof(uint), nTup,
                 aggregated.writeDevice() + i, stream);
        } else if (method == "dbin") {
          runDBin(numRepetitions, (uint *)offsets1Replicated.readDevice(),
                  offsets1SizeAligned / sizeof(uint),
                  (uint *)compressed1Replicated.readDevice(),
                  compressed1SizeAligned / sizeof(uint), nTup,
                  aggregated.writeDevice() + i, stream);
        } else if (method == "rbin") {
          runRBin(numRepetitions, (uint *)offsets1Replicated.readDevice(),
                  offsets1SizeAligned / sizeof(uint),
                  (uint *)compressed1Replicated.readDevice(),
                  compressed1SizeAligned / sizeof(uint),
                  (uint *)offsets2Replicated.readDevice(),
                  offsets2SizeAligned / sizeof(uint),
                  (uint *)compressed2Replicated.readDevice(),
                  compressed2SizeAligned / sizeof(uint), nTup,
                  aggregated.writeDevice() + i, stream);
        } else {
          throw std::runtime_error("Unknown scheme.");
        }
      },
      numTotalRuns, stream);

  std::cout << *aggregated.readHost() / numRepetitions << std::endl;

  // Time per repetition.
  auto time = bench / numRepetitions;
  // Processing speed in rows/s.
  auto speed = nTup / time * 1e3;
  // Aggregation throughput in GB/s.
  auto throughput = nTup * sizeof(int) / time / 1e6;
  // Memory bandwidth in GB/s.
  auto bandwidth = (compressed1.size() + offsets1.size() + compressed2.size() +
                    offsets2.size()) /
                   time / 1e6;
  std::cerr << "Aggregation time: " << time << " ms" << std::endl;
  std::cerr << "Processing speed: " << speed << " rows/s" << std::endl;
  std::cerr << "Aggregation throughput " << throughput << " GB/s" << std::endl;
  std::cerr << "Memory bandwidth " << bandwidth << " GB/s" << std::endl;

  if (vm.count("output-benchmark")) {
    auto file = std::ofstream(vm["output-benchmark"].as<std::string>());
    file << "time,speed,throughput,bandwidth,bench\n";
    file << time.average << "," << speed.average << "," << throughput.average
         << "," << bandwidth.average << "," << bench.average << "\n";
  }

  return 0;
}
