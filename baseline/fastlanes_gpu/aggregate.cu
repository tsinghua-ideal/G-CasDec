#include <iostream>

#include <boost/program_options.hpp>
#include <cub/warp/warp_reduce.cuh>

#include "casdec/util/benchmark.hpp"
#include "casdec/util/cuda.hpp"
#include "casdec/util/tool.hpp"
#include "fls_gen/rsum/rsum.cuh"
#include "fls_gen/unpack/unpack_fused.cuh"

#include "./common.hpp"

namespace {

template <int BlockThreads, int ItemsPerThread>
__global__ void unpack(const uint32_t *__restrict__ encoded,
                       size_t encodedStride, int bitwidth,
                       unsigned long long *__restrict__ out) {
  encoded += blockIdx.y * encodedStride;

  const size_t encodedOffset = static_cast<size_t>(blockIdx.x) * bitwidth * 32;

  uint32_t items[ItemsPerThread];

  unpack_device(encoded + encodedOffset, items, bitwidth);

  unsigned long long threadSum = 0;

#pragma unroll
  for (int i = 0; i < ItemsPerThread; ++i) {
    threadSum += items[i];
  }

  using WarpReduce = cub::WarpReduce<unsigned long long>;
  __shared__ typename WarpReduce::TempStorage tempStorage;
  auto sum = WarpReduce(tempStorage).Sum(threadSum);
  __syncthreads();

  if (threadIdx.x == 0) {
    atomicAdd(out, sum);
  }
}

template <int BlockThreads, int ItemsPerThread>
__global__ void rsum(const uint32_t *__restrict__ base,
                     const uint32_t *__restrict__ encoded, size_t encodedStride,
                     int bitwidth, unsigned long long *__restrict__ out) {
  base += blockIdx.y * encodedStride;
  encoded += blockIdx.y * encodedStride;

  constexpr int kTileSize = BlockThreads * ItemsPerThread;

  uint32_t items[ItemsPerThread];
  __shared__ uint32_t unpacked[kTileSize];
  __shared__ uint32_t rsumed[kTileSize];

  const size_t baseOffset = static_cast<size_t>(blockIdx.x) * 32;
  const size_t encodedOffset = static_cast<size_t>(blockIdx.x) * bitwidth * 32;

  unpack_device(encoded + encodedOffset, items, bitwidth);
#pragma unroll
  for (int i = 0; i < ItemsPerThread; ++i) {
    unpacked[i * ItemsPerThread + threadIdx.x] = items[i];
  }
  __syncthreads();
  d_rsum_32(unpacked, rsumed, base + baseOffset);
  __syncthreads();

  unsigned long long threadSum = 0;

#pragma unroll
  for (int i = 0; i < ItemsPerThread; ++i) {
    threadSum += rsumed[i * ItemsPerThread + threadIdx.x];
  }

  using WarpReduce = cub::WarpReduce<unsigned long long>;
  __shared__ typename WarpReduce::TempStorage tempStorage;
  auto sum = WarpReduce(tempStorage).Sum(threadSum);
  __syncthreads();

  if (threadIdx.x == 0) {
    atomicAdd(out, sum);
  }
}

} // namespace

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

  auto metadata = Metadata::read(inputDir / "metadata.txt");
  const size_t nVec = (metadata.nTup + kVecSize - 1) / kVecSize;

  auto compressed = casdec::readBufferFromFile(inputDir / "data.dat");

  const size_t nVecDesired = casdec::benchmark::getDesiredNumVectors();
  auto numRepetitions =
      std::min((nVecDesired + nVec - 1) / nVec, static_cast<size_t>(4096));

  auto numTotalRuns = casdec::benchmark::getDefaultNumTotalRuns();

  casdec::benchmark::Stream stream;

  auto aggregated = casdec::Buffer<unsigned long long>(numTotalRuns);

  auto [compressedReplicated, compressedSizeAligned] =
      casdec::replicateBuffer(compressed, numRepetitions, stream);

  constexpr int kBlockThreads = 32;
  constexpr int kItemsPerThread = 32;

  auto bench = casdec::benchmark::benchmarkKernel(
      [&](unsigned i) {
        switch (metadata.scheme) {
        case Metadata::unpack: {
          auto *in = reinterpret_cast<const uint32_t *>(
              compressedReplicated.readDevice());
          auto *out = aggregated.writeDevice() + i;
          unpack<kBlockThreads, kItemsPerThread>
              <<<dim3(nVec, numRepetitions), kBlockThreads, 0, stream>>>(
                  in, compressedSizeAligned / sizeof(uint32_t),
                  metadata.bitwidth, out);
          break;
        }
        case Metadata::rsum: {
          auto *in = reinterpret_cast<const uint32_t *>(
              compressedReplicated.readDevice());
          auto *out = aggregated.writeDevice() + i;
          rsum<kBlockThreads, kItemsPerThread>
              <<<dim3(nVec, numRepetitions), kBlockThreads, 0, stream>>>(
                  in, in + 32 * nVec, compressedSizeAligned / sizeof(uint32_t),
                  metadata.bitwidth, out);
          break;
        }
        default:
          throw std::runtime_error("Unknown scheme.");
        }
      },
      numTotalRuns, stream);

  std::cout << *aggregated.readHost() / numRepetitions << std::endl;

  // Time per repetition.
  auto time = bench / numRepetitions;
  // Processing speed in rows/s.
  auto speed = metadata.nTup / time * 1e3;
  // Decompression throughput in GB/s.
  auto throughput = metadata.nTup * sizeof(uint32_t) / time / 1e6;
  // Memory bandwidth in GB/s.
  auto bandwidth = compressed.size() / time / 1e6;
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
