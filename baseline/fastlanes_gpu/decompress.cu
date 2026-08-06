#include <iostream>

#include <boost/program_options.hpp>

#include "casdec/util/benchmark.hpp"
#include "casdec/util/cuda.hpp"
#include "casdec/util/tool.hpp"
#include "fls_gen/rsum/rsum.cuh"
#include "fls_gen/transpose/transpose.hpp"
#include "fls_gen/unpack/unpack.cuh"

#include "./common.hpp"

namespace {

template <int BlockThreads, int ItemsPerThread>
__global__ void unpack(const uint32_t *__restrict__ encoded,
                       size_t encodedStride, int bitwidth,
                       uint32_t *__restrict__ out, size_t outputStride) {
  encoded += blockIdx.y * encodedStride;
  out += blockIdx.y * outputStride;

  constexpr int kTileSize = BlockThreads * ItemsPerThread;

  const size_t encodedOffset = static_cast<size_t>(blockIdx.x) * bitwidth * 32;
  const size_t tileOffset = static_cast<size_t>(blockIdx.x) * kTileSize;

  unpack_device(encoded + encodedOffset, out + tileOffset, bitwidth);
}

template <int BlockThreads, int ItemsPerThread>
__global__ void rsum(const uint32_t *__restrict__ base,
                     const uint32_t *__restrict__ encoded, size_t encodedStride,
                     int bitwidth, uint32_t *__restrict__ out,
                     size_t outputStride) {
  base += blockIdx.y * encodedStride;
  encoded += blockIdx.y * encodedStride;
  out += blockIdx.y * outputStride;

  constexpr int kTileSize = BlockThreads * ItemsPerThread;

  static __shared__ uint32_t unpacked[kTileSize];

  const size_t baseOffset = static_cast<size_t>(blockIdx.x) * 32;
  const size_t encodedOffset = static_cast<size_t>(blockIdx.x) * bitwidth * 32;
  const size_t tileOffset = static_cast<size_t>(blockIdx.x) * kTileSize;

  unpack_device(encoded + encodedOffset, unpacked, bitwidth);
  __syncthreads();
  d_rsum_32(unpacked, out + tileOffset, base + baseOffset);
}

void transpose(uint32_t *inout, size_t nVec) {
  std::vector<uint32_t> temp(kVecSize);
  for (size_t vecId = 0; vecId < nVec; ++vecId) {
    generated::transpose::fallback::scalar::transpose_i(
        inout + vecId * kVecSize, temp.data());
    std::copy(temp.begin(), temp.end(), inout + vecId * kVecSize);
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
  const size_t nTup = nVec * kVecSize;

  auto compressed = casdec::readBufferFromFile(inputDir / "data.dat");

  const size_t nVecDesired = casdec::benchmark::getDesiredNumVectors();
  auto numRepetitions =
      std::min((nVecDesired + nVec - 1) / nVec, static_cast<size_t>(4096));

  auto numTotalRuns = casdec::benchmark::getDefaultNumTotalRuns();

  casdec::benchmark::Stream stream;

  auto decompressed = casdec::Buffer<uint32_t>(nTup * numRepetitions);

  // Replicate compressed data if needed.
  auto [compressedReplicated, compressedSizeAligned] =
      casdec::replicateBuffer(compressed, numRepetitions, stream);

  constexpr int kBlockThreads = 32;
  constexpr int kItemsPerThread = 32;

  auto bench = casdec::benchmark::benchmarkKernel(
      [&] {
        switch (metadata.scheme) {
        case Metadata::unpack: {
          auto *in = reinterpret_cast<const uint32_t *>(
              compressedReplicated.readDevice());
          auto *out = decompressed.writeDevice();
          unpack<kBlockThreads, kItemsPerThread>
              <<<dim3(nVec, numRepetitions), kBlockThreads, 0, stream>>>(
                  in, compressedSizeAligned / sizeof(uint32_t),
                  metadata.bitwidth, out, nTup);
          break;
        }
        case Metadata::rsum: {
          auto *in = reinterpret_cast<const uint32_t *>(
              compressedReplicated.readDevice());
          auto *out = decompressed.writeDevice();
          rsum<kBlockThreads, kItemsPerThread>
              <<<dim3(nVec, numRepetitions), kBlockThreads, 0, stream>>>(
                  in, in + 32 * nVec, compressedSizeAligned / sizeof(uint32_t),
                  metadata.bitwidth, out, nTup);
          break;
        }
        default:
          throw std::runtime_error("Unknown scheme.");
        }
      },
      numTotalRuns, stream);

  // Time per repetition.
  auto time = bench / numRepetitions;
  // Processing speed in rows/s.
  auto speed = metadata.nTup / time * 1e3;
  // Decompression throughput in GB/s.
  auto throughput = metadata.nTup * sizeof(uint32_t) / time / 1e6;
  // Memory bandwidth in GB/s.
  auto bandwidth =
      (compressed.size() + metadata.nTup * sizeof(uint32_t)) / time / 1e6;
  std::cerr << "Decompression time: " << time << " ms" << std::endl;
  std::cerr << "Processing speed: " << speed << " rows/s" << std::endl;
  std::cerr << "Decompression throughput " << throughput << " GB/s"
            << std::endl;
  std::cerr << "Memory bandwidth " << bandwidth << " GB/s" << std::endl;

  if (vm.count("output-benchmark")) {
    auto file = std::ofstream(vm["output-benchmark"].as<std::string>());
    file << "time,speed,throughput,bandwidth,bench\n";
    file << time.average << "," << speed.average << "," << throughput.average
         << "," << bandwidth.average << "," << bench.average << "\n";
  }

  if (vm.count("output")) {
    std::filesystem::path outPath = vm["output"].as<std::string>();
    if (metadata.scheme == Metadata::rsum) {
      // Transpose back.
      transpose(decompressed.readWriteHost(), nVec);
    }
    casdec::writeToFile(outPath,
                        decompressed.readHostSpan().subspan(0, metadata.nTup));
  }
  return 0;
}
