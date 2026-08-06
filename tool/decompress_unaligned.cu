#include <filesystem>
#include <fstream>
#include <iostream>

#include <boost/program_options.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include "casdec/casdec.hpp"
#include "casdec/plan/launch.hpp"
#include "casdec/util/benchmark.hpp"
#include "casdec/util/cuda.hpp"
#include "casdec/util/tool.hpp"

#include "./unaligned_common.cuh"

namespace {

__global__ void decompressUnalignedKernel(
    __grid_constant__ const casdec::column::Column column,
    const std::byte *__restrict__ compressed, size_t compressedSize,
    std::byte *__restrict__ decompressed, size_t decompressedSize) {
  __shared__ DType values[Layout::kBatchSize];

  const unsigned chunkId = blockIdx.x;
  const unsigned repetitionId = blockIdx.y;

  compressed += compressedSize * repetitionId;
  decompressed += decompressedSize * repetitionId;

  const std::byte *chunk =
      casdec::column::Decoder(compressed).getChunk(chunkId);
  const auto &rle = rootRLE(chunk);
  const auto &rootBp = rootDeltas(chunk, rle);
  const auto &ffor = runningValuesFFOR(chunk, rle);
  const auto &valueBp = runningValuesDeltas(chunk, ffor);

  for (unsigned batchId = 0; batchId < rle.numBatches; ++batchId) {
    assert(isBatchValid(column, chunkId, batchId));
    loadRunningValuesSegment(chunk, rle, ffor, valueBp, batchId, values);

    auto output = Layout(reinterpret_cast<DType *>(
        decompressed + column.uncompressedSizePerChunk() * chunkId +
        Layout::kSize * batchId));
    decompressBatch(
        chunk, rle, rootBp, values, batchId,
        [&](unsigned i, DType value) { output(threadIdx.x, i) = value; });
  }
}

void decompressUnaligned(const casdec::column::Column &column,
                         const std::byte *compressed, size_t compressedSize,
                         std::byte *decompressed, size_t decompressedSize,
                         unsigned numRepetitions, cudaStream_t stream) {
  assert(column.elementSize == sizeof(DType));
  assert(decompressedSize == column.paddedUncompressedSize());

  const dim3 gridDim(column.numChunks, numRepetitions);
  const dim3 blockDim(casdec::plan::kLaunchBoundsBlockDim);
  decompressUnalignedKernel<<<gridDim, blockDim, 0, stream>>>(
      column, compressed, compressedSize, decompressed, decompressedSize);
}

} // namespace

int main(int argc, const char *argv[]) {
  spdlog::set_default_logger(spdlog::stderr_color_mt("casdec"));

  namespace po = boost::program_options;

  po::options_description desc("Options");
  desc.add_options()("help,h", "Print help message");
  desc.add_options()("input,i", po::value<std::string>(), "Input file");
  desc.add_options()("output,o", po::value<std::string>(), "Output file");
  desc.add_options()("checksum", "Compute sum of the decompressed data");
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
    std::cerr << "Error: No input file specified." << std::endl;
    return 1;
  }

  auto compressed = casdec::readBufferFromFile(vm["input"].as<std::string>());
  auto compressedHost = compressed.readHostSpan();
  assertSupportedColumn(compressedHost);

  const auto column = casdec::column::Column::fromHeader(compressedHost.data());
  const unsigned numRepetitions =
      casdec::plan::getNumRepetitionsFromDesiredNumBatches(
          column, casdec::benchmark::getDesiredNumVectors());
  const unsigned numTotalRuns = casdec::benchmark::getDefaultNumTotalRuns();

  casdec::benchmark::Stream stream;

  const size_t numRows = column.numRows();
  const size_t uncompressedSize = column.uncompressedSize();
  const size_t decompressedSize = column.paddedUncompressedSize();
  auto decompressed =
      casdec::Buffer<std::byte>(decompressedSize * numRepetitions);

  const size_t compressedSize = compressed.size();
  auto [compressedReplicated, compressedSizeAligned] =
      casdec::replicateBuffer(compressed, numRepetitions, stream);

  auto bench = casdec::benchmark::benchmarkKernel(
      [&] {
        decompressUnaligned(column, compressedReplicated.readDevice(),
                            compressedSizeAligned, decompressed.writeDevice(),
                            decompressedSize, numRepetitions, stream);
      },
      numTotalRuns, stream);

  auto time = bench / numRepetitions;
  auto speed = numRows / time * 1e3;
  auto throughput = uncompressedSize / time / 1e6;
  auto bandwidth = (compressedSize + uncompressedSize) / time / 1e6;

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

  if (vm.count("output") || vm.count("checksum")) {
    casdec::postprocessColumn(decompressed.readWriteDevice(),
                              column.paddedNumRows(), column.elementSize,
                              stream);
    CASDEC_CHECK_CUDA(cudaStreamSynchronize(stream));
  }

  if (vm.count("output")) {
    std::filesystem::path outPath = vm["output"].as<std::string>();
    auto decompressedSpan =
        decompressed.readHostSpan().subspan(0, uncompressedSize);
    casdec::writeToFile(outPath, decompressedSpan);
  }

  if (vm.count("checksum")) {
    long long sum = 0;
    for (auto value :
         std::span(reinterpret_cast<const unsigned *>(decompressed.readHost()),
                   numRows)) {
      sum += value;
    }
    std::cerr << "Checksum: " << sum << std::endl;
  }

  return 0;
}
