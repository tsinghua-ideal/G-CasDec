#include <iostream>

#include <boost/program_options.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include "casdec/casdec.hpp"
#include "casdec/storage/printer.hpp"
#include "casdec/util/benchmark.hpp"
#include "casdec/util/cuda.hpp"
#include "casdec/util/tool.hpp"

int main(int argc, const char *argv[]) {
  spdlog::set_default_logger(spdlog::stderr_color_mt("casdec"));

  namespace po = boost::program_options;

  po::options_description desc("Options");
  desc.add_options()("help,h", "Print help message");
  desc.add_options()("input,i", po::value<std::string>(), "Input file");
  desc.add_options()("output,o", po::value<std::string>(), "Output file");
  desc.add_options()("print", po::value<size_t>(),
                     "Print preview for given number of chunks. 0 for all.");
  desc.add_options()("preview", "Print preview of the data");
  desc.add_options()("checksum", "Compute sum of the decompressed data");
  desc.add_options()("output-benchmark", po::value<std::string>(),
                     "Output benchmark result file");
  desc.add_options()("type", po::value<std::string>()->default_value("int32"),
                     "Logical input type: int32 or float32");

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
  auto logicalType = casdec::parseLogicalType(vm["type"].as<std::string>());

  auto compressed = casdec::readBufferFromFile(vm["input"].as<std::string>());

  if (vm.count("print")) {
    size_t chunks = vm["print"].as<size_t>();
    if (chunks == 0) {
      chunks = std::numeric_limits<size_t>::max();
    }
    casdec::column::Printer(compressed.readHostSpan(), stderr).print(chunks);
  }

  // Read metadata.
  auto plan = casdec::plan::getColumnPlan(compressed.readHost());
  plan.dump(stderr);
  auto numRepetitions = casdec::plan::getNumRepetitionsFromDesiredNumBatches(
      plan.column, casdec::benchmark::getDesiredNumVectors());
  auto launchPlan =
      logicalType == casdec::LogicalType::Float32
          ? casdec::getColumnLaunchPlanFloat(plan, numRepetitions)
          : casdec::getColumnLaunchPlan(plan, numRepetitions);
  launchPlan.dump(stderr);

  auto numTotalRuns = casdec::benchmark::getDefaultNumTotalRuns();

  casdec::benchmark::Stream stream;

  const size_t numRows = plan.column.numRows();
  const size_t uncompressedSize = plan.column.uncompressedSize();
  const size_t decompressedSize = plan.column.paddedUncompressedSize();
  auto decompressed =
      casdec::Buffer<std::byte>(decompressedSize * numRepetitions);

  const size_t compressedSize = compressed.size();
  // Replicate compressed data if needed.
  auto [compressedReplicated, compressedSizeAligned] =
      casdec::replicateBuffer(compressed, numRepetitions, stream);

  auto bench = casdec::benchmark::benchmarkKernel(
      [&] {
        if (logicalType == casdec::LogicalType::Float32) {
          casdec::decompressFloat(plan, launchPlan,
                                  compressedReplicated.readDevice(),
                                  compressedSizeAligned,
                                  decompressed.writeDevice(), decompressedSize,
                                  stream);
        } else {
          casdec::decompress(plan, launchPlan,
                             compressedReplicated.readDevice(),
                             compressedSizeAligned, decompressed.writeDevice(),
                             decompressedSize, stream);
        }
      },
      numTotalRuns, stream);

  // Time per repetition.
  auto time = bench / numRepetitions;
  // Processing speed in rows/s.
  auto speed = numRows / time * 1e3;
  // Decompression throughput in GB/s.
  auto throughput = uncompressedSize / time / 1e6;
  // Memory bandwidth in GB/s.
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

  if (vm.count("output") || vm.count("preview") || vm.count("checksum")) {
    // In these cases, we need postprocess (untranspose).
    casdec::postprocessColumn(decompressed.readWriteDevice(),
                              plan.column.paddedNumRows(),
                              plan.column.elementSize, stream);

    CASDEC_CHECK_CUDA(cudaStreamSynchronize(stream));
  }

  if (vm.count("output")) {
    std::filesystem::path outPath = vm["output"].as<std::string>();
    auto decompressedSpan =
        decompressed.readHostSpan().subspan(0, uncompressedSize);
    casdec::writeToFile(outPath, decompressedSpan);
  }

  if (vm.count("preview")) {
    assert(plan.column.elementSize == 4);
    std::cerr << "Preview: ";
    auto preview =
        std::span(reinterpret_cast<const unsigned *>(decompressed.readHost()),
                  numRows) |
        std::views::take(10);
    for (auto value : preview) {
      std::cerr << value << ' ';
    }
    std::cerr << std::endl;
  }

  if (vm.count("checksum")) {
    assert(plan.column.elementSize == 4);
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
