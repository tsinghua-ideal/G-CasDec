#include <iostream>

#include <boost/program_options.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include "casdec/casdec.hpp"
#include "casdec/column.hpp"
#include "casdec/plan/launch.hpp"
#include "casdec/util/benchmark.hpp"
#include "casdec/util/cuda.hpp"
#include "casdec/util/tool.hpp"

#include "./aggregate.hpp"

int main(int argc, const char *argv[]) {
  spdlog::set_default_logger(spdlog::stderr_color_mt("casdec"));

  namespace po = boost::program_options;

  po::options_description desc("Options");
  desc.add_options()("help,h", "Print help message");
  desc.add_options()("input,i", po::value<std::string>(), "Input file");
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

  // Read metadata.
  auto plan = casdec::plan::getColumnPlan(compressed.readHost());
  plan.dump(stderr);
  auto numRepetitions = casdec::plan::getNumRepetitionsFromDesiredNumBatches(
      plan.column, casdec::benchmark::getDesiredNumVectors());
  auto launchPlan =
      logicalType == casdec::LogicalType::Float32
          ? getAggregateLaunchPlanFloat(plan, numRepetitions)
          : getAggregateLaunchPlan(plan, numRepetitions);
  launchPlan.dump(stderr);

  auto numTotalRuns = casdec::benchmark::getDefaultNumTotalRuns();

  casdec::benchmark::Stream stream;

  const size_t numRows = plan.column.numRows();
  const size_t uncompressedSize = plan.column.uncompressedSize();

  // Allocate memory for the result.
  casdec::Buffer<unsigned long long> result(numTotalRuns);
  std::ranges::fill(result.writeHostSpan(), 0);
  result.sync();

  const size_t compressedSize = compressed.size();
  // Replicate compressed data if needed.
  auto [compressedReplicated, compressedSizeAligned] =
      casdec::replicateBuffer(compressed, numRepetitions, stream);

  auto bench = casdec::benchmark::benchmarkKernel(
      [&](unsigned i) {
        if (logicalType == casdec::LogicalType::Float32) {
          aggregateFloat(plan, launchPlan, compressedReplicated.readDevice(),
                         compressedSizeAligned, result.writeDevice() + i,
                         stream);
        } else {
          aggregate(plan, launchPlan, compressedReplicated.readDevice(),
                    compressedSizeAligned, result.writeDevice() + i, stream);
        }
      },
      numTotalRuns, stream);

  // Divide by numRepetitions to get the real result.
  std::cout << *result.readHost() / numRepetitions << std::endl;

  // Time per repetition.
  auto time = bench / numRepetitions;
  // Processing speed in rows/s.
  auto speed = numRows / time * 1e3;
  // Decompression throughput in GB/s.
  auto throughput = uncompressedSize / time / 1e6;
  // Memory bandwidth in GB/s.
  auto bandwidth = compressedSize / time / 1e6;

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
