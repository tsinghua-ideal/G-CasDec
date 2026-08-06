#include <fstream>
#include <iostream>

#include <boost/program_options.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include "casdec/plan/launch.hpp"
#include "casdec/util/benchmark.hpp"
#include "casdec/util/cuda.hpp"
#include "casdec/util/tool.hpp"

#include "./q41.hpp"

int main(int argc, const char *argv[]) {
  spdlog::set_default_logger(spdlog::stderr_color_mt("casdec"));

  namespace po = boost::program_options;

  po::options_description desc("Options");
  desc.add_options()("help,h", "Print help message");
  desc.add_options()("lo-orderdate", po::value<std::string>(),
                     "Compressed lo_orderdate file");
  desc.add_options()("lo-partkey", po::value<std::string>(),
                     "Compressed lo_partkey file");
  desc.add_options()("lo-custkey", po::value<std::string>(),
                     "Compressed lo_custkey file");
  desc.add_options()("lo-suppkey", po::value<std::string>(),
                     "Compressed lo_suppkey file");
  desc.add_options()("lo-supplycost", po::value<std::string>(),
                     "Compressed lo_supplycost file");
  desc.add_options()("uncompressed-lo-revenue", po::value<std::string>(),
                     "Uncompressed lo_revenue file");
  desc.add_options()("uncompressed-d-datekey", po::value<std::string>(),
                     "Uncompressed d_datekey file");
  desc.add_options()("uncompressed-d-year", po::value<std::string>(),
                     "Uncompressed d_year file");
  desc.add_options()("uncompressed-p-partkey", po::value<std::string>(),
                     "Uncompressed p_partkey file");
  desc.add_options()("uncompressed-p-mfgr", po::value<std::string>(),
                     "Uncompressed p_mfgr file");
  desc.add_options()("uncompressed-s-suppkey", po::value<std::string>(),
                     "Uncompressed s_suppkey file");
  desc.add_options()("uncompressed-s-region", po::value<std::string>(),
                     "Uncompressed s_region file");
  desc.add_options()("uncompressed-c-custkey", po::value<std::string>(),
                     "Uncompressed c_custkey file");
  desc.add_options()("uncompressed-c-region", po::value<std::string>(),
                     "Uncompressed c_region file");
  desc.add_options()("uncompressed-c-nation", po::value<std::string>(),
                     "Uncompressed c_nation file");
  desc.add_options()("output-benchmark", po::value<std::string>(),
                     "Output benchmark result file");

  po::variables_map vm;
  po::store(po::parse_command_line(argc, argv, desc), vm);
  po::notify(vm);

  if (vm.count("help")) {
    std::cerr << desc << std::endl;
    return 0;
  }

  auto compressedLoOrderdate =
      casdec::readBufferFromFile(vm["lo-orderdate"].as<std::string>());
  auto compressedLoPartkey =
      casdec::readBufferFromFile(vm["lo-partkey"].as<std::string>());
  auto compressedLoCustkey =
      casdec::readBufferFromFile(vm["lo-custkey"].as<std::string>());
  auto compressedLoSuppkey =
      casdec::readBufferFromFile(vm["lo-suppkey"].as<std::string>());
  auto compressedLoSupplycost =
      casdec::readBufferFromFile(vm["lo-supplycost"].as<std::string>());
  auto uncompressedLoRevenue = casdec::readBufferFromFile(
      vm["uncompressed-lo-revenue"].as<std::string>());
  auto uncompressedDDatekey = casdec::readBufferFromFile(
      vm["uncompressed-d-datekey"].as<std::string>());
  auto uncompressedDYear =
      casdec::readBufferFromFile(vm["uncompressed-d-year"].as<std::string>());
  auto uncompressedPPartkey = casdec::readBufferFromFile(
      vm["uncompressed-p-partkey"].as<std::string>());
  auto uncompressedPMfgr =
      casdec::readBufferFromFile(vm["uncompressed-p-mfgr"].as<std::string>());
  auto uncompressedSSuppkey = casdec::readBufferFromFile(
      vm["uncompressed-s-suppkey"].as<std::string>());
  auto uncompressedSRegion =
      casdec::readBufferFromFile(vm["uncompressed-s-region"].as<std::string>());
  auto uncompressedCCustkey = casdec::readBufferFromFile(
      vm["uncompressed-c-custkey"].as<std::string>());
  auto uncompressedCRegion =
      casdec::readBufferFromFile(vm["uncompressed-c-region"].as<std::string>());
  auto uncompressedCNation =
      casdec::readBufferFromFile(vm["uncompressed-c-nation"].as<std::string>());

  compressedLoOrderdate.sync();
  compressedLoPartkey.sync();
  compressedLoCustkey.sync();
  compressedLoSuppkey.sync();
  compressedLoSupplycost.sync();
  uncompressedLoRevenue.sync();
  uncompressedDDatekey.sync();
  uncompressedDYear.sync();
  uncompressedPPartkey.sync();
  uncompressedPMfgr.sync();
  uncompressedSSuppkey.sync();
  uncompressedSRegion.sync();
  uncompressedCCustkey.sync();
  uncompressedCRegion.sync();
  uncompressedCNation.sync();

  std::vector<const std::byte *> compressedColumns = {
      compressedLoOrderdate.readHost(),  compressedLoPartkey.readHost(),
      compressedLoCustkey.readHost(),    compressedLoSuppkey.readHost(),
      compressedLoSupplycost.readHost(),
  };
  auto plan = casdec::plan::getMultiColumnPlan(compressedColumns);
  auto launchPlan = getQuerySSBQ41LaunchPlan(plan);

  constexpr auto kNumResults =
      (kDYearMax - kDYearMin + 1) * kCNationCardinality;
  casdec::Buffer<Q41Result> result(kNumResults);
  result.zero();

  auto allocator = casdec::runtime::Allocator(true);
  casdec::benchmark::Stream stream;

  const auto numRowsD = uncompressedDDatekey.sizeBytes() / sizeof(unsigned);
  const auto numRowsP = uncompressedPPartkey.sizeBytes() / sizeof(unsigned);
  const auto numRowsS = uncompressedSSuppkey.sizeBytes() / sizeof(unsigned);
  const auto numRowsC = uncompressedCCustkey.sizeBytes() / sizeof(unsigned);

  auto workspace =
      prepareSSBQ41(allocator, numRowsD, numRowsP, numRowsS, numRowsC, stream);

  auto numTotalRuns = casdec::benchmark::getDefaultNumTotalRuns();

  auto bench = casdec::benchmark::benchmarkKernel(
      [&]([[maybe_unused]] unsigned i) {
        querySSBQ41(
            plan, launchPlan, compressedLoOrderdate.readDevice(),
            compressedLoPartkey.readDevice(), compressedLoCustkey.readDevice(),
            compressedLoSuppkey.readDevice(),
            compressedLoSupplycost.readDevice(),
            reinterpret_cast<const unsigned *>(
                uncompressedLoRevenue.readDevice()),
            reinterpret_cast<const unsigned *>(
                uncompressedDDatekey.readDevice()),
            reinterpret_cast<const unsigned *>(uncompressedDYear.readDevice()),
            numRowsD,
            reinterpret_cast<const unsigned *>(
                uncompressedPPartkey.readDevice()),
            reinterpret_cast<const unsigned *>(uncompressedPMfgr.readDevice()),
            numRowsP,
            reinterpret_cast<const unsigned *>(
                uncompressedSSuppkey.readDevice()),
            reinterpret_cast<const unsigned *>(
                uncompressedSRegion.readDevice()),
            numRowsS,
            reinterpret_cast<const unsigned *>(
                uncompressedCCustkey.readDevice()),
            reinterpret_cast<const unsigned *>(
                uncompressedCRegion.readDevice()),
            reinterpret_cast<const unsigned *>(
                uncompressedCNation.readDevice()),
            numRowsC, workspace, result.writeDeviceSpan(), stream);
      },
      numTotalRuns, stream);

  for (const auto &res : result.readHostSpan().subspan(0, kNumResults)) {
    if (res.dYear) {
      std::cout << res.dYear << "," << res.cNation << "," << res.sumProfit
                << std::endl;
    }
  }

  auto speed = plan.column.numRows() / bench * 1e3;
  auto throughput = plan.column.uncompressedSize() * 6 / bench / 1e6;
  auto bandwidth = (compressedLoOrderdate.size() + compressedLoPartkey.size() +
                    compressedLoCustkey.size() + compressedLoSuppkey.size()) /
                   bench / 1e6;

  std::cerr << "Query time: " << bench << " ms" << std::endl;
  std::cerr << "Processing speed: " << speed << " rows/s" << std::endl;
  std::cerr
      << "Decompression throughput " << throughput
      << " GB/s, note that this includes the whole lo_revenue and lo_supplycost"
      << std::endl;
  std::cerr
      << "Memory bandwidth " << bandwidth
      << " GB/s, note that this does not include lo_revenue or lo_supplycost"
      << std::endl;

  auto benchH2D = casdec::benchmark::benchmarkKernel(
      [&] {
        compressedLoOrderdate.unsafeCopyHostToDeviceAsync(stream);
        compressedLoPartkey.unsafeCopyHostToDeviceAsync(stream);
        compressedLoCustkey.unsafeCopyHostToDeviceAsync(stream);
        compressedLoSuppkey.unsafeCopyHostToDeviceAsync(stream);
        compressedLoSupplycost.unsafeCopyHostToDeviceAsync(stream);
        uncompressedLoRevenue.unsafeCopyHostToDeviceAsync(stream);
        uncompressedDDatekey.unsafeCopyHostToDeviceAsync(stream);
        uncompressedDYear.unsafeCopyHostToDeviceAsync(stream);
        uncompressedPPartkey.unsafeCopyHostToDeviceAsync(stream);
        uncompressedPMfgr.unsafeCopyHostToDeviceAsync(stream);
        uncompressedSSuppkey.unsafeCopyHostToDeviceAsync(stream);
        uncompressedSRegion.unsafeCopyHostToDeviceAsync(stream);
        uncompressedCCustkey.unsafeCopyHostToDeviceAsync(stream);
        uncompressedCRegion.unsafeCopyHostToDeviceAsync(stream);
        uncompressedCNation.unsafeCopyHostToDeviceAsync(stream);
      },
      numTotalRuns, stream);
  auto speedH2D = plan.column.numRows() / benchH2D * 1e3;
  auto bandwidthH2D =
      (compressedLoOrderdate.sizeBytes() + compressedLoPartkey.sizeBytes() +
       compressedLoCustkey.sizeBytes() + compressedLoSuppkey.sizeBytes() +
       compressedLoSupplycost.sizeBytes() + uncompressedLoRevenue.sizeBytes() +
       uncompressedDDatekey.sizeBytes() + uncompressedDYear.sizeBytes() +
       uncompressedPPartkey.sizeBytes() + uncompressedPMfgr.sizeBytes() +
       uncompressedSSuppkey.sizeBytes() + uncompressedSRegion.sizeBytes() +
       uncompressedCCustkey.sizeBytes() + uncompressedCRegion.sizeBytes() +
       uncompressedCNation.sizeBytes()) /
      benchH2D / 1e6;
  std::cerr << "H2D time: " << benchH2D << " ms" << std::endl;
  std::cerr << "H2D speed: " << speedH2D << " rows/s" << std::endl;
  std::cerr << "H2D bandwidth: " << bandwidthH2D << " GB/s" << std::endl;

  if (vm.count("output-benchmark")) {
    auto path = std::filesystem::path(vm["output-benchmark"].as<std::string>());
    std::filesystem::create_directories(path.parent_path());
    auto file = std::ofstream(path);
    file << "time,speed,h2d_time,h2d_speed,h2d_bandwidth\n";
    file << bench.average << "," << speed.average << "," << benchH2D.average
         << "," << speedH2D.average << "," << bandwidthH2D.average << "\n";
  }
  return 0;
}
