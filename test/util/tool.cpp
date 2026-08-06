#include <filesystem>
#include <numeric>

#include "casdec/util/tool.hpp"

#include <gtest/gtest.h>

TEST(test_util_tool, read_buffer) {
  auto path =
      std::filesystem::temp_directory_path() / "casdec_test_util_tool.dat";
  std::vector<unsigned> data(1000000);
  std::iota(data.begin(), data.end(), 0);

  casdec::writeToFile(path, std::span(data));

  {
    auto buffer = casdec::readBufferFromFile(path);
    ASSERT_EQ(buffer.size(), data.size() * sizeof(unsigned));
    auto bufferData =
        std::span(reinterpret_cast<const unsigned *>(buffer.readHost()),
                  buffer.size() / sizeof(unsigned));
    for (size_t i = 0; i < data.size(); ++i) {
      ASSERT_EQ(data[i], bufferData[i]);
    }
  }

  std::filesystem::remove(path);
}
