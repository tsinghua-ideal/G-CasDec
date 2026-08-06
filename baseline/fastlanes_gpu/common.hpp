#pragma once

#include <filesystem>
#include <fstream>
#include <span>
#include <vector>

inline constexpr size_t kVecSize = 1024;

struct PackResult {
  int bitwidth;
  std::vector<uint32_t> encoded;
  size_t encodedBytes() const { return std::span(encoded).size_bytes(); }
  void write(size_t nTup, const std::filesystem::path &outDir) const {
    {
      auto metadataPath = outDir / "metadata.txt";
      std::ofstream metadata(metadataPath);
      metadata << nTup << std::endl;
      metadata << "unpack" << std::endl;
      metadata << bitwidth << std::endl;
    }
    {
      auto encodedPath = outDir / "data.dat";
      std::ofstream f(encodedPath, std::ios::binary);
      f.write(reinterpret_cast<const char *>(encoded.data()),
              std::span(encoded).size_bytes());
    }
  }
};

struct UnrsumResult {
  int bitwidth;
  std::vector<uint32_t> base;
  std::vector<uint32_t> encoded;
  size_t encodedBytes() const {
    return std::span(encoded).size_bytes() + std::span(base).size_bytes();
  }
  void write(size_t nTup, const std::filesystem::path &outDir) const {
    {
      auto metadataPath = outDir / "metadata.txt";
      std::ofstream metadata(metadataPath);
      metadata << nTup << std::endl;
      metadata << "rsum" << std::endl;
      metadata << bitwidth << std::endl;
    }
    {
      auto encodedPath = outDir / "data.dat";
      std::ofstream f(encodedPath, std::ios::binary);
      f.write(reinterpret_cast<const char *>(base.data()),
              std::span(base).size_bytes());
      f.write(reinterpret_cast<const char *>(encoded.data()),
              std::span(encoded).size_bytes());
    }
  }
};

struct Metadata {
  size_t nTup;
  enum {
    unpack,
    rsum,
  } scheme;
  int bitwidth;
  static Metadata read(const std::filesystem::path &path) {
    std::ifstream file(path);
    Metadata meta;
    std::string schemeStr;
    file >> meta.nTup >> schemeStr >> meta.bitwidth;
    if (schemeStr == "unpack") {
      meta.scheme = unpack;
    } else if (schemeStr == "rsum") {
      meta.scheme = rsum;
    } else {
      throw std::runtime_error("Unknown scheme: " + schemeStr);
    }
    return meta;
  }
};
