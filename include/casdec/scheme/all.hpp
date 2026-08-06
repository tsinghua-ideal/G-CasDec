#pragma once

#include <cstdint>

// Register new schemes here.
#define CASDEC_SCHEME_LIST                                                     \
  CASDEC_SCHEME_ITEM(BitPacking)                                               \
  CASDEC_SCHEME_ITEM(Constant)                                                 \
  CASDEC_SCHEME_ITEM(Delta)                                                    \
  CASDEC_SCHEME_ITEM(Dict)                                                     \
  CASDEC_SCHEME_ITEM(FFOR)                                                     \
  CASDEC_SCHEME_ITEM(Frequency)                                                \
  CASDEC_SCHEME_ITEM(Patch)                                                    \
  CASDEC_SCHEME_ITEM(RLE)                                                      \
  CASDEC_SCHEME_ITEM(Transpose)                                                \
  CASDEC_SCHEME_ITEM(Uncompressed)                                             \
  CASDEC_SCHEME_ITEM(ALP)                                                      \
  // End of list

// Register canonicalization patterns here.
// For example, first applying FFOR on a vector of values, and then applying RLE
// on it, is equivalent to first applying RLE and then FFOR. This can be written
// as: RLE(FFOR(x)).values -> FFOR(RLE(x).values)
// So we only keep one of them when compressing.
#define CASDEC_CASCADE_CANONICALIZER_LIST                                      \
  CASDEC_CASCADE_CANONICALIZER_ITEM(Patch, FFOR)                               \
  CASDEC_CASCADE_CANONICALIZER_ITEM(Patch, Patch)                              \
  CASDEC_CASCADE_CANONICALIZER_ITEM(RLE, Dict)                                 \
  CASDEC_CASCADE_CANONICALIZER_ITEM(RLE, FFOR)                                 \
  CASDEC_CASCADE_CANONICALIZER_ITEM(RLE, Patch)                                \
  // End of list

namespace casdec {

#define CASDEC_SCHEME_ITEM(...) +1
inline constexpr unsigned kSchemeListSize = 0 CASDEC_SCHEME_LIST;
#undef CASDEC_SCHEME_ITEM

enum class SchemeTag : uint8_t {
#define CASDEC_SCHEME_ITEM(name) name,
  CASDEC_SCHEME_LIST
#undef CASDEC_SCHEME_ITEM
};

inline const char *kSchemeNames[] = {
#define CASDEC_SCHEME_ITEM(name) #name,
    CASDEC_SCHEME_LIST
#undef CASDEC_SCHEME_ITEM
};

inline const char *getSchemeName(SchemeTag scheme) {
  return kSchemeNames[static_cast<uint8_t>(scheme)];
}

} // namespace casdec
