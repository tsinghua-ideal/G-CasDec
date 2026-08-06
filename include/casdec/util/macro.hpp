#pragma once

#include <boost/preprocessor.hpp>

#define CASDEC_CAT(...)                                                        \
  CASDEC_CAT_IMPL(__VA_ARGS__, , , , , , , , , , , , , , , , , )

#define CASDEC_CAT_IMPL(a, b, c, d, e, f, g, i, j, k, l, m, n, o, p, ...)      \
  a##b##c##d##e##f##g##i##j##k##l##m##n##o##p

#define CASDEC_STRINGIFY(x) #x

#define CASDEC_TOSTRING(x) CASDEC_STRINGIFY(x)
