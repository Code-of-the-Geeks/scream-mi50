#pragma once
// gfx906 has no tensor/matrix unit (no WMMA, no MFMA): an empty namespace so `using namespace nvcuda;` parses. Anything that
// needs nvcuda::wmma::fragment must be behind FNX_ARCH >= 70 and is excluded on this port.
namespace nvcuda { namespace wmma {} }
