#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// Metal 4.0 (MTLLanguageVersion4_0) Flash-Next Chunked Prefill FP16->FP32 GEMM
// Powered by Apple's MetalPerformancePrimitives matmul2d (works on Apple7+ on macOS 26.0+!).
struct FnxMppArgs {
    int M;
    int N;
    int K;
    int pad;
};

template <int TM, int TN, int SG>
kernel void fnx_mpp_gemm_f16(device half* A          [[buffer(0)]],
                             device half* B          [[buffer(1)]],
                             device float* Y         [[buffer(2)]],
                             constant FnxMppArgs& a  [[buffer(3)]],
                             uint3 tg [[threadgroup_position_in_grid]]) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(a.K, a.N));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(Y, dextents<int32_t, 2>(a.N, a.M));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, int(tg.y) * TM);
    auto mB = tB.slice(0, int(tg.x) * TN);
    auto mY = tY.slice(int(tg.x) * TN, int(tg.y) * TM);
    op.run(mA, mB, mY);
}

template [[host_name("fnx_mpp_64_32_4")]]  kernel decltype(fnx_mpp_gemm_f16<64, 32, 4>)  fnx_mpp_gemm_f16<64, 32, 4>;
template [[host_name("fnx_mpp_64_64_4")]]  kernel decltype(fnx_mpp_gemm_f16<64, 64, 4>)  fnx_mpp_gemm_f16<64, 64, 4>;
template [[host_name("fnx_mpp_64_128_4")]] kernel decltype(fnx_mpp_gemm_f16<64, 128, 4>) fnx_mpp_gemm_f16<64, 128, 4>;
template [[host_name("fnx_mpp_128_64_4")]] kernel decltype(fnx_mpp_gemm_f16<128, 64, 4>) fnx_mpp_gemm_f16<128, 64, 4>;
template [[host_name("fnx_mpp_128_64_8")]] kernel decltype(fnx_mpp_gemm_f16<128, 64, 8>) fnx_mpp_gemm_f16<128, 64, 8>;
