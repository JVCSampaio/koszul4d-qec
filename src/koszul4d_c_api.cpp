#include "koszul4d_qec.hpp"

#if defined(_WIN32)
  #define K4D_EXPORT extern "C" __declspec(dllexport)
#else
  #define K4D_EXPORT extern "C" __attribute__((visibility("default")))
#endif

K4D_EXPORT int k4d_cert128_mitm(
    int m, int n, int k,
    const uint8_t* H, const uint8_t* L,
    int max_w, const int* reps, int n_reps, int* out_witness
) {
    return koszul4d::certify_exact_distance_128(m, n, k, H, L, max_w, reps, n_reps, out_witness);
}

K4D_EXPORT void* k4d_decoder_create(
    int m, int n, const uint8_t* H,
    int pre_it, int n_legs, int leg_it, int stop_nconv, int osd_fb,
    float alpha, float g0, float g_lo, float g_hi
) {
    return new koszul4d::DecoderGraph(m, n, H, pre_it, n_legs, leg_it, stop_nconv, osd_fb, alpha, g0, g_lo, g_hi);
}

K4D_EXPORT void k4d_decoder_destroy(void* h) {
    delete static_cast<koszul4d::DecoderGraph*>(h);
}

K4D_EXPORT uint64_t k4d_decoder_memory_bytes(void* h) {
    return static_cast<uint64_t>(static_cast<koszul4d::DecoderGraph*>(h)->single_worker_memory_bytes());
}

K4D_EXPORT int k4d_decode_batch(
    void* h, int B, const uint8_t* syns,
    float llr_scalar, const float* llr_vec,
    uint8_t* e_hats, int num_threads, float* out_lat_us
) {
    const auto* g = static_cast<const koszul4d::DecoderGraph*>(h);
    return koszul4d::decode_batch_mt(*g, B, syns, llr_scalar, llr_vec, e_hats, num_threads, out_lat_us);
}

K4D_EXPORT void k4d_sparse_xor_matmul(
    int B, int n_cols, int n_rows,
    const uint8_t* E,
    const int* col_off,
    const int* col_rows,
    uint8_t* out
) {
    koszul4d::sparse_xor_matmul(B, n_cols, n_rows, E, col_off, col_rows, out);
}

K4D_EXPORT int k4d_has_avx2() {
    return koszul4d::has_avx2_simd();
}

K4D_EXPORT void* k4d_simd8_create(
    int m, int n, const uint8_t* H,
    int w1_it, int w2_it, int d1_it, int d2_it, int nw, int nd
) {
    return new koszul4d::Simd8Graph(m, n, H, w1_it, w2_it, d1_it, d2_it, nw, nd);
}

K4D_EXPORT void k4d_simd8_destroy(void* h) {
    delete static_cast<koszul4d::Simd8Graph*>(h);
}

K4D_EXPORT uint64_t k4d_simd8_memory_bytes(void* h) {
    return static_cast<uint64_t>(static_cast<koszul4d::Simd8Graph*>(h)->single_worker_memory_bytes());
}

K4D_EXPORT int k4d_simd8_decode_batch(
    void* h, int B, const uint8_t* syns,
    float llr_scalar, const float* llr_vec,
    uint8_t* e_hats, int num_threads, float* out_lat_us
) {
    const auto* g = static_cast<const koszul4d::Simd8Graph*>(h);
    return koszul4d::simd8_decode_batch_mt(*g, B, syns, llr_scalar, llr_vec, e_hats, num_threads, out_lat_us);
}

K4D_EXPORT void* k4d_quant_create(
    int m, int n, const uint8_t* H,
    int w1_it, int w2_it, int d1_it, int d2_it, int nw, int nd, int bits
) {
    return new koszul4d::Quant6Graph(m, n, H, w1_it, w2_it, d1_it, d2_it, nw, nd, bits);
}

K4D_EXPORT void k4d_quant_destroy(void* h) {
    delete static_cast<koszul4d::Quant6Graph*>(h);
}

K4D_EXPORT int k4d_quant_decode_batch(
    void* h, int B, const uint8_t* syns,
    float llr_scalar, const float* llr_vec,
    uint8_t* e_hats, int num_threads, int* out_iters
) {
    const auto* g = static_cast<const koszul4d::Quant6Graph*>(h);
    return koszul4d::quant6_decode_batch_mt(*g, B, syns, llr_scalar, llr_vec, e_hats, num_threads, out_iters);
}
