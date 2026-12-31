#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"

struct DumpState {
 bool active = false;
 std::string dir;
 std::unordered_set<std::string> targets = {
 "after_posemb", "after_sp_perm", "after_inv_perm", "encoder_out", "projected"
 };
};

static bool eval_dump_cb(struct ggml_tensor * t, bool ask, void * user_data) {
 auto * st = static_cast<DumpState *>(user_data);
    if (!st || !st->active || st->dir.empty() || !t) {
 return false;
 }
 const char * name = ggml_get_name(t);
    if (!name || !st->targets.count(name)) {
 return false;
 }
 if (ask) {
 return true; // اطلب استدعاء الدالة مجدداً بعد اكتمال حساب التنسور
 }
 const size_t nbytes = ggml_nbytes(t);
 std::vector<uint8_t> buf(nbytes);
 ggml_backend_tensor_get(t, buf.data(), 0, nbytes);
 const std::string path = st->dir + "/" + name + ".bin";
 std::ofstream out(path, std::ios::binary);
 out.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(nbytes));
 std::fprintf(stderr, "[CB_DUMP] %-15s type=%-4s ne=[%lld,%lld,%lld,%lld] bytes=%zu -> %s\n",
 name, ggml_type_name(t->type),
 (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
 nbytes, path.c_str());
 return true;
}

int main(int argc, char ** argv) {
 if (argc < 7) {
 std::fprintf(stderr,
 "Usage: %s <text.gguf> <mmproj.gguf> <rgb.raw> <w> <h> <out.f32> "
 "[dim=6656] [use_gpu=1] [n_threads=8] [use_fa=1] [dump_dir=]\n", argv[0]);
 return 2;
 }
 const char * text_path = argv[1];
 const char * mmproj_path = argv[2];
 const char * rgb_path = argv[3];
 const uint32_t w = static_cast<uint32_t>(std::strtoul(argv[4], nullptr, 10));
 const uint32_t h = static_cast<uint32_t>(std::strtoul(argv[5], nullptr, 10));
 const char * out_path = argv[6];
 const size_t dim_arg = argc > 7 ? static_cast<size_t>(std::strtoull(argv[7], nullptr, 10)) : 6656;
 const bool use_gpu = argc > 8 ? (std::atoi(argv[8]) != 0) : true;
 const int n_threads = argc > 9 ? std::atoi(argv[9]) : 8;
 const bool use_fa = argc > 10 ? (std::atoi(argv[10]) != 0) : true;
 const std::string ddir = argc > 11 ? argv[11] : "";

 const size_t expected_rgb = static_cast<size_t>(w) * static_cast<size_t>(h) * 3;
    std::ifstream f_in(rgb_path, std::ios::binary | std::ios::ate);
    if (!f_in || static_cast<size_t>(f_in.tellg()) != expected_rgb) {
 std::fprintf(stderr, "ERR: invalid rgb file %s\n", rgb_path);
 return 1;
 }
 std::vector<unsigned char> rgb(expected_rgb);
 f_in.seekg(0);
 f_in.read(reinterpret_cast<char *>(rgb.data()), static_cast<std::streamsize>(expected_rgb));

 DumpState dump_state;
 dump_state.dir = ddir;
 if (!ddir.empty()) {
 std::filesystem::create_directories(ddir);
 }

 llama_backend_init();
 llama_model_params mparams = llama_model_default_params();
 mparams.vocab_only = true;
 mparams.n_gpu_layers = 0;

 llama_model * text_model = llama_model_load_from_file(text_path, mparams);
 if (!text_model) {
 std::fprintf(stderr, "ERR: llama_model_load_from_file failed\n");
 llama_backend_free();
 return 1;
 }
 const size_t dim = static_cast<size_t>(llama_model_n_embd_inp(text_model));

 mtmd_context_params params = mtmd_context_params_default();
 params.use_gpu = use_gpu;
 params.print_timings = false;
 params.n_threads = n_threads;
 params.media_marker = mtmd_default_marker();
 params.warmup = false;
 params.flash_attn_type = use_fa ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
 if (!ddir.empty()) {
 params.cb_eval = eval_dump_cb;
 params.cb_eval_user_data = &dump_state;
 }

 mtmd_context * ctx = mtmd_init_from_file(mmproj_path, text_model, params);
 if (!ctx) {
 std::fprintf(stderr, "ERR: mtmd_init_from_file failed\n");
 llama_model_free(text_model);
 llama_backend_free();
 return 1;
 }

 mtmd_bitmap * bm = mtmd_bitmap_init(w, h, rgb.data());
 const char * marker = mtmd_default_marker();
 mtmd_input_text inp_text{ marker, std::strlen(marker), false, true };
 mtmd_input_chunks * chunks = mtmd_input_chunks_init();
 const mtmd_bitmap * bms[1] = { bm };

 if (mtmd_tokenize(ctx, chunks, &inp_text, bms, 1) != 0) {
 std::fprintf(stderr, "ERR: mtmd_tokenize failed\n");
 return 1;
 }
 const mtmd_input_chunk * img_chunk = nullptr;
 for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
 const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
 if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
 img_chunk = ch;
 break;
 }
 }
 if (!img_chunk) {
 std::fprintf(stderr, "ERR: no image chunk\n");
 return 1;
 }

 dump_state.active = true;
 const int32_t rc = mtmd_encode_chunk(ctx, img_chunk);
 dump_state.active = false;
 if (rc != 0) {
 std::fprintf(stderr, "ERR: mtmd_encode_chunk failed rc=%d\n", rc);
 return 1;
 }

 const size_t n_tok = mtmd_input_chunk_get_n_tokens(img_chunk);
 const size_t use_dim = dim > 0 ? dim : dim_arg;
 const float * embd = mtmd_get_output_embd(ctx);
 std::ofstream f_out(out_path, std::ios::binary);
 f_out.write(reinterpret_cast<const char *>(embd), static_cast<std::streamsize>(n_tok * use_dim * sizeof(float)));
 f_out.close();

 std::fprintf(stderr, "[OK] use_gpu=%d use_fa=%d wrote %s (n_tok=%zu dim=%zu)\n",
 (int) use_gpu, (int) use_fa, out_path, n_tok, use_dim);

 mtmd_input_chunks_free(chunks);
 mtmd_bitmap_free(bm);
 mtmd_free(ctx);
 llama_model_free(text_model);
 llama_backend_free();
 return 0;
}
